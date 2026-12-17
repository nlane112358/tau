use anyhow::{Result, ensure};
use arrow_array::{Float64Array, Int32Array, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use ibapi::market_data::realtime::TickTypes;
use parquet::arrow::ArrowWriter;
use parquet::file::properties::WriterProperties;
use parquet::basic::Compression;
use std::{fs::{self, File, OpenOptions}, path::{Path, PathBuf}, sync::Arc};

const DAY_NS: i64 = 86_400_000_000_000;

#[derive(Debug)]
pub struct Tick {
    pub received_ns: i64,
    pub conid: i32,
    pub kind: String,
    pub price: Option<f64>,
    pub size: Option<f64>,
    pub payload: String,
}

impl Tick {
    pub fn decode(conid: i32, received_ns: i64, tick: &TickTypes) -> Self {
        let (kind, price, size) = match tick {
            TickTypes::Price(t) => (format!("{:?}", t.tick_type), Some(t.price), None),
            TickTypes::Size(t) => (format!("{:?}", t.tick_type), None, Some(t.size)),
            TickTypes::PriceSize(t) => (format!("{:?}/{:?}", t.price_tick_type, t.size_tick_type), Some(t.price), Some(t.size)),
            TickTypes::OptionComputation(_) => ("option_computation".into(), None, None),
            _ => ("other".into(), None, None),
        };
        Self { received_ns, conid, kind, price: price.filter(|v| v.is_finite()), size: size.filter(|v| v.is_finite()), payload: format!("{tick:?}") }
    }
}

fn write_partition(root: &Path, rows: &[Tick], part: &str) -> Result<PathBuf> {
    let day = rows[0].received_ns.div_euclid(DAY_NS);
    let dir = root.join(format!("day_since_epoch={day}"));
    fs::create_dir_all(&dir)?;
    let schema = Arc::new(Schema::new(vec![
        Field::new("received_ns", DataType::Int64, false),
        Field::new("conid", DataType::Int32, false),
        Field::new("kind", DataType::Utf8, false),
        Field::new("price", DataType::Float64, true),
        Field::new("size", DataType::Float64, true),
        Field::new("payload", DataType::Utf8, false),
    ]));
    let batch = RecordBatch::try_new(schema.clone(), vec![
        Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.received_ns))),
        Arc::new(Int32Array::from_iter_values(rows.iter().map(|r| r.conid))),
        Arc::new(StringArray::from_iter_values(rows.iter().map(|r| r.kind.as_str()))),
        Arc::new(Float64Array::from_iter(rows.iter().map(|r| r.price))),
        Arc::new(Float64Array::from_iter(rows.iter().map(|r| r.size))),
        Arc::new(StringArray::from_iter_values(rows.iter().map(|r| r.payload.as_str()))),
    ])?;
    let tmp = dir.join(format!("{part}.partial"));
    let final_path = dir.join(format!("{part}.parquet"));
    let file = OpenOptions::new().write(true).create_new(true).open(&tmp)?;
    let props = WriterProperties::builder().set_compression(Compression::ZSTD(Default::default())).build();
    let mut writer = ArrowWriter::try_new(file.try_clone()?, schema, Some(props))?;
    writer.write(&batch)?;
    writer.close()?;
    file.sync_all()?;
    // Publish without overwriting a previously committed shard.
    fs::hard_link(&tmp, &final_path)?;
    fs::remove_file(&tmp)?;
    File::open(&dir)?.sync_all()?;
    Ok(final_path)
}

fn ilp_string(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n").replace('\r', "\\r")
}

pub fn ilp(rows: &[Tick], part: &str) -> String {
    let mut body = String::new();
    for (index, r) in rows.iter().enumerate() {
        use std::fmt::Write;
        // Strings as fields, not unbounded symbols. Preserve original ns as LONG.
        write!(body, "ibkr_ticks conid={}i,received_ns={}i,kind=\"{}\",payload=\"{}\",shard=\"{}\",row_index={}i", r.conid, r.received_ns, ilp_string(&r.kind), ilp_string(&r.payload), part, index).unwrap();
        if let Some(v) = r.price { write!(body, ",price={v}").unwrap(); }
        if let Some(v) = r.size { write!(body, ",size={v}").unwrap(); }
        writeln!(body, " {}", r.received_ns).unwrap();
    }
    body
}

/// Write authoritative Bronze first. QuestDB is a derived, non-transactional
/// projection. Do not blindly retry an ambiguous HTTP write.
pub async fn flush(root: &Path, http: &reqwest::Client, rows: &mut Vec<Tick>) -> Result<()> {
    while !rows.is_empty() {
        let day = rows[0].received_ns.div_euclid(DAY_NS);
        let n = rows.iter().take_while(|r| r.received_ns.div_euclid(DAY_NS) == day).count();
        let part = format!("part-{}-{}", crate::now_ns()?, std::process::id());
        ensure!(n > 0, "empty shard");
        let path = write_partition(root, &rows[..n], &part)?;
        let body = ilp(&rows[..n], &part);
        rows.drain(..n);
        // Do not lose Bronze if the projection is unavailable. Alert via logs;
        // replay by shard + row_index after checking what QuestDB committed.
        match http.post("http://127.0.0.1:9000/write?precision=n").body(body).send().await.and_then(|r| r.error_for_status()) {
            Ok(_) => {},
            Err(e) => eprintln!("QuestDB projection failed for {}: {e}", path.display()),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ilp_preserves_receipt_time_and_escapes_payload() {
        let row = Tick { received_ns: 123, conid: 5, kind: "Bid".into(), price: Some(1.25), size: None, payload: "a\"b\\c\n".into() };
        let line = ilp(&[row], "part-1");
        assert!(line.contains("received_ns=123i"));
        assert!(line.contains("a\\\"b\\\\c\\n"));
        assert!(line.ends_with(" 123\n"));
    }
}
