//! Immutable archive partitions. Only published directories are consumer-visible.
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Feed {
    pub dataset: String,
    pub schema: String,
    pub stype: String,
    pub symbols: Vec<String>,
}

impl Feed {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            !self.dataset.is_empty() && !self.symbols.is_empty(),
            "empty feed"
        );
        for value in [&self.dataset, &self.schema, &self.stype]
            .into_iter()
            .chain(self.symbols.iter())
        {
            ensure!(
                !value.is_empty()
                    && value.len() <= 128
                    && value
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_')),
                "invalid feed identifier: {value}"
            );
        }
        ensure!(self.symbols.len() <= 100, "maximum 100 symbols per feed");
        ensure!(
            !self
                .symbols
                .iter()
                .any(|s| s.eq_ignore_ascii_case("ALL_SYMBOLS")),
            "explicit symbols required"
        );
        let mut sorted = self.symbols.clone();
        sorted.sort();
        sorted.dedup();
        ensure!(sorted.len() == self.symbols.len(), "duplicate symbols");
        Ok(())
    }

    pub fn id(&self) -> Result<String> {
        self.validate()?;
        let mut canonical = self.clone();
        canonical.symbols.sort();
        Ok(format!(
            "{:x}",
            Sha256::digest(serde_json::to_vec(&canonical)?)
        ))
    }
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Manifest {
    pub version: u32,
    pub feed: Feed,
    pub source: String,
    pub requested_start: String,
    pub requested_end: String,
    pub records: u64,
    pub termination: String,
    pub bytes: u64,
    pub sha256: String,
}

pub fn lock(dir: &Path) -> Result<File> {
    fs::create_dir_all(dir)?;
    let file = OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(dir.join(".lock"))?;
    fs2::FileExt::try_lock_exclusive(&file).context("archive already has a writer")?;
    Ok(file)
}

pub fn checksum(path: &Path) -> Result<(u64, String)> {
    let mut file = File::open(path)?;
    let mut hash = Sha256::new();
    let mut bytes = 0;
    let mut buffer = vec![0; 1024 * 1024];
    loop {
        let n = file.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        hash.update(&buffer[..n]);
        bytes += n as u64;
    }
    Ok((bytes, format!("{:x}", hash.finalize())))
}

pub fn sync_dir(path: &Path) -> Result<()> {
    #[cfg(unix)]
    File::open(path)?.sync_all()?;
    #[cfg(not(unix))]
    let _ = path;
    Ok(())
}

pub fn stage(parent: &Path) -> Result<PathBuf> {
    fs::create_dir_all(parent)?;
    Ok(tempfile::Builder::new()
        .prefix(".partial-")
        .tempdir_in(parent)?
        .keep())
}

pub fn publish(stage: &Path, final_dir: &Path, mut manifest: Manifest) -> Result<()> {
    ensure!(
        !final_dir.exists(),
        "partition already exists: {}",
        final_dir.display()
    );
    let data = stage.join("data.dbn.zst");
    File::open(&data)?.sync_all()?;
    (manifest.bytes, manifest.sha256) = checksum(&data)?;
    let mut file = File::create(stage.join("manifest.json"))?;
    serde_json::to_writer_pretty(&mut file, &manifest)?;
    file.write_all(b"\n")?;
    file.sync_all()?;
    sync_dir(stage)?;
    fs::rename(stage, final_dir)?;
    sync_dir(final_dir.parent().context("missing parent")?)?;
    Ok(())
}

pub fn verify(dir: &Path) -> Result<Manifest> {
    let manifest: Manifest = serde_json::from_reader(File::open(dir.join("manifest.json"))?)?;
    ensure!(manifest.version == 1, "unsupported manifest version");
    manifest.feed.validate()?;
    let (bytes, sha) = checksum(&dir.join("data.dbn.zst"))?;
    ensure!(
        bytes == manifest.bytes && sha == manifest.sha256,
        "archive checksum mismatch: {}",
        dir.display()
    );
    Ok(manifest)
}

pub fn atomic_text(path: &Path, text: &str) -> Result<()> {
    let dir = path.parent().context("missing parent")?;
    let mut temp = tempfile::NamedTempFile::new_in(dir)?;
    temp.write_all(text.as_bytes())?;
    temp.as_file().sync_all()?;
    temp.persist(path)?;
    sync_dir(dir)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn feed() -> Feed {
        Feed {
            dataset: "GLBX.MDP3".into(),
            schema: "mbp-1".into(),
            stype: "continuous".into(),
            symbols: vec!["ES.v.0".into(), "NQ.v.0".into()],
        }
    }
    #[test]
    fn feed_identity_is_order_independent() {
        let mut other = feed();
        other.symbols.reverse();
        assert_eq!(feed().id().unwrap(), other.id().unwrap());
        other.symbols.push("../bad".into());
        assert!(other.id().is_err());
    }
    #[test]
    fn publish_and_detect_corruption() {
        let root = tempfile::tempdir().unwrap();
        let partial = stage(root.path()).unwrap();
        fs::write(partial.join("data.dbn.zst"), b"fixture bytes").unwrap();
        let target = root.path().join("2025-01-01");
        let manifest = Manifest {
            version: 1,
            feed: feed(),
            source: "historical".into(),
            requested_start: "2025-01-01".into(),
            requested_end: "2025-01-02".into(),
            records: 1,
            termination: "download-complete".into(),
            bytes: 0,
            sha256: String::new(),
        };
        assert!(!target.exists());
        publish(&partial, &target, manifest).unwrap();
        assert_eq!(verify(&target).unwrap().records, 1);
        fs::write(target.join("data.dbn.zst"), b"damaged").unwrap();
        assert!(verify(&target).is_err());
    }
    #[test]
    fn exclusive_writer() {
        let root = tempfile::tempdir().unwrap();
        let first = lock(root.path()).unwrap();
        assert!(lock(root.path()).is_err());
        drop(first);
        assert!(lock(root.path()).is_ok());
    }
}
