//! cargo run --release -p tau-synthetic --example generate -- output 100 90 42
use std::{env, error::Error, fs, io::BufWriter, path::Path};
use tau_synthetic::{
    CsvExporter, Expiry, MarketConfig, MarketPath, PhysicalModel, PricingModel, Regime, Shock,
};

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = env::args().skip(1).collect();
    if args.len() != 4 {
        return Err("usage: generate OUTPUT_DIR PATHS STEPS SEED".into());
    }
    let output = Path::new(&args[0]);
    let paths: u64 = args[1].parse()?;
    let steps: u32 = args[2].parse()?;
    let seed: u64 = args[3].parse()?;
    if paths == 0 || !(30..=3650).contains(&steps) {
        return Err("paths must be positive; steps must be 30..=3650".into());
    }
    let mut base = MarketConfig {
        steps,
        expiries: Vec::new(),
        ..MarketConfig::default()
    };
    // New 90-day contracts list every 30 days. First three maturities overlap.
    base.expiries.extend([
        Expiry {
            listed_step: 0,
            expiry_step: 30,
        },
        Expiry {
            listed_step: 0,
            expiry_step: 60,
        },
    ]);
    for listed_step in (0..=steps).step_by(30) {
        base.expiries.push(Expiry {
            listed_step,
            expiry_step: listed_step + 90,
        });
    }
    base.validate()?;
    // Refuse to overwrite an existing experiment directory.
    fs::create_dir(output)?;
    let mut exporter = CsvExporter::new(
        BufWriter::new(fs::File::create(output.join("market.csv"))?),
        BufWriter::new(fs::File::create(output.join("quotes.csv"))?),
        BufWriter::new(fs::File::create(output.join("settlements.csv"))?),
    )?;
    fs::write(
        output.join("experiment.txt"),
        format!(
            "schema=1\ncrate_version={}\nseed={seed}\npaths={paths}\nscenario=path_id%4 (baseline, no Q variance shift, stressed regime, crash)\nbase_config={base:#?}\n",
            env!("CARGO_PKG_VERSION")
        ),
    )?;
    for path_id in 0..paths {
        let mut config = base.clone();
        // Explicit domain scenarios; not calibrated estimates. Do not expose path IDs
        // as model features: the scenario is deterministically assigned by ID.
        match path_id % 4 {
            1 => {
                config.pricing = PricingModel {
                    variance_shift: 0.0,
                    jump_intensity: 0.0,
                    ..config.pricing
                }
            }
            2 => config.regimes.push(Regime {
                start_step: steps / 2,
                model: PhysicalModel {
                    long_run_variance: 0.16,
                    vol_of_vol: 0.6,
                    ..config.physical
                },
            }),
            3 => config.shocks.push(Shock {
                step: steps / 2,
                log_return: -0.20,
                variance_add: 0.15,
            }),
            _ => {}
        }
        let mut path = MarketPath::new(config, seed, path_id)?;
        while let Some(frame) = path.next_frame()? {
            exporter.write_frame(&frame)?;
        }
    }
    exporter.flush()?;
    fs::write(output.join("COMPLETE"), "All paths written.\n")?;
    println!("Wrote {paths} paths to {}", output.display());
    Ok(())
}
