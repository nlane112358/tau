use anyhow::Result;
use clap::Parser;
use std::path::PathBuf;

#[derive(Parser)]
#[command(about = "Check the manifest and SHA-256 checksum of one archive partition")]
struct Args {
    partition: PathBuf,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let manifest = tau_data::verify(&args.partition)?;
    println!(
        "Verified {} bytes, {} recorded messages, source={}, termination={}",
        manifest.bytes, manifest.records, manifest.source, manifest.termination
    );
    Ok(())
}
