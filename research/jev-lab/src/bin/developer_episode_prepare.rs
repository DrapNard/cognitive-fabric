//! Validate developer-agent episodes and split by repository identity.

use anyhow::{ensure, Context, Result};
use clap::Parser;
use cogfabric_jev_lab::developer_episode::{prepare, SplitManifest};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, OpenOptions},
    io::{Read, Write},
    path::PathBuf,
};

const MAX_DATASET_BYTES: usize = 256 * 1024 * 1024;

#[derive(Debug, Parser)]
#[command(about = "Validate and split developer-agent episodes by repository")]
struct Args {
    /// JSON dataset with schema_version=1, 2 or 3 and an episodes array.
    #[arg(long)]
    input: PathBuf,
    /// Output directory must be new or empty; files are never overwritten.
    #[arg(long)]
    output_dir: PathBuf,
    #[arg(long, default_value_t = 20261215)]
    seed: u64,
    #[arg(long, default_value_t = 0.8)]
    train_fraction: f64,
    #[arg(long, default_value_t = 0.1)]
    validation_fraction: f64,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let mut source = Vec::new();
    fs::File::open(&args.input)?
        .take(u64::try_from(MAX_DATASET_BYTES + 1)?)
        .read_to_end(&mut source)
        .context("Read episode dataset")?;
    ensure!(source.len() <= MAX_DATASET_BYTES, "dataset exceeds 256 MiB");
    let source_sha256 = format!("{:x}", Sha256::digest(&source));
    let prepared = prepare(
        &source,
        args.seed,
        args.train_fraction,
        args.validation_fraction,
    )?;
    fs::create_dir_all(&args.output_dir).context("Create output directory")?;
    for (name, dataset) in &prepared.datasets {
        write_new(
            &args.output_dir.join(format!("{name}.json")),
            &serde_json::to_vec_pretty(dataset)?,
        )?;
    }
    let manifest = SplitManifest {
        format_version: 1,
        seed: args.seed,
        train_fraction: args.train_fraction,
        validation_fraction: args.validation_fraction,
        test_fraction: 1.0 - args.train_fraction - args.validation_fraction,
        source_sha256,
        train_sha256: prepared.hashes["train"].clone(),
        validation_sha256: prepared.hashes["validation"].clone(),
        test_sha256: prepared.hashes["test"].clone(),
        episode_counts: prepared.episode_counts,
        repository_counts: prepared.repository_counts,
        repository_assignments: prepared.repository_assignments,
    };
    let manifest_bytes = serde_json::to_vec_pretty(&manifest)?;
    write_new(
        &args.output_dir.join("split-manifest.json"),
        &manifest_bytes,
    )?;
    println!("{}", String::from_utf8(manifest_bytes)?);
    Ok(())
}

fn write_new(path: &std::path::Path, bytes: &[u8]) -> Result<()> {
    let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(())
}
