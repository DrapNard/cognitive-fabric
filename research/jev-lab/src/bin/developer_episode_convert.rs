//! Convert prepared reference sources and Store-exported experiences, then split.

use anyhow::{ensure, Context, Result};
use clap::Parser;
use cogfabric_jev_lab::{
    developer_episode::prepare,
    developer_episode_conversion::{convert, ConversionProvenance},
};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    os::unix::fs::{DirBuilderExt, OpenOptionsExt},
    path::{Path, PathBuf},
};

const MAX_EXPERIENCE_EXPORT_BYTES: usize = 64 * 1024 * 1024;
const MAX_REPORT_BYTES: usize = 65_536;
const MAX_REFERENCE_CONTEXT_BYTES: usize = 2 * 1024 * 1024;
const MAX_ARTIFACT_BYTES: usize = 256_000;

#[derive(Debug, Parser)]
#[command(
    about = "Convert acquired reference sources and verified task experiences into disjoint episodes"
)]
struct Args {
    /// Existing prepared source bundle produced by `candidate prepare`.
    #[arg(long)]
    prepared_dir: PathBuf,
    /// SHA-256 of the exact `report.json` file.
    #[arg(long)]
    prepared_report_sha256: String,
    /// Store-produced file from `cogfabric-episode-export`.
    #[arg(long)]
    experiences: PathBuf,
    /// SHA-256 of the exact experience export file.
    #[arg(long)]
    experiences_sha256: String,
    /// New output directory; an existing path is refused.
    #[arg(long)]
    output_dir: PathBuf,
    #[arg(long, default_value_t = 20261216)]
    seed: u64,
    #[arg(long, default_value_t = 0.8)]
    train_fraction: f64,
    #[arg(long, default_value_t = 0.1)]
    validation_fraction: f64,
}

#[derive(Serialize)]
struct SplitManifest {
    format_version: u16,
    seed: u64,
    train_fraction: f64,
    validation_fraction: f64,
    test_fraction: f64,
    source_sha256: String,
    train_sha256: String,
    validation_sha256: String,
    test_sha256: String,
    episode_counts: std::collections::BTreeMap<String, usize>,
    repository_counts: std::collections::BTreeMap<String, usize>,
    repository_assignments: std::collections::BTreeMap<String, String>,
}

#[derive(Serialize)]
struct ConversionManifest {
    provenance: ConversionProvenance,
    converted_dataset_sha256: String,
    source_bytes: usize,
    held_out_split_files_read: bool,
    held_out_sources_copied: bool,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let report_bytes = read_bundle_file(&args.prepared_dir, "report.json", MAX_REPORT_BYTES)?;
    let context_bytes = read_bundle_file(
        &args.prepared_dir,
        "reference-context.json",
        MAX_REFERENCE_CONTEXT_BYTES,
    )?;
    let artifact_bytes = read_bundle_file(&args.prepared_dir, "artifact.md", MAX_ARTIFACT_BYTES)?;
    let experiences_bytes = read_regular(&args.experiences, MAX_EXPERIENCE_EXPORT_BYTES)?;
    let conversion = convert(
        &report_bytes,
        &context_bytes,
        &artifact_bytes,
        &experiences_bytes,
        &args.prepared_report_sha256,
        &args.experiences_sha256,
    )?;
    let dataset_bytes = serde_json::to_vec_pretty(&conversion.dataset)?;
    let source_sha256 = digest(&dataset_bytes);
    let prepared = prepare(
        &dataset_bytes,
        args.seed,
        args.train_fraction,
        args.validation_fraction,
    )?;
    fs::DirBuilder::new()
        .mode(0o700)
        .create(&args.output_dir)
        .context("Output directory must not already exist")?;
    write_new(&args.output_dir.join("episodes.json"), &dataset_bytes)?;
    for (name, dataset) in &prepared.datasets {
        write_new(
            &args.output_dir.join(format!("{name}.json")),
            &serde_json::to_vec_pretty(dataset)?,
        )?;
    }
    let split_manifest = SplitManifest {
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
    write_new(
        &args.output_dir.join("split-manifest.json"),
        &serde_json::to_vec_pretty(&split_manifest)?,
    )?;
    let conversion_manifest = ConversionManifest {
        provenance: conversion.provenance.clone(),
        converted_dataset_sha256: digest(&dataset_bytes),
        source_bytes: dataset_bytes.len(),
        held_out_split_files_read: false,
        held_out_sources_copied: false,
    };
    let conversion_manifest_bytes = serde_json::to_vec_pretty(&conversion_manifest)?;
    write_new(
        &args.output_dir.join("conversion-manifest.json"),
        &conversion_manifest_bytes,
    )?;
    File::open(&args.output_dir)?.sync_all()?;
    println!("{}", String::from_utf8(conversion_manifest_bytes)?);
    Ok(())
}

fn read_bundle_file(directory: &Path, name: &str, maximum: usize) -> Result<Vec<u8>> {
    let metadata = fs::symlink_metadata(directory)?;
    ensure!(
        metadata.is_dir() && !metadata.file_type().is_symlink(),
        "Prepared bundle must be a real directory"
    );
    read_regular(&directory.join(name), maximum)
}

fn read_regular(path: &Path, maximum: usize) -> Result<Vec<u8>> {
    let metadata = fs::symlink_metadata(path)?;
    ensure!(
        metadata.is_file() && !metadata.file_type().is_symlink(),
        "Input must be a regular non-symlink file"
    );
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(path)?;
    let mut bytes = Vec::new();
    file.take(u64::try_from(maximum)?.saturating_add(1))
        .read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() <= maximum,
        "{} exceeds byte limit",
        path.display()
    );
    Ok(bytes)
}

fn write_new(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW)
        .open(path)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(())
}

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
