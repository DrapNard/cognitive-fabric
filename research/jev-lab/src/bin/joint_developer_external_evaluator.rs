//! Standalone CPU comparison against a separately supplied held-out suite.

use anyhow::{ensure, Context, Result};
use clap::Parser;
use cogfabric_jev_lab::joint_developer_evaluation::{
    evaluate_external_comparison, MAX_DATASET_BYTES, MAX_REPORT_BYTES, MAX_SPLIT_MANIFEST_BYTES,
};
use cogfabric_jev_model::joint_developer::MAX_ARTIFACT_BYTES;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{
    fs::{self, OpenOptions},
    io::{Read, Write},
    os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt},
    path::{Path, PathBuf},
};

#[derive(Debug, Parser)]
#[command(
    about = "Compare exact native developer artifacts on a separately supplied test suite; provenance claims remain unverified and the result is not promotion authority"
)]
struct Args {
    #[arg(long)]
    artifact: PathBuf,
    #[arg(long)]
    artifact_sha256: String,
    #[arg(long)]
    baseline_artifact: PathBuf,
    #[arg(long)]
    baseline_artifact_sha256: String,
    #[arg(long)]
    test_dataset: PathBuf,
    #[arg(long)]
    test_dataset_sha256: String,
    #[arg(long)]
    suite_manifest: PathBuf,
    #[arg(long)]
    suite_manifest_sha256: String,
    /// Must be a new path; report is written mode 0400 after creation.
    #[arg(long)]
    report: PathBuf,
}

#[derive(Serialize)]
struct Summary<'a> {
    evaluation_kind: &'a str,
    independent_evaluation: bool,
    suite_input_mode: &'a str,
    provenance_status: &'a str,
    suite_id: &'a str,
    suite_revision: &'a str,
    suite_dataset_sha256: &'a str,
    suite_manifest_sha256: &'a str,
    evaluator_sha256: &'a str,
    no_regression_passed: bool,
    improvement_passed: bool,
    candidate_artifact_sha256: &'a str,
    baseline_artifact_sha256: &'a str,
    candidate_exact_target_accuracy: f64,
    baseline_exact_target_accuracy: f64,
    exact_target_accuracy_delta: f64,
    candidate_byte_token_accuracy: f64,
    baseline_byte_token_accuracy: f64,
    byte_token_accuracy_delta: f64,
    candidate_inference_wall_time_ms: u64,
    baseline_inference_wall_time_ms: u64,
    inference_wall_time_ms_delta: i64,
    process_peak_rss_kib_delta: Option<i64>,
    report_sha256: String,
    report: &'a Path,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let artifact = read_regular(&args.artifact, MAX_ARTIFACT_BYTES)?;
    let baseline_artifact = read_regular(&args.baseline_artifact, MAX_ARTIFACT_BYTES)?;
    let dataset = read_regular(&args.test_dataset, MAX_DATASET_BYTES)?;
    let manifest = read_regular(&args.suite_manifest, MAX_SPLIT_MANIFEST_BYTES)?;
    for (name, bytes, expected) in [
        (
            "candidate artifact",
            artifact.as_slice(),
            args.artifact_sha256.as_str(),
        ),
        (
            "baseline artifact",
            baseline_artifact.as_slice(),
            args.baseline_artifact_sha256.as_str(),
        ),
        (
            "external test dataset",
            dataset.as_slice(),
            args.test_dataset_sha256.as_str(),
        ),
        (
            "external suite manifest",
            manifest.as_slice(),
            args.suite_manifest_sha256.as_str(),
        ),
    ] {
        ensure!(
            is_sha256(expected) && sha256(bytes) == expected,
            "{name} bytes do not match the supplied SHA-256 pin"
        );
    }
    let evaluator_sha256 = sha256(&fs::read(std::env::current_exe()?)?);
    let report = evaluate_external_comparison(
        &artifact,
        &baseline_artifact,
        &dataset,
        &manifest,
        &evaluator_sha256,
    )?;
    let report_bytes = serde_json::to_vec_pretty(&report)?;
    ensure!(
        report_bytes.len() <= MAX_REPORT_BYTES,
        "external comparison report exceeds byte limit"
    );
    write_new_private(&args.report, &report_bytes)?;
    println!(
        "{}",
        serde_json::to_string_pretty(&Summary {
            evaluation_kind: report.evaluation_kind,
            independent_evaluation: report.independent_evaluation,
            suite_input_mode: report.suite_input_mode,
            provenance_status: report.provenance_status,
            suite_id: &report.suite_id,
            suite_revision: &report.suite_revision,
            suite_dataset_sha256: &report.suite_dataset_sha256,
            suite_manifest_sha256: &report.suite_manifest_sha256,
            evaluator_sha256: &report.evaluator_sha256,
            no_regression_passed: report.no_regression_passed,
            improvement_passed: report.improvement_passed,
            candidate_artifact_sha256: &report.candidate.artifact_sha256,
            baseline_artifact_sha256: &report.baseline.artifact_sha256,
            candidate_exact_target_accuracy: report.candidate.exact_target_accuracy,
            baseline_exact_target_accuracy: report.baseline.exact_target_accuracy,
            exact_target_accuracy_delta: report.exact_target_accuracy_delta,
            candidate_byte_token_accuracy: report.candidate.byte_token_accuracy,
            baseline_byte_token_accuracy: report.baseline.byte_token_accuracy,
            byte_token_accuracy_delta: report.byte_token_accuracy_delta,
            candidate_inference_wall_time_ms: report.candidate.inference_wall_time_ms,
            baseline_inference_wall_time_ms: report.baseline.inference_wall_time_ms,
            inference_wall_time_ms_delta: report.inference_wall_time_ms_delta,
            process_peak_rss_kib_delta: report.process_peak_rss_kib_delta,
            report_sha256: sha256(&report_bytes),
            report: &args.report,
        })?
    );
    Ok(())
}

fn read_regular(path: &Path, max_bytes: usize) -> Result<Vec<u8>> {
    let mut file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(path)
        .with_context(|| format!("Open input {}", path.display()))?;
    let metadata = file.metadata()?;
    ensure!(
        metadata.is_file() && metadata.nlink() == 1,
        "input must be a regular, singly linked file"
    );
    let mut bytes = Vec::new();
    Read::by_ref(&mut file)
        .take(u64::try_from(max_bytes)?.saturating_add(1))
        .read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() <= max_bytes,
        "{} exceeds byte limit",
        path.display()
    );
    Ok(bytes)
}

fn write_new_private(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(path)
        .with_context(|| format!("Create report {}", path.display()))?;
    file.write_all(bytes)?;
    file.sync_all()?;
    file.set_permissions(fs::Permissions::from_mode(0o400))?;
    file.sync_all()?;
    Ok(())
}

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn is_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}
