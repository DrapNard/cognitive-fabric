//! Standalone CPU comparison evaluator for pinned joint developer artifacts.

use anyhow::{ensure, Context, Result};
use clap::Parser;
use cogfabric_jev_lab::joint_developer_evaluation::{
    evaluate_comparison, MAX_DATASET_BYTES, MAX_REPORT_BYTES, MAX_SPLIT_MANIFEST_BYTES,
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
    about = "Compare a joint developer candidate with an exact baseline on the same held-out split; this is not an independent neural safety evaluation"
)]
struct Args {
    #[arg(long)]
    artifact: PathBuf,
    #[arg(long)]
    artifact_sha256: String,
    /// Exact baseline artifact scored on the same held-out split.
    #[arg(long)]
    baseline_artifact: PathBuf,
    #[arg(long)]
    baseline_artifact_sha256: String,
    #[arg(long)]
    train_split: PathBuf,
    #[arg(long)]
    train_split_sha256: String,
    #[arg(long)]
    validation_split: PathBuf,
    #[arg(long)]
    validation_split_sha256: String,
    #[arg(long)]
    test_split: PathBuf,
    #[arg(long)]
    test_split_sha256: String,
    #[arg(long)]
    split_manifest: PathBuf,
    #[arg(long)]
    split_manifest_sha256: String,
    /// Must be a new path; the report is written private and read-only.
    #[arg(long)]
    report: PathBuf,
}

#[derive(Serialize)]
struct Summary<'a> {
    evaluation_kind: &'a str,
    independent_evaluation: bool,
    no_regression_passed: bool,
    acceptance_passed: bool,
    evaluator_id: &'a str,
    evaluator_sha256: &'a str,
    artifact_sha256: &'a str,
    dataset_sha256: &'a str,
    train_dataset_sha256: &'a str,
    validation_dataset_sha256: &'a str,
    split_manifest_sha256: &'a str,
    report_sha256: String,
    episodes: usize,
    turns: usize,
    exact_target_accuracy: f64,
    byte_token_accuracy: f64,
    baseline_artifact_sha256: &'a str,
    baseline_exact_target_accuracy: f64,
    baseline_byte_token_accuracy: f64,
    exact_target_accuracy_delta: f64,
    byte_token_accuracy_delta: f64,
    candidate_evaluation_wall_time_ms: u64,
    baseline_evaluation_wall_time_ms: u64,
    candidate_generated_byte_tokens: usize,
    baseline_generated_byte_tokens: usize,
    generated_byte_tokens_delta: i64,
    evaluation_wall_time_ms_delta: i64,
    candidate_process_peak_rss_kib: Option<u64>,
    baseline_process_peak_rss_kib: Option<u64>,
    process_peak_rss_kib_delta: Option<i64>,
    generated_byte_tokens_per_second_delta: Option<f64>,
    device: &'a str,
    praxis_action_accuracy: Option<f64>,
    noesis_candidate_accuracy: Option<f64>,
    noesis_control_accuracy: Option<f64>,
    report: &'a Path,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let artifact = read_regular(&args.artifact, MAX_ARTIFACT_BYTES)?;
    let baseline_artifact = read_regular(&args.baseline_artifact, MAX_ARTIFACT_BYTES)?;
    let train_dataset = read_regular(&args.train_split, MAX_DATASET_BYTES)?;
    let validation_dataset = read_regular(&args.validation_split, MAX_DATASET_BYTES)?;
    let dataset = read_regular(&args.test_split, MAX_DATASET_BYTES)?;
    let manifest = read_regular(&args.split_manifest, MAX_SPLIT_MANIFEST_BYTES)?;
    for (name, bytes, expected) in [
        (
            "artifact",
            artifact.as_slice(),
            args.artifact_sha256.as_str(),
        ),
        (
            "baseline artifact",
            baseline_artifact.as_slice(),
            args.baseline_artifact_sha256.as_str(),
        ),
        (
            "train split",
            train_dataset.as_slice(),
            args.train_split_sha256.as_str(),
        ),
        (
            "validation split",
            validation_dataset.as_slice(),
            args.validation_split_sha256.as_str(),
        ),
        (
            "test split",
            dataset.as_slice(),
            args.test_split_sha256.as_str(),
        ),
        (
            "split manifest",
            manifest.as_slice(),
            args.split_manifest_sha256.as_str(),
        ),
    ] {
        ensure!(
            is_sha256(expected) && sha256(bytes) == expected,
            "{name} bytes do not match the supplied SHA-256 pin"
        );
    }
    let evaluator_binary = fs::read(std::env::current_exe()?)?;
    let evaluator_sha256 = sha256(&evaluator_binary);
    let report = evaluate_comparison(
        &artifact,
        &baseline_artifact,
        &train_dataset,
        &validation_dataset,
        &dataset,
        &manifest,
        &evaluator_sha256,
        "standalone_rust_binary",
    )?;
    let report_bytes = serde_json::to_vec_pretty(&report)?;
    ensure!(
        report_bytes.len() <= MAX_REPORT_BYTES,
        "report exceeds byte limit"
    );
    write_new_private(&args.report, &report_bytes)?;
    println!(
        "{}",
        serde_json::to_string_pretty(&Summary {
            evaluation_kind: report.evaluation_kind,
            independent_evaluation: report.independent_evaluation,
            no_regression_passed: report.no_regression.passed,
            acceptance_passed: report.acceptance.passed,
            evaluator_id: report.candidate.evaluator_id,
            evaluator_sha256: &report.candidate.evaluator_sha256,
            artifact_sha256: &report.candidate.artifact_sha256,
            dataset_sha256: &report.candidate.dataset_sha256,
            train_dataset_sha256: &report.candidate.train_dataset_sha256,
            validation_dataset_sha256: &report.candidate.validation_dataset_sha256,
            split_manifest_sha256: &report.candidate.split_manifest_sha256,
            report_sha256: sha256(&report_bytes),
            episodes: report.candidate.episodes,
            turns: report.candidate.turns,
            exact_target_accuracy: report.candidate.exact_target_accuracy,
            byte_token_accuracy: report.candidate.byte_token_accuracy,
            baseline_artifact_sha256: &report.baseline.artifact_sha256,
            baseline_exact_target_accuracy: report.baseline.exact_target_accuracy,
            baseline_byte_token_accuracy: report.baseline.byte_token_accuracy,
            exact_target_accuracy_delta: report.deltas.exact_target_accuracy,
            byte_token_accuracy_delta: report.deltas.byte_token_accuracy,
            candidate_evaluation_wall_time_ms: report.candidate.evaluation_wall_time_ms,
            baseline_evaluation_wall_time_ms: report.baseline.evaluation_wall_time_ms,
            candidate_generated_byte_tokens: report.candidate.generated_byte_tokens,
            baseline_generated_byte_tokens: report.baseline.generated_byte_tokens,
            generated_byte_tokens_delta: report.cost_deltas.generated_byte_tokens,
            evaluation_wall_time_ms_delta: report.cost_deltas.evaluation_wall_time_ms,
            candidate_process_peak_rss_kib: report.candidate.process_peak_rss_kib,
            baseline_process_peak_rss_kib: report.baseline.process_peak_rss_kib,
            process_peak_rss_kib_delta: report.cost_deltas.process_peak_rss_kib,
            generated_byte_tokens_per_second_delta: report
                .cost_deltas
                .generated_byte_tokens_per_second,
            device: report.device,
            praxis_action_accuracy: report.candidate.praxis_action.accuracy,
            noesis_candidate_accuracy: report.candidate.noesis_candidate.accuracy,
            noesis_control_accuracy: report.candidate.noesis_control.accuracy,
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
