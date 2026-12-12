//! Separate process for scoring a pinned Noesis Solver artifact on a frozen
//! input-only Maze snapshot. This is a task-level functional check, not a
//! neural safety evaluation or proof of semantically independent data.

use anyhow::{ensure, Result};
use clap::{Parser, Subcommand};
use cogfabric_jev_lab::noesis_maze_snapshot::{
    evaluate_bundle, evaluator_binary_sha256, read_regular_file, read_snapshot, EVALUATOR_ID,
    EVALUATOR_REVISION, MAX_SNAPSHOT_BYTES,
};
use cogfabric_jev_model::MAX_ARTIFACT_BYTES;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{
    fs,
    os::unix::fs::{OpenOptionsExt, PermissionsExt},
    path::PathBuf,
};

#[derive(Parser)]
#[command(
    name = "noesis-solver-evaluator",
    about = "Evaluate a native Solver artifact on a frozen maze snapshot"
)]
struct Args {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Print the supported evaluator contract.
    Describe,
    /// Score one bundle against the exact snapshot whose hash is pinned here.
    Evaluate {
        #[arg(long)]
        artifact_bundle: PathBuf,
        #[arg(long)]
        artifact_sha256: String,
        #[arg(long)]
        snapshot: PathBuf,
        #[arg(long)]
        snapshot_sha256: String,
        /// Must be a new path; the report is never overwritten.
        #[arg(long)]
        report: PathBuf,
    },
}

#[derive(Serialize)]
struct Descriptor {
    format_version: u16,
    evaluator_id: &'static str,
    evaluator_revision: &'static str,
    architecture_id: &'static str,
    architecture_revision: &'static str,
    role: &'static str,
    artifact_format_version: u16,
    snapshot_format_version: u16,
    device: &'static str,
    max_snapshot_bytes: usize,
    max_artifact_bytes: usize,
}

fn main() -> Result<()> {
    match Args::parse().command {
        Command::Describe => {
            println!(
                "{}",
                serde_json::to_string_pretty(&Descriptor {
                    format_version: 1,
                    evaluator_id: EVALUATOR_ID,
                    evaluator_revision: EVALUATOR_REVISION,
                    architecture_id: "jev.arche.modular_noesis/v2",
                    architecture_revision: "2",
                    role: "solver",
                    artifact_format_version: 2,
                    snapshot_format_version: 1,
                    device: "flex-cpu",
                    max_snapshot_bytes: MAX_SNAPSHOT_BYTES,
                    max_artifact_bytes: MAX_ARTIFACT_BYTES,
                })?
            );
        }
        Command::Evaluate {
            artifact_bundle,
            artifact_sha256,
            snapshot,
            snapshot_sha256,
            report,
        } => {
            ensure!(is_sha256(&artifact_sha256), "Invalid artifact SHA-256 pin");
            ensure!(is_sha256(&snapshot_sha256), "Invalid snapshot SHA-256 pin");
            let artifact = read_regular_file(&artifact_bundle, MAX_ARTIFACT_BYTES + 32 * 1024)?;
            ensure!(
                sha256(&artifact) == artifact_sha256,
                "Artifact bundle does not match the pinned SHA-256"
            );
            let (snapshot, _snapshot_bytes, observed_snapshot_sha256) = read_snapshot(&snapshot)?;
            ensure!(
                observed_snapshot_sha256 == snapshot_sha256,
                "Maze snapshot does not match the pinned SHA-256"
            );
            let evaluator_sha256 = evaluator_binary_sha256()?;
            let evaluation = evaluate_bundle(
                &snapshot,
                &snapshot_sha256,
                &artifact,
                &artifact_sha256,
                &evaluator_sha256,
            )?;
            let report_bytes = serde_json::to_vec_pretty(&evaluation)?;
            ensure!(
                report_bytes.len() <= 2_000_000,
                "Evaluation report exceeds byte limit"
            );
            let mut output = fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
                .open(&report)?;
            use std::io::Write;
            output.write_all(&report_bytes)?;
            output.sync_all()?;
            output.set_permissions(fs::Permissions::from_mode(0o400))?;
            output.sync_all()?;
            let report_sha256 = sha256(&report_bytes);
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "evaluator_id": EVALUATOR_ID,
                    "evaluator_revision": EVALUATOR_REVISION,
                    "evaluator_sha256": evaluator_sha256,
                    "artifact_sha256": artifact_sha256,
                    "snapshot_sha256": snapshot_sha256,
                    "report_sha256": report_sha256,
                    "report_bytes": report_bytes.len(),
                    "metric_name": evaluation.metric_name,
                    "metric_value": evaluation.metric_value,
                    "independent_evaluation": evaluation.independent_evaluation,
                }))?
            );
        }
    }
    Ok(())
}

fn is_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
