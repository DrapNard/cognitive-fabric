//! Score a pinned native waypoint Planner artifact in a separate process.

use anyhow::{ensure, Result};
use clap::{Parser, Subcommand};
use cogfabric_jev_lab::noesis_waypoint_planner_snapshot::{
    evaluate_bundle, evaluator_binary_sha256, generate_snapshot, read_regular_file, read_snapshot,
    sha256, write_new_snapshot, EVALUATOR_ID, EVALUATOR_REVISION, MAX_SNAPSHOT_BYTES,
};
use cogfabric_jev_model::{
    modular_noesis::{MODULAR_NOESIS_ARCHITECTURE_ID, MODULAR_NOESIS_ARTIFACT_VERSION},
    waypoint6x6_schema::{
        WAYPOINT6X6_CANDIDATE_WIDTH, WAYPOINT6X6_HIDDEN_WIDTH, WAYPOINT6X6_MESSAGE_WIDTH,
        WAYPOINT6X6_OBSERVATION_WIDTH, WAYPOINT6X6_OUTPUT_WIDTH, WAYPOINT6X6_PLANNER_SCHEMA_ID,
    },
    MAX_ARTIFACT_BYTES,
};
use serde::Serialize;
use std::{
    fs,
    io::Write,
    os::unix::fs::{OpenOptionsExt, PermissionsExt},
    path::PathBuf,
};

#[derive(Parser)]
#[command(about = "Evaluate a native waypoint Planner artifact on a frozen snapshot")]
struct Args {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    Describe,
    CreateSnapshot {
        #[arg(long)]
        seed: u64,
        #[arg(long)]
        cases: usize,
        /// Must be a new path; snapshots are never overwritten.
        #[arg(long)]
        output: PathBuf,
    },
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
    task_schema_id: &'static str,
    role: &'static str,
    artifact_format_version: u16,
    observation_width: usize,
    candidate_width: usize,
    hidden_width: usize,
    message_width: usize,
    output_width: usize,
    snapshot_format_version: u16,
    device: &'static str,
    max_snapshot_bytes: usize,
    max_artifact_bytes: usize,
}

fn main() -> Result<()> {
    match Args::parse().command {
        Command::Describe => println!(
            "{}",
            serde_json::to_string_pretty(&Descriptor {
                format_version: 1,
                evaluator_id: EVALUATOR_ID,
                evaluator_revision: EVALUATOR_REVISION,
                architecture_id: MODULAR_NOESIS_ARCHITECTURE_ID,
                architecture_revision: "2",
                task_schema_id: WAYPOINT6X6_PLANNER_SCHEMA_ID,
                role: "planner",
                artifact_format_version: MODULAR_NOESIS_ARTIFACT_VERSION,
                observation_width: WAYPOINT6X6_OBSERVATION_WIDTH,
                candidate_width: WAYPOINT6X6_CANDIDATE_WIDTH,
                hidden_width: WAYPOINT6X6_HIDDEN_WIDTH,
                message_width: WAYPOINT6X6_MESSAGE_WIDTH,
                output_width: WAYPOINT6X6_OUTPUT_WIDTH,
                snapshot_format_version: 1,
                device: "flex-cpu",
                max_snapshot_bytes: MAX_SNAPSHOT_BYTES,
                max_artifact_bytes: MAX_ARTIFACT_BYTES,
            })?
        ),
        Command::CreateSnapshot {
            seed,
            cases,
            output,
        } => {
            let snapshot = generate_snapshot(seed, cases)?;
            let (bytes, snapshot_sha256) = write_new_snapshot(&output, &snapshot)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "snapshot_sha256": snapshot_sha256,
                    "snapshot_bytes": bytes,
                    "cases": cases,
                    "split": "held_out_test",
                    "generator_id": "jev_lab.noesis_waypoint_planner_snapshot",
                    "generator_revision": "1"
                }))?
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
                "Planner snapshot does not match the pinned SHA-256"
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
            output.write_all(&report_bytes)?;
            output.sync_all()?;
            output.set_permissions(fs::Permissions::from_mode(0o400))?;
            output.sync_all()?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "evaluator_id": EVALUATOR_ID,
                    "evaluator_revision": EVALUATOR_REVISION,
                    "evaluator_sha256": evaluator_sha256,
                    "artifact_sha256": artifact_sha256,
                    "snapshot_sha256": snapshot_sha256,
                    "report_sha256": sha256(&report_bytes),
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
