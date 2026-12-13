//! Separate process for scoring a pinned native Solver→Critic pair on a frozen
//! Maze snapshot. This is a task-level functional check, not neural safety.

use anyhow::{ensure, Result};
use clap::{Parser, Subcommand};
use cogfabric_jev_lab::noesis_maze_snapshot::MAX_SNAPSHOT_BYTES;
use cogfabric_jev_lab::noesis_pair_evaluation::{
    evaluate_pair_bundle, EVALUATOR_ID, EVALUATOR_REVISION, MAX_EVALUATION_REPORT_BYTES,
    MAX_PAIR_BUNDLE_BYTES, MAX_PAIR_EVALUATION_CASES,
};
use cogfabric_jev_model::{
    modular_noesis::{MODULAR_NOESIS_BIDIRECTIONAL_PAIR_SCHEMA_ID, MODULAR_NOESIS_PAIR_SCHEMA_ID},
    MAX_ARTIFACT_BYTES,
};
use serde::Serialize;
use std::{
    fs,
    os::unix::fs::{OpenOptionsExt, PermissionsExt},
    path::PathBuf,
};

#[derive(Parser)]
#[command(
    name = "noesis-pair-evaluator",
    about = "Evaluate a native Solver/Critic pair on a frozen maze snapshot"
)]
struct Args {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Print the supported evaluator contract.
    Describe,
    /// Score one pinned pair bundle against a frozen held-out snapshot.
    Evaluate {
        #[arg(long)]
        pair_bundle: PathBuf,
        #[arg(long)]
        pair_bundle_sha256: String,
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
    pair_bundle_format_version: u16,
    pair_contract_versions: [u16; 2],
    pair_contract_schemas: [&'static str; 2],
    architecture_id: &'static str,
    architecture_revision: &'static str,
    roles: [&'static str; 2],
    snapshot_format_version: u16,
    device: &'static str,
    max_pair_bundle_bytes: usize,
    max_role_artifact_bytes: usize,
    max_snapshot_bytes: usize,
    max_evaluation_cases: usize,
    max_report_bytes: usize,
    independent_evaluation: bool,
}

fn main() -> Result<()> {
    match Args::parse().command {
        Command::Describe => println!(
            "{}",
            serde_json::to_string_pretty(&Descriptor {
                format_version: 2,
                evaluator_id: EVALUATOR_ID,
                evaluator_revision: EVALUATOR_REVISION,
                pair_bundle_format_version: 1,
                pair_contract_versions: [1, 2],
                pair_contract_schemas: [
                    MODULAR_NOESIS_PAIR_SCHEMA_ID,
                    MODULAR_NOESIS_BIDIRECTIONAL_PAIR_SCHEMA_ID,
                ],
                architecture_id: "jev.arche.modular_noesis/v2",
                architecture_revision: "2",
                roles: ["solver", "critic"],
                snapshot_format_version: 1,
                device: "flex-cpu",
                max_pair_bundle_bytes: MAX_PAIR_BUNDLE_BYTES,
                max_role_artifact_bytes: MAX_ARTIFACT_BYTES,
                max_snapshot_bytes: MAX_SNAPSHOT_BYTES,
                max_evaluation_cases: MAX_PAIR_EVALUATION_CASES,
                max_report_bytes: MAX_EVALUATION_REPORT_BYTES,
                independent_evaluation: false,
            })?
        ),
        Command::Evaluate {
            pair_bundle,
            pair_bundle_sha256,
            snapshot,
            snapshot_sha256,
            report,
        } => {
            let (evaluation, summary, report_bytes) = evaluate_pair_bundle(
                &snapshot,
                &snapshot_sha256,
                &pair_bundle,
                &pair_bundle_sha256,
            )?;
            ensure!(
                report_bytes.len() <= MAX_EVALUATION_REPORT_BYTES,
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
            ensure!(
                evaluation.pair_bundle_sha256 == summary.pair_bundle_sha256,
                "Pair report identity changed during serialization"
            );
            println!("{}", serde_json::to_string_pretty(&summary)?);
        }
    }
    Ok(())
}
