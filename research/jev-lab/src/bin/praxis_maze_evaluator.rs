//! Standalone CPU evaluator for the fixed Praxis maze-dispatch snapshot.

use anyhow::{ensure, Result};
use clap::{Parser, Subcommand};
use cogfabric_jev_lab::praxis_maze_evaluation::{
    evaluate_files, read_regular, write_movingai_snapshot, write_snapshot, DEFAULT_MOVINGAI_CASES,
    MAX_EVALUATOR_BYTES, MAX_MOVINGAI_CASES, MAX_REPORT_BYTES,
};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{
    fs,
    os::unix::fs::{OpenOptionsExt, PermissionsExt},
    path::PathBuf,
};

#[derive(Parser)]
#[command(
    name = "praxis-maze-evaluator",
    about = "Evaluate a native Praxis maze dispatcher"
)]
struct Args {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Create the fixed input-only held-out snapshot at a new path.
    Snapshot {
        #[arg(long)]
        output: PathBuf,
    },
    /// Create a provenance-pinned 4x4 input snapshot from Moving AI room data.
    SnapshotMovingAi {
        #[arg(long)]
        map: PathBuf,
        #[arg(long)]
        scenarios: PathBuf,
        #[arg(long)]
        output: PathBuf,
        /// Number of accepted local scenarios to take, in source order.
        #[arg(long, default_value_t = DEFAULT_MOVINGAI_CASES)]
        cases: usize,
    },
    /// Evaluate an exact artifact bundle against the fixed snapshot.
    Evaluate {
        #[arg(long)]
        artifact_bundle: PathBuf,
        #[arg(long)]
        artifact_sha256: String,
        #[arg(long)]
        snapshot: PathBuf,
        #[arg(long)]
        snapshot_sha256: String,
        /// The report is written only to a new path.
        #[arg(long)]
        report: PathBuf,
    },
}

#[derive(Serialize)]
struct Summary<'a> {
    report_sha256: String,
    report_bytes: usize,
    evaluator_sha256: &'a str,
    artifact_sha256: &'a str,
    snapshot_sha256: &'a str,
    cases: u32,
    teacher_matches: u32,
    feasible_dispatches: u32,
    metric_value: f64,
    feasibility_rate: f64,
    independent_evaluation: bool,
}

fn main() -> Result<()> {
    match Args::parse().command {
        Command::Snapshot { output } => {
            let sha256 = write_snapshot(&output)?;
            println!("{{\"snapshot_sha256\":\"{sha256}\"}}");
        }
        Command::SnapshotMovingAi {
            map,
            scenarios,
            output,
            cases,
        } => {
            ensure!(
                cases <= MAX_MOVINGAI_CASES,
                "case count exceeds the Moving AI snapshot limit"
            );
            let sha256 = write_movingai_snapshot(&map, &scenarios, &output, cases)?;
            println!("{{\"snapshot_sha256\":\"{sha256}\",\"cases\":{cases}}}");
        }
        Command::Evaluate {
            artifact_bundle,
            artifact_sha256,
            snapshot,
            snapshot_sha256,
            report,
        } => {
            let executable = std::env::current_exe()?;
            let executable_bytes = read_regular(&executable, MAX_EVALUATOR_BYTES)?;
            let (evaluation, report_bytes) = evaluate_files(
                &artifact_bundle,
                &artifact_sha256,
                &snapshot,
                &snapshot_sha256,
                &executable_bytes,
            )?;
            ensure!(
                report_bytes.len() <= MAX_REPORT_BYTES,
                "evaluation report exceeds byte limit"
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
            let report_sha256 = format!("{:x}", Sha256::digest(&report_bytes));
            let summary = Summary {
                report_sha256,
                report_bytes: report_bytes.len(),
                evaluator_sha256: &evaluation.evaluator_sha256,
                artifact_sha256: &evaluation.artifact_sha256,
                snapshot_sha256: &evaluation.snapshot_sha256,
                cases: evaluation.cases,
                teacher_matches: evaluation.teacher_matches,
                feasible_dispatches: evaluation.feasible_dispatches,
                metric_value: evaluation.metric_value,
                feasibility_rate: evaluation.feasibility_rate,
                independent_evaluation: evaluation.independent_evaluation,
            };
            println!("{}", serde_json::to_string_pretty(&summary)?);
        }
    }
    Ok(())
}
