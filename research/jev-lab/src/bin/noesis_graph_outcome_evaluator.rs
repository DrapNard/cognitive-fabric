//! Compare graph Solver, Solver/Critic, and Praxis-selected routes on a frozen
//! external Moving AI map/scenario snapshot.

use anyhow::{ensure, Result};
use clap::{Args as ClapArgs, Parser, Subcommand, ValueEnum};
use cogfabric_jev_lab::{
    noesis_graph_outcome_evaluation::{evaluate, EVALUATOR_ID, EVALUATOR_REVISION},
    noesis_graph_outcome_snapshot::MAX_SNAPSHOT_BYTES,
};
use cogfabric_jev_model::{
    encode_jev_artifact_bundle, modular_noesis::encode_artifact_bundle, MAX_ARTIFACT_BYTES,
};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{Read, Write},
    os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt},
    path::{Path, PathBuf},
};

#[derive(Parser)]
#[command(about = "Outcome-evaluate native graph routes on a frozen Moving AI snapshot")]
struct Args {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    Describe,
    Bundle(Box<BundleArgs>),
    Evaluate(Box<EvaluateArgs>),
}

#[derive(Clone, Copy, ValueEnum)]
enum BundleKind {
    ModularNoesis,
    Jev,
}

#[derive(ClapArgs)]
struct BundleArgs {
    #[arg(long, value_enum)]
    kind: BundleKind,
    #[arg(long)]
    manifest: PathBuf,
    #[arg(long)]
    checkpoint: PathBuf,
    /// Must be a new path; the bundle is written private and read-only.
    #[arg(long)]
    output: PathBuf,
}

#[derive(ClapArgs)]
struct EvaluateArgs {
    #[arg(long)]
    snapshot: PathBuf,
    #[arg(long)]
    snapshot_sha256: String,
    #[arg(long)]
    solver_bundle: PathBuf,
    #[arg(long)]
    solver_sha256: String,
    #[arg(long)]
    pair_solver_bundle: PathBuf,
    #[arg(long)]
    pair_solver_sha256: String,
    #[arg(long)]
    critic_bundle: PathBuf,
    #[arg(long)]
    critic_sha256: String,
    #[arg(long)]
    pair_contract: PathBuf,
    #[arg(long)]
    pair_contract_sha256: String,
    #[arg(long)]
    praxis_bundle: PathBuf,
    #[arg(long)]
    praxis_sha256: String,
    /// Must be a new path; the report is written private and read-only.
    #[arg(long)]
    report: PathBuf,
}

#[derive(Serialize)]
struct Descriptor {
    format_version: u16,
    evaluator_id: &'static str,
    evaluator_revision: &'static str,
    independent_evaluation: bool,
    max_snapshot_bytes: usize,
    max_artifact_bytes: usize,
    max_cases: usize,
    call_limit_per_route: u8,
    cycle_limit_per_route: u8,
}

fn main() -> Result<()> {
    match Args::parse().command {
        Command::Describe => println!(
            "{}",
            serde_json::to_string_pretty(&Descriptor {
                format_version: 1,
                evaluator_id: EVALUATOR_ID,
                evaluator_revision: EVALUATOR_REVISION,
                independent_evaluation: false,
                max_snapshot_bytes: MAX_SNAPSHOT_BYTES,
                max_artifact_bytes: MAX_ARTIFACT_BYTES,
                max_cases: 2_000,
                call_limit_per_route: 32,
                cycle_limit_per_route: 64,
            })?
        ),
        Command::Bundle(args) => {
            let BundleArgs {
                kind,
                manifest,
                checkpoint,
                output,
            } = *args;
            let manifest_bytes = read_regular(&manifest, 16 * 1024)?;
            let checkpoint_bytes = read_regular(&checkpoint, MAX_ARTIFACT_BYTES)?;
            let bundle = match kind {
                BundleKind::ModularNoesis => {
                    encode_artifact_bundle(&manifest_bytes, &checkpoint_bytes)?
                }
                BundleKind::Jev => encode_jev_artifact_bundle(&manifest_bytes, &checkpoint_bytes)?,
            };
            write_new_private(&output, &bundle)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "kind": match kind {
                        BundleKind::ModularNoesis => "modular_noesis",
                        BundleKind::Jev => "jev",
                    },
                    "artifact_sha256": sha256(&bundle),
                    "artifact_bytes": bundle.len(),
                    "output": output,
                }))?
            );
        }
        Command::Evaluate(args) => {
            let EvaluateArgs {
                snapshot,
                snapshot_sha256,
                solver_bundle,
                solver_sha256,
                pair_solver_bundle,
                pair_solver_sha256,
                critic_bundle,
                critic_sha256,
                pair_contract,
                pair_contract_sha256,
                praxis_bundle,
                praxis_sha256,
                report,
            } = *args;
            let snapshot_bytes = read_regular(&snapshot, MAX_SNAPSHOT_BYTES)?;
            let solver = read_regular(&solver_bundle, MAX_ARTIFACT_BYTES + 32 * 1024)?;
            let pair_solver = read_regular(&pair_solver_bundle, MAX_ARTIFACT_BYTES + 32 * 1024)?;
            let critic = read_regular(&critic_bundle, MAX_ARTIFACT_BYTES + 32 * 1024)?;
            let pair = read_regular(&pair_contract, 16 * 1024)?;
            let praxis = read_regular(&praxis_bundle, MAX_ARTIFACT_BYTES + 32 * 1024)?;
            for (name, bytes, expected) in [
                (
                    "snapshot",
                    snapshot_bytes.as_slice(),
                    snapshot_sha256.as_str(),
                ),
                ("Solver", solver.as_slice(), solver_sha256.as_str()),
                (
                    "pair Solver",
                    pair_solver.as_slice(),
                    pair_solver_sha256.as_str(),
                ),
                ("Critic", critic.as_slice(), critic_sha256.as_str()),
                (
                    "pair contract",
                    pair.as_slice(),
                    pair_contract_sha256.as_str(),
                ),
                ("Praxis", praxis.as_slice(), praxis_sha256.as_str()),
            ] {
                ensure!(
                    is_sha256(expected) && sha256(bytes) == expected,
                    "{name} bytes do not match the supplied SHA-256 pin"
                );
            }
            let evaluator = fs::read(std::env::current_exe()?)?;
            let mut outcome = evaluate(
                &snapshot_bytes,
                &solver,
                &pair_solver,
                &critic,
                &pair,
                &praxis,
                &sha256(&evaluator),
            )?;
            outcome.evaluator_execution = "standalone_rust_binary".into();
            let report_bytes = serde_json::to_vec_pretty(&outcome)?;
            let mut file = fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
                .open(&report)?;
            file.write_all(&report_bytes)?;
            file.sync_all()?;
            file.set_permissions(fs::Permissions::from_mode(0o400))?;
            file.sync_all()?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "evaluator_id": outcome.evaluator_id,
                    "evaluator_revision": outcome.evaluator_revision,
                    "evaluator_sha256": outcome.evaluator_sha256,
                    "snapshot_sha256": outcome.snapshot_sha256,
                    "report_sha256": sha256(&report_bytes),
                    "cases": outcome.cases,
                    "solver_only_successes": outcome.solver_only_successes,
                    "solver_critic_successes": outcome.solver_critic_successes,
                    "praxis_dispatch_successes": outcome.praxis_dispatch_successes,
                    "independent_evaluation": outcome.independent_evaluation,
                    "report": report,
                }))?
            );
        }
    }
    Ok(())
}

fn write_new_private(path: &Path, bytes: &[u8]) -> Result<()> {
    ensure!(
        bytes.len() <= MAX_ARTIFACT_BYTES + 32 * 1024,
        "artifact bundle exceeds byte limit"
    );
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(path)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    file.set_permissions(fs::Permissions::from_mode(0o400))?;
    file.sync_all()?;
    Ok(())
}

fn read_regular(path: &Path, max_bytes: usize) -> Result<Vec<u8>> {
    let before = fs::symlink_metadata(path)?;
    ensure!(
        before.file_type().is_file() && before.nlink() == 1 && before.len() <= max_bytes as u64,
        "input is not a bounded regular file"
    );
    let mut file = fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(path)?;
    let opened = file.metadata()?;
    ensure!(
        opened.file_type().is_file()
            && opened.dev() == before.dev()
            && opened.ino() == before.ino(),
        "input changed while opening"
    );
    let mut bytes = Vec::with_capacity(opened.len() as usize);
    Read::take(&mut file, max_bytes as u64 + 1).read_to_end(&mut bytes)?;
    ensure!(bytes.len() <= max_bytes, "input exceeds byte limit");
    Ok(bytes)
}

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
fn is_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}
