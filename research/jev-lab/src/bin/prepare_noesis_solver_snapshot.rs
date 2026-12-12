//! Write a bounded, input-only Maze snapshot before a training or evaluation run.

use anyhow::Result;
use clap::Parser;
use cogfabric_jev_lab::noesis_maze_snapshot::{generate_snapshot, write_new_snapshot};
use serde::Serialize;
use std::path::PathBuf;

#[derive(Parser)]
#[command(about = "Prepare a versioned immutable held-out Noesis Solver Maze snapshot")]
struct Args {
    #[arg(long)]
    output: PathBuf,
    #[arg(long, default_value_t = 0x4a4556534e415031)]
    seed: u64,
    #[arg(long, default_value_t = 32)]
    cases: usize,
}

#[derive(Serialize)]
struct Output {
    format_version: u16,
    split: &'static str,
    cases: usize,
    bytes: u64,
    snapshot_sha256: String,
    path: PathBuf,
    route_labels_included: bool,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let snapshot = generate_snapshot(args.seed, args.cases)?;
    let (bytes, snapshot_sha256) = write_new_snapshot(&args.output, &snapshot)?;
    println!(
        "{}",
        serde_json::to_string_pretty(&Output {
            format_version: snapshot.format_version,
            split: "held_out_test",
            cases: snapshot.cases.len(),
            bytes,
            snapshot_sha256,
            path: args.output,
            route_labels_included: false,
        })?
    );
    Ok(())
}
