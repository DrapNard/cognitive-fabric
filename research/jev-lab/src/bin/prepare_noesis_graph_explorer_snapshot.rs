//! Write a bounded, input-only held-out snapshot for the graph Explorer.

use anyhow::Result;
use clap::Parser;
use cogfabric_jev_lab::noesis_graph_explorer_snapshot::{
    generate_snapshot, write_new_snapshot, MAX_SNAPSHOT_BYTES,
};
use serde::Serialize;
use std::path::PathBuf;

#[derive(Parser)]
#[command(about = "Prepare a frozen held-out graph Explorer snapshot")]
struct Args {
    #[arg(long)]
    output: PathBuf,
    #[arg(long, default_value_t = 0x4558504c4f524552)]
    seed: u64,
    #[arg(long, default_value_t = 64)]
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
    expected_routes_included: bool,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let snapshot = generate_snapshot(args.seed, args.cases)?;
    let (bytes, snapshot_sha256) = write_new_snapshot(&args.output, &snapshot)?;
    anyhow::ensure!(
        bytes <= MAX_SNAPSHOT_BYTES as u64,
        "Snapshot exceeds byte limit"
    );
    println!(
        "{}",
        serde_json::to_string_pretty(&Output {
            format_version: snapshot.format_version,
            split: "held_out_test",
            cases: snapshot.cases.len(),
            bytes,
            snapshot_sha256,
            path: args.output,
            expected_routes_included: false,
        })?
    );
    Ok(())
}
