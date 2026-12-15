//! Create a frozen, provenance-bound graph-path snapshot from Moving AI files.

use anyhow::{ensure, Context, Result};
use clap::{Parser, Subcommand};
use cogfabric_jev_lab::noesis_graph_outcome_snapshot::{
    sha256, snapshot_moving_ai, MAX_SNAPSHOT_BYTES, MAX_SOURCE_BYTES,
};
use serde::Serialize;
use std::{
    fs,
    io::{Read, Write},
    os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt},
    path::{Path, PathBuf},
};

#[derive(Parser)]
#[command(about = "Create bounded graph-path outcome snapshots from Moving AI map/scenario files")]
struct Args {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    Describe,
    SnapshotMovingAi {
        #[arg(long)]
        map: PathBuf,
        #[arg(long)]
        scenario: PathBuf,
        #[arg(long)]
        cases: usize,
        /// Must be a new path. Snapshots are written private and read-only.
        #[arg(long)]
        output: PathBuf,
    },
}

#[derive(Serialize)]
struct Descriptor {
    format_version: u16,
    generator_id: &'static str,
    generator_revision: &'static str,
    snapshot_format_version: u16,
    max_source_bytes: usize,
    max_snapshot_bytes: usize,
    max_cases: usize,
}

fn main() -> Result<()> {
    match Args::parse().command {
        Command::Describe => println!(
            "{}",
            serde_json::to_string_pretty(&Descriptor {
                format_version: 1,
                generator_id: "jev_lab.noesis_graph_outcome_snapshot",
                generator_revision: "1",
                snapshot_format_version: 1,
                max_source_bytes: MAX_SOURCE_BYTES,
                max_snapshot_bytes: MAX_SNAPSHOT_BYTES,
                max_cases: 2_000,
            })?
        ),
        Command::SnapshotMovingAi {
            map,
            scenario,
            cases,
            output,
        } => {
            let map_bytes = read_regular(&map, MAX_SOURCE_BYTES)?;
            let scenario_bytes = read_regular(&scenario, MAX_SOURCE_BYTES)?;
            let map_filename = map
                .file_name()
                .and_then(|value| value.to_str())
                .context("map filename is invalid")?;
            let scenario_filename = scenario
                .file_name()
                .and_then(|value| value.to_str())
                .context("scenario filename is invalid")?;
            let snapshot = snapshot_moving_ai(
                &map_bytes,
                &scenario_bytes,
                map_filename,
                scenario_filename,
                cases,
            )?;
            let bytes = snapshot.to_json_bytes()?;
            let digest = sha256(&bytes);
            let mut file = fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
                .open(&output)?;
            file.write_all(&bytes)?;
            file.sync_all()?;
            file.set_permissions(fs::Permissions::from_mode(0o400))?;
            file.sync_all()?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "snapshot_sha256": digest,
                    "cases": snapshot.cases.len(),
                    "map_sha256": snapshot.provenance.map_sha256,
                    "scenario_sha256": snapshot.provenance.scenario_sha256,
                    "source_urls": [snapshot.provenance.map_url, snapshot.provenance.scenario_url],
                    "license": snapshot.provenance.license,
                    "output": output,
                }))?
            );
        }
    }
    Ok(())
}

fn read_regular(path: &Path, max_bytes: usize) -> Result<Vec<u8>> {
    let metadata = fs::symlink_metadata(path)?;
    ensure!(
        metadata.file_type().is_file() && metadata.nlink() == 1,
        "source must be a regular, unlinked file"
    );
    ensure!(
        metadata.len() <= max_bytes as u64,
        "source exceeds its byte limit"
    );
    let mut file = fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(path)?;
    let opened = file.metadata()?;
    ensure!(
        opened.file_type().is_file()
            && opened.dev() == metadata.dev()
            && opened.ino() == metadata.ino(),
        "source changed while opening"
    );
    let mut bytes = Vec::with_capacity(opened.len() as usize);
    std::io::Read::take(&mut file, max_bytes as u64 + 1).read_to_end(&mut bytes)?;
    ensure!(bytes.len() <= max_bytes, "source exceeds its byte limit");
    Ok(bytes)
}
