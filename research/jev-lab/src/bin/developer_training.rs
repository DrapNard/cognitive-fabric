//! Unified entry point for preparing repository-disjoint developer episodes
//! and launching the existing staged native trainer.
//!
//! This command deliberately delegates to the existing focused binaries. It
//! does not reinterpret training flags, choose a device, change precision, or
//! recover from a failed stage.

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use std::{
    ffi::OsString,
    path::{Path, PathBuf},
    process::{Command, ExitCode},
};

#[derive(Debug, Parser)]
#[command(
    about = "Prepare and train native developer-agent episodes",
    long_about = "Unified entry point for repository-disjoint episode preparation and staged native training. Commands delegate to the existing developer_episode_prepare and developer_agent_train binaries."
)]
struct Args {
    #[command(subcommand)]
    command: Operation,
}

#[derive(Debug, Subcommand)]
enum Operation {
    /// Validate and split episodes by repository family.
    Prepare {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        output_dir: PathBuf,
        #[arg(long, default_value_t = 20261215)]
        seed: u64,
        #[arg(long, default_value_t = 0.8)]
        train_fraction: f64,
        #[arg(long, default_value_t = 0.1)]
        validation_fraction: f64,
    },
    /// Convert a Store export of compiled-verified tasks and opt-in traces
    /// together with the exact prepared source bundle, then split by repository.
    PrepareVerified {
        #[arg(long)]
        prepared_dir: PathBuf,
        #[arg(long)]
        prepared_report_sha256: String,
        #[arg(long)]
        experiences: PathBuf,
        #[arg(long)]
        experiences_sha256: String,
        #[arg(long)]
        output_dir: PathBuf,
        #[arg(long, default_value_t = 20261216)]
        seed: u64,
        #[arg(long, default_value_t = 0.8)]
        train_fraction: f64,
        #[arg(long, default_value_t = 0.1)]
        validation_fraction: f64,
    },
    /// Run one existing trainer stage. All flags after `--` are passed verbatim.
    ///
    /// Example: developer_training train -- --train train.json --validation val.json
    /// --test test.json --output stage-a --stage encoder-decoder --device cuda ...
    Train {
        /// Arguments for developer_agent_train; use `--` before the trainer flags.
        #[arg(last = true, required = true, num_args = 1.., allow_hyphen_values = true)]
        trainer_args: Vec<OsString>,
    },
}

fn main() -> ExitCode {
    match run(Args::parse()) {
        Ok(code) => code,
        Err(error) => {
            eprintln!("developer_training: {error:#}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: Args) -> Result<ExitCode> {
    let (binary, arguments) = match args.command {
        Operation::Prepare {
            input,
            output_dir,
            seed,
            train_fraction,
            validation_fraction,
        } => (
            "developer_episode_prepare",
            vec![
                OsString::from("--input"),
                input.into_os_string(),
                OsString::from("--output-dir"),
                output_dir.into_os_string(),
                OsString::from("--seed"),
                seed.to_string().into(),
                OsString::from("--train-fraction"),
                train_fraction.to_string().into(),
                OsString::from("--validation-fraction"),
                validation_fraction.to_string().into(),
            ],
        ),
        Operation::PrepareVerified {
            prepared_dir,
            prepared_report_sha256,
            experiences,
            experiences_sha256,
            output_dir,
            seed,
            train_fraction,
            validation_fraction,
        } => (
            "developer_episode_convert",
            vec![
                OsString::from("--prepared-dir"),
                prepared_dir.into_os_string(),
                OsString::from("--prepared-report-sha256"),
                prepared_report_sha256.into(),
                OsString::from("--experiences"),
                experiences.into_os_string(),
                OsString::from("--experiences-sha256"),
                experiences_sha256.into(),
                OsString::from("--output-dir"),
                output_dir.into_os_string(),
                OsString::from("--seed"),
                seed.to_string().into(),
                OsString::from("--train-fraction"),
                train_fraction.to_string().into(),
                OsString::from("--validation-fraction"),
                validation_fraction.to_string().into(),
            ],
        ),
        Operation::Train { trainer_args } => ("developer_agent_train", trainer_args),
    };
    invoke_sibling(binary, arguments)
}

fn invoke_sibling(binary: &str, arguments: Vec<OsString>) -> Result<ExitCode> {
    let executable = sibling_executable(binary)?;
    let status = Command::new(&executable)
        .args(arguments)
        .status()
        .with_context(|| format!("launch delegated command {}", executable.display()))?;
    match status.code() {
        Some(code) if (0..=u8::MAX as i32).contains(&code) => Ok(ExitCode::from(code as u8)),
        Some(code) => bail!(
            "delegated command {} exited with status {code}",
            executable.display()
        ),
        None => bail!(
            "delegated command {} terminated without an exit status",
            executable.display()
        ),
    }
}

fn sibling_executable(binary: &str) -> Result<PathBuf> {
    let current = std::env::current_exe().context("resolve developer_training executable")?;
    let directory = current
        .parent()
        .context("developer_training executable has no parent directory")?;
    let name = format!("{binary}{}", std::env::consts::EXE_SUFFIX);
    let path = directory.join(name);
    ensure_regular_executable(&path)?;
    Ok(path)
}

fn ensure_regular_executable(path: &Path) -> Result<()> {
    let metadata = std::fs::symlink_metadata(path)
        .with_context(|| format!("delegated executable is missing: {}", path.display()))?;
    if metadata.file_type().is_symlink() || !metadata.is_file() {
        bail!(
            "delegated executable must be a regular non-symlink file: {}",
            path.display()
        );
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if metadata.permissions().mode() & 0o111 == 0 {
            bail!("delegated file is not executable: {}", path.display());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refuses_symlinked_delegated_binary() {
        let directory = std::env::temp_dir().join(format!(
            "cgf-developer-training-cli-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir(&directory).unwrap();
        let target = directory.join("target");
        let link = directory.join("delegate");
        std::fs::write(&target, b"fixture").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&target, &link).unwrap();
        #[cfg(unix)]
        assert!(ensure_regular_executable(&link).is_err());
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn train_subcommand_accepts_passthrough_trainer_flags() {
        let args = Args::try_parse_from([
            "developer_training",
            "train",
            "--",
            "--train",
            "train.json",
            "--stage",
            "joint",
        ])
        .unwrap();
        match args.command {
            Operation::Train { trainer_args } => assert_eq!(
                trainer_args,
                ["--train", "train.json", "--stage", "joint"]
                    .into_iter()
                    .map(OsString::from)
                    .collect::<Vec<_>>()
            ),
            Operation::Prepare { .. } | Operation::PrepareVerified { .. } => {
                panic!("expected train operation")
            }
        }
    }

    #[test]
    fn prepare_verified_requires_exact_export_and_source_pins() {
        let args = Args::try_parse_from([
            "developer_training",
            "prepare-verified",
            "--prepared-dir",
            "prepared",
            "--prepared-report-sha256",
            &"a".repeat(64),
            "--experiences",
            "experiences.json",
            "--experiences-sha256",
            &"b".repeat(64),
            "--output-dir",
            "episodes",
        ])
        .unwrap();
        match args.command {
            Operation::PrepareVerified {
                prepared_report_sha256,
                experiences_sha256,
                seed,
                ..
            } => {
                assert_eq!(prepared_report_sha256, "a".repeat(64));
                assert_eq!(experiences_sha256, "b".repeat(64));
                assert_eq!(seed, 20261216);
            }
            _ => panic!("expected verified preparation operation"),
        }
    }
}
