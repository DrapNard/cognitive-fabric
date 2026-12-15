//! Train one small modality-specific encoder and write an immutable artifact.
//!
//! This command validates the train → checkpoint → manifest → reload path. It
//! is not a recipe for semantic modality competence.

use anyhow::{ensure, Context, Result};
use burn::tensor::Device;
use clap::{Parser, ValueEnum};
use cogfabric_jev_model::modality_encoder::{
    decode_artifact_bundle,
    training::{train_fixture, ModalityEncoderTrainingConfig},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{fs, io::Write, path::PathBuf};

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Compute {
    Cpu,
    Cuda,
}

#[derive(Debug, Parser)]
#[command(about = "Train a bounded native modality encoder fixture")]
struct Args {
    #[arg(long)]
    dataset: PathBuf,
    #[arg(long)]
    output_dir: PathBuf,
    #[arg(long)]
    artifact_id: String,
    #[arg(long)]
    modality: String,
    #[arg(long, default_value_t = 8)]
    steps: usize,
    #[arg(long, default_value_t = 16)]
    output_width: usize,
    #[arg(long, default_value_t = 0.001)]
    learning_rate: f64,
    #[arg(long, default_value_t = 1)]
    seed: u64,
    #[arg(long, value_enum, default_value_t = Compute::Cpu)]
    device: Compute,
    #[arg(long, default_value_t = 0)]
    cuda_device: usize,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Dataset {
    schema_version: u16,
    examples: Vec<Example>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Example {
    payload: Vec<u8>,
    target: Vec<f32>,
}

#[derive(Debug, Serialize)]
struct TrainingReport {
    report_schema_version: u16,
    artifact_id: String,
    modality: String,
    training_steps: usize,
    seed: u64,
    device: String,
    dataset_sha256: String,
    checkpoint_sha256: String,
    output_width: usize,
    parameter_count: usize,
    learned_competence_claimed: bool,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let dataset_bytes = fs::read(&args.dataset).context("Read modality encoder dataset")?;
    ensure!(
        dataset_bytes.len() <= 2 * 1024 * 1024,
        "Modality encoder fixture dataset exceeds 2 MiB"
    );
    let dataset: Dataset =
        serde_json::from_slice(&dataset_bytes).context("Parse modality encoder dataset")?;
    ensure!(
        dataset.schema_version == 1 && !dataset.examples.is_empty() && dataset.examples.len() <= 64,
        "Unsupported or empty modality encoder dataset"
    );
    let examples = dataset
        .examples
        .iter()
        .map(|example| example.payload.clone())
        .collect::<Vec<_>>();
    let targets = dataset
        .examples
        .iter()
        .map(|example| example.target.clone())
        .collect::<Vec<_>>();
    ensure!(
        targets
            .iter()
            .all(|target| target.len() == args.output_width),
        "Dataset target width does not match --output-width"
    );
    let device = match args.device {
        Compute::Cpu => Device::flex().autodiff(),
        Compute::Cuda => {
            #[cfg(feature = "cuda")]
            {
                Device::cuda(args.cuda_device).autodiff()
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = args.cuda_device;
                anyhow::bail!("CUDA training requires `cargo run --features cuda --bin modality_encoder_train` and a supported device")
            }
        }
    };
    let bundle = train_fixture(
        ModalityEncoderTrainingConfig {
            artifact_id: args.artifact_id,
            modality: args.modality,
            output_width: args.output_width,
            updates: args.steps,
            learning_rate: args.learning_rate,
            seed: args.seed,
        },
        &examples,
        &targets,
        device,
    )?;
    let (manifest, checkpoint) = decode_artifact_bundle(&bundle)?;
    fs::create_dir_all(&args.output_dir).context("Create modality encoder output directory")?;
    write_new(&args.output_dir.join("artifact.cgfenc"), &bundle)?;
    write_new(
        &args.output_dir.join("manifest.json"),
        &serde_json::to_vec_pretty(&manifest)?,
    )?;
    write_new(&args.output_dir.join("checkpoint.bpk"), &checkpoint)?;
    let report = TrainingReport {
        report_schema_version: 1,
        artifact_id: manifest.artifact_id.clone(),
        modality: manifest.modality.clone(),
        training_steps: args.steps,
        seed: args.seed,
        device: match args.device {
            Compute::Cpu => "cpu",
            Compute::Cuda => "cuda",
        }
        .into(),
        dataset_sha256: format!("{:x}", Sha256::digest(&dataset_bytes)),
        checkpoint_sha256: manifest.checkpoint_sha256.clone(),
        output_width: manifest.output_width,
        parameter_count: manifest.parameter_count,
        learned_competence_claimed: false,
    };
    write_new(
        &args.output_dir.join("training-report.json"),
        &serde_json::to_vec_pretty(&report)?,
    )?;
    println!(
        "Saved versioned encoder artifact bundle, manifest, checkpoint and report to {}",
        args.output_dir.display()
    );
    Ok(())
}

fn write_new(path: &std::path::Path, contents: &[u8]) -> Result<()> {
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .with_context(|| format!("Create immutable artifact file at {}", path.display()))?;
    file.write_all(contents)?;
    file.sync_all()?;
    Ok(())
}
