//! Train one small modality-specific encoder and write an immutable artifact.
//!
//! This command validates the train → checkpoint → manifest → reload path. It
//! is not a recipe for semantic modality competence.

use anyhow::{ensure, Context, Result};
use burn::tensor::Device;
use clap::{Parser, ValueEnum};
use cogfabric_jev_model::modality_encoder::{
    decode_artifact_bundle,
    training::{train_checkpointed, EncoderTrainingCheckpoint, ModalityEncoderTrainingConfig},
    LoadedModalityEncoder,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeSet,
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
};

const TRAINER_ID: &str = "jev_lab.modality_encoder";
const TRAINER_REVISION: &str = "0.3.0";
const CHECKPOINT_MAGIC: &[u8; 8] = b"CGFENC01";
const MAX_CHECKPOINT_BYTES: usize = 64 * 1024 * 1024;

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
    #[arg(long, default_value_t = 32)]
    embedding_width: usize,
    #[arg(long, default_value_t = 64)]
    hidden_width: usize,
    #[arg(long, default_value_t = 256)]
    sequence_window: usize,
    #[arg(long, default_value_t = 1)]
    micro_batch_size: usize,
    #[arg(long, default_value_t = 0.001)]
    learning_rate: f64,
    #[arg(long, default_value_t = 1)]
    seed: u64,
    #[arg(long, value_enum, default_value_t = Compute::Cpu)]
    device: Compute,
    #[arg(long, default_value_t = 0)]
    cuda_device: usize,
    /// Atomically persist model and Adam state after every completed update.
    #[arg(long)]
    checkpoint_state: Option<PathBuf>,
    /// Resume only when trainer, artifact, dataset and hyperparameter pins match.
    #[arg(long)]
    resume_state: Option<PathBuf>,
    /// Independent held-out dataset in the same schema as --dataset.
    #[arg(long)]
    eval_dataset: Option<PathBuf>,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Dataset {
    schema_version: u16,
    examples: Vec<Example>,
}

#[derive(Debug, Deserialize, Serialize)]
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
    embedding_width: usize,
    hidden_width: usize,
    sequence_window: usize,
    micro_batch_size: usize,
    parameter_count: usize,
    learned_competence_claimed: bool,
    loss_start: f64,
    loss_end: f64,
    resumed_from_updates: usize,
    held_out: Option<EncoderEvaluation>,
}

#[derive(Debug, Serialize)]
struct EncoderEvaluation {
    dataset_sha256: String,
    examples: usize,
    mean_squared_error: f64,
    mean_cosine_similarity: f64,
    learned_competence_claimed: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct CheckpointHeader {
    format_version: u16,
    trainer_id: String,
    trainer_revision: String,
    artifact_id: String,
    modality: String,
    dataset_sha256: String,
    output_width: usize,
    embedding_width: usize,
    hidden_width: usize,
    sequence_window: usize,
    micro_batch_size: usize,
    seed: u64,
    learning_rate_bits: u64,
    planned_updates: usize,
    completed_updates: usize,
    model_sha256: String,
    optimizer_sha256: String,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let dataset_bytes =
        read_bounded(&args.dataset, 2 * 1024 * 1024).context("Read modality encoder dataset")?;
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
    ensure!(
        dataset.examples.iter().all(|row| row.payload.len() <= 8192),
        "Training examples must be chunked to at most 8192 ordered bytes"
    );
    ensure!(
        args.steps > 0 && args.steps <= 10_000,
        "steps must be in 1..=10000"
    );
    ensure!(
        args.learning_rate.is_finite() && (0.00001..=0.1).contains(&args.learning_rate),
        "learning rate is outside supported bounds"
    );
    ensure!(
        args.resume_state.is_none() || args.checkpoint_state.is_some(),
        "resume requires a checkpoint destination"
    );
    let examples = dataset
        .examples
        .iter()
        .map(|example| example.payload.clone())
        .collect::<Vec<_>>();
    let train_rows = dataset
        .examples
        .iter()
        .map(serde_json::to_vec)
        .collect::<std::result::Result<BTreeSet<_>, _>>()?;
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
    let data_sha256 = format!("{:x}", Sha256::digest(&dataset_bytes));
    let config = ModalityEncoderTrainingConfig {
        artifact_id: args.artifact_id.clone(),
        modality: args.modality.clone(),
        output_width: args.output_width,
        embedding_width: args.embedding_width,
        hidden_width: args.hidden_width,
        max_sequence_length: args.sequence_window,
        micro_batch_size: args.micro_batch_size,
        updates: args.steps,
        learning_rate: args.learning_rate,
        seed: args.seed,
    };
    let mut resume_checkpoint = None;
    let resumed_from_updates = if let Some(path) = &args.resume_state {
        let checkpoint_bytes = read_bounded(path, MAX_CHECKPOINT_BYTES)?;
        let (header, state) = decode_checkpoint(&checkpoint_bytes)?;
        ensure!(
            header.format_version == 1
                && header.trainer_id == TRAINER_ID
                && header.trainer_revision == TRAINER_REVISION
                && header.artifact_id == args.artifact_id
                && header.modality == args.modality
                && header.dataset_sha256 == data_sha256
                && header.output_width == args.output_width
                && header.embedding_width == args.embedding_width
                && header.hidden_width == args.hidden_width
                && header.sequence_window == args.sequence_window
                && header.micro_batch_size == args.micro_batch_size
                && header.seed == args.seed
                && header.learning_rate_bits == args.learning_rate.to_bits()
                && header.completed_updates <= header.planned_updates
                && header.planned_updates <= args.steps
                && header.completed_updates <= args.steps,
            "modality encoder checkpoint does not match this training run"
        );
        ensure!(
            header.completed_updates == state.completed_updates,
            "modality encoder checkpoint update count mismatch"
        );
        resume_checkpoint = Some(state);
        header.completed_updates
    } else {
        0
    };
    let checkpoint_destination = args.checkpoint_state.as_deref();
    let mut persist_checkpoint = |state: &EncoderTrainingCheckpoint| {
        if let Some(path) = checkpoint_destination {
            let header = CheckpointHeader {
                format_version: 1,
                trainer_id: TRAINER_ID.into(),
                trainer_revision: TRAINER_REVISION.into(),
                artifact_id: args.artifact_id.clone(),
                modality: args.modality.clone(),
                dataset_sha256: data_sha256.clone(),
                output_width: args.output_width,
                embedding_width: args.embedding_width,
                hidden_width: args.hidden_width,
                sequence_window: args.sequence_window,
                micro_batch_size: args.micro_batch_size,
                seed: args.seed,
                learning_rate_bits: args.learning_rate.to_bits(),
                planned_updates: args.steps,
                completed_updates: state.completed_updates,
                model_sha256: sha256(&state.model_state),
                optimizer_sha256: sha256(&state.optimizer_state),
            };
            write_checkpoint_atomic(path, &encode_checkpoint(&header, state)?)?;
        }
        Ok(())
    };
    let (bundle, final_checkpoint, metrics) = train_checkpointed(
        config,
        &examples,
        &targets,
        device,
        resume_checkpoint,
        Some(&mut persist_checkpoint),
    )?;
    if let Some(path) = checkpoint_destination {
        let header = CheckpointHeader {
            format_version: 1,
            trainer_id: TRAINER_ID.into(),
            trainer_revision: TRAINER_REVISION.into(),
            artifact_id: args.artifact_id.clone(),
            modality: args.modality.clone(),
            dataset_sha256: data_sha256.clone(),
            output_width: args.output_width,
            embedding_width: args.embedding_width,
            hidden_width: args.hidden_width,
            sequence_window: args.sequence_window,
            micro_batch_size: args.micro_batch_size,
            seed: args.seed,
            learning_rate_bits: args.learning_rate.to_bits(),
            planned_updates: args.steps,
            completed_updates: final_checkpoint.completed_updates,
            model_sha256: sha256(&final_checkpoint.model_state),
            optimizer_sha256: sha256(&final_checkpoint.optimizer_state),
        };
        write_checkpoint_atomic(path, &encode_checkpoint(&header, &final_checkpoint)?)?;
    }
    let (manifest, checkpoint) = decode_artifact_bundle(&bundle)?;
    fs::create_dir_all(&args.output_dir).context("Create modality encoder output directory")?;
    write_new(&args.output_dir.join("artifact.cgfenc"), &bundle)?;
    write_new(
        &args.output_dir.join("manifest.json"),
        &serde_json::to_vec_pretty(&manifest)?,
    )?;
    write_new(&args.output_dir.join("checkpoint.bpk"), &checkpoint)?;
    let held_out = if let Some(path) = &args.eval_dataset {
        let eval_bytes = read_bounded(path, 2 * 1024 * 1024)
            .context("Read held-out modality encoder dataset")?;
        ensure!(
            eval_bytes.len() <= 2 * 1024 * 1024,
            "Held-out dataset exceeds 2 MiB"
        );
        let eval_data: Dataset = serde_json::from_slice(&eval_bytes)?;
        ensure!(
            eval_data.schema_version == 1
                && !eval_data.examples.is_empty()
                && eval_data.examples.len() <= 64
                && eval_data.examples.iter().all(|row| {
                    !row.payload.is_empty()
                        && row.target.len() == args.output_width
                        && row.target.iter().all(|v| v.is_finite())
                }),
            "Invalid held-out modality encoder dataset"
        );
        let eval_rows = eval_data
            .examples
            .iter()
            .map(serde_json::to_vec)
            .collect::<std::result::Result<BTreeSet<_>, _>>()?;
        ensure!(
            train_rows.is_disjoint(&eval_rows),
            "held-out dataset overlaps training rows"
        );
        let eval_examples = eval_data
            .examples
            .iter()
            .map(|row| row.payload.clone())
            .collect::<Vec<_>>();
        let predictions = LoadedModalityEncoder::load_bytes(
            &bundle,
            runtime_device(args.device, args.cuda_device)?,
        )?
        .encode_batch(&eval_examples)?;
        let dims = args.output_width as f64;
        let mut squared_error = 0.0f64;
        let mut cosine = 0.0f64;
        for (prediction, row) in predictions.iter().zip(&eval_data.examples) {
            let dot = prediction
                .iter()
                .zip(&row.target)
                .map(|(a, b)| f64::from(*a) * f64::from(*b))
                .sum::<f64>();
            let pred_norm = prediction
                .iter()
                .map(|v| f64::from(*v).powi(2))
                .sum::<f64>()
                .sqrt();
            let target_norm = row
                .target
                .iter()
                .map(|v| f64::from(*v).powi(2))
                .sum::<f64>()
                .sqrt();
            squared_error += prediction
                .iter()
                .zip(&row.target)
                .map(|(a, b)| (f64::from(*a) - f64::from(*b)).powi(2))
                .sum::<f64>()
                / dims;
            cosine += if pred_norm > 0.0 && target_norm > 0.0 {
                dot / (pred_norm * target_norm)
            } else {
                0.0
            };
        }
        Some(EncoderEvaluation {
            dataset_sha256: sha256(&eval_bytes),
            examples: eval_data.examples.len(),
            mean_squared_error: squared_error / eval_data.examples.len() as f64,
            mean_cosine_similarity: cosine / eval_data.examples.len() as f64,
            learned_competence_claimed: false,
        })
    } else {
        None
    };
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
        dataset_sha256: data_sha256,
        checkpoint_sha256: manifest.checkpoint_sha256.clone(),
        output_width: manifest.output_width,
        embedding_width: manifest.embedding_width,
        hidden_width: manifest.hidden_width,
        sequence_window: manifest.max_sequence_length,
        micro_batch_size: args.micro_batch_size,
        parameter_count: manifest.parameter_count,
        learned_competence_claimed: false,
        loss_start: metrics.loss_start,
        loss_end: metrics.loss_end,
        resumed_from_updates,
        held_out,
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

fn runtime_device(device: Compute, cuda_device: usize) -> Result<Device> {
    Ok(match device {
        Compute::Cpu => Device::flex(),
        Compute::Cuda => {
            #[cfg(feature = "cuda")]
            {
                Device::cuda(cuda_device)
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = cuda_device;
                anyhow::bail!("CUDA requested without the cuda feature")
            }
        }
    })
}

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn read_bounded(path: &Path, max_bytes: usize) -> Result<Vec<u8>> {
    let file = fs::File::open(path)?;
    let mut bytes = Vec::new();
    file.take(u64::try_from(max_bytes)?.saturating_add(1))
        .read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() <= max_bytes,
        "{} exceeds byte limit",
        path.display()
    );
    Ok(bytes)
}

fn encode_checkpoint(
    header: &CheckpointHeader,
    state: &EncoderTrainingCheckpoint,
) -> Result<Vec<u8>> {
    let header_bytes = serde_json::to_vec(header)?;
    ensure!(
        header_bytes.len() <= 16 * 1024,
        "encoder checkpoint header exceeds limit"
    );
    let mut out = Vec::new();
    out.extend_from_slice(CHECKPOINT_MAGIC);
    out.extend_from_slice(&u32::try_from(header_bytes.len())?.to_be_bytes());
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&u64::try_from(state.model_state.len())?.to_be_bytes());
    out.extend_from_slice(&state.model_state);
    out.extend_from_slice(&u64::try_from(state.optimizer_state.len())?.to_be_bytes());
    out.extend_from_slice(&state.optimizer_state);
    ensure!(
        out.len() <= MAX_CHECKPOINT_BYTES,
        "encoder checkpoint exceeds limit"
    );
    Ok(out)
}

fn decode_checkpoint(bytes: &[u8]) -> Result<(CheckpointHeader, EncoderTrainingCheckpoint)> {
    ensure!(
        bytes.len() <= MAX_CHECKPOINT_BYTES && bytes.starts_with(CHECKPOINT_MAGIC),
        "invalid encoder checkpoint framing"
    );
    let mut offset = CHECKPOINT_MAGIC.len();
    let read_u32 = |bytes: &[u8], offset: &mut usize| -> Result<u32> {
        ensure!(*offset + 4 <= bytes.len(), "truncated encoder checkpoint");
        let value = u32::from_be_bytes(bytes[*offset..*offset + 4].try_into()?);
        *offset += 4;
        Ok(value)
    };
    let read_u64 = |bytes: &[u8], offset: &mut usize| -> Result<u64> {
        ensure!(*offset + 8 <= bytes.len(), "truncated encoder checkpoint");
        let value = u64::from_be_bytes(bytes[*offset..*offset + 8].try_into()?);
        *offset += 8;
        Ok(value)
    };
    let header_len = read_u32(bytes, &mut offset)? as usize;
    ensure!(
        header_len > 0 && header_len <= 16 * 1024 && offset + header_len <= bytes.len(),
        "invalid encoder checkpoint header length"
    );
    let header: CheckpointHeader = serde_json::from_slice(&bytes[offset..offset + header_len])?;
    offset += header_len;
    let model_len = usize::try_from(read_u64(bytes, &mut offset)?)?;
    ensure!(
        model_len > 0
            && offset
                .checked_add(model_len)
                .is_some_and(|end| end <= bytes.len()),
        "invalid encoder model checkpoint length"
    );
    let model_state = bytes[offset..offset + model_len].to_vec();
    offset += model_len;
    let optimizer_len = usize::try_from(read_u64(bytes, &mut offset)?)?;
    ensure!(
        optimizer_len > 0 && offset.checked_add(optimizer_len) == Some(bytes.len()),
        "invalid encoder optimizer checkpoint length"
    );
    let optimizer_state = bytes[offset..].to_vec();
    ensure!(
        header.model_sha256 == sha256(&model_state)
            && header.optimizer_sha256 == sha256(&optimizer_state),
        "encoder checkpoint digest mismatch"
    );
    let state = EncoderTrainingCheckpoint {
        completed_updates: header.completed_updates,
        model_state,
        optimizer_state,
    };
    Ok((header, state))
}

fn write_checkpoint_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    use std::os::unix::fs::OpenOptionsExt;
    let parent = path
        .parent()
        .context("checkpoint has no parent directory")?;
    ensure!(parent.is_dir(), "checkpoint parent directory must exist");
    let name = path
        .file_name()
        .context("checkpoint has no filename")?
        .to_string_lossy();
    let temp_path = parent.join(format!(".{name}.{}.tmp", uuid::Uuid::new_v4()));
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&temp_path)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    fs::rename(&temp_path, path)?;
    fs::File::open(parent)?.sync_all()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encoder_optimizer_checkpoint_resume_matches_uninterrupted_run() {
        let examples = vec![b"fn a() {}".to_vec(), b"struct B;".to_vec()];
        let targets = vec![vec![0.25, -0.5], vec![-0.25, 0.5]];
        let config = |updates| ModalityEncoderTrainingConfig {
            artifact_id: "test.encoder.resume.v1".into(),
            modality: "source_code".into(),
            output_width: 2,
            embedding_width: 8,
            hidden_width: 16,
            max_sequence_length: 16,
            micro_batch_size: 1,
            updates,
            learning_rate: 0.01,
            seed: 7,
        };
        let device = Device::flex().autodiff();
        let mut first_update = None;
        let _ = train_checkpointed(
            config(1),
            &examples,
            &targets,
            device.clone(),
            None,
            Some(&mut |state| {
                first_update = Some(state.clone());
                Ok(())
            }),
        )
        .unwrap();
        let uninterrupted =
            train_checkpointed(config(2), &examples, &targets, device.clone(), None, None)
                .unwrap()
                .0;
        let resumed =
            train_checkpointed(config(2), &examples, &targets, device, first_update, None)
                .unwrap()
                .0;
        let uninterrupted = LoadedModalityEncoder::load_bytes(&uninterrupted, Device::flex())
            .unwrap()
            .encode_batch(&examples)
            .unwrap();
        let resumed = LoadedModalityEncoder::load_bytes(&resumed, Device::flex())
            .unwrap()
            .encode_batch(&examples)
            .unwrap();
        for (left, right) in uninterrupted.iter().flatten().zip(resumed.iter().flatten()) {
            assert!(
                (left - right).abs() <= 1e-6,
                "resume diverged: {left} vs {right}"
            );
        }
    }

    #[test]
    fn encoder_checkpoint_is_checksummed_and_identity_bound() {
        let state = EncoderTrainingCheckpoint {
            completed_updates: 1,
            model_state: b"model".to_vec(),
            optimizer_state: b"adam".to_vec(),
        };
        let header = CheckpointHeader {
            format_version: 1,
            trainer_id: TRAINER_ID.into(),
            trainer_revision: TRAINER_REVISION.into(),
            artifact_id: "unit.encoder.v1".into(),
            modality: "source_code".into(),
            dataset_sha256: "a".repeat(64),
            output_width: 2,
            embedding_width: 8,
            hidden_width: 16,
            sequence_window: 16,
            micro_batch_size: 1,
            seed: 4,
            learning_rate_bits: 0.01f64.to_bits(),
            planned_updates: 2,
            completed_updates: 1,
            model_sha256: sha256(&state.model_state),
            optimizer_sha256: sha256(&state.optimizer_state),
        };
        let encoded = encode_checkpoint(&header, &state).unwrap();
        let (decoded_header, decoded_state) = decode_checkpoint(&encoded).unwrap();
        assert_eq!(decoded_header.completed_updates, 1);
        assert_eq!(decoded_state.model_state, state.model_state);
        let mut corrupt = encoded;
        let last = corrupt.len() - 1;
        corrupt[last] ^= 0x80;
        assert!(decode_checkpoint(&corrupt).is_err());
    }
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
