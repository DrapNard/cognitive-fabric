//! Configurable, bounded training pipeline for the native byte decoder.
//!
//! The built-in one-sequence run proves gradient updates, artifact load,
//! checkpoint recovery and incremental generation. It is not a quality test.

use anyhow::{ensure, Context, Result};
use burn::{
    module::Module,
    nn::loss::CrossEntropyLossConfig,
    optim::{AdamConfig, GradientsParams, ModuleOptimizer},
    store::ModuleRecord,
    tensor::{Bytes, Device, Int, Tensor, TensorData},
};
use clap::{Parser, ValueEnum};
use cogfabric_jev_model::{
    native_decoder::{
        encode_native_decoder_artifact, LoadedNativeDecoder, NativeByteDecoder, NATIVE_DECODER_BOS,
        NATIVE_DECODER_EOS,
    },
    MAX_ARTIFACT_BYTES,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeSet,
    fs,
    io::{Read, Write},
    os::unix::fs::OpenOptionsExt,
    path::{Path, PathBuf},
};

const TRAINER_ID: &str = "jev_lab.native_byte_decoder";
const TRAINER_REVISION: &str = "0.1.0";
const CHECKPOINT_MAGIC: &[u8; 8] = b"CGFNDC01";
const MAX_CHECKPOINT_BYTES: usize = 64 * 1024 * 1024;
const MAX_DATASET_BYTES: usize = 64 * 1024 * 1024;
const MAX_EXAMPLES: usize = 10_000;
const MAX_SEQUENCE_BYTES: usize = 4096;

#[derive(Debug, Parser)]
#[command(about = "Train and validate the native byte decoder on bounded JSONL examples")]
struct Args {
    /// Number of optimizer updates, including prior updates when resuming.
    #[arg(long, default_value_t = 3)]
    steps: usize,
    #[arg(long, default_value_t = 0.001)]
    learning_rate: f64,
    #[arg(long, default_value_t = 20261215)]
    seed: u64,
    #[arg(long, value_enum, default_value_t = DeviceChoice::Cpu)]
    device: DeviceChoice,
    #[arg(long, default_value_t = 0)]
    gpu_index: usize,
    /// JSONL rows: `{"conditioning":[...],"target_utf8":"..."}` or `target_bytes_hex`.
    /// Omit to use the deterministic tiny `OK` fixture.
    #[arg(long)]
    dataset_jsonl: Option<PathBuf>,
    /// Independent held-out JSONL in the same schema; never used for updates.
    #[arg(long)]
    eval_dataset_jsonl: Option<PathBuf>,
    #[arg(long, default_value = "native.decoder.byte.fixture")]
    model_id: String,
    #[arg(long, default_value_t = 1)]
    artifact_revision: u64,
    #[arg(long, default_value_t = 16)]
    hidden_width: usize,
    #[arg(long, default_value_t = 8)]
    embedding_width: usize,
    #[arg(long, default_value = "/tmp/cogfabric-native-decoder-fixture")]
    output_dir: PathBuf,
    /// Atomically persist model and Adam state after every completed update.
    #[arg(long)]
    checkpoint_state: Option<PathBuf>,
    /// Resume only when the exact trainer, dataset, architecture and run pins match.
    #[arg(long)]
    resume_state: Option<PathBuf>,
    #[arg(long)]
    report: Option<PathBuf>,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, ValueEnum)]
enum DeviceChoice {
    #[default]
    Cpu,
    Cuda,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Example {
    conditioning: Vec<f32>,
    #[serde(default)]
    target_utf8: Option<String>,
    #[serde(default)]
    target_bytes_hex: Option<String>,
}

impl Example {
    fn target(&self) -> Result<Vec<u8>> {
        ensure!(
            self.target_utf8.is_some() ^ self.target_bytes_hex.is_some(),
            "each decoder example must provide exactly one target field"
        );
        let bytes = if let Some(text) = &self.target_utf8 {
            text.as_bytes().to_vec()
        } else {
            decode_hex(self.target_bytes_hex.as_deref().unwrap_or_default())?
        };
        ensure!(
            !bytes.is_empty() && bytes.len() <= MAX_SEQUENCE_BYTES,
            "decoder target length is outside the configured bounds"
        );
        Ok(bytes)
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct CheckpointMetadata {
    format_version: u16,
    trainer_id: String,
    trainer_revision: String,
    model_id: String,
    artifact_revision: u64,
    seed: u64,
    learning_rate_bits: u64,
    dataset_sha256: String,
    conditioning_width: usize,
    hidden_width: usize,
    embedding_width: usize,
    completed_updates: u32,
    planned_updates: u32,
    model_sha256: String,
    optimizer_sha256: String,
}

#[derive(Serialize)]
struct FixtureReport {
    format_version: u16,
    trainer_id: &'static str,
    trainer_revision: &'static str,
    optimizer: &'static str,
    seed: u64,
    updates: usize,
    loss_start: f64,
    loss_end: f64,
    dataset_sha256: String,
    model_id: String,
    artifact_revision: u64,
    artifact_sha256: String,
    conditioning_schema: String,
    conditioning_width: usize,
    generated_bytes_hex: String,
    external_llm_calls: u32,
    learned_competence_claimed: bool,
    held_out: Option<DecoderEvaluation>,
}

#[derive(Serialize)]
struct DecoderEvaluation {
    dataset_sha256: String,
    examples: usize,
    exact_match_fraction: f64,
    positionwise_byte_accuracy: f64,
    learned_competence_claimed: bool,
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        (1..=20_000).contains(&args.steps),
        "training steps must be in 1..=20000"
    );
    ensure!(
        args.learning_rate.is_finite() && (0.00001..=0.02).contains(&args.learning_rate),
        "learning rate is outside its supported bounds"
    );
    ensure!(
        !args.model_id.is_empty() && args.model_id.len() <= 96,
        "model id is invalid"
    );
    ensure!(
        args.artifact_revision > 0,
        "artifact revision must be positive"
    );
    ensure!(
        args.resume_state.is_none() || args.checkpoint_state.is_some(),
        "resume requires a checkpoint destination"
    );
    let examples = load_examples(args.dataset_jsonl.as_deref())?;
    let conditioning_width = examples[0].conditioning.len();
    ensure!(
        (1..=16_384).contains(&conditioning_width)
            && examples.iter().all(|example| {
                example.conditioning.len() == conditioning_width
                    && example.conditioning.iter().all(|value| value.is_finite())
            }),
        "decoder dataset conditioning dimensions or values are invalid"
    );
    let target_bytes = examples
        .iter()
        .map(Example::target)
        .collect::<Result<Vec<_>>>()?;
    let dataset_sha256 = sha256(&serde_json::to_vec(&examples)?);
    let train_rows = examples
        .iter()
        .map(serde_json::to_vec)
        .collect::<std::result::Result<BTreeSet<_>, _>>()?;
    let eval_examples = if let Some(path) = &args.eval_dataset_jsonl {
        let eval_bytes = read_bounded(path, MAX_DATASET_BYTES)?;
        ensure!(
            eval_bytes.len() <= MAX_DATASET_BYTES,
            "held-out dataset exceeds 64 MiB"
        );
        let rows = load_examples(Some(path))?;
        ensure!(
            rows.iter()
                .all(|row| row.conditioning.len() == conditioning_width),
            "held-out conditioning width differs from training data"
        );
        let eval_rows = rows
            .iter()
            .map(serde_json::to_vec)
            .collect::<std::result::Result<BTreeSet<_>, _>>()?;
        ensure!(
            train_rows.is_disjoint(&eval_rows),
            "held-out dataset overlaps training rows"
        );
        Some((rows, sha256(&eval_bytes)))
    } else {
        None
    };
    fs::create_dir_all(&args.output_dir)?;

    let device = match args.device {
        DeviceChoice::Cpu => Device::flex(),
        DeviceChoice::Cuda => {
            #[cfg(feature = "cuda")]
            {
                Device::cuda(args.gpu_index)
            }
            #[cfg(not(feature = "cuda"))]
            {
                anyhow::bail!("CUDA requested; rebuild research lab with --features cuda")
            }
        }
    };
    device.seed(args.seed);
    let train_device = device.clone().autodiff();
    let mut model = NativeByteDecoder::new(
        conditioning_width,
        args.hidden_width,
        args.embedding_width,
        &train_device,
    )?;
    let mut optimizer = AdamConfig::new().init();
    let criterion = CrossEntropyLossConfig::new().init(&train_device);
    let mut completed_updates = 0usize;

    if let Some(path) = &args.resume_state {
        let checkpoint_bytes = read_bounded(path, MAX_CHECKPOINT_BYTES)?;
        let (metadata, model_state, optimizer_state) = decode_checkpoint(&checkpoint_bytes)?;
        ensure!(
            metadata.format_version == 1
                && metadata.trainer_id == TRAINER_ID
                && metadata.trainer_revision == TRAINER_REVISION
                && metadata.model_id == args.model_id
                && metadata.artifact_revision == args.artifact_revision
                && metadata.seed == args.seed
                && metadata.learning_rate_bits == args.learning_rate.to_bits()
                && metadata.dataset_sha256 == dataset_sha256
                && metadata.conditioning_width == conditioning_width
                && metadata.hidden_width == args.hidden_width
                && metadata.embedding_width == args.embedding_width
                && metadata.completed_updates <= metadata.planned_updates
                && metadata.planned_updates <= args.steps as u32
                && metadata.completed_updates <= args.steps as u32,
            "native decoder checkpoint does not match this training run"
        );
        model = model.try_load_record(ModuleRecord::from_bytes(Bytes::from_bytes_vec(
            model_state,
        ))?)?;
        optimizer = optimizer.from_bytes(Bytes::from_bytes_vec(optimizer_state))?;
        completed_updates = metadata.completed_updates as usize;
    }
    ensure!(
        completed_updates <= args.steps,
        "checkpoint is beyond planned update count"
    );
    let mut loss_start = None;
    let mut loss_end = 0.0f64;

    let start_update = completed_updates;
    for update in start_update..args.steps {
        let index = (update.wrapping_add(args.seed as usize)) % examples.len();
        let example = &examples[index];
        let target = &target_bytes[index];
        let conditioning = Tensor::from_data(
            TensorData::new(example.conditioning.clone(), [1, conditioning_width]),
            &train_device,
        );
        let mut recurrent = model.initial_state(1, &train_device)?;
        let mut previous = NATIVE_DECODER_BOS;
        let mut logits_by_step = Vec::with_capacity(target.len() + 1);
        let mut labels = target
            .iter()
            .map(|byte| i32::from(*byte))
            .collect::<Vec<_>>();
        labels.push(i32::from(NATIVE_DECODER_EOS));
        for expected in &labels {
            let token = Tensor::<1, Int>::from_data(
                TensorData::new(vec![i32::from(previous)], [1]),
                &train_device,
            );
            let (logits, next_state) =
                model.forward_step(token, recurrent, conditioning.clone())?;
            recurrent = next_state;
            logits_by_step.push(logits);
            previous = *expected as u16;
        }
        let logits = Tensor::cat(logits_by_step, 0);
        let label_tensor = Tensor::<1, Int>::from_data(
            TensorData::new(labels.clone(), [labels.len()]),
            &train_device,
        );
        let loss = criterion.forward(logits, label_tensor).mean();
        let value = loss.clone().into_data().try_to_vec::<f32>()?[0] as f64;
        loss_start.get_or_insert(value);
        loss_end = value;
        let gradients = GradientsParams::from_grads(loss.backward(), &model);
        model = optimizer.step(args.learning_rate, model, gradients);
        completed_updates = update + 1;
        if let Some(path) = &args.checkpoint_state {
            let (metadata, model_state, optimizer_state) = checkpoint_parts(
                &args,
                &dataset_sha256,
                conditioning_width,
                completed_updates,
                &model,
                &optimizer,
            )?;
            write_checkpoint_atomic(
                path,
                &encode_checkpoint(&metadata, &model_state, &optimizer_state)?,
            )?;
        }
    }

    let (manifest_bytes, checkpoint) = encode_native_decoder_artifact(
        &args.model_id,
        args.artifact_revision,
        completed_updates as u64,
        &model,
    )?;
    let manifest = cogfabric_jev_model::native_decoder::NativeDecoderManifest::deserialize(
        &mut serde_json::Deserializer::from_slice(&manifest_bytes),
    )?;
    write_new(&args.output_dir.join("manifest.json"), &manifest_bytes)?;
    write_new(&args.output_dir.join("model.bpk"), &checkpoint)?;
    let loaded = LoadedNativeDecoder::load_bytes(&manifest_bytes, &checkpoint, device)?;
    let fixture_conditioning = &examples[0].conditioning;
    let generated = loaded.generate_incremental(
        fixture_conditioning,
        16,
        |_| {
            Ok((0u16..=255)
                .chain(std::iter::once(NATIVE_DECODER_EOS))
                .collect())
        },
        |_| Ok(()),
    )?;
    let held_out = if let Some((rows, eval_digest)) = eval_examples {
        let mut exact = 0usize;
        let mut matched_bytes = 0usize;
        let mut total_bytes = 0usize;
        for row in &rows {
            let target = row.target()?;
            let generated = loaded.generate_incremental(
                &row.conditioning,
                target.len().clamp(1, MAX_SEQUENCE_BYTES),
                |_| {
                    Ok((0u16..=255)
                        .chain(std::iter::once(NATIVE_DECODER_EOS))
                        .collect())
                },
                |_| Ok(()),
            )?;
            if generated == target {
                exact += 1;
            }
            matched_bytes += generated
                .iter()
                .zip(&target)
                .filter(|(a, b)| a == b)
                .count();
            total_bytes += target.len();
        }
        Some(DecoderEvaluation {
            dataset_sha256: eval_digest,
            examples: rows.len(),
            exact_match_fraction: exact as f64 / rows.len() as f64,
            positionwise_byte_accuracy: matched_bytes as f64 / total_bytes as f64,
            learned_competence_claimed: false,
        })
    } else {
        None
    };
    let report = FixtureReport {
        format_version: 1,
        trainer_id: TRAINER_ID,
        trainer_revision: TRAINER_REVISION,
        optimizer: "Adam + byte-level autoregressive cross-entropy",
        seed: args.seed,
        updates: completed_updates,
        loss_start: loss_start.unwrap_or(0.0),
        loss_end,
        dataset_sha256,
        model_id: args.model_id,
        artifact_revision: args.artifact_revision,
        artifact_sha256: manifest.checkpoint_sha256,
        conditioning_schema: manifest.conditioning_schema,
        conditioning_width,
        generated_bytes_hex: generated.iter().map(|b| format!("{b:02x}")).collect(),
        external_llm_calls: 0,
        learned_competence_claimed: false,
        held_out,
    };
    let report_bytes = serde_json::to_vec_pretty(&report)?;
    let report_path = args
        .report
        .unwrap_or_else(|| args.output_dir.join("report.json"));
    write_new(&report_path, &report_bytes)?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

fn load_examples(path: Option<&Path>) -> Result<Vec<Example>> {
    let Some(path) = path else {
        return Ok(vec![Example {
            conditioning: vec![0.25, 0.75, -0.25, 0.5],
            target_utf8: Some("OK".into()),
            target_bytes_hex: None,
        }]);
    };
    let bytes = read_bounded(path, MAX_DATASET_BYTES)?;
    ensure!(
        bytes.len() <= MAX_DATASET_BYTES,
        "decoder JSONL exceeds byte limit"
    );
    let contents = std::str::from_utf8(&bytes).context("decoder JSONL is not UTF-8")?;
    let mut examples = Vec::new();
    for (line_number, line) in contents.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        ensure!(
            line.len() <= 1024 * 1024,
            "decoder JSONL row exceeds byte limit"
        );
        let example: Example = serde_json::from_str(line)
            .with_context(|| format!("invalid decoder JSONL row {}", line_number + 1))?;
        example.target()?;
        examples.push(example);
        ensure!(
            examples.len() <= MAX_EXAMPLES,
            "decoder dataset has too many rows"
        );
    }
    ensure!(!examples.is_empty(), "decoder dataset is empty");
    Ok(examples)
}

fn checkpoint_parts(
    args: &Args,
    dataset_sha256: &str,
    conditioning_width: usize,
    completed_updates: usize,
    model: &NativeByteDecoder,
    optimizer: &ModuleOptimizer,
) -> Result<(CheckpointMetadata, Vec<u8>, Vec<u8>)> {
    let model_state = model.clone().into_record().into_bytes()?.to_vec();
    let optimizer_state = optimizer.clone().into_bytes()?.to_vec();
    let metadata = CheckpointMetadata {
        format_version: 1,
        trainer_id: TRAINER_ID.into(),
        trainer_revision: TRAINER_REVISION.into(),
        model_id: args.model_id.clone(),
        artifact_revision: args.artifact_revision,
        seed: args.seed,
        learning_rate_bits: args.learning_rate.to_bits(),
        dataset_sha256: dataset_sha256.to_owned(),
        conditioning_width,
        hidden_width: args.hidden_width,
        embedding_width: args.embedding_width,
        completed_updates: completed_updates as u32,
        planned_updates: args.steps as u32,
        model_sha256: sha256(&model_state),
        optimizer_sha256: sha256(&optimizer_state),
    };
    Ok((metadata, model_state, optimizer_state))
}

fn encode_checkpoint(
    metadata: &CheckpointMetadata,
    model: &[u8],
    optimizer: &[u8],
) -> Result<Vec<u8>> {
    ensure!(
        metadata.model_sha256 == sha256(model) && metadata.optimizer_sha256 == sha256(optimizer),
        "decoder checkpoint state digest mismatch"
    );
    let header = serde_json::to_vec(metadata)?;
    ensure!(
        header.len() <= 16 * 1024,
        "decoder checkpoint header exceeds limit"
    );
    let total = 8usize + 4 + header.len() + 8 + model.len() + 8 + optimizer.len();
    ensure!(
        total <= MAX_CHECKPOINT_BYTES,
        "decoder checkpoint exceeds byte limit"
    );
    let mut bytes = Vec::with_capacity(total);
    bytes.extend_from_slice(CHECKPOINT_MAGIC);
    bytes.extend_from_slice(&(header.len() as u32).to_le_bytes());
    bytes.extend_from_slice(&header);
    bytes.extend_from_slice(&(model.len() as u64).to_le_bytes());
    bytes.extend_from_slice(model);
    bytes.extend_from_slice(&(optimizer.len() as u64).to_le_bytes());
    bytes.extend_from_slice(optimizer);
    Ok(bytes)
}

fn decode_checkpoint(bytes: &[u8]) -> Result<(CheckpointMetadata, Vec<u8>, Vec<u8>)> {
    ensure!(
        bytes.len() <= MAX_CHECKPOINT_BYTES && bytes.starts_with(CHECKPOINT_MAGIC),
        "invalid decoder checkpoint framing"
    );
    let mut offset = 8;
    let header_len = read_u32(bytes, &mut offset)? as usize;
    ensure!(
        header_len > 0 && header_len <= 16 * 1024,
        "invalid decoder checkpoint header length"
    );
    let header = take(bytes, &mut offset, header_len)?;
    let metadata: CheckpointMetadata = serde_json::from_slice(header)?;
    ensure!(
        serde_json::to_vec(&metadata)? == header,
        "decoder checkpoint header is not canonical"
    );
    ensure!(
        metadata.format_version == 1
            && metadata.trainer_id == TRAINER_ID
            && metadata.trainer_revision == TRAINER_REVISION
            && metadata.artifact_revision > 0
            && metadata.planned_updates > 0
            && metadata.completed_updates > 0
            && metadata.completed_updates <= metadata.planned_updates
            && f64::from_bits(metadata.learning_rate_bits).is_finite()
            && (0.00001..=0.02).contains(&f64::from_bits(metadata.learning_rate_bits))
            && valid_sha256(&metadata.dataset_sha256)
            && valid_sha256(&metadata.model_sha256)
            && valid_sha256(&metadata.optimizer_sha256),
        "decoder checkpoint metadata is invalid"
    );
    let model_len = read_u64(bytes, &mut offset)? as usize;
    ensure!(
        model_len > 0 && model_len <= MAX_ARTIFACT_BYTES,
        "invalid decoder model checkpoint length"
    );
    let model = take(bytes, &mut offset, model_len)?.to_vec();
    let optimizer_len = read_u64(bytes, &mut offset)? as usize;
    ensure!(
        optimizer_len > 0 && optimizer_len <= MAX_ARTIFACT_BYTES,
        "invalid decoder optimizer checkpoint length"
    );
    let optimizer = take(bytes, &mut offset, optimizer_len)?.to_vec();
    ensure!(
        offset == bytes.len(),
        "decoder checkpoint contains trailing bytes"
    );
    ensure!(
        metadata.model_sha256 == sha256(&model) && metadata.optimizer_sha256 == sha256(&optimizer),
        "decoder checkpoint digest mismatch"
    );
    Ok((metadata, model, optimizer))
}

fn write_checkpoint_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let parent = path.parent().context("checkpoint path has no parent")?;
    ensure!(
        parent.is_dir(),
        "checkpoint parent must be an existing directory"
    );
    let file_name = path
        .file_name()
        .context("checkpoint path has no filename")?
        .to_string_lossy();
    let temporary = parent.join(format!(".{file_name}.{}.tmp", uuid::Uuid::new_v4()));
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW)
        .open(&temporary)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    drop(file);
    if let Err(error) = fs::rename(&temporary, path) {
        let _ = fs::remove_file(&temporary);
        return Err(error.into());
    }
    fs::File::open(parent)?.sync_all()?;
    Ok(())
}

fn write_new(path: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        ensure!(parent.is_dir(), "artifact destination parent must exist");
    }
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW)
        .open(path)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(())
}

fn decode_hex(hex: &str) -> Result<Vec<u8>> {
    ensure!(
        hex.len().is_multiple_of(2) && hex.len() <= MAX_SEQUENCE_BYTES * 2,
        "target hex is invalid or too long"
    );
    hex.as_bytes()
        .chunks_exact(2)
        .map(|pair| {
            let text = std::str::from_utf8(pair)?;
            u8::from_str_radix(text, 16).map_err(Into::into)
        })
        .collect()
}

fn take<'a>(bytes: &'a [u8], offset: &mut usize, count: usize) -> Result<&'a [u8]> {
    let end = offset
        .checked_add(count)
        .filter(|end| *end <= bytes.len())
        .context("truncated decoder checkpoint")?;
    let result = &bytes[*offset..end];
    *offset = end;
    Ok(result)
}

fn read_u32(bytes: &[u8], offset: &mut usize) -> Result<u32> {
    Ok(u32::from_le_bytes(take(bytes, offset, 4)?.try_into()?))
}

fn read_u64(bytes: &[u8], offset: &mut usize) -> Result<u64> {
    Ok(u64::from_le_bytes(take(bytes, offset, 8)?.try_into()?))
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

fn valid_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoint_roundtrip_binds_model_optimizer_and_run_identity() {
        let metadata = CheckpointMetadata {
            format_version: 1,
            trainer_id: TRAINER_ID.into(),
            trainer_revision: TRAINER_REVISION.into(),
            model_id: "fixture.decoder".into(),
            artifact_revision: 1,
            seed: 1,
            learning_rate_bits: 0.001f64.to_bits(),
            dataset_sha256: "a".repeat(64),
            conditioning_width: 4,
            hidden_width: 16,
            embedding_width: 8,
            completed_updates: 1,
            planned_updates: 2,
            model_sha256: sha256(b"model"),
            optimizer_sha256: sha256(b"optimizer"),
        };
        let checkpoint = encode_checkpoint(&metadata, b"model", b"optimizer").unwrap();
        let (decoded, model, optimizer) = decode_checkpoint(&checkpoint).unwrap();
        assert_eq!(decoded.model_sha256, metadata.model_sha256);
        assert_eq!(model, b"model");
        assert_eq!(optimizer, b"optimizer");
        let mut corrupt = checkpoint;
        let index = corrupt.len() - 1;
        corrupt[index] ^= 0x80;
        assert!(decode_checkpoint(&corrupt).is_err());
    }

    #[test]
    fn fixture_and_jsonl_hex_examples_are_bounded_and_unambiguous() {
        let fixture = load_examples(None).unwrap();
        assert_eq!(fixture[0].target().unwrap(), b"OK");
        let hex = Example {
            conditioning: vec![0.0],
            target_utf8: None,
            target_bytes_hex: Some("00ff".into()),
        };
        assert_eq!(hex.target().unwrap(), [0, 255]);
        let ambiguous = Example {
            conditioning: vec![0.0],
            target_utf8: Some("a".into()),
            target_bytes_hex: Some("61".into()),
        };
        assert!(ambiguous.target().is_err());
    }
}
