//! Trainable byte-level modality encoders and immutable artifact bundles.
//!
//! The current encoder consumes ordered byte IDs with a recurrent sequence
//! model. Legacy histogram artifacts remain loadable for compatibility, but
//! new training and artifact creation use the order-aware architecture.

use anyhow::{ensure, Context, Result};
use burn::{
    module::{Module, Param},
    nn::{Embedding, EmbeddingConfig, Linear, LinearConfig, Lstm, LstmConfig, LstmState},
    store::ModuleRecord,
    tensor::{activation, Bytes, Device, Int, Tensor, TensorData},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const MODALITY_ENCODER_ARCHITECTURE_ID: &str = "jev.modality.byte_lstm";
pub const MODALITY_ENCODER_ARCHITECTURE_REVISION: &str = "1";
pub const MODALITY_ENCODER_FEATURE_SCHEMA: &str = "ordered_byte_ids/v1";
pub const MODALITY_ENCODER_INPUT_WIDTH: usize = 258;
pub const MODALITY_ENCODER_DEFAULT_EMBEDDING_WIDTH: usize = 32;
pub const MODALITY_ENCODER_DEFAULT_HIDDEN_WIDTH: usize = 64;
pub const MODALITY_ENCODER_DEFAULT_SEQUENCE_LENGTH: usize = 256;
pub const MODALITY_ENCODER_MAX_SEQUENCE_LENGTH: usize = 4096;
const LEGACY_ARCHITECTURE_ID: &str = "jev.modality.byte_histogram_projection";
const LEGACY_FEATURE_SCHEMA: &str = "normalized_byte_histogram/v1";
const LEGACY_INPUT_WIDTH: usize = 256;
const BUNDLE_MAGIC: &[u8] = b"CGF-MODALITY-ENCODER\0\x01";
const MAX_MANIFEST_BYTES: usize = 16 * 1024;
const MAX_CHECKPOINT_BYTES: usize = 16 * 1024 * 1024;

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ModalityEncoderManifest {
    pub format_version: u16,
    pub artifact_id: String,
    pub modality: String,
    pub architecture_id: String,
    pub architecture_revision: String,
    pub feature_schema: String,
    pub input_width: usize,
    pub output_width: usize,
    pub training_steps: u64,
    pub training_seed: u64,
    pub training_data_sha256: String,
    pub parameter_count: usize,
    pub checkpoint_sha256: String,
    #[serde(default)]
    pub embedding_width: usize,
    #[serde(default)]
    pub hidden_width: usize,
    #[serde(default)]
    pub max_sequence_length: usize,
}

impl ModalityEncoderManifest {
    pub fn validate(&self, checkpoint: &[u8]) -> Result<()> {
        let legacy = self.format_version == 1
            && self.architecture_id == LEGACY_ARCHITECTURE_ID
            && self.architecture_revision == "1"
            && self.feature_schema == LEGACY_FEATURE_SCHEMA
            && self.input_width == LEGACY_INPUT_WIDTH
            && self.embedding_width == 0
            && self.hidden_width == 0
            && self.max_sequence_length == 0
            && self.parameter_count == self.input_width * self.output_width + self.output_width;
        let ordered = self.format_version == 2
            && self.architecture_id == MODALITY_ENCODER_ARCHITECTURE_ID
            && self.architecture_revision == MODALITY_ENCODER_ARCHITECTURE_REVISION
            && self.feature_schema == MODALITY_ENCODER_FEATURE_SCHEMA
            && self.input_width == MODALITY_ENCODER_INPUT_WIDTH
            && (2..=256).contains(&self.embedding_width)
            && (4..=1024).contains(&self.hidden_width)
            && (16..=MODALITY_ENCODER_MAX_SEQUENCE_LENGTH).contains(&self.max_sequence_length)
            && self.parameter_count
                == self.input_width * self.embedding_width
                    + 4 * (self.embedding_width + self.hidden_width + 2) * self.hidden_width
                    + self.output_width * self.hidden_width
                    + self.output_width;
        ensure!(
            (legacy || ordered)
                && valid_id(&self.artifact_id, 128)
                && valid_id(&self.modality, 64)
                && self.output_width > 0
                && self.output_width <= 4096
                && self.training_steps > 0
                && is_sha256(&self.training_data_sha256)
                && checkpoint.len() <= MAX_CHECKPOINT_BYTES,
            "Modality encoder artifact metadata is incompatible or exceeds its limits (version={}, architecture={}, parameter_count={}, ordered={ordered})",
            self.format_version,
            self.architecture_id,
            self.parameter_count
        );
        ensure!(
            self.checkpoint_sha256 == hex_digest(checkpoint),
            "Modality encoder checkpoint digest mismatch"
        );
        Ok(())
    }
}

#[derive(Module, Debug)]
pub struct ByteHistogramProjection {
    projection: Linear,
    input_width: usize,
    output_width: usize,
}

/// Order-aware byte sequence encoder. Runtime input is bounded into recurrent
/// windows, and the final hidden state is projected into the cognitive latent
/// width. Input order is retained across windows.
#[derive(Module, Debug)]
pub struct OrderedByteSequenceEncoder {
    embedding: Embedding,
    recurrent: Lstm,
    projection: Linear,
    embedding_width: usize,
    hidden_width: usize,
    output_width: usize,
    max_sequence_length: usize,
}

impl OrderedByteSequenceEncoder {
    pub fn new(
        output_width: usize,
        embedding_width: usize,
        hidden_width: usize,
        max_sequence_length: usize,
        device: &Device,
    ) -> Result<Self> {
        ensure!(
            (1..=4096).contains(&output_width)
                && (2..=256).contains(&embedding_width)
                && (4..=1024).contains(&hidden_width)
                && (16..=MODALITY_ENCODER_MAX_SEQUENCE_LENGTH).contains(&max_sequence_length),
            "Order-aware encoder dimensions are outside the supported bounds"
        );
        Ok(Self {
            embedding: EmbeddingConfig::new(MODALITY_ENCODER_INPUT_WIDTH, embedding_width)
                .init(device),
            recurrent: LstmConfig::new(embedding_width, hidden_width, true).init(device),
            projection: LinearConfig::new(hidden_width, output_width).init(device),
            embedding_width,
            hidden_width,
            output_width,
            max_sequence_length,
        })
    }

    pub fn forward_bytes(&self, bytes: &[u8], device: &Device) -> Result<Tensor<2>> {
        ensure!(!bytes.is_empty(), "Ordered encoder input must be non-empty");
        let ids = bytes
            .iter()
            .map(|byte| i32::from(*byte))
            .collect::<Vec<_>>();
        let mut state = LstmState::initial([1, self.hidden_width], device);
        for window in ids.chunks(self.max_sequence_length) {
            let tokens = Tensor::<2, Int>::from_data(
                TensorData::new(window.to_vec(), [1, window.len()]),
                device,
            );
            let embedded = self.embedding.forward(tokens);
            let (_, next_state) = self.recurrent.forward(embedded, Some(state));
            state = next_state;
        }
        ensure!(
            self.embedding_width > 0,
            "Ordered encoder embedding configuration is invalid"
        );
        Ok(activation::tanh(self.projection.forward(state.hidden)))
    }

    fn parameter_count(&self) -> usize {
        self.embedding.num_params() + self.recurrent.num_params() + self.projection.num_params()
    }
}

impl ByteHistogramProjection {
    fn new(output_width: usize, device: &Device, seed: u64) -> Result<Self> {
        ensure!(
            (1..=4096).contains(&output_width),
            "Invalid encoder output width"
        );
        let mut projection = LinearConfig::new(LEGACY_INPUT_WIDTH, output_width).init(device);
        let scale = (1.0 / LEGACY_INPUT_WIDTH as f32).sqrt();
        let mut state = seed.max(1);
        let mut next_value = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let unit = (state as u32) as f32 / u32::MAX as f32;
            (unit * 2.0 - 1.0) * scale
        };
        let weights = (0..LEGACY_INPUT_WIDTH * output_width)
            .map(|_| next_value())
            .collect::<Vec<_>>();
        projection.weight = Param::from_tensor(Tensor::from_data(
            TensorData::new(weights, [LEGACY_INPUT_WIDTH, output_width]),
            device,
        ));
        projection.bias = Some(Param::from_tensor(Tensor::zeros([output_width], device)));
        Ok(Self {
            projection,
            input_width: LEGACY_INPUT_WIDTH,
            output_width,
        })
    }

    fn forward(&self, features: Tensor<2>) -> Result<Tensor<2>> {
        ensure!(
            features.shape()[1] == self.input_width,
            "Modality encoder input width mismatch"
        );
        Ok(activation::tanh(self.projection.forward(features)))
    }

    fn parameter_count(&self) -> usize {
        self.projection.num_params()
    }
}

/// A checked, inference-ready learned encoder loaded from a versioned bundle.
pub struct LoadedModalityEncoder {
    pub manifest: ModalityEncoderManifest,
    model: LoadedEncoderModel,
    device: Device,
}

enum LoadedEncoderModel {
    Legacy(ByteHistogramProjection),
    Ordered(Box<OrderedByteSequenceEncoder>),
}

/// Validate and inspect an encoder artifact without allocating model tensors.
pub fn inspect_bundle(bundle: &[u8]) -> Result<ModalityEncoderManifest> {
    let (manifest_bytes, checkpoint) = decode_bundle(bundle)?;
    let manifest: ModalityEncoderManifest =
        serde_json::from_slice(&manifest_bytes).context("Invalid modality encoder manifest")?;
    manifest.validate(&checkpoint)?;
    Ok(manifest)
}

/// Decode a checked artifact bundle into its versioned manifest and tensor
/// checkpoint for independent storage or registry ingestion.
pub fn decode_artifact_bundle(bundle: &[u8]) -> Result<(ModalityEncoderManifest, Vec<u8>)> {
    let (manifest_bytes, checkpoint) = decode_bundle(bundle)?;
    let manifest: ModalityEncoderManifest =
        serde_json::from_slice(&manifest_bytes).context("Invalid modality encoder manifest")?;
    manifest.validate(&checkpoint)?;
    Ok((manifest, checkpoint))
}

impl LoadedModalityEncoder {
    pub fn load_bytes(bundle: &[u8], device: Device) -> Result<Self> {
        let (manifest_bytes, checkpoint) = decode_bundle(bundle)?;
        let manifest: ModalityEncoderManifest =
            serde_json::from_slice(&manifest_bytes).context("Invalid modality encoder manifest")?;
        manifest.validate(&checkpoint)?;
        let record = ModuleRecord::from_bytes(Bytes::from_bytes_vec(checkpoint))?;
        let model = if manifest.format_version == 1 {
            LoadedEncoderModel::Legacy(
                ByteHistogramProjection::new(
                    manifest.output_width,
                    &device,
                    manifest.training_seed,
                )?
                .try_load_record(record)?,
            )
        } else {
            LoadedEncoderModel::Ordered(Box::new(
                OrderedByteSequenceEncoder::new(
                    manifest.output_width,
                    manifest.embedding_width,
                    manifest.hidden_width,
                    manifest.max_sequence_length,
                    &device,
                )?
                .try_load_record(record)?,
            ))
        };
        let parameter_count = match &model {
            LoadedEncoderModel::Legacy(model) => model.parameter_count(),
            LoadedEncoderModel::Ordered(model) => model.parameter_count(),
        };
        ensure!(
            parameter_count == manifest.parameter_count,
            "Modality encoder parameter count mismatch"
        );
        Ok(Self {
            manifest,
            model,
            device,
        })
    }

    pub fn encode_batch(&self, payloads: &[Vec<u8>]) -> Result<Vec<Vec<f32>>> {
        ensure!(
            !payloads.is_empty() && payloads.len() <= 64,
            "Invalid modality encoder batch size"
        );
        let total_bytes = payloads
            .iter()
            .try_fold(0usize, |total, item| total.checked_add(item.len()))
            .context("Modality encoder batch size overflow")?;
        ensure!(
            total_bytes <= 2 * 1024 * 1024 && payloads.iter().all(|p| !p.is_empty()),
            "Modality encoder batch exceeds bounds"
        );
        payloads
            .iter()
            .map(|payload| match &self.model {
                LoadedEncoderModel::Legacy(model) => {
                    let features = byte_histogram(payload);
                    let input = Tensor::from_data(
                        TensorData::new(features.to_vec(), [1, LEGACY_INPUT_WIDTH]),
                        &self.device,
                    );
                    model
                        .forward(input)?
                        .into_data()
                        .try_to_vec::<f32>()
                        .map_err(Into::into)
                }
                LoadedEncoderModel::Ordered(model) => model
                    .forward_bytes(payload, &self.device)?
                    .into_data()
                    .try_to_vec::<f32>()
                    .map_err(Into::into),
            })
            .collect()
    }

    pub fn device(&self) -> &Device {
        &self.device
    }
}

/// Extracts stable, bounded features before learned projection. This is an
/// input representation only; modality identity is bound in the artifact.
pub fn byte_histogram(payload: &[u8]) -> [f32; LEGACY_INPUT_WIDTH] {
    let mut features = [0.0; LEGACY_INPUT_WIDTH];
    if payload.is_empty() {
        return features;
    }
    for byte in payload {
        features[*byte as usize] += 1.0;
    }
    let scale = (payload.len() as f32).sqrt().recip();
    features.iter_mut().for_each(|value| *value *= scale);
    features
}

/// Serialize a trained model as an immutable, versioned artifact bundle.
pub fn encode_artifact_bundle(
    artifact_id: impl Into<String>,
    modality: impl Into<String>,
    model: &ByteHistogramProjection,
    training_steps: u64,
    training_seed: u64,
    training_data_sha256: impl Into<String>,
) -> Result<Vec<u8>> {
    let checkpoint = checkpoint_bytes(model)?;
    let manifest = ModalityEncoderManifest {
        format_version: 1,
        artifact_id: artifact_id.into(),
        modality: modality.into(),
        architecture_id: LEGACY_ARCHITECTURE_ID.into(),
        architecture_revision: "1".into(),
        feature_schema: LEGACY_FEATURE_SCHEMA.into(),
        input_width: LEGACY_INPUT_WIDTH,
        output_width: model.output_width,
        training_steps,
        training_seed,
        training_data_sha256: training_data_sha256.into(),
        parameter_count: model.parameter_count(),
        checkpoint_sha256: hex_digest(&checkpoint),
        embedding_width: 0,
        hidden_width: 0,
        max_sequence_length: 0,
    };
    encode_bundle(manifest, checkpoint)
}

/// Serialize a new order-aware encoder artifact. Histogram artifacts continue
/// to load through the legacy path but are not emitted by current trainers.
pub fn encode_ordered_artifact_bundle(
    artifact_id: impl Into<String>,
    modality: impl Into<String>,
    model: &OrderedByteSequenceEncoder,
    training_steps: u64,
    training_seed: u64,
    training_data_sha256: impl Into<String>,
) -> Result<Vec<u8>> {
    let checkpoint = checkpoint_bytes_ordered(model)?;
    let manifest = ModalityEncoderManifest {
        format_version: 2,
        artifact_id: artifact_id.into(),
        modality: modality.into(),
        architecture_id: MODALITY_ENCODER_ARCHITECTURE_ID.into(),
        architecture_revision: MODALITY_ENCODER_ARCHITECTURE_REVISION.into(),
        feature_schema: MODALITY_ENCODER_FEATURE_SCHEMA.into(),
        input_width: MODALITY_ENCODER_INPUT_WIDTH,
        output_width: model.output_width,
        training_steps,
        training_seed,
        training_data_sha256: training_data_sha256.into(),
        parameter_count: model.parameter_count(),
        checkpoint_sha256: hex_digest(&checkpoint),
        embedding_width: model.embedding_width,
        hidden_width: model.hidden_width,
        max_sequence_length: model.max_sequence_length,
    };
    encode_bundle(manifest, checkpoint)
}

fn encode_bundle(manifest: ModalityEncoderManifest, checkpoint: Vec<u8>) -> Result<Vec<u8>> {
    manifest.validate(&checkpoint)?;
    let manifest = serde_json::to_vec(&manifest)?;
    ensure!(
        manifest.len() <= MAX_MANIFEST_BYTES,
        "Modality encoder manifest exceeds limit"
    );
    let mut bundle =
        Vec::with_capacity(BUNDLE_MAGIC.len() + 4 + manifest.len() + 8 + checkpoint.len());
    bundle.extend_from_slice(BUNDLE_MAGIC);
    bundle.extend_from_slice(&u32::try_from(manifest.len())?.to_be_bytes());
    bundle.extend_from_slice(&manifest);
    bundle.extend_from_slice(&u64::try_from(checkpoint.len())?.to_be_bytes());
    bundle.extend_from_slice(&checkpoint);
    Ok(bundle)
}

fn decode_bundle(bundle: &[u8]) -> Result<(Vec<u8>, Vec<u8>)> {
    let header = BUNDLE_MAGIC.len();
    ensure!(
        bundle.len() >= header + 12 && bundle.starts_with(BUNDLE_MAGIC),
        "Invalid modality encoder bundle framing"
    );
    let manifest_len = u32::from_be_bytes(bundle[header..header + 4].try_into()?) as usize;
    ensure!(
        manifest_len > 0 && manifest_len <= MAX_MANIFEST_BYTES,
        "Modality encoder manifest length invalid"
    );
    let checkpoint_len_offset = header + 4 + manifest_len;
    ensure!(
        checkpoint_len_offset + 8 <= bundle.len(),
        "Modality encoder bundle truncated"
    );
    let checkpoint_len =
        u64::from_be_bytes(bundle[checkpoint_len_offset..checkpoint_len_offset + 8].try_into()?)
            as usize;
    let checkpoint_offset = checkpoint_len_offset + 8;
    ensure!(
        checkpoint_len <= MAX_CHECKPOINT_BYTES
            && checkpoint_offset.checked_add(checkpoint_len) == Some(bundle.len()),
        "Modality encoder checkpoint length invalid"
    );
    Ok((
        bundle[header + 4..checkpoint_len_offset].to_vec(),
        bundle[checkpoint_offset..].to_vec(),
    ))
}

fn checkpoint_bytes(model: &ByteHistogramProjection) -> Result<Vec<u8>> {
    Ok(model.clone().into_record().into_bytes()?.to_vec())
}

fn checkpoint_bytes_ordered(model: &OrderedByteSequenceEncoder) -> Result<Vec<u8>> {
    Ok(model.clone().into_record().into_bytes()?.to_vec())
}

fn valid_id(id: &str, max_len: usize) -> bool {
    !id.is_empty()
        && id.len() <= max_len
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
}

fn is_sha256(hash: &str) -> bool {
    hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit())
}
fn hex_digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

#[cfg(feature = "training")]
pub mod training {
    //! Minimal deterministic training fixture for validating the full artifact path.
    use super::*;
    use burn::{
        optim::{AdamConfig, GradientsParams},
        store::ModuleRecord,
        tensor::Bytes,
    };

    /// Opaque-to-callers training state required for exact optimizer recovery.
    /// The CLI wraps these Burn records in an identity-checked, checksummed
    /// envelope before writing them to disk.
    #[derive(Clone, Debug)]
    pub struct EncoderTrainingCheckpoint {
        pub completed_updates: usize,
        pub model_state: Vec<u8>,
        pub optimizer_state: Vec<u8>,
    }

    #[derive(Clone, Copy, Debug, Default)]
    pub struct EncoderTrainingMetrics {
        pub loss_start: f64,
        pub loss_end: f64,
    }

    /// Train one modality-specific projection against caller supplied feature
    /// vectors and target latents. This is an infrastructure primitive, not a
    /// general modality training recipe.
    #[derive(Clone, Debug)]
    pub struct ModalityEncoderTrainingConfig {
        pub artifact_id: String,
        pub modality: String,
        pub output_width: usize,
        pub embedding_width: usize,
        pub hidden_width: usize,
        pub max_sequence_length: usize,
        pub micro_batch_size: usize,
        pub updates: usize,
        pub learning_rate: f64,
        pub seed: u64,
    }

    type CheckpointSaveCallback<'a> = &'a mut dyn FnMut(&EncoderTrainingCheckpoint) -> Result<()>;

    pub fn train_fixture(
        config: ModalityEncoderTrainingConfig,
        examples: &[Vec<u8>],
        targets: &[Vec<f32>],
        device: Device,
    ) -> Result<Vec<u8>> {
        let (bundle, _, _) = train_checkpointed(config, examples, targets, device, None, None)?;
        Ok(bundle)
    }

    /// Train to the configured update count and emit a recoverable model plus
    /// Adam state after every update. Dataset inputs and update bounds are the
    /// same as `train_fixture`; callers own durable identity and atomic writes.
    pub fn train_checkpointed(
        config: ModalityEncoderTrainingConfig,
        examples: &[Vec<u8>],
        targets: &[Vec<f32>],
        device: Device,
        resume: Option<EncoderTrainingCheckpoint>,
        mut save_checkpoint: Option<CheckpointSaveCallback<'_>>,
    ) -> Result<(Vec<u8>, EncoderTrainingCheckpoint, EncoderTrainingMetrics)> {
        ensure!(
            !examples.is_empty()
                && examples.len() <= 64
                && examples.len() == targets.len()
                && config.updates > 0
                && config.updates <= 10_000,
            "Invalid encoder training fixture"
        );
        let payload_bytes = examples.iter().try_fold(0usize, |total, example| {
            ensure!(
                !example.is_empty() && example.len() <= 8192,
                "Encoder training example exceeds its payload limit"
            );
            total
                .checked_add(example.len())
                .ok_or_else(|| anyhow::anyhow!("Encoder training data size overflow"))
        })?;
        ensure!(
            payload_bytes <= 2 * 1024 * 1024,
            "Encoder training fixture exceeds its byte limit"
        );
        ensure!(
            config.output_width > 0
                && config.output_width <= 4096
                && (2..=256).contains(&config.embedding_width)
                && (4..=1024).contains(&config.hidden_width)
                && (16..=MODALITY_ENCODER_MAX_SEQUENCE_LENGTH)
                    .contains(&config.max_sequence_length)
                && (1..=16).contains(&config.micro_batch_size)
                && config.learning_rate.is_finite()
                && config.learning_rate > 0.0,
            "Invalid encoder training parameters"
        );
        ensure!(
            targets
                .iter()
                .all(|row| row.len() == config.output_width && row.iter().all(|v| v.is_finite())),
            "Encoder training target shape/value is invalid"
        );
        device.seed(config.seed);
        let mut model = OrderedByteSequenceEncoder::new(
            config.output_width,
            config.embedding_width,
            config.hidden_width,
            config.max_sequence_length,
            &device,
        )?;
        let mut optimizer = AdamConfig::new().init();
        let mut completed_updates = 0;
        if let Some(checkpoint) = resume {
            ensure!(
                checkpoint.completed_updates <= config.updates,
                "Encoder checkpoint is beyond the requested update count"
            );
            model = model.try_load_record(ModuleRecord::from_bytes(Bytes::from_bytes_vec(
                checkpoint.model_state,
            ))?)?;
            optimizer = optimizer.from_bytes(Bytes::from_bytes_vec(checkpoint.optimizer_state))?;
            completed_updates = checkpoint.completed_updates;
        }
        let mut metrics = EncoderTrainingMetrics::default();
        for update in completed_updates..config.updates {
            let start = update.saturating_mul(config.micro_batch_size) % examples.len();
            let indices = (0..config.micro_batch_size.min(examples.len()))
                .map(|offset| (start + offset) % examples.len())
                .collect::<Vec<_>>();
            let prediction = Tensor::cat(
                indices
                    .iter()
                    .map(|index| model.forward_bytes(&examples[*index], &device))
                    .collect::<Result<Vec<_>>>()?,
                0,
            );
            let batch_targets = Tensor::from_data(
                TensorData::new(
                    indices
                        .iter()
                        .flat_map(|index| targets[*index].iter().copied())
                        .collect::<Vec<_>>(),
                    [indices.len(), config.output_width],
                ),
                &device,
            );
            let diff = prediction - batch_targets;
            let loss = (diff.clone() * diff).mean();
            let loss_value = loss.clone().into_scalar::<f32>() as f64;
            ensure!(loss_value.is_finite(), "Non-finite modality encoder loss");
            if update == completed_updates {
                metrics.loss_start = loss_value;
            }
            metrics.loss_end = loss_value;
            let gradients = GradientsParams::from_grads(loss.backward(), &model);
            model = optimizer.step(config.learning_rate, model, gradients);
            if let Some(save_checkpoint) = save_checkpoint.as_deref_mut() {
                let checkpoint = EncoderTrainingCheckpoint {
                    completed_updates: update + 1,
                    model_state: model.clone().into_record().into_bytes()?.to_vec(),
                    optimizer_state: optimizer.clone().into_bytes()?.to_vec(),
                };
                save_checkpoint(&checkpoint)?;
            }
        }
        let checkpoint = EncoderTrainingCheckpoint {
            completed_updates: config.updates,
            model_state: model.clone().into_record().into_bytes()?.to_vec(),
            optimizer_state: optimizer.clone().into_bytes()?.to_vec(),
        };
        let data_digest = hex_digest(&serde_json::to_vec(&(examples, targets))?);
        let bundle = encode_ordered_artifact_bundle(
            config.artifact_id,
            config.modality,
            &model,
            config.updates as u64,
            config.seed,
            data_digest,
        )?;
        Ok((bundle, checkpoint, metrics))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "training")]
    #[test]
    fn trained_modality_encoder_roundtrips_and_runs_cpu_inference() {
        let bundle = training::train_fixture(
            training::ModalityEncoderTrainingConfig {
                artifact_id: "test.source-code.v1".into(),
                modality: "source_code".into(),
                output_width: 2,
                embedding_width: 8,
                hidden_width: 16,
                max_sequence_length: 16,
                micro_batch_size: 1,
                updates: 2,
                learning_rate: 0.01,
                seed: 1,
            },
            &[b"fn main() {}".to_vec(), b"struct Node;".to_vec()],
            &[vec![0.25, -0.5], vec![-0.25, 0.5]],
            Device::flex().autodiff(),
        )
        .unwrap();
        let loaded = LoadedModalityEncoder::load_bytes(&bundle, Device::flex()).unwrap();
        assert_eq!(loaded.manifest.training_steps, 2);
        assert_eq!(loaded.manifest.modality, "source_code");
        assert_eq!(
            loaded.encode_batch(&[b"fn main() {}".to_vec()]).unwrap()[0].len(),
            2
        );
        let ordered = loaded
            .encode_batch(&[b"abc".to_vec(), b"cba".to_vec()])
            .unwrap();
        let order_distance = ordered[0]
            .iter()
            .zip(&ordered[1])
            .map(|(left, right)| (left - right).abs())
            .sum::<f32>();
        assert!(order_distance > 1e-6, "byte order was discarded");
        let mut corrupted = bundle.clone();
        *corrupted.last_mut().unwrap() ^= 1;
        assert!(LoadedModalityEncoder::load_bytes(&corrupted, Device::flex()).is_err());
    }

    #[test]
    fn histogram_is_bounded_and_stable() {
        let features = byte_histogram(b"aba");
        assert!((features[b'a' as usize] - 2.0 / 3.0f32.sqrt()).abs() < 1e-6);
        assert!(features.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn legacy_histogram_artifact_remains_loadable() {
        let model = ByteHistogramProjection::new(2, &Device::flex(), 1).unwrap();
        let bundle = encode_artifact_bundle(
            "legacy.encoder.v1",
            "source_code",
            &model,
            1,
            1,
            hex_digest(b"legacy test data"),
        )
        .unwrap();
        let loaded = LoadedModalityEncoder::load_bytes(&bundle, Device::flex()).unwrap();
        assert_eq!(loaded.manifest.format_version, 1);
        assert_eq!(loaded.encode_batch(&[b"aba".to_vec()]).unwrap()[0].len(), 2);
    }
}
