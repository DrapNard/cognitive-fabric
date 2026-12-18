//! Runtime model and bounded artifact contract for jointly trained developer agents.
//!
//! The Burn module fields intentionally mirror `research/jev-lab`'s
//! `JointDeveloperModel` exactly. Keep names, order, and concrete module types
//! stable: they define the serialized module record consumed by this loader.

use anyhow::{ensure, Context, Result};
use burn::{
    module::Module,
    nn::{Linear, LinearConfig},
    store::ModuleRecord,
    tensor::{Bytes, Device, FloatDType, Int, Tensor, TensorData},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::native_decoder::{
    MAX_NATIVE_DECODER_OUTPUT_BYTES, NATIVE_DECODER_BOS, NATIVE_DECODER_EOS,
};
use crate::{
    modality_encoder::OrderedByteSequenceEncoder,
    modular_noesis::{ModularNoesisModel, NoesisMechanism},
    native_decoder::NativeByteDecoder,
    PraxisModel,
};

pub const FORMAT_VERSION: u16 = 1;
pub const ARCHITECTURE_ID: &str = "cgf.native.joint_developer_agent";
pub const ARCHITECTURE_REVISION: &str = "1";
pub const INPUT_SCHEMA_ID: &str = "cgf.developer_episode.context_tool_feedback.v1";
pub const OUTPUT_SCHEMA_ID: &str = "cgf.native.byte_generation_with_cognitive_actions.v1";
pub const JOINT_TRAINING_OBJECTIVE: &str = "developer-agent-episode/v1";
pub const SOURCE_TRAINING_OBJECTIVE: &str = "source-continuation/v1";
pub const MAX_ARTIFACT_BYTES: usize = 256 * 1024 * 1024;
/// Conservative upper bound for durable Store jobs. It leaves room for the
/// FP32 model plus Adam tensors inside the Store's 64 MiB checkpoint limit.
pub const MAX_DURABLE_TRAINING_PARAMETERS: usize = 1_000_000;
const MAX_MANIFEST_BYTES: usize = 32 * 1024;
const MAGIC: &[u8; 8] = b"CGFJDM01";
const EPISODE_OUTCOME_CLASSES: usize = 3;
const MAX_INFERENCE_CONTEXT_BYTES: usize = 64 * 1024;
const MAX_INFERENCE_OUTPUT_BYTES: usize = 16 * 1024;
const MAX_INFERENCE_STATE_BYTES: usize = 2 * 1024 * 1024;
const INFERENCE_STATE_FORMAT_VERSION: u16 = 1;

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct JointDeveloperConfig {
    pub encoder_width: usize,
    pub encoder_embedding_width: usize,
    pub encoder_hidden_width: usize,
    pub encoder_window: usize,
    pub praxis_hidden_width: usize,
    pub praxis_message_width: usize,
    pub praxis_actions: usize,
    pub noesis_candidate_width: usize,
    pub noesis_hidden_width: usize,
    pub noesis_message_width: usize,
    pub noesis_candidates: usize,
    pub decoder_conditioning_width: usize,
    pub decoder_hidden_width: usize,
    pub decoder_embedding_width: usize,
}

impl JointDeveloperConfig {
    pub fn validate(self) -> Result<()> {
        ensure!(
            (4..=1024).contains(&self.encoder_width)
                && (2..=256).contains(&self.encoder_embedding_width)
                && (4..=1024).contains(&self.encoder_hidden_width)
                && (16..=4096).contains(&self.encoder_window)
                && (4..=4096).contains(&self.praxis_hidden_width)
                && (1..=4096).contains(&self.praxis_message_width)
                && (2..=256).contains(&self.praxis_actions)
                && (1..=4096).contains(&self.noesis_candidate_width)
                && (4..=2048).contains(&self.noesis_hidden_width)
                && (1..=4096).contains(&self.noesis_message_width)
                && (2..=4096).contains(&self.noesis_candidates)
                && (4..=4096).contains(&self.decoder_conditioning_width)
                && (4..=4096).contains(&self.decoder_hidden_width)
                && (2..=1024).contains(&self.decoder_embedding_width),
            "joint developer model dimensions exceed supported bounds"
        );
        Ok(())
    }
}

/// Keep these Burn fields identical to the training model in `jev-lab`.
#[derive(Module, Debug)]
pub struct JointDeveloperModel {
    pub encoder: OrderedByteSequenceEncoder,
    pub praxis: PraxisModel,
    pub noesis: ModularNoesisModel,
    pub decoder: NativeByteDecoder,
    encoder_to_praxis_peer: Linear,
    noesis_to_praxis_peer: Linear,
    praxis_to_noesis_peer: Linear,
    joint_to_decoder: Linear,
    verifier: Linear,
    episode_outcome: Linear,
    #[module(skip)]
    config: JointDeveloperConfig,
}

impl JointDeveloperModel {
    pub fn new(config: JointDeveloperConfig, device: &Device) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            encoder: OrderedByteSequenceEncoder::new(
                config.encoder_width,
                config.encoder_embedding_width,
                config.encoder_hidden_width,
                config.encoder_window,
                device,
            )?,
            praxis: PraxisModel::new(
                config.encoder_width,
                config.praxis_hidden_width,
                config.praxis_message_width,
                config.praxis_actions,
                device,
            )?,
            noesis: ModularNoesisModel::new(
                NoesisMechanism::Solver,
                config.encoder_width,
                config.noesis_candidate_width,
                config.noesis_hidden_width,
                config.noesis_message_width,
                config.noesis_candidates,
                device,
            )?,
            decoder: NativeByteDecoder::new(
                config.decoder_conditioning_width,
                config.decoder_hidden_width,
                config.decoder_embedding_width,
                device,
            )?,
            encoder_to_praxis_peer: LinearConfig::new(
                config.encoder_width,
                config.praxis_message_width,
            )
            .init(device),
            noesis_to_praxis_peer: LinearConfig::new(
                config.noesis_message_width,
                config.praxis_message_width,
            )
            .init(device),
            praxis_to_noesis_peer: LinearConfig::new(
                config.praxis_hidden_width,
                config.noesis_message_width,
            )
            .init(device),
            joint_to_decoder: LinearConfig::new(
                config.encoder_width + config.praxis_hidden_width + config.noesis_hidden_width,
                config.decoder_conditioning_width,
            )
            .init(device),
            verifier: LinearConfig::new(
                config.encoder_width + config.praxis_hidden_width + config.noesis_hidden_width,
                1,
            )
            .init(device),
            episode_outcome: LinearConfig::new(
                config.encoder_width + config.praxis_hidden_width + config.noesis_hidden_width,
                EPISODE_OUTCOME_CLASSES,
            )
            .init(device),
            config,
        })
    }

    pub fn config(&self) -> JointDeveloperConfig {
        self.config
    }

    pub fn parameter_count(&self) -> usize {
        self.num_params()
    }

    pub fn checkpoint_bytes(&self) -> Result<Vec<u8>> {
        let bytes = self.clone().into_record().into_bytes()?;
        ensure!(
            bytes.len() <= MAX_ARTIFACT_BYTES,
            "joint developer checkpoint exceeds 256 MiB"
        );
        Ok(bytes.to_vec())
    }

    pub fn restore_checkpoint(&mut self, checkpoint: Vec<u8>) -> Result<()> {
        ensure!(
            !checkpoint.is_empty() && checkpoint.len() <= MAX_ARTIFACT_BYTES,
            "joint developer checkpoint is empty or oversized"
        );
        *self = self
            .clone()
            .try_load_record(ModuleRecord::from_bytes(Bytes::from_bytes_vec(checkpoint))?)?;
        Ok(())
    }

    /// Run one bounded native inference turn over raw source and optional tool
    /// feedback. The caller owns grammar constraints and tool execution; this
    /// method only emits model bytes and recurrent advice, with no LLM/provider
    /// dependency.
    #[allow(clippy::too_many_arguments)]
    pub fn infer_turn<F, C>(
        &self,
        device: &Device,
        artifact_sha256: &str,
        prior_state: Option<JointDeveloperInferenceState>,
        source_context: &[u8],
        objective: &str,
        tool_result_context: &[u8],
        noesis_candidate_features: &[f32],
        max_output_bytes: usize,
        mut allowed_tokens: F,
        mut on_chunk: C,
    ) -> Result<JointDeveloperInference>
    where
        F: FnMut(&[u8]) -> Result<Vec<u16>>,
        C: FnMut(&[u8]) -> Result<()>,
    {
        self.config.validate()?;
        ensure!(
            is_sha256(artifact_sha256),
            "native inference artifact identity must be a lowercase SHA-256 digest"
        );
        ensure!(
            !source_context.is_empty()
                && source_context.len() <= MAX_INFERENCE_CONTEXT_BYTES
                && !objective.trim().is_empty()
                && objective.len() <= 16 * 1024
                && tool_result_context.len() <= MAX_INFERENCE_CONTEXT_BYTES
                && source_context
                    .len()
                    .saturating_add(objective.len())
                    .saturating_add(tool_result_context.len())
                    <= MAX_INFERENCE_CONTEXT_BYTES,
            "native inference context is empty or exceeds its byte bound"
        );
        ensure!(
            noesis_candidate_features.len() == self.config.noesis_candidate_width
                && noesis_candidate_features
                    .iter()
                    .all(|value| value.is_finite() && value.abs() <= 32.0),
            "native inference candidate features do not match the model contract"
        );
        ensure!(
            (1..=MAX_INFERENCE_OUTPUT_BYTES).contains(&max_output_bytes),
            "native inference output byte limit is invalid"
        );

        let mut state = match prior_state {
            Some(state) => {
                state.validate(self.config, artifact_sha256)?;
                state
            }
            None => JointDeveloperInferenceState {
                format_version: INFERENCE_STATE_FORMAT_VERSION,
                artifact_sha256: artifact_sha256.to_owned(),
                turn: 0,
                praxis_state: vec![0.0; self.config.praxis_hidden_width],
                noesis_latent: vec![0.0; self.config.noesis_hidden_width],
                noesis_memory: vec![0.0; self.config.noesis_hidden_width],
                noesis_peer_message: vec![0.0; self.config.noesis_message_width],
                decoder_hidden: vec![0.0; self.config.decoder_hidden_width],
                decoder_previous_token: NATIVE_DECODER_BOS,
                generated_bytes: Vec::new(),
                decoder_finished: false,
            },
        };
        // A completed output starts a fresh grammar prefix while preserving
        // the recurrent cognitive state and decoder hidden carry.
        state.generated_bytes.clear();
        state.decoder_previous_token = NATIVE_DECODER_BOS;
        state.decoder_finished = false;

        let context = inference_turn_context(source_context, objective, tool_result_context);
        ensure!(
            context.len() <= MAX_INFERENCE_CONTEXT_BYTES,
            "serialized native inference context exceeds its byte bound"
        );
        let encoded = self.encoder.forward_bytes(&context, device)?;
        let praxis_state = Tensor::from_data(
            TensorData::new(
                state.praxis_state.clone(),
                [1, self.config.praxis_hidden_width],
            ),
            device,
        );
        let noesis_peer_message = Tensor::from_data(
            TensorData::new(
                state.noesis_peer_message.clone(),
                [1, self.config.noesis_message_width],
            ),
            device,
        );
        let praxis_peer = self.encoder_to_praxis_peer.forward(encoded.clone())
            + self.noesis_to_praxis_peer.forward(noesis_peer_message);
        let praxis = self
            .praxis
            .forward(encoded.clone(), praxis_state, praxis_peer)?;
        let praxis_action = argmax_tensor(praxis.action_logits.cast(FloatDType::F32))?;
        let praxis_value = praxis
            .value
            .cast(FloatDType::F32)
            .into_data()
            .try_to_vec::<f32>()?
            .into_iter()
            .next()
            .context("Praxis returned an empty value estimate")?;
        ensure!(
            praxis_value.is_finite(),
            "Praxis returned a non-finite value"
        );

        let praxis_to_noesis = self.praxis_to_noesis_peer.forward(praxis.latent.clone());
        let noesis =
            self.noesis
                .forward_training(crate::modular_noesis::ModularNoesisTrainInput {
                    observation: encoded.clone(),
                    candidate_features: Tensor::from_data(
                        TensorData::new(
                            noesis_candidate_features.to_vec(),
                            [1, self.config.noesis_candidate_width],
                        ),
                        device,
                    ),
                    attention_mask: Tensor::ones([1, 1], device),
                    peer_message: praxis_to_noesis,
                    latent: Tensor::from_data(
                        TensorData::new(
                            state.noesis_latent.clone(),
                            [1, self.config.noesis_hidden_width],
                        ),
                        device,
                    ),
                    memory: Tensor::from_data(
                        TensorData::new(
                            state.noesis_memory.clone(),
                            [1, self.config.noesis_hidden_width],
                        ),
                        device,
                    ),
                    steps: 1,
                })?;
        let noesis_candidate = argmax_tensor(noesis.candidate_logits.cast(FloatDType::F32))?;
        let noesis_control = argmax_tensor(noesis.control_logits.cast(FloatDType::F32))?;
        state.praxis_state = praxis.latent.clone().into_data().try_to_vec::<f32>()?;
        state.noesis_latent = noesis.latent.clone().into_data().try_to_vec::<f32>()?;
        state.noesis_memory = noesis.memory.clone().into_data().try_to_vec::<f32>()?;
        state.noesis_peer_message = noesis
            .peer_message
            .clone()
            .into_data()
            .try_to_vec::<f32>()?;

        let joint = Tensor::cat(vec![encoded, praxis.latent, noesis.latent], 1);
        let conditioning = self.joint_to_decoder.forward(joint);
        let conditioning_values = conditioning.into_data().try_to_vec::<f32>()?;
        let conditioning = Tensor::from_data(
            TensorData::new(
                conditioning_values,
                [1, self.config.decoder_conditioning_width],
            ),
            device,
        );
        let mut decoder_hidden = Tensor::from_data(
            TensorData::new(
                state.decoder_hidden.clone(),
                [1, self.config.decoder_hidden_width],
            ),
            device,
        );
        let mut previous_token = NATIVE_DECODER_BOS;
        let mut generated_delta = Vec::with_capacity(max_output_bytes.min(4096));
        for _ in 0..max_output_bytes {
            let token = Tensor::<1, Int>::from_data(
                TensorData::new(vec![i32::from(previous_token)], [1]),
                device,
            );
            let (logits, next_hidden) =
                self.decoder
                    .forward_step(token, decoder_hidden, conditioning.clone())?;
            decoder_hidden = next_hidden;
            state.decoder_hidden = decoder_hidden.clone().into_data().try_to_vec::<f32>()?;
            let logits = logits
                .cast(FloatDType::F32)
                .into_data()
                .try_to_vec::<f32>()?;
            let allowed = allowed_tokens(&generated_delta)?;
            ensure!(
                !allowed.is_empty()
                    && allowed.iter().all(|token| {
                        *token <= NATIVE_DECODER_EOS && *token != NATIVE_DECODER_BOS
                    }),
                "native decoder constraint returned invalid or empty tokens"
            );
            let selected = allowed
                .into_iter()
                .max_by(|left, right| {
                    logits[usize::from(*left)].total_cmp(&logits[usize::from(*right)])
                })
                .expect("nonempty decoder constraint validated");
            if selected == NATIVE_DECODER_EOS {
                state.decoder_previous_token = NATIVE_DECODER_EOS;
                state.decoder_finished = true;
                break;
            }
            let emitted = selected as u8;
            generated_delta.push(emitted);
            state.generated_bytes.push(emitted);
            previous_token = selected;
            state.decoder_previous_token = selected;
            on_chunk(&[emitted])?;
        }
        if !state.decoder_finished {
            state.decoder_previous_token = NATIVE_DECODER_EOS;
            state.decoder_finished = true;
        }
        state.turn = state
            .turn
            .checked_add(1)
            .context("joint developer inference turn counter exhausted")?;
        state.validate(self.config, artifact_sha256)?;
        Ok(JointDeveloperInference {
            praxis_action,
            praxis_value,
            noesis_candidate,
            noesis_control,
            generated_delta,
            state,
        })
    }
}

/// Serializable recurrence between native developer-agent turns. It carries
/// learned state only; it is not an authority or verification record.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct JointDeveloperInferenceState {
    pub format_version: u16,
    pub artifact_sha256: String,
    pub turn: u64,
    pub praxis_state: Vec<f32>,
    pub noesis_latent: Vec<f32>,
    pub noesis_memory: Vec<f32>,
    pub noesis_peer_message: Vec<f32>,
    pub decoder_hidden: Vec<f32>,
    pub decoder_previous_token: u16,
    pub generated_bytes: Vec<u8>,
    pub decoder_finished: bool,
}

impl JointDeveloperInferenceState {
    pub fn to_bytes(&self, config: JointDeveloperConfig) -> Result<Vec<u8>> {
        self.validate(config, &self.artifact_sha256)?;
        let bytes = serde_json::to_vec(self)?;
        ensure!(
            bytes.len() <= MAX_INFERENCE_STATE_BYTES,
            "joint developer inference state exceeds its size bound"
        );
        Ok(bytes)
    }

    pub fn from_bytes(
        bytes: &[u8],
        config: JointDeveloperConfig,
        expected_artifact_sha256: &str,
    ) -> Result<Self> {
        ensure!(
            bytes.len() <= MAX_INFERENCE_STATE_BYTES,
            "joint developer inference state exceeds its size bound"
        );
        let state: Self = serde_json::from_slice(bytes)?;
        state.validate(config, expected_artifact_sha256)?;
        ensure!(
            serde_json::to_vec(&state)? == bytes,
            "joint developer inference state is not canonical"
        );
        Ok(state)
    }

    fn validate(&self, config: JointDeveloperConfig, expected_artifact_sha256: &str) -> Result<()> {
        ensure!(
            self.format_version == INFERENCE_STATE_FORMAT_VERSION
                && is_sha256(expected_artifact_sha256)
                && self.artifact_sha256 == expected_artifact_sha256
                && self.praxis_state.len() == config.praxis_hidden_width
                && self.noesis_latent.len() == config.noesis_hidden_width
                && self.noesis_memory.len() == config.noesis_hidden_width
                && self.noesis_peer_message.len() == config.noesis_message_width
                && self.decoder_hidden.len() == config.decoder_hidden_width
                && self.generated_bytes.len() <= MAX_NATIVE_DECODER_OUTPUT_BYTES
                && self
                    .praxis_state
                    .iter()
                    .chain(&self.noesis_latent)
                    .chain(&self.noesis_memory)
                    .chain(&self.noesis_peer_message)
                    .chain(&self.decoder_hidden)
                    .all(|value| value.is_finite())
                && (self.decoder_previous_token == NATIVE_DECODER_BOS
                    || self.decoder_previous_token < NATIVE_DECODER_EOS
                    || (self.decoder_finished
                        && self.decoder_previous_token == NATIVE_DECODER_EOS))
                && (self.decoder_finished == (self.decoder_previous_token == NATIVE_DECODER_EOS)),
            "joint developer inference state is incompatible or invalid"
        );
        Ok(())
    }
}

#[derive(Debug)]
pub struct JointDeveloperInference {
    pub praxis_action: usize,
    pub praxis_value: f32,
    pub noesis_candidate: usize,
    pub noesis_control: usize,
    pub generated_delta: Vec<u8>,
    pub state: JointDeveloperInferenceState,
}

fn inference_turn_context(
    source_context: &[u8],
    objective: &str,
    tool_result_context: &[u8],
) -> Vec<u8> {
    let mut bytes = source_context.to_vec();
    bytes.extend_from_slice(b"\n\0OBJECTIVE\0");
    bytes.extend_from_slice(objective.as_bytes());
    if !tool_result_context.is_empty() {
        bytes.extend_from_slice(b"\n\0TOOL_RESULT\0");
        bytes.extend_from_slice(tool_result_context);
    }
    bytes
}

fn argmax_tensor(tensor: Tensor<2>) -> Result<usize> {
    ensure!(
        tensor.shape()[0] == 1,
        "joint inference action logits must have batch size one"
    );
    let values = tensor.into_data().try_to_vec::<f32>()?;
    ensure!(
        !values.is_empty() && values.iter().all(|value| value.is_finite()),
        "joint inference returned invalid logits"
    );
    Ok(values
        .iter()
        .enumerate()
        .max_by(|(_, left), (_, right)| left.total_cmp(right))
        .map(|(index, _)| index)
        .expect("nonempty logits were validated"))
}

fn is_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct JointDeveloperDimensions {
    pub encoder_width: usize,
    pub encoder_embedding_width: usize,
    pub encoder_hidden_width: usize,
    pub encoder_window: usize,
    pub praxis_hidden_width: usize,
    pub praxis_message_width: usize,
    pub praxis_actions: usize,
    pub noesis_candidate_width: usize,
    pub noesis_hidden_width: usize,
    pub noesis_message_width: usize,
    pub noesis_candidates: usize,
    pub decoder_conditioning_width: usize,
    pub decoder_hidden_width: usize,
    pub decoder_embedding_width: usize,
}

impl From<JointDeveloperConfig> for JointDeveloperDimensions {
    fn from(config: JointDeveloperConfig) -> Self {
        Self {
            encoder_width: config.encoder_width,
            encoder_embedding_width: config.encoder_embedding_width,
            encoder_hidden_width: config.encoder_hidden_width,
            encoder_window: config.encoder_window,
            praxis_hidden_width: config.praxis_hidden_width,
            praxis_message_width: config.praxis_message_width,
            praxis_actions: config.praxis_actions,
            noesis_candidate_width: config.noesis_candidate_width,
            noesis_hidden_width: config.noesis_hidden_width,
            noesis_message_width: config.noesis_message_width,
            noesis_candidates: config.noesis_candidates,
            decoder_conditioning_width: config.decoder_conditioning_width,
            decoder_hidden_width: config.decoder_hidden_width,
            decoder_embedding_width: config.decoder_embedding_width,
        }
    }
}

impl From<JointDeveloperDimensions> for JointDeveloperConfig {
    fn from(dimensions: JointDeveloperDimensions) -> Self {
        Self {
            encoder_width: dimensions.encoder_width,
            encoder_embedding_width: dimensions.encoder_embedding_width,
            encoder_hidden_width: dimensions.encoder_hidden_width,
            encoder_window: dimensions.encoder_window,
            praxis_hidden_width: dimensions.praxis_hidden_width,
            praxis_message_width: dimensions.praxis_message_width,
            praxis_actions: dimensions.praxis_actions,
            noesis_candidate_width: dimensions.noesis_candidate_width,
            noesis_hidden_width: dimensions.noesis_hidden_width,
            noesis_message_width: dimensions.noesis_message_width,
            noesis_candidates: dimensions.noesis_candidates,
            decoder_conditioning_width: dimensions.decoder_conditioning_width,
            decoder_hidden_width: dimensions.decoder_hidden_width,
            decoder_embedding_width: dimensions.decoder_embedding_width,
        }
    }
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct JointDeveloperArtifactManifest {
    pub format_version: u16,
    pub architecture_id: String,
    pub architecture_revision: String,
    pub model_id: String,
    pub training_stage: String,
    pub training_objective: String,
    pub training_steps: u64,
    pub trainer_id: String,
    pub trainer_revision: String,
    pub training_seed: u64,
    pub train_dataset_sha256: String,
    pub validation_dataset_sha256: String,
    pub test_dataset_sha256: String,
    pub input_schema_id: String,
    pub output_schema_id: String,
    pub dimensions: JointDeveloperDimensions,
    pub parameter_count: usize,
    pub checkpoint_sha256: String,
}

pub struct LoadedJointDeveloperArtifact {
    pub manifest: JointDeveloperArtifactManifest,
    pub model: JointDeveloperModel,
    pub artifact_sha256: String,
}

impl LoadedJointDeveloperArtifact {
    /// Only a complete episode-trained model is eligible for runtime candidate use.
    pub fn validate_executable_candidate(&self) -> Result<()> {
        ensure!(
            self.manifest.training_stage == "joint"
                && self.manifest.training_objective == JOINT_TRAINING_OBJECTIVE,
            "only jointly episode-trained developer artifacts are executable candidates"
        );
        Ok(())
    }
}

pub fn load_artifact(bytes: &[u8], device: &Device) -> Result<LoadedJointDeveloperArtifact> {
    ensure!(
        bytes.len() <= MAX_ARTIFACT_BYTES && bytes.starts_with(MAGIC),
        "joint developer artifact is oversized or has invalid magic"
    );
    let mut offset = MAGIC.len();
    let manifest_length = take_u32(bytes, &mut offset)?;
    ensure!(
        manifest_length <= MAX_MANIFEST_BYTES,
        "joint developer manifest exceeds 32 KiB"
    );
    let manifest_end = offset
        .checked_add(manifest_length)
        .context("joint developer manifest offset overflow")?;
    ensure!(
        manifest_end <= bytes.len(),
        "truncated joint developer manifest"
    );
    let manifest: JointDeveloperArtifactManifest =
        serde_json::from_slice(&bytes[offset..manifest_end])?;
    offset = manifest_end;
    let checkpoint_length = take_u64(bytes, &mut offset)?;
    let checkpoint_end = offset
        .checked_add(checkpoint_length)
        .context("joint developer checkpoint offset overflow")?;
    ensure!(
        checkpoint_end == bytes.len(),
        "truncated or trailing joint developer checkpoint bytes"
    );
    let checkpoint = &bytes[offset..checkpoint_end];
    validate_manifest(&manifest, checkpoint.len())?;
    ensure!(
        sha256(checkpoint) == manifest.checkpoint_sha256,
        "joint developer checkpoint digest differs from its manifest"
    );
    let config: JointDeveloperConfig = manifest.dimensions.clone().into();
    let mut model = JointDeveloperModel::new(config, device)?;
    model.restore_checkpoint(checkpoint.to_vec())?;
    ensure!(
        model.parameter_count() == manifest.parameter_count,
        "joint developer parameter count differs from the manifest"
    );
    Ok(LoadedJointDeveloperArtifact {
        manifest,
        model,
        artifact_sha256: sha256(bytes),
    })
}

fn validate_manifest(
    manifest: &JointDeveloperArtifactManifest,
    checkpoint_len: usize,
) -> Result<()> {
    ensure!(
        manifest.format_version == FORMAT_VERSION
            && manifest.architecture_id == ARCHITECTURE_ID
            && manifest.architecture_revision == ARCHITECTURE_REVISION
            && valid_identifier(&manifest.model_id)
            && matches!(
                manifest.training_stage.as_str(),
                "source_pretrain" | "encoder_decoder" | "cognitive" | "joint"
            )
            && manifest.training_objective
                == if manifest.training_stage == "source_pretrain" {
                    SOURCE_TRAINING_OBJECTIVE
                } else {
                    JOINT_TRAINING_OBJECTIVE
                }
            && manifest.training_steps > 0
            && manifest.trainer_id == "jev_lab.developer_agent_train"
            && valid_revision(&manifest.trainer_revision)
            && manifest.input_schema_id == INPUT_SCHEMA_ID
            && manifest.output_schema_id == OUTPUT_SCHEMA_ID
            && (1..=MAX_ARTIFACT_BYTES).contains(&checkpoint_len)
            && valid_sha256(&manifest.train_dataset_sha256)
            && valid_sha256(&manifest.validation_dataset_sha256)
            && valid_sha256(&manifest.test_dataset_sha256)
            && valid_sha256(&manifest.checkpoint_sha256)
            && manifest.parameter_count > 0,
        "joint developer artifact manifest is incompatible or invalid"
    );
    JointDeveloperConfig::from(manifest.dimensions.clone()).validate()?;
    Ok(())
}

fn take_u32(bytes: &[u8], offset: &mut usize) -> Result<usize> {
    let end = offset.checked_add(4).context("manifest length overflow")?;
    ensure!(
        end <= bytes.len(),
        "truncated joint developer manifest length"
    );
    let value = u32::from_be_bytes(bytes[*offset..end].try_into()?);
    *offset = end;
    Ok(value as usize)
}

fn take_u64(bytes: &[u8], offset: &mut usize) -> Result<usize> {
    let end = offset
        .checked_add(8)
        .context("checkpoint length overflow")?;
    ensure!(
        end <= bytes.len(),
        "truncated joint developer checkpoint length"
    );
    let value = u64::from_be_bytes(bytes[*offset..end].try_into()?);
    *offset = end;
    usize::try_from(value).context("joint developer checkpoint exceeds address space")
}

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn valid_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
}

fn valid_identifier(value: &str) -> bool {
    (1..=96).contains(&value.len())
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"._/-".contains(&byte))
}

fn valid_revision(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 32
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || byte == b'.' || byte == b'-')
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_device() -> Device {
        Device::flex()
    }

    fn test_config() -> JointDeveloperConfig {
        JointDeveloperConfig {
            encoder_width: 8,
            encoder_embedding_width: 2,
            encoder_hidden_width: 4,
            encoder_window: 16,
            praxis_hidden_width: 4,
            praxis_message_width: 4,
            praxis_actions: 3,
            noesis_candidate_width: 2,
            noesis_hidden_width: 4,
            noesis_message_width: 4,
            noesis_candidates: 3,
            decoder_conditioning_width: 16,
            decoder_hidden_width: 4,
            decoder_embedding_width: 2,
        }
    }

    fn fixture_artifact(stage: &str) -> Vec<u8> {
        let device = Device::flex();
        device.seed(4);
        let model = JointDeveloperModel::new(test_config(), &device).unwrap();
        let checkpoint = model.checkpoint_bytes().unwrap();
        let manifest = JointDeveloperArtifactManifest {
            format_version: FORMAT_VERSION,
            architecture_id: ARCHITECTURE_ID.into(),
            architecture_revision: ARCHITECTURE_REVISION.into(),
            model_id: "developer.fixture".into(),
            training_stage: stage.into(),
            training_objective: if stage == "source_pretrain" {
                SOURCE_TRAINING_OBJECTIVE.into()
            } else {
                JOINT_TRAINING_OBJECTIVE.into()
            },
            training_steps: 1,
            trainer_id: "jev_lab.developer_agent_train".into(),
            trainer_revision: "0.4.0".into(),
            training_seed: 4,
            train_dataset_sha256: "a".repeat(64),
            validation_dataset_sha256: "b".repeat(64),
            test_dataset_sha256: "c".repeat(64),
            input_schema_id: INPUT_SCHEMA_ID.into(),
            output_schema_id: OUTPUT_SCHEMA_ID.into(),
            dimensions: test_config().into(),
            parameter_count: model.parameter_count(),
            checkpoint_sha256: sha256(&checkpoint),
        };
        let manifest = serde_json::to_vec(&manifest).unwrap();
        let mut bytes = Vec::new();
        bytes.extend_from_slice(MAGIC);
        bytes.extend_from_slice(&(manifest.len() as u32).to_be_bytes());
        bytes.extend_from_slice(&manifest);
        bytes.extend_from_slice(&(checkpoint.len() as u64).to_be_bytes());
        bytes.extend_from_slice(&checkpoint);
        bytes
    }

    #[test]
    fn loads_training_compatible_record_and_pins_exact_artifact() {
        let bytes = fixture_artifact("joint");
        let loaded = load_artifact(&bytes, &Device::flex()).unwrap();
        loaded.validate_executable_candidate().unwrap();
        assert_eq!(loaded.model.config(), test_config());
        assert_eq!(loaded.artifact_sha256, sha256(&bytes));
        assert_eq!(loaded.manifest.training_stage, "joint");
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires an explicitly requested physical CUDA device"]
    fn cuda_joint_developer_inference_executes_all_native_roles_and_decoder() {
        let device = Device::cuda(0);
        device.seed(41);
        let config = test_config();
        let model = JointDeveloperModel::new(config, &device).unwrap();
        let artifact_sha256 = "d".repeat(64);
        let result = model
            .infer_turn(
                &device,
                &artifact_sha256,
                None,
                b"fn main() {}",
                "Review this source",
                b"",
                &vec![0.0; config.noesis_candidate_width],
                1,
                |_| Ok(vec![NATIVE_DECODER_EOS]),
                |_| Ok(()),
            )
            .expect("RTX CUDA inference should run without provider or training calls");

        assert_eq!(result.state.turn, 1);
        assert!(result.state.decoder_finished);
        assert!(result.generated_delta.is_empty());
    }

    #[test]
    fn rejects_stage_mismatch_tampering_and_trailing_data() {
        let staged = load_artifact(&fixture_artifact("encoder_decoder"), &Device::flex()).unwrap();
        assert!(staged.validate_executable_candidate().is_err());

        let mut tampered = fixture_artifact("joint");
        let last = tampered.len() - 1;
        tampered[last] ^= 0x80;
        assert!(load_artifact(&tampered, &Device::flex()).is_err());

        let mut trailing = fixture_artifact("joint");
        trailing.push(0);
        assert!(load_artifact(&trailing, &Device::flex()).is_err());
    }

    #[test]
    fn rejects_unknown_schema_invalid_dimensions_and_oversized_manifest() {
        let mut invalid_config = test_config();
        invalid_config.encoder_window = 15;
        assert!(invalid_config.validate().is_err());

        let mut bytes = fixture_artifact("joint");
        let manifest_length = u32::from_be_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let manifest_start = 12;
        let mut manifest: JointDeveloperArtifactManifest =
            serde_json::from_slice(&bytes[manifest_start..manifest_start + manifest_length])
                .unwrap();
        manifest.input_schema_id = "wrong.schema".into();
        let replacement = serde_json::to_vec(&manifest).unwrap();
        let checkpoint = bytes[manifest_start + manifest_length + 8..].to_vec();
        bytes.clear();
        bytes.extend_from_slice(MAGIC);
        bytes.extend_from_slice(&(replacement.len() as u32).to_be_bytes());
        bytes.extend_from_slice(&replacement);
        bytes.extend_from_slice(&(checkpoint.len() as u64).to_be_bytes());
        bytes.extend_from_slice(&checkpoint);
        assert!(load_artifact(&bytes, &Device::flex()).is_err());

        let mut oversized = MAGIC.to_vec();
        oversized.extend_from_slice(&((MAX_MANIFEST_BYTES as u32) + 1).to_be_bytes());
        oversized.resize(oversized.len() + MAX_MANIFEST_BYTES + 2, 0);
        assert!(load_artifact(&oversized, &Device::flex()).is_err());
    }

    #[test]
    fn recurrent_inference_streams_and_resumes_after_tool_feedback() {
        let device = test_device();
        device.seed(11);
        let model = JointDeveloperModel::new(test_config(), &device).unwrap();
        let artifact_sha256 = "d".repeat(64);
        let mut streamed = Vec::new();
        let first = model
            .infer_turn(
                &device,
                &artifact_sha256,
                None,
                b"fn add(a: u8, b: u8) -> u8 { a + b }",
                "check the overflow behavior",
                b"",
                &[0.0, 0.0],
                2,
                |_| Ok(vec![u16::from(b'Z')]),
                |chunk| {
                    streamed.extend_from_slice(chunk);
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(streamed, b"ZZ");
        assert_eq!(first.generated_delta, b"ZZ");
        assert_eq!(first.state.turn, 1);
        assert_eq!(first.state.artifact_sha256, artifact_sha256);

        let serialized = first.state.to_bytes(test_config()).unwrap();
        let restored =
            JointDeveloperInferenceState::from_bytes(&serialized, test_config(), &artifact_sha256)
                .unwrap();
        assert_eq!(restored, first.state);

        let continued = model
            .infer_turn(
                &device,
                &artifact_sha256,
                Some(restored),
                b"fn add(a: u8, b: u8) -> u8 { a.checked_add(b).unwrap() }",
                "continue after tool feedback",
                br#"{"test_result":"passed","call_id":"call-1"}"#,
                &[0.0, 0.0],
                1,
                |_| Ok(vec![NATIVE_DECODER_EOS]),
                |_| Ok(()),
            )
            .unwrap();
        assert!(continued.generated_delta.is_empty());
        assert_eq!(continued.state.turn, 2);
        assert_eq!(continued.state.artifact_sha256, artifact_sha256);
    }

    #[test]
    fn inference_rejects_artifact_drift_and_invalid_constraints() {
        let device = test_device();
        device.seed(12);
        let model = JointDeveloperModel::new(test_config(), &device).unwrap();
        let identity = "e".repeat(64);
        let first = model
            .infer_turn(
                &device,
                &identity,
                None,
                b"source",
                "objective",
                b"",
                &[0.0, 0.0],
                1,
                |_| Ok(vec![u16::from(b'A')]),
                |_| Ok(()),
            )
            .unwrap();
        assert!(model
            .infer_turn(
                &device,
                &"f".repeat(64),
                Some(first.state),
                b"source",
                "objective",
                b"",
                &[0.0, 0.0],
                1,
                |_| Ok(vec![NATIVE_DECODER_EOS]),
                |_| Ok(()),
            )
            .is_err());
        assert!(model
            .infer_turn(
                &device,
                &identity,
                None,
                b"source",
                "objective",
                b"",
                &[0.0, 0.0],
                1,
                |_| Ok(Vec::new()),
                |_| Ok(()),
            )
            .is_err());
        assert!(model
            .infer_turn(
                &device,
                &identity,
                None,
                b"source",
                "objective",
                b"",
                &[0.0, 0.0],
                1,
                |_| Ok(vec![NATIVE_DECODER_BOS]),
                |_| Ok(()),
            )
            .is_err());
    }

    #[test]
    fn inference_propagates_incremental_stream_cancellation() {
        let device = test_device();
        device.seed(13);
        let model = JointDeveloperModel::new(test_config(), &device).unwrap();
        let result = model.infer_turn(
            &device,
            &"a".repeat(64),
            None,
            b"source",
            "objective",
            b"",
            &[0.0, 0.0],
            2,
            |_| Ok(vec![u16::from(b'B')]),
            |_| anyhow::bail!("stream cancelled"),
        );
        assert!(result.unwrap_err().to_string().contains("stream cancelled"));
    }
}
