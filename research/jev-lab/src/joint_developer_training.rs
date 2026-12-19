//! Shared differentiable objective for multi-turn developer-agent episodes.
//!
//! This module composes the existing Jev encoder, Praxis, Noesis and byte
//! decoder. It defines an objective and leaves dataset I/O, optimizer policy,
//! checkpoint envelopes and hardware admission to the training runner.

use anyhow::{ensure, Context, Result};
use burn::{
    module::Module,
    nn::{loss::CrossEntropyLossConfig, Linear, LinearConfig},
    tensor::{DType, Device, FloatDType, Int, Tensor, TensorData},
};
use cogfabric_jev_model::{
    modality_encoder::OrderedByteSequenceEncoder,
    modular_noesis::{ModularNoesisModel, ModularNoesisTrainInput, NoesisMechanism},
    native_decoder::{NativeByteDecoder, NATIVE_DECODER_BOS, NATIVE_DECODER_EOS},
    PraxisModel,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, VecDeque};

const MAX_EPISODE_TURNS: usize = 64;
pub const MAX_TURN_CONTEXT_BYTES: usize = 64 * 1024;
const MAX_TURN_TARGET_BYTES: usize = 16 * 1024;
const EPISODE_OUTCOME_CLASSES: usize = 3;
const MAX_INFERENCE_OUTPUT_BYTES: usize = 16 * 1024;
const MAX_INFERENCE_STATE_BYTES: usize = 2 * 1024 * 1024;
const JOINT_INFERENCE_STATE_VERSION: u16 = 1;

/// Bounded in-memory cache for representations produced by a frozen encoder.
/// Entries are keyed by encoder artifact digest, source provenance and exact
/// input digest. Values stay on CPU so one cache can serve either CPU or CUDA
/// training without retaining device allocations.
#[derive(Debug)]
pub struct FrozenEncoderRepresentationCache {
    capacity_bytes: usize,
    resident_bytes: usize,
    next_generation: u64,
    entries: HashMap<FrozenEncoderCacheKey, FrozenEncoderCacheEntry>,
    eviction_order: VecDeque<(FrozenEncoderCacheKey, u64)>,
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct FrozenEncoderCacheKey {
    encoder_artifact_sha256: String,
    source_provenance: String,
    input_sha256: String,
}

#[derive(Debug)]
struct FrozenEncoderCacheEntry {
    values: Vec<f32>,
    resident_bytes: usize,
    generation: u64,
}

impl FrozenEncoderRepresentationCache {
    pub fn new(capacity_bytes: usize) -> Self {
        Self {
            capacity_bytes,
            resident_bytes: 0,
            next_generation: 0,
            entries: HashMap::new(),
            eviction_order: VecDeque::new(),
        }
    }

    pub fn resident_bytes(&self) -> usize {
        self.resident_bytes
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn key(
        encoder_artifact_sha256: &str,
        source_provenance: &str,
        input: &[u8],
    ) -> Result<FrozenEncoderCacheKey> {
        ensure!(
            is_sha256(encoder_artifact_sha256),
            "frozen encoder cache requires a lowercase artifact SHA-256"
        );
        ensure!(
            !source_provenance.trim().is_empty() && source_provenance.len() <= 4096,
            "frozen encoder cache source provenance is empty or too long"
        );
        Ok(FrozenEncoderCacheKey {
            encoder_artifact_sha256: encoder_artifact_sha256.to_owned(),
            source_provenance: source_provenance.to_owned(),
            input_sha256: sha256_hex(input),
        })
    }

    fn get(
        &self,
        encoder_artifact_sha256: &str,
        source_provenance: &str,
        input: &[u8],
    ) -> Result<Option<&[f32]>> {
        let key = Self::key(encoder_artifact_sha256, source_provenance, input)?;
        Ok(self.entries.get(&key).map(|entry| entry.values.as_slice()))
    }

    fn insert(
        &mut self,
        encoder_artifact_sha256: &str,
        source_provenance: &str,
        input: &[u8],
        values: Vec<f32>,
    ) -> Result<()> {
        ensure!(
            !values.is_empty() && values.iter().all(|value| value.is_finite()),
            "frozen encoder cache representation is empty or non-finite"
        );
        let key = Self::key(encoder_artifact_sha256, source_provenance, input)?;
        let resident_bytes = values
            .len()
            .checked_mul(std::mem::size_of::<f32>())
            .and_then(|bytes| bytes.checked_add(key.source_provenance.len()))
            .and_then(|bytes| bytes.checked_add(key.encoder_artifact_sha256.len()))
            .and_then(|bytes| bytes.checked_add(key.input_sha256.len()))
            .context("frozen encoder cache size estimate overflow")?;
        if resident_bytes > self.capacity_bytes || self.capacity_bytes == 0 {
            return Ok(());
        }

        if let Some(previous) = self.entries.remove(&key) {
            self.resident_bytes = self.resident_bytes.saturating_sub(previous.resident_bytes);
        }
        while self.resident_bytes.saturating_add(resident_bytes) > self.capacity_bytes {
            let Some((oldest_key, generation)) = self.eviction_order.pop_front() else {
                break;
            };
            if self
                .entries
                .get(&oldest_key)
                .is_some_and(|entry| entry.generation == generation)
            {
                if let Some(removed) = self.entries.remove(&oldest_key) {
                    self.resident_bytes =
                        self.resident_bytes.saturating_sub(removed.resident_bytes);
                }
            }
        }
        self.next_generation = self.next_generation.wrapping_add(1);
        let generation = self.next_generation;
        self.resident_bytes = self.resident_bytes.saturating_add(resident_bytes);
        self.entries.insert(
            key.clone(),
            FrozenEncoderCacheEntry {
                values,
                resident_bytes,
                generation,
            },
        );
        self.eviction_order.push_back((key, generation));
        Ok(())
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct JointModelConfig {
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

impl JointModelConfig {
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

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ModuleTrainability {
    pub encoder: bool,
    pub praxis: bool,
    pub noesis: bool,
    pub decoder: bool,
}

impl ModuleTrainability {
    pub const ALL: Self = Self {
        encoder: true,
        praxis: true,
        noesis: true,
        decoder: true,
    };
}

/// A single serialized episode contains all user-authored training signals.
/// Tool results belong in the next turn's `tool_result_context`; verifier
/// outcomes are labels only and never grant execution authority.
#[derive(Clone, Debug)]
pub struct DeveloperEpisode {
    pub repository_id: String,
    /// success=0, partial=1, failure=2, derived from the verified episode record.
    pub outcome_label: usize,
    pub turns: Vec<DeveloperTurn>,
}

#[derive(Clone, Debug)]
pub struct DeveloperTurn {
    pub source_context: Vec<u8>,
    pub objective: String,
    pub tool_result_context: Vec<u8>,
    /// Teacher-forced text, code, patch, or serialized tool call.
    pub output_target: Vec<u8>,
    pub praxis_action: Option<usize>,
    pub noesis_candidate_features: Option<Vec<f32>>,
    pub noesis_candidate_label: Option<usize>,
    pub noesis_control_label: Option<usize>,
    pub verification_succeeded: Option<bool>,
}

/// CPU-prepared representation for bounded asynchronous trainer prefetch.
/// The byte context and decoder token IDs are independent of model parameters;
/// preparation preserves the exact ordering and labels of the source episode.
#[derive(Clone, Debug)]
pub struct PreparedDeveloperEpisode {
    repository_id: String,
    outcome_label: usize,
    turns: Vec<PreparedDeveloperTurn>,
}

#[derive(Clone, Debug)]
struct PreparedDeveloperTurn {
    context: Vec<u8>,
    output_tokens: Vec<u16>,
    praxis_action: Option<usize>,
    noesis_candidate_features: Option<Vec<f32>>,
    noesis_candidate_label: Option<usize>,
    noesis_control_label: Option<usize>,
    verification_succeeded: Option<bool>,
}

#[derive(Clone, Debug)]
pub struct PreparedSourceContinuation {
    prefix: Vec<u8>,
    target_tokens: Vec<u16>,
    target_bytes: usize,
}

impl PreparedDeveloperEpisode {
    pub fn repository_id(&self) -> &str {
        &self.repository_id
    }

    /// Includes owned context, token, repository and cognitive-feature buffers.
    pub fn storage_bytes(&self) -> Result<usize> {
        self.turns.iter().try_fold(
            std::mem::size_of::<Self>()
                .checked_add(self.repository_id.capacity())
                .and_then(|bytes| {
                    self.turns
                        .capacity()
                        .checked_mul(std::mem::size_of::<PreparedDeveloperTurn>())
                        .and_then(|turns| bytes.checked_add(turns))
                })
                .context("prepared episode storage estimate overflow")?,
            |total, turn| {
                total
                    .checked_add(turn.context.capacity())
                    .and_then(|bytes| {
                        turn.output_tokens
                            .capacity()
                            .checked_mul(std::mem::size_of::<u16>())
                            .and_then(|tokens| bytes.checked_add(tokens))
                    })
                    .and_then(|bytes| {
                        let feature_bytes = turn
                            .noesis_candidate_features
                            .as_ref()
                            .map_or(Some(0), |features| {
                                features.capacity().checked_mul(std::mem::size_of::<f32>())
                            })?;
                        bytes.checked_add(feature_bytes)
                    })
                    .context("prepared episode storage estimate overflow")
            },
        )
    }
}

impl PreparedSourceContinuation {
    pub fn prefix_bytes(&self) -> &[u8] {
        &self.prefix
    }

    pub fn target_tokens(&self) -> &[u16] {
        &self.target_tokens
    }

    pub fn storage_bytes(&self) -> Result<usize> {
        let tokens_bytes = self
            .target_tokens
            .capacity()
            .checked_mul(std::mem::size_of::<u16>())
            .context("prepared source sample storage estimate overflow")?;
        let buffers_bytes = self
            .prefix
            .capacity()
            .checked_add(tokens_bytes)
            .context("prepared source sample storage estimate overflow")?;
        std::mem::size_of::<Self>()
            .checked_add(buffers_bytes)
            .context("prepared source sample storage estimate overflow")
    }
}

/// Prepare non-parameterized CPU inputs for one episode. Train and resumed
/// runs call this from a bounded producer thread; prepared queue contents are
/// reconstructed from the deterministic global sample slot after recovery.
pub fn prepare_developer_episode(
    episode: &DeveloperEpisode,
    config: &JointModelConfig,
) -> Result<PreparedDeveloperEpisode> {
    config.validate()?;
    validate_episode(episode, config)?;
    let turns = episode
        .turns
        .iter()
        .enumerate()
        .map(|(index, turn)| {
            let context = compose_native_turn_context(
                &turn.source_context,
                &turn.objective,
                &turn.tool_result_context,
            );
            ensure!(
                context.len() <= MAX_TURN_CONTEXT_BYTES,
                "turn {index} composed source/objective/tool context exceeds native inference limit"
            );
            let mut output_tokens = turn
                .output_target
                .iter()
                .map(|byte| u16::from(*byte))
                .collect::<Vec<_>>();
            output_tokens.push(NATIVE_DECODER_EOS);
            Ok(PreparedDeveloperTurn {
                context,
                output_tokens,
                praxis_action: turn.praxis_action,
                noesis_candidate_features: turn.noesis_candidate_features.clone(),
                noesis_candidate_label: turn.noesis_candidate_label,
                noesis_control_label: turn.noesis_control_label,
                verification_succeeded: turn.verification_succeeded,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(PreparedDeveloperEpisode {
        repository_id: episode.repository_id.clone(),
        outcome_label: episode.outcome_label,
        turns,
    })
}

pub fn prepare_source_continuation(
    prefix: &[u8],
    target: &[u8],
) -> Result<PreparedSourceContinuation> {
    ensure!(
        !prefix.is_empty() && prefix.len() <= MAX_TURN_CONTEXT_BYTES,
        "source continuation prefix is empty or too large"
    );
    ensure!(
        !target.is_empty() && target.len() <= MAX_TURN_TARGET_BYTES,
        "source continuation target is empty or too large"
    );
    let mut target_tokens = target
        .iter()
        .map(|byte| u16::from(*byte))
        .collect::<Vec<_>>();
    target_tokens.push(NATIVE_DECODER_EOS);
    Ok(PreparedSourceContinuation {
        prefix: prefix.to_vec(),
        target_tokens,
        target_bytes: target.len(),
    })
}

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
    config: JointModelConfig,
}

pub struct JointEpisodeLoss {
    pub total: Tensor<1>,
    pub praxis_action: Tensor<1>,
    pub noesis_candidate: Tensor<1>,
    pub noesis_control: Tensor<1>,
    pub decoder_bytes: Tensor<1>,
    pub verification: Tensor<1>,
    pub episode_outcome: Tensor<1>,
    pub turns: usize,
}

/// Source-only continuation loss. Cognitive latent slots are zero-filled and
/// no Praxis, Noesis, tool, action, or verification labels are consumed.
pub struct SourceContinuationLoss {
    pub total: Tensor<1>,
    pub decoder_bytes: Tensor<1>,
    pub target_bytes: usize,
}

/// Durable recurrent state for native, provider-free developer generation.
/// The caller must pass this state back only to the exact model fingerprint it
/// was created from. It contains learned latent state and decoder carry, never
/// permissions or verified tool results.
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
    pub fn to_bytes(&self, config: JointModelConfig) -> Result<Vec<u8>> {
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
        config: JointModelConfig,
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

    fn validate(&self, config: JointModelConfig, expected_artifact_sha256: &str) -> Result<()> {
        ensure!(
            self.format_version == JOINT_INFERENCE_STATE_VERSION
                && is_sha256(expected_artifact_sha256)
                && self.artifact_sha256 == expected_artifact_sha256
                && self.praxis_state.len() == config.praxis_hidden_width
                && self.noesis_latent.len() == config.noesis_hidden_width
                && self.noesis_memory.len() == config.noesis_hidden_width
                && self.noesis_peer_message.len() == config.noesis_message_width
                && self.decoder_hidden.len() == config.decoder_hidden_width
                && self.generated_bytes.len()
                    <= cogfabric_jev_model::native_decoder::MAX_NATIVE_DECODER_OUTPUT_BYTES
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

pub struct JointDeveloperInference {
    pub praxis_action: usize,
    pub praxis_value: f32,
    pub noesis_candidate: usize,
    pub noesis_control: usize,
    pub generated_delta: Vec<u8>,
    pub state: JointDeveloperInferenceState,
}

impl JointDeveloperModel {
    pub fn config(&self) -> JointModelConfig {
        self.config
    }

    pub fn new(config: JointModelConfig, device: &Device) -> Result<Self> {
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

    /// Freeze/unfreeze the four existing model modules for staged pretraining
    /// or joint fine-tuning. Each bridge follows its receiving module, while
    /// the verifier head trains whenever an encoder/cognitive feature source
    /// is trainable.
    pub fn set_trainability(mut self, trainable: ModuleTrainability) -> Self {
        self.encoder = if trainable.encoder {
            self.encoder.unfreeze()
        } else {
            self.encoder.freeze()
        };
        self.praxis = if trainable.praxis {
            self.praxis.unfreeze()
        } else {
            self.praxis.freeze()
        };
        self.noesis = if trainable.noesis {
            self.noesis.unfreeze()
        } else {
            self.noesis.freeze()
        };
        self.decoder = if trainable.decoder {
            self.decoder.unfreeze()
        } else {
            self.decoder.freeze()
        };
        self.encoder_to_praxis_peer = if trainable.praxis {
            self.encoder_to_praxis_peer.unfreeze()
        } else {
            self.encoder_to_praxis_peer.freeze()
        };
        self.noesis_to_praxis_peer = if trainable.praxis {
            self.noesis_to_praxis_peer.unfreeze()
        } else {
            self.noesis_to_praxis_peer.freeze()
        };
        self.praxis_to_noesis_peer = if trainable.noesis {
            self.praxis_to_noesis_peer.unfreeze()
        } else {
            self.praxis_to_noesis_peer.freeze()
        };
        self.joint_to_decoder = if trainable.decoder {
            self.joint_to_decoder.unfreeze()
        } else {
            self.joint_to_decoder.freeze()
        };
        self.verifier = if trainable.encoder || trainable.praxis || trainable.noesis {
            self.verifier.unfreeze()
        } else {
            self.verifier.freeze()
        };
        self.episode_outcome = if trainable.encoder || trainable.praxis || trainable.noesis {
            self.episode_outcome.unfreeze()
        } else {
            self.episode_outcome.freeze()
        };
        self
    }

    /// Encode, reason and teacher-force each turn as one recurrent graph. The
    /// aggregate loss remains attached to every trainable module, including
    /// encoder→Praxis→Noesis→decoder latent exchange. A tool call is learned as
    /// an output target and its correlated result is supplied on a later turn.
    pub fn forward_episode(
        &self,
        episode: &DeveloperEpisode,
        device: &Device,
    ) -> Result<JointEpisodeLoss> {
        let prepared = prepare_developer_episode(episode, &self.config)?;
        self.forward_prepared_episode(&prepared, device)
    }

    /// Execute the exact shared objective from CPU-prepared context/token
    /// buffers. This is equivalent to `forward_episode` and keeps all
    /// parameter-dependent computation on the selected Burn device.
    pub fn forward_prepared_episode(
        &self,
        episode: &PreparedDeveloperEpisode,
        device: &Device,
    ) -> Result<JointEpisodeLoss> {
        self.forward_prepared_episode_inner(episode, device, None)
    }

    /// Execute an episode with a bounded representation cache for an encoder
    /// stage that the caller has frozen. The encoder artifact identity must
    /// name the exact immutable weights used for this invocation.
    pub fn forward_prepared_episode_cached(
        &self,
        episode: &PreparedDeveloperEpisode,
        device: &Device,
        encoder_artifact_sha256: &str,
        cache: &mut FrozenEncoderRepresentationCache,
    ) -> Result<JointEpisodeLoss> {
        ensure!(
            is_sha256(encoder_artifact_sha256),
            "frozen encoder cache requires a lowercase artifact SHA-256"
        );
        self.forward_prepared_episode_inner(episode, device, Some((encoder_artifact_sha256, cache)))
    }

    fn forward_prepared_episode_inner(
        &self,
        episode: &PreparedDeveloperEpisode,
        device: &Device,
        mut frozen_encoder_cache: Option<(&str, &mut FrozenEncoderRepresentationCache)>,
    ) -> Result<JointEpisodeLoss> {
        ensure!(
            !episode.repository_id.trim().is_empty()
                && episode.outcome_label < EPISODE_OUTCOME_CLASSES
                && (1..=MAX_EPISODE_TURNS).contains(&episode.turns.len()),
            "prepared developer episode identity, outcome, or turn count is invalid"
        );
        for (index, turn) in episode.turns.iter().enumerate() {
            ensure!(
                !turn.context.is_empty()
                    && turn.context.len() <= MAX_TURN_CONTEXT_BYTES
                    && turn.output_tokens.len() >= 2
                    && turn.output_tokens.len() <= MAX_TURN_TARGET_BYTES + 1
                    && turn.output_tokens.last() == Some(&NATIVE_DECODER_EOS)
                    && turn.output_tokens[..turn.output_tokens.len() - 1]
                        .iter()
                        .all(|token| *token < NATIVE_DECODER_EOS)
                    && turn
                        .praxis_action
                        .is_none_or(|action| action < self.config.praxis_actions)
                    && turn
                        .noesis_candidate_features
                        .as_ref()
                        .is_none_or(|features| {
                            features.len() == self.config.noesis_candidate_width
                                && features.iter().all(|feature| feature.is_finite())
                        })
                    && (turn.noesis_candidate_features.is_some()
                        == turn.noesis_candidate_label.is_some())
                    && turn
                        .noesis_candidate_label
                        .is_none_or(|label| { label < self.config.noesis_candidates })
                    && turn
                        .noesis_control_label
                        .is_none_or(|label| { label < ModularNoesisModel::CONTROL_ACTIONS }),
                "prepared developer turn {index} violates the model contract"
            );
        }
        let praxis_loss = CrossEntropyLossConfig::new().init(device);
        let noesis_loss = CrossEntropyLossConfig::new().init(device);
        let control_loss = CrossEntropyLossConfig::new().init(device);
        let byte_loss = CrossEntropyLossConfig::new().init(device);
        let episode_outcome_loss = CrossEntropyLossConfig::new().init(device);

        let mut praxis_state = self.praxis.core.initial_state(1, device)?;
        let mut noesis_latent = Tensor::zeros([1, self.config.noesis_hidden_width], device);
        let mut noesis_memory = Tensor::zeros([1, self.config.noesis_hidden_width], device);
        let mut noesis_peer_message = Tensor::zeros([1, self.config.noesis_message_width], device);
        let mut decoder_state = self.decoder.initial_state(1, device)?;
        let mut action_losses = Vec::new();
        let mut candidate_losses = Vec::new();
        let mut control_losses = Vec::new();
        let mut decoder_losses = Vec::new();
        let mut verifier_losses = Vec::new();
        let mut final_joint = None;

        for turn in &episode.turns {
            let encoded = if let Some((encoder_sha256, cache)) = frozen_encoder_cache.as_mut() {
                frozen_encoder_encode(
                    &self.encoder,
                    &turn.context,
                    &episode.repository_id,
                    encoder_sha256,
                    cache,
                    self.config.encoder_width,
                    device,
                )?
            } else {
                self.encoder.forward_bytes(&turn.context, device)?
            };
            let praxis_peer = self.encoder_to_praxis_peer.forward(encoded.clone())
                + self.noesis_to_praxis_peer.forward(noesis_peer_message);
            let praxis = self
                .praxis
                .forward(encoded.clone(), praxis_state, praxis_peer)?;
            praxis_state = praxis.latent.clone();
            if let Some(action) = turn.praxis_action {
                action_losses.push(praxis_loss.forward(
                    praxis.action_logits.clone().cast(FloatDType::F32),
                    Tensor::from_data(TensorData::new(vec![action as i32], [1]), device),
                ));
            }

            let noesis_peer = self.praxis_to_noesis_peer.forward(praxis_state.clone());
            let candidate_features = Tensor::from_data(
                TensorData::new(
                    turn.noesis_candidate_features
                        .clone()
                        .unwrap_or_else(|| vec![0.0; self.config.noesis_candidate_width]),
                    [1, self.config.noesis_candidate_width],
                ),
                device,
            );
            let noesis = self.noesis.forward_training(ModularNoesisTrainInput {
                observation: encoded.clone(),
                candidate_features,
                attention_mask: Tensor::ones([1, 1], device),
                peer_message: noesis_peer,
                latent: noesis_latent,
                memory: noesis_memory,
                steps: 1,
            })?;
            noesis_latent = noesis.latent.clone();
            noesis_memory = noesis.memory.clone();
            noesis_peer_message = noesis.peer_message.clone();
            if let Some(candidate_label) = turn.noesis_candidate_label {
                candidate_losses.push(noesis_loss.forward(
                    noesis.candidate_logits.clone().cast(FloatDType::F32),
                    Tensor::from_data(TensorData::new(vec![candidate_label as i32], [1]), device),
                ));
            }
            if let Some(control_label) = turn.noesis_control_label {
                control_losses.push(control_loss.forward(
                    noesis.control_logits.clone().cast(FloatDType::F32),
                    Tensor::from_data(TensorData::new(vec![control_label as i32], [1]), device),
                ));
            }

            let joint = Tensor::cat(
                vec![encoded.clone(), praxis_state.clone(), noesis_latent.clone()],
                1,
            );
            final_joint = Some(joint.clone());
            let decoder_condition = self.joint_to_decoder.forward(joint.clone());
            if let Some(verified) = turn.verification_succeeded {
                verifier_losses.push(binary_cross_entropy_with_logits_f32(
                    self.verifier.forward(joint.clone()),
                    verified,
                    device,
                ));
            }
            let mut previous = NATIVE_DECODER_BOS as i32;
            for byte in turn.output_tokens.iter().map(|token| i32::from(*token)) {
                let token_ids =
                    Tensor::<1, Int>::from_data(TensorData::new(vec![previous], [1]), device);
                let (logits, next_state) = self.decoder.forward_step(
                    token_ids,
                    decoder_state,
                    decoder_condition.clone(),
                )?;
                decoder_state = next_state;
                decoder_losses.push(byte_loss.forward(
                    logits.cast(FloatDType::F32),
                    Tensor::from_data(TensorData::new(vec![byte], [1]), device),
                ));
                previous = byte;
            }
        }

        let action = mean_or_zero(action_losses, device);
        let candidate = mean_or_zero(candidate_losses, device);
        let control = mean_or_zero(control_losses, device);
        let decoder = mean(decoder_losses);
        let verification = mean_or_zero(verifier_losses, device);
        let episode_outcome = episode_outcome_loss.forward(
            self.episode_outcome
                .forward(final_joint.expect("validated non-empty episode"))
                .cast(FloatDType::F32),
            Tensor::<1, Int>::from_data(
                TensorData::new(vec![episode.outcome_label as i32], [1]),
                device,
            ),
        );
        let total = action.clone()
            + candidate.clone()
            + control.clone()
            + decoder.clone()
            + verification.clone()
            + episode_outcome.clone();
        Ok(JointEpisodeLoss {
            total,
            praxis_action: action,
            noesis_candidate: candidate,
            noesis_control: control,
            decoder_bytes: decoder,
            verification,
            episode_outcome,
            turns: episode.turns.len(),
        })
    }

    /// Train source-prefix continuation through the existing encoder,
    /// joint-to-decoder bridge, and native decoder. Praxis and Noesis slots
    /// are bounded zero tensors, so no fabricated cognitive supervision or
    /// gradients are introduced. Staged callers should select an encoder /
    /// decoder trainability mask before invoking this objective.
    pub fn forward_source_continuation(
        &self,
        prefix: &[u8],
        target: &[u8],
        device: &Device,
    ) -> Result<SourceContinuationLoss> {
        let prepared = prepare_source_continuation(prefix, target)?;
        self.forward_prepared_source_continuation(&prepared, device)
    }

    pub fn forward_prepared_source_continuation(
        &self,
        sample: &PreparedSourceContinuation,
        device: &Device,
    ) -> Result<SourceContinuationLoss> {
        ensure!(
            !sample.prefix.is_empty()
                && sample.prefix.len() <= MAX_TURN_CONTEXT_BYTES
                && sample.target_tokens.len() >= 2
                && sample.target_tokens.len() <= MAX_TURN_TARGET_BYTES + 1
                && sample.target_tokens.last() == Some(&NATIVE_DECODER_EOS),
            "prepared source continuation is invalid"
        );
        let encoded = self.encoder.forward_bytes(&sample.prefix, device)?;
        let praxis_latent = Tensor::zeros([1, self.config.praxis_hidden_width], device);
        let noesis_latent = Tensor::zeros([1, self.config.noesis_hidden_width], device);
        let joint = Tensor::cat(vec![encoded, praxis_latent, noesis_latent], 1);
        let decoder_condition = self.joint_to_decoder.forward(joint);
        let loss = CrossEntropyLossConfig::new().init(device);
        let mut decoder_state = self.decoder.initial_state(1, device)?;
        let mut previous = NATIVE_DECODER_BOS as i32;
        let mut losses = Vec::with_capacity(sample.target_tokens.len());
        for byte in sample.target_tokens.iter().map(|token| i32::from(*token)) {
            let token_ids =
                Tensor::<1, Int>::from_data(TensorData::new(vec![previous], [1]), device);
            let (logits, next_state) =
                self.decoder
                    .forward_step(token_ids, decoder_state, decoder_condition.clone())?;
            decoder_state = next_state;
            losses.push(loss.forward(
                logits.cast(FloatDType::F32),
                Tensor::from_data(TensorData::new(vec![byte], [1]), device),
            ));
            previous = byte;
        }
        let decoder_bytes = mean(losses);
        Ok(SourceContinuationLoss {
            total: decoder_bytes.clone(),
            decoder_bytes,
            target_bytes: sample.target_bytes,
        })
    }

    /// Run one bounded native reasoning/generation turn. Raw source bytes,
    /// objective text and structured tool-result bytes go directly through the
    /// ordered encoder and recurrent cognitive stack. `allowed_tokens` can
    /// enforce a caller-owned grammar (including EOS); no tool is executed by
    /// this method. `on_chunk` receives each generated byte and may stop the
    /// stream by returning an error.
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
                && source_context.len() <= MAX_TURN_CONTEXT_BYTES
                && !objective.trim().is_empty()
                && objective.len() <= 16 * 1024
                && tool_result_context.len() <= MAX_TURN_CONTEXT_BYTES
                && source_context
                    .len()
                    .saturating_add(objective.len())
                    .saturating_add(tool_result_context.len())
                    <= MAX_TURN_CONTEXT_BYTES,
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
                format_version: JOINT_INFERENCE_STATE_VERSION,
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
        // A completed output starts a fresh grammar prefix while preserving the
        // recurrent decoder carry and both cognitive workspaces.
        state.generated_bytes.clear();
        state.decoder_previous_token = NATIVE_DECODER_BOS;
        state.decoder_finished = false;

        let context = compose_native_turn_context(source_context, objective, tool_result_context);
        ensure!(
            context.len() <= MAX_TURN_CONTEXT_BYTES,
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
        let praxis_action_logits = praxis.action_logits.cast(FloatDType::F32);
        let praxis_action = argmax_tensor(praxis_action_logits)?;
        let praxis_value = praxis
            .value
            .cast(FloatDType::F32)
            .into_data()
            .try_to_vec::<f32>()?
            .into_iter()
            .next()
            .ok_or_else(|| anyhow::anyhow!("Praxis returned an empty value estimate"))?;

        let praxis_to_noesis = self.praxis_to_noesis_peer.forward(praxis.latent.clone());
        let noesis = self.noesis.forward_training(ModularNoesisTrainInput {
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
                conditioning_values.clone(),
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
            // Reaching the byte budget closes this turn exactly like EOS.
            state.decoder_previous_token = NATIVE_DECODER_EOS;
            state.decoder_finished = true;
        }
        state.turn = state.turn.saturating_add(1);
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

    pub fn checkpoint_bytes(&self) -> Result<Vec<u8>> {
        Ok(self.clone().into_record().into_bytes()?.to_vec())
    }

    /// Return a deterministic identity for the encoder's exact parameter
    /// record. Frozen-cache callers should capture this once before training.
    pub fn encoder_artifact_sha256(&self) -> Result<String> {
        let bytes = self.encoder.clone().into_record().into_bytes()?;
        Ok(sha256_hex(&bytes))
    }

    pub fn restore_checkpoint(&mut self, bytes: Vec<u8>) -> Result<()> {
        *self = self
            .clone()
            .try_load_record(burn::store::ModuleRecord::from_bytes(
                burn::tensor::Bytes::from_bytes_vec(bytes),
            )?)?;
        Ok(())
    }
}

fn frozen_encoder_encode(
    encoder: &OrderedByteSequenceEncoder,
    input: &[u8],
    source_provenance: &str,
    encoder_artifact_sha256: &str,
    cache: &mut FrozenEncoderRepresentationCache,
    width: usize,
    device: &Device,
) -> Result<Tensor<2>> {
    if let Some(values) = cache.get(encoder_artifact_sha256, source_provenance, input)? {
        ensure!(
            values.len() == width,
            "cached frozen encoder representation width does not match model"
        );
        return Ok(Tensor::from_data(
            TensorData::new(values.to_vec(), [1, width]),
            device,
        ));
    }
    let values = encoder
        .forward_bytes(input, device)?
        .cast(FloatDType::F32)
        .into_data()
        .try_to_vec::<f32>()?;
    ensure!(
        values.len() == width && values.iter().all(|value| value.is_finite()),
        "frozen encoder produced an invalid representation"
    );
    cache.insert(
        encoder_artifact_sha256,
        source_provenance,
        input,
        values.clone(),
    )?;
    Ok(Tensor::from_data(
        TensorData::new(values, [1, width]),
        device,
    ))
}

/// Compose exactly the bounded source/objective/tool-result input used by both
/// training and native inference. Dataset preparation calls the same function
/// so a trainable turn cannot exceed the runtime context contract.
pub fn compose_native_turn_context(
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

fn validate_episode(episode: &DeveloperEpisode, config: &JointModelConfig) -> Result<()> {
    ensure!(
        !episode.repository_id.trim().is_empty(),
        "episode requires repository identity"
    );
    ensure!(
        episode.outcome_label < EPISODE_OUTCOME_CLASSES,
        "episode outcome label is out of range"
    );
    ensure!(
        (1..=MAX_EPISODE_TURNS).contains(&episode.turns.len()),
        "episode turn count is outside its bound"
    );
    for (index, turn) in episode.turns.iter().enumerate() {
        let composed_context = compose_native_turn_context(
            &turn.source_context,
            &turn.objective,
            &turn.tool_result_context,
        );
        ensure!(
            !turn.source_context.is_empty() && turn.source_context.len() <= MAX_TURN_CONTEXT_BYTES,
            "turn {index} source context is empty or too large"
        );
        ensure!(
            !turn.objective.trim().is_empty() && turn.objective.len() <= 16 * 1024,
            "turn {index} objective is empty or too large"
        );
        ensure!(
            turn.tool_result_context.len() <= MAX_TURN_CONTEXT_BYTES,
            "turn {index} tool result is too large"
        );
        ensure!(
            composed_context.len() <= MAX_TURN_CONTEXT_BYTES,
            "turn {index} composed source/objective/tool context exceeds native inference limit"
        );
        ensure!(
            !turn.output_target.is_empty() && turn.output_target.len() <= MAX_TURN_TARGET_BYTES,
            "turn {index} output target is empty or too large"
        );
        ensure!(
            turn.praxis_action
                .is_none_or(|action| action < config.praxis_actions),
            "turn {index} Praxis action is out of range"
        );
        ensure!(
            turn.noesis_candidate_features
                .as_ref()
                .is_none_or(|features| {
                    features.len() == config.noesis_candidate_width
                        && features.iter().all(|value| value.is_finite())
                })
                && (turn.noesis_candidate_features.is_some()
                    == turn.noesis_candidate_label.is_some()),
            "turn {index} Noesis candidate features are invalid"
        );
        ensure!(
            turn.noesis_candidate_label
                .is_none_or(|label| label < config.noesis_candidates),
            "turn {index} Noesis candidate label is out of range"
        );
        ensure!(
            turn.noesis_control_label
                .is_none_or(|label| label < ModularNoesisModel::CONTROL_ACTIONS),
            "turn {index} Noesis control label is out of range"
        );
        ensure!(
            turn.praxis_action.is_some()
                || turn.noesis_candidate_label.is_some()
                || turn.noesis_control_label.is_some()
                || turn.verification_succeeded.is_some()
                || !turn.output_target.is_empty(),
            "turn {index} has no available training objective"
        );
    }
    Ok(())
}

fn binary_cross_entropy_with_logits_f32(
    logits: Tensor<2>,
    verified: bool,
    device: &Device,
) -> Tensor<1> {
    let logits_f32 = logits.cast(FloatDType::F32);
    assert_eq!(logits_f32.dtype(), DType::F32);
    let target = Tensor::<2>::from_data(
        TensorData::new(vec![if verified { 1.0f32 } else { 0.0 }], [1, 1]),
        device,
    )
    .cast(FloatDType::F32);
    assert_eq!(target.dtype(), DType::F32);
    ((target.neg() + 1.0) * logits_f32.clone() - burn::tensor::activation::log_sigmoid(logits_f32))
        .mean()
}

fn mean(losses: Vec<Tensor<1>>) -> Tensor<1> {
    let count = losses.len() as f32;
    let mut iter = losses.into_iter();
    let first = iter.next().expect("validated non-empty episode loss");
    iter.fold(first, |sum, loss| sum + loss) / count
}

fn mean_or_zero(losses: Vec<Tensor<1>>, device: &Device) -> Tensor<1> {
    if losses.is_empty() {
        Tensor::<1>::zeros([1], device).cast(FloatDType::F32)
    } else {
        mean(losses)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::module::{ModuleVisitor, Param};
    use burn::optim::{AdamConfig, GradientsParams};
    use cogfabric_jev_model::cpu_device;

    fn config() -> JointModelConfig {
        JointModelConfig {
            encoder_width: 4,
            encoder_embedding_width: 2,
            encoder_hidden_width: 4,
            encoder_window: 16,
            praxis_hidden_width: 4,
            praxis_message_width: 1,
            praxis_actions: 2,
            noesis_candidate_width: 1,
            noesis_hidden_width: 4,
            noesis_message_width: 1,
            noesis_candidates: 2,
            decoder_conditioning_width: 4,
            decoder_hidden_width: 4,
            decoder_embedding_width: 2,
        }
    }

    fn episode() -> DeveloperEpisode {
        DeveloperEpisode {
            repository_id: "fixture/repo@sha256:0123".into(),
            outcome_label: 0,
            turns: vec![
                DeveloperTurn {
                    source_context: b"fn add(a: i32, b: i32) -> i32 { a + b }".to_vec(),
                    objective: "add an overflow check".into(),
                    tool_result_context: vec![],
                    output_target: b"tool:patch".to_vec(),
                    praxis_action: Some(0),
                    noesis_candidate_features: Some(vec![0.5]),
                    noesis_candidate_label: Some(1),
                    noesis_control_label: Some(0),
                    verification_succeeded: Some(false),
                },
                DeveloperTurn {
                    source_context: b"fn add(a: i32, b: i32) -> i32 { a.checked_add(b).unwrap() }"
                        .to_vec(),
                    objective: "finish with the verified patch".into(),
                    tool_result_context: b"cargo test: passed".to_vec(),
                    output_target: b"Done; patch verified.".to_vec(),
                    praxis_action: Some(1),
                    noesis_candidate_features: Some(vec![1.0]),
                    noesis_candidate_label: Some(0),
                    noesis_control_label: Some(4),
                    verification_succeeded: Some(true),
                },
            ],
        }
    }

    #[test]
    fn frozen_encoder_cache_pins_encoder_provenance_content_and_capacity() {
        let encoder_a = "a".repeat(64);
        let encoder_b = "b".repeat(64);
        let mut cache = FrozenEncoderRepresentationCache::new(220);
        cache
            .insert(
                &encoder_a,
                "repo-one@commit:1234",
                b"source",
                vec![0.25, 0.5],
            )
            .unwrap();
        assert_eq!(
            cache
                .get(&encoder_a, "repo-one@commit:1234", b"source")
                .unwrap(),
            Some([0.25, 0.5].as_slice())
        );
        assert!(cache
            .get(&encoder_b, "repo-one@commit:1234", b"source")
            .unwrap()
            .is_none());
        assert!(cache
            .get(&encoder_a, "repo-two@commit:1234", b"source")
            .unwrap()
            .is_none());
        assert!(cache
            .get(&encoder_a, "repo-one@commit:1234", b"changed")
            .unwrap()
            .is_none());

        cache
            .insert(
                &encoder_a,
                "repo-two@commit:1234",
                b"other-source",
                vec![1.0; 8],
            )
            .unwrap();
        assert!(cache.resident_bytes() <= 220);
        assert!(cache.len() <= 1, "bounded cache should evict the older row");
        assert!(cache
            .get(&encoder_a, "repo-two@commit:1234", b"other-source")
            .unwrap()
            .is_some());
    }

    #[test]
    fn cached_frozen_encoder_episode_reuses_exact_contexts_and_separates_repositories() {
        let device = cpu_device();
        let model = JointDeveloperModel::new(config(), &device)
            .unwrap()
            .set_trainability(ModuleTrainability {
                encoder: false,
                ..ModuleTrainability::ALL
            });
        let prepared = prepare_developer_episode(&episode(), &config()).unwrap();
        let encoder_identity = model.encoder_artifact_sha256().unwrap();
        let mut cache = FrozenEncoderRepresentationCache::new(1024 * 1024);
        let first = model
            .forward_prepared_episode_cached(&prepared, &device, &encoder_identity, &mut cache)
            .unwrap()
            .total
            .into_scalar::<f32>();
        let entries_after_first = cache.len();
        assert_eq!(entries_after_first, prepared.turns.len());
        let second = model
            .forward_prepared_episode_cached(&prepared, &device, &encoder_identity, &mut cache)
            .unwrap()
            .total
            .into_scalar::<f32>();
        assert_eq!(first, second);
        assert_eq!(cache.len(), entries_after_first);

        let mut other_repository = prepared.clone();
        other_repository.repository_id.push_str("-other");
        model
            .forward_prepared_episode_cached(
                &other_repository,
                &device,
                &encoder_identity,
                &mut cache,
            )
            .unwrap();
        assert_eq!(cache.len(), entries_after_first * 2);
    }

    #[test]
    fn episode_preparation_preserves_turn_order_context_labels_and_targets() {
        let source = episode();
        let prepared = prepare_developer_episode(&source, &config()).unwrap();
        assert_eq!(prepared.repository_id(), source.repository_id);
        assert_eq!(prepared.turns.len(), source.turns.len());
        for (original, prepared) in source.turns.iter().zip(&prepared.turns) {
            assert_eq!(
                prepared.context,
                compose_native_turn_context(
                    &original.source_context,
                    &original.objective,
                    &original.tool_result_context,
                )
            );
            let mut expected = original
                .output_target
                .iter()
                .map(|byte| u16::from(*byte))
                .collect::<Vec<_>>();
            expected.push(NATIVE_DECODER_EOS);
            assert_eq!(prepared.output_tokens, expected);
            assert_eq!(prepared.praxis_action, original.praxis_action);
            assert_eq!(
                prepared.noesis_candidate_features,
                original.noesis_candidate_features
            );
            assert_eq!(
                prepared.noesis_candidate_label,
                original.noesis_candidate_label
            );
            assert_eq!(prepared.noesis_control_label, original.noesis_control_label);
            assert_eq!(
                prepared.verification_succeeded,
                original.verification_succeeded
            );
        }
        assert!(prepared.storage_bytes().unwrap() < 64 * 1024);
    }

    #[test]
    fn source_preparation_is_bounded_and_appends_decoder_eos() {
        let prepared = prepare_source_continuation(b"prefix", b"target").unwrap();
        assert_eq!(prepared.prefix_bytes(), b"prefix");
        assert_eq!(
            prepared.target_tokens(),
            &[
                u16::from(b't'),
                u16::from(b'a'),
                u16::from(b'r'),
                u16::from(b'g'),
                u16::from(b'e'),
                u16::from(b't'),
                NATIVE_DECODER_EOS
            ]
        );
        assert_eq!(
            prepared.storage_bytes().unwrap(),
            std::mem::size_of::<PreparedSourceContinuation>()
                + prepared.prefix.capacity()
                + prepared.target_tokens.capacity() * std::mem::size_of::<u16>()
        );
        assert!(prepare_source_continuation(b"", b"target").is_err());
        assert!(prepare_source_continuation(b"prefix", b"").is_err());
    }

    #[test]
    fn multi_turn_episode_backpropagates_through_joint_stack_and_recovers_model_record() {
        let device = cpu_device().autodiff();
        device.seed(20261215);
        let mut model = JointDeveloperModel::new(config(), &device).unwrap();
        let initial_record = model.checkpoint_bytes().unwrap();
        let decoder_only = model.forward_episode(&episode(), &device).unwrap();
        let mut decoder_gradients = decoder_only.decoder_bytes.backward();
        assert!(
            !GradientsParams::from_module(&mut decoder_gradients, &model.encoder).is_empty(),
            "decoder loss must propagate through the encoder"
        );
        assert!(
            !GradientsParams::from_module(&mut decoder_gradients, &model.praxis).is_empty(),
            "decoder loss must propagate through Praxis conditioning"
        );
        assert!(
            !GradientsParams::from_module(&mut decoder_gradients, &model.noesis).is_empty(),
            "decoder loss must propagate through Noesis conditioning"
        );
        assert!(
            !GradientsParams::from_module(&mut decoder_gradients, &model.decoder).is_empty(),
            "decoder loss must update decoder parameters"
        );
        let noesis_only = model.forward_episode(&episode(), &device).unwrap();
        let mut noesis_gradients = noesis_only.noesis_candidate.backward();
        assert!(
            !GradientsParams::from_module(&mut noesis_gradients, &model.encoder).is_empty(),
            "Noesis candidate loss must propagate through source encoding"
        );
        assert!(
            !GradientsParams::from_module(&mut noesis_gradients, &model.praxis).is_empty(),
            "Noesis candidate loss must propagate through the current Praxis peer message"
        );
        assert!(
            !GradientsParams::from_module(&mut noesis_gradients, &model.noesis).is_empty(),
            "Noesis candidate loss must update Noesis parameters"
        );
        assert!(
            GradientsParams::from_module(&mut noesis_gradients, &model.decoder).is_empty(),
            "Noesis candidate loss must not depend on the decoder"
        );
        let outcome_only = model.forward_episode(&episode(), &device).unwrap();
        let mut outcome_gradients = outcome_only.episode_outcome.backward();
        assert!(
            !GradientsParams::from_module(&mut outcome_gradients, &model.episode_outcome)
                .is_empty(),
            "episode outcome loss must update its classification head"
        );
        assert!(
            !GradientsParams::from_module(&mut outcome_gradients, &model.encoder).is_empty(),
            "episode outcome loss must update source encoding"
        );
        assert!(
            !GradientsParams::from_module(&mut outcome_gradients, &model.praxis).is_empty(),
            "episode outcome loss must update Praxis representations"
        );
        assert!(
            !GradientsParams::from_module(&mut outcome_gradients, &model.noesis).is_empty(),
            "episode outcome loss must update Noesis representations"
        );
        let recurrent_exchange = model.forward_episode(&episode(), &device).unwrap();
        let mut exchange_gradients = recurrent_exchange.praxis_action.backward();
        assert!(
            !GradientsParams::from_module(&mut exchange_gradients, &model.noesis).is_empty(),
            "later Praxis actions must backpropagate through the prior-turn Noesis message"
        );
        let losses = model.forward_episode(&episode(), &device).unwrap();
        assert_eq!(losses.turns, 2);
        assert!(losses
            .episode_outcome
            .clone()
            .into_scalar::<f32>()
            .is_finite());
        assert!(losses.total.clone().into_scalar::<f32>().is_finite());
        let mut raw_gradients = losses.total.backward();
        assert!(!GradientsParams::from_module(&mut raw_gradients, &model.encoder).is_empty());
        assert!(!GradientsParams::from_module(&mut raw_gradients, &model.praxis).is_empty());
        assert!(!GradientsParams::from_module(&mut raw_gradients, &model.noesis).is_empty());
        assert!(!GradientsParams::from_module(&mut raw_gradients, &model.decoder).is_empty());
        let gradients = GradientsParams::from_grads(raw_gradients, &model);
        let mut optimizer = AdamConfig::new().init();
        model = optimizer.step(0.001, model, gradients);
        let updated_record = model.checkpoint_bytes().unwrap();
        assert_ne!(
            initial_record, updated_record,
            "joint loss must update model parameters"
        );
        let mut restored = JointDeveloperModel::new(config(), &device).unwrap();
        restored.restore_checkpoint(updated_record.clone()).unwrap();
        assert_eq!(restored.checkpoint_bytes().unwrap(), updated_record);
        assert!(restored.forward_episode(&episode(), &device).is_ok());
    }

    #[test]
    fn source_continuation_trains_encoder_and_decoder_without_cognitive_labels() {
        let device = cpu_device().autodiff();
        device.seed(20261216);
        let model = JointDeveloperModel::new(config(), &device)
            .unwrap()
            .set_trainability(ModuleTrainability {
                encoder: true,
                praxis: false,
                noesis: false,
                decoder: true,
            });
        let loss = model
            .forward_source_continuation(b"fn add(a: i32, b: i32) -> i32 {", b" a + b }", &device)
            .unwrap();
        assert_eq!(loss.target_bytes, b" a + b }".len());
        assert!(loss.total.clone().into_scalar::<f32>().is_finite());
        let mut gradients = loss.total.backward();
        assert!(
            !GradientsParams::from_module(&mut gradients, &model.encoder).is_empty(),
            "source prefix loss must train the ordered byte encoder"
        );
        assert!(
            !GradientsParams::from_module(&mut gradients, &model.decoder).is_empty(),
            "teacher-forced continuation loss must train the native decoder"
        );
        assert!(
            !GradientsParams::from_module(&mut gradients, &model.joint_to_decoder).is_empty(),
            "source and zero cognitive slots must train the decoder conditioning bridge"
        );
        assert!(
            GradientsParams::from_module(&mut gradients, &model.praxis).is_empty(),
            "source-only continuation must not train Praxis without labels"
        );
        assert!(
            GradientsParams::from_module(&mut gradients, &model.noesis).is_empty(),
            "source-only continuation must not train Noesis without labels"
        );
        assert!(model
            .forward_source_continuation(&[], b"target", &device)
            .is_err());
        assert!(model
            .forward_source_continuation(b"prefix", &[], &device)
            .is_err());
    }

    #[test]
    fn stage_optimizer_updates_trainable_modules_and_preserves_frozen_weights() {
        fn record<M: Module>(module: &M) -> Vec<u8> {
            module.clone().into_record().into_bytes().unwrap().to_vec()
        }

        for (trainability, expected_trainable) in [
            (
                ModuleTrainability {
                    encoder: true,
                    praxis: false,
                    noesis: false,
                    decoder: true,
                },
                [true, false, false, true],
            ),
            (
                ModuleTrainability {
                    encoder: false,
                    praxis: true,
                    noesis: true,
                    decoder: false,
                },
                [false, true, true, false],
            ),
        ] {
            let device = cpu_device().autodiff();
            device.seed(20261221);
            let model = JointDeveloperModel::new(config(), &device)
                .unwrap()
                .set_trainability(trainability);
            let before = [
                record(&model.encoder),
                record(&model.praxis),
                record(&model.noesis),
                record(&model.decoder),
            ];
            let loss = model.forward_episode(&episode(), &device).unwrap().total;
            let gradients = GradientsParams::from_grads(loss.backward(), &model);
            let mut optimizer = AdamConfig::new().init();
            let updated = optimizer.step(0.001, model, gradients);
            let after = [
                record(&updated.encoder),
                record(&updated.praxis),
                record(&updated.noesis),
                record(&updated.decoder),
            ];
            for index in 0..before.len() {
                assert_eq!(
                    before[index] != after[index],
                    expected_trainable[index],
                    "module {index} update did not match the selected stage mask"
                );
            }
        }
    }

    #[test]
    fn activation_checkpointing_matches_ordinary_episode_loss_and_update() {
        fn parameter_values<M: Module>(module: &M) -> Vec<Vec<f32>> {
            struct Collect(Vec<Vec<f32>>);
            impl ModuleVisitor for Collect {
                fn visit_float<const D: usize>(&mut self, parameter: &Param<Tensor<D>>) {
                    self.0
                        .push(parameter.val().into_data().try_to_vec::<f32>().unwrap());
                }
            }
            let mut values = Collect(Vec::new());
            module.visit(&mut values);
            values.0
        }

        fn assert_parameters_close(left: &[Vec<f32>], right: &[Vec<f32>]) {
            assert_eq!(left.len(), right.len());
            for (left, right) in left.iter().zip(right) {
                assert_eq!(left.len(), right.len());
                for (left, right) in left.iter().zip(right) {
                    assert!((left - right).abs() <= 1e-6, "{left} != {right}");
                }
            }
        }

        let standard_device = cpu_device().autodiff();
        standard_device.seed(20261222);
        let standard = JointDeveloperModel::new(config(), &standard_device).unwrap();
        let standard_record = standard.checkpoint_bytes().unwrap();

        let checkpoint_device = cpu_device().autodiff().gradient_checkpointing();
        let mut checkpointed = JointDeveloperModel::new(config(), &checkpoint_device).unwrap();
        checkpointed.restore_checkpoint(standard_record).unwrap();
        assert_parameters_close(
            &parameter_values(&standard),
            &parameter_values(&checkpointed),
        );

        let standard_loss = standard
            .forward_episode(&episode(), &standard_device)
            .unwrap()
            .total;
        let checkpoint_loss = checkpointed
            .forward_episode(&episode(), &checkpoint_device)
            .unwrap()
            .total;
        let standard_loss_value = standard_loss.clone().into_scalar::<f32>();
        let checkpoint_loss_value = checkpoint_loss.clone().into_scalar::<f32>();
        assert!((standard_loss_value - checkpoint_loss_value).abs() <= 1e-6);

        let mut standard_optimizer = AdamConfig::new().init();
        let standard_gradients = GradientsParams::from_grads(standard_loss.backward(), &standard);
        let standard_updated = standard_optimizer.step(0.001, standard, standard_gradients);
        let mut checkpoint_optimizer = AdamConfig::new().init();
        let checkpoint_gradients =
            GradientsParams::from_grads(checkpoint_loss.backward(), &checkpointed);
        let checkpoint_updated =
            checkpoint_optimizer.step(0.001, checkpointed, checkpoint_gradients);
        assert_parameters_close(
            &parameter_values(&standard_updated),
            &parameter_values(&checkpoint_updated),
        );
    }

    #[test]
    fn trace_episode_masks_missing_cognitive_labels_but_trains_from_output_and_verified_outcome() {
        let device = cpu_device().autodiff();
        device.seed(20261218);
        let model = JointDeveloperModel::new(config(), &device).unwrap();
        let mut trace_episode = episode();
        for turn in &mut trace_episode.turns {
            turn.praxis_action = None;
            turn.noesis_candidate_features = None;
            turn.noesis_candidate_label = None;
            turn.noesis_control_label = None;
            turn.verification_succeeded = None;
        }
        // Only the compiled-verified final completion has a known verifier label.
        trace_episode
            .turns
            .last_mut()
            .unwrap()
            .verification_succeeded = Some(true);

        let losses = model.forward_episode(&trace_episode, &device).unwrap();
        assert_eq!(losses.praxis_action.clone().into_scalar::<f32>(), 0.0);
        assert_eq!(losses.noesis_candidate.clone().into_scalar::<f32>(), 0.0);
        assert_eq!(losses.noesis_control.clone().into_scalar::<f32>(), 0.0);
        assert!(losses.decoder_bytes.clone().into_scalar::<f32>() > 0.0);
        assert!(losses.verification.clone().into_scalar::<f32>().is_finite());
        assert!(losses.episode_outcome.clone().into_scalar::<f32>() > 0.0);

        let mut output_gradients = losses.decoder_bytes.backward();
        assert!(!GradientsParams::from_module(&mut output_gradients, &model.encoder).is_empty());
        assert!(!GradientsParams::from_module(&mut output_gradients, &model.praxis).is_empty());
        assert!(!GradientsParams::from_module(&mut output_gradients, &model.noesis).is_empty());
        assert!(!GradientsParams::from_module(&mut output_gradients, &model.decoder).is_empty());

        let outcome_losses = model.forward_episode(&trace_episode, &device).unwrap();
        let mut outcome_gradients = outcome_losses.episode_outcome.backward();
        assert!(!GradientsParams::from_module(&mut outcome_gradients, &model.encoder).is_empty());
        assert!(!GradientsParams::from_module(&mut outcome_gradients, &model.praxis).is_empty());
        assert!(!GradientsParams::from_module(&mut outcome_gradients, &model.noesis).is_empty());
    }

    #[test]
    fn joint_dimensions_and_episode_labels_are_validated() {
        assert!(config().validate().is_ok());
        let mut bad = episode();
        bad.turns[0].praxis_action = Some(9);
        let device = cpu_device().autodiff();
        device.seed(20261215);
        let model = JointDeveloperModel::new(config(), &device).unwrap();
        assert!(model.forward_episode(&bad, &device).is_err());
        let mut invalid_outcome = episode();
        invalid_outcome.outcome_label = EPISODE_OUTCOME_CLASSES;
        assert!(model.forward_episode(&invalid_outcome, &device).is_err());
    }

    #[test]
    fn native_inference_carries_latents_through_tool_feedback_and_pins_state() {
        let device = cpu_device();
        device.seed(20261216);
        let model = JointDeveloperModel::new(config(), &device).unwrap();
        let artifact_sha256 = "a".repeat(64);
        let mut streamed = Vec::new();
        let first = model
            .infer_turn(
                &device,
                &artifact_sha256,
                None,
                b"fn add(a: i32, b: i32) -> i32 { a + b }",
                "prepare a checked patch",
                b"",
                &[0.25],
                2,
                |_| Ok(vec![u16::from(b'A')]),
                |chunk| {
                    streamed.extend_from_slice(chunk);
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(streamed, b"AA");
        assert_eq!(first.generated_delta, b"AA");
        assert_eq!(first.state.turn, 1);
        assert_eq!(first.state.artifact_sha256, artifact_sha256);
        assert_eq!(first.state.generated_bytes, b"AA");
        assert!(first.state.decoder_finished);

        let encoded_state = first.state.to_bytes(config()).unwrap();
        let restored =
            JointDeveloperInferenceState::from_bytes(&encoded_state, config(), &artifact_sha256)
                .unwrap();
        assert_eq!(restored, first.state);

        let second = model
            .infer_turn(
                &device,
                &artifact_sha256,
                Some(restored.clone()),
                b"fn add(a: i32, b: i32) -> i32 { a.checked_add(b) }",
                "continue after tool feedback",
                br#"{"call_id":"test-call","result":{"passed":true}}"#,
                &[0.5],
                1,
                |_| Ok(vec![u16::from(b'B')]),
                |_| Ok(()),
            )
            .unwrap();
        assert_eq!(second.generated_delta, b"B");
        assert_eq!(second.state.turn, 2);
        assert_eq!(second.state.generated_bytes, b"B");
        assert_ne!(second.state.noesis_memory, restored.noesis_memory);
        assert_eq!(second.state.artifact_sha256, artifact_sha256);
    }

    #[test]
    fn native_inference_rejects_bad_constraints_and_propagates_cancellation() {
        let device = cpu_device();
        device.seed(20261216);
        let model = JointDeveloperModel::new(config(), &device).unwrap();
        let artifact_sha256 = "b".repeat(64);
        let infer = |allowed: Vec<u16>, on_chunk: fn(&[u8]) -> Result<()>| {
            model.infer_turn(
                &device,
                &artifact_sha256,
                None,
                b"source",
                "objective",
                b"",
                &[0.0],
                1,
                |_| Ok(allowed.clone()),
                on_chunk,
            )
        };
        assert!(infer(vec![u16::MAX], |_| Ok(())).is_err());
        assert!(infer(vec![], |_| Ok(())).is_err());
        let cancelled = infer(vec![u16::from(b'C')], |_| anyhow::bail!("cancelled"));
        assert!(cancelled.is_err());

        let mut state = model
            .infer_turn(
                &device,
                &artifact_sha256,
                None,
                b"source",
                "objective",
                b"",
                &[0.0],
                1,
                |_| Ok(vec![u16::from(b'C')]),
                |_| Ok(()),
            )
            .unwrap()
            .state;
        state.artifact_sha256 = "c".repeat(64);
        assert!(state.to_bytes(config()).is_ok());
        assert!(model
            .infer_turn(
                &device,
                &artifact_sha256,
                Some(state),
                b"source",
                "objective",
                b"",
                &[0.0],
                1,
                |_| Ok(vec![u16::from(b'C')]),
                |_| Ok(()),
            )
            .is_err());
    }

    #[test]
    fn staged_freezing_blocks_only_selected_modules_and_joint_unfreeze_restores_gradients() {
        let device = cpu_device().autodiff();
        let stages = [
            ModuleTrainability {
                encoder: false,
                praxis: true,
                noesis: true,
                decoder: true,
            },
            ModuleTrainability {
                encoder: true,
                praxis: false,
                noesis: true,
                decoder: true,
            },
            ModuleTrainability {
                encoder: true,
                praxis: true,
                noesis: false,
                decoder: true,
            },
            ModuleTrainability {
                encoder: true,
                praxis: true,
                noesis: true,
                decoder: false,
            },
        ];
        for stage in stages {
            device.seed(20261215);
            let model = JointDeveloperModel::new(config(), &device)
                .unwrap()
                .set_trainability(stage);
            let loss = model.forward_episode(&episode(), &device).unwrap();
            let mut gradients = loss.total.backward();
            assert_eq!(
                GradientsParams::from_module(&mut gradients, &model.encoder).is_empty(),
                !stage.encoder,
                "encoder gradient behavior did not follow stage mask"
            );
            assert_eq!(
                GradientsParams::from_module(&mut gradients, &model.praxis).is_empty(),
                !stage.praxis,
                "Praxis gradient behavior did not follow stage mask"
            );
            assert_eq!(
                GradientsParams::from_module(&mut gradients, &model.noesis).is_empty(),
                !stage.noesis,
                "Noesis gradient behavior did not follow stage mask"
            );
            assert_eq!(
                GradientsParams::from_module(&mut gradients, &model.decoder).is_empty(),
                !stage.decoder,
                "decoder gradient behavior did not follow stage mask"
            );
            assert_eq!(
                GradientsParams::from_module(&mut gradients, &model.encoder_to_praxis_peer)
                    .is_empty(),
                !stage.praxis,
                "Praxis input adapter must follow Praxis trainability"
            );
            assert_eq!(
                GradientsParams::from_module(&mut gradients, &model.noesis_to_praxis_peer)
                    .is_empty(),
                !stage.praxis,
                "Noesis-to-Praxis adapter must follow Praxis trainability"
            );
            assert_eq!(
                GradientsParams::from_module(&mut gradients, &model.praxis_to_noesis_peer)
                    .is_empty(),
                !stage.noesis,
                "Praxis-to-Noesis adapter must follow Noesis trainability"
            );
            assert_eq!(
                GradientsParams::from_module(&mut gradients, &model.joint_to_decoder).is_empty(),
                !stage.decoder,
                "decoder-conditioning adapter must follow decoder trainability"
            );
            assert_eq!(
                GradientsParams::from_module(&mut gradients, &model.verifier).is_empty(),
                !(stage.encoder || stage.praxis || stage.noesis),
                "verification head must follow trainable feature sources"
            );
            assert_eq!(
                GradientsParams::from_module(&mut gradients, &model.episode_outcome).is_empty(),
                !(stage.encoder || stage.praxis || stage.noesis),
                "episode outcome head must follow trainable feature sources"
            );
        }

        device.seed(20261215);
        let model = JointDeveloperModel::new(config(), &device)
            .unwrap()
            .set_trainability(stages[0])
            .set_trainability(ModuleTrainability::ALL);
        let loss = model.forward_episode(&episode(), &device).unwrap();
        let mut gradients = loss.total.backward();
        assert!(!GradientsParams::from_module(&mut gradients, &model.encoder).is_empty());
        assert!(!GradientsParams::from_module(&mut gradients, &model.praxis).is_empty());
        assert!(!GradientsParams::from_module(&mut gradients, &model.noesis).is_empty());
        assert!(!GradientsParams::from_module(&mut gradients, &model.decoder).is_empty());
    }

    #[test]
    fn f16_configured_flex_produces_f32_losses_and_frozen_encoder_cache() {
        const CHILD_ENV: &str = "CGF_JEV_LAB_ISOLATED_F16_EPISODE_TEST";
        if std::env::var_os(CHILD_ENV).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .env(CHILD_ENV, "1")
                .args([
                    "f16_configured_flex_produces_f32_losses_and_frozen_encoder_cache",
                    "--nocapture",
                ])
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "isolated F16 Flex test failed:\nstdout: {}\nstderr: {}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            return;
        }

        let mut device = cpu_device();
        device.configure(FloatDType::F16).unwrap();
        let device = device.autodiff();
        device.seed(20261229);

        let model = JointDeveloperModel::new(config(), &device).unwrap();
        let mut verified_episode = episode();
        for turn in &mut verified_episode.turns {
            turn.verification_succeeded = Some(true);
        }
        let prepared_verified = prepare_developer_episode(&verified_episode, &config()).unwrap();
        let verified_losses = model
            .forward_prepared_episode(&prepared_verified, &device)
            .unwrap();
        for tensor in [
            verified_losses.total.clone(),
            verified_losses.praxis_action.clone(),
            verified_losses.noesis_candidate.clone(),
            verified_losses.noesis_control.clone(),
            verified_losses.decoder_bytes.clone(),
            verified_losses.verification.clone(),
            verified_losses.episode_outcome.clone(),
        ] {
            assert_eq!(tensor.dtype(), DType::F32);
            assert!(tensor.into_scalar::<f32>().is_finite());
        }
        let verified_grads = GradientsParams::from_grads(verified_losses.total.backward(), &model);
        assert!(!verified_grads.is_empty());

        let mut sparse_episode = episode();
        for turn in &mut sparse_episode.turns {
            turn.praxis_action = None;
            turn.noesis_candidate_features = None;
            turn.noesis_candidate_label = None;
            turn.noesis_control_label = None;
            turn.verification_succeeded = None;
        }
        let prepared_sparse = prepare_developer_episode(&sparse_episode, &config()).unwrap();
        let sparse_losses = model
            .forward_prepared_episode(&prepared_sparse, &device)
            .unwrap();
        for tensor in [
            sparse_losses.total.clone(),
            sparse_losses.praxis_action.clone(),
            sparse_losses.noesis_candidate.clone(),
            sparse_losses.noesis_control.clone(),
            sparse_losses.decoder_bytes.clone(),
            sparse_losses.verification.clone(),
            sparse_losses.episode_outcome.clone(),
        ] {
            assert_eq!(tensor.dtype(), DType::F32);
            assert!(tensor.into_scalar::<f32>().is_finite());
        }

        let frozen_model = model.set_trainability(ModuleTrainability {
            encoder: false,
            ..ModuleTrainability::ALL
        });
        let encoder_sha = frozen_model.encoder_artifact_sha256().unwrap();
        let mut cache = FrozenEncoderRepresentationCache::new(64 * 1024);
        let first_cached = frozen_model
            .forward_prepared_episode_cached(&prepared_verified, &device, &encoder_sha, &mut cache)
            .unwrap();
        assert_eq!(first_cached.total.dtype(), DType::F32);
        let second_cached = frozen_model
            .forward_prepared_episode_cached(&prepared_verified, &device, &encoder_sha, &mut cache)
            .unwrap();
        assert_eq!(second_cached.total.dtype(), DType::F32);
        assert!(
            (first_cached.total.into_scalar::<f32>() - second_cached.total.into_scalar::<f32>())
                .abs()
                <= 1e-5
        );
        let direct = frozen_encoder_encode(
            &frozen_model.encoder,
            b"direct F16 cache probe",
            "fixture/repo",
            &encoder_sha,
            &mut cache,
            config().encoder_width,
            &device,
        )
        .unwrap();
        assert_eq!(direct.dims(), [1, config().encoder_width]);
        assert!(direct
            .cast(FloatDType::F32)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()
            .iter()
            .all(|value| value.is_finite()));
    }
}
