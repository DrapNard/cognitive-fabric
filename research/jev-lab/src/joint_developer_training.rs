//! Shared differentiable objective for multi-turn developer-agent episodes.
//!
//! This module composes the existing Jev encoder, Praxis, Noesis and byte
//! decoder. It defines an objective and leaves dataset I/O, optimizer policy,
//! checkpoint envelopes and hardware admission to the training runner.

use anyhow::{ensure, Result};
use burn::{
    module::Module,
    nn::{
        loss::{BinaryCrossEntropyLossConfig, CrossEntropyLossConfig},
        Linear, LinearConfig,
    },
    tensor::{Device, FloatDType, Int, Tensor, TensorData},
};
use cogfabric_jev_model::{
    modality_encoder::OrderedByteSequenceEncoder,
    modular_noesis::{ModularNoesisModel, ModularNoesisTrainInput, NoesisMechanism},
    native_decoder::{NativeByteDecoder, NATIVE_DECODER_BOS, NATIVE_DECODER_EOS},
    PraxisModel,
};

const MAX_EPISODE_TURNS: usize = 64;
const MAX_TURN_CONTEXT_BYTES: usize = 64 * 1024;
const MAX_TURN_TARGET_BYTES: usize = 16 * 1024;
const EPISODE_OUTCOME_CLASSES: usize = 3;

#[derive(Clone, Copy, Debug)]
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

#[derive(Clone, Copy, Debug, Default)]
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
    pub praxis_action: usize,
    pub noesis_candidate_features: Vec<f32>,
    pub noesis_candidate_label: usize,
    pub noesis_control_label: usize,
    pub verification_succeeded: bool,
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

impl JointDeveloperModel {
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
        validate_episode(episode, &self.config)?;
        let praxis_loss = CrossEntropyLossConfig::new().init(device);
        let noesis_loss = CrossEntropyLossConfig::new().init(device);
        let control_loss = CrossEntropyLossConfig::new().init(device);
        let byte_loss = CrossEntropyLossConfig::new().init(device);
        let episode_outcome_loss = CrossEntropyLossConfig::new().init(device);
        let verification_loss = BinaryCrossEntropyLossConfig::new()
            .with_logits(true)
            .init(device);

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
            let source = turn_context(turn);
            let encoded = self.encoder.forward_bytes(&source, device)?;
            let praxis_peer = self.encoder_to_praxis_peer.forward(encoded.clone())
                + self.noesis_to_praxis_peer.forward(noesis_peer_message);
            let praxis = self
                .praxis
                .forward(encoded.clone(), praxis_state, praxis_peer)?;
            praxis_state = praxis.latent.clone();
            action_losses.push(praxis_loss.forward(
                praxis.action_logits.cast(FloatDType::F32),
                Tensor::from_data(
                    TensorData::new(vec![turn.praxis_action as i32], [1]),
                    device,
                ),
            ));

            let noesis_peer = self.praxis_to_noesis_peer.forward(praxis_state.clone());
            let candidate_features = Tensor::from_data(
                TensorData::new(
                    turn.noesis_candidate_features.clone(),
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
            candidate_losses.push(noesis_loss.forward(
                noesis.candidate_logits.cast(FloatDType::F32),
                Tensor::from_data(
                    TensorData::new(vec![turn.noesis_candidate_label as i32], [1]),
                    device,
                ),
            ));
            control_losses.push(control_loss.forward(
                noesis.control_logits.cast(FloatDType::F32),
                Tensor::from_data(
                    TensorData::new(vec![turn.noesis_control_label as i32], [1]),
                    device,
                ),
            ));

            let joint = Tensor::cat(
                vec![encoded.clone(), praxis_state.clone(), noesis_latent.clone()],
                1,
            );
            final_joint = Some(joint.clone());
            let decoder_condition = self.joint_to_decoder.forward(joint.clone());
            verifier_losses.push(verification_loss.forward(
                self.verifier.forward(joint).cast(FloatDType::F32),
                Tensor::<2, Int>::from_data(
                    TensorData::new(
                        vec![if turn.verification_succeeded { 1i32 } else { 0 }],
                        [1, 1],
                    ),
                    device,
                ),
            ));
            let mut previous = NATIVE_DECODER_BOS as i32;
            for byte in turn
                .output_target
                .iter()
                .map(|byte| i32::from(*byte))
                .chain(std::iter::once(NATIVE_DECODER_EOS as i32))
            {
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

        let action = mean(action_losses);
        let candidate = mean(candidate_losses);
        let control = mean(control_losses);
        let decoder = mean(decoder_losses);
        let verification = mean(verifier_losses);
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
        ensure!(
            !prefix.is_empty() && prefix.len() <= MAX_TURN_CONTEXT_BYTES,
            "source continuation prefix is empty or too large"
        );
        ensure!(
            !target.is_empty() && target.len() <= MAX_TURN_TARGET_BYTES,
            "source continuation target is empty or too large"
        );

        let encoded = self.encoder.forward_bytes(prefix, device)?;
        let praxis_latent = Tensor::zeros([1, self.config.praxis_hidden_width], device);
        let noesis_latent = Tensor::zeros([1, self.config.noesis_hidden_width], device);
        let joint = Tensor::cat(vec![encoded, praxis_latent, noesis_latent], 1);
        let decoder_condition = self.joint_to_decoder.forward(joint);
        let loss = CrossEntropyLossConfig::new().init(device);
        let mut decoder_state = self.decoder.initial_state(1, device)?;
        let mut previous = NATIVE_DECODER_BOS as i32;
        let mut losses = Vec::with_capacity(target.len() + 1);
        for byte in target
            .iter()
            .map(|byte| i32::from(*byte))
            .chain(std::iter::once(NATIVE_DECODER_EOS as i32))
        {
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
            target_bytes: target.len(),
        })
    }

    pub fn checkpoint_bytes(&self) -> Result<Vec<u8>> {
        Ok(self.clone().into_record().into_bytes()?.to_vec())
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

fn turn_context(turn: &DeveloperTurn) -> Vec<u8> {
    let mut bytes = turn.source_context.clone();
    bytes.extend_from_slice(b"\n\0OBJECTIVE\0");
    bytes.extend_from_slice(turn.objective.as_bytes());
    if !turn.tool_result_context.is_empty() {
        bytes.extend_from_slice(b"\n\0TOOL_RESULT\0");
        bytes.extend_from_slice(&turn.tool_result_context);
    }
    bytes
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
            !turn.output_target.is_empty() && turn.output_target.len() <= MAX_TURN_TARGET_BYTES,
            "turn {index} output target is empty or too large"
        );
        ensure!(
            turn.praxis_action < config.praxis_actions,
            "turn {index} Praxis action is out of range"
        );
        ensure!(
            turn.noesis_candidate_features.len() == config.noesis_candidate_width
                && turn
                    .noesis_candidate_features
                    .iter()
                    .all(|value| value.is_finite()),
            "turn {index} Noesis candidate features are invalid"
        );
        ensure!(
            turn.noesis_candidate_label < config.noesis_candidates,
            "turn {index} Noesis candidate label is out of range"
        );
        ensure!(
            turn.noesis_control_label < ModularNoesisModel::CONTROL_ACTIONS,
            "turn {index} Noesis control label is out of range"
        );
    }
    Ok(())
}

fn mean(losses: Vec<Tensor<1>>) -> Tensor<1> {
    let count = losses.len() as f32;
    let mut iter = losses.into_iter();
    let first = iter.next().expect("validated non-empty episode loss");
    iter.fold(first, |sum, loss| sum + loss) / count
}

#[cfg(test)]
mod tests {
    use super::*;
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
                    praxis_action: 0,
                    noesis_candidate_features: vec![0.5],
                    noesis_candidate_label: 1,
                    noesis_control_label: 0,
                    verification_succeeded: false,
                },
                DeveloperTurn {
                    source_context: b"fn add(a: i32, b: i32) -> i32 { a.checked_add(b).unwrap() }"
                        .to_vec(),
                    objective: "finish with the verified patch".into(),
                    tool_result_context: b"cargo test: passed".to_vec(),
                    output_target: b"Done; patch verified.".to_vec(),
                    praxis_action: 1,
                    noesis_candidate_features: vec![1.0],
                    noesis_candidate_label: 0,
                    noesis_control_label: 4,
                    verification_succeeded: true,
                },
            ],
        }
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
    fn joint_dimensions_and_episode_labels_are_validated() {
        assert!(config().validate().is_ok());
        let mut bad = episode();
        bad.turns[0].praxis_action = 9;
        let device = cpu_device().autodiff();
        device.seed(20261215);
        let model = JointDeveloperModel::new(config(), &device).unwrap();
        assert!(model.forward_episode(&bad, &device).is_err());
        let mut invalid_outcome = episode();
        invalid_outcome.outcome_label = EPISODE_OUTCOME_CLASSES;
        assert!(model.forward_episode(&invalid_outcome, &device).is_err());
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
}
