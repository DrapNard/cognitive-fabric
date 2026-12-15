//! Trainable byte-level native decoder conditioned on learned cognitive inputs.
//!
//! This model is deliberately small and architecture-oriented. It predicts one
//! byte (or EOS) per step from a bounded recurrent state and caller-supplied
//! latent/encoded context. It has no provider or language-model dependency.

use anyhow::{ensure, Result};
use burn::{
    module::Module,
    nn::{Linear, LinearConfig},
    store::ModuleRecord,
    tensor::{activation, Bytes, Device, Int, Tensor, TensorData},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{checkpoint_bytes, MAX_ARTIFACT_BYTES};

pub const NATIVE_DECODER_ARCHITECTURE_ID: &str = "jev.native.byte_decoder";
pub const NATIVE_DECODER_ARCHITECTURE_REVISION: &str = "1";
pub const NATIVE_DECODER_FORMAT_VERSION: u16 = 1;
pub const NATIVE_DECODER_STATE_FORMAT_VERSION: u16 = 1;
pub const NATIVE_DECODER_CONDITIONING_SCHEMA: &str = "praxis_noesis_latents_and_observations/v1";
pub const NATIVE_DECODER_VOCABULARY_SIZE: usize = 258;
pub const NATIVE_DECODER_EOS: u16 = 256;
pub const NATIVE_DECODER_BOS: u16 = 257;
pub const MAX_NATIVE_DECODER_MANIFEST_BYTES: usize = 16 * 1024;
pub const MAX_NATIVE_DECODER_OUTPUT_BYTES: usize = 256 * 1024;
pub const MAX_NATIVE_DECODER_STATE_BYTES: usize = 512 * 1024;

#[derive(Module, Debug)]
pub struct NativeByteDecoder {
    token_embedding: Linear,
    transition: Linear,
    output: Linear,
    conditioning_width: usize,
    hidden_width: usize,
    embedding_width: usize,
}

impl NativeByteDecoder {
    pub fn new(
        conditioning_width: usize,
        hidden_width: usize,
        embedding_width: usize,
        device: &Device,
    ) -> Result<Self> {
        ensure!(
            (1..=16_384).contains(&conditioning_width)
                && (4..=4096).contains(&hidden_width)
                && (2..=1024).contains(&embedding_width),
            "native decoder dimensions are outside the supported bounds"
        );
        Ok(Self {
            token_embedding: LinearConfig::new(NATIVE_DECODER_VOCABULARY_SIZE, embedding_width)
                .init(device),
            transition: LinearConfig::new(
                embedding_width + hidden_width + conditioning_width,
                hidden_width,
            )
            .init(device),
            output: LinearConfig::new(hidden_width, NATIVE_DECODER_VOCABULARY_SIZE - 1)
                .init(device),
            conditioning_width,
            hidden_width,
            embedding_width,
        })
    }

    pub fn initial_state(&self, batch: usize, device: &Device) -> Result<Tensor<2>> {
        ensure!(
            batch > 0 && batch <= 64,
            "native decoder batch size is invalid"
        );
        Ok(Tensor::zeros([batch, self.hidden_width], device))
    }

    /// Predicts byte/EOS logits while updating the recurrent decoder state.
    pub fn forward_step(
        &self,
        token_ids: Tensor<1, Int>,
        state: Tensor<2>,
        conditioning: Tensor<2>,
    ) -> Result<(Tensor<2>, Tensor<2>)> {
        let batch = state.shape()[0];
        ensure!(
            batch > 0
                && token_ids.shape()[0] == batch
                && state.shape()[1] == self.hidden_width
                && conditioning.dims() == [batch, self.conditioning_width],
            "native decoder input dimensions do not match its contract"
        );
        let ids = token_ids.into_data().try_to_vec::<i32>()?;
        ensure!(
            ids.iter()
                .all(|id| (0..NATIVE_DECODER_VOCABULARY_SIZE as i32).contains(id)),
            "native decoder token id is outside its vocabulary"
        );
        let mut one_hot = vec![0.0f32; batch * NATIVE_DECODER_VOCABULARY_SIZE];
        for (row, id) in ids.into_iter().enumerate() {
            one_hot[row * NATIVE_DECODER_VOCABULARY_SIZE + id as usize] = 1.0;
        }
        let token = self.token_embedding.forward(Tensor::from_data(
            TensorData::new(one_hot, [batch, NATIVE_DECODER_VOCABULARY_SIZE]),
            &state.device(),
        ));
        let joined = Tensor::cat(vec![token, state.clone(), conditioning], 1);
        let next = activation::tanh(self.transition.forward(joined));
        let logits = self.output.forward(next.clone());
        Ok((logits, next))
    }

    pub fn parameter_count(&self) -> usize {
        self.token_embedding.num_params() + self.transition.num_params() + self.output.num_params()
    }

    pub fn conditioning_width(&self) -> usize {
        self.conditioning_width
    }

    pub fn hidden_width(&self) -> usize {
        self.hidden_width
    }

    pub fn embedding_width(&self) -> usize {
        self.embedding_width
    }
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct NativeDecoderManifest {
    pub format_version: u16,
    /// Immutable registry identity, such as `native.decoder.bytecode`.
    pub model_id: String,
    /// Immutable candidate/artifact revision assigned by the registry.
    pub artifact_revision: u64,
    pub architecture_id: String,
    pub architecture_revision: String,
    pub tokenizer_id: String,
    pub conditioning_schema: String,
    pub vocabulary_size: usize,
    pub conditioning_width: usize,
    pub hidden_width: usize,
    pub embedding_width: usize,
    pub training_steps: u64,
    pub parameter_count: usize,
    pub checkpoint_sha256: String,
}

/// Durable, version-pinned recurrent decoder state for continued generation.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct NativeDecoderState {
    pub state_format_version: u16,
    pub artifact_sha256: String,
    pub hidden_state: Vec<f32>,
    pub previous_token: u16,
    pub generated_bytes: Vec<u8>,
    pub finished: bool,
}

impl NativeDecoderState {
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        ensure!(
            self.state_format_version == NATIVE_DECODER_STATE_FORMAT_VERSION
                && self.artifact_sha256.len() == 64
                && self
                    .artifact_sha256
                    .bytes()
                    .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
                && self.hidden_state.len() <= 4096
                && self.hidden_state.iter().all(|value| value.is_finite())
                && self.generated_bytes.len() <= MAX_NATIVE_DECODER_OUTPUT_BYTES
                && (self.previous_token == NATIVE_DECODER_BOS
                    || self.previous_token < NATIVE_DECODER_EOS
                    || (self.finished && self.previous_token == NATIVE_DECODER_EOS))
                && (!self.finished || self.previous_token == NATIVE_DECODER_EOS)
                && (self.finished || self.previous_token != NATIVE_DECODER_EOS)
                && (self.previous_token != NATIVE_DECODER_BOS || self.generated_bytes.is_empty()),
            "native decoder state is invalid"
        );
        let bytes = serde_json::to_vec(self)?;
        ensure!(
            bytes.len() <= MAX_NATIVE_DECODER_STATE_BYTES,
            "native decoder state exceeds its byte limit"
        );
        Ok(bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        ensure!(
            bytes.len() <= MAX_NATIVE_DECODER_STATE_BYTES,
            "native decoder state exceeds its byte limit"
        );
        let state: Self = serde_json::from_slice(bytes)?;
        ensure!(
            state.to_bytes()? == bytes,
            "native decoder state is not canonical"
        );
        Ok(state)
    }
}

impl NativeDecoderManifest {
    pub fn validate(&self, checkpoint: &[u8]) -> Result<()> {
        ensure!(
            self.format_version == NATIVE_DECODER_FORMAT_VERSION
                && self.architecture_id == NATIVE_DECODER_ARCHITECTURE_ID
                && self.architecture_revision == NATIVE_DECODER_ARCHITECTURE_REVISION
                && self.vocabulary_size == NATIVE_DECODER_VOCABULARY_SIZE
                && self.tokenizer_id == "utf8-byte/v1"
                && self.conditioning_schema == NATIVE_DECODER_CONDITIONING_SCHEMA
                && !self.model_id.is_empty()
                && self.model_id.len() <= 96
                && self
                    .model_id
                    .bytes()
                    .all(|b| { b.is_ascii_alphanumeric() || b"._/-".contains(&b) })
                && self.artifact_revision > 0
                && self.training_steps > 0
                && (1..=16_384).contains(&self.conditioning_width)
                && (4..=4096).contains(&self.hidden_width)
                && (2..=1024).contains(&self.embedding_width),
            "native decoder manifest is incompatible or invalid"
        );
        ensure!(
            self.checkpoint_sha256.len() == 64
                && self
                    .checkpoint_sha256
                    .bytes()
                    .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
                && sha256(checkpoint) == self.checkpoint_sha256,
            "native decoder checkpoint digest does not match manifest"
        );
        ensure!(
            checkpoint.len() <= MAX_ARTIFACT_BYTES,
            "native decoder checkpoint exceeds limit"
        );
        Ok(())
    }
}

pub fn encode_native_decoder_artifact(
    model_id: &str,
    artifact_revision: u64,
    training_steps: u64,
    model: &NativeByteDecoder,
) -> Result<(Vec<u8>, Vec<u8>)> {
    let checkpoint = checkpoint_bytes(model)?;
    let manifest = NativeDecoderManifest {
        format_version: NATIVE_DECODER_FORMAT_VERSION,
        model_id: model_id.to_owned(),
        artifact_revision,
        architecture_id: NATIVE_DECODER_ARCHITECTURE_ID.to_owned(),
        architecture_revision: NATIVE_DECODER_ARCHITECTURE_REVISION.to_owned(),
        tokenizer_id: "utf8-byte/v1".to_owned(),
        conditioning_schema: NATIVE_DECODER_CONDITIONING_SCHEMA.to_owned(),
        vocabulary_size: NATIVE_DECODER_VOCABULARY_SIZE,
        conditioning_width: model.conditioning_width,
        hidden_width: model.hidden_width,
        embedding_width: model.embedding_width,
        training_steps,
        parameter_count: model.parameter_count(),
        checkpoint_sha256: sha256(&checkpoint),
    };
    manifest.validate(&checkpoint)?;
    Ok((serde_json::to_vec(&manifest)?, checkpoint))
}

pub struct LoadedNativeDecoder {
    pub manifest: NativeDecoderManifest,
    model: NativeByteDecoder,
    device: Device,
}

impl LoadedNativeDecoder {
    pub fn load_bytes_flex(manifest: &[u8], checkpoint: &[u8]) -> Result<Self> {
        Self::load_bytes(manifest, checkpoint, Device::flex())
    }

    pub fn load_bytes(manifest_bytes: &[u8], checkpoint: &[u8], device: Device) -> Result<Self> {
        ensure!(
            manifest_bytes.len() <= MAX_NATIVE_DECODER_MANIFEST_BYTES
                && checkpoint.len() <= MAX_ARTIFACT_BYTES,
            "native decoder artifact exceeds byte limits"
        );
        let manifest: NativeDecoderManifest = serde_json::from_slice(manifest_bytes)?;
        manifest.validate(checkpoint)?;
        let record = ModuleRecord::from_bytes(Bytes::from_bytes_vec(checkpoint.to_vec()))?;
        let model = NativeByteDecoder::new(
            manifest.conditioning_width,
            manifest.hidden_width,
            manifest.embedding_width,
            &device,
        )?
        .try_load_record(record)?;
        ensure!(
            model.parameter_count() == manifest.parameter_count,
            "native decoder parameter count mismatch"
        );
        Ok(Self {
            manifest,
            model,
            device,
        })
    }

    pub fn artifact_id(&self) -> &str {
        &self.manifest.checkpoint_sha256
    }

    /// Greedy incremental byte generation. `allowed` returns vocabulary ids
    /// permitted after the current prefix; this is the seam for Rust-owned
    /// schema/grammar decoding. EOS may be included to stop early.
    pub fn generate_incremental<F, C>(
        &self,
        conditioning: &[f32],
        max_output_bytes: usize,
        allowed: F,
        on_chunk: C,
    ) -> Result<Vec<u8>>
    where
        F: FnMut(&[u8]) -> Result<Vec<u16>>,
        C: FnMut(&[u8]) -> Result<()>,
    {
        let (delta, _) =
            self.generate_with_state(conditioning, None, max_output_bytes, allowed, on_chunk)?;
        Ok(delta)
    }

    /// Generates a bounded continuation and returns the version-pinned latent
    /// state needed to resume after new input, feedback or tool results.
    pub fn generate_with_state<F, C>(
        &self,
        conditioning: &[f32],
        prior_state: Option<NativeDecoderState>,
        max_output_bytes: usize,
        mut allowed: F,
        mut on_chunk: C,
    ) -> Result<(Vec<u8>, NativeDecoderState)>
    where
        F: FnMut(&[u8]) -> Result<Vec<u16>>,
        C: FnMut(&[u8]) -> Result<()>,
    {
        ensure!(
            conditioning.len() == self.manifest.conditioning_width
                && conditioning.iter().all(|value| value.is_finite()),
            "native decoder conditioning vector is invalid"
        );
        ensure!(
            (1..=MAX_NATIVE_DECODER_OUTPUT_BYTES).contains(&max_output_bytes),
            "native decoder output limit is invalid"
        );
        let mut state = match prior_state {
            Some(state) => {
                ensure!(
                    state.state_format_version == NATIVE_DECODER_STATE_FORMAT_VERSION
                        && state.artifact_sha256 == self.manifest.checkpoint_sha256
                        && state.hidden_state.len() == self.manifest.hidden_width
                        && state.hidden_state.iter().all(|value| value.is_finite())
                        && state.generated_bytes.len() <= MAX_NATIVE_DECODER_OUTPUT_BYTES
                        && (state.previous_token == NATIVE_DECODER_BOS
                            || state.previous_token < NATIVE_DECODER_EOS
                            || (state.finished && state.previous_token == NATIVE_DECODER_EOS))
                        && (!state.finished || state.previous_token == NATIVE_DECODER_EOS)
                        && (state.finished || state.previous_token != NATIVE_DECODER_EOS)
                        && (state.previous_token != NATIVE_DECODER_BOS
                            || state.generated_bytes.is_empty()),
                    "native decoder continuation state is incompatible"
                );
                state
            }
            None => NativeDecoderState {
                state_format_version: NATIVE_DECODER_STATE_FORMAT_VERSION,
                artifact_sha256: self.manifest.checkpoint_sha256.clone(),
                hidden_state: vec![0.0; self.manifest.hidden_width],
                previous_token: NATIVE_DECODER_BOS,
                generated_bytes: Vec::new(),
                finished: false,
            },
        };
        if state.finished {
            // Start the next generation turn after the caller integrates
            // feedback. Reuse latent recurrence but reset the grammar prefix.
            state.generated_bytes.clear();
            state.previous_token = NATIVE_DECODER_BOS;
            state.finished = false;
        }
        ensure!(
            state.generated_bytes.len().saturating_add(max_output_bytes)
                <= MAX_NATIVE_DECODER_OUTPUT_BYTES,
            "native decoder session output would exceed byte limit"
        );
        let context = Tensor::from_data(
            TensorData::new(conditioning.to_vec(), [1, conditioning.len()]),
            &self.device,
        );
        let mut recurrent = Tensor::from_data(
            TensorData::new(state.hidden_state.clone(), [1, self.manifest.hidden_width]),
            &self.device,
        );
        let mut delta = Vec::with_capacity(max_output_bytes.min(4096));
        for _ in 0..max_output_bytes {
            let token_tensor = Tensor::<1, Int>::from_data(
                TensorData::new(vec![i32::from(state.previous_token)], [1]),
                &self.device,
            );
            let (logits, next_state) =
                self.model
                    .forward_step(token_tensor, recurrent, context.clone())?;
            recurrent = next_state;
            state.hidden_state = recurrent.clone().into_data().try_to_vec::<f32>()?;
            let values = logits.into_data().try_to_vec::<f32>()?;
            let valid = allowed(&state.generated_bytes)?;
            ensure!(
                !valid.is_empty()
                    && valid
                        .iter()
                        .all(|id| usize::from(*id) < NATIVE_DECODER_VOCABULARY_SIZE - 1),
                "native decoder constraint returned invalid or empty token set"
            );
            let selected = valid
                .into_iter()
                .max_by(|left, right| {
                    values[usize::from(*left)].total_cmp(&values[usize::from(*right)])
                })
                .expect("constraint set checked nonempty");
            if selected == NATIVE_DECODER_EOS {
                state.previous_token = NATIVE_DECODER_EOS;
                state.finished = true;
                return Ok((delta, state));
            }
            let emitted = selected as u8;
            state.previous_token = selected;
            state.generated_bytes.push(emitted);
            delta.push(emitted);
            on_chunk(&[emitted])?;
        }
        // The output budget is a hard end-of-turn boundary. Preserve the
        // recurrent state, but reset the grammar prefix on the next turn just
        // as if the decoder had emitted EOS.
        state.previous_token = NATIVE_DECODER_EOS;
        state.finished = true;
        Ok((delta, state))
    }
}

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn artifact_roundtrip_preserves_version_identity_and_bounds_incremental_output() {
        let device = Device::flex();
        let model = NativeByteDecoder::new(8, 12, 4, &device).unwrap();
        let (manifest_bytes, checkpoint) =
            encode_native_decoder_artifact("native.decoder.fixture", 3, 1, &model).unwrap();
        let loaded = LoadedNativeDecoder::load_bytes_flex(&manifest_bytes, &checkpoint).unwrap();
        assert_eq!(loaded.manifest.artifact_revision, 3);
        let mut chunks = 0;
        let bytes = loaded
            .generate_incremental(
                &[0.0; 8],
                7,
                |_| Ok((0u16..=255).collect()),
                |_| {
                    chunks += 1;
                    Ok(())
                },
            )
            .unwrap();
        assert!(bytes.len() <= 7);
        assert_eq!(chunks, bytes.len());
    }

    #[test]
    fn decoder_rejects_artifact_digest_drift_and_invalid_token_constraints() {
        let device = Device::flex();
        let model = NativeByteDecoder::new(4, 8, 3, &device).unwrap();
        let (manifest, checkpoint) =
            encode_native_decoder_artifact("fixture.decoder", 1, 1, &model).unwrap();
        let mut corrupt = checkpoint.clone();
        corrupt[0] ^= 0x20;
        assert!(LoadedNativeDecoder::load_bytes_flex(&manifest, &corrupt).is_err());
        let loaded = LoadedNativeDecoder::load_bytes_flex(&manifest, &checkpoint).unwrap();
        assert!(loaded
            .generate_incremental(&[0.0; 4], 4, |_| Ok(vec![u16::MAX]), |_| Ok(()))
            .is_err());
    }

    #[test]
    fn decoder_state_is_artifact_pinned_and_starts_a_new_turn_at_the_output_cap() {
        let device = Device::flex();
        let model = NativeByteDecoder::new(4, 8, 3, &device).unwrap();
        let (manifest, checkpoint) =
            encode_native_decoder_artifact("fixture.decoder", 1, 1, &model).unwrap();
        let loaded = LoadedNativeDecoder::load_bytes_flex(&manifest, &checkpoint).unwrap();
        let (first, state) = loaded
            .generate_with_state(&[0.0; 4], None, 2, |_| Ok(vec![b'A' as u16]), |_| Ok(()))
            .unwrap();
        assert_eq!(first, b"AA");
        assert_eq!(state.generated_bytes, b"AA");
        assert!(state.finished);
        let mut turn_steps = 0;
        let (second, continued) = loaded
            .generate_with_state(
                &[0.0; 4],
                Some(state.clone()),
                2,
                |prefix| {
                    if turn_steps == 0 {
                        assert!(prefix.is_empty());
                    } else {
                        assert_eq!(prefix, b"B");
                    }
                    turn_steps += 1;
                    Ok(vec![b'B' as u16])
                },
                |_| Ok(()),
            )
            .unwrap();
        assert_eq!(second, b"BB");
        assert_eq!(continued.generated_bytes, b"BB");
        let (empty_turn, finished) = loaded
            .generate_with_state(
                &[0.0; 4],
                Some(continued),
                2,
                |_| Ok(vec![NATIVE_DECODER_EOS]),
                |_| Ok(()),
            )
            .unwrap();
        assert!(empty_turn.is_empty());
        assert!(finished.finished);
        let restored = NativeDecoderState::from_bytes(&finished.to_bytes().unwrap()).unwrap();
        assert_eq!(restored, finished);
        let (next_turn, next_state) = loaded
            .generate_with_state(
                &[0.5; 4],
                Some(restored),
                1,
                |prefix| {
                    assert!(prefix.is_empty());
                    Ok(vec![b'C' as u16])
                },
                |_| Ok(()),
            )
            .unwrap();
        assert_eq!(next_turn, b"C");
        assert_eq!(next_state.generated_bytes, b"C");
        let mut incompatible = state;
        incompatible.artifact_sha256 = "f".repeat(64);
        assert!(loaded
            .generate_with_state(
                &[0.0; 4],
                Some(incompatible),
                1,
                |_| Ok(vec![1]),
                |_| Ok(())
            )
            .is_err());
    }
}
