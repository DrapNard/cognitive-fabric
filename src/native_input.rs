//! Modality-neutral native input envelopes and bounded encoder dispatch.
//!
//! Payload bytes remain opaque to the fabric. Encoders may be structural,
//! trainable native models, or CPU/GPU adapters; this module never translates
//! input through the language model.

use anyhow::{bail, ensure, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, VecDeque},
    sync::{Arc, Mutex},
};

pub const MAX_NATIVE_INPUT_BYTES: usize = 256 * 1024;
pub const MAX_NATIVE_INPUTS_PER_BATCH: usize = 64;
pub const MAX_NATIVE_BATCH_BYTES: usize = 2 * 1024 * 1024;
const CACHE_CAPACITY: usize = 512;
type RegisteredEncoder = (Arc<dyn ModalityEncoder>, u64);
type EncoderMap = BTreeMap<(Modality, Option<usize>), RegisteredEncoder>;

#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Modality {
    SourceCode,
    Tokens,
    Ast,
    IntermediateRepresentation,
    Graph,
    StructuredToolResult,
    CompilerDiagnostics,
    Patch,
    Binary,
}

impl Modality {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::SourceCode => "source_code",
            Self::Tokens => "tokens",
            Self::Ast => "ast",
            Self::IntermediateRepresentation => "intermediate_representation",
            Self::Graph => "graph",
            Self::StructuredToolResult => "structured_tool_result",
            Self::CompilerDiagnostics => "compiler_diagnostics",
            Self::Patch => "patch",
            Self::Binary => "binary",
        }
    }
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Provenance {
    /// Origin class such as `opencode`, `compiler`, `repository`, or `user`.
    pub source: String,
    /// Opaque client tool-call identity, compiler invocation, or source record ID.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub media_type: Option<String>,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "role", rename_all = "snake_case", deny_unknown_fields)]
pub enum Target {
    Praxis,
    Noesis { entity_id: String },
}

/// Original bytes are retained beside every encoded representation. The bytes
/// are not assumed to be text, JSON, or safe instructions.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct NativeInput {
    pub schema_version: u16,
    pub input_id: String,
    pub modality: Modality,
    pub target: Target,
    pub provenance: Provenance,
    pub payload: Vec<u8>,
    pub payload_sha256: String,
}

impl NativeInput {
    pub fn new(
        input_id: String,
        modality: Modality,
        target: Target,
        provenance: Provenance,
        payload: Vec<u8>,
    ) -> Result<Self> {
        let payload_sha256 = hex::encode(Sha256::digest(&payload));
        let input = Self {
            schema_version: 1,
            input_id,
            modality,
            target,
            provenance,
            payload,
            payload_sha256,
        };
        input.validate()?;
        Ok(input)
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.schema_version == 1
                && !self.input_id.is_empty()
                && self.input_id.len() <= 128
                && !self.input_id.chars().any(char::is_control)
                && !self.payload.is_empty()
                && self.payload.len() <= MAX_NATIVE_INPUT_BYTES
                && !self.provenance.source.is_empty()
                && self.provenance.source.len() <= 64
                && self
                    .provenance
                    .source
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
                && self
                    .provenance
                    .source_id
                    .as_ref()
                    .is_none_or(|v| valid_text_id(v, 256))
                && self
                    .provenance
                    .tool_call_id
                    .as_ref()
                    .is_none_or(|v| valid_text_id(v, 128))
                && self
                    .provenance
                    .media_type
                    .as_ref()
                    .is_none_or(|v| valid_text_id(v, 128)),
            "Native input envelope is outside its schema or resource bounds"
        );
        if let Target::Noesis { entity_id } = &self.target {
            ensure!(valid_text_id(entity_id, 128), "Invalid Noesis entity ID");
        }
        ensure!(
            self.payload_sha256 == hex::encode(Sha256::digest(&self.payload)),
            "Native input digest does not match its original bytes"
        );
        Ok(())
    }
}

fn valid_text_id(value: &str, max: usize) -> bool {
    !value.is_empty() && value.len() <= max && !value.chars().any(char::is_control)
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "kind", content = "index", rename_all = "snake_case")]
pub enum ExecutionDevice {
    Cpu,
    Cuda(u32),
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct EncodedInput {
    pub original: NativeInput,
    pub encoder_id: String,
    pub encoder_revision: String,
    pub encoder_generation: u64,
    pub encoder_has_learned_parameters: bool,
    pub execution_device: ExecutionDevice,
    pub representation: Vec<f32>,
    pub cache_hit: bool,
}

/// Extension point for modality-specific implementations, including trainable
/// encoders whose immutable artifact/version is returned by `identity`. A
/// trainer or learned encoder must not be inferred from this interface alone.
pub trait ModalityEncoder: Send + Sync {
    fn modality(&self) -> Modality;
    fn identity(&self) -> (&str, &str);
    /// `Some(width)` pins a trained artifact to an exact cognitive-role width.
    /// `None` is reserved for explicitly installed width-adaptive fixtures.
    fn output_width(&self) -> Option<usize> {
        None
    }
    /// True only when this encoder wraps pinned learned parameters. Structural
    /// feature adapters and fixture encoders use the default `false`.
    fn has_learned_parameters(&self) -> bool {
        false
    }
    /// Conservative model-weight bytes used for configured native device
    /// admission. Structural adapters report zero.
    fn estimated_runtime_bytes(&self) -> u64 {
        0
    }
    fn encode_batch(
        &self,
        inputs: &[NativeInput],
        output_width: usize,
        device: ExecutionDevice,
    ) -> Result<Vec<Vec<f32>>>;
}

/// Deterministic byte-feature fallback for integration tests and untrained
/// routing. It is intentionally not described as semantic or learned.
pub struct StructuralHashEncoder {
    modality: Modality,
}

impl StructuralHashEncoder {
    pub fn new(modality: Modality) -> Self {
        Self { modality }
    }
}

impl ModalityEncoder for StructuralHashEncoder {
    fn modality(&self) -> Modality {
        self.modality
    }

    fn identity(&self) -> (&str, &str) {
        ("structural_hash", "1")
    }

    fn encode_batch(
        &self,
        inputs: &[NativeInput],
        output_width: usize,
        device: ExecutionDevice,
    ) -> Result<Vec<Vec<f32>>> {
        ensure!(
            output_width > 0 && output_width <= 4096,
            "Invalid native feature width"
        );
        if device != ExecutionDevice::Cpu {
            bail!("The structural fallback encoder supports CPU only")
        }
        let mut batch = Vec::with_capacity(inputs.len());
        for input in inputs {
            input.validate()?;
            ensure!(
                input.modality == self.modality,
                "Encoder received the wrong modality"
            );
            let mut features = vec![0.0f32; output_width];
            for (position, chunk) in input.payload.chunks(8).enumerate() {
                let mut hasher = Sha256::new();
                hasher.update(input.modality.as_str().as_bytes());
                hasher.update((position as u64).to_le_bytes());
                hasher.update(chunk);
                let digest = hasher.finalize();
                let index = u64::from_le_bytes(digest[..8].try_into()?) as usize % output_width;
                let sign = if digest[8] & 1 == 0 { 1.0 } else { -1.0 };
                features[index] += sign / (input.payload.len() as f32).sqrt();
            }
            for value in &mut features {
                *value = value.clamp(-1.0, 1.0);
            }
            batch.push(features);
        }
        Ok(batch)
    }
}

#[derive(Default)]
struct Cache {
    values: BTreeMap<String, Vec<f32>>,
    insertion_order: VecDeque<String>,
}

/// Bounded encoder registry with modality batching and content-addressed
/// incremental caching. Replacing an encoder changes the cache key by version.
#[derive(Default)]
pub struct EncoderRegistry {
    encoders: std::sync::RwLock<EncoderMap>,
    next_generation: std::sync::atomic::AtomicU64,
    cache: Mutex<Cache>,
}

impl EncoderRegistry {
    pub fn with_structural_fallbacks() -> Self {
        let registry = Self::default();
        for modality in [
            Modality::SourceCode,
            Modality::Tokens,
            Modality::Ast,
            Modality::IntermediateRepresentation,
            Modality::Graph,
            Modality::StructuredToolResult,
            Modality::CompilerDiagnostics,
            Modality::Patch,
            Modality::Binary,
        ] {
            registry
                .register(Arc::new(StructuralHashEncoder::new(modality)))
                .unwrap();
        }
        registry
    }

    pub fn register(&self, encoder: Arc<dyn ModalityEncoder>) -> Result<()> {
        let modality = encoder.modality();
        let (id, revision) = encoder.identity();
        ensure!(
            valid_text_id(id, 128) && valid_text_id(revision, 64),
            "Invalid encoder identity"
        );
        if let Some(width) = encoder.output_width() {
            ensure!(
                (1..=4096).contains(&width),
                "Invalid encoder artifact output width"
            );
        }
        let generation = self
            .next_generation
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            .saturating_add(1);
        ensure!(generation > 0, "Native encoder generation is exhausted");
        self.encoders
            .write()
            .map_err(|_| anyhow::anyhow!("Native encoder registry lock poisoned"))?
            .insert((modality, encoder.output_width()), (encoder, generation));
        Ok(())
    }

    /// Estimate the unique encoder weight footprint for a session batch on
    /// the selected CUDA device. CPU execution reports no device allocation.
    pub fn estimate_device_memory_bytes(
        &self,
        inputs: &[NativeInput],
        entity_ids: &[String],
        praxis_width: usize,
        noesis_width: usize,
        device: ExecutionDevice,
    ) -> Result<u64> {
        if device == ExecutionDevice::Cpu {
            return Ok(0);
        }
        let registry = self
            .encoders
            .read()
            .map_err(|_| anyhow::anyhow!("Native encoder registry lock poisoned"))?;
        let mut keys = std::collections::BTreeSet::new();
        let mut total = 0u64;
        for input in inputs {
            let width = match &input.target {
                Target::Praxis => praxis_width,
                Target::Noesis { entity_id } => {
                    ensure!(
                        entity_ids.iter().any(|id| id == entity_id),
                        "Native input targets an unknown Noesis entity"
                    );
                    noesis_width
                }
            };
            let key = (input.modality, width);
            if !keys.insert(key) {
                continue;
            }
            let encoder = registry
                .get(&(input.modality, Some(width)))
                .or_else(|| registry.get(&(input.modality, None)))
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "No native encoder is registered for {}",
                        input.modality.as_str()
                    )
                })?;
            total = total.saturating_add(encoder.0.estimated_runtime_bytes());
        }
        Ok(total)
    }

    pub fn encode_batch(
        &self,
        inputs: &[NativeInput],
        output_width: usize,
        device: ExecutionDevice,
    ) -> Result<Vec<EncodedInput>> {
        ensure!(
            !inputs.is_empty() && inputs.len() <= MAX_NATIVE_INPUTS_PER_BATCH,
            "Native input batch is empty or exceeds its item limit"
        );
        let mut input_ids = std::collections::BTreeSet::new();
        let byte_count = inputs.iter().try_fold(0usize, |total, input| {
            input.validate()?;
            ensure!(
                input_ids.insert(input.input_id.as_str()),
                "Native input IDs must be unique within a batch"
            );
            total
                .checked_add(input.payload.len())
                .ok_or_else(|| anyhow::anyhow!("Native batch size overflow"))
        })?;
        ensure!(
            byte_count <= MAX_NATIVE_BATCH_BYTES,
            "Native input batch exceeds its byte limit"
        );

        let mut groups: BTreeMap<(Modality, usize), Vec<(usize, NativeInput)>> = BTreeMap::new();
        for (index, input) in inputs.iter().cloned().enumerate() {
            let width = output_width;
            groups
                .entry((input.modality, width))
                .or_default()
                .push((index, input));
        }
        let mut outputs: Vec<Option<EncodedInput>> = vec![None; inputs.len()];
        for ((modality, width), group) in groups {
            let registry = self
                .encoders
                .read()
                .map_err(|_| anyhow::anyhow!("Native encoder registry lock poisoned"))?;
            let (encoder, encoder_generation) = registry
                .get(&(modality, Some(width)))
                .or_else(|| registry.get(&(modality, None)))
                .cloned()
                .ok_or_else(|| {
                    anyhow::anyhow!("No native encoder is registered for {}", modality.as_str())
                })?;
            let (encoder_id, encoder_revision) = encoder.identity();
            let mut misses = Vec::new();
            let mut destinations = Vec::new();
            for (index, input) in group {
                let key = cache_key(
                    &input,
                    encoder_id,
                    encoder_revision,
                    encoder_generation,
                    width,
                    device,
                );
                let cached = self
                    .cache
                    .lock()
                    .map_err(|_| anyhow::anyhow!("Native encoder cache lock poisoned"))?
                    .values
                    .get(&key)
                    .cloned();
                if let Some(representation) = cached {
                    outputs[index] = Some(EncodedInput {
                        original: input,
                        encoder_id: encoder_id.into(),
                        encoder_revision: encoder_revision.into(),
                        encoder_generation,
                        encoder_has_learned_parameters: encoder.has_learned_parameters(),
                        execution_device: device,
                        representation,
                        cache_hit: true,
                    });
                } else {
                    destinations.push((index, input, key));
                    misses.push(destinations.last().unwrap().1.clone());
                }
            }
            if misses.is_empty() {
                continue;
            }
            let encoded = encoder.encode_batch(&misses, width, device)?;
            ensure!(
                encoded.len() == misses.len(),
                "Native encoder returned the wrong batch count"
            );
            for ((index, input, key), representation) in destinations.into_iter().zip(encoded) {
                ensure!(
                    representation.len() == width
                        && representation
                            .iter()
                            .all(|v| v.is_finite() && v.abs() <= 32.0),
                    "Native encoder output violates its feature contract"
                );
                let mut cache = self
                    .cache
                    .lock()
                    .map_err(|_| anyhow::anyhow!("Native encoder cache lock poisoned"))?;
                if !cache.values.contains_key(&key) {
                    cache.values.insert(key.clone(), representation.clone());
                    cache.insertion_order.push_back(key);
                    while cache.values.len() > CACHE_CAPACITY {
                        if let Some(expired) = cache.insertion_order.pop_front() {
                            cache.values.remove(&expired);
                        }
                    }
                }
                outputs[index] = Some(EncodedInput {
                    original: input,
                    encoder_id: encoder_id.into(),
                    encoder_revision: encoder_revision.into(),
                    encoder_generation,
                    encoder_has_learned_parameters: encoder.has_learned_parameters(),
                    execution_device: device,
                    representation,
                    cache_hit: false,
                });
            }
        }
        outputs
            .into_iter()
            .map(|value| value.ok_or_else(|| anyhow::anyhow!("Native encoder omitted an input")))
            .collect()
    }
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct InputReceipt {
    pub input_id: String,
    pub modality: Modality,
    pub target: Target,
    pub provenance: Provenance,
    pub payload_sha256: String,
    pub encoder_id: String,
    pub encoder_revision: String,
    pub encoder_generation: u64,
    pub encoder_has_learned_parameters: bool,
    pub representation_sha256: String,
    pub representation_width: usize,
    pub cache_hit: bool,
}

pub struct EncodedSessionInputs {
    pub praxis_observation: Vec<f32>,
    pub noesis_observations: Vec<f32>,
    pub receipts: Vec<InputReceipt>,
    /// Retained for the full native inference call so source bytes and their
    /// provenance remain bound to the exact encoded representation.
    pub encoded_inputs: Vec<EncodedInput>,
}

impl EncoderRegistry {
    pub fn encode_session_inputs(
        &self,
        inputs: &[NativeInput],
        entity_ids: &[String],
        praxis_width: usize,
        noesis_width: usize,
        device: ExecutionDevice,
    ) -> Result<EncodedSessionInputs> {
        ensure!(
            !entity_ids.is_empty() && entity_ids.len() <= 64,
            "Native session entity count is outside its bounds"
        );
        let mut entity_set = std::collections::BTreeSet::new();
        ensure!(
            entity_ids
                .iter()
                .all(|id| valid_text_id(id, 128) && entity_set.insert(id)),
            "Native session entity IDs are invalid or duplicated"
        );
        let mut grouped: BTreeMap<(Modality, usize), Vec<(usize, NativeInput)>> = BTreeMap::new();
        let mut input_ids = std::collections::BTreeSet::new();
        for (index, input) in inputs.iter().cloned().enumerate() {
            input.validate()?;
            ensure!(
                input_ids.insert(input.input_id.clone()),
                "Native input IDs must be unique within a session cycle"
            );
            let width = match &input.target {
                Target::Praxis => praxis_width,
                Target::Noesis { entity_id } => {
                    ensure!(
                        entity_set.contains(entity_id),
                        "Native input targets an unknown Noesis entity"
                    );
                    noesis_width
                }
            };
            grouped
                .entry((input.modality, width))
                .or_default()
                .push((index, input));
        }
        ensure!(!grouped.is_empty(), "Native session input batch is empty");
        let all: Vec<_> = grouped
            .values()
            .flat_map(|entries| entries.iter().map(|(_, input)| input.clone()))
            .collect();
        ensure!(
            all.len() <= MAX_NATIVE_INPUTS_PER_BATCH,
            "Native input batch exceeds its item limit"
        );
        let byte_count = all.iter().try_fold(0usize, |total, input| {
            total
                .checked_add(input.payload.len())
                .ok_or_else(|| anyhow::anyhow!("Native batch size overflow"))
        })?;
        ensure!(
            byte_count <= MAX_NATIVE_BATCH_BYTES,
            "Native input batch exceeds its byte limit"
        );

        let mut encoded: Vec<Option<EncodedInput>> = vec![None; inputs.len()];
        for ((modality, width), group) in grouped {
            let indices: Vec<_> = group.iter().map(|(index, _)| *index).collect();
            let values: Vec<_> = group.into_iter().map(|(_, input)| input).collect();
            let outputs = self.encode_batch(&values, width, device)?;
            for (index, output) in indices.into_iter().zip(outputs) {
                encoded[index] = Some(output);
            }
            let _ = modality;
        }
        let encoded_inputs: Vec<_> = encoded
            .into_iter()
            .map(|value| value.ok_or_else(|| anyhow::anyhow!("Native encoder omitted an input")))
            .collect::<Result<_>>()?;
        // Untargeted roles receive neutral observations and continue from
        // their persisted recurrent state; one input need not be duplicated
        // across every cognitive entity.
        let mut praxis = vec![0.0f32; praxis_width];
        let mut praxis_count = 0usize;
        let mut noesis = vec![vec![0.0f32; noesis_width]; entity_ids.len()];
        let mut noesis_counts = vec![0usize; entity_ids.len()];
        let index_by_id: BTreeMap<_, _> = entity_ids
            .iter()
            .enumerate()
            .map(|(index, id)| (id.as_str(), index))
            .collect();
        let mut receipts = Vec::with_capacity(encoded_inputs.len());
        for input in &encoded_inputs {
            match &input.original.target {
                Target::Praxis => {
                    add_mean(&mut praxis, &input.representation, praxis_count)?;
                    praxis_count += 1;
                }
                Target::Noesis { entity_id } => {
                    let index = *index_by_id
                        .get(entity_id.as_str())
                        .ok_or_else(|| anyhow::anyhow!("Unknown Noesis entity"))?;
                    add_mean(
                        &mut noesis[index],
                        &input.representation,
                        noesis_counts[index],
                    )?;
                    noesis_counts[index] += 1;
                }
            }
            receipts.push(InputReceipt {
                input_id: input.original.input_id.clone(),
                modality: input.original.modality,
                target: input.original.target.clone(),
                provenance: input.original.provenance.clone(),
                payload_sha256: input.original.payload_sha256.clone(),
                encoder_id: input.encoder_id.clone(),
                encoder_revision: input.encoder_revision.clone(),
                encoder_generation: input.encoder_generation,
                encoder_has_learned_parameters: input.encoder_has_learned_parameters,
                representation_sha256: hex::encode(Sha256::digest(serde_json::to_vec(
                    &input.representation,
                )?)),
                representation_width: input.representation.len(),
                cache_hit: input.cache_hit,
            });
        }
        ensure!(
            praxis_count > 0 || noesis_counts.iter().any(|count| *count > 0),
            "Native session input batch has no routed observations"
        );
        Ok(EncodedSessionInputs {
            praxis_observation: praxis,
            noesis_observations: noesis.into_iter().flatten().collect(),
            receipts,
            encoded_inputs,
        })
    }
}

fn add_mean(accumulator: &mut Vec<f32>, value: &[f32], count: usize) -> Result<()> {
    if accumulator.is_empty() {
        accumulator.resize(value.len(), 0.0);
    }
    ensure!(
        accumulator.len() == value.len(),
        "Native encoder output widths differ"
    );
    let next_count = count + 1;
    for (target, item) in accumulator.iter_mut().zip(value) {
        *target += (*item - *target) / next_count as f32;
    }
    Ok(())
}

fn cache_key(
    input: &NativeInput,
    encoder_id: &str,
    revision: &str,
    generation: u64,
    width: usize,
    device: ExecutionDevice,
) -> String {
    let bytes = serde_json::to_vec(&(
        input.modality,
        &input.payload_sha256,
        encoder_id,
        revision,
        generation,
        width,
        device,
    ))
    .unwrap_or_default();
    hex::encode(Sha256::digest(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    struct WidthEncoder {
        width: usize,
        name: String,
    }

    impl ModalityEncoder for WidthEncoder {
        fn modality(&self) -> Modality {
            Modality::SourceCode
        }

        fn identity(&self) -> (&str, &str) {
            (&self.name, "test-v1")
        }

        fn output_width(&self) -> Option<usize> {
            Some(self.width)
        }

        fn encode_batch(
            &self,
            inputs: &[NativeInput],
            output_width: usize,
            device: ExecutionDevice,
        ) -> Result<Vec<Vec<f32>>> {
            ensure!(device == ExecutionDevice::Cpu && output_width == self.width);
            Ok(inputs
                .iter()
                .map(|_| vec![self.width as f32; self.width])
                .collect())
        }
    }

    fn input(id: &str, modality: Modality, target: Target, payload: &[u8]) -> NativeInput {
        NativeInput::new(
            id.into(),
            modality,
            target,
            Provenance {
                source: "opencode".into(),
                source_id: Some("fixture".into()),
                tool_call_id: Some("call_1".into()),
                media_type: None,
            },
            payload.to_vec(),
        )
        .unwrap()
    }

    #[test]
    fn opaque_inputs_preserve_source_provenance_and_incrementally_cache_batches() {
        let registry = EncoderRegistry::with_structural_fallbacks();
        let inputs = vec![
            input(
                "tool-result",
                Modality::StructuredToolResult,
                Target::Noesis {
                    entity_id: "tool-1".into(),
                },
                &[0, 255, 7, 0],
            ),
            input(
                "patch",
                Modality::Patch,
                Target::Praxis,
                b"@@ -1 +1 @@\n-a\n+b",
            ),
            input(
                "ast",
                Modality::Ast,
                Target::Noesis {
                    entity_id: "ast-1".into(),
                },
                &[1, 0, 9],
            ),
        ];
        let first = registry
            .encode_batch(&inputs, 32, ExecutionDevice::Cpu)
            .unwrap();
        assert_eq!(first.len(), inputs.len());
        assert!(first.iter().all(|encoded| encoded.original.payload
            == inputs
                .iter()
                .find(|input| input.input_id == encoded.original.input_id)
                .unwrap()
                .payload));
        assert_eq!(
            first[0].original.provenance.tool_call_id.as_deref(),
            Some("call_1")
        );
        assert!(first.iter().all(|encoded| !encoded.cache_hit));
        let second = registry
            .encode_batch(&inputs, 32, ExecutionDevice::Cpu)
            .unwrap();
        assert!(second.iter().all(|encoded| encoded.cache_hit));
        assert_eq!(
            first
                .iter()
                .map(|item| &item.representation)
                .collect::<Vec<_>>(),
            second
                .iter()
                .map(|item| &item.representation)
                .collect::<Vec<_>>()
        );
        registry
            .register(Arc::new(StructuralHashEncoder::new(
                Modality::StructuredToolResult,
            )))
            .unwrap();
        let replacement = registry
            .encode_batch(&inputs[..1], 32, ExecutionDevice::Cpu)
            .unwrap();
        assert!(!replacement[0].cache_hit);
        assert!(replacement[0].encoder_generation > first[0].encoder_generation);
    }

    #[test]
    fn empty_runtime_registry_rejects_missing_trained_encoder_without_hash_fallback() {
        let registry = EncoderRegistry::default();
        let source = input(
            "code",
            Modality::SourceCode,
            Target::Praxis,
            b"fn main() {}",
        );
        let error = registry
            .encode_batch(&[source], 8, ExecutionDevice::Cpu)
            .unwrap_err();
        assert!(error
            .to_string()
            .contains("No native encoder is registered"));
    }

    #[test]
    fn a_single_modality_input_routes_only_to_its_targeted_native_role() {
        let registry = EncoderRegistry::with_structural_fallbacks();
        let entities = vec!["solver".to_owned(), "critic".to_owned()];
        let input = input(
            "tool-result",
            Modality::StructuredToolResult,
            Target::Noesis {
                entity_id: "solver".into(),
            },
            b"{\"ok\":true}",
        );
        let encoded = registry
            .encode_session_inputs(&[input], &entities, 8, 8, ExecutionDevice::Cpu)
            .unwrap();
        assert_eq!(encoded.praxis_observation, vec![0.0; 8]);
        assert!(encoded.noesis_observations[..8]
            .iter()
            .any(|value| *value != 0.0));
        assert_eq!(encoded.noesis_observations[8..], [0.0; 8]);
    }

    #[test]
    fn registry_selects_distinct_artifacts_for_role_specific_widths() {
        let registry = EncoderRegistry::default();
        registry
            .register(Arc::new(WidthEncoder {
                width: 3,
                name: "source-code-3".into(),
            }))
            .unwrap();
        registry
            .register(Arc::new(WidthEncoder {
                width: 5,
                name: "source-code-5".into(),
            }))
            .unwrap();
        let source = input("src", Modality::SourceCode, Target::Praxis, b"fn main() {}");
        let width_three = registry
            .encode_batch(std::slice::from_ref(&source), 3, ExecutionDevice::Cpu)
            .unwrap();
        let width_five = registry
            .encode_batch(std::slice::from_ref(&source), 5, ExecutionDevice::Cpu)
            .unwrap();
        assert_eq!(width_three[0].encoder_id, "source-code-3");
        assert_eq!(width_five[0].encoder_id, "source-code-5");
        assert_eq!(width_three[0].representation.len(), 3);
        assert_eq!(width_five[0].representation.len(), 5);
    }

    #[test]
    fn rejects_digest_drift_oversized_inputs_and_unsupported_device() {
        let mut malformed = input("binary", Modality::Binary, Target::Praxis, &[1, 2, 3]);
        malformed.payload_sha256 = "0".repeat(64);
        assert!(malformed.validate().is_err());
        assert!(NativeInput::new(
            "too-large".into(),
            Modality::Binary,
            Target::Praxis,
            Provenance {
                source: "user".into(),
                source_id: None,
                tool_call_id: None,
                media_type: None,
            },
            vec![0; MAX_NATIVE_INPUT_BYTES + 1],
        )
        .is_err());
        let registry = EncoderRegistry::with_structural_fallbacks();
        let value = input(
            "tool",
            Modality::StructuredToolResult,
            Target::Praxis,
            b"ok",
        );
        assert!(registry
            .encode_batch(&[value], 8, ExecutionDevice::Cuda(0))
            .is_err());
    }

    #[test]
    fn every_declared_modality_routes_into_heterogeneous_native_role_inputs() {
        let registry = EncoderRegistry::with_structural_fallbacks();
        let entity_ids = vec!["syntax".to_owned(), "compiler".to_owned()];
        let modalities = [
            Modality::SourceCode,
            Modality::Tokens,
            Modality::Ast,
            Modality::IntermediateRepresentation,
            Modality::Graph,
            Modality::StructuredToolResult,
            Modality::CompilerDiagnostics,
            Modality::Patch,
            Modality::Binary,
        ];
        let inputs = modalities
            .into_iter()
            .enumerate()
            .map(|(index, modality)| {
                let target = match index {
                    0 => Target::Praxis,
                    1..=4 => Target::Noesis {
                        entity_id: "syntax".into(),
                    },
                    _ => Target::Noesis {
                        entity_id: "compiler".into(),
                    },
                };
                input(
                    &format!("input-{index}"),
                    modality,
                    target,
                    &[index as u8, 0, 255],
                )
            })
            .collect::<Vec<_>>();
        let encoded = registry
            .encode_session_inputs(&inputs, &entity_ids, 16, 24, ExecutionDevice::Cpu)
            .unwrap();
        assert_eq!(encoded.praxis_observation.len(), 16);
        assert_eq!(encoded.noesis_observations.len(), 48);
        assert_eq!(encoded.receipts.len(), 9);
        assert_eq!(encoded.encoded_inputs[8].original.payload, [8, 0, 255]);
        assert!(encoded
            .receipts
            .iter()
            .all(|receipt| !receipt.encoder_has_learned_parameters));
        assert!(encoded
            .receipts
            .iter()
            .all(|receipt| receipt.representation_sha256.len() == 64));
    }
}
