//! Native, provider-independent Jev cognitive models.
//!
//! This first executable model family uses learned dense representations over
//! typed task-state features. It is intentionally small and task-structured; it
//! does not claim general natural-language reasoning.
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{fs, path::Path, time::Instant};

pub const FEATURE_COUNT: usize = 8;
const HIDDEN_COUNT: usize = 16;
const MAX_COGNITIVE_MEMORY: usize = 2048;
const ARTIFACT_LIMIT: u64 = 1_000_000;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    #[serde(alias = "jev_plus")]
    Praxis,
    #[serde(alias = "jev_r")]
    Noesis,
}

impl Role {
    pub fn canonical_name(self) -> &'static str {
        match self {
            Self::Praxis => "praxis",
            Self::Noesis => "noesis",
        }
    }

    fn outputs(self) -> usize {
        match self {
            Self::Praxis => 6,
            Self::Noesis => 6,
        }
    }

    pub fn label(self, index: usize) -> Option<&'static str> {
        match self {
            Self::Praxis => [
                "route",
                "schedule",
                "evaluate",
                "escalate",
                "resolve_dependency",
                "discover_capability",
            ]
            .get(index)
            .copied(),
            Self::Noesis => [
                "decompose",
                "solve",
                "explore",
                "critique",
                "verify",
                "revise",
            ]
            .get(index)
            .copied(),
        }
    }
}

/// Canonical structured representation supplied to Jev models, not natural-language text.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CognitiveState {
    pub features: [f32; FEATURE_COUNT],
    /// Persistent typed working memory returned by a previous model step.
    #[serde(default)]
    pub memory: Vec<f32>,
    #[serde(default)]
    pub evidence_ids: Vec<String>,
    pub remaining_steps: u16,
}

impl CognitiveState {
    pub fn validate(&self) -> Result<()> {
        if self
            .features
            .iter()
            .any(|value| !value.is_finite() || value.abs() > 16.0)
            || self.memory.len() > MAX_COGNITIVE_MEMORY
            || self
                .memory
                .iter()
                .any(|value| !value.is_finite() || value.abs() > 1.0)
            || self.evidence_ids.len() > 64
            || self
                .evidence_ids
                .iter()
                .any(|id| id.is_empty() || id.len() > 128)
            || self.remaining_steps > 4096
        {
            bail!("Invalid or out-of-bounds cognitive state")
        }
        Ok(())
    }
}

/// Independently trained native cognitive model with learned recurrent state.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JevModel {
    format_version: u16,
    pub role: Role,
    pub model_id: String,
    pub training_steps: u64,
    input_hidden: Vec<Vec<f32>>,
    memory_hidden: Vec<Vec<f32>>,
    hidden_bias: Vec<f32>,
    hidden_output: Vec<Vec<f32>>,
    peer_output: Vec<Vec<f32>>,
    output_bias: Vec<f32>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrainExample {
    pub features: [f32; FEATURE_COUNT],
    #[serde(default)]
    pub memory: Vec<f32>,
    pub target: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Decision {
    pub role: Role,
    pub action: String,
    pub action_index: usize,
    pub confidence: f32,
    /// A learned hidden representation, shared with peer Jev models as evidence.
    pub latent: Vec<f32>,
    /// Updated working memory for the next native cognitive step.
    pub updated_memory: Vec<f32>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CognitiveMessage {
    pub sender: Role,
    pub receiver: Role,
    pub action: String,
    pub latent: Vec<f32>,
    pub evidence_ids: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CollectiveResult {
    pub decisions: Vec<Decision>,
    pub messages: Vec<CognitiveMessage>,
    pub wall_micros: u128,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ArtifactEnvelope {
    checksum_sha256: String,
    model: Box<serde_json::value::RawValue>,
}

#[derive(Serialize)]
struct ArtifactEnvelopeOutput<'a> {
    checksum_sha256: String,
    model: &'a JevModel,
}

impl JevModel {
    /// Schema version of the serialized native Jev artifact.
    pub fn format_version(&self) -> u16 {
        self.format_version
    }

    /// Number of scalar trainable parameters in this serialized model.
    pub fn parameter_count(&self) -> usize {
        self.input_hidden.iter().map(Vec::len).sum::<usize>()
            + self.memory_hidden.iter().map(Vec::len).sum::<usize>()
            + self.hidden_bias.len()
            + self.hidden_output.iter().map(Vec::len).sum::<usize>()
            + self.peer_output.iter().map(Vec::len).sum::<usize>()
            + self.output_bias.len()
    }

    pub fn initialize(role: Role, model_id: impl Into<String>, seed: u64) -> Result<Self> {
        let model_id = model_id.into();
        if model_id.is_empty() || model_id.len() > 128 {
            bail!("Invalid Jev model identity")
        }
        if !model_id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"._-".contains(&byte))
        {
            bail!("Invalid Jev model identity")
        }
        let mut rng = seed.max(1);
        let mut random = || {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = ((rng >> 40) as f32) / ((1u32 << 24) as f32);
            (unit * 2.0 - 1.0) * 0.4
        };
        Ok(Self {
            format_version: 1,
            role,
            model_id,
            training_steps: 0,
            input_hidden: (0..HIDDEN_COUNT)
                .map(|_| (0..FEATURE_COUNT).map(|_| random()).collect())
                .collect(),
            memory_hidden: (0..HIDDEN_COUNT)
                .map(|_| (0..HIDDEN_COUNT).map(|_| random() * 0.2).collect())
                .collect(),
            hidden_bias: vec![0.0; HIDDEN_COUNT],
            hidden_output: (0..role.outputs())
                .map(|_| (0..HIDDEN_COUNT).map(|_| random()).collect())
                .collect(),
            peer_output: vec![vec![0.0; HIDDEN_COUNT]; role.outputs()],
            output_bias: vec![0.0; role.outputs()],
        })
    }

    pub fn train(
        &mut self,
        examples: &[TrainExample],
        epochs: usize,
        learning_rate: f32,
    ) -> Result<()> {
        if examples.is_empty()
            || examples.len() > 10_000
            || !(1..=1_000).contains(&epochs)
            || examples.len().saturating_mul(epochs) > 1_000_000
            || !learning_rate.is_finite()
            || !(0.00001..=1.0).contains(&learning_rate)
        {
            bail!("Invalid Jev training bounds")
        }
        for example in examples {
            validate_features(&example.features)?;
            if example.memory.len() > HIDDEN_COUNT
                || example
                    .memory
                    .iter()
                    .any(|value| !value.is_finite() || value.abs() > 1.0)
            {
                bail!("Training memory is outside the native Jev bounds")
            }
            if example.target >= self.role.outputs() {
                bail!("Training target is outside this role's action space")
            }
        }
        for _ in 0..epochs {
            for example in examples {
                self.train_one(example, learning_rate);
                self.training_steps = self.training_steps.saturating_add(1);
            }
        }
        self.validate_weights()
    }

    fn train_one(&mut self, example: &TrainExample, learning_rate: f32) {
        let memory = padded_memory(&example.memory);
        let hidden = self.encode(&example.features, &memory);
        // The model learns a recurrent self-state path using the same typed
        // latent channel that is used for inter-model communication at runtime.
        let logits = self.logits(&hidden, Some(&hidden));
        let probs = softmax(&logits);
        let mut output_delta = probs;
        output_delta[example.target] -= 1.0;
        let old_output = self.hidden_output.clone();
        let old_peer = self.peer_output.clone();
        for (output, error) in output_delta.iter().copied().enumerate() {
            for (index, activation) in hidden.iter().copied().enumerate() {
                self.hidden_output[output][index] -= learning_rate * error * activation;
                self.peer_output[output][index] -= learning_rate * error * activation;
            }
            self.output_bias[output] -= learning_rate * error;
        }
        for (index, activation) in hidden.iter().copied().enumerate() {
            let mut delta = 0.0;
            for output in 0..self.role.outputs() {
                delta +=
                    output_delta[output] * (old_output[output][index] + old_peer[output][index]);
            }
            delta *= 1.0 - activation * activation;
            for (weight, feature) in self.input_hidden[index].iter_mut().zip(example.features) {
                *weight -= learning_rate * delta * feature;
            }
            for (weight, memory_value) in self.memory_hidden[index].iter_mut().zip(memory) {
                *weight -= learning_rate * delta * memory_value;
            }
            self.hidden_bias[index] -= learning_rate * delta;
        }
    }

    fn encode(&self, features: &[f32; FEATURE_COUNT], memory: &[f32; HIDDEN_COUNT]) -> Vec<f32> {
        self.input_hidden
            .iter()
            .zip(&self.memory_hidden)
            .zip(&self.hidden_bias)
            .map(|((weights, memory_weights), bias)| {
                (weights
                    .iter()
                    .zip(features)
                    .map(|(weight, value)| weight * value)
                    .sum::<f32>()
                    + memory_weights
                        .iter()
                        .zip(memory)
                        .map(|(weight, value)| weight * value)
                        .sum::<f32>()
                    + bias)
                    .tanh()
            })
            .collect()
    }

    fn logits(&self, hidden: &[f32], peer: Option<&[f32]>) -> Vec<f32> {
        self.hidden_output
            .iter()
            .zip(&self.peer_output)
            .zip(&self.output_bias)
            .map(|((weights, peer_weights), bias)| {
                let own = weights
                    .iter()
                    .zip(hidden)
                    .map(|(weight, value)| weight * value)
                    .sum::<f32>();
                let communicated = peer.map_or(0.0, |peer| {
                    peer_weights
                        .iter()
                        .zip(peer)
                        .map(|(weight, value)| weight * value)
                        .sum::<f32>()
                });
                own + communicated + bias
            })
            .collect()
    }

    pub fn infer(&self, state: &CognitiveState) -> Result<Decision> {
        self.infer_with_peer(state, None)
    }

    pub fn infer_with_peer(
        &self,
        state: &CognitiveState,
        peer_latent: Option<&[f32]>,
    ) -> Result<Decision> {
        state.validate()?;
        self.validate_weights()?;
        if state.memory.len() > HIDDEN_COUNT {
            bail!("Legacy JSON Jev model memory exceeds its fixed hidden width")
        }
        if peer_latent.is_some_and(|latent| {
            latent.len() != HIDDEN_COUNT
                || latent
                    .iter()
                    .any(|value| !value.is_finite() || value.abs() > 1.0)
        }) {
            bail!("Peer cognitive message has an invalid latent representation")
        }
        let memory = padded_memory(&state.memory);
        let latent = self.encode(&state.features, &memory);
        let probabilities = softmax(&self.logits(&latent, peer_latent.or(Some(&latent))));
        let (action_index, confidence) = probabilities
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(index, value)| (index, *value))
            .context("Jev model has no actions")?;
        let action = self
            .role
            .label(action_index)
            .context("Jev action label is missing")?
            .to_owned();
        Ok(Decision {
            role: self.role,
            action,
            action_index,
            confidence,
            updated_memory: latent.clone(),
            latent,
        })
    }

    fn validate_weights(&self) -> Result<()> {
        if self.format_version != 1
            || self.model_id.is_empty()
            || self.model_id.len() > 128
            || !self
                .model_id
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || b"._-".contains(&byte))
            || self.input_hidden.len() != HIDDEN_COUNT
            || self.memory_hidden.len() != HIDDEN_COUNT
            || self.hidden_bias.len() != HIDDEN_COUNT
            || self.hidden_output.len() != self.role.outputs()
            || self.peer_output.len() != self.role.outputs()
            || self.output_bias.len() != self.role.outputs()
            || self
                .input_hidden
                .iter()
                .any(|row| row.len() != FEATURE_COUNT)
            || self
                .memory_hidden
                .iter()
                .any(|row| row.len() != HIDDEN_COUNT)
            || self
                .hidden_output
                .iter()
                .any(|row| row.len() != HIDDEN_COUNT)
            || self.peer_output.iter().any(|row| row.len() != HIDDEN_COUNT)
            || self
                .input_hidden
                .iter()
                .flatten()
                .chain(self.memory_hidden.iter().flatten())
                .chain(&self.hidden_bias)
                .chain(self.hidden_output.iter().flatten())
                .chain(self.peer_output.iter().flatten())
                .chain(&self.output_bias)
                .any(|weight| !weight.is_finite() || weight.abs() > 100.0)
        {
            bail!("Jev model architecture or parameter validation failed")
        }
        Ok(())
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        self.validate_weights()?;
        let body = serde_json::to_vec(self)?;
        if body.len() as u64 > ARTIFACT_LIMIT {
            bail!("Jev artifact exceeds size limit")
        }
        let checksum_sha256 = format!("{:x}", Sha256::digest(&body));
        let output = serde_json::to_vec(&ArtifactEnvelopeOutput {
            checksum_sha256,
            model: self,
        })?;
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let temp = path.with_extension(format!("jev-{}.tmp", std::process::id()));
        use std::{fs::OpenOptions, io::Write, os::unix::fs::OpenOptionsExt};
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&temp)
            .with_context(|| format!("create private Jev artifact {}", temp.display()))?;
        let result = (|| -> Result<()> {
            file.write_all(&output)?;
            file.sync_all()?;
            // A published candidate is immutable; never silently replace a
            // previously trained version with the same destination.
            fs::hard_link(&temp, path)?;
            fs::remove_file(&temp)?;
            Ok(())
        })();
        if result.is_err() {
            let _ = fs::remove_file(&temp);
        }
        result
    }

    pub fn load(path: &Path, expected_role: Role) -> Result<Self> {
        let raw = crate::security::read_regular_bytes(path, ARTIFACT_LIMIT as usize)?;
        Self::load_bytes(&raw, expected_role)
    }

    /// Validate and load an already bounded artifact snapshot. This lets a
    /// caller hash and execute the exact same immutable bytes without a
    /// pathname replacement race between separate reads.
    pub fn load_bytes(raw: &[u8], expected_role: Role) -> Result<Self> {
        if raw.len() as u64 > ARTIFACT_LIMIT {
            bail!("Jev artifact exceeds size limit")
        }
        let envelope: ArtifactEnvelope = serde_json::from_slice(raw)?;
        if envelope.checksum_sha256 != format!("{:x}", Sha256::digest(envelope.model.get())) {
            bail!("Jev artifact checksum mismatch")
        }
        let model: JevModel = serde_json::from_str(envelope.model.get())?;
        if model.role != expected_role {
            bail!("Jev artifact role differs from requested role")
        }
        model.validate_weights()?;
        Ok(model)
    }
}

fn validate_features(features: &[f32; FEATURE_COUNT]) -> Result<()> {
    if features
        .iter()
        .any(|value| !value.is_finite() || value.abs() > 16.0)
    {
        bail!("Invalid Jev feature vector")
    }
    Ok(())
}

fn padded_memory(memory: &[f32]) -> [f32; HIDDEN_COUNT] {
    let mut padded = [0.0; HIDDEN_COUNT];
    padded[..memory.len()].copy_from_slice(memory);
    padded
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exp: Vec<f32> = logits.iter().map(|value| (value - max).exp()).collect();
    let sum = exp.iter().sum::<f32>().max(f32::MIN_POSITIVE);
    exp.into_iter().map(|value| value / sum).collect()
}

/// Train tiny, deterministic examples for smoke testing and repeatable local measurements.
/// These examples are a mechanism test, not a general reasoning benchmark.
pub fn smoke_training_set(_role: Role) -> Vec<TrainExample> {
    (0..6)
        .map(|target| {
            let mut features = [0.0; FEATURE_COUNT];
            features[target] = 1.0;
            features[6] = target as f32 / 5.0;
            features[7] = 1.0 - features[6];
            let mut memory = vec![0.0; HIDDEN_COUNT];
            memory[(target + 1) % HIDDEN_COUNT] = 0.25;
            TrainExample {
                features,
                memory,
                target,
            }
        })
        .collect()
}

/// Run independent Praxis and Noesis models concurrently, then exchange typed latent messages.
pub async fn run_collective(
    praxis: JevModel,
    noesis: JevModel,
    state: CognitiveState,
) -> Result<CollectiveResult> {
    if praxis.role != Role::Praxis || noesis.role != Role::Noesis {
        bail!("Collective requires independently trained Praxis and Noesis models")
    }
    state.validate()?;
    if state.remaining_steps < 2 {
        bail!("Cognitive execution budget cannot admit both collective phases")
    }
    let started = Instant::now();
    let praxis_first_model = praxis.clone();
    let noesis_first_model = noesis.clone();
    let praxis_state = state.clone();
    let noesis_state = state.clone();
    let (praxis_first, noesis_first) = tokio::join!(
        tokio::task::spawn_blocking(move || praxis_first_model.infer(&praxis_state)),
        tokio::task::spawn_blocking(move || noesis_first_model.infer(&noesis_state)),
    );
    let praxis_first = praxis_first.context("Praxis worker panicked")??;
    let noesis_first = noesis_first.context("Noesis worker panicked")??;
    let messages = vec![
        CognitiveMessage {
            sender: Role::Praxis,
            receiver: Role::Noesis,
            action: praxis_first.action.clone(),
            latent: praxis_first.latent.clone(),
            evidence_ids: state.evidence_ids.clone(),
        },
        CognitiveMessage {
            sender: Role::Noesis,
            receiver: Role::Praxis,
            action: noesis_first.action.clone(),
            latent: noesis_first.latent.clone(),
            evidence_ids: state.evidence_ids.clone(),
        },
    ];
    let praxis_model = praxis.clone();
    let noesis_model = noesis.clone();
    let mut praxis_state = state.clone();
    praxis_state.memory = praxis_first.updated_memory.clone();
    praxis_state.remaining_steps -= 1;
    let mut noesis_state = state.clone();
    noesis_state.memory = noesis_first.updated_memory.clone();
    noesis_state.remaining_steps -= 1;
    let praxis_peer = messages[1].latent.clone();
    let noesis_peer = messages[0].latent.clone();
    let (praxis_result, noesis_result) = tokio::join!(
        tokio::task::spawn_blocking(move || {
            praxis_model.infer_with_peer(&praxis_state, Some(&praxis_peer))
        }),
        tokio::task::spawn_blocking(move || {
            noesis_model.infer_with_peer(&noesis_state, Some(&noesis_peer))
        }),
    );
    let praxis_result = praxis_result.context("Praxis peer-update worker panicked")??;
    let noesis_result = noesis_result.context("Noesis peer-update worker panicked")??;
    Ok(CollectiveResult {
        decisions: vec![praxis_result, noesis_result],
        messages,
        wall_micros: started.elapsed().as_micros(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn historical_role_values_deserialize_to_canonical_roles() {
        assert_eq!(
            serde_json::from_str::<Role>("\"jev_plus\"").unwrap(),
            Role::Praxis
        );
        assert_eq!(
            serde_json::from_str::<Role>("\"jev_r\"").unwrap(),
            Role::Noesis
        );
        assert_eq!(serde_json::to_string(&Role::Praxis).unwrap(), "\"praxis\"");
        assert_eq!(serde_json::to_string(&Role::Noesis).unwrap(), "\"noesis\"");
    }

    fn state(target: usize) -> CognitiveState {
        let mut features = [0.0; FEATURE_COUNT];
        features[target] = 1.0;
        features[6] = target as f32 / 5.0;
        features[7] = 1.0 - features[6];
        CognitiveState {
            features,
            memory: vec![],
            evidence_ids: vec![format!("e-{target}")],
            remaining_steps: 4,
        }
    }

    fn trained(role: Role) -> JevModel {
        let mut model = JevModel::initialize(role, format!("test.{role:?}"), 42).unwrap();
        model.train(&smoke_training_set(role), 300, 0.08).unwrap();
        model
    }

    #[test]
    fn each_role_learns_its_typed_action_space() {
        for role in [Role::Praxis, Role::Noesis] {
            let model = trained(role);
            for target in 0..6 {
                assert_eq!(model.infer(&state(target)).unwrap().action_index, target);
            }
            assert_eq!(model.training_steps, 1800);
        }
    }

    #[test]
    fn artifact_round_trip_is_role_pinned_and_checksum_validated() {
        let model = trained(Role::Praxis);
        let root = std::env::temp_dir().join(format!("jev-model-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&root).unwrap();
        let path = root.join("router.jev.json");
        model.save(&path).unwrap();
        let loaded = JevModel::load(&path, Role::Praxis).unwrap();
        assert_eq!(loaded.infer(&state(3)).unwrap().action, "escalate");
        assert!(
            loaded.save(&path).is_err(),
            "published model versions are immutable"
        );
        assert!(JevModel::load(&path, Role::Noesis).is_err());

        let legacy_path = root.join("legacy-noesis.jev.json");
        let mut legacy_model = serde_json::to_value(trained(Role::Noesis)).unwrap();
        legacy_model["role"] = serde_json::json!("jev_r");
        let legacy_body = serde_json::to_vec(&legacy_model).unwrap();
        let legacy_envelope = serde_json::json!({
            "checksum_sha256": format!("{:x}", Sha256::digest(&legacy_body)),
            "model": legacy_model,
        });
        fs::write(&legacy_path, serde_json::to_vec(&legacy_envelope).unwrap()).unwrap();
        assert_eq!(
            JevModel::load(&legacy_path, Role::Noesis).unwrap().role,
            Role::Noesis
        );
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn learned_working_memory_is_bounded_and_returned_for_continuation() {
        let model = trained(Role::Noesis);
        let mut current = state(4);
        let first = model.infer(&current).unwrap();
        assert_eq!(first.updated_memory.len(), HIDDEN_COUNT);
        current.memory = first.updated_memory;
        let second = model.infer(&current).unwrap();
        assert_eq!(second.action_index, 4);
        current.memory.push(2.0);
        assert!(model.infer(&current).is_err());
    }

    #[tokio::test]
    async fn collective_runs_without_provider_and_exchanges_model_latents() {
        let output = run_collective(trained(Role::Praxis), trained(Role::Noesis), state(2))
            .await
            .unwrap();
        assert_eq!(output.decisions.len(), 2);
        assert_eq!(output.messages.len(), 2);
        assert_eq!(output.messages[0].sender, Role::Praxis);
        assert_eq!(output.messages[1].receiver, Role::Praxis);
        assert_eq!(output.decisions[0].action, "evaluate");
    }

    #[tokio::test]
    async fn collective_refuses_to_exceed_its_cognitive_step_budget() {
        let mut bounded = state(1);
        bounded.remaining_steps = 1;
        assert!(
            run_collective(trained(Role::Praxis), trained(Role::Noesis), bounded)
                .await
                .is_err()
        );
    }
}
