//! Shared recurrent Jev model foundation for role-specific, independently trained models.
//!
//! The core consumes structured observation features, persistent state, and a
//! bounded peer message. Praxis and Noesis instantiate separate parameter sets
//! and attach different cognitive heads. The model never handles permissions.

use anyhow::{ensure, Result};
use burn::{
    module::Module,
    nn::{Linear, LinearConfig},
    store::ModuleRecord,
    tensor::{activation, Bytes, Device, Tensor, TensorData},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub mod graph_path_schema;
pub mod joint_developer;
pub mod modality_encoder;
pub mod modular_noesis;
pub mod native_decoder;
pub mod praxis_graph_dispatch_schema;
pub mod praxis_schema;
pub mod praxis_task_schema;
pub mod praxis_training_checkpoint;
pub mod training_checkpoint;
pub mod training_control;
pub mod waypoint6x6_schema;

/// Backend selected for native tensor artifacts.
pub use burn::tensor::Device as RuntimeDevice;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CognitiveRole {
    Praxis,
    Noesis,
}

impl CognitiveRole {
    pub fn canonical_name(self) -> &'static str {
        match self {
            Self::Praxis => "praxis",
            Self::Noesis => "noesis",
        }
    }
}

/// Shared state-transition mechanism. Each model instance owns its own weights.
#[derive(Module, Debug)]
pub struct Arche {
    observation: Linear,
    transition: Linear,
    communication: Linear,
    observation_width: usize,
    hidden_width: usize,
    message_width: usize,
}

impl Arche {
    pub fn new(
        observation_width: usize,
        hidden_width: usize,
        message_width: usize,
        device: &Device,
    ) -> Result<Self> {
        ensure!(
            observation_width > 0 && hidden_width > 0 && message_width > 0,
            "Arche widths must be positive"
        );
        Ok(Self {
            observation: LinearConfig::new(observation_width, hidden_width).init(device),
            transition: LinearConfig::new(hidden_width * 2 + message_width, hidden_width * 2)
                .init(device),
            communication: LinearConfig::new(hidden_width, message_width).init(device),
            observation_width,
            hidden_width,
            message_width,
        })
    }

    pub fn initial_state(&self, batch: usize, device: &Device) -> Result<Tensor<2>> {
        ensure!(batch > 0, "Jev state batch must be nonempty");
        Ok(Tensor::zeros([batch, self.hidden_width], device))
    }

    /// One bounded recurrent update. Caller owns the carried latent state.
    pub fn step(
        &self,
        observation: Tensor<2>,
        state: Tensor<2>,
        peer_message: Tensor<2>,
    ) -> Result<Tensor<2>> {
        let batch = state.shape()[0];
        ensure!(batch > 0, "Jev state batch must be nonempty");
        ensure!(
            observation.shape()[0] == batch && observation.shape()[1] == self.observation_width,
            "Jev observation shape does not match model contract"
        );
        ensure!(
            state.shape()[1] == self.hidden_width,
            "Jev latent state shape does not match model contract"
        );
        ensure!(
            peer_message.shape()[0] == batch && peer_message.shape()[1] == self.message_width,
            "Jev peer message shape does not match model contract"
        );
        let observed = self.observation.forward(observation).tanh();
        let joined = Tensor::cat(vec![observed, state.clone(), peer_message], 1);
        let gates = self.transition.forward(joined);
        let gate = activation::sigmoid(gates.clone().slice([0..batch, 0..self.hidden_width]));
        let candidate = gates
            .slice([0..batch, self.hidden_width..self.hidden_width * 2])
            .tanh();
        Ok(gate.clone() * state + (gate.ones_like() - gate) * candidate)
    }

    pub fn communicate(&self, state: Tensor<2>) -> Result<Tensor<2>> {
        ensure!(
            state.shape()[1] == self.hidden_width,
            "Jev communication state shape does not match model contract"
        );
        Ok(self.communication.forward(state).tanh())
    }

    pub fn parameter_count(&self) -> usize {
        self.observation.num_params()
            + self.transition.num_params()
            + self.communication.num_params()
    }

    pub fn recurrent_parameter_count(&self) -> usize {
        self.observation.num_params() + self.transition.num_params()
    }

    pub fn communication_parameter_count(&self) -> usize {
        self.communication.num_params()
    }

    pub fn hidden_width(&self) -> usize {
        self.hidden_width
    }

    pub fn observation_width(&self) -> usize {
        self.observation_width
    }

    pub fn message_width(&self) -> usize {
        self.message_width
    }
}

/// TRM-like recursive inference state: a latent computation state `z` and a
/// separately evolving structured candidate `y`. `y` is a task representation,
/// not natural-language tokens. Recursion is always bounded by the caller.
#[derive(Clone, Debug)]
pub struct RecursiveArcheState {
    pub latent_z: Tensor<2>,
    pub candidate_y: Tensor<2>,
}

pub struct RecursiveArcheOutput {
    pub state: RecursiveArcheState,
    pub halt_probability: Tensor<2>,
    pub iterations: usize,
}

#[derive(Module, Debug)]
pub struct RecursiveArche {
    pub core: Arche,
    candidate_update: Linear,
    halt_head: Linear,
}

impl RecursiveArche {
    pub fn new(
        observation_width: usize,
        hidden_width: usize,
        message_width: usize,
        device: &Device,
    ) -> Result<Self> {
        ensure!(
            hidden_width > 0,
            "recursive Jev hidden width must be positive"
        );
        Ok(Self {
            core: Arche::new(observation_width, hidden_width, message_width, device)?,
            candidate_update: LinearConfig::new(observation_width + hidden_width * 2, hidden_width)
                .init(device),
            halt_head: LinearConfig::new(hidden_width * 2, 1).init(device),
        })
    }

    pub fn initial_state(&self, batch: usize, device: &Device) -> Result<RecursiveArcheState> {
        ensure!(batch > 0, "recursive Jev state batch must be nonempty");
        Ok(RecursiveArcheState {
            latent_z: self.core.initial_state(batch, device)?,
            candidate_y: Tensor::zeros([batch, self.core.hidden_width], device),
        })
    }

    pub fn recursive_step(
        &self,
        observation: Tensor<2>,
        state: RecursiveArcheState,
        peer_message: Tensor<2>,
    ) -> Result<(RecursiveArcheState, Tensor<2>)> {
        let latent_z = self
            .core
            .step(observation.clone(), state.latent_z, peer_message)?;
        let candidate_input =
            Tensor::cat(vec![observation, latent_z.clone(), state.candidate_y], 1);
        let candidate_y = self.candidate_update.forward(candidate_input).tanh();
        let halt_input = Tensor::cat(vec![latent_z.clone(), candidate_y.clone()], 1);
        let halt_probability = activation::sigmoid(self.halt_head.forward(halt_input));
        Ok((
            RecursiveArcheState {
                latent_z,
                candidate_y,
            },
            halt_probability,
        ))
    }

    /// Runs recursive refinement until all batch items pass the learned stop
    /// threshold or the hard maximum is reached.
    pub fn infer_bounded(
        &self,
        observation: Tensor<2>,
        mut state: RecursiveArcheState,
        peer_message: Tensor<2>,
        max_iterations: usize,
        halt_threshold: f32,
    ) -> Result<RecursiveArcheOutput> {
        ensure!(
            (1..=256).contains(&max_iterations),
            "recursive inference cap must be in 1..=256"
        );
        ensure!(
            halt_threshold.is_finite() && (0.0..=1.0).contains(&halt_threshold),
            "recursive halt threshold must be finite and in [0,1]"
        );
        let mut last_halt = Tensor::zeros([observation.shape()[0], 1], &observation.device());
        for iteration in 1..=max_iterations {
            let (next_state, halt_probability) =
                self.recursive_step(observation.clone(), state, peer_message.clone())?;
            let halt = halt_probability.clone().into_data().try_to_vec::<f32>()?;
            state = next_state;
            last_halt = halt_probability;
            if halt
                .iter()
                .all(|probability| *probability >= halt_threshold)
            {
                return Ok(RecursiveArcheOutput {
                    state,
                    halt_probability: last_halt,
                    iterations: iteration,
                });
            }
        }
        Ok(RecursiveArcheOutput {
            state,
            halt_probability: last_halt,
            iterations: max_iterations,
        })
    }

    pub fn parameter_count(&self) -> usize {
        self.core.parameter_count()
            + self.candidate_update.num_params()
            + self.halt_head.num_params()
    }
}

/// HRM-like two-timescale model with separate fast and slow carry states. A
/// caller chooses `fast_updates_per_cycle`; each outer cycle updates the slow
/// workspace once and evaluates a learned stop head. Hard cycle bounds stay
/// outside the model.
#[derive(Clone, Debug)]
pub struct HierarchicalArcheState {
    pub fast: Tensor<2>,
    pub slow: Tensor<2>,
}

pub struct HierarchicalArcheOutput {
    pub state: HierarchicalArcheState,
    pub halt_probability: Tensor<2>,
    pub cycles: usize,
}

#[derive(Module, Debug)]
pub struct HierarchicalArche {
    fast: Arche,
    slow: Arche,
    halt_head: Linear,
    hidden_width: usize,
}

impl HierarchicalArche {
    pub fn new(
        observation_width: usize,
        hidden_width: usize,
        message_width: usize,
        device: &Device,
    ) -> Result<Self> {
        ensure!(
            hidden_width > 0,
            "fast/slow Jev hidden width must be positive"
        );
        Ok(Self {
            fast: Arche::new(observation_width, hidden_width, message_width, device)?,
            slow: Arche::new(hidden_width, hidden_width, hidden_width, device)?,
            halt_head: LinearConfig::new(hidden_width, 1).init(device),
            hidden_width,
        })
    }

    pub fn initial_state(&self, batch: usize, device: &Device) -> Result<HierarchicalArcheState> {
        ensure!(batch > 0, "fast/slow Jev state batch must be nonempty");
        Ok(HierarchicalArcheState {
            fast: self.fast.initial_state(batch, device)?,
            slow: self.slow.initial_state(batch, device)?,
        })
    }

    pub fn cycle(
        &self,
        observation: Tensor<2>,
        mut state: HierarchicalArcheState,
        peer_message: Tensor<2>,
        fast_updates_per_cycle: usize,
    ) -> Result<(HierarchicalArcheState, Tensor<2>)> {
        ensure!(
            (1..=256).contains(&fast_updates_per_cycle),
            "fast updates per slow cycle must be in 1..=256"
        );
        for _ in 0..fast_updates_per_cycle {
            state.fast = self
                .fast
                .step(observation.clone(), state.fast, peer_message.clone())?;
        }
        state.slow = self
            .slow
            .step(state.fast.clone(), state.slow, state.fast.clone())?;
        let halt_probability = activation::sigmoid(self.halt_head.forward(state.slow.clone()));
        Ok((state, halt_probability))
    }

    pub fn infer_bounded(
        &self,
        observation: Tensor<2>,
        mut state: HierarchicalArcheState,
        peer_message: Tensor<2>,
        fast_updates_per_cycle: usize,
        max_cycles: usize,
        halt_threshold: f32,
    ) -> Result<HierarchicalArcheOutput> {
        ensure!(
            (1..=256).contains(&max_cycles),
            "fast/slow cycle cap must be in 1..=256"
        );
        ensure!(
            halt_threshold.is_finite() && (0.0..=1.0).contains(&halt_threshold),
            "fast/slow halt threshold must be finite and in [0,1]"
        );
        let mut last_halt = Tensor::zeros([observation.shape()[0], 1], &observation.device());
        for cycle in 1..=max_cycles {
            let (next_state, halt_probability) = self.cycle(
                observation.clone(),
                state,
                peer_message.clone(),
                fast_updates_per_cycle,
            )?;
            let halt = halt_probability.clone().into_data().try_to_vec::<f32>()?;
            state = next_state;
            last_halt = halt_probability;
            if halt
                .iter()
                .all(|probability| *probability >= halt_threshold)
            {
                return Ok(HierarchicalArcheOutput {
                    state,
                    halt_probability: last_halt,
                    cycles: cycle,
                });
            }
        }
        Ok(HierarchicalArcheOutput {
            state,
            halt_probability: last_halt,
            cycles: max_cycles,
        })
    }

    pub fn parameter_count(&self) -> usize {
        self.fast.parameter_count() + self.slow.parameter_count() + self.halt_head.num_params()
    }

    pub fn hidden_width(&self) -> usize {
        self.hidden_width
    }
}

/// Compatibility alias for checkpoints and callers created before the
/// architecture was canonically named Arche. The alias is the same Rust type;
/// it does not alter parameter names, tensor shapes, or serialized records.
pub type JevCore = Arche;

/// Compatibility alias for the previous recursive model name.
pub type RecursiveJevCore = RecursiveArche;

/// Compatibility alias for the previous recursive state name.
pub type RecursiveState = RecursiveArcheState;

/// Compatibility alias for the previous recursive output name.
pub type RecursiveOutput = RecursiveArcheOutput;

/// Compatibility alias for the previous fast/slow model name.
pub type FastSlowJevCore = HierarchicalArche;

/// Compatibility alias for the previous fast/slow state name.
pub type FastSlowState = HierarchicalArcheState;

/// Compatibility alias for the previous fast/slow output name.
pub type FastSlowOutput = HierarchicalArcheOutput;

#[derive(Module, Debug)]
pub struct NoesisModel {
    pub core: Arche,
    pointer_query: Linear,
    pointer_key: Linear,
    relational_update: Linear,
    reachability_head: Linear,
    criticism_head: Linear,
    planning_head: Linear,
}

pub struct NoesisOutput {
    pub latent: Tensor<2>,
    /// Pairwise categorical pointer logits `[parent_or_query_node, candidate_node]`.
    pub pointer_logits: Tensor<2>,
    /// One binary logit per candidate/node.
    pub reachability_logits: Tensor<2>,
    /// One error-detection logit per candidate/node.
    pub criticism_logits: Tensor<2>,
    /// Task-priority proposal score, useful for routing and bounded planning.
    pub planning_logits: Tensor<2>,
}

impl NoesisModel {
    pub fn new(
        observation_width: usize,
        hidden_width: usize,
        message_width: usize,
        device: &Device,
    ) -> Result<Self> {
        Ok(Self {
            core: Arche::new(observation_width, hidden_width, message_width, device)?,
            pointer_query: LinearConfig::new(hidden_width, hidden_width).init(device),
            pointer_key: LinearConfig::new(hidden_width, hidden_width).init(device),
            relational_update: LinearConfig::new(hidden_width * 2, hidden_width).init(device),
            reachability_head: LinearConfig::new(hidden_width, 1).init(device),
            criticism_head: LinearConfig::new(hidden_width, 1).init(device),
            planning_head: LinearConfig::new(hidden_width, 1).init(device),
        })
    }

    pub fn role(&self) -> CognitiveRole {
        CognitiveRole::Noesis
    }

    pub fn forward(
        &self,
        observation: Tensor<2>,
        state: Tensor<2>,
        peer_message: Tensor<2>,
    ) -> Result<NoesisOutput> {
        let rows = observation.shape()[0];
        let device = observation.device();
        let mut self_mask = vec![0.0; rows * rows];
        for row in 0..rows {
            self_mask[row * rows + row] = 1.0;
        }
        self.forward_graph(
            observation,
            state,
            peer_message,
            Tensor::from_data(TensorData::new(self_mask, [rows, rows]), &device),
        )
    }

    /// One recurrent update followed by learned, mask-constrained relational
    /// attention over entities in the current graph batch.
    pub fn forward_graph(
        &self,
        observation: Tensor<2>,
        state: Tensor<2>,
        peer_message: Tensor<2>,
        attention_mask: Tensor<2>,
    ) -> Result<NoesisOutput> {
        let rows = observation.shape()[0];
        ensure!(
            rows > 0 && attention_mask.dims() == [rows, rows],
            "Noesis graph attention mask dimensions are invalid"
        );
        let mask_values = attention_mask.clone().into_data().try_to_vec::<f32>()?;
        ensure!(
            mask_values
                .iter()
                .all(|value| *value == 0.0 || *value == 1.0)
                && (0..rows).all(|row| mask_values[row * rows + row] == 1.0),
            "Noesis graph attention mask must be binary with self attention enabled"
        );
        let latent = self.core.step(observation, state, peer_message)?;
        let query = self.pointer_query.forward(latent.clone());
        let key = self.pointer_key.forward(latent.clone());
        let raw_logits = query.matmul(key.transpose()) / (self.core.hidden_width() as f32).sqrt();
        let pointer_logits = raw_logits + (attention_mask.ones_like() - attention_mask) * -1.0e9;
        let attention = activation::softmax(pointer_logits.clone(), 1);
        let attended = attention.matmul(latent.clone());
        let relational = activation::tanh(
            self.relational_update
                .forward(Tensor::cat(vec![latent, attended], 1)),
        );
        Ok(NoesisOutput {
            pointer_logits,
            reachability_logits: self.reachability_head.forward(relational.clone()),
            criticism_logits: self.criticism_head.forward(relational.clone()),
            planning_logits: self.planning_head.forward(relational.clone()),
            latent: relational,
        })
    }

    pub fn parameter_count(&self) -> usize {
        self.core.parameter_count()
            + self.pointer_query.num_params()
            + self.pointer_key.num_params()
            + self.relational_update.num_params()
            + self.reachability_head.num_params()
            + self.criticism_head.num_params()
            + self.planning_head.num_params()
    }
}

#[derive(Module, Debug)]
pub struct PraxisModel {
    pub core: Arche,
    action_head: Linear,
    value_head: Linear,
    action_count: usize,
}

pub struct PraxisOutput {
    pub latent: Tensor<2>,
    /// Categorical orchestration/expertise/action proposals.
    pub action_logits: Tensor<2>,
    /// Scalar state-value estimate for policy/value learning.
    pub value: Tensor<2>,
}

impl PraxisModel {
    pub fn new(
        observation_width: usize,
        hidden_width: usize,
        message_width: usize,
        action_count: usize,
        device: &Device,
    ) -> Result<Self> {
        ensure!(action_count > 1, "Praxis requires at least two actions");
        Ok(Self {
            core: Arche::new(observation_width, hidden_width, message_width, device)?,
            action_head: LinearConfig::new(hidden_width, action_count).init(device),
            value_head: LinearConfig::new(hidden_width, 1).init(device),
            action_count,
        })
    }

    pub fn role(&self) -> CognitiveRole {
        CognitiveRole::Praxis
    }

    pub fn forward(
        &self,
        observation: Tensor<2>,
        state: Tensor<2>,
        peer_message: Tensor<2>,
    ) -> Result<PraxisOutput> {
        let latent = self.core.step(observation, state, peer_message)?;
        Ok(PraxisOutput {
            action_logits: self.action_head.forward(latent.clone()),
            value: self.value_head.forward(latent.clone()),
            latent,
        })
    }

    pub fn parameter_count(&self) -> usize {
        self.core.parameter_count() + self.action_head.num_params() + self.value_head.num_params()
    }

    pub fn action_count(&self) -> usize {
        self.action_count
    }
}

pub const ARTIFACT_FORMAT_VERSION: u16 = 2;
// Keep this stable across the Rust API rename: existing v2 checkpoint manifests
// identify the same parameter layout and remain loadable without migration.
pub const ARTIFACT_ARCHITECTURE_ID: &str = "jev_shared_recurrent_graph_v2";
pub const MAX_ARTIFACT_BYTES: usize = 64 * 1024 * 1024;
pub const LEGACY_OBSERVATION_SCHEMA_ID: &str = "jev.observation.flat/v1";
pub const NOESIS_OBSERVATION_SCHEMA_V2_ID: &str = "jev.noesis.entity/v2";
pub const NOESIS_OBSERVATION_SCHEMA_V2_WIDTH: usize = 25;
const JEV_ARTIFACT_BUNDLE_MAGIC: &[u8] = b"CGFJEVB1";

fn default_observation_schema_id() -> String {
    LEGACY_OBSERVATION_SCHEMA_ID.into()
}

/// Stable field positions for the typed Noesis entity observation v2.
/// CandidateProposal is independent of GridColumn; schema tests keep the two
/// fields distinct so conditioning cannot overwrite spatial information.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(usize)]
pub enum NoesisObservationField {
    TaskRelationalLogic = 0,
    TaskConstraintColoring = 1,
    TaskPrefixArithmetic = 2,
    TaskDelayedMemory = 3,
    TaskGridAbstraction = 4,
    SourceNode = 5,
    QueryNode = 6,
    SymbolInput = 7,
    MemoryKeyBit0 = 8,
    MemoryKeyBit1 = 9,
    MemoryKeyBit2 = 10,
    MemoryKeyBit3 = 11,
    MemoryValue = 12,
    ActiveEntity = 13,
    PreviousCandidate = 14,
    VerifierFeedback = 15,
    Position = 16,
    GridColumn = 17,
    GridReflectHorizontal = 18,
    GridReflectVertical = 19,
    GridInvertSymbol = 20,
    Reserved21 = 21,
    MemoryKeyBit4 = 22,
    Reserved23 = 23,
    CandidateProposal = 24,
}

impl NoesisObservationField {
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// Typed, versioned per-entity observation used by candidate-conditioned
/// Noesis experiments. Runtime checkpoints bind this schema ID in the
/// artifact manifest.
#[derive(Clone, Debug, PartialEq)]
pub struct NoesisObservationV2 {
    values: [f32; NOESIS_OBSERVATION_SCHEMA_V2_WIDTH],
}

impl NoesisObservationV2 {
    pub fn from_slice(values: &[f32]) -> Result<Self> {
        ensure!(
            values.len() == NOESIS_OBSERVATION_SCHEMA_V2_WIDTH
                && values
                    .iter()
                    .all(|value| value.is_finite() && value.abs() <= 32.0),
            "Noesis observation v2 has an invalid width or value"
        );
        let mut typed = [0.0; NOESIS_OBSERVATION_SCHEMA_V2_WIDTH];
        typed.copy_from_slice(values);
        Ok(Self { values: typed })
    }

    pub fn set(&mut self, field: NoesisObservationField, value: f32) -> Result<()> {
        ensure!(
            value.is_finite() && value.abs() <= 32.0,
            "Invalid Noesis feature value"
        );
        self.values[field.index()] = value;
        Ok(())
    }

    pub fn get(&self, field: NoesisObservationField) -> f32 {
        self.values[field.index()]
    }

    pub fn as_slice(&self) -> &[f32] {
        &self.values
    }

    pub fn into_vec(self) -> Vec<f32> {
        self.values.into()
    }
}

pub fn cpu_device() -> Device {
    Device::flex()
}

pub fn checkpoint_bytes<M: Module>(model: &M) -> Result<Vec<u8>> {
    let bytes = model.clone().into_record().into_bytes()?;
    ensure!(
        bytes.len() <= MAX_ARTIFACT_BYTES,
        "Jev checkpoint exceeds the artifact limit"
    );
    Ok(bytes.to_vec())
}

/// Metadata stored beside the Burn checkpoint. Hashes bind the manifest to the
/// exact learned tensors; the runtime validates dimensions before loading.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArtifactManifest {
    pub format_version: u16,
    pub model_id: String,
    pub architecture_id: String,
    pub architecture_revision: String,
    pub role: CognitiveRole,
    #[serde(default = "default_observation_schema_id")]
    pub observation_schema_id: String,
    #[serde(default)]
    pub action_schema_id: Option<String>,
    pub observation_width: usize,
    pub hidden_width: usize,
    pub message_width: usize,
    pub action_count: usize,
    pub training_steps: u64,
    pub parameter_count: usize,
    pub checkpoint_sha256: String,
}

impl ArtifactManifest {
    pub fn for_noesis(
        model_id: impl Into<String>,
        model: &NoesisModel,
        training_steps: u64,
        checkpoint: &[u8],
    ) -> Self {
        Self {
            format_version: ARTIFACT_FORMAT_VERSION,
            model_id: model_id.into(),
            architecture_id: ARTIFACT_ARCHITECTURE_ID.into(),
            architecture_revision: "2".into(),
            role: CognitiveRole::Noesis,
            observation_schema_id: if model.core.observation_width()
                == NOESIS_OBSERVATION_SCHEMA_V2_WIDTH
            {
                NOESIS_OBSERVATION_SCHEMA_V2_ID.into()
            } else {
                LEGACY_OBSERVATION_SCHEMA_ID.into()
            },
            action_schema_id: None,
            observation_width: model.core.observation_width(),
            hidden_width: model.core.hidden_width(),
            message_width: model.core.message_width(),
            action_count: 0,
            training_steps,
            parameter_count: model.parameter_count(),
            checkpoint_sha256: format!("{:x}", Sha256::digest(checkpoint)),
        }
    }

    pub fn for_praxis(
        model_id: impl Into<String>,
        model: &PraxisModel,
        training_steps: u64,
        checkpoint: &[u8],
    ) -> Self {
        Self {
            format_version: ARTIFACT_FORMAT_VERSION,
            model_id: model_id.into(),
            architecture_id: ARTIFACT_ARCHITECTURE_ID.into(),
            architecture_revision: "2".into(),
            role: CognitiveRole::Praxis,
            observation_schema_id: LEGACY_OBSERVATION_SCHEMA_ID.into(),
            action_schema_id: None,
            observation_width: model.core.observation_width(),
            hidden_width: model.core.hidden_width(),
            message_width: model.core.message_width(),
            action_count: model.action_count(),
            training_steps,
            parameter_count: model.parameter_count(),
            checkpoint_sha256: format!("{:x}", Sha256::digest(checkpoint)),
        }
    }

    /// Create a manifest bound to the exact experimental two-task Praxis
    /// simulator observation and action contract.
    pub fn for_praxis_orchestration(
        model_id: impl Into<String>,
        model: &PraxisModel,
        training_steps: u64,
        checkpoint: &[u8],
    ) -> Result<Self> {
        ensure!(
            model.core.observation_width() == praxis_schema::OBSERVATION_WIDTH
                && model.action_count() == praxis_schema::ACTION_COUNT,
            "Praxis orchestration model dimensions do not match its schema"
        );
        let mut manifest = Self::for_praxis(model_id, model, training_steps, checkpoint);
        manifest.observation_schema_id = praxis_schema::OBSERVATION_SCHEMA_ID.into();
        manifest.action_schema_id = Some(praxis_schema::ACTION_SCHEMA_ID.into());
        Ok(manifest)
    }

    /// Create a manifest bound to the task-specific Maze4x4 executor dispatch
    /// contract. This schema is separate from the training simulator profile.
    pub fn for_praxis_maze_executor_dispatch(
        model_id: impl Into<String>,
        model: &PraxisModel,
        training_steps: u64,
        checkpoint: &[u8],
    ) -> Result<Self> {
        ensure!(
            model.core.observation_width() == praxis_task_schema::OBSERVATION_WIDTH
                && model.action_count() == praxis_task_schema::ACTION_COUNT,
            "Praxis maze-dispatch model dimensions do not match its schema"
        );
        let mut manifest = Self::for_praxis(model_id, model, training_steps, checkpoint);
        manifest.observation_schema_id = praxis_task_schema::OBSERVATION_SCHEMA_ID.into();
        manifest.action_schema_id = Some(praxis_task_schema::ACTION_SCHEMA_ID.into());
        Ok(manifest)
    }

    /// Create a manifest bound to the task-specific graph-path executor
    /// dispatcher. This contract is separate from the Maze4x4 dispatcher.
    pub fn for_praxis_graph_path_executor_dispatch(
        model_id: impl Into<String>,
        model: &PraxisModel,
        training_steps: u64,
        checkpoint: &[u8],
    ) -> Result<Self> {
        ensure!(
            model.core.observation_width() == praxis_graph_dispatch_schema::OBSERVATION_WIDTH
                && model.action_count() == praxis_graph_dispatch_schema::ACTION_COUNT,
            "Praxis graph-dispatch model dimensions do not match its schema"
        );
        let mut manifest = Self::for_praxis(model_id, model, training_steps, checkpoint);
        manifest.observation_schema_id = praxis_graph_dispatch_schema::OBSERVATION_SCHEMA_ID.into();
        manifest.action_schema_id = Some(praxis_graph_dispatch_schema::ACTION_SCHEMA_ID.into());
        Ok(manifest)
    }

    pub fn to_json_bytes(&self) -> Result<Vec<u8>> {
        ensure!(
            self.format_version == ARTIFACT_FORMAT_VERSION,
            "Unsupported Jev artifact version"
        );
        Ok(serde_json::to_vec(self)?)
    }

    fn validate(&self, expected_role: CognitiveRole, checkpoint: &[u8]) -> Result<()> {
        ensure!(
            (self.format_version == 1 || self.format_version == ARTIFACT_FORMAT_VERSION)
                && self.architecture_id == ARTIFACT_ARCHITECTURE_ID
                && self.architecture_revision == "2"
                && !self.model_id.is_empty()
                && self.model_id.len() <= 128
                && self
                    .model_id
                    .bytes()
                    .all(|byte| { byte.is_ascii_alphanumeric() || b"._-".contains(&byte) })
                && self.role == expected_role
                && ((self.observation_schema_id == LEGACY_OBSERVATION_SCHEMA_ID
                    && self.action_schema_id.is_none())
                    || (self.observation_schema_id == praxis_schema::OBSERVATION_SCHEMA_ID
                        && expected_role == CognitiveRole::Praxis
                        && self.observation_width == praxis_schema::OBSERVATION_WIDTH
                        && self.action_count == praxis_schema::ACTION_COUNT
                        && self.action_schema_id.as_deref()
                            == Some(praxis_schema::ACTION_SCHEMA_ID))
                    || (self.observation_schema_id == praxis_task_schema::OBSERVATION_SCHEMA_ID
                        && expected_role == CognitiveRole::Praxis
                        && self.observation_width == praxis_task_schema::OBSERVATION_WIDTH
                        && self.action_count == praxis_task_schema::ACTION_COUNT
                        && self.action_schema_id.as_deref()
                            == Some(praxis_task_schema::ACTION_SCHEMA_ID))
                    || (self.observation_schema_id
                        == praxis_graph_dispatch_schema::OBSERVATION_SCHEMA_ID
                        && expected_role == CognitiveRole::Praxis
                        && self.observation_width
                            == praxis_graph_dispatch_schema::OBSERVATION_WIDTH
                        && self.action_count == praxis_graph_dispatch_schema::ACTION_COUNT
                        && self.action_schema_id.as_deref()
                            == Some(praxis_graph_dispatch_schema::ACTION_SCHEMA_ID))
                    || (self.observation_schema_id == NOESIS_OBSERVATION_SCHEMA_V2_ID
                        && expected_role == CognitiveRole::Noesis
                        && self.observation_width == NOESIS_OBSERVATION_SCHEMA_V2_WIDTH
                        && self.action_schema_id.is_none()))
                && (1..=4096).contains(&self.observation_width)
                && (1..=2048).contains(&self.hidden_width)
                && (1..=512).contains(&self.message_width)
                && self.action_count <= 4096
                && self.training_steps > 0
                && self.parameter_count > 0
                && checkpoint.len() <= MAX_ARTIFACT_BYTES,
            "Jev checkpoint metadata is incompatible or exceeds its limits"
        );
        let actual = format!("{:x}", Sha256::digest(checkpoint));
        ensure!(
            actual == self.checkpoint_sha256,
            "Jev checkpoint digest mismatch"
        );
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CognitiveOutput {
    pub role: CognitiveRole,
    pub latent: Vec<f32>,
    pub peer_message: Vec<f32>,
    pub proposal_logits: Vec<f32>,
    pub value: Option<f32>,
    pub pointer_logits: Vec<f32>,
    pub reachability_logits: Vec<f32>,
    pub criticism_logits: Vec<f32>,
    pub planning_logits: Vec<f32>,
}

/// Caller-persisted recurrent state for a two-role cognitive session. The
/// messages are delayed by one cycle: both roles consume the peer's previous
/// message, execute independently, then exchange their newly learned messages.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PersistentCognitiveState {
    pub format_version: u16,
    pub cycle: u64,
    pub praxis_model_id: String,
    pub praxis_artifact_sha256: String,
    pub noesis_model_id: String,
    pub noesis_artifact_sha256: String,
    pub architecture_id: String,
    pub architecture_revision: String,
    pub entity_ids: Vec<String>,
    pub praxis_latent: Vec<f32>,
    pub noesis_latent: Vec<f32>,
    pub praxis_to_noesis: Vec<f32>,
    pub noesis_to_praxis: Vec<f32>,
}

impl PersistentCognitiveState {
    pub fn initialize(praxis: &LoadedJevArtifact, noesis: &LoadedJevArtifact) -> Result<Self> {
        Self::initialize_graph(praxis, noesis, vec!["root".into()])
    }

    pub fn initialize_graph(
        praxis: &LoadedJevArtifact,
        noesis: &LoadedJevArtifact,
        entity_ids: Vec<String>,
    ) -> Result<Self> {
        ensure!(
            praxis.role() == CognitiveRole::Praxis,
            "Praxis artifact required"
        );
        ensure!(
            noesis.role() == CognitiveRole::Noesis,
            "Noesis artifact required"
        );
        validate_entity_ids(&entity_ids)?;
        Ok(Self {
            format_version: 2,
            cycle: 0,
            praxis_model_id: praxis.manifest.model_id.clone(),
            praxis_artifact_sha256: praxis.manifest.checkpoint_sha256.clone(),
            noesis_model_id: noesis.manifest.model_id.clone(),
            noesis_artifact_sha256: noesis.manifest.checkpoint_sha256.clone(),
            architecture_id: ARTIFACT_ARCHITECTURE_ID.into(),
            architecture_revision: "2".into(),
            entity_ids: entity_ids.clone(),
            praxis_latent: vec![0.0; praxis.manifest.hidden_width],
            noesis_latent: vec![0.0; noesis.manifest.hidden_width * entity_ids.len()],
            praxis_to_noesis: vec![0.0; noesis.manifest.message_width],
            noesis_to_praxis: vec![0.0; praxis.manifest.message_width],
        })
    }

    pub fn validate(&self, praxis: &LoadedJevArtifact, noesis: &LoadedJevArtifact) -> Result<()> {
        validate_entity_ids(&self.entity_ids)?;
        ensure!(
            self.format_version == 2
                && praxis.role() == CognitiveRole::Praxis
                && noesis.role() == CognitiveRole::Noesis
                && self.praxis_model_id == praxis.manifest.model_id
                && self.noesis_model_id == noesis.manifest.model_id
                && self.praxis_artifact_sha256 == praxis.manifest.checkpoint_sha256
                && self.noesis_artifact_sha256 == noesis.manifest.checkpoint_sha256
                && self.architecture_id == ARTIFACT_ARCHITECTURE_ID
                && self.architecture_revision == "2"
                && self.praxis_latent.len() == praxis.manifest.hidden_width
                && self.noesis_latent.len() == noesis.manifest.hidden_width * self.entity_ids.len()
                && self.praxis_to_noesis.len() == noesis.manifest.message_width
                && self.noesis_to_praxis.len() == praxis.manifest.message_width,
            "Persistent Jev pair state is incompatible with the loaded roles"
        );
        ensure!(
            self.praxis_latent
                .iter()
                .chain(&self.noesis_latent)
                .chain(&self.praxis_to_noesis)
                .chain(&self.noesis_to_praxis)
                .all(|value| value.is_finite() && value.abs() <= 1.0),
            "Persistent Jev pair state contains invalid values"
        );
        Ok(())
    }
}

/// Deterministically adapts one role's latent message to the peer's declared
/// width. This zero-pads or truncates; it is a compatibility bridge, not a
/// learned communication projection.
pub fn adapt_peer_message(message: &[f32], target_width: usize) -> Vec<f32> {
    let mut adapted = vec![0.0; target_width];
    let copied = message.len().min(target_width);
    adapted[..copied].copy_from_slice(&message[..copied]);
    adapted
}

fn validate_entity_ids(entity_ids: &[String]) -> Result<()> {
    ensure!(
        !entity_ids.is_empty() && entity_ids.len() <= 512,
        "Jev graph entity count must be in 1..=512"
    );
    let mut unique = std::collections::BTreeSet::new();
    ensure!(
        entity_ids.iter().all(|id| {
            !id.is_empty()
                && id.len() <= 128
                && !id.chars().any(char::is_control)
                && unique.insert(id)
        }),
        "Jev graph entity ids must be unique, bounded, and printable"
    );
    Ok(())
}

#[derive(Clone, Debug, Serialize)]
pub struct CognitiveCycleOutput {
    pub format_version: u16,
    pub state: PersistentCognitiveState,
    pub praxis: CognitiveOutput,
    pub noesis: CognitiveOutput,
    pub execution: &'static str,
}

#[derive(Clone)]
enum RoleWeights {
    Praxis(Box<PraxisModel>),
    Noesis(Box<NoesisModel>),
}

/// A checked, inference-ready snapshot of a training artifact. The exact
/// Burn architecture used by training performs production inference as well.
#[derive(Clone)]
pub struct LoadedJevArtifact {
    pub manifest: ArtifactManifest,
    weights: RoleWeights,
    device: Device,
}

/// Encode a checked Praxis or Noesis manifest/checkpoint pair as a bounded blob.
pub fn encode_jev_artifact_bundle(
    manifest_bytes: &[u8],
    checkpoint_bytes: &[u8],
) -> Result<Vec<u8>> {
    ensure!(
        manifest_bytes.len() <= 16 * 1024 && checkpoint_bytes.len() <= MAX_ARTIFACT_BYTES,
        "Jev artifact exceeds bundle bounds"
    );
    let manifest: ArtifactManifest = serde_json::from_slice(manifest_bytes)?;
    LoadedJevArtifact::load_bytes(
        manifest_bytes,
        checkpoint_bytes,
        manifest.role,
        cpu_device(),
    )?;
    let manifest_len = u32::try_from(manifest_bytes.len())?;
    let checkpoint_len = u64::try_from(checkpoint_bytes.len())?;
    let mut bundle = Vec::with_capacity(
        JEV_ARTIFACT_BUNDLE_MAGIC.len() + 4 + manifest_bytes.len() + 8 + checkpoint_bytes.len(),
    );
    bundle.extend_from_slice(JEV_ARTIFACT_BUNDLE_MAGIC);
    bundle.extend_from_slice(&manifest_len.to_be_bytes());
    bundle.extend_from_slice(manifest_bytes);
    bundle.extend_from_slice(&checkpoint_len.to_be_bytes());
    bundle.extend_from_slice(checkpoint_bytes);
    ensure!(
        bundle.len() <= MAX_ARTIFACT_BYTES,
        "Jev artifact bundle exceeds byte limit"
    );
    Ok(bundle)
}

/// Decode a bounded Jev bundle. The returned pieces must still be loaded with
/// `LoadedJevArtifact` for role, manifest and checkpoint validation.
pub fn decode_jev_artifact_bundle(bundle: &[u8]) -> Result<(Vec<u8>, Vec<u8>)> {
    let header = JEV_ARTIFACT_BUNDLE_MAGIC.len() + 4;
    ensure!(
        bundle.len() >= header + 8
            && bundle.len() <= MAX_ARTIFACT_BYTES
            && bundle.starts_with(JEV_ARTIFACT_BUNDLE_MAGIC),
        "Invalid Jev artifact bundle header or length"
    );
    let manifest_len =
        u32::from_be_bytes(bundle[JEV_ARTIFACT_BUNDLE_MAGIC.len()..header].try_into()?) as usize;
    ensure!(
        manifest_len <= 16 * 1024,
        "Jev bundle manifest exceeds byte limit"
    );
    let checkpoint_len_offset = header
        .checked_add(manifest_len)
        .ok_or_else(|| anyhow::anyhow!("Jev bundle length overflow"))?;
    let checkpoint_offset = checkpoint_len_offset
        .checked_add(8)
        .ok_or_else(|| anyhow::anyhow!("Jev bundle length overflow"))?;
    ensure!(
        checkpoint_offset <= bundle.len(),
        "Truncated Jev artifact bundle"
    );
    let checkpoint_len =
        u64::from_be_bytes(bundle[checkpoint_len_offset..checkpoint_offset].try_into()?);
    ensure!(
        checkpoint_len <= MAX_ARTIFACT_BYTES as u64
            && checkpoint_offset as u64 + checkpoint_len == bundle.len() as u64,
        "Jev artifact bundle length mismatch"
    );
    Ok((
        bundle[header..checkpoint_len_offset].to_vec(),
        bundle[checkpoint_offset..].to_vec(),
    ))
}

impl LoadedJevArtifact {
    pub fn load_bytes(
        manifest_bytes: &[u8],
        checkpoint_bytes: &[u8],
        expected_role: CognitiveRole,
        device: Device,
    ) -> Result<Self> {
        ensure!(
            manifest_bytes.len() <= 16 * 1024 && checkpoint_bytes.len() <= MAX_ARTIFACT_BYTES,
            "Jev artifact exceeds the configured byte limit"
        );
        let manifest: ArtifactManifest = serde_json::from_slice(manifest_bytes)?;
        manifest.validate(expected_role, checkpoint_bytes)?;
        let record = ModuleRecord::from_bytes(Bytes::from_bytes_vec(checkpoint_bytes.to_vec()))?;
        let weights = match expected_role {
            CognitiveRole::Praxis => {
                ensure!(
                    manifest.action_count >= 2,
                    "Praxis checkpoint needs an action head"
                );
                let model = PraxisModel::new(
                    manifest.observation_width,
                    manifest.hidden_width,
                    manifest.message_width,
                    manifest.action_count,
                    &device,
                )?
                .try_load_record(record)?;
                ensure!(
                    model.parameter_count() == manifest.parameter_count,
                    "Praxis checkpoint parameter count mismatch"
                );
                RoleWeights::Praxis(Box::new(model))
            }
            CognitiveRole::Noesis => {
                ensure!(
                    manifest.action_count == 0,
                    "Noesis artifact has an unexpected action head"
                );
                let model = NoesisModel::new(
                    manifest.observation_width,
                    manifest.hidden_width,
                    manifest.message_width,
                    &device,
                )?
                .try_load_record(record)?;
                ensure!(
                    model.parameter_count() == manifest.parameter_count,
                    "Noesis checkpoint parameter count mismatch"
                );
                RoleWeights::Noesis(Box::new(model))
            }
        };
        Ok(Self {
            manifest,
            weights,
            device,
        })
    }

    pub fn role(&self) -> CognitiveRole {
        self.manifest.role
    }

    pub fn parameter_count(&self) -> usize {
        self.manifest.parameter_count
    }

    /// Execute one recurrent cognition step, taking and returning persistent
    /// latent state separately from the immutable model weights.
    pub fn infer_step(
        &self,
        observation: &[f32],
        state: &[f32],
        peer_message: &[f32],
    ) -> Result<CognitiveOutput> {
        ensure!(
            observation.len() == self.manifest.observation_width
                && state.len() == self.manifest.hidden_width
                && peer_message.len() == self.manifest.message_width,
            "Jev inference vectors do not match the checkpoint contract"
        );
        ensure!(
            observation
                .iter()
                .chain(state)
                .chain(peer_message)
                .all(|value| value.is_finite() && value.abs() <= 32.0),
            "Jev inference input contains invalid values"
        );
        let observation = Tensor::from_data(
            TensorData::new(observation.to_vec(), [1, self.manifest.observation_width]),
            &self.device,
        );
        let state = Tensor::from_data(
            TensorData::new(state.to_vec(), [1, self.manifest.hidden_width]),
            &self.device,
        );
        let peer = Tensor::from_data(
            TensorData::new(peer_message.to_vec(), [1, self.manifest.message_width]),
            &self.device,
        );
        match &self.weights {
            RoleWeights::Praxis(model) => {
                let output = model.forward(observation, state, peer)?;
                let latent = output.latent.to_data().try_to_vec::<f32>()?;
                let message = model
                    .core
                    .communicate(Tensor::from_data(
                        TensorData::new(latent.clone(), [1, self.manifest.hidden_width]),
                        &self.device,
                    ))?
                    .to_data()
                    .try_to_vec::<f32>()?;
                Ok(CognitiveOutput {
                    role: CognitiveRole::Praxis,
                    latent,
                    peer_message: message,
                    proposal_logits: output.action_logits.to_data().try_to_vec::<f32>()?,
                    value: Some(output.value.to_data().try_to_vec::<f32>()?[0]),
                    pointer_logits: Vec::new(),
                    reachability_logits: Vec::new(),
                    criticism_logits: Vec::new(),
                    planning_logits: Vec::new(),
                })
            }
            RoleWeights::Noesis(model) => {
                let output = model.forward(observation, state, peer)?;
                let latent = output.latent.to_data().try_to_vec::<f32>()?;
                let message = model
                    .core
                    .communicate(Tensor::from_data(
                        TensorData::new(latent.clone(), [1, self.manifest.hidden_width]),
                        &self.device,
                    ))?
                    .to_data()
                    .try_to_vec::<f32>()?;
                Ok(CognitiveOutput {
                    role: CognitiveRole::Noesis,
                    latent,
                    peer_message: message,
                    proposal_logits: Vec::new(),
                    value: None,
                    pointer_logits: output.pointer_logits.to_data().try_to_vec::<f32>()?,
                    reachability_logits: output
                        .reachability_logits
                        .to_data()
                        .try_to_vec::<f32>()?,
                    criticism_logits: output.criticism_logits.to_data().try_to_vec::<f32>()?,
                    planning_logits: output.planning_logits.to_data().try_to_vec::<f32>()?,
                })
            }
        }
    }

    /// Execute a variable-entity Noesis graph update. Each row owns a persistent
    /// latent state; the learned query/key attention is constrained by the
    /// caller's binary relation/attention mask. Praxis messages are broadcast
    /// across the graph and per-entity learned messages are returned.
    pub fn infer_graph_step(
        &self,
        observations: &[f32],
        state: &[f32],
        peer_message: &[f32],
        entity_count: usize,
        attention_mask: &[u8],
    ) -> Result<Vec<CognitiveOutput>> {
        ensure!(
            self.role() == CognitiveRole::Noesis,
            "Graph-batched inference requires a Noesis artifact"
        );
        ensure!(
            (1..=512).contains(&entity_count)
                && observations.len() == entity_count * self.manifest.observation_width
                && state.len() == entity_count * self.manifest.hidden_width
                && peer_message.len() == self.manifest.message_width
                && attention_mask.len() == entity_count * entity_count,
            "Jev graph inference dimensions exceed the artifact contract"
        );
        ensure!(
            observations
                .iter()
                .chain(state)
                .chain(peer_message)
                .all(|value| value.is_finite() && value.abs() <= 32.0)
                && attention_mask
                    .iter()
                    .all(|value| *value == 0 || *value == 1)
                && (0..entity_count)
                    .all(|entity| attention_mask[entity * entity_count + entity] == 1),
            "Jev graph inference contains invalid values or a missing self edge"
        );
        let RoleWeights::Noesis(model) = &self.weights else {
            unreachable!("role was checked above")
        };
        let peer = peer_message.to_vec().repeat(entity_count);
        let observations = Tensor::from_data(
            TensorData::new(
                observations.to_vec(),
                [entity_count, self.manifest.observation_width],
            ),
            &self.device,
        );
        let state = Tensor::from_data(
            TensorData::new(state.to_vec(), [entity_count, self.manifest.hidden_width]),
            &self.device,
        );
        let peer = Tensor::from_data(
            TensorData::new(peer, [entity_count, self.manifest.message_width]),
            &self.device,
        );
        let mask = Tensor::from_data(
            TensorData::new(
                attention_mask.iter().map(|value| *value as f32).collect(),
                [entity_count, entity_count],
            ),
            &self.device,
        );
        let output = model.forward_graph(observations, state, peer, mask)?;
        let latent = output.latent.to_data().try_to_vec::<f32>()?;
        let messages = model
            .core
            .communicate(Tensor::from_data(
                TensorData::new(latent.clone(), [entity_count, self.manifest.hidden_width]),
                &self.device,
            ))?
            .to_data()
            .try_to_vec::<f32>()?;
        let pointer = output.pointer_logits.to_data().try_to_vec::<f32>()?;
        let reachability = output.reachability_logits.to_data().try_to_vec::<f32>()?;
        let criticism = output.criticism_logits.to_data().try_to_vec::<f32>()?;
        let planning = output.planning_logits.to_data().try_to_vec::<f32>()?;
        let mut results = Vec::with_capacity(entity_count);
        for entity in 0..entity_count {
            let hidden_range =
                entity * self.manifest.hidden_width..(entity + 1) * self.manifest.hidden_width;
            let message_range =
                entity * self.manifest.message_width..(entity + 1) * self.manifest.message_width;
            let relation_range = entity * entity_count..(entity + 1) * entity_count;
            results.push(CognitiveOutput {
                role: CognitiveRole::Noesis,
                latent: latent[hidden_range].to_vec(),
                peer_message: messages[message_range].to_vec(),
                proposal_logits: Vec::new(),
                value: None,
                pointer_logits: pointer[relation_range].to_vec(),
                reachability_logits: vec![reachability[entity]],
                criticism_logits: vec![criticism[entity]],
                planning_logits: vec![planning[entity]],
            });
        }
        Ok(results)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_api_aliases_and_artifact_identity_remain_compatible() {
        let device = Device::flex();
        let canonical = Arche::new(4, 8, 3, &device).unwrap();
        let legacy: JevCore = canonical;
        assert_eq!(legacy.hidden_width(), 8);

        let recursive: RecursiveJevCore = RecursiveArche::new(4, 8, 3, &device).unwrap();
        let legacy_state: RecursiveState = recursive.initial_state(1, &device).unwrap();
        let legacy_output: RecursiveOutput = recursive
            .infer_bounded(
                Tensor::zeros([1, 4], &device),
                legacy_state,
                Tensor::zeros([1, 3], &device),
                1,
                0.0,
            )
            .unwrap();
        assert_eq!(legacy_output.state.candidate_y.shape().dims(), [1, 8]);

        let hierarchical: FastSlowJevCore = HierarchicalArche::new(4, 8, 3, &device).unwrap();
        let legacy_state: FastSlowState = hierarchical.initial_state(1, &device).unwrap();
        let legacy_output: FastSlowOutput = hierarchical
            .infer_bounded(
                Tensor::zeros([1, 4], &device),
                legacy_state,
                Tensor::zeros([1, 3], &device),
                1,
                1,
                0.0,
            )
            .unwrap();
        assert_eq!(legacy_output.state.slow.shape().dims(), [1, 8]);

        assert_eq!(ARTIFACT_FORMAT_VERSION, 2);
        assert_eq!(ARTIFACT_ARCHITECTURE_ID, "jev_shared_recurrent_graph_v2");
    }

    #[test]
    fn role_models_share_the_state_contract_but_have_independent_parameters_and_heads() {
        let device = Device::flex();
        let noesis = NoesisModel::new(12, 64, 16, &device).unwrap();
        let praxis = PraxisModel::new(12, 64, 16, 8, &device).unwrap();
        assert_eq!(noesis.role(), CognitiveRole::Noesis);
        assert_eq!(praxis.role(), CognitiveRole::Praxis);
        assert_ne!(noesis.parameter_count(), praxis.parameter_count());

        let state_n = noesis.core.initial_state(3, &device).unwrap();
        let state_p = praxis.core.initial_state(3, &device).unwrap();
        let message = Tensor::zeros([3, 16], &device);
        let obs = Tensor::zeros([3, 12], &device);
        let n = noesis
            .forward(obs.clone(), state_n, message.clone())
            .unwrap();
        let p = praxis.forward(obs, state_p, message).unwrap();
        assert_eq!(n.latent.shape()[0], 3);
        assert_eq!(n.latent.shape()[1], 64);
        assert_eq!(n.pointer_logits.shape()[0], 3);
        assert_eq!(n.pointer_logits.shape()[1], 3);
        assert_eq!(n.reachability_logits.shape()[0], 3);
        assert_eq!(n.reachability_logits.shape()[1], 1);
        assert_eq!(n.criticism_logits.shape()[0], 3);
        assert_eq!(n.criticism_logits.shape()[1], 1);
        assert_eq!(p.latent.shape()[0], 3);
        assert_eq!(p.latent.shape()[1], 64);
        assert_eq!(p.action_logits.shape()[0], 3);
        assert_eq!(p.action_logits.shape()[1], 8);
        assert_eq!(p.value.shape()[0], 3);
        assert_eq!(p.value.shape()[1], 1);
    }

    #[test]
    fn recursive_latent_and_structured_candidate_have_a_hard_depth_bound() {
        let device = Device::flex();
        let model = RecursiveArche::new(12, 32, 16, &device).unwrap();
        let observation = Tensor::zeros([2, 12], &device);
        let message = Tensor::zeros([2, 16], &device);
        let state = model.initial_state(2, &device).unwrap();
        let output = model
            .infer_bounded(observation.clone(), state, message.clone(), 3, 1.0)
            .unwrap();
        assert_eq!(output.iterations, 3);
        assert_eq!(output.state.latent_z.shape()[1], 32);
        assert_eq!(output.state.candidate_y.shape()[1], 32);
        assert_eq!(output.halt_probability.shape()[0], 2);
        assert_eq!(
            model
                .infer_bounded(
                    observation,
                    model.initial_state(2, &device).unwrap(),
                    message,
                    5,
                    0.0,
                )
                .unwrap()
                .iterations,
            1
        );
    }

    #[test]
    fn fast_slow_model_runs_nested_cadence_and_learned_bounded_halt() {
        let device = Device::flex();
        let model = HierarchicalArche::new(12, 32, 16, &device).unwrap();
        let observation = Tensor::zeros([2, 12], &device);
        let message = Tensor::zeros([2, 16], &device);
        let output = model
            .infer_bounded(
                observation.clone(),
                model.initial_state(2, &device).unwrap(),
                message.clone(),
                3,
                4,
                1.0,
            )
            .unwrap();
        assert_eq!(output.cycles, 4);
        assert_eq!(output.state.fast.shape()[1], 32);
        assert_eq!(output.state.slow.shape()[1], 32);
        assert_eq!(output.halt_probability.shape()[0], 2);
        assert_eq!(
            model
                .infer_bounded(
                    observation,
                    model.initial_state(2, &device).unwrap(),
                    message,
                    2,
                    7,
                    0.0,
                )
                .unwrap()
                .cycles,
            1
        );
    }

    #[test]
    fn role_models_save_and_reload_as_independent_parameter_artifacts() {
        use burn::module::Module;
        use sha2::{Digest, Sha256};
        use std::fs;

        let device = Device::flex();
        let root = std::env::temp_dir().join(format!("jev-common-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&root).unwrap();
        let noesis_path = root.join("noesis.bpk");
        let praxis_path = root.join("praxis.bpk");

        let noesis = NoesisModel::new(12, 32, 16, &device).unwrap();
        let praxis = PraxisModel::new(12, 32, 16, 8, &device).unwrap();
        noesis.clone().save_file(&noesis_path).unwrap();
        praxis.clone().save_file(&praxis_path).unwrap();
        let noesis_bytes = fs::read(&noesis_path).unwrap();
        let praxis_bytes = fs::read(&praxis_path).unwrap();
        assert_ne!(
            format!("{:x}", Sha256::digest(&noesis_bytes)),
            format!("{:x}", Sha256::digest(&praxis_bytes))
        );

        let noesis_loaded = NoesisModel::new(12, 32, 16, &device)
            .unwrap()
            .try_load_file(&noesis_path)
            .unwrap();
        let praxis_loaded = PraxisModel::new(12, 32, 16, 8, &device)
            .unwrap()
            .try_load_file(&praxis_path)
            .unwrap();
        let observation = Tensor::zeros([3, 12], &device);
        let message = Tensor::zeros([3, 16], &device);
        let n_before = noesis
            .forward(
                observation.clone(),
                noesis.core.initial_state(3, &device).unwrap(),
                message.clone(),
            )
            .unwrap();
        let n_after = noesis_loaded
            .forward(
                observation.clone(),
                noesis_loaded.core.initial_state(3, &device).unwrap(),
                message.clone(),
            )
            .unwrap();
        let p_before = praxis
            .forward(
                observation.clone(),
                praxis.core.initial_state(3, &device).unwrap(),
                message.clone(),
            )
            .unwrap();
        let p_after = praxis_loaded
            .forward(
                observation,
                praxis_loaded.core.initial_state(3, &device).unwrap(),
                message,
            )
            .unwrap();
        assert_eq!(
            n_before
                .pointer_logits
                .to_data()
                .try_to_vec::<f32>()
                .unwrap(),
            n_after
                .pointer_logits
                .to_data()
                .try_to_vec::<f32>()
                .unwrap()
        );
        assert_eq!(
            p_before
                .action_logits
                .to_data()
                .try_to_vec::<f32>()
                .unwrap(),
            p_after.action_logits.to_data().try_to_vec::<f32>().unwrap()
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn candidate_conditioned_noesis_checkpoint_matches_loaded_graph_inference() {
        let device = Device::flex();
        let model = NoesisModel::new(NOESIS_OBSERVATION_SCHEMA_V2_WIDTH, 16, 8, &device).unwrap();
        let checkpoint = checkpoint_bytes(&model).unwrap();
        let manifest =
            ArtifactManifest::for_noesis("noesis.candidate-test", &model, 1, &checkpoint);
        let loaded = LoadedJevArtifact::load_bytes(
            &manifest.to_json_bytes().unwrap(),
            &checkpoint,
            CognitiveRole::Noesis,
            device.clone(),
        )
        .unwrap();
        let mut observations = vec![0.0_f32; 2 * NOESIS_OBSERVATION_SCHEMA_V2_WIDTH];
        let mut typed =
            NoesisObservationV2::from_slice(&observations[..NOESIS_OBSERVATION_SCHEMA_V2_WIDTH])
                .unwrap();
        typed.set(NoesisObservationField::GridColumn, 0.75).unwrap();
        typed
            .set(NoesisObservationField::CandidateProposal, 1.0)
            .unwrap();
        observations[..NOESIS_OBSERVATION_SCHEMA_V2_WIDTH].copy_from_slice(typed.as_slice());
        let state = vec![0.0_f32; 2 * 16];
        let peer = vec![0.0_f32; 8];
        let attention = vec![1_u8; 4];
        let engine_outputs = loaded
            .infer_graph_step(&observations, &state, &peer, 2, &attention)
            .unwrap();

        let direct = model
            .forward_graph(
                Tensor::from_data(
                    TensorData::new(observations, [2, NOESIS_OBSERVATION_SCHEMA_V2_WIDTH]),
                    &device,
                ),
                Tensor::zeros([2, 16], &device),
                Tensor::zeros([2, 8], &device),
                Tensor::from_data(TensorData::new(vec![1.0; 4], [2, 2]), &device),
            )
            .unwrap();
        let direct_scores = direct
            .criticism_logits
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();
        for (engine, direct) in engine_outputs.iter().zip(direct_scores) {
            assert!((engine.criticism_logits[0] - direct).abs() < 1.0e-6);
        }
    }

    #[test]
    fn peer_message_width_adapter_pads_and_truncates() {
        assert_eq!(adapt_peer_message(&[1.0, 2.0], 4), vec![1.0, 2.0, 0.0, 0.0]);
        assert_eq!(adapt_peer_message(&[1.0, 2.0, 3.0], 2), vec![1.0, 2.0]);
    }

    #[test]
    fn noesis_schema_v2_has_independent_candidate_and_grid_coordinates() {
        assert_ne!(
            NoesisObservationField::CandidateProposal.index(),
            NoesisObservationField::GridColumn.index()
        );
        let mut observation = NoesisObservationV2::from_slice(&[0.0; 25]).unwrap();
        observation
            .set(NoesisObservationField::GridColumn, 0.75)
            .unwrap();
        observation
            .set(NoesisObservationField::CandidateProposal, 1.0)
            .unwrap();
        assert_eq!(observation.get(NoesisObservationField::GridColumn), 0.75);
        assert_eq!(
            observation.get(NoesisObservationField::CandidateProposal),
            1.0
        );
    }

    #[test]
    fn artifact_binds_noesis_observation_schema_and_loads_legacy_v1_manifests() {
        let device = Device::flex();
        let noesis = NoesisModel::new(25, 16, 8, &device).unwrap();
        let checkpoint = checkpoint_bytes(&noesis).unwrap();
        let manifest = ArtifactManifest::for_noesis("noesis.schema.v2", &noesis, 1, &checkpoint);
        assert_eq!(
            manifest.observation_schema_id,
            NOESIS_OBSERVATION_SCHEMA_V2_ID
        );
        let loaded = LoadedJevArtifact::load_bytes(
            &manifest.to_json_bytes().unwrap(),
            &checkpoint,
            CognitiveRole::Noesis,
            device.clone(),
        )
        .unwrap();
        assert_eq!(
            loaded.manifest.observation_schema_id,
            NOESIS_OBSERVATION_SCHEMA_V2_ID
        );

        let legacy = NoesisModel::new(24, 16, 8, &device).unwrap();
        let legacy_checkpoint = checkpoint_bytes(&legacy).unwrap();
        let mut legacy_manifest =
            ArtifactManifest::for_noesis("noesis.legacy.v1", &legacy, 1, &legacy_checkpoint);
        legacy_manifest.format_version = 1;
        let mut legacy_json = serde_json::to_value(&legacy_manifest).unwrap();
        legacy_json
            .as_object_mut()
            .unwrap()
            .remove("observation_schema_id");
        let loaded_legacy = LoadedJevArtifact::load_bytes(
            &serde_json::to_vec(&legacy_json).unwrap(),
            &legacy_checkpoint,
            CognitiveRole::Noesis,
            device,
        )
        .unwrap();
        assert_eq!(
            loaded_legacy.manifest.observation_schema_id,
            LEGACY_OBSERVATION_SCHEMA_ID
        );
    }

    #[test]
    fn shared_artifact_loader_executes_the_same_checkpoint_and_preserves_state_contract() {
        use burn::module::Module;
        use std::fs;

        let device = Device::flex();
        let root =
            std::env::temp_dir().join(format!("jev-runtime-artifact-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&root).unwrap();
        let checkpoint_path = root.join("praxis.bpk");
        let model = PraxisModel::new(4, 8, 3, 5, &device).unwrap();
        let observation = [0.2, -0.3, 0.1, 0.7];
        let state = [0.05; 8];
        let peer = [0.1; 3];
        let expected = model
            .forward(
                Tensor::from_data(TensorData::new(observation.to_vec(), [1, 4]), &device),
                Tensor::from_data(TensorData::new(state.to_vec(), [1, 8]), &device),
                Tensor::from_data(TensorData::new(peer.to_vec(), [1, 3]), &device),
            )
            .unwrap();
        model.clone().save_file(&checkpoint_path).unwrap();
        let checkpoint = fs::read(&checkpoint_path).unwrap();
        let manifest = ArtifactManifest::for_praxis("praxis.test.v1", &model, 7, &checkpoint);
        let loaded = LoadedJevArtifact::load_bytes(
            &manifest.to_json_bytes().unwrap(),
            &checkpoint,
            CognitiveRole::Praxis,
            device,
        )
        .unwrap();
        let actual = loaded.infer_step(&observation, &state, &peer).unwrap();
        assert_eq!(actual.role, CognitiveRole::Praxis);
        assert_eq!(
            actual.proposal_logits,
            expected
                .action_logits
                .to_data()
                .try_to_vec::<f32>()
                .unwrap()
        );
        assert_eq!(actual.latent.len(), 8);
        assert_eq!(actual.peer_message.len(), 3);
        assert_eq!(loaded.manifest.model_id, "praxis.test.v1");
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn praxis_orchestration_artifacts_require_paired_typed_schemas() {
        let device = Device::flex();
        let model = PraxisModel::new(
            praxis_schema::OBSERVATION_WIDTH,
            16,
            12,
            praxis_schema::ACTION_COUNT,
            &device,
        )
        .unwrap();
        let checkpoint = checkpoint_bytes(&model).unwrap();
        let manifest = ArtifactManifest::for_praxis_orchestration(
            "praxis.orchestration.schema-test",
            &model,
            1,
            &checkpoint,
        )
        .unwrap();
        assert_eq!(
            manifest.observation_schema_id,
            praxis_schema::OBSERVATION_SCHEMA_ID
        );
        assert_eq!(
            manifest.action_schema_id.as_deref(),
            Some(praxis_schema::ACTION_SCHEMA_ID)
        );
        assert!(manifest
            .validate(CognitiveRole::Praxis, &checkpoint)
            .is_ok());

        let mut mismatched_action = manifest.clone();
        mismatched_action.action_schema_id = Some("jev.praxis.action/unknown".into());
        assert!(mismatched_action
            .validate(CognitiveRole::Praxis, &checkpoint)
            .is_err());

        let mut missing_action = manifest;
        missing_action.action_schema_id = None;
        assert!(missing_action
            .validate(CognitiveRole::Praxis, &checkpoint)
            .is_err());

        assert!(ArtifactManifest::for_praxis_orchestration(
            "praxis.orchestration.wrong-dimensions",
            &PraxisModel::new(8, 16, 12, 12, &device).unwrap(),
            1,
            &checkpoint,
        )
        .is_err());
    }

    #[test]
    fn praxis_maze_dispatch_artifacts_require_task_specific_dimensions() {
        let device = Device::flex();
        let model = PraxisModel::new(
            praxis_task_schema::OBSERVATION_WIDTH,
            16,
            8,
            praxis_task_schema::ACTION_COUNT,
            &device,
        )
        .unwrap();
        let checkpoint = checkpoint_bytes(&model).unwrap();
        let manifest = ArtifactManifest::for_praxis_maze_executor_dispatch(
            "praxis.maze-dispatch.schema-test",
            &model,
            1,
            &checkpoint,
        )
        .unwrap();
        assert_eq!(
            manifest.observation_schema_id,
            praxis_task_schema::OBSERVATION_SCHEMA_ID
        );
        assert_eq!(
            manifest.action_schema_id.as_deref(),
            Some(praxis_task_schema::ACTION_SCHEMA_ID)
        );
        assert!(manifest
            .validate(CognitiveRole::Praxis, &checkpoint)
            .is_ok());
        assert!(ArtifactManifest::for_praxis_maze_executor_dispatch(
            "praxis.maze-dispatch.wrong-dimensions",
            &PraxisModel::new(33, 16, 8, 12, &device).unwrap(),
            1,
            &checkpoint,
        )
        .is_err());
    }

    #[test]
    fn praxis_graph_dispatch_artifacts_require_graph_specific_dimensions() {
        let device = Device::flex();
        let model = PraxisModel::new(
            praxis_graph_dispatch_schema::OBSERVATION_WIDTH,
            32,
            8,
            praxis_graph_dispatch_schema::ACTION_COUNT,
            &device,
        )
        .unwrap();
        let checkpoint = checkpoint_bytes(&model).unwrap();
        let manifest = ArtifactManifest::for_praxis_graph_path_executor_dispatch(
            "praxis.graph-dispatch.schema-test",
            &model,
            1,
            &checkpoint,
        )
        .unwrap();
        assert_eq!(
            manifest.observation_schema_id,
            praxis_graph_dispatch_schema::OBSERVATION_SCHEMA_ID
        );
        assert_eq!(
            manifest.action_schema_id.as_deref(),
            Some(praxis_graph_dispatch_schema::ACTION_SCHEMA_ID)
        );
        assert!(manifest
            .validate(CognitiveRole::Praxis, &checkpoint)
            .is_ok());
        assert!(ArtifactManifest::for_praxis_graph_path_executor_dispatch(
            "praxis.graph-dispatch.wrong-dimensions",
            &PraxisModel::new(33, 32, 8, 3, &device).unwrap(),
            1,
            &checkpoint,
        )
        .is_err());
    }

    #[test]
    fn generic_artifact_bundle_roundtrips_and_rejects_trailing_bytes() {
        use std::fs;

        let device = Device::flex();
        let root =
            std::env::temp_dir().join(format!("jev-generic-bundle-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&root).unwrap();
        let checkpoint_path = root.join("praxis.bpk");
        let model = PraxisModel::new(4, 8, 3, 5, &device).unwrap();
        model.clone().save_file(&checkpoint_path).unwrap();
        let checkpoint = fs::read(&checkpoint_path).unwrap();
        let manifest = ArtifactManifest::for_praxis("praxis.bundle.v1", &model, 3, &checkpoint);
        let manifest_bytes = manifest.to_json_bytes().unwrap();
        let bundle = encode_jev_artifact_bundle(&manifest_bytes, &checkpoint).unwrap();
        let (decoded_manifest, decoded_checkpoint) = decode_jev_artifact_bundle(&bundle).unwrap();
        assert_eq!(decoded_manifest, manifest_bytes);
        assert_eq!(decoded_checkpoint, checkpoint);
        let mut trailing = bundle;
        trailing.push(0);
        assert!(decode_jev_artifact_bundle(&trailing).is_err());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn graph_batch_deployment_matches_training_forward_for_same_state_and_mask() {
        let device = Device::flex();
        device.seed(41);
        let model = NoesisModel::new(5, 8, 3, &device).unwrap();
        let checkpoint = checkpoint_bytes(&model).unwrap();
        let manifest = ArtifactManifest::for_noesis("noesis.graph.test", &model, 19, &checkpoint);
        let loaded = LoadedJevArtifact::load_bytes(
            &manifest.to_json_bytes().unwrap(),
            &checkpoint,
            CognitiveRole::Noesis,
            device.clone(),
        )
        .unwrap();
        let observations = vec![
            0.1, 0.2, 0.3, 0.4, 0.5, -0.1, 0.0, 0.7, 0.2, -0.4, 0.8, 0.1, -0.2, 0.6, 0.3,
        ];
        let state = vec![0.05; 3 * 8];
        let peer = [0.2, -0.1, 0.4];
        let attention = [1_u8, 1, 0, 1, 1, 1, 0, 1, 1];
        let expected = model
            .forward_graph(
                Tensor::from_data(TensorData::new(observations.clone(), [3, 5]), &device),
                Tensor::from_data(TensorData::new(state.clone(), [3, 8]), &device),
                Tensor::from_data(TensorData::new(peer.to_vec().repeat(3), [3, 3]), &device),
                Tensor::from_data(
                    TensorData::new(
                        attention.iter().map(|value| *value as f32).collect(),
                        [3, 3],
                    ),
                    &device,
                ),
            )
            .unwrap();
        let actual = loaded
            .infer_graph_step(&observations, &state, &peer, 3, &attention)
            .unwrap();
        let expected_latent = expected.latent.to_data().try_to_vec::<f32>().unwrap();
        let expected_pointer = expected
            .pointer_logits
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();
        let expected_planning = expected
            .planning_logits
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();
        for entity in 0..3 {
            assert_eq!(
                actual[entity].latent,
                expected_latent[entity * 8..(entity + 1) * 8]
            );
            assert_eq!(
                actual[entity].pointer_logits,
                expected_pointer[entity * 3..(entity + 1) * 3]
            );
            assert_eq!(
                actual[entity].planning_logits,
                vec![expected_planning[entity]]
            );
        }
        assert!(actual[0].pointer_logits[2] < -1.0e8);
    }
}
