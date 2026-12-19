//! Independently parameterized, typed Noesis mechanisms built on the shared
//! Arche transition and relational workspace. This is a research/runtime
//! library contract; it does not imply that these modules are trained or wired
//! into the task Engine.

use super::{checkpoint_bytes, Arche, MAX_ARTIFACT_BYTES};
use anyhow::{ensure, Result};
use burn::{
    module::Module,
    nn::{Linear, LinearConfig},
    store::ModuleRecord,
    tensor::{activation, Bytes, DType, Device, FloatDType, Tensor, TensorData},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;

pub const MODULAR_NOESIS_ARTIFACT_VERSION: u16 = 2;
const MODULAR_NOESIS_BUNDLE_MAGIC: &[u8] = b"CGF-NOESIS-BUNDLE\0\x01";
pub const MODULAR_NOESIS_ARCHITECTURE_ID: &str = "jev.arche.modular_noesis/v2";
pub const MODULAR_NOESIS_STATE_VERSION: u16 = 1;
pub const MAX_REASONING_ENTITIES: usize = 256;
pub const MAX_REASONING_STEPS: usize = 64;
pub const MAX_REASONING_PEER_WIDTH: usize = 512;
pub const MAX_TYPED_CANDIDATES: usize = 32;
pub const MAX_REASONING_ACTIONS: usize = 128;
pub const MAX_REASONING_FEATURE_WIDTH: usize = 4096;
pub const MODULAR_NOESIS_INPUT_SCHEMA_VERSION: u16 = 2;
/// Fixed task semantics for the supervised 4x4 Solver used by the research
/// trainer. The manifest field is optional for compatibility, but task
/// execution must require this exact identifier before adapting inputs.
pub const MODULAR_NOESIS_MAZE4X4_SOLVER_SCHEMA_ID: &str = "jev.noesis.maze4x4-solver/v1";

/// Separate trainable policies for the six Noesis responsibilities. Each
/// artifact has its own Arche weights; modules can be trained or replaced
/// independently while retaining one observation/message contract.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NoesisMechanism {
    Solver,
    Critic,
    Explorer,
    Planner,
    Reflector,
    Verifier,
}

impl NoesisMechanism {
    pub fn canonical_name(self) -> &'static str {
        match self {
            Self::Solver => "solver",
            Self::Critic => "critic",
            Self::Explorer => "explorer",
            Self::Planner => "planner",
            Self::Reflector => "reflector",
            Self::Verifier => "verifier",
        }
    }
}

/// Values in hypotheses are typed records. They are never token strings and
/// never affect tool authority.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", content = "value", rename_all = "snake_case")]
pub enum StructuredValue {
    Boolean(bool),
    Integer(i64),
    Real(f64),
    Symbol(String),
    EntityRef(String),
    IntegerVector(Vec<i64>),
}

impl StructuredValue {
    fn validate(&self) -> Result<()> {
        match self {
            Self::Real(value) => ensure!(value.is_finite(), "candidate real must be finite"),
            Self::Symbol(value) | Self::EntityRef(value) => ensure!(
                !value.is_empty() && value.len() <= 128 && !value.chars().any(char::is_control),
                "candidate symbol/reference must be bounded printable data"
            ),
            Self::IntegerVector(values) => ensure!(
                !values.is_empty() && values.len() <= MAX_REASONING_ENTITIES,
                "candidate integer vector exceeds its bound"
            ),
            Self::Boolean(_) | Self::Integer(_) => {}
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TypedHypothesis {
    pub id: String,
    pub values: Vec<StructuredValue>,
    pub confidence: f32,
    pub origin: NoesisMechanism,
}

impl TypedHypothesis {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            !self.id.is_empty()
                && self.id.len() <= 64
                && self
                    .id
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || b"._-".contains(&byte)),
            "hypothesis id is invalid"
        );
        ensure!(
            !self.values.is_empty() && self.values.len() <= MAX_REASONING_ENTITIES,
            "hypothesis values exceed their bound"
        );
        ensure!(
            self.confidence.is_finite() && (0.0..=1.0).contains(&self.confidence),
            "hypothesis confidence must be calibrated to [0,1]"
        );
        for value in &self.values {
            value.validate()?;
        }
        Ok(())
    }
}

/// Typed internal actions. Selection or generation of one of these actions
/// does not authorize an external tool; deterministic Rust policy remains the
/// authority for execution.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum ReasoningAction {
    Propose {
        hypothesis_id: String,
    },
    Diagnose {
        hypothesis_id: String,
        entity_id: String,
        error_code: String,
    },
    Explore {
        strategy_id: String,
    },
    Decompose {
        objective_id: String,
        subgoal_ids: Vec<String>,
    },
    Revise {
        hypothesis_id: String,
        diagnosis_id: String,
    },
    Backtrack {
        checkpoint: u32,
    },
    Continue,
    Terminate,
}

impl ReasoningAction {
    pub fn validate(&self) -> Result<()> {
        let valid_id = |value: &str| {
            !value.is_empty() && value.len() <= 128 && !value.chars().any(char::is_control)
        };
        match self {
            Self::Propose { hypothesis_id } => {
                ensure!(valid_id(hypothesis_id), "invalid hypothesis id")
            }
            Self::Diagnose {
                hypothesis_id,
                entity_id,
                error_code,
            } => ensure!(
                valid_id(hypothesis_id) && valid_id(entity_id) && valid_id(error_code),
                "invalid diagnostic action"
            ),
            Self::Explore { strategy_id } => ensure!(valid_id(strategy_id), "invalid strategy id"),
            Self::Decompose {
                objective_id,
                subgoal_ids,
            } => ensure!(
                valid_id(objective_id)
                    && !subgoal_ids.is_empty()
                    && subgoal_ids.len() <= 32
                    && subgoal_ids.iter().all(|id| valid_id(id)),
                "invalid decomposition action"
            ),
            Self::Revise {
                hypothesis_id,
                diagnosis_id,
            } => ensure!(
                valid_id(hypothesis_id) && valid_id(diagnosis_id),
                "invalid revision action"
            ),
            Self::Backtrack { .. } | Self::Continue | Self::Terminate => {}
        }
        Ok(())
    }
}

/// Versioned, collision-free feature schema. Candidate features are a distinct
/// tensor and can never overwrite observation fields such as entity position.
/// For Critic inference these features must encode the exact proposed
/// hypothesis being evaluated, row-major `[entities, candidate_width]`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModularNoesisInput {
    pub schema_version: u16,
    pub observation_features: Vec<f32>,
    /// The exact structured candidate whose `candidate_features` encode it.
    /// Critic calls must provide this value.
    pub candidate_hypothesis: Option<TypedHypothesis>,
    pub candidate_features: Vec<f32>,
}

impl ModularNoesisInput {
    pub fn new(observation_features: Vec<f32>, candidate_features: Vec<f32>) -> Self {
        Self {
            schema_version: MODULAR_NOESIS_INPUT_SCHEMA_VERSION,
            observation_features,
            candidate_hypothesis: None,
            candidate_features,
        }
    }

    pub fn with_candidate(mut self, candidate: TypedHypothesis) -> Self {
        self.candidate_hypothesis = Some(candidate);
        self
    }

    pub fn validate(&self, mechanism: NoesisMechanism) -> Result<()> {
        ensure!(
            self.schema_version == MODULAR_NOESIS_INPUT_SCHEMA_VERSION,
            "unsupported Noesis input schema version"
        );
        if mechanism == NoesisMechanism::Critic {
            ensure!(
                self.candidate_hypothesis.is_some(),
                "Critic input must include the exact typed candidate"
            );
        }
        if mechanism == NoesisMechanism::Verifier {
            ensure!(
                self.candidate_hypothesis.as_ref().is_some_and(|candidate| {
                    candidate.origin == NoesisMechanism::Solver
                        && matches!(
                            candidate.values.as_slice(),
                            [StructuredValue::IntegerVector(_)]
                        )
                }),
                "Verifier input must include the exact typed Solver route"
            );
        }
        if let Some(candidate) = &self.candidate_hypothesis {
            candidate.validate()?;
        }
        ensure!(
            self.observation_features
                .iter()
                .chain(&self.candidate_features)
                .all(|value| value.is_finite() && value.abs() <= 32.0),
            "Noesis structured input has invalid feature values"
        );
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModularNoesisState {
    pub format_version: u16,
    pub mechanism: NoesisMechanism,
    pub model_id: String,
    pub artifact_sha256: String,
    pub cycle: u64,
    pub entity_ids: Vec<String>,
    /// Persistent per-entity latent states, row-major `[entities, hidden]`.
    pub latent: Vec<f32>,
    /// A learned global workspace carried between cognitive cycles.
    pub memory: Vec<f32>,
    pub hypotheses: Vec<TypedHypothesis>,
    pub actions: Vec<ReasoningAction>,
}

impl ModularNoesisState {
    pub fn validate(
        &self,
        manifest: &ModularNoesisManifest,
        mechanism: NoesisMechanism,
    ) -> Result<()> {
        ensure!(
            self.format_version == MODULAR_NOESIS_STATE_VERSION
                && self.mechanism == mechanism
                && self.model_id == manifest.model_id
                && self.artifact_sha256 == manifest.checkpoint_sha256,
            "Noesis session state is not bound to this artifact"
        );
        ensure!(
            !self.entity_ids.is_empty()
                && self.entity_ids.len() <= MAX_REASONING_ENTITIES
                && self.latent.len() == self.entity_ids.len() * manifest.hidden_width
                && self.memory.len() == manifest.hidden_width,
            "Noesis persistent state dimensions are invalid"
        );
        let mut ids = BTreeSet::new();
        ensure!(
            self.entity_ids.iter().all(|id| {
                !id.is_empty()
                    && id.len() <= 128
                    && !id.chars().any(char::is_control)
                    && ids.insert(id)
            }),
            "Noesis session entity IDs must be unique and bounded"
        );
        ensure!(
            self.latent
                .iter()
                .chain(&self.memory)
                .all(|value| value.is_finite() && value.abs() <= 1.01),
            "Noesis recurrent state contains invalid values"
        );
        ensure!(
            self.hypotheses.len() <= MAX_TYPED_CANDIDATES,
            "too many persistent hypotheses"
        );
        ensure!(
            self.actions.len() <= MAX_REASONING_ACTIONS,
            "too many persistent reasoning actions"
        );
        for hypothesis in &self.hypotheses {
            hypothesis.validate()?;
        }
        for action in &self.actions {
            action.validate()?;
        }
        Ok(())
    }
}

/// Shared Arche-backed role module. Role instances have independent weights;
/// the same tensor contract exposes candidate, diagnosis, control, and halting
/// signals so modules can be trained separately and composed by a controller.
#[derive(Module, Debug)]
pub struct ModularNoesisModel {
    core: Arche,
    #[module(skip)]
    mechanism: NoesisMechanism,
    query: Linear,
    key: Linear,
    relational: Linear,
    candidate_head: Linear,
    candidate_embedding: Linear,
    candidate_condition: Linear,
    refine: Linear,
    diagnosis_head: Linear,
    control_head: Linear,
    memory_update: Linear,
    halt_head: Linear,
    observation_width: usize,
    candidate_width: usize,
    hidden_width: usize,
    message_width: usize,
    output_width: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModularNoesisOutput {
    pub state: ModularNoesisState,
    /// Candidate/action distribution logits `[entities, output_width]`.
    pub candidate_logits: Vec<f32>,
    /// Candidate-conditioned local diagnosis logits `[entities]`.
    pub diagnosis_logits: Vec<f32>,
    /// Control logits: continue, revise, explore, backtrack, terminate.
    pub control_logits: Vec<f32>,
    pub halt_probability: f32,
    pub steps: usize,
    pub next_peer_message: Vec<f32>,
}

/// Differentiable result from the shared training path. Inputs and outputs are
/// tensor-native so researchers can apply role-specific objectives without
/// duplicating Arche's forward architecture.
pub struct ModularNoesisTensorOutput {
    pub latent: Tensor<2>,
    pub memory: Tensor<2>,
    /// Differentiable message projected from the pooled latent state. Pair
    /// trainers can feed this tensor directly to a receiver without detaching
    /// the sender's communication projection from the loss graph.
    pub peer_message: Tensor<2>,
    pub candidate_logits: Tensor<2>,
    pub diagnosis_logits: Tensor<2>,
    pub control_logits: Tensor<2>,
    pub halt_probability: Tensor<2>,
}

/// Tensor-native inputs for differentiable recurrent training. The carried
/// state is explicit so callers can retain it across trajectory windows.
pub struct ModularNoesisTrainInput {
    pub observation: Tensor<2>,
    pub candidate_features: Tensor<2>,
    pub attention_mask: Tensor<2>,
    pub peer_message: Tensor<2>,
    pub latent: Tensor<2>,
    pub memory: Tensor<2>,
    pub steps: usize,
}

impl ModularNoesisModel {
    pub const CONTROL_ACTIONS: usize = 5;

    pub fn new(
        mechanism: NoesisMechanism,
        observation_width: usize,
        candidate_width: usize,
        hidden_width: usize,
        message_width: usize,
        output_width: usize,
        device: &Device,
    ) -> Result<Self> {
        ensure!(
            observation_width > 0
                && (1..=MAX_REASONING_FEATURE_WIDTH).contains(&candidate_width)
                && (1..=2048).contains(&hidden_width)
                && (1..=MAX_REASONING_PEER_WIDTH).contains(&message_width)
                && (1..=4096).contains(&output_width),
            "modular Noesis dimensions exceed their bounds"
        );
        Ok(Self {
            core: Arche::new(observation_width, hidden_width, message_width, device)?,
            mechanism,
            query: LinearConfig::new(hidden_width, hidden_width).init(device),
            key: LinearConfig::new(hidden_width, hidden_width).init(device),
            relational: LinearConfig::new(hidden_width * 2, hidden_width).init(device),
            candidate_head: LinearConfig::new(hidden_width, output_width).init(device),
            candidate_embedding: LinearConfig::new(output_width, hidden_width).init(device),
            candidate_condition: LinearConfig::new(candidate_width, hidden_width).init(device),
            refine: LinearConfig::new(hidden_width * 4, hidden_width).init(device),
            diagnosis_head: LinearConfig::new(hidden_width, 1).init(device),
            control_head: LinearConfig::new(hidden_width * 2, Self::CONTROL_ACTIONS).init(device),
            memory_update: LinearConfig::new(hidden_width * 2, hidden_width).init(device),
            halt_head: LinearConfig::new(hidden_width, 1).init(device),
            observation_width,
            candidate_width,
            hidden_width,
            message_width,
            output_width,
        })
    }

    /// Differentiable, fixed-depth recurrent pass shared by model training and
    /// the bounded inference wrapper. Callers carry `latent` and `memory`
    /// across their chosen episode/TBPTT window; no graph state is reset here.
    pub fn forward_training(
        &self,
        input: ModularNoesisTrainInput,
    ) -> Result<ModularNoesisTensorOutput> {
        let ModularNoesisTrainInput {
            observation,
            candidate_features,
            attention_mask,
            peer_message,
            mut latent,
            mut memory,
            steps,
        } = input;
        let entities = latent.shape()[0];
        ensure!(
            (1..=MAX_REASONING_STEPS).contains(&steps)
                && entities > 0
                && observation.shape()[0] == entities
                && observation.shape()[1] == self.observation_width
                && candidate_features.shape()[0] == entities
                && candidate_features.shape()[1] == self.candidate_width
                && attention_mask.dims() == [entities, entities]
                && peer_message.dims() == [entities, self.message_width]
                && latent.shape()[1] == self.hidden_width
                && memory.dims() == [1, self.hidden_width],
            "Noesis training tensors do not match model dimensions"
        );
        // The F16 training device configures the mask tensor as F16 as well.
        // Validation is host-side and must inspect its values as F32 without
        // changing the original tensor dtype used by the attention operation.
        let mask_values = attention_mask
            .clone()
            .cast(FloatDType::F32)
            .into_data()
            .try_to_vec::<f32>()?;
        ensure!(
            mask_values
                .iter()
                .all(|value| *value == 0.0 || *value == 1.0)
                && (0..entities).all(|entity| mask_values[entity * entities + entity] == 1.0)
                && (0..entities).all(|row| {
                    mask_values[row * entities..(row + 1) * entities].contains(&1.0)
                }),
            "Noesis training mask must be binary, reflexive, and row-nonempty"
        );
        let mask = attention_mask;
        let mut candidate_logits = None;
        let mut diagnosis_logits = None;
        let mut control_logits = None;
        let mut halt_probability = None;
        for _ in 0..steps {
            latent = self
                .core
                .step(observation.clone(), latent, peer_message.clone())?;
            let attended = self.attend_latent(&latent, &mask);
            latent = activation::tanh(
                self.relational
                    .forward(Tensor::cat(vec![latent, attended], 1)),
            );
            let logits = self.candidate_head.forward(latent.clone());
            let candidate_embedding =
                activation::tanh(self.candidate_embedding.forward(logits.clone()));
            let candidate_condition =
                activation::tanh(self.candidate_condition.forward(candidate_features.clone()));
            let pooled = latent.clone().mean_dim(0);
            memory = activation::tanh(
                self.memory_update
                    .forward(Tensor::cat(vec![memory, pooled.clone()], 1)),
            );
            let memory_rows = memory.clone().repeat_dim(0, entities);
            latent = activation::tanh(self.refine.forward(Tensor::cat(
                vec![
                    latent,
                    candidate_embedding,
                    candidate_condition,
                    memory_rows,
                ],
                1,
            )));
            let pooled = latent.clone().mean_dim(0);
            candidate_logits = Some(logits);
            diagnosis_logits = Some(self.diagnosis_head.forward(latent.clone()));
            control_logits = Some(
                self.control_head
                    .forward(Tensor::cat(vec![pooled, memory.clone()], 1)),
            );
            halt_probability = Some(activation::sigmoid(self.halt_head.forward(memory.clone())));
        }
        Ok(ModularNoesisTensorOutput {
            peer_message: self.core.communicate(latent.clone().mean_dim(0))?,
            latent,
            memory,
            candidate_logits: candidate_logits.expect("validated nonzero reasoning steps"),
            diagnosis_logits: diagnosis_logits.expect("validated nonzero reasoning steps"),
            control_logits: control_logits.expect("validated nonzero reasoning steps"),
            halt_probability: halt_probability.expect("validated nonzero reasoning steps"),
        })
    }

    pub fn initial_state(
        &self,
        manifest: &ModularNoesisManifest,
        entity_ids: Vec<String>,
    ) -> Result<ModularNoesisState> {
        ensure!(
            self.dimensions_match(manifest),
            "Noesis model dimensions disagree with manifest"
        );
        let mut ids = BTreeSet::new();
        ensure!(
            !entity_ids.is_empty()
                && entity_ids.len() <= MAX_REASONING_ENTITIES
                && entity_ids.iter().all(|id| {
                    !id.is_empty()
                        && id.len() <= 128
                        && !id.chars().any(char::is_control)
                        && ids.insert(id)
                }),
            "Noesis entity IDs must be unique, bounded, and printable"
        );
        let state = ModularNoesisState {
            format_version: MODULAR_NOESIS_STATE_VERSION,
            mechanism: self.mechanism,
            model_id: manifest.model_id.clone(),
            artifact_sha256: manifest.checkpoint_sha256.clone(),
            cycle: 0,
            latent: vec![0.0; entity_ids.len() * self.hidden_width],
            entity_ids,
            memory: vec![0.0; self.hidden_width],
            hypotheses: Vec::new(),
            actions: Vec::new(),
        };
        state.validate(manifest, self.mechanism)?;
        Ok(state)
    }

    /// Runs learned recurrent refinement, graph attention, candidate feedback,
    /// diagnosis and metacognitive control. The caller supplies its exact prior
    /// state and hard step cap; model outputs never grant permissions.
    #[allow(clippy::too_many_arguments)]
    pub fn infer_bounded(
        &self,
        manifest: &ModularNoesisManifest,
        attention_mask: &[u8],
        peer_message: &[f32],
        input: &ModularNoesisInput,
        mut state: ModularNoesisState,
        max_steps: usize,
        halt_threshold: f32,
        device: &Device,
    ) -> Result<ModularNoesisOutput> {
        state.validate(manifest, self.mechanism)?;
        input.validate(self.mechanism)?;
        ensure!(
            self.dimensions_match(manifest),
            "Noesis manifest/model mismatch"
        );
        let entities = state.entity_ids.len();
        ensure!(
            input.schema_version == MODULAR_NOESIS_INPUT_SCHEMA_VERSION
                && input.observation_features.len() == entities * self.observation_width
                && input.candidate_features.len() == entities * self.candidate_width
                && attention_mask.len() == entities * entities
                && peer_message.len() == self.message_width,
            "Noesis input shape does not match model contract"
        );
        ensure!(
            input
                .observation_features
                .iter()
                .all(|value| value.is_finite() && value.abs() <= 32.0)
                && input
                    .candidate_features
                    .iter()
                    .all(|value| value.is_finite() && value.abs() <= 32.0)
                && peer_message
                    .iter()
                    .all(|value| value.is_finite() && value.abs() <= 1.0),
            "Noesis observation or peer message has invalid values"
        );
        ensure!(
            attention_mask.iter().all(|value| *value <= 1)
                && (0..entities).all(|entity| attention_mask[entity * entities + entity] == 1)
                && (0..entities)
                    .all(|row| attention_mask[row * entities..(row + 1) * entities].contains(&1)),
            "Noesis attention mask must be binary, reflexive, and row-nonempty"
        );
        ensure!(
            (1..=MAX_REASONING_STEPS).contains(&max_steps)
                && halt_threshold.is_finite()
                && (0.0..=1.0).contains(&halt_threshold),
            "Noesis inference budget or halt threshold is invalid"
        );

        let mut latent = tensor2(state.latent.clone(), [entities, self.hidden_width], device);
        let mut memory = tensor2(state.memory.clone(), [1, self.hidden_width], device);
        let observation = tensor2(
            input.observation_features.clone(),
            [entities, self.observation_width],
            device,
        );
        let candidate_features = tensor2(
            input.candidate_features.clone(),
            [entities, self.candidate_width],
            device,
        );
        let message =
            tensor2(peer_message.to_vec(), [1, self.message_width], device).repeat_dim(0, entities);
        let mask = tensor2(
            attention_mask
                .iter()
                .map(|value| f32::from(*value))
                .collect(),
            [entities, entities],
            device,
        );
        let mut candidate_logits = vec![0.0; entities * self.output_width];
        let mut diagnosis_logits = vec![0.0; entities];
        let mut control_logits = vec![0.0; Self::CONTROL_ACTIONS];
        let mut halt_probability = 0.0;
        let mut steps = 0;

        for step in 1..=max_steps {
            latent = self
                .core
                .step(observation.clone(), latent, message.clone())?;
            let attended = self.attend_latent(&latent, &mask);
            latent = activation::tanh(
                self.relational
                    .forward(Tensor::cat(vec![latent, attended], 1)),
            );
            let logits = self.candidate_head.forward(latent.clone());
            let candidate_embedding =
                activation::tanh(self.candidate_embedding.forward(logits.clone()));
            let candidate_condition =
                activation::tanh(self.candidate_condition.forward(candidate_features.clone()));
            let pooled = latent.clone().mean_dim(0);
            memory = activation::tanh(
                self.memory_update
                    .forward(Tensor::cat(vec![memory, pooled.clone()], 1)),
            );
            let memory_rows = memory.clone().repeat_dim(0, entities);
            latent = activation::tanh(self.refine.forward(Tensor::cat(
                vec![
                    latent,
                    candidate_embedding,
                    candidate_condition,
                    memory_rows,
                ],
                1,
            )));
            let pooled = latent.clone().mean_dim(0);
            let control_input = Tensor::cat(vec![pooled, memory.clone()], 1);
            let control = self.control_head.forward(control_input);
            let halt = activation::sigmoid(self.halt_head.forward(memory.clone()));
            candidate_logits = logits
                .cast(FloatDType::F32)
                .into_data()
                .try_to_vec::<f32>()?;
            diagnosis_logits = self
                .diagnosis_head
                .forward(latent.clone())
                .cast(FloatDType::F32)
                .into_data()
                .try_to_vec::<f32>()?;
            control_logits = control
                .cast(FloatDType::F32)
                .into_data()
                .try_to_vec::<f32>()?;
            halt_probability = halt.cast(FloatDType::F32).into_scalar::<f32>();
            steps = step;
            if halt_probability >= halt_threshold {
                break;
            }
        }

        state.cycle = state.cycle.saturating_add(steps as u64);
        state.latent = latent
            .cast(FloatDType::F32)
            .into_data()
            .try_to_vec::<f32>()?;
        state.memory = memory
            .cast(FloatDType::F32)
            .into_data()
            .try_to_vec::<f32>()?;
        state.validate(manifest, self.mechanism)?;
        let latent_tensor = tensor2(state.latent.clone(), [entities, self.hidden_width], device);
        let next_peer_message = self
            .core
            .communicate(latent_tensor.mean_dim(0))?
            .cast(FloatDType::F32)
            .into_data()
            .try_to_vec::<f32>()?;
        Ok(ModularNoesisOutput {
            state,
            candidate_logits,
            diagnosis_logits,
            control_logits,
            halt_probability,
            steps,
            next_peer_message,
        })
    }

    fn float_dtype_for(dtype: DType) -> FloatDType {
        match dtype {
            DType::F64 => FloatDType::F64,
            DType::F32 => FloatDType::F32,
            DType::Flex32 => FloatDType::Flex32,
            DType::F16 => FloatDType::F16,
            DType::BF16 => FloatDType::BF16,
            _ => FloatDType::F32,
        }
    }

    fn attend_latent(&self, latent: &Tensor<2>, mask: &Tensor<2>) -> Tensor<2> {
        let output_dtype = Self::float_dtype_for(latent.dtype());
        let query = self.query.forward(latent.clone()).cast(FloatDType::F32);
        let key = self.key.forward(latent.clone()).cast(FloatDType::F32);
        let mask_f32 = mask.clone().cast(FloatDType::F32);
        let scores = query.matmul(key.transpose()) / (self.hidden_width as f32).sqrt();
        // Keep attention scores, masking, and softmax in FP32 so F16 exp/sum
        // and mask penalties cannot overflow or produce NaNs.
        let scores = scores + (mask_f32.ones_like() - mask_f32) * -1.0e4;
        let weights = activation::softmax(scores, 1).cast(output_dtype);
        weights.matmul(latent.clone())
    }

    pub fn parameter_count(&self) -> usize {
        self.core.parameter_count()
            + self.query.num_params()
            + self.key.num_params()
            + self.relational.num_params()
            + self.candidate_head.num_params()
            + self.candidate_embedding.num_params()
            + self.candidate_condition.num_params()
            + self.refine.num_params()
            + self.diagnosis_head.num_params()
            + self.control_head.num_params()
            + self.memory_update.num_params()
            + self.halt_head.num_params()
    }

    fn dimensions_match(&self, manifest: &ModularNoesisManifest) -> bool {
        manifest.mechanism == self.mechanism
            && manifest.observation_width == self.observation_width
            && manifest.candidate_width == self.candidate_width
            && manifest.hidden_width == self.hidden_width
            && manifest.message_width == self.message_width
            && manifest.output_width == self.output_width
    }

    pub fn mechanism(&self) -> NoesisMechanism {
        self.mechanism
    }

    pub fn dimensions(&self) -> ModularNoesisDimensions {
        ModularNoesisDimensions {
            observation_width: self.observation_width,
            candidate_width: self.candidate_width,
            hidden_width: self.hidden_width,
            message_width: self.message_width,
            output_width: self.output_width,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModularNoesisDimensions {
    pub observation_width: usize,
    pub candidate_width: usize,
    pub hidden_width: usize,
    pub message_width: usize,
    pub output_width: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModularNoesisManifest {
    pub format_version: u16,
    pub schema_id: String,
    pub architecture_id: String,
    pub model_id: String,
    pub mechanism: NoesisMechanism,
    pub observation_width: usize,
    pub candidate_width: usize,
    pub hidden_width: usize,
    pub message_width: usize,
    pub output_width: usize,
    pub training_steps: u64,
    pub parameter_count: usize,
    pub checkpoint_sha256: String,
    #[serde(default)]
    pub task_schema_id: Option<String>,
}

/// A versioned contract for a single trained Noesis message direction. Role
/// artifacts remain independently loadable; this record binds a specific
/// sender and receiver before their latent vectors are composed.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModularNoesisPairContract {
    pub format_version: u16,
    pub schema_id: String,
    pub direction: NoesisMessageDirection,
    pub sender_model_id: String,
    pub sender_artifact_sha256: String,
    pub receiver_model_id: String,
    pub receiver_artifact_sha256: String,
    pub message_width: usize,
    /// Hash of the paired run configuration, data, and split identities.
    pub pair_training_run_sha256: String,
    /// Task Solver schema for graph-specific contracts. The Critic schema is
    /// derived from and validated against the pinned receiver manifest.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task_schema_id: Option<String>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NoesisMessageDirection {
    SolverToCritic,
    SolverCriticBidirectional,
}

pub const MODULAR_NOESIS_PAIR_CONTRACT_VERSION: u16 = 1;
pub const MODULAR_NOESIS_PAIR_SCHEMA_ID: &str = "jev.noesis.solver-critic-message/v1";
pub const MODULAR_NOESIS_BIDIRECTIONAL_PAIR_CONTRACT_VERSION: u16 = 2;
pub const MODULAR_NOESIS_BIDIRECTIONAL_PAIR_SCHEMA_ID: &str = "jev.noesis.solver-critic-message/v2";
pub const MODULAR_NOESIS_GRAPH_PATH_PAIR_CONTRACT_VERSION: u16 = 3;
pub const MODULAR_NOESIS_GRAPH_PATH_PAIR_SCHEMA_ID: &str =
    "jev.noesis.graph64-solver-critic-message/v1";
pub const MAX_MODULAR_NOESIS_PAIR_CONTRACT_BYTES: usize = 4096;

impl ModularNoesisPairContract {
    pub fn solver_to_critic(
        sender: &ModularNoesisManifest,
        receiver: &ModularNoesisManifest,
        pair_training_run_sha256: &str,
    ) -> Result<Self> {
        sender.validate_metadata()?;
        receiver.validate_metadata()?;
        ensure!(
            sender.mechanism == NoesisMechanism::Solver
                && receiver.mechanism == NoesisMechanism::Critic
                && sender.message_width == receiver.message_width
                && is_sha256(pair_training_run_sha256),
            "Solver-to-Critic pair roles or message dimensions are incompatible"
        );
        Ok(Self {
            format_version: MODULAR_NOESIS_PAIR_CONTRACT_VERSION,
            schema_id: MODULAR_NOESIS_PAIR_SCHEMA_ID.into(),
            direction: NoesisMessageDirection::SolverToCritic,
            sender_model_id: sender.model_id.clone(),
            sender_artifact_sha256: sender.checkpoint_sha256.clone(),
            receiver_model_id: receiver.model_id.clone(),
            receiver_artifact_sha256: receiver.checkpoint_sha256.clone(),
            message_width: sender.message_width,
            pair_training_run_sha256: pair_training_run_sha256.into(),
            task_schema_id: None,
        })
    }

    pub fn solver_critic_bidirectional(
        solver: &ModularNoesisManifest,
        critic: &ModularNoesisManifest,
        pair_training_run_sha256: &str,
    ) -> Result<Self> {
        solver.validate_metadata()?;
        critic.validate_metadata()?;
        ensure!(
            solver.mechanism == NoesisMechanism::Solver
                && critic.mechanism == NoesisMechanism::Critic
                && solver.message_width == critic.message_width
                && is_sha256(pair_training_run_sha256),
            "Bidirectional Solver-Critic roles or message dimensions are incompatible"
        );
        Ok(Self {
            format_version: MODULAR_NOESIS_BIDIRECTIONAL_PAIR_CONTRACT_VERSION,
            schema_id: MODULAR_NOESIS_BIDIRECTIONAL_PAIR_SCHEMA_ID.into(),
            direction: NoesisMessageDirection::SolverCriticBidirectional,
            sender_model_id: solver.model_id.clone(),
            sender_artifact_sha256: solver.checkpoint_sha256.clone(),
            receiver_model_id: critic.model_id.clone(),
            receiver_artifact_sha256: critic.checkpoint_sha256.clone(),
            message_width: solver.message_width,
            pair_training_run_sha256: pair_training_run_sha256.into(),
            task_schema_id: None,
        })
    }

    /// Bind independently trained graph-path Solver and Critic artifacts.
    /// The pair contract fixes the task schema while each role keeps its own
    /// role-specific schema and independently pinned checkpoint.
    pub fn graph_path_solver_critic(
        solver: &ModularNoesisManifest,
        critic: &ModularNoesisManifest,
        pair_training_run_sha256: &str,
    ) -> Result<Self> {
        solver.validate_metadata()?;
        critic.validate_metadata()?;
        ensure!(
            solver.mechanism == NoesisMechanism::Solver
                && critic.mechanism == NoesisMechanism::Critic
                && solver.task_schema_id.as_deref()
                    == Some(super::graph_path_schema::GRAPH_PATH_SCHEMA_ID)
                && critic.task_schema_id.as_deref()
                    == Some(super::graph_path_schema::GRAPH_PATH_CRITIC_SCHEMA_ID)
                && solver.message_width == critic.message_width
                && is_sha256(pair_training_run_sha256),
            "Graph-path Solver/Critic roles, schemas, or message dimensions are incompatible"
        );
        let mut contract =
            Self::solver_critic_bidirectional(solver, critic, pair_training_run_sha256)?;
        contract.format_version = MODULAR_NOESIS_GRAPH_PATH_PAIR_CONTRACT_VERSION;
        contract.schema_id = MODULAR_NOESIS_GRAPH_PATH_PAIR_SCHEMA_ID.into();
        contract.task_schema_id = Some(super::graph_path_schema::GRAPH_PATH_SCHEMA_ID.into());
        Ok(contract)
    }

    pub fn validate(
        &self,
        sender: &ModularNoesisManifest,
        receiver: &ModularNoesisManifest,
    ) -> Result<()> {
        let expected = if self.task_schema_id.is_some() {
            Self::graph_path_solver_critic(sender, receiver, &self.pair_training_run_sha256)?
        } else {
            match self.direction {
                NoesisMessageDirection::SolverToCritic => {
                    Self::solver_to_critic(sender, receiver, &self.pair_training_run_sha256)?
                }
                NoesisMessageDirection::SolverCriticBidirectional => {
                    Self::solver_critic_bidirectional(
                        sender,
                        receiver,
                        &self.pair_training_run_sha256,
                    )?
                }
            }
        };
        ensure!(
            self == &expected,
            "Noesis pair contract does not match the pinned role artifacts"
        );
        Ok(())
    }

    pub fn to_json_bytes(&self) -> Result<Vec<u8>> {
        self.validate_metadata()?;
        let bytes = serde_json::to_vec(self)?;
        ensure!(
            bytes.len() <= MAX_MODULAR_NOESIS_PAIR_CONTRACT_BYTES,
            "Noesis pair contract exceeds its byte limit"
        );
        Ok(bytes)
    }

    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self> {
        ensure!(
            bytes.len() <= MAX_MODULAR_NOESIS_PAIR_CONTRACT_BYTES,
            "Noesis pair contract exceeds its byte limit"
        );
        let contract: Self = serde_json::from_slice(bytes)?;
        contract.validate_metadata()?;
        Ok(contract)
    }

    pub fn contract_sha256(&self) -> Result<String> {
        Ok(format!("{:x}", Sha256::digest(self.to_json_bytes()?)))
    }

    fn validate_metadata(&self) -> Result<()> {
        let valid_model_id = |model_id: &str| {
            !model_id.is_empty()
                && model_id.len() <= 128
                && model_id
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || b"._-".contains(&byte))
        };
        ensure!(
            ((self.format_version == MODULAR_NOESIS_PAIR_CONTRACT_VERSION
                && self.schema_id == MODULAR_NOESIS_PAIR_SCHEMA_ID
                && self.direction == NoesisMessageDirection::SolverToCritic
                && self.task_schema_id.is_none())
                || (self.format_version == MODULAR_NOESIS_BIDIRECTIONAL_PAIR_CONTRACT_VERSION
                    && self.schema_id == MODULAR_NOESIS_BIDIRECTIONAL_PAIR_SCHEMA_ID
                    && self.direction == NoesisMessageDirection::SolverCriticBidirectional
                    && self.task_schema_id.is_none())
                || (self.format_version == MODULAR_NOESIS_GRAPH_PATH_PAIR_CONTRACT_VERSION
                    && self.schema_id == MODULAR_NOESIS_GRAPH_PATH_PAIR_SCHEMA_ID
                    && self.direction == NoesisMessageDirection::SolverCriticBidirectional
                    && self.task_schema_id.as_deref()
                        == Some(super::graph_path_schema::GRAPH_PATH_SCHEMA_ID)))
                && (1..=MAX_REASONING_PEER_WIDTH).contains(&self.message_width)
                && valid_model_id(&self.sender_model_id)
                && valid_model_id(&self.receiver_model_id)
                && is_sha256(&self.sender_artifact_sha256)
                && is_sha256(&self.receiver_artifact_sha256)
                && is_sha256(&self.pair_training_run_sha256),
            "invalid Noesis pair contract metadata"
        );
        Ok(())
    }
}

fn is_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

impl ModularNoesisManifest {
    pub fn for_model(
        model_id: impl Into<String>,
        mechanism: NoesisMechanism,
        model: &ModularNoesisModel,
        training_steps: u64,
        checkpoint: &[u8],
    ) -> Self {
        Self {
            format_version: MODULAR_NOESIS_ARTIFACT_VERSION,
            schema_id: "jev.noesis.modular-workspace/v2".into(),
            architecture_id: MODULAR_NOESIS_ARCHITECTURE_ID.into(),
            model_id: model_id.into(),
            mechanism,
            observation_width: model.observation_width,
            candidate_width: model.candidate_width,
            hidden_width: model.hidden_width,
            message_width: model.message_width,
            output_width: model.output_width,
            training_steps,
            parameter_count: model.parameter_count(),
            checkpoint_sha256: format!("{:x}", Sha256::digest(checkpoint)),
            task_schema_id: None,
        }
    }

    pub fn to_json_bytes(&self) -> Result<Vec<u8>> {
        self.validate_metadata()?;
        Ok(serde_json::to_vec(self)?)
    }

    fn validate_metadata(&self) -> Result<()> {
        ensure!(
            self.format_version == MODULAR_NOESIS_ARTIFACT_VERSION
                && self.schema_id == "jev.noesis.modular-workspace/v2"
                && self.architecture_id == MODULAR_NOESIS_ARCHITECTURE_ID
                && !self.model_id.is_empty()
                && self.model_id.len() <= 128
                && self
                    .model_id
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || b"._-".contains(&byte))
                && (1..=4096).contains(&self.observation_width)
                && (1..=MAX_REASONING_FEATURE_WIDTH).contains(&self.candidate_width)
                && (1..=2048).contains(&self.hidden_width)
                && (1..=MAX_REASONING_PEER_WIDTH).contains(&self.message_width)
                && (1..=4096).contains(&self.output_width)
                && self.training_steps > 0
                && self.parameter_count > 0
                && self.task_schema_id.as_ref().is_none_or(|schema_id| {
                    (schema_id == MODULAR_NOESIS_MAZE4X4_SOLVER_SCHEMA_ID
                        && self.mechanism == NoesisMechanism::Solver
                        && self.observation_width == 6
                        && self.candidate_width == 2
                        && self.output_width == 5)
                        || (schema_id == super::graph_path_schema::GRAPH_PATH_SCHEMA_ID
                            && self.mechanism == NoesisMechanism::Solver
                            && self.observation_width
                                == super::graph_path_schema::GRAPH_PATH_OBSERVATION_WIDTH
                            && self.candidate_width
                                == super::graph_path_schema::GRAPH_PATH_CANDIDATE_WIDTH
                            && self.hidden_width
                                == super::graph_path_schema::GRAPH_PATH_HIDDEN_WIDTH
                            && self.message_width
                                == super::graph_path_schema::GRAPH_PATH_MESSAGE_WIDTH
                            && self.output_width
                                == super::graph_path_schema::GRAPH_PATH_OUTPUT_WIDTH)
                        || (schema_id == super::graph_path_schema::GRAPH_PATH_CRITIC_SCHEMA_ID
                            && self.mechanism == NoesisMechanism::Critic
                            && self.observation_width
                                == super::graph_path_schema::GRAPH_PATH_OBSERVATION_WIDTH
                            && self.candidate_width
                                == super::graph_path_schema::GRAPH_PATH_CRITIC_CANDIDATE_WIDTH
                            && self.hidden_width
                                == super::graph_path_schema::GRAPH_PATH_HIDDEN_WIDTH
                            && self.message_width
                                == super::graph_path_schema::GRAPH_PATH_MESSAGE_WIDTH
                            && self.output_width
                                == super::graph_path_schema::GRAPH_PATH_OUTPUT_WIDTH)
                        || (schema_id == super::graph_path_schema::GRAPH_PATH_EXPLORER_SCHEMA_ID
                            && self.mechanism == NoesisMechanism::Explorer
                            && self.observation_width
                                == super::graph_path_schema::GRAPH_PATH_OBSERVATION_WIDTH
                            && self.candidate_width
                                == super::graph_path_schema::GRAPH_PATH_EXPLORER_CANDIDATE_WIDTH
                            && self.hidden_width
                                == super::graph_path_schema::GRAPH_PATH_HIDDEN_WIDTH
                            && self.message_width
                                == super::graph_path_schema::GRAPH_PATH_MESSAGE_WIDTH
                            && self.output_width
                                == super::graph_path_schema::GRAPH_PATH_OUTPUT_WIDTH)
                        || (schema_id == super::graph_path_schema::GRAPH_PATH_VERIFIER_SCHEMA_ID
                            && self.mechanism == NoesisMechanism::Verifier
                            && self.observation_width
                                == super::graph_path_schema::GRAPH_PATH_OBSERVATION_WIDTH
                            && self.candidate_width
                                == super::graph_path_schema::GRAPH_PATH_VERIFIER_CANDIDATE_WIDTH
                            && self.hidden_width
                                == super::graph_path_schema::GRAPH_PATH_HIDDEN_WIDTH
                            && self.message_width
                                == super::graph_path_schema::GRAPH_PATH_MESSAGE_WIDTH
                            && self.output_width
                                == super::graph_path_schema::GRAPH_PATH_VERIFIER_CLASS_COUNT)
                        || (schema_id == super::waypoint6x6_schema::WAYPOINT6X6_PLANNER_SCHEMA_ID
                            && self.mechanism == NoesisMechanism::Planner
                            && self.observation_width
                                == super::waypoint6x6_schema::WAYPOINT6X6_OBSERVATION_WIDTH
                            && self.candidate_width
                                == super::waypoint6x6_schema::WAYPOINT6X6_CANDIDATE_WIDTH
                            && self.hidden_width
                                == super::waypoint6x6_schema::WAYPOINT6X6_HIDDEN_WIDTH
                            && self.message_width
                                == super::waypoint6x6_schema::WAYPOINT6X6_MESSAGE_WIDTH
                            && self.output_width
                                == super::waypoint6x6_schema::WAYPOINT6X6_OUTPUT_WIDTH)
                        || (schema_id == super::waypoint6x6_schema::WAYPOINT6X6_REFLECTOR_SCHEMA_ID
                            && self.mechanism == NoesisMechanism::Reflector
                            && self.observation_width
                                == super::waypoint6x6_schema::WAYPOINT6X6_OBSERVATION_WIDTH
                            && self.candidate_width
                                == super::waypoint6x6_schema::WAYPOINT6X6_CANDIDATE_WIDTH
                            && self.hidden_width
                                == super::waypoint6x6_schema::WAYPOINT6X6_HIDDEN_WIDTH
                            && self.message_width
                                == super::waypoint6x6_schema::WAYPOINT6X6_MESSAGE_WIDTH
                            && self.output_width
                                == super::waypoint6x6_schema::WAYPOINT6X6_OUTPUT_WIDTH)
                })
                && self.checkpoint_sha256.len() == 64
                && self
                    .checkpoint_sha256
                    .bytes()
                    .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase()),
            "invalid modular Noesis artifact manifest"
        );
        Ok(())
    }
}

pub struct LoadedModularNoesis {
    pub manifest: ModularNoesisManifest,
    model: ModularNoesisModel,
    device: Device,
}

impl LoadedModularNoesis {
    /// Load and validate an artifact on the portable Flex CPU backend.
    pub fn load_bytes_flex(manifest_bytes: &[u8], checkpoint: &[u8]) -> Result<Self> {
        Self::load_bytes(manifest_bytes, checkpoint, Device::flex())
    }

    pub fn load_bytes(manifest_bytes: &[u8], checkpoint: &[u8], device: Device) -> Result<Self> {
        ensure!(
            manifest_bytes.len() <= 16 * 1024 && checkpoint.len() <= MAX_ARTIFACT_BYTES,
            "modular Noesis artifact exceeds byte limits"
        );
        let manifest: ModularNoesisManifest = serde_json::from_slice(manifest_bytes)?;
        manifest.validate_metadata()?;
        ensure!(
            format!("{:x}", Sha256::digest(checkpoint)) == manifest.checkpoint_sha256,
            "modular Noesis checkpoint digest mismatch"
        );
        let record = ModuleRecord::from_bytes(Bytes::from_bytes_vec(checkpoint.to_vec()))?;
        let model = ModularNoesisModel::new(
            manifest.mechanism,
            manifest.observation_width,
            manifest.candidate_width,
            manifest.hidden_width,
            manifest.message_width,
            manifest.output_width,
            &device,
        )?
        .try_load_record(record)?;
        ensure!(
            model.parameter_count() == manifest.parameter_count,
            "modular Noesis parameter count mismatch"
        );
        Ok(Self {
            manifest,
            model,
            device,
        })
    }

    pub fn initialize_state(&self, entity_ids: Vec<String>) -> Result<ModularNoesisState> {
        self.model.initial_state(&self.manifest, entity_ids)
    }

    pub fn mechanism(&self) -> NoesisMechanism {
        self.manifest.mechanism
    }

    pub fn artifact_id(&self) -> &str {
        &self.manifest.checkpoint_sha256
    }

    pub fn dimensions(&self) -> ModularNoesisDimensions {
        self.model.dimensions()
    }

    pub fn infer_bounded(
        &self,
        attention_mask: &[u8],
        peer_message: &[f32],
        input: &ModularNoesisInput,
        state: ModularNoesisState,
        max_steps: usize,
        halt_threshold: f32,
    ) -> Result<ModularNoesisOutput> {
        self.model.infer_bounded(
            &self.manifest,
            attention_mask,
            peer_message,
            input,
            state,
            max_steps,
            halt_threshold,
            &self.device,
        )
    }

    pub fn checkpoint_bytes(&self) -> Result<Vec<u8>> {
        checkpoint_bytes(&self.model)
    }

    pub fn device(&self) -> &Device {
        &self.device
    }
}

/// Encode a validated manifest/checkpoint pair as one bounded, versioned blob.
pub fn encode_artifact_bundle(manifest_bytes: &[u8], checkpoint: &[u8]) -> Result<Vec<u8>> {
    LoadedModularNoesis::load_bytes_flex(manifest_bytes, checkpoint)?;
    ensure!(
        manifest_bytes.len() <= u32::MAX as usize,
        "modular Noesis manifest exceeds bundle bounds"
    );
    let checkpoint_len = u64::try_from(checkpoint.len())?;
    let mut bundle = Vec::with_capacity(
        MODULAR_NOESIS_BUNDLE_MAGIC.len() + 4 + manifest_bytes.len() + 8 + checkpoint.len(),
    );
    bundle.extend_from_slice(MODULAR_NOESIS_BUNDLE_MAGIC);
    bundle.extend_from_slice(&(manifest_bytes.len() as u32).to_be_bytes());
    bundle.extend_from_slice(manifest_bytes);
    bundle.extend_from_slice(&checkpoint_len.to_be_bytes());
    bundle.extend_from_slice(checkpoint);
    Ok(bundle)
}

/// Decode and validate a versioned Noesis artifact bundle before model loading.
pub fn decode_artifact_bundle(bundle: &[u8]) -> Result<(Vec<u8>, Vec<u8>)> {
    let header = MODULAR_NOESIS_BUNDLE_MAGIC.len() + 4;
    ensure!(
        bundle.len() >= header + 8 && bundle.starts_with(MODULAR_NOESIS_BUNDLE_MAGIC),
        "invalid modular Noesis artifact bundle header"
    );
    let manifest_len =
        u32::from_be_bytes(bundle[MODULAR_NOESIS_BUNDLE_MAGIC.len()..header].try_into()?) as usize;
    ensure!(
        manifest_len <= 16 * 1024,
        "Noesis bundle manifest exceeds byte limit"
    );
    let checkpoint_len_offset = header
        .checked_add(manifest_len)
        .ok_or_else(|| anyhow::anyhow!("Noesis bundle length overflow"))?;
    let checkpoint_offset = checkpoint_len_offset
        .checked_add(8)
        .ok_or_else(|| anyhow::anyhow!("Noesis bundle length overflow"))?;
    ensure!(
        checkpoint_offset <= bundle.len(),
        "truncated modular Noesis artifact bundle"
    );
    let checkpoint_len =
        u64::from_be_bytes(bundle[checkpoint_len_offset..checkpoint_offset].try_into()?);
    ensure!(
        checkpoint_len <= MAX_ARTIFACT_BYTES as u64
            && checkpoint_offset as u64 + checkpoint_len == bundle.len() as u64,
        "invalid modular Noesis bundle checkpoint length"
    );
    let manifest = bundle[header..checkpoint_len_offset].to_vec();
    let checkpoint = bundle[checkpoint_offset..].to_vec();
    LoadedModularNoesis::load_bytes_flex(&manifest, &checkpoint)?;
    Ok((manifest, checkpoint))
}

fn tensor2(values: Vec<f32>, shape: [usize; 2], device: &Device) -> Tensor<2> {
    Tensor::from_data(TensorData::new(values, shape), device)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> (ModularNoesisModel, ModularNoesisManifest, Vec<u8>, Device) {
        let device = Device::flex();
        let model =
            ModularNoesisModel::new(NoesisMechanism::Critic, 3, 2, 16, 4, 3, &device).unwrap();
        let checkpoint = checkpoint_bytes(&model).unwrap();
        let manifest = ModularNoesisManifest::for_model(
            "critic-test",
            NoesisMechanism::Critic,
            &model,
            42,
            &checkpoint,
        );
        (model, manifest, checkpoint, device)
    }

    fn role_manifest(
        mechanism: NoesisMechanism,
        model_id: &str,
        device: &Device,
    ) -> ModularNoesisManifest {
        let model = ModularNoesisModel::new(mechanism, 3, 2, 16, 4, 3, device).unwrap();
        let checkpoint = checkpoint_bytes(&model).unwrap();
        ModularNoesisManifest::for_model(model_id, mechanism, &model, 1, &checkpoint)
    }

    #[test]
    fn solver_critic_pair_contract_binds_direction_artifacts_and_message_width() {
        let device = Device::flex();
        let sender = role_manifest(NoesisMechanism::Solver, "solver-a", &device);
        let receiver = role_manifest(NoesisMechanism::Critic, "critic-a", &device);
        let run_sha256 = "e".repeat(64);
        let contract =
            ModularNoesisPairContract::solver_to_critic(&sender, &receiver, &run_sha256).unwrap();
        contract.validate(&sender, &receiver).unwrap();
        assert_eq!(contract.schema_id, MODULAR_NOESIS_PAIR_SCHEMA_ID);
        assert_eq!(contract.message_width, 4);
        assert_eq!(contract.contract_sha256().unwrap().len(), 64);
        assert!(!String::from_utf8(contract.to_json_bytes().unwrap())
            .unwrap()
            .contains("task_schema_id"));
        let bidirectional =
            ModularNoesisPairContract::solver_critic_bidirectional(&sender, &receiver, &run_sha256)
                .unwrap();
        bidirectional.validate(&sender, &receiver).unwrap();
        assert_eq!(
            bidirectional.schema_id,
            MODULAR_NOESIS_BIDIRECTIONAL_PAIR_SCHEMA_ID
        );
        assert_eq!(
            ModularNoesisPairContract::from_json_bytes(&bidirectional.to_json_bytes().unwrap())
                .unwrap(),
            bidirectional
        );
        let contract_bytes = contract.to_json_bytes().unwrap();
        assert_eq!(
            ModularNoesisPairContract::from_json_bytes(&contract_bytes).unwrap(),
            contract
        );
        assert!(ModularNoesisPairContract::from_json_bytes(
            br#"{"format_version":1,"format_version":1}"#
        )
        .is_err());
        assert!(ModularNoesisPairContract::from_json_bytes(&vec![
            b' ';
            MAX_MODULAR_NOESIS_PAIR_CONTRACT_BYTES
                + 1
        ])
        .is_err());

        let other_sender = role_manifest(NoesisMechanism::Solver, "solver-b", &device);
        assert!(contract.validate(&other_sender, &receiver).is_err());
        let mut wrong_width = receiver.clone();
        wrong_width.message_width += 1;
        assert!(
            ModularNoesisPairContract::solver_to_critic(&sender, &wrong_width, &run_sha256)
                .is_err()
        );
        let mut wrong_role = sender.clone();
        wrong_role.mechanism = NoesisMechanism::Critic;
        assert!(
            ModularNoesisPairContract::solver_to_critic(&wrong_role, &receiver, &run_sha256)
                .is_err()
        );
        assert!(
            ModularNoesisPairContract::solver_to_critic(&sender, &receiver, "not-a-hash").is_err()
        );

        let mut mismatched_width = contract.clone();
        mismatched_width.message_width += 1;
        assert!(mismatched_width.validate(&sender, &receiver).is_err());
        let mut wrong_bidirectional = bidirectional.clone();
        wrong_bidirectional.schema_id = MODULAR_NOESIS_PAIR_SCHEMA_ID.into();
        assert!(wrong_bidirectional.validate(&sender, &receiver).is_err());

        let mut unknown = serde_json::to_value(&contract).unwrap();
        unknown["allow_unverified"] = serde_json::Value::Bool(true);
        assert!(serde_json::from_value::<ModularNoesisPairContract>(unknown).is_err());
        let mut wrong_direction = serde_json::to_value(&contract).unwrap();
        wrong_direction["direction"] = serde_json::Value::String("critic_to_solver".into());
        assert!(serde_json::from_value::<ModularNoesisPairContract>(wrong_direction).is_err());
    }

    #[test]
    fn graph_path_pair_contract_pins_role_schemas_and_artifacts() {
        use super::super::graph_path_schema::{
            GRAPH_PATH_CANDIDATE_WIDTH, GRAPH_PATH_CRITIC_CANDIDATE_WIDTH,
            GRAPH_PATH_CRITIC_SCHEMA_ID, GRAPH_PATH_HIDDEN_WIDTH, GRAPH_PATH_MESSAGE_WIDTH,
            GRAPH_PATH_OBSERVATION_WIDTH, GRAPH_PATH_OUTPUT_WIDTH, GRAPH_PATH_SCHEMA_ID,
        };

        let device = Device::flex();
        let make_manifest = |mechanism, model_id: &str, candidate_width, task_schema_id: &str| {
            let model = ModularNoesisModel::new(
                mechanism,
                GRAPH_PATH_OBSERVATION_WIDTH,
                candidate_width,
                GRAPH_PATH_HIDDEN_WIDTH,
                GRAPH_PATH_MESSAGE_WIDTH,
                GRAPH_PATH_OUTPUT_WIDTH,
                &device,
            )
            .unwrap();
            let checkpoint = checkpoint_bytes(&model).unwrap();
            let mut manifest =
                ModularNoesisManifest::for_model(model_id, mechanism, &model, 16, &checkpoint);
            manifest.task_schema_id = Some(task_schema_id.into());
            manifest
        };
        let solver = make_manifest(
            NoesisMechanism::Solver,
            "graph-solver-v1",
            GRAPH_PATH_CANDIDATE_WIDTH,
            GRAPH_PATH_SCHEMA_ID,
        );
        let critic = make_manifest(
            NoesisMechanism::Critic,
            "graph-critic-v1",
            GRAPH_PATH_CRITIC_CANDIDATE_WIDTH,
            GRAPH_PATH_CRITIC_SCHEMA_ID,
        );
        let run_sha256 = "a".repeat(64);
        let contract =
            ModularNoesisPairContract::graph_path_solver_critic(&solver, &critic, &run_sha256)
                .unwrap();
        contract.validate(&solver, &critic).unwrap();
        assert_eq!(
            contract.format_version,
            MODULAR_NOESIS_GRAPH_PATH_PAIR_CONTRACT_VERSION
        );
        assert_eq!(contract.schema_id, MODULAR_NOESIS_GRAPH_PATH_PAIR_SCHEMA_ID);
        assert_eq!(
            contract.task_schema_id.as_deref(),
            Some(GRAPH_PATH_SCHEMA_ID)
        );
        assert_eq!(contract.message_width, GRAPH_PATH_MESSAGE_WIDTH);
        assert_eq!(contract.sender_artifact_sha256, solver.checkpoint_sha256);
        assert_eq!(contract.receiver_artifact_sha256, critic.checkpoint_sha256);
        assert_eq!(
            ModularNoesisPairContract::from_json_bytes(&contract.to_json_bytes().unwrap()).unwrap(),
            contract
        );

        let mut wrong_critic_schema = critic.clone();
        wrong_critic_schema.task_schema_id = Some(GRAPH_PATH_SCHEMA_ID.into());
        assert!(ModularNoesisPairContract::graph_path_solver_critic(
            &solver,
            &wrong_critic_schema,
            &run_sha256
        )
        .is_err());
        let mut wrong_solver_artifact = solver.clone();
        wrong_solver_artifact.model_id = "other-graph-solver".into();
        assert!(contract.validate(&wrong_solver_artifact, &critic).is_err());
        let mut wrong_contract_schema = contract.clone();
        wrong_contract_schema.task_schema_id = Some("jev.noesis.unknown-graph/v1".into());
        assert!(wrong_contract_schema.to_json_bytes().is_err());
    }

    fn input(candidate: f32) -> ModularNoesisInput {
        ModularNoesisInput::new(
            vec![0.1, 0.3, -0.2, 0.4, -0.5, 0.6],
            vec![candidate, 0.25, -0.5, candidate * -0.7],
        )
        .with_candidate(TypedHypothesis {
            id: format!("candidate-{}", candidate.to_bits()),
            values: vec![StructuredValue::Real(candidate as f64)],
            confidence: 0.5,
            origin: NoesisMechanism::Solver,
        })
    }

    #[test]
    fn artifact_bundle_is_bounded_versioned_and_roundtrips_through_the_flex_loader() {
        let (_, manifest, checkpoint, _) = fixture();
        let manifest_bytes = manifest.to_json_bytes().unwrap();
        let bundle = encode_artifact_bundle(&manifest_bytes, &checkpoint).unwrap();
        let (decoded_manifest, decoded_checkpoint) = decode_artifact_bundle(&bundle).unwrap();
        assert_eq!(decoded_manifest, manifest_bytes);
        assert_eq!(decoded_checkpoint, checkpoint);
        assert!(decode_artifact_bundle(&bundle[..bundle.len() - 1]).is_err());
        let mut trailing = bundle;
        trailing.push(0);
        assert!(decode_artifact_bundle(&trailing).is_err());
    }

    #[test]
    fn candidate_input_schema_keeps_spatial_and_candidate_fields_separate() {
        let serialized = serde_json::to_value(input(0.75)).unwrap();
        assert_eq!(
            serialized["schema_version"],
            MODULAR_NOESIS_INPUT_SCHEMA_VERSION
        );
        assert!((serialized["observation_features"][0].as_f64().unwrap() - 0.1).abs() < 1e-6);
        assert_eq!(serialized["candidate_features"][0], 0.75);
        let legacy = serde_json::from_value::<ModularNoesisInput>(serde_json::json!({
            "schema_version": 1,
            "observation_features": [0.0],
                "candidate_hypothesis": null,
            "candidate_features": [0.0]
        }))
        .unwrap();
        assert!(legacy.validate(NoesisMechanism::Critic).is_err());
    }

    #[test]
    fn critic_conditions_diagnosis_on_exact_candidate_features() {
        let (_, manifest, checkpoint, device) = fixture();
        let loaded = LoadedModularNoesis::load_bytes(
            &manifest.to_json_bytes().unwrap(),
            &checkpoint,
            device,
        )
        .unwrap();
        assert_eq!(loaded.mechanism(), NoesisMechanism::Critic);
        assert_eq!(loaded.artifact_id(), manifest.checkpoint_sha256);
        assert_eq!(loaded.dimensions().candidate_width, 2);
        assert!(loaded
            .infer_bounded(
                &[1, 1, 1, 1],
                &[0.0; 4],
                &ModularNoesisInput::new(vec![0.0; 6], vec![0.0; 4]),
                loaded
                    .initialize_state(vec!["node-a".into(), "node-b".into()])
                    .unwrap(),
                1,
                0.0,
            )
            .is_err());
        let state_a = loaded
            .initialize_state(vec!["node-a".into(), "node-b".into()])
            .unwrap();
        let state_b = state_a.clone();
        let mask = [1, 1, 1, 1];
        let peer = [0.0; 4];
        let out_a = loaded
            .infer_bounded(&mask, &peer, &input(0.9), state_a, 1, 1.0)
            .unwrap();
        let out_b = loaded
            .infer_bounded(&mask, &peer, &input(-0.9), state_b, 1, 1.0)
            .unwrap();
        assert_eq!(out_a.steps, 1);
        assert_ne!(out_a.diagnosis_logits, out_b.diagnosis_logits);
    }

    #[test]
    fn artifact_roundtrip_binds_state_to_role_and_hash() {
        let (_, manifest, checkpoint, device) = fixture();
        let manifest_bytes = manifest.to_json_bytes().unwrap();
        let loaded =
            LoadedModularNoesis::load_bytes(&manifest_bytes, &checkpoint, device.clone()).unwrap();
        let state = loaded
            .initialize_state(vec!["a".into(), "b".into()])
            .unwrap();
        let first = loaded
            .infer_bounded(&[1, 0, 0, 1], &[0.0; 4], &input(0.2), state, 3, 0.0)
            .unwrap();
        assert_eq!(first.steps, 1);
        assert_eq!(first.state.cycle, 1);
        assert!(first.state.latent.iter().any(|value| value.abs() > 0.0));
        let second = loaded
            .infer_bounded(&[1, 0, 0, 1], &[0.0; 4], &input(0.3), first.state, 2, 1.0)
            .unwrap();
        assert_eq!(second.state.cycle, 3);
        assert_eq!(second.steps, 2);

        let wrong_role = serde_json::from_slice::<ModularNoesisManifest>(&manifest_bytes)
            .map(|mut value| {
                value.mechanism = NoesisMechanism::Solver;
                value
            })
            .unwrap();
        let mut state = loaded
            .initialize_state(vec!["a".into(), "b".into()])
            .unwrap();
        assert!(state
            .validate(&wrong_role, NoesisMechanism::Solver)
            .is_err());
        let replacement = if state.artifact_sha256.starts_with('0') {
            "1"
        } else {
            "0"
        };
        state.artifact_sha256.replace_range(..1, replacement);
        assert!(state.validate(&manifest, NoesisMechanism::Critic).is_err());
    }

    #[test]
    fn artifact_loader_rejects_hash_tampering_and_bad_input_shapes() {
        let (_, manifest, checkpoint, device) = fixture();
        let manifest_bytes = manifest.to_json_bytes().unwrap();
        let mut corrupt = checkpoint.clone();
        corrupt[0] ^= 0x1;
        assert!(
            LoadedModularNoesis::load_bytes(&manifest_bytes, &corrupt, device.clone()).is_err()
        );
        let loaded = LoadedModularNoesis::load_bytes(&manifest_bytes, &checkpoint, device).unwrap();
        let state = loaded.initialize_state(vec!["a".into()]).unwrap();
        assert!(loaded
            .infer_bounded(&[1], &[0.0; 4], &input(0.1), state, 1, 0.0)
            .is_err());
    }

    #[test]
    fn graph_path_task_schema_requires_its_exact_solver_dimensions() {
        let device = Device::flex();
        let model = ModularNoesisModel::new(
            NoesisMechanism::Solver,
            super::super::graph_path_schema::GRAPH_PATH_OBSERVATION_WIDTH,
            super::super::graph_path_schema::GRAPH_PATH_CANDIDATE_WIDTH,
            super::super::graph_path_schema::GRAPH_PATH_HIDDEN_WIDTH,
            super::super::graph_path_schema::GRAPH_PATH_MESSAGE_WIDTH,
            super::super::graph_path_schema::GRAPH_PATH_OUTPUT_WIDTH,
            &device,
        )
        .unwrap();
        let checkpoint = checkpoint_bytes(&model).unwrap();
        let mut manifest = ModularNoesisManifest::for_model(
            "graph-path-test",
            NoesisMechanism::Solver,
            &model,
            1,
            &checkpoint,
        );
        manifest.task_schema_id =
            Some(super::super::graph_path_schema::GRAPH_PATH_SCHEMA_ID.to_owned());
        assert!(manifest.to_json_bytes().is_ok());
        let mut wrong_width = manifest.clone();
        wrong_width.output_width = 5;
        assert!(wrong_width.to_json_bytes().is_err());
        let mut wrong_hidden = manifest.clone();
        wrong_hidden.hidden_width = 17;
        assert!(wrong_hidden.to_json_bytes().is_err());
        let mut wrong_message = manifest;
        wrong_message.message_width = 8;
        assert!(wrong_message.to_json_bytes().is_err());

        let critic = ModularNoesisModel::new(
            NoesisMechanism::Critic,
            super::super::graph_path_schema::GRAPH_PATH_OBSERVATION_WIDTH,
            super::super::graph_path_schema::GRAPH_PATH_CRITIC_CANDIDATE_WIDTH,
            super::super::graph_path_schema::GRAPH_PATH_HIDDEN_WIDTH,
            super::super::graph_path_schema::GRAPH_PATH_MESSAGE_WIDTH,
            super::super::graph_path_schema::GRAPH_PATH_OUTPUT_WIDTH,
            &device,
        )
        .unwrap();
        let checkpoint = checkpoint_bytes(&critic).unwrap();
        let mut manifest = ModularNoesisManifest::for_model(
            "graph-path-critic-test",
            NoesisMechanism::Critic,
            &critic,
            1,
            &checkpoint,
        );
        manifest.task_schema_id =
            Some(super::super::graph_path_schema::GRAPH_PATH_CRITIC_SCHEMA_ID.to_owned());
        assert!(manifest.to_json_bytes().is_ok());
        let mut wrong_width = manifest.clone();
        wrong_width.candidate_width = 1;
        assert!(wrong_width.to_json_bytes().is_err());
        let mut wrong_role = manifest;
        wrong_role.mechanism = NoesisMechanism::Solver;
        assert!(wrong_role.to_json_bytes().is_err());
    }

    #[test]
    fn graph_path_explorer_schema_requires_candidate_conditioned_dimensions() {
        let device = Device::flex();
        let model = ModularNoesisModel::new(
            NoesisMechanism::Explorer,
            super::super::graph_path_schema::GRAPH_PATH_OBSERVATION_WIDTH,
            super::super::graph_path_schema::GRAPH_PATH_EXPLORER_CANDIDATE_WIDTH,
            super::super::graph_path_schema::GRAPH_PATH_HIDDEN_WIDTH,
            super::super::graph_path_schema::GRAPH_PATH_MESSAGE_WIDTH,
            super::super::graph_path_schema::GRAPH_PATH_OUTPUT_WIDTH,
            &device,
        )
        .unwrap();
        let checkpoint = checkpoint_bytes(&model).unwrap();
        let mut manifest = ModularNoesisManifest::for_model(
            "graph-path-explorer-test",
            NoesisMechanism::Explorer,
            &model,
            1,
            &checkpoint,
        );
        manifest.task_schema_id =
            Some(super::super::graph_path_schema::GRAPH_PATH_EXPLORER_SCHEMA_ID.to_owned());
        assert!(manifest.to_json_bytes().is_ok());
        let mut wrong_width = manifest.clone();
        wrong_width.candidate_width = super::super::graph_path_schema::GRAPH_PATH_CANDIDATE_WIDTH;
        assert!(wrong_width.to_json_bytes().is_err());
        let mut wrong_role = manifest;
        wrong_role.mechanism = NoesisMechanism::Solver;
        assert!(wrong_role.to_json_bytes().is_err());
    }

    #[test]
    fn graph_path_verifier_schema_has_an_advisory_only_artifact_contract() {
        let device = Device::flex();
        let model = ModularNoesisModel::new(
            NoesisMechanism::Verifier,
            super::super::graph_path_schema::GRAPH_PATH_OBSERVATION_WIDTH,
            super::super::graph_path_schema::GRAPH_PATH_VERIFIER_CANDIDATE_WIDTH,
            super::super::graph_path_schema::GRAPH_PATH_HIDDEN_WIDTH,
            super::super::graph_path_schema::GRAPH_PATH_MESSAGE_WIDTH,
            super::super::graph_path_schema::GRAPH_PATH_VERIFIER_CLASS_COUNT,
            &device,
        )
        .unwrap();
        let checkpoint = checkpoint_bytes(&model).unwrap();
        let mut manifest = ModularNoesisManifest::for_model(
            "graph-path-verifier-test",
            NoesisMechanism::Verifier,
            &model,
            1,
            &checkpoint,
        );
        manifest.task_schema_id =
            Some(super::super::graph_path_schema::GRAPH_PATH_VERIFIER_SCHEMA_ID.to_owned());
        assert!(manifest.to_json_bytes().is_ok());
        let mut wrong_width = manifest.clone();
        wrong_width.output_width = super::super::graph_path_schema::GRAPH_PATH_OUTPUT_WIDTH;
        assert!(wrong_width.to_json_bytes().is_err());
        let mut wrong_role = manifest;
        wrong_role.mechanism = NoesisMechanism::Solver;
        assert!(wrong_role.to_json_bytes().is_err());
    }

    #[test]
    fn typed_hypotheses_and_actions_validate_bounds() {
        let hypothesis = TypedHypothesis {
            id: "h-1".into(),
            values: vec![
                StructuredValue::Integer(3),
                StructuredValue::Symbol("blue".into()),
            ],
            confidence: 0.75,
            origin: NoesisMechanism::Solver,
        };
        assert!(hypothesis.validate().is_ok());
        assert!(ReasoningAction::Revise {
            hypothesis_id: "h-1".into(),
            diagnosis_id: "d-1".into(),
        }
        .validate()
        .is_ok());
        assert!(ReasoningAction::Explore {
            strategy_id: "".into(),
        }
        .validate()
        .is_err());
    }

    #[test]
    fn forward_training_and_infer_bounded_keep_f16_attention_finite() {
        use burn::module::{ModuleMapper, Param};

        struct CastModel(FloatDType);
        impl ModuleMapper for CastModel {
            fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
                let dtype = self.0;
                let trainable = param.is_require_grad();
                param.map(|tensor| {
                    let tensor = tensor.cast(dtype).detach();
                    if trainable {
                        tensor.require_grad()
                    } else {
                        tensor
                    }
                })
            }
        }

        let device = Device::flex();
        device.seed(20261230);
        let model = ModularNoesisModel::new(NoesisMechanism::Solver, 4, 2, 4, 2, 3, &device)
            .unwrap()
            .map(&mut CastModel(FloatDType::F16));
        let mask_data = TensorData::new(vec![1.0f32, 0.0, 1.0, 1.0], [2, 2]);
        let output = model
            .forward_training(ModularNoesisTrainInput {
                observation: Tensor::<2>::from_data(
                    TensorData::new(vec![0.5f32; 8], [2, 4]),
                    &device,
                )
                .cast(FloatDType::F16),
                candidate_features: Tensor::<2>::from_data(
                    TensorData::new(vec![0.25f32, -0.25, 0.5, -0.5], [2, 2]),
                    &device,
                )
                .cast(FloatDType::F16),
                attention_mask: Tensor::<2>::from_data(mask_data, &device).cast(FloatDType::F16),
                peer_message: Tensor::<2>::from_data(
                    TensorData::new(vec![0.1f32; 4], [2, 2]),
                    &device,
                )
                .cast(FloatDType::F16),
                latent: Tensor::<2>::zeros([2, 4], &device).cast(FloatDType::F16),
                memory: Tensor::<2>::zeros([1, 4], &device).cast(FloatDType::F16),
                steps: 2,
            })
            .unwrap();
        assert_eq!(output.latent.dtype(), DType::F16);
        assert_eq!(output.memory.dtype(), DType::F16);
        assert_eq!(output.candidate_logits.dtype(), DType::F16);
        assert_eq!(output.control_logits.dtype(), DType::F16);
        for tensor in [
            output.latent.clone(),
            output.memory.clone(),
            output.peer_message.clone(),
            output.candidate_logits.clone(),
            output.diagnosis_logits.clone(),
            output.control_logits.clone(),
            output.halt_probability.clone(),
        ] {
            let values = tensor
                .cast(FloatDType::F32)
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            assert!(values.iter().all(|value| value.is_finite()));
        }

        let (f32_model, manifest, _, eval_device) = fixture();
        let state = f32_model
            .initial_state(&manifest, vec!["n0".into(), "n1".into()])
            .unwrap();
        let infer_input = ModularNoesisInput::new(vec![0.25; 6], vec![0.5, -0.5, 0.1, -0.1])
            .with_candidate(input(0.5).candidate_hypothesis.unwrap());
        let inferred = f32_model
            .infer_bounded(
                &manifest,
                &[1, 0, 1, 1],
                &[0.0; 4],
                &infer_input,
                state,
                2,
                1.0,
                &eval_device,
            )
            .unwrap();
        assert!(inferred
            .candidate_logits
            .iter()
            .chain(&inferred.diagnosis_logits)
            .chain(&inferred.control_logits)
            .all(|value| value.is_finite()));
    }
}
