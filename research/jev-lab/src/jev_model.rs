//! Shared recurrent Jev model foundation for role-specific, independently trained models.
//!
//! The core consumes structured observation features, persistent state, and a
//! bounded peer message. Praxis and Noesis instantiate separate parameter sets
//! and attach different cognitive heads. The model never handles permissions.

use anyhow::{ensure, Result};
use burn::{
    module::Module,
    nn::{Linear, LinearConfig},
    tensor::{activation, Device, Tensor},
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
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
pub struct JevCore {
    observation: Linear,
    transition: Linear,
    communication: Linear,
    observation_width: usize,
    hidden_width: usize,
    message_width: usize,
}

impl JevCore {
    pub fn new(
        observation_width: usize,
        hidden_width: usize,
        message_width: usize,
        device: &Device,
    ) -> Result<Self> {
        ensure!(
            observation_width > 0 && hidden_width > 0 && message_width > 0,
            "Jev core widths must be positive"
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
}

/// TRM-like recursive inference state: a latent computation state `z` and a
/// separately evolving structured candidate `y`. `y` is a task representation,
/// not natural-language tokens. Recursion is always bounded by the caller.
#[derive(Clone, Debug)]
pub struct RecursiveState {
    pub latent_z: Tensor<2>,
    pub candidate_y: Tensor<2>,
}

pub struct RecursiveOutput {
    pub state: RecursiveState,
    pub halt_probability: Tensor<2>,
    pub iterations: usize,
}

#[derive(Module, Debug)]
pub struct RecursiveJevCore {
    pub core: JevCore,
    candidate_update: Linear,
    halt_head: Linear,
}

impl RecursiveJevCore {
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
            core: JevCore::new(observation_width, hidden_width, message_width, device)?,
            candidate_update: LinearConfig::new(observation_width + hidden_width * 2, hidden_width)
                .init(device),
            halt_head: LinearConfig::new(hidden_width * 2, 1).init(device),
        })
    }

    pub fn initial_state(&self, batch: usize, device: &Device) -> Result<RecursiveState> {
        ensure!(batch > 0, "recursive Jev state batch must be nonempty");
        Ok(RecursiveState {
            latent_z: self.core.initial_state(batch, device)?,
            candidate_y: Tensor::zeros([batch, self.core.hidden_width], device),
        })
    }

    pub fn recursive_step(
        &self,
        observation: Tensor<2>,
        state: RecursiveState,
        peer_message: Tensor<2>,
    ) -> Result<(RecursiveState, Tensor<2>)> {
        let latent_z = self
            .core
            .step(observation.clone(), state.latent_z, peer_message)?;
        let candidate_input =
            Tensor::cat(vec![observation, latent_z.clone(), state.candidate_y], 1);
        let candidate_y = self.candidate_update.forward(candidate_input).tanh();
        let halt_input = Tensor::cat(vec![latent_z.clone(), candidate_y.clone()], 1);
        let halt_probability = activation::sigmoid(self.halt_head.forward(halt_input));
        Ok((
            RecursiveState {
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
        mut state: RecursiveState,
        peer_message: Tensor<2>,
        max_iterations: usize,
        halt_threshold: f32,
    ) -> Result<RecursiveOutput> {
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
                return Ok(RecursiveOutput {
                    state,
                    halt_probability: last_halt,
                    iterations: iteration,
                });
            }
        }
        Ok(RecursiveOutput {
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
pub struct FastSlowState {
    pub fast: Tensor<2>,
    pub slow: Tensor<2>,
}

pub struct FastSlowOutput {
    pub state: FastSlowState,
    pub halt_probability: Tensor<2>,
    pub cycles: usize,
}

#[derive(Module, Debug)]
pub struct FastSlowJevCore {
    fast: JevCore,
    slow: JevCore,
    halt_head: Linear,
    hidden_width: usize,
}

impl FastSlowJevCore {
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
            fast: JevCore::new(observation_width, hidden_width, message_width, device)?,
            slow: JevCore::new(hidden_width, hidden_width, hidden_width, device)?,
            halt_head: LinearConfig::new(hidden_width, 1).init(device),
            hidden_width,
        })
    }

    pub fn initial_state(&self, batch: usize, device: &Device) -> Result<FastSlowState> {
        ensure!(batch > 0, "fast/slow Jev state batch must be nonempty");
        Ok(FastSlowState {
            fast: self.fast.initial_state(batch, device)?,
            slow: self.slow.initial_state(batch, device)?,
        })
    }

    pub fn cycle(
        &self,
        observation: Tensor<2>,
        mut state: FastSlowState,
        peer_message: Tensor<2>,
        fast_updates_per_cycle: usize,
    ) -> Result<(FastSlowState, Tensor<2>)> {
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
        mut state: FastSlowState,
        peer_message: Tensor<2>,
        fast_updates_per_cycle: usize,
        max_cycles: usize,
        halt_threshold: f32,
    ) -> Result<FastSlowOutput> {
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
                return Ok(FastSlowOutput {
                    state,
                    halt_probability: last_halt,
                    cycles: cycle,
                });
            }
        }
        Ok(FastSlowOutput {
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

#[derive(Module, Debug)]
pub struct NoesisModel {
    pub core: JevCore,
    pointer_query: Linear,
    pointer_key: Linear,
    reachability_head: Linear,
    criticism_head: Linear,
}

pub struct NoesisOutput {
    pub latent: Tensor<2>,
    /// Pairwise categorical pointer logits `[parent_or_query_node, candidate_node]`.
    pub pointer_logits: Tensor<2>,
    /// One binary logit per candidate/node.
    pub reachability_logits: Tensor<2>,
    /// One error-detection logit per candidate/node.
    pub criticism_logits: Tensor<2>,
}

impl NoesisModel {
    pub fn new(
        observation_width: usize,
        hidden_width: usize,
        message_width: usize,
        device: &Device,
    ) -> Result<Self> {
        Ok(Self {
            core: JevCore::new(observation_width, hidden_width, message_width, device)?,
            pointer_query: LinearConfig::new(hidden_width, hidden_width).init(device),
            pointer_key: LinearConfig::new(hidden_width, hidden_width).init(device),
            reachability_head: LinearConfig::new(hidden_width, 1).init(device),
            criticism_head: LinearConfig::new(hidden_width, 1).init(device),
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
        let latent = self.core.step(observation, state, peer_message)?;
        let query = self.pointer_query.forward(latent.clone());
        let key = self.pointer_key.forward(latent.clone());
        let pointer_logits =
            query.matmul(key.transpose()) / (self.core.hidden_width() as f32).sqrt();
        Ok(NoesisOutput {
            pointer_logits,
            reachability_logits: self.reachability_head.forward(latent.clone()),
            criticism_logits: self.criticism_head.forward(latent.clone()),
            latent,
        })
    }

    pub fn parameter_count(&self) -> usize {
        self.core.parameter_count()
            + self.pointer_query.num_params()
            + self.pointer_key.num_params()
            + self.reachability_head.num_params()
            + self.criticism_head.num_params()
    }
}

#[derive(Module, Debug)]
pub struct PraxisModel {
    pub core: JevCore,
    action_head: Linear,
    value_head: Linear,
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
            core: JevCore::new(observation_width, hidden_width, message_width, device)?,
            action_head: LinearConfig::new(hidden_width, action_count).init(device),
            value_head: LinearConfig::new(hidden_width, 1).init(device),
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
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let model = RecursiveJevCore::new(12, 32, 16, &device).unwrap();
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
        let model = FastSlowJevCore::new(12, 32, 16, &device).unwrap();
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
        let manifest = crate::experiment::CheckpointManifest {
            format_version: crate::experiment::CHECKPOINT_FORMAT_VERSION,
            role: crate::experiment::Role::Noesis,
            architecture_id: "jev_shared_recurrent_v1".into(),
            architecture_revision: "0.1.0".into(),
            parameter_count: noesis.parameter_count(),
            objective: crate::experiment::Objective::PointerSelection,
            dataset: crate::experiment::DatasetProvenance {
                dataset_id: "role-artifact-fixture/v1".into(),
                license: "CC0-1.0".into(),
                train_sha256: "1".repeat(64),
                validation_sha256: "2".repeat(64),
                test_sha256: "3".repeat(64),
                source_revision: None,
            },
            training_limits: crate::experiment::TrainingLimits {
                epochs: 1,
                batch_size: 1,
                learning_rate: 0.001,
                max_updates: 1,
                max_recurrent_steps: 1,
                max_trainable_parameters: 50_000,
                max_cuda_vram_bytes: crate::experiment::CUDA_VRAM_CAP_BYTES,
                seed: 1,
            },
            sha256: format!("{:x}", Sha256::digest(&noesis_bytes)),
        };
        assert!(crate::experiment::publish_manifest(&noesis_path, &manifest).is_ok());
        assert!(noesis_path.with_extension("manifest.json").exists());
        fs::remove_dir_all(root).unwrap();
    }
}
