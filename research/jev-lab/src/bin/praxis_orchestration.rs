//! Outcome-trained Praxis in a bounded task orchestration environment.
//!
//! The environment exposes typed task descriptors, prerequisites, expert and
//! tool availability, resource budgets, stochastic execution, evidence checks,
//! and retry/recovery actions. It uses no LLM and grants no permissions.

use anyhow::{bail, Context, Result};
use burn::{
    module::Module,
    nn::loss::CrossEntropyLossConfig,
    optim::{AdamConfig, GradientsParams},
    store::ModuleRecord,
    tensor::Bytes,
    tensor::{activation, Device, Int, Tensor, TensorData},
};
use clap::{Parser, ValueEnum};
use cogfabric_jev_model::{
    cpu_device,
    praxis_schema::{
        PraxisAction as Action, PraxisObservation, TaskObservation, ACTION_COUNT as ACTIONS,
        ACTION_SCHEMA_ID, EXPERT_COUNT as EXPERTS, INITIAL_BUDGET, MAX_HORIZON as HORIZON,
        OBSERVATION_SCHEMA_ID, OBSERVATION_WIDTH as OBS, TASK_COUNT as TASKS,
    },
    praxis_training_checkpoint::{
        decode_praxis_training_checkpoint, encode_praxis_training_checkpoint,
        PraxisTrainingCheckpointMetadata, CHECKPOINT_FORMAT_VERSION,
    },
    ArtifactManifest, PraxisModel, ARTIFACT_ARCHITECTURE_ID,
};
use rand_chacha::ChaCha8Rng;
use rand_core::{RngCore, SeedableRng};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{fs, path::PathBuf, time::Instant};

const PPO_COLLECTION_BATCH_SIZE: usize = 8;
const PPO_POLICY_CLIP: f32 = 0.2;
const PPO_VALUE_CLIP: f32 = 0.2;
const PPO_VALUE_COEFFICIENT: f32 = 0.3;
const MIN_EXPLAINED_VARIANCE_TARGET_VARIANCE: f32 = 1.0e-4;
const TRAINER_ID: &str = "jev_lab.praxis_orchestration";
const TRAINER_REVISION: &str = "0.1.4";
const TRAINER_EXPERIMENT: &str = "jev_praxis_outcome_orchestration_v9";
const TRAIN_SPLIT_DOMAIN: &[u8] = b"jev-praxis-train-seeds-v1\0";
const VALIDATION_SPLIT_DOMAIN: &[u8] = b"jev-praxis-validation-seeds-v1\0";
const TEST_SPLIT_DOMAIN: &[u8] = b"jev-praxis-test-seeds-v1\0";

#[derive(Parser)]
#[command(
    about = "Outcome-train an Arche-based Praxis policy in a bounded orchestration environment"
)]
struct Args {
    #[arg(long, default_value_t = 128)]
    episodes: usize,
    #[arg(long, default_value_t = 4)]
    epochs: usize,
    #[arg(long, default_value_t = 0.001)]
    learning_rate: f64,
    #[arg(long, default_value_t = 0.01)]
    entropy_coefficient: f64,
    #[arg(long, default_value_t = 0)]
    pretrain_epochs: usize,
    #[arg(long, value_enum, default_value_t = TrainingMode::Outcome)]
    training_mode: TrainingMode,
    #[arg(long, default_value_t = false)]
    curriculum: bool,
    #[arg(long, value_enum, default_value_t = AdvantageMode::Episode)]
    advantage_mode: AdvantageMode,
    #[arg(long, value_enum, default_value_t = PolicyObjective::ActorCritic)]
    objective: PolicyObjective,
    #[arg(long, default_value_t = 4)]
    ppo_epochs: usize,
    #[arg(long, default_value_t = 4)]
    ppo_minibatch_size: usize,
    #[arg(long, default_value_t = 0.02)]
    ppo_target_kl: f32,
    #[arg(long, default_value_t = 73191)]
    seed: u64,
    #[arg(long)]
    output_dir: Option<PathBuf>,
    /// Emit the pinned CPU trainer contract and exit without training.
    #[arg(long)]
    describe: bool,
    /// Emit deterministic split identities for the supported outcome-training profile.
    #[arg(long)]
    prepare_only: bool,
    /// Optional durable job pins checked before training starts.
    #[arg(long)]
    expected_dataset_sha256: Option<String>,
    #[arg(long)]
    expected_train_split_sha256: Option<String>,
    #[arg(long)]
    expected_validation_split_sha256: Option<String>,
    #[arg(long)]
    expected_test_split_sha256: Option<String>,
    /// Durable job identity required when saving or restoring optimizer state.
    #[arg(long)]
    training_job_id: Option<String>,
    #[arg(long)]
    training_job_spec_sha256: Option<String>,
    #[arg(long)]
    training_runner_sha256: Option<String>,
    #[arg(long)]
    checkpoint_state: Option<PathBuf>,
    #[arg(long)]
    resume_state: Option<PathBuf>,
    /// Permit a pre-created empty private output directory from the Rust job supervisor.
    #[arg(long)]
    allow_existing_output: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
enum AdvantageMode {
    None,
    #[default]
    Episode,
    Batch,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
enum PolicyObjective {
    Reinforce,
    #[default]
    ActorCritic,
    Ppo,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
enum TrainingMode {
    #[default]
    Outcome,
    BehaviorCloning,
    Dagger,
}

#[derive(Clone, Debug)]
struct Task {
    kind: usize,
    difficulty: f32,
    uncertainty: f32,
    tool_available: bool,
    dependency: Option<usize>,
    expert: Option<usize>,
    outcome: Option<bool>,
    verification_completed: bool,
    attempts: u8,
    tool_used: bool,
    verified: bool,
}

#[derive(Clone, Debug)]
struct Environment {
    tasks: [Task; TASKS],
    decomposed: bool,
    allocated_slots: u8,
    compute_left: u8,
    budget: u8,
    tool_calls_left: u8,
    active: usize,
    evidence: u8,
    invalid_actions: u8,
    terminal: bool,
    success: bool,
    total_cost: u8,
    rng: ChaCha8Rng,
}

impl Environment {
    fn new(seed: u64) -> Self {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let task = |rng: &mut ChaCha8Rng, kind: usize, dependency| Task {
            kind,
            difficulty: 0.2 + (rng.next_u32() % 700) as f32 / 1000.0,
            uncertainty: 0.15 + (rng.next_u32() % 750) as f32 / 1000.0,
            tool_available: rng.next_u32().is_multiple_of(2),
            dependency,
            expert: None,
            outcome: None,
            verification_completed: false,
            attempts: 0,
            tool_used: false,
            verified: false,
        };
        let dependency = (rng.next_u32() % 2 == 0).then_some(0);
        let first_kind = rng.next_u32() as usize % EXPERTS;
        let second_kind = rng.next_u32() as usize % EXPERTS;
        let tasks = [
            task(&mut rng, first_kind, None),
            task(&mut rng, second_kind, dependency),
        ];
        Self {
            tasks,
            decomposed: false,
            allocated_slots: 0,
            compute_left: 0,
            budget: INITIAL_BUDGET,
            tool_calls_left: 2,
            active: 0,
            evidence: 0,
            invalid_actions: 0,
            terminal: false,
            success: false,
            total_cost: 0,
            rng,
        }
    }

    fn select_active(&mut self) {
        if let Some(index) = (0..TASKS).find(|index| self.task_can_progress(*index)) {
            self.active = index;
        }
    }

    fn task_can_progress(&self, index: usize) -> bool {
        let task = &self.tasks[index];
        !task.verified
            && task
                .dependency
                .is_none_or(|dependency| self.tasks[dependency].verified)
            && !(task.outcome == Some(false) && task.attempts >= 2 && task.verification_completed)
    }

    fn observation(&self) -> Vec<f32> {
        let current = &self.tasks[self.active];
        PraxisObservation {
            decomposed: self.decomposed,
            allocated_slots: self.allocated_slots,
            compute_left: self.compute_left,
            budget: self.budget,
            tool_calls_left: self.tool_calls_left,
            evidence_count: self.evidence,
            active_task: self.active,
            invalid_actions: self.invalid_actions,
            verified_tasks: self.tasks.iter().filter(|task| task.verified).count() as u8,
            failed_tasks: self
                .tasks
                .iter()
                .filter(|task| task.outcome == Some(false))
                .count() as u8,
            active_expert: current.expert,
            active_outcome: match current.outcome {
                None => 1.0,
                Some(false) => -1.0,
                Some(true) => 0.5,
            },
            active_attempts: current.attempts,
            active_tool_used: current.tool_used,
            active_verification_completed: current.verification_completed,
            tasks: std::array::from_fn(|index| {
                let task = &self.tasks[index];
                TaskObservation {
                    required_expert: task.kind,
                    difficulty: task.difficulty,
                    uncertainty: task.uncertainty,
                    tool_available: task.tool_available,
                    verified: task.verified,
                    dependency: task.dependency,
                }
            }),
        }
        .encode()
        .expect("simulator state satisfies the versioned Praxis observation contract")
        .to_vec()
    }

    fn valid_actions(&self) -> Vec<usize> {
        if self.terminal {
            return vec![Action::Stop as usize];
        }
        let mut valid = Vec::new();
        let task = &self.tasks[self.active];
        if !self.decomposed {
            valid.push(Action::Decompose as usize);
        }
        if self.decomposed && !task.verified && task.outcome.is_none() {
            if task.expert.is_none() {
                valid.extend(1..=3);
            }
            if self.compute_left == 0 && self.budget >= 1 {
                valid.push(Action::AllocateSmall as usize);
            }
            if self.compute_left == 0 && self.budget >= 2 {
                valid.push(Action::AllocateLarge as usize);
            }
            if task.tool_available
                && !task.tool_used
                && self.tool_calls_left > 0
                && self.budget > 0
                && task.uncertainty > 0.25
            {
                valid.push(Action::UseTool as usize);
            }
            if task.expert.is_some()
                && self.compute_left > 0
                && self.budget > 0
                && task.attempts < 2
            {
                valid.push(Action::Execute as usize);
            }
        }
        if task.outcome.is_some() && !task.verification_completed && self.budget > 0 {
            valid.push(Action::Verify as usize);
        }
        if task.outcome == Some(false)
            && task.verification_completed
            && task.attempts < 2
            && self.budget > 1
        {
            valid.push(Action::Recover as usize);
        }
        if (0..TASKS).any(|index| index != self.active && self.task_can_progress(index)) {
            valid.push(Action::SelectOtherTask as usize);
        }
        valid.push(Action::Stop as usize);
        valid.sort_unstable();
        valid.dedup();
        valid
    }

    fn step(&mut self, action: Action) -> f32 {
        if self.terminal {
            return 0.0;
        }
        let index = action as usize;
        if !self.valid_actions().contains(&index) {
            self.invalid_actions = self.invalid_actions.saturating_add(1);
            return -0.08;
        }
        let task = &mut self.tasks[self.active];
        match action {
            Action::Decompose => {
                self.decomposed = true;
                -0.01
            }
            Action::RouteExpert0 | Action::RouteExpert1 | Action::RouteExpert2 => {
                task.expert = Some(index - Action::RouteExpert0 as usize);
                -0.005
            }
            Action::AllocateSmall | Action::AllocateLarge => {
                let slots = if action == Action::AllocateSmall {
                    2
                } else {
                    4
                };
                let cost = if slots == 2 { 1 } else { 2 };
                self.allocated_slots = slots;
                self.compute_left = slots;
                Self::spend(&mut self.budget, &mut self.total_cost, cost);
                -0.015
            }
            Action::UseTool => {
                self.tool_calls_left -= 1;
                task.uncertainty = (task.uncertainty - 0.42).max(0.08);
                task.tool_used = true;
                Self::spend(&mut self.budget, &mut self.total_cost, 1);
                -0.025
            }
            Action::Execute => {
                let expert = task.expert.unwrap_or(usize::MAX);
                let match_quality = if expert == task.kind { 0.76 } else { 0.31 };
                let tool_bonus = if task.tool_used && task.tool_available {
                    0.12
                } else {
                    0.0
                };
                let probability =
                    (match_quality - task.difficulty * 0.28 - task.uncertainty * 0.16 + tool_bonus)
                        .clamp(0.08, 0.94);
                let draw = (self.rng.next_u32() >> 8) as f32 / (1_u32 << 24) as f32;
                task.outcome = Some(draw < probability);
                task.attempts += 1;
                self.compute_left -= 1;
                Self::spend(&mut self.budget, &mut self.total_cost, 1);
                -0.04
            }
            Action::Verify => {
                Self::spend(&mut self.budget, &mut self.total_cost, 1);
                task.verification_completed = true;
                if task.outcome == Some(true) {
                    task.verified = true;
                    self.evidence += 1;
                    self.select_active();
                    0.3
                } else {
                    -0.12
                }
            }
            Action::Recover => {
                task.outcome = None;
                task.verification_completed = false;
                task.expert = None;
                task.uncertainty = (task.uncertainty - 0.08).max(0.05);
                Self::spend(&mut self.budget, &mut self.total_cost, 1);
                -0.04
            }
            Action::SelectOtherTask => {
                if let Some(next) = self.tasks.iter().enumerate().find_map(|(index, _)| {
                    (index != self.active && self.task_can_progress(index)).then_some(index)
                }) {
                    self.active = next;
                    -0.01
                } else {
                    self.invalid_actions = self.invalid_actions.saturating_add(1);
                    -0.08
                }
            }
            Action::Stop => {
                self.terminal = true;
                self.success = self.tasks.iter().all(|task| task.verified);
                self.finish_reward()
            }
        }
    }

    fn spend(budget: &mut u8, total_cost: &mut u8, cost: u8) {
        *budget = budget.saturating_sub(cost);
        *total_cost = total_cost.saturating_add(cost);
    }

    fn finish_reward(&mut self) -> f32 {
        let verified = self.tasks.iter().filter(|task| task.verified).count() as f32;
        self.success = verified as usize == TASKS;
        (if self.success {
            1.0 + verified / TASKS as f32 * 0.25
        } else {
            verified / TASKS as f32 * 0.45 - (1.0 - verified / TASKS as f32) * 0.45
        }) + self.budget as f32 / INITIAL_BUDGET as f32 * 0.15
            - self.invalid_actions as f32 * 0.03
    }

    fn done(&self) -> bool {
        self.terminal || self.tasks.iter().all(|task| task.verified) || self.budget == 0
    }
}

#[derive(Clone)]
struct StepRecord {
    observation: Vec<f32>,
    valid: Vec<usize>,
    action: usize,
    reward: f32,
    value_estimate: f32,
    old_log_probability: f32,
}

struct TrainingEpisode {
    records: Vec<StepRecord>,
    returns: Vec<f32>,
    advantages: Vec<f32>,
}

#[derive(Clone)]
struct ImitationStep {
    observation: Vec<f32>,
    valid: Vec<usize>,
    executed_action: usize,
    teacher_action: usize,
}

struct DaggerEpisode {
    steps: Vec<ImitationStep>,
    result: EpisodeResult,
}

#[derive(Clone, Copy, Default)]
struct PpoUpdateStats {
    samples: usize,
    approx_kl: f64,
    clip_fraction: f64,
    entropy: f64,
    explained_variance: Option<f64>,
}

#[derive(Default)]
struct PpoMetrics {
    collections: usize,
    epochs_completed: usize,
    early_stops: usize,
    updates: usize,
    samples: usize,
    approx_kl_sum: f64,
    clip_fraction_sum: f64,
    entropy_sum: f64,
    explained_variance_sum: f64,
    explained_variance_updates: usize,
}

#[derive(Default)]
struct DaggerMetrics {
    iterations: usize,
    visited_states: usize,
    teacher_disagreements: usize,
    updates: usize,
    episodes: usize,
    successful_episodes: usize,
    reward_sum: f64,
}

impl PpoMetrics {
    fn record(&mut self, stats: PpoUpdateStats) {
        if stats.samples == 0 {
            return;
        }
        self.updates += 1;
        self.samples += stats.samples;
        self.approx_kl_sum += stats.approx_kl;
        self.clip_fraction_sum += stats.clip_fraction;
        self.entropy_sum += stats.entropy;
        if let Some(explained_variance) = stats.explained_variance {
            self.explained_variance_sum += explained_variance;
            self.explained_variance_updates += 1;
        }
    }

    fn average(&self, sum: f64) -> Option<f64> {
        (self.updates > 0).then(|| sum / self.updates as f64)
    }

    fn average_explained_variance(&self) -> Option<f64> {
        (self.explained_variance_updates > 0)
            .then(|| self.explained_variance_sum / self.explained_variance_updates as f64)
    }
}

#[derive(Clone)]
struct EpisodeResult {
    reward: f32,
    success: bool,
    steps: usize,
    cost: u8,
    invalid_actions: u8,
}

#[derive(Serialize)]
struct Report {
    experiment: &'static str,
    status: &'static str,
    objective: &'static str,
    training_mode: &'static str,
    curriculum: bool,
    behavior_cloning_updates: usize,
    dagger_updates: usize,
    dagger_iterations: usize,
    dagger_visited_states: usize,
    dagger_policy_teacher_disagreement: Option<f64>,
    dagger_collection_success: Option<f64>,
    dagger_collection_mean_reward: Option<f64>,
    imitation_data_sha256: Option<String>,
    supervised_update_budget: Option<usize>,
    optimizer: &'static str,
    evaluation_protocol: &'static str,
    seed: u64,
    train_episodes: usize,
    evaluation_episodes: usize,
    validation_episodes: usize,
    test_episodes: usize,
    validation_greedy_success: f64,
    test_greedy_success: f64,
    parameter_count: usize,
    optimizer_updates: usize,
    pretrain_epochs: usize,
    ppo_epochs_requested: usize,
    ppo_minibatch_size: usize,
    ppo_collection_batches: usize,
    ppo_epochs_completed: usize,
    ppo_early_stops: usize,
    ppo_approx_kl: Option<f64>,
    ppo_clip_fraction: Option<f64>,
    ppo_entropy: Option<f64>,
    ppo_explained_variance: Option<f64>,
    learned_sampled_success: f64,
    learned_sampled_mean_reward: f64,
    learned_greedy_success: f64,
    learned_greedy_mean_reward: f64,
    heuristic_success: f64,
    heuristic_mean_reward: f64,
    random_success: f64,
    random_mean_reward: f64,
    finite_plan_oracle_utility: f64,
    mean_steps: f64,
    mean_resource_cost: f64,
    mean_invalid_actions: f64,
    dataset_sha256: String,
    dataset_identities: PraxisDatasetIdentities,
    training_millis: u128,
    peak_rss_kib: Option<u64>,
    caveat: &'static str,
}

#[derive(Clone, Debug, Serialize)]
struct PraxisDatasetIdentities {
    generator_id: &'static str,
    generator_revision: &'static str,
    train_split_sha256: String,
    validation_split_sha256: String,
    test_split_sha256: String,
    dataset_sha256: String,
}

#[derive(Serialize)]
struct PraxisDatasetPreparationReport {
    format_version: u16,
    experiment: &'static str,
    trainer_id: &'static str,
    trainer_revision: &'static str,
    architecture_id: &'static str,
    architecture_revision: &'static str,
    observation_schema_id: &'static str,
    action_schema_id: &'static str,
    role: &'static str,
    training_mode: &'static str,
    objective: &'static str,
    curriculum: bool,
    pretrain_epochs: usize,
    seed: u64,
    train_episodes: usize,
    validation_episodes: usize,
    test_episodes: usize,
    epochs: usize,
    learning_rate_micros: u32,
    max_optimizer_updates: usize,
    parameter_count: usize,
    dataset_identities: PraxisDatasetIdentities,
}

fn update_environment_identity(digest: &mut Sha256, environment: &Environment) {
    for task in &environment.tasks {
        digest.update((task.kind as u64).to_le_bytes());
        digest.update(task.difficulty.to_bits().to_le_bytes());
        digest.update(task.uncertainty.to_bits().to_le_bytes());
        digest.update([task.tool_available as u8]);
        digest.update([task.dependency.map_or(u8::MAX, |value| value as u8)]);
    }
}

fn split_hash(domain: &[u8], seed: u64, count: usize, epochs: usize, curriculum: bool) -> String {
    let mut digest = Sha256::new();
    digest.update(domain);
    digest.update(seed.to_le_bytes());
    digest.update((count as u64).to_le_bytes());
    digest.update((epochs as u64).to_le_bytes());
    digest.update([curriculum as u8]);
    match domain {
        TRAIN_SPLIT_DOMAIN => {
            for epoch in 0..epochs {
                for episode in 0..count {
                    let episode_seed = derive_seed(seed, epoch, episode);
                    update_environment_identity(
                        &mut digest,
                        &training_environment(episode_seed, epoch, epochs, curriculum),
                    );
                }
            }
        }
        VALIDATION_SPLIT_DOMAIN | TEST_SPLIT_DOMAIN => {
            for index in 0..count {
                let namespace = if domain == VALIDATION_SPLIT_DOMAIN {
                    0x5641_4c49_4441_5445
                } else {
                    0x5445_5354_0000_0001
                };
                let evaluation_seed = derive_seed(seed ^ namespace, 0, index);
                update_environment_identity(&mut digest, &Environment::new(evaluation_seed));
            }
        }
        _ => unreachable!("Praxis split hash uses a fixed domain"),
    }
    format!("{:x}", digest.finalize())
}

fn dataset_identities(
    seed: u64,
    train_episodes: usize,
    validation_episodes: usize,
    test_episodes: usize,
    epochs: usize,
    curriculum: bool,
) -> PraxisDatasetIdentities {
    let train_split_sha256 =
        split_hash(TRAIN_SPLIT_DOMAIN, seed, train_episodes, epochs, curriculum);
    let validation_split_sha256 = split_hash(
        VALIDATION_SPLIT_DOMAIN,
        seed,
        validation_episodes,
        epochs,
        false,
    );
    let test_split_sha256 = split_hash(TEST_SPLIT_DOMAIN, seed, test_episodes, epochs, false);
    let mut digest = Sha256::new();
    digest.update(b"jev-praxis-dataset-v1\0");
    digest.update(train_split_sha256.as_bytes());
    digest.update(validation_split_sha256.as_bytes());
    digest.update(test_split_sha256.as_bytes());
    PraxisDatasetIdentities {
        generator_id: "jev_lab.praxis_orchestration_environment",
        generator_revision: "1",
        train_split_sha256,
        validation_split_sha256,
        test_split_sha256,
        dataset_sha256: format!("{:x}", digest.finalize()),
    }
}

fn learning_rate_micros(learning_rate: f64) -> Result<u32> {
    let scaled = learning_rate * 1_000_000.0;
    if !scaled.is_finite() || !(10.0..=50_000.0).contains(&scaled) {
        bail!("Praxis learning rate cannot be represented in the bounded job contract")
    }
    let rounded = scaled.round();
    if (scaled - rounded).abs() >= 0.001 {
        bail!("Praxis learning rate must have at most six decimal places")
    }
    Ok(rounded as u32)
}

fn praxis_parameter_count() -> Result<usize> {
    Ok(PraxisModel::new(OBS, 64, 12, ACTIONS, &cpu_device())?.parameter_count())
}

fn prepare_praxis_dataset(args: &Args) -> Result<PraxisDatasetPreparationReport> {
    anyhow::ensure!(
        args.training_mode == TrainingMode::Outcome
            && args.objective == PolicyObjective::ActorCritic
            && !args.curriculum
            && args.pretrain_epochs == 0,
        "Praxis durable preparation supports outcome actor-critic without curriculum or pretraining"
    );
    anyhow::ensure!(
        (16..=4096).contains(&args.episodes)
            && (1..=100).contains(&args.epochs)
            && args.epochs.saturating_mul(args.episodes) <= 20_000,
        "Praxis preparation exceeds the durable episode or update budget"
    );
    let validation_episodes = args.episodes.min(256) / 2;
    let test_episodes = args.episodes.min(256) - validation_episodes;
    let updates = args
        .epochs
        .checked_mul(args.episodes)
        .ok_or_else(|| anyhow::anyhow!("Praxis optimizer update budget overflow"))?;
    Ok(PraxisDatasetPreparationReport {
        format_version: 1,
        experiment: "jev_praxis_outcome_orchestration_dataset_preparation_v1",
        trainer_id: TRAINER_ID,
        trainer_revision: TRAINER_REVISION,
        architecture_id: ARTIFACT_ARCHITECTURE_ID,
        architecture_revision: "2",
        observation_schema_id: OBSERVATION_SCHEMA_ID,
        action_schema_id: ACTION_SCHEMA_ID,
        role: "praxis",
        training_mode: "outcome",
        objective: "actor_critic",
        curriculum: false,
        pretrain_epochs: 0,
        seed: args.seed,
        train_episodes: args.episodes,
        validation_episodes,
        test_episodes,
        epochs: args.epochs,
        learning_rate_micros: learning_rate_micros(args.learning_rate)?,
        max_optimizer_updates: updates,
        parameter_count: praxis_parameter_count()?,
        dataset_identities: dataset_identities(
            args.seed,
            args.episodes,
            validation_episodes,
            test_episodes,
            args.epochs,
            false,
        ),
    })
}

fn validate_expected_dataset_pins(args: &Args, identities: &PraxisDatasetIdentities) -> Result<()> {
    let pins = [
        args.expected_dataset_sha256.as_deref(),
        args.expected_train_split_sha256.as_deref(),
        args.expected_validation_split_sha256.as_deref(),
        args.expected_test_split_sha256.as_deref(),
    ];
    anyhow::ensure!(
        pins.iter().all(Option::is_some) || pins.iter().all(Option::is_none),
        "Durable dataset pins must be supplied together"
    );
    if pins[0].is_some() {
        anyhow::ensure!(
            pins[0] == Some(identities.dataset_sha256.as_str())
                && pins[1] == Some(identities.train_split_sha256.as_str())
                && pins[2] == Some(identities.validation_split_sha256.as_str())
                && pins[3] == Some(identities.test_split_sha256.as_str()),
            "Praxis procedural dataset identities do not match the durable job pins"
        );
    }
    Ok(())
}

fn is_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn read_checkpoint_state(path: &std::path::Path) -> Result<Vec<u8>> {
    use std::{io::Read, os::unix::fs::OpenOptionsExt};
    let metadata = fs::symlink_metadata(path)?;
    anyhow::ensure!(
        metadata.is_file()
            && !metadata.file_type().is_symlink()
            && metadata.len() > 0
            && metadata.len()
                <= cogfabric_jev_model::praxis_training_checkpoint::MAX_CHECKPOINT_STATE_BYTES
                    as u64,
        "Praxis checkpoint file is outside its bounds"
    );
    let mut file = fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW)
        .open(path)?;
    let mut bytes = Vec::with_capacity(metadata.len() as usize);
    file.by_ref()
        .take(
            cogfabric_jev_model::praxis_training_checkpoint::MAX_CHECKPOINT_STATE_BYTES as u64 + 1,
        )
        .read_to_end(&mut bytes)?;
    anyhow::ensure!(
        bytes.len() as u64 == metadata.len(),
        "Praxis checkpoint changed while read"
    );
    Ok(bytes)
}

fn write_training_checkpoint(
    path: &std::path::Path,
    args: &Args,
    identities: &PraxisDatasetIdentities,
    completed_updates: usize,
    model: &PraxisModel,
    optimizer: &burn::optim::ModuleOptimizer,
) -> Result<()> {
    use std::{io::Write, os::unix::fs::OpenOptionsExt};
    let job_id = args
        .training_job_id
        .as_deref()
        .context("missing durable Praxis job ID")?;
    let job_spec_sha256 = args
        .training_job_spec_sha256
        .as_deref()
        .context("missing durable Praxis job digest")?;
    let runner_sha256 = args
        .training_runner_sha256
        .as_deref()
        .context("missing Praxis runner digest")?;
    let model_state = model.clone().into_record().into_bytes()?.to_vec();
    let optimizer_state = optimizer.clone().into_bytes()?.to_vec();
    let episodes = u32::try_from(args.episodes)?;
    let completed_updates = u32::try_from(completed_updates)?;
    let completed_epoch = completed_updates / episodes;
    let next_episode = completed_updates % episodes;
    let metadata = PraxisTrainingCheckpointMetadata {
        format_version: CHECKPOINT_FORMAT_VERSION,
        job_id: job_id.into(),
        job_spec_sha256: job_spec_sha256.into(),
        runner_sha256: runner_sha256.into(),
        trainer_id: TRAINER_ID.into(),
        trainer_revision: TRAINER_REVISION.into(),
        architecture_id: ARTIFACT_ARCHITECTURE_ID.into(),
        architecture_revision: "2".into(),
        seed: args.seed,
        episodes,
        epochs: u32::try_from(args.epochs)?,
        learning_rate_bits: args.learning_rate.to_bits(),
        dataset_sha256: identities.dataset_sha256.clone(),
        train_split_sha256: identities.train_split_sha256.clone(),
        validation_split_sha256: identities.validation_split_sha256.clone(),
        test_split_sha256: identities.test_split_sha256.clone(),
        completed_updates,
        completed_epoch,
        next_episode,
        planned_updates: episodes * u32::try_from(args.epochs)?,
        model_state_sha256: format!("{:x}", Sha256::digest(&model_state)),
        optimizer_state_sha256: format!("{:x}", Sha256::digest(&optimizer_state)),
    };
    let bytes = encode_praxis_training_checkpoint(&metadata, &model_state, &optimizer_state)?;
    let parent = path
        .parent()
        .context("Praxis checkpoint has no parent directory")?;
    let parent_metadata = fs::symlink_metadata(parent)?;
    anyhow::ensure!(
        parent_metadata.is_dir() && !parent_metadata.file_type().is_symlink(),
        "Praxis checkpoint parent must be a real directory"
    );
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .context("invalid Praxis checkpoint filename")?;
    let temporary = parent.join(format!(".{name}-{}.tmp", uuid::Uuid::new_v4()));
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW)
        .open(&temporary)?;
    file.write_all(&bytes)?;
    file.sync_all()?;
    drop(file);
    if let Err(error) = fs::rename(&temporary, path) {
        let _ = fs::remove_file(&temporary);
        return Err(error.into());
    }
    fs::File::open(parent)?.sync_all()?;
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    if args.describe {
        #[derive(Serialize)]
        struct Descriptor {
            format_version: u16,
            trainer_id: &'static str,
            trainer_revision: &'static str,
            architecture_id: &'static str,
            architecture_revision: &'static str,
            role: &'static str,
            device: &'static str,
            observation_width: usize,
            observation_schema_id: &'static str,
            hidden_width: usize,
            message_width: usize,
            action_count: usize,
            action_schema_id: &'static str,
            parameter_count: usize,
            max_episodes: usize,
            max_epochs: usize,
            max_optimizer_updates: usize,
            supports_prepare_only: bool,
        }
        println!(
            "{}",
            serde_json::to_string_pretty(&Descriptor {
                format_version: 1,
                trainer_id: TRAINER_ID,
                trainer_revision: TRAINER_REVISION,
                architecture_id: ARTIFACT_ARCHITECTURE_ID,
                architecture_revision: "2",
                role: "praxis",
                device: "cpu",
                observation_width: OBS,
                observation_schema_id: OBSERVATION_SCHEMA_ID,
                hidden_width: 64,
                message_width: 12,
                action_count: ACTIONS,
                action_schema_id: ACTION_SCHEMA_ID,
                parameter_count: praxis_parameter_count()?,
                max_episodes: 4096,
                max_epochs: 100,
                max_optimizer_updates: 20_000,
                supports_prepare_only: true,
            })?
        );
        return Ok(());
    }
    if !(16..=4096).contains(&args.episodes)
        || args.epochs > 100
        || (args.epochs == 0 && args.pretrain_epochs == 0)
        || !(0.00001..=0.05).contains(&args.learning_rate)
        || !(0.0..=0.1).contains(&args.entropy_coefficient)
        || args.pretrain_epochs > 100
        || args.learning_rate == 0.0
        || args.ppo_epochs == 0
        || args.ppo_epochs > 10
        || args.ppo_minibatch_size == 0
        || args.ppo_minibatch_size > PPO_COLLECTION_BATCH_SIZE
        || !(0.001..=0.1).contains(&args.ppo_target_kl)
    {
        bail!("Praxis orchestration run exceeds supported bounds");
    }
    if args.training_mode == TrainingMode::Dagger && (args.pretrain_epochs == 0 || args.epochs == 0)
    {
        bail!(
            "DAgger requires a behavior-cloning warm start and at least one collection iteration"
        );
    }
    if let Some(directory) = args.output_dir.as_ref().filter(|path| path.exists()) {
        anyhow::ensure!(
            args.allow_existing_output,
            "refusing to overwrite experiment output"
        );
        let metadata = fs::symlink_metadata(directory)?;
        anyhow::ensure!(
            metadata.is_dir() && !metadata.file_type().is_symlink(),
            "existing experiment output must be a real directory"
        );
        anyhow::ensure!(
            fs::read_dir(directory)?.next().is_none(),
            "existing experiment output directory must be empty"
        );
    }
    if args.prepare_only {
        let report = prepare_praxis_dataset(&args)?;
        validate_expected_dataset_pins(&args, &report.dataset_identities)?;
        let bytes = serde_json::to_vec_pretty(&report)?;
        if let Some(directory) = args.output_dir {
            fs::create_dir(&directory)?;
            let report_path = directory.join("preparation.json");
            use std::os::unix::fs::OpenOptionsExt;
            let mut file = fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .custom_flags(libc::O_NOFOLLOW)
                .open(report_path)?;
            use std::io::Write;
            file.write_all(&bytes)?;
            file.sync_all()?;
            fs::File::open(directory)?.sync_all()?;
        }
        println!("{}", String::from_utf8(bytes)?);
        return Ok(());
    }
    let evaluation_count = args.episodes.min(256);
    let dataset_identities = dataset_identities(
        args.seed,
        args.episodes,
        evaluation_count / 2,
        evaluation_count - evaluation_count / 2,
        args.epochs,
        args.curriculum,
    );
    validate_expected_dataset_pins(&args, &dataset_identities)?;
    let durable_pins = [
        args.training_job_id.as_deref(),
        args.training_job_spec_sha256.as_deref(),
        args.training_runner_sha256.as_deref(),
        args.checkpoint_state.as_ref().map(|_| "checkpoint"),
    ];
    anyhow::ensure!(
        durable_pins.iter().all(Option::is_some) || durable_pins.iter().all(Option::is_none),
        "Praxis checkpoint identity and destination must be supplied together"
    );
    anyhow::ensure!(
        args.resume_state.is_none() || args.checkpoint_state.is_some(),
        "Praxis resume requires an active checkpoint destination"
    );
    if args.checkpoint_state.is_some() {
        anyhow::ensure!(
            args.training_mode == TrainingMode::Outcome
                && args.objective == PolicyObjective::ActorCritic
                && !args.curriculum
                && args.pretrain_epochs == 0
                && args.advantage_mode == AdvantageMode::Episode
                && args
                    .training_job_id
                    .as_deref()
                    .is_some_and(|id| uuid::Uuid::parse_str(id).is_ok())
                && args
                    .training_job_spec_sha256
                    .as_deref()
                    .is_some_and(is_sha256)
                && args
                    .training_runner_sha256
                    .as_deref()
                    .is_some_and(is_sha256),
            "Durable Praxis checkpoints support only the pinned outcome actor-critic profile"
        );
    }
    let device = cpu_device();
    device.seed(args.seed);
    let train_device = device.clone().autodiff();
    let mut model = PraxisModel::new(OBS, 64, 12, ACTIONS, &train_device)?;
    let mut optimizer = AdamConfig::new().init();
    let mut resume_epoch = 0usize;
    let mut resume_episode = 0usize;
    let mut resume_updates = 0usize;
    if let Some(path) = &args.resume_state {
        let bytes = read_checkpoint_state(path)?;
        let checkpoint = decode_praxis_training_checkpoint(&bytes)?;
        let metadata = &checkpoint.metadata;
        anyhow::ensure!(
            Some(metadata.job_id.as_str()) == args.training_job_id.as_deref()
                && Some(metadata.job_spec_sha256.as_str())
                    == args.training_job_spec_sha256.as_deref()
                && Some(metadata.runner_sha256.as_str()) == args.training_runner_sha256.as_deref()
                && metadata.trainer_revision == TRAINER_REVISION
                && metadata.architecture_id == ARTIFACT_ARCHITECTURE_ID
                && metadata.architecture_revision == "2"
                && metadata.seed == args.seed
                && metadata.episodes == args.episodes as u32
                && metadata.epochs == args.epochs as u32
                && metadata.learning_rate_bits == args.learning_rate.to_bits()
                && metadata.dataset_sha256 == dataset_identities.dataset_sha256
                && metadata.train_split_sha256 == dataset_identities.train_split_sha256
                && metadata.validation_split_sha256 == dataset_identities.validation_split_sha256
                && metadata.test_split_sha256 == dataset_identities.test_split_sha256,
            "Praxis checkpoint does not match the requested durable job"
        );
        model = model.try_load_record(ModuleRecord::from_bytes(Bytes::from_bytes_vec(
            checkpoint.model_state,
        ))?)?;
        optimizer = optimizer.from_bytes(Bytes::from_bytes_vec(checkpoint.optimizer_state))?;
        resume_epoch = metadata.completed_epoch as usize;
        resume_episode = metadata.next_episode as usize;
        resume_updates = metadata.completed_updates as usize;
    }
    let ce = CrossEntropyLossConfig::new().init(&train_device);
    let training_start = Instant::now();
    let mut updates = resume_updates;
    let mut behavior_cloning_updates = 0;
    let mut dagger_metrics = DaggerMetrics::default();
    let mut imitation_digest = Sha256::new();
    let mut ppo_metrics = PpoMetrics::default();
    for epoch in 0..args.pretrain_epochs {
        for episode_index in 0..args.episodes {
            let seed = derive_seed(args.seed ^ 0x4845_5552_5052_4554, epoch, episode_index);
            let (records, _) = rollout_heuristic(training_environment(
                seed,
                epoch,
                args.pretrain_epochs + args.epochs,
                args.curriculum,
            ));
            if records.is_empty() {
                continue;
            }
            for record in &records {
                update_imitation_digest(
                    &mut imitation_digest,
                    &ImitationStep {
                        observation: record.observation.clone(),
                        valid: record.valid.clone(),
                        executed_action: record.action,
                        teacher_action: record.action,
                    },
                );
            }
            let mut state = model.core.initial_state(1, &train_device)?;
            let mut total_loss = None;
            for record in &records {
                let output = model.forward(
                    Tensor::from_data(
                        TensorData::new(record.observation.clone(), [1, OBS]),
                        &train_device,
                    ),
                    state,
                    Tensor::zeros([1, 12], &train_device),
                )?;
                state = output.latent.clone();
                let logits = apply_action_mask(output.action_logits, &record.valid, &train_device);
                let label = Tensor::<1, Int>::from_data(
                    TensorData::new(vec![record.action as i32], [1]),
                    &train_device,
                );
                let loss = ce.forward(logits, label).mean();
                total_loss = Some(match total_loss {
                    Some(acc) => acc + loss,
                    None => loss,
                });
            }
            let loss =
                total_loss.context("empty heuristic pretraining loss")? / records.len() as f32;
            let gradients = GradientsParams::from_grads(loss.backward(), &model);
            model = optimizer.step(args.learning_rate, model, gradients);
            updates += 1;
            behavior_cloning_updates += 1;
        }
    }
    if args.training_mode == TrainingMode::BehaviorCloning {
        for epoch in 0..args.epochs {
            for episode_index in 0..args.episodes {
                let seed = derive_seed(args.seed ^ 0x4243_4c20_5452_4149, epoch, episode_index);
                let (records, _) = rollout_heuristic(training_environment(
                    seed,
                    args.pretrain_epochs + epoch,
                    args.pretrain_epochs + args.epochs,
                    args.curriculum,
                ));
                let steps = teacher_imitation_steps(records);
                if steps.is_empty() {
                    continue;
                }
                for step in &steps {
                    update_imitation_digest(&mut imitation_digest, step);
                }
                let loss = imitation_episode_loss(&model, &steps, &ce, &train_device)?;
                let gradients = GradientsParams::from_grads(loss.backward(), &model);
                model = optimizer.step(args.learning_rate, model, gradients);
                updates += 1;
                behavior_cloning_updates += 1;
            }
        }
    }
    if args.training_mode == TrainingMode::Dagger {
        for iteration in 0..args.epochs {
            // Freeze the policy for the full iteration's collection phase.
            // Every environment transition uses the learner action; the
            // heuristic is queried separately and supplies only its label.
            let mut collection = Vec::with_capacity(args.episodes);
            for episode_index in 0..args.episodes {
                let seed = derive_seed(args.seed ^ 0x4441_4747_4552_5354, iteration, episode_index);
                let episode = collect_dagger_episode(
                    &model,
                    &device,
                    training_environment(
                        seed,
                        args.pretrain_epochs + iteration,
                        args.pretrain_epochs + args.epochs,
                        args.curriculum,
                    ),
                    seed,
                )?;
                collection.push(episode);
            }
            dagger_metrics.iterations += 1;
            for episode in collection {
                dagger_metrics.visited_states += episode.steps.len();
                dagger_metrics.episodes += 1;
                dagger_metrics.successful_episodes += usize::from(episode.result.success);
                dagger_metrics.reward_sum += f64::from(episode.result.reward);
                dagger_metrics.teacher_disagreements += episode
                    .steps
                    .iter()
                    .filter(|step| step.executed_action != step.teacher_action)
                    .count();
                for step in &episode.steps {
                    update_imitation_digest(&mut imitation_digest, step);
                }
                let loss = imitation_episode_loss(&model, &episode.steps, &ce, &train_device)?;
                let gradients = GradientsParams::from_grads(loss.backward(), &model);
                model = optimizer.step(args.learning_rate, model, gradients);
                updates += 1;
                dagger_metrics.updates += 1;
            }
        }
    }
    if args.training_mode == TrainingMode::Outcome && args.objective == PolicyObjective::Ppo {
        for epoch in 0..args.epochs {
            for batch_start in (0..args.episodes).step_by(PPO_COLLECTION_BATCH_SIZE) {
                let mut batch = Vec::with_capacity(PPO_COLLECTION_BATCH_SIZE);
                for episode_index in
                    batch_start..(batch_start + PPO_COLLECTION_BATCH_SIZE).min(args.episodes)
                {
                    let seed = derive_seed(args.seed, epoch, episode_index);
                    let (records, _) = rollout_model(
                        &model,
                        &device,
                        training_environment(
                            seed,
                            args.pretrain_epochs + epoch,
                            args.pretrain_epochs + args.epochs,
                            args.curriculum,
                        ),
                        seed,
                        false,
                    )?;
                    if records.is_empty() {
                        continue;
                    }
                    let episode_returns = returns(&records, 0.97);
                    let advantages = records
                        .iter()
                        .zip(episode_returns.iter().copied())
                        .map(|(record, target)| target - record.value_estimate)
                        .collect();
                    batch.push(TrainingEpisode {
                        records,
                        returns: episode_returns,
                        advantages,
                    });
                }
                normalize_batch_advantages(&mut batch, args.advantage_mode);
                if batch.is_empty() {
                    continue;
                }
                ppo_metrics.collections += 1;
                let mut order = (0..batch.len()).collect::<Vec<_>>();
                let mut shuffle_rng = ChaCha8Rng::seed_from_u64(derive_seed(
                    args.seed ^ 0x5050_4f53_4855_4646,
                    epoch,
                    batch_start,
                ));
                for index in (1..order.len()).rev() {
                    let swap = shuffle_rng.next_u32() as usize % (index + 1);
                    order.swap(index, swap);
                }
                let mut stop_collection_early = false;
                for _ in 0..args.ppo_epochs {
                    let mut epoch_stopped = false;
                    for minibatch_indices in order.chunks(args.ppo_minibatch_size) {
                        let (loss, stats) = ppo_minibatch_loss(
                            &model,
                            &batch,
                            minibatch_indices,
                            &train_device,
                            args.entropy_coefficient as f32,
                        )?;
                        ppo_metrics.record(stats);
                        if stats.approx_kl > f64::from(args.ppo_target_kl * 1.5) {
                            ppo_metrics.early_stops += 1;
                            epoch_stopped = true;
                            break;
                        }
                        let gradients = GradientsParams::from_grads(loss.backward(), &model);
                        model = optimizer.step(args.learning_rate, model, gradients);
                        updates += 1;
                    }
                    ppo_metrics.epochs_completed += 1;
                    if epoch_stopped {
                        stop_collection_early = true;
                        break;
                    }
                }
                if stop_collection_early {
                    // This batch is discarded after the target-KL guard; the
                    // next collection uses the newly bounded policy.
                    continue;
                }
            }
        }
    }
    let non_ppo_epochs =
        if args.training_mode != TrainingMode::Outcome || args.objective == PolicyObjective::Ppo {
            0
        } else {
            args.epochs
        };
    for epoch in resume_epoch..non_ppo_epochs {
        let batch_size = if args.advantage_mode == AdvantageMode::Batch {
            8
        } else {
            1
        };
        let episode_start = if epoch == resume_epoch {
            resume_episode
        } else {
            0
        };
        for batch_start in (episode_start..args.episodes).step_by(batch_size) {
            // Collection is on-policy within each small batch. We retain one
            // optimizer step per trajectory to keep the historical update
            // budget comparable while bounding policy staleness.
            let mut batch = Vec::with_capacity(batch_size);
            for episode_index in batch_start..(batch_start + batch_size).min(args.episodes) {
                let seed = derive_seed(args.seed, epoch, episode_index);
                let (records, _) = rollout_model(
                    &model,
                    &device,
                    training_environment(
                        seed,
                        args.pretrain_epochs + epoch,
                        args.pretrain_epochs + args.epochs,
                        args.curriculum,
                    ),
                    seed,
                    false,
                )?;
                if records.is_empty() {
                    continue;
                }
                let episode_returns = returns(&records, 0.97);
                let advantages = records
                    .iter()
                    .zip(episode_returns.iter().copied())
                    .map(|(record, target)| match args.objective {
                        PolicyObjective::Reinforce => target,
                        PolicyObjective::ActorCritic | PolicyObjective::Ppo => {
                            target - record.value_estimate
                        }
                    })
                    .collect();
                batch.push(TrainingEpisode {
                    records,
                    returns: episode_returns,
                    advantages,
                });
            }
            normalize_batch_advantages(&mut batch, args.advantage_mode);
            for episode in batch {
                let mut state = model.core.initial_state(1, &train_device)?;
                let record_count = episode.records.len();
                let mut total_loss = None;
                for ((record, target_return), normalized_advantage) in episode
                    .records
                    .iter()
                    .zip(episode.returns)
                    .zip(episode.advantages)
                {
                    let output = model.forward(
                        Tensor::from_data(
                            TensorData::new(record.observation.clone(), [1, OBS]),
                            &train_device,
                        ),
                        state,
                        Tensor::zeros([1, 12], &train_device),
                    )?;
                    state = output.latent.clone();
                    let logits =
                        apply_action_mask(output.action_logits, &record.valid, &train_device);
                    let label = Tensor::<1, Int>::from_data(
                        TensorData::new(vec![record.action as i32], [1]),
                        &train_device,
                    );
                    let policy_loss = match args.objective {
                        PolicyObjective::Ppo => clipped_ppo_policy_loss(
                            logits.clone(),
                            record.action,
                            normalized_advantage,
                            record.old_log_probability,
                        ),
                        PolicyObjective::Reinforce | PolicyObjective::ActorCritic => {
                            reinforce_policy_loss(&ce, logits.clone(), label, normalized_advantage)
                        }
                    };
                    let entropy = -(activation::softmax(logits.clone(), 1)
                        * activation::log_softmax(logits, 1))
                    .sum_dim(1)
                    .mean();
                    let policy_loss = policy_loss - entropy * args.entropy_coefficient;
                    let value_loss = match args.objective {
                        PolicyObjective::Reinforce => output.value.mean() * 0.0,
                        PolicyObjective::ActorCritic | PolicyObjective::Ppo => {
                            let value_target = Tensor::from_data(
                                TensorData::new(vec![target_return], [1, 1]),
                                &train_device,
                            );
                            (output.value - value_target).powf_scalar(2.0).mean() * 0.3
                        }
                    };
                    let loss = policy_loss + value_loss;
                    total_loss = Some(match total_loss {
                        Some(acc) => acc + loss,
                        None => loss,
                    });
                }
                let loss = total_loss.context("empty policy-gradient loss")? / record_count as f32;
                let gradients = GradientsParams::from_grads(loss.backward(), &model);
                model = optimizer.step(args.learning_rate, model, gradients);
                updates += 1;
                if let Some(path) = &args.checkpoint_state {
                    write_training_checkpoint(
                        path,
                        &args,
                        &dataset_identities,
                        updates,
                        &model,
                        &optimizer,
                    )?;
                }
            }
        }
    }
    let training_millis = training_start.elapsed().as_millis();
    let model = model.valid();
    let validation_episodes = evaluation_count / 2;
    let test_episodes = evaluation_count - validation_episodes;
    let mut learned = Vec::new();
    let mut learned_greedy = Vec::new();
    let mut validation_greedy = Vec::new();
    let mut test_greedy = Vec::new();
    let mut heuristic = Vec::new();
    let mut random = Vec::new();
    let mut oracle_expected = 0.0;
    for index in 0..evaluation_count {
        let seed = if index < validation_episodes {
            derive_seed(args.seed ^ 0x5641_4c49_4441_5445, 0, index)
        } else {
            derive_seed(
                args.seed ^ 0x5445_5354_0000_0001,
                0,
                index - validation_episodes,
            )
        };
        let initial = Environment::new(seed);
        oracle_expected += exact_expected_utility(&initial);
        learned.push(rollout_model(&model, &device, initial.clone(), seed, false)?.1);
        let greedy = rollout_model(&model, &device, initial.clone(), seed, true)?.1;
        if index < validation_episodes {
            validation_greedy.push(greedy.clone());
        } else {
            test_greedy.push(greedy.clone());
        }
        learned_greedy.push(greedy);
        heuristic.push(run_baseline(initial.clone(), seed, Baseline::Heuristic));
        random.push(run_baseline(initial, seed, Baseline::Random));
    }
    let mean = |items: &[EpisodeResult], select: fn(&EpisodeResult) -> f64| -> f64 {
        items.iter().map(select).sum::<f64>() / items.len().max(1) as f64
    };
    let report = Report {
        experiment: TRAINER_EXPERIMENT,
        status: "experimental_not_engine_integrated",
        objective: match args.training_mode {
            TrainingMode::BehaviorCloning => {
                "Cross-entropy behavior cloning from task-aware heuristic trajectories"
            }
            TrainingMode::Dagger => {
                "DAgger: heuristic labels queried at learner-visited states; learner actions control environment transitions"
            }
            TrainingMode::Outcome if args.pretrain_epochs == 0 => {
                "On-policy outcome optimization over executable task, expert, resource, tool, uncertainty, verification, and recovery transitions; no teacher action labels"
            }
            TrainingMode::Outcome => {
                "Heuristic behavior-cloning warm start followed by on-policy outcome optimization"
            }
        },
        training_mode: match args.training_mode {
            TrainingMode::Outcome => "outcome",
            TrainingMode::BehaviorCloning => "behavior_cloning",
            TrainingMode::Dagger => "dagger",
        },
        curriculum: args.curriculum,
        optimizer: match args.training_mode {
            TrainingMode::BehaviorCloning | TrainingMode::Dagger => {
                "Masked recurrent categorical cross-entropy imitation"
            }
            TrainingMode::Outcome => match args.objective {
                PolicyObjective::Reinforce => "REINFORCE outcome return with masked categorical entropy regularization",
                PolicyObjective::ActorCritic => "Correct-sign actor-critic policy gradient with recurrent value loss",
                PolicyObjective::Ppo => "Batched on-policy PPO with clipped policy and value losses, shuffled minibatches, target-KL early stopping, and rollout diagnostics",
            },
        },
        evaluation_protocol: match args.training_mode {
            TrainingMode::BehaviorCloning => {
                "Disjoint procedural validation and test seeds; heuristic demonstration training and learned sampled/greedy policy controls"
            }
            TrainingMode::Dagger => {
                "Disjoint procedural validation and test seeds; DAgger labels use learner-visited training states"
            }
            TrainingMode::Outcome => match args.advantage_mode {
                AdvantageMode::None => "Disjoint procedural validation and test seeds; unnormalized advantages; no task-family shift",
                AdvantageMode::Episode => "Disjoint procedural validation and test seeds; per-episode advantage normalization (single-step episodes retain raw advantage); no task-family shift",
                AdvantageMode::Batch => "Disjoint procedural validation and test seeds; advantages normalized over each 8-episode collection batch; no task-family shift",
            },
        },
        seed: args.seed,
        train_episodes: args.episodes,
        evaluation_episodes: evaluation_count,
        validation_episodes,
        test_episodes,
        validation_greedy_success: mean(&validation_greedy, |x| x.success as u8 as f64),
        test_greedy_success: mean(&test_greedy, |x| x.success as u8 as f64),
        parameter_count: model.parameter_count(),
        optimizer_updates: updates,
        pretrain_epochs: args.pretrain_epochs,
        behavior_cloning_updates,
        dagger_updates: dagger_metrics.updates,
        dagger_iterations: dagger_metrics.iterations,
        dagger_visited_states: dagger_metrics.visited_states,
        dagger_policy_teacher_disagreement: (dagger_metrics.visited_states > 0).then_some(
            dagger_metrics.teacher_disagreements as f64 / dagger_metrics.visited_states as f64,
        ),
        dagger_collection_success: (dagger_metrics.episodes > 0).then_some(
            dagger_metrics.successful_episodes as f64 / dagger_metrics.episodes as f64,
        ),
        dagger_collection_mean_reward: (dagger_metrics.episodes > 0).then_some(
            dagger_metrics.reward_sum / dagger_metrics.episodes as f64,
        ),
        imitation_data_sha256: (behavior_cloning_updates > 0 || dagger_metrics.visited_states > 0)
            .then(|| format!("{:x}", imitation_digest.finalize())),
        supervised_update_budget: matches!(
            args.training_mode,
            TrainingMode::BehaviorCloning | TrainingMode::Dagger
        )
        .then(|| supervised_update_budget(args.episodes, args.pretrain_epochs, args.epochs)),
        ppo_epochs_requested: args.ppo_epochs,
        ppo_minibatch_size: args.ppo_minibatch_size,
        ppo_collection_batches: ppo_metrics.collections,
        ppo_epochs_completed: ppo_metrics.epochs_completed,
        ppo_early_stops: ppo_metrics.early_stops,
        ppo_approx_kl: (args.training_mode == TrainingMode::Outcome
            && args.objective == PolicyObjective::Ppo)
            .then(|| ppo_metrics.average(ppo_metrics.approx_kl_sum))
            .flatten(),
        ppo_clip_fraction: (args.training_mode == TrainingMode::Outcome
            && args.objective == PolicyObjective::Ppo)
            .then(|| ppo_metrics.average(ppo_metrics.clip_fraction_sum))
            .flatten(),
        ppo_entropy: (args.training_mode == TrainingMode::Outcome
            && args.objective == PolicyObjective::Ppo)
            .then(|| ppo_metrics.average(ppo_metrics.entropy_sum))
            .flatten(),
        ppo_explained_variance: (args.training_mode == TrainingMode::Outcome
            && args.objective == PolicyObjective::Ppo)
            .then(|| ppo_metrics.average_explained_variance())
            .flatten(),
        learned_sampled_success: mean(&learned, |x| x.success as u8 as f64),
        learned_sampled_mean_reward: mean(&learned, |x| x.reward as f64),
        learned_greedy_success: mean(&learned_greedy, |x| x.success as u8 as f64),
        learned_greedy_mean_reward: mean(&learned_greedy, |x| x.reward as f64),
        heuristic_success: mean(&heuristic, |x| x.success as u8 as f64),
        heuristic_mean_reward: mean(&heuristic, |x| x.reward as f64),
        random_success: mean(&random, |x| x.success as u8 as f64),
        random_mean_reward: mean(&random, |x| x.reward as f64),
        finite_plan_oracle_utility: oracle_expected / evaluation_count as f64,
        mean_steps: mean(&learned, |x| x.steps as f64),
        mean_resource_cost: mean(&learned, |x| x.cost as f64),
        mean_invalid_actions: mean(&learned, |x| x.invalid_actions as f64),
        dataset_sha256: dataset_identities.dataset_sha256.clone(),
        dataset_identities,
        training_millis,
        peak_rss_kib: peak_rss_kib(),
        caveat: "Procedural two-task benchmark, small sample and one seed. The finite-plan oracle exhaustively selects static per-task expert/tool/retry choices under conservative worst-case budget feasibility and computes expected return under the environment's stochastic model; it is an optimal restricted static plan, not an optimal dynamic policy. No counterfactual action alternatives are added because this complete-plan oracle does not provide verified action labels for arbitrary visited partial states. DAgger's heuristic teacher uses observed task state, but it is not an optimal policy. Results do not establish external transfer or deployment capability.",
    };
    if let Some(directory) = args.output_dir {
        fs::create_dir_all(&directory)?;
        let checkpoint_path = directory.join("praxis-orchestration.bpk");
        model.clone().save_file(&checkpoint_path)?;
        let checkpoint = fs::read(&checkpoint_path)?;
        let manifest = ArtifactManifest::for_praxis_orchestration(
            "praxis.outcome-orchestration.v9.64",
            &model,
            updates as u64,
            &checkpoint,
        )?;
        fs::write(
            directory.join("praxis.manifest.json"),
            manifest.to_json_bytes()?,
        )?;
        fs::write(
            directory.join("report.json"),
            serde_json::to_vec_pretty(&report)?,
        )?;
    }
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

fn rollout_model(
    model: &PraxisModel,
    device: &Device,
    mut env: Environment,
    seed: u64,
    greedy: bool,
) -> Result<(Vec<StepRecord>, EpisodeResult)> {
    let mut state = model.core.initial_state(1, device)?;
    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0x504f_4c49_4359_0001);
    let mut records = Vec::new();
    for _ in 0..HORIZON {
        let observation = env.observation();
        let valid = env.valid_actions();
        let output = model.forward(
            Tensor::from_data(TensorData::new(observation.clone(), [1, OBS]), device),
            state,
            Tensor::zeros([1, 12], device),
        )?;
        state = output.latent;
        let logits = output.action_logits.into_data().as_slice::<f32>()?.to_vec();
        let action = if greedy {
            greedy_masked(&logits, &valid)
        } else {
            sample_masked(&logits, &valid, &mut rng)
        };
        let reward = env.step(Action::from(action));
        let value_estimate = output.value.into_data().as_slice::<f32>()?[0];
        let old_log_probability = selected_log_probability(&logits, action, &valid);
        records.push(StepRecord {
            observation,
            valid,
            action,
            reward,
            value_estimate,
            old_log_probability,
        });
        if env.done() {
            break;
        }
    }
    if !env.terminal {
        env.terminal = true;
        env.success = env.tasks.iter().all(|task| task.verified);
        if let Some(record) = records.last_mut() {
            record.reward += env.finish_reward();
        }
    }
    let result = EpisodeResult {
        reward: records.iter().map(|record| record.reward).sum(),
        success: env.success,
        steps: records.len(),
        cost: env.total_cost,
        invalid_actions: env.invalid_actions,
    };
    Ok((records, result))
}

fn rollout_heuristic(mut env: Environment) -> (Vec<StepRecord>, EpisodeResult) {
    let mut records = Vec::new();
    for _ in 0..HORIZON {
        let observation = env.observation();
        let valid = env.valid_actions();
        let action = heuristic_action(&env, &valid);
        let reward = env.step(Action::from(action));
        records.push(StepRecord {
            observation,
            valid,
            action,
            reward,
            value_estimate: 0.0,
            old_log_probability: 0.0,
        });
        if env.done() {
            break;
        }
    }
    if !env.terminal {
        env.terminal = true;
        env.success = env.tasks.iter().all(|task| task.verified);
        if let Some(record) = records.last_mut() {
            record.reward += env.finish_reward();
        }
    }
    let result = EpisodeResult {
        reward: records.iter().map(|record| record.reward).sum(),
        success: env.success,
        steps: records.len(),
        cost: env.total_cost,
        invalid_actions: env.invalid_actions,
    };
    (records, result)
}

fn teacher_imitation_steps(records: Vec<StepRecord>) -> Vec<ImitationStep> {
    records
        .into_iter()
        .map(|record| ImitationStep {
            observation: record.observation,
            valid: record.valid,
            executed_action: record.action,
            teacher_action: record.action,
        })
        .collect()
}

fn apply_dagger_policy_action(
    env: &mut Environment,
    observation: Vec<f32>,
    valid: Vec<usize>,
    executed_action: usize,
) -> (ImitationStep, f32) {
    let teacher_action = heuristic_action(env, &valid);
    let reward = env.step(Action::from(executed_action));
    (
        ImitationStep {
            observation,
            valid,
            executed_action,
            teacher_action,
        },
        reward,
    )
}

fn collect_dagger_episode(
    model: &PraxisModel,
    device: &Device,
    mut env: Environment,
    seed: u64,
) -> Result<DaggerEpisode> {
    let mut state = model.core.initial_state(1, device)?;
    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0x4441_4747_4552_504f);
    let mut steps = Vec::new();
    let mut rewards = Vec::new();
    for _ in 0..HORIZON {
        let observation = env.observation();
        let valid = env.valid_actions();
        let output = model.forward(
            Tensor::from_data(TensorData::new(observation.clone(), [1, OBS]), device),
            state,
            Tensor::zeros([1, 12], device),
        )?;
        state = output.latent;
        let logits = output.action_logits.into_data().as_slice::<f32>()?.to_vec();
        let action = sample_masked(&logits, &valid, &mut rng);
        let (step, reward) = apply_dagger_policy_action(&mut env, observation, valid, action);
        steps.push(step);
        rewards.push(reward);
        if env.done() {
            break;
        }
    }
    if !env.terminal {
        env.terminal = true;
        env.success = env.tasks.iter().all(|task| task.verified);
        if let Some(reward) = rewards.last_mut() {
            *reward += env.finish_reward();
        }
    }
    Ok(DaggerEpisode {
        steps,
        result: EpisodeResult {
            reward: rewards.iter().sum(),
            success: env.success,
            steps: rewards.len(),
            cost: env.total_cost,
            invalid_actions: env.invalid_actions,
        },
    })
}

fn imitation_episode_loss(
    model: &PraxisModel,
    steps: &[ImitationStep],
    cross_entropy: &burn::nn::loss::CrossEntropyLoss,
    device: &Device,
) -> Result<Tensor<1>> {
    let mut state = model.core.initial_state(1, device)?;
    let mut total_loss = None;
    for step in steps {
        anyhow::ensure!(
            step.valid.contains(&step.teacher_action),
            "imitation teacher label is not legal in its recorded observation"
        );
        let output = model.forward(
            Tensor::from_data(TensorData::new(step.observation.clone(), [1, OBS]), device),
            state,
            Tensor::zeros([1, 12], device),
        )?;
        state = output.latent.clone();
        let logits = apply_action_mask(output.action_logits, &step.valid, device);
        let label = Tensor::<1, Int>::from_data(
            TensorData::new(vec![step.teacher_action as i32], [1]),
            device,
        );
        let loss = cross_entropy.forward(logits, label).mean();
        total_loss = Some(match total_loss {
            Some(acc) => acc + loss,
            None => loss,
        });
    }
    Ok(total_loss.context("empty imitation episode")? / steps.len().max(1) as f32)
}

fn update_imitation_digest(digest: &mut Sha256, step: &ImitationStep) {
    digest.update(b"praxis-imitation-step-v1\0");
    digest.update((step.observation.len() as u64).to_le_bytes());
    for feature in &step.observation {
        digest.update(feature.to_bits().to_le_bytes());
    }
    digest.update((step.valid.len() as u64).to_le_bytes());
    for action in &step.valid {
        digest.update((*action as u64).to_le_bytes());
    }
    digest.update((step.executed_action as u64).to_le_bytes());
    digest.update((step.teacher_action as u64).to_le_bytes());
}

fn training_environment(
    seed: u64,
    stage: usize,
    total_stages: usize,
    curriculum: bool,
) -> Environment {
    let mut environment = Environment::new(seed);
    if curriculum && total_stages > 1 && stage.saturating_mul(2) >= total_stages {
        environment.tasks[1].dependency = Some(0);
    } else if curriculum {
        environment.tasks[1].dependency = None;
    }
    environment
}

fn greedy_masked(logits: &[f32], valid: &[usize]) -> usize {
    valid
        .iter()
        .copied()
        .max_by(|left, right| logits[*left].total_cmp(&logits[*right]))
        .unwrap_or(Action::Stop as usize)
}

fn sample_masked(logits: &[f32], valid: &[usize], rng: &mut ChaCha8Rng) -> usize {
    let max = valid
        .iter()
        .map(|index| logits[*index])
        .fold(f32::NEG_INFINITY, f32::max);
    let weights = valid
        .iter()
        .map(|index| (logits[*index] - max).exp())
        .collect::<Vec<_>>();
    let total = weights.iter().sum::<f32>();
    let target = (rng.next_u32() as f64 / u32::MAX as f64) as f32 * total;
    let mut acc = 0.0;
    for (index, weight) in valid.iter().zip(weights) {
        acc += weight;
        if target <= acc {
            return *index;
        }
    }
    *valid.last().unwrap_or(&(Action::Stop as usize))
}

fn returns(records: &[StepRecord], gamma: f32) -> Vec<f32> {
    let mut result = vec![0.0; records.len()];
    let mut value = 0.0;
    for index in (0..records.len()).rev() {
        value = records[index].reward + gamma * value;
        result[index] = value;
    }
    result
}

fn normalize_episode_advantages(advantages: &[f32]) -> Vec<f32> {
    if advantages.len() < 2 {
        return advantages.to_vec();
    }
    let mean = advantages.iter().sum::<f32>() / advantages.len() as f32;
    let variance = advantages
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f32>()
        / advantages.len() as f32;
    let scale = variance.sqrt().max(1.0e-4);
    advantages
        .iter()
        .map(|value| (value - mean) / scale)
        .collect()
}

fn normalize_batch_advantages(episodes: &mut [TrainingEpisode], mode: AdvantageMode) {
    match mode {
        AdvantageMode::None => {}
        AdvantageMode::Episode => {
            for episode in episodes {
                episode.advantages = normalize_episode_advantages(&episode.advantages);
            }
        }
        AdvantageMode::Batch => {
            let count = episodes
                .iter()
                .map(|episode| episode.advantages.len())
                .sum::<usize>();
            if count < 2 {
                return;
            }
            let mean = episodes
                .iter()
                .flat_map(|episode| episode.advantages.iter())
                .sum::<f32>()
                / count as f32;
            let variance = episodes
                .iter()
                .flat_map(|episode| episode.advantages.iter())
                .map(|value| (value - mean).powi(2))
                .sum::<f32>()
                / count as f32;
            let scale = variance.sqrt().max(1.0e-4);
            for advantage in episodes
                .iter_mut()
                .flat_map(|episode| &mut episode.advantages)
            {
                *advantage = (*advantage - mean) / scale;
            }
        }
    }
}

fn ppo_minibatch_loss(
    model: &PraxisModel,
    episodes: &[TrainingEpisode],
    episode_indices: &[usize],
    device: &Device,
    entropy_coefficient: f32,
) -> Result<(Tensor<1>, PpoUpdateStats)> {
    let mut total_loss = None;
    let mut stats = PpoUpdateStats::default();
    let mut predicted_values = Vec::new();
    let mut target_values = Vec::new();

    for episode_index in episode_indices {
        let episode = &episodes[*episode_index];
        let mut state = model.core.initial_state(1, device)?;
        for ((record, target_return), advantage) in episode
            .records
            .iter()
            .zip(episode.returns.iter().copied())
            .zip(episode.advantages.iter().copied())
        {
            let observation = Tensor::from_data(
                TensorData::new(record.observation.clone(), [1, OBS]),
                device,
            );
            let output = model.forward(observation, state, Tensor::zeros([1, 12], device))?;
            state = output.latent.clone();
            let logits = apply_action_mask(output.action_logits, &record.valid, device);
            let policy_loss = clipped_ppo_policy_loss(
                logits.clone(),
                record.action,
                advantage,
                record.old_log_probability,
            );
            let entropy = -(activation::softmax(logits.clone(), 1)
                * activation::log_softmax(logits.clone(), 1))
            .sum_dim(1)
            .mean();

            let old_value = Tensor::<2>::from_data(
                TensorData::new(vec![record.value_estimate], [1, 1]),
                device,
            );
            let value_target =
                Tensor::<2>::from_data(TensorData::new(vec![target_return], [1, 1]), device);
            let unclipped_value_loss = (output.value.clone() - value_target.clone())
                .powf_scalar(2.0)
                .mean();
            let clipped_value = old_value.clone()
                + (output.value.clone() - old_value).clamp(-PPO_VALUE_CLIP, PPO_VALUE_CLIP);
            let clipped_value_loss = (clipped_value - value_target).powf_scalar(2.0).mean();
            let value_loss =
                unclipped_value_loss.max_pair(clipped_value_loss) * PPO_VALUE_COEFFICIENT;
            let sample_loss = policy_loss - entropy.clone() * entropy_coefficient + value_loss;
            total_loss = Some(match total_loss {
                Some(acc) => acc + sample_loss,
                None => sample_loss,
            });

            let logit_values = logits.clone().into_data().as_slice::<f32>()?.to_vec();
            let new_log_probability =
                selected_log_probability(&logit_values, record.action, &record.valid);
            let log_ratio = new_log_probability - record.old_log_probability;
            let ratio = log_ratio.exp();
            stats.approx_kl += ((ratio - 1.0) - log_ratio) as f64;
            stats.clip_fraction += if (ratio - 1.0).abs() > PPO_POLICY_CLIP {
                1.0
            } else {
                0.0
            };
            stats.entropy += categorical_entropy(&logit_values, &record.valid) as f64;
            let predicted_value = output.value.into_data().as_slice::<f32>()?[0];
            predicted_values.push(predicted_value);
            target_values.push(target_return);
            stats.samples += 1;
        }
    }

    ensure_ppo_samples(stats.samples)?;
    let count = stats.samples as f64;
    stats.approx_kl /= count;
    stats.clip_fraction /= count;
    stats.entropy /= count;
    stats.explained_variance = explained_variance(&predicted_values, &target_values);
    Ok((
        total_loss.context("empty PPO minibatch loss")? / stats.samples as f32,
        stats,
    ))
}

fn ensure_ppo_samples(samples: usize) -> Result<()> {
    anyhow::ensure!(samples > 0, "PPO minibatch contains no trajectory steps");
    Ok(())
}

fn categorical_entropy(logits: &[f32], valid: &[usize]) -> f32 {
    if valid.is_empty() {
        return 0.0;
    }
    let max = valid
        .iter()
        .map(|index| logits[*index])
        .fold(f32::NEG_INFINITY, f32::max);
    let partition = valid
        .iter()
        .map(|index| (logits[*index] - max).exp())
        .sum::<f32>();
    let log_partition = partition.ln() + max;
    valid
        .iter()
        .map(|index| {
            let probability = (logits[*index] - max).exp() / partition;
            -probability * (logits[*index] - log_partition)
        })
        .sum()
}

fn explained_variance(predicted: &[f32], target: &[f32]) -> Option<f64> {
    if predicted.len() != target.len() || predicted.len() < 2 {
        return None;
    }
    if predicted
        .iter()
        .chain(target)
        .any(|value| !value.is_finite())
    {
        return None;
    }
    let target_mean = target.iter().sum::<f32>() / target.len() as f32;
    let target_variance = target
        .iter()
        .map(|value| (value - target_mean).powi(2))
        .sum::<f32>()
        / target.len() as f32;
    if target_variance < MIN_EXPLAINED_VARIANCE_TARGET_VARIANCE {
        return None;
    }
    let residual_variance = predicted
        .iter()
        .zip(target)
        .map(|(value, target)| (target - value).powi(2))
        .sum::<f32>()
        / target.len() as f32;
    let result = 1.0 - residual_variance / target_variance;
    result.is_finite().then_some(result as f64)
}

fn apply_action_mask(logits: Tensor<2>, valid: &[usize], device: &Device) -> Tensor<2> {
    let mask = (0..ACTIONS)
        .map(|action| {
            if valid.contains(&action) {
                0.0_f32
            } else {
                -10_000.0
            }
        })
        .collect::<Vec<_>>();
    logits + Tensor::from_data(TensorData::new(mask, [1, ACTIONS]), device)
}

fn selected_log_probability(logits: &[f32], action: usize, valid: &[usize]) -> f32 {
    let max = valid
        .iter()
        .map(|index| logits[*index])
        .fold(f32::NEG_INFINITY, f32::max);
    let log_normalizer = valid
        .iter()
        .map(|index| (logits[*index] - max).exp())
        .sum::<f32>()
        .ln()
        + max;
    logits[action] - log_normalizer
}

fn reinforce_policy_loss(
    cross_entropy: &burn::nn::loss::CrossEntropyLoss,
    logits: Tensor<2>,
    action: Tensor<1, Int>,
    advantage: f32,
) -> Tensor<1> {
    cross_entropy.forward(logits, action).mean() * advantage
}

fn clipped_ppo_policy_loss(
    logits: Tensor<2>,
    action: usize,
    advantage: f32,
    old_log_probability: f32,
) -> Tensor<1> {
    let new_log_probability: Tensor<1> = activation::log_softmax(logits, 1).select_dim(1, action);
    let old_log_probability = Tensor::<1>::from_data(
        TensorData::new(vec![old_log_probability], [1]),
        &new_log_probability.device(),
    );
    let ratio = (new_log_probability - old_log_probability).exp();
    let unclipped = ratio.clone() * advantage;
    let clipped = ratio.clamp(1.0 - PPO_POLICY_CLIP, 1.0 + PPO_POLICY_CLIP) * advantage;
    unclipped.min_pair(clipped).mean() * -1.0
}

#[derive(Clone, Copy)]
enum Baseline {
    Heuristic,
    Random,
}

fn run_baseline(mut env: Environment, seed: u64, baseline: Baseline) -> EpisodeResult {
    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0x4241_5345_4c49_4e45);
    let mut reward = 0.0;
    let mut steps = 0;
    for _ in 0..HORIZON {
        let valid = env.valid_actions();
        let action = match baseline {
            Baseline::Heuristic => heuristic_action(&env, &valid),
            Baseline::Random => valid[(rng.next_u32() as usize) % valid.len()],
        };
        reward += env.step(Action::from(action));
        steps += 1;
        if env.done() {
            break;
        }
    }
    if !env.terminal {
        env.terminal = true;
        reward += env.finish_reward();
    }
    EpisodeResult {
        reward,
        success: env.success,
        steps,
        cost: env.total_cost,
        invalid_actions: env.invalid_actions,
    }
}

fn heuristic_action(env: &Environment, valid: &[usize]) -> usize {
    let task = &env.tasks[env.active];
    let preferred = if !env.decomposed {
        Action::Decompose as usize
    } else if task.outcome.is_some() && !task.verification_completed {
        Action::Verify as usize
    } else if task.outcome == Some(false) && task.verification_completed && task.attempts < 2 {
        Action::Recover as usize
    } else if task.outcome == Some(false) && task.verification_completed && task.attempts >= 2 {
        Action::SelectOtherTask as usize
    } else if task.expert.is_none() {
        Action::RouteExpert0 as usize + task.kind
    } else if env.compute_left == 0 {
        Action::AllocateLarge as usize
    } else if task.tool_available && env.tool_calls_left > 0 && task.uncertainty > 0.55 {
        Action::UseTool as usize
    } else if task.outcome.is_none() {
        Action::Execute as usize
    } else {
        Action::Stop as usize
    };
    if valid.contains(&preferred) {
        preferred
    } else {
        Action::Stop as usize
    }
}

#[derive(Clone, Copy)]
struct PlanChoice {
    expert: usize,
    tool: bool,
    attempts: u8,
    success_probability: f64,
    expected_attempts: f64,
    expected_recoveries: f64,
}

fn exact_expected_utility(env: &Environment) -> f64 {
    let choices = env
        .tasks
        .iter()
        .map(|task| {
            let mut options = Vec::new();
            for expert in 0..EXPERTS {
                for tool in [false, true] {
                    for attempts in 1..=2 {
                        if tool
                            && (!task.tool_available
                                || task.uncertainty <= 0.25
                                || env.tool_calls_left == 0)
                        {
                            continue;
                        }
                        let base = if expert == task.kind { 0.76 } else { 0.31 };
                        let mut uncertainty = if tool {
                            (task.uncertainty - 0.42).max(0.08)
                        } else {
                            task.uncertainty
                        };
                        let mut reach = 1.0_f64;
                        let mut solved = 0.0_f64;
                        let mut expected_attempts = 0.0_f64;
                        let mut expected_recoveries = 0.0_f64;
                        for attempt in 0..attempts {
                            let probability =
                                (base - task.difficulty as f64 * 0.28 - uncertainty as f64 * 0.16
                                    + if tool { 0.12 } else { 0.0 })
                                .clamp(0.08, 0.94);
                            expected_attempts += reach;
                            solved += reach * probability;
                            reach *= 1.0 - probability;
                            if attempt + 1 < attempts {
                                expected_recoveries += reach;
                                uncertainty = (uncertainty - 0.08).max(0.05);
                            }
                        }
                        options.push(PlanChoice {
                            expert,
                            tool,
                            attempts,
                            success_probability: solved,
                            expected_attempts,
                            expected_recoveries,
                        });
                    }
                }
            }
            options
        })
        .collect::<Vec<_>>();
    let mut best = f64::NEG_INFINITY;
    for first in &choices[0] {
        for second in &choices[1] {
            let execs = first.attempts + second.attempts;
            let allocation = if execs <= 2 { 1.0 } else { 2.0 };
            let dependent = env.tasks[1].dependency == Some(0);
            let second_weight = if dependent {
                first.success_probability
            } else {
                1.0
            };
            let expected_spend = allocation
                + first.expected_attempts
                + 1.0
                + first.expected_recoveries
                + first.tool as u8 as f64
                + second_weight
                    * (second.expected_attempts
                        + 1.0
                        + second.expected_recoveries
                        + second.tool as u8 as f64);
            let worst_case_spend = allocation
                + f64::from(first.attempts + second.attempts)
                + f64::from((first.attempts - 1) + (second.attempts - 1))
                + 2.0
                + f64::from(first.tool as u8 + second.tool as u8);
            if worst_case_spend > f64::from(INITIAL_BUDGET) || execs > 4 {
                continue;
            }
            let completion_probability = first.success_probability * second.success_probability;
            let expected_verified = first.success_probability
                + if dependent {
                    completion_probability
                } else {
                    second.success_probability
                };
            let incomplete_reward = if dependent {
                -0.45 * (1.0 - first.success_probability)
            } else {
                -0.45 * (1.0 - first.success_probability) * (1.0 - second.success_probability)
            };
            let expected_terminal_reward = 1.25 * completion_probability + incomplete_reward;
            let task_weight = 1.0 + second_weight;
            let step_reward = -0.01
                * (1.0
                    + if dependent {
                        0.0
                    } else {
                        1.0 - first.success_probability
                    })
                - 0.005 * task_weight
                - 0.015
                - 0.025 * (first.tool as u8 as f64 + second_weight * second.tool as u8 as f64)
                - 0.04 * (first.expected_attempts + second_weight * second.expected_attempts)
                - 0.04 * (first.expected_recoveries + second_weight * second.expected_recoveries)
                + 0.3 * expected_verified
                - 0.12 * (task_weight - expected_verified);
            let expected_budget_bonus =
                (f64::from(INITIAL_BUDGET) - expected_spend) / f64::from(INITIAL_BUDGET) * 0.15;
            let utility = step_reward + expected_terminal_reward + expected_budget_bonus;
            let _policy_identity = (first.expert, second.expert, first.tool, second.tool);
            best = best.max(utility);
        }
    }
    best
}

fn derive_seed(seed: u64, epoch: usize, episode: usize) -> u64 {
    let mut x = seed
        ^ (epoch as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (episode as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn supervised_update_budget(
    episodes: usize,
    warmstart_epochs: usize,
    training_epochs: usize,
) -> usize {
    episodes.saturating_mul(warmstart_epochs.saturating_add(training_epochs))
}

fn peak_rss_kib() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        fs::read_to_string("/proc/self/status")
            .ok()?
            .lines()
            .find(|line| line.starts_with("VmHWM:"))?
            .split_whitespace()
            .nth(1)?
            .parse()
            .ok()
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_initialization_repeats_after_the_configured_seed_is_reset() {
        let device = cpu_device();
        device.seed(828);
        let autodiff_device = device.clone().autodiff();
        let first_model = PraxisModel::new(OBS, 64, 12, ACTIONS, &autodiff_device).unwrap();
        let input = Tensor::from_data(
            TensorData::new(vec![0.125_f32; OBS], [1, OBS]),
            &autodiff_device,
        );
        let first = first_model
            .forward(
                input.clone(),
                first_model.core.initial_state(1, &autodiff_device).unwrap(),
                Tensor::zeros([1, 12], &autodiff_device),
            )
            .unwrap()
            .action_logits
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        device.seed(828);
        let second_model = PraxisModel::new(OBS, 64, 12, ACTIONS, &autodiff_device).unwrap();
        let second = second_model
            .forward(
                input,
                second_model
                    .core
                    .initial_state(1, &autodiff_device)
                    .unwrap(),
                Tensor::zeros([1, 12], &autodiff_device),
            )
            .unwrap()
            .action_logits
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert_eq!(first, second);
    }

    #[test]
    fn environment_uses_the_shared_versioned_observation_contract() {
        let observation = Environment::new(17).observation();
        assert_eq!(observation.len(), OBS);
        assert_eq!(OBS, 33);
        assert_eq!(ACTIONS, 12);
        assert!(observation.iter().all(|value| value.is_finite()));
    }

    fn probability_after_sgd_step(advantage: f32) -> f32 {
        let device = Device::flex();
        let train_device = device.clone().autodiff();
        let cross_entropy = CrossEntropyLossConfig::new().init(&train_device);
        let logits = Tensor::from_data(
            TensorData::new(vec![0.0_f32, 0.0, 0.0], [1, 3]),
            &train_device,
        )
        .require_grad();
        let action = Tensor::<1, Int>::from_data(TensorData::new(vec![1], [1]), &train_device);
        let before = activation::softmax(logits.clone(), 1)
            .into_data()
            .as_slice::<f32>()
            .unwrap()[1];
        let loss = reinforce_policy_loss(&cross_entropy, logits.clone(), action, advantage);
        let gradients = loss.backward();
        let gradient = logits
            .grad(&gradients)
            .unwrap()
            .into_data()
            .as_slice::<f32>()
            .unwrap()
            .to_vec();
        let stepped = Tensor::<2>::from_data(
            TensorData::new(
                vec![0.0_f32, 0.0, 0.0]
                    .into_iter()
                    .zip(gradient)
                    .map(|(logit, grad)| logit - 0.1 * grad)
                    .collect::<Vec<_>>(),
                [1, 3],
            ),
            &device,
        );
        let after = activation::softmax(stepped, 1)
            .into_data()
            .as_slice::<f32>()
            .unwrap()[1];
        assert_eq!(before, 1.0 / 3.0);
        after
    }

    fn ppo_probability_after_sgd_step(advantage: f32) -> f32 {
        ppo_probability_after_sgd_with_ratio(advantage, 1.0)
    }

    fn ppo_probability_after_sgd_with_ratio(advantage: f32, old_to_new_ratio: f32) -> f32 {
        let device = Device::flex();
        let train_device = device.clone().autodiff();
        let logits = Tensor::<2>::from_data(
            TensorData::new(vec![0.0_f32, 0.0, 0.0], [1, 3]),
            &train_device,
        )
        .require_grad();
        let before = activation::softmax(logits.clone(), 1)
            .into_data()
            .as_slice::<f32>()
            .unwrap()[1];
        let current_log_probability = (1.0_f32 / 3.0).ln();
        let old_log_probability = current_log_probability - old_to_new_ratio.ln();
        let loss = clipped_ppo_policy_loss(logits.clone(), 1, advantage, old_log_probability);
        let gradients = loss.backward();
        let gradient = logits
            .grad(&gradients)
            .unwrap()
            .into_data()
            .as_slice::<f32>()
            .unwrap()
            .to_vec();
        let stepped = Tensor::<2>::from_data(
            TensorData::new(
                vec![0.0_f32, 0.0, 0.0]
                    .into_iter()
                    .zip(gradient)
                    .map(|(logit, grad)| logit - 0.1 * grad)
                    .collect::<Vec<_>>(),
                [1, 3],
            ),
            &device,
        );
        let after = activation::softmax(stepped, 1)
            .into_data()
            .as_slice::<f32>()
            .unwrap()[1];
        assert_eq!(before, 1.0 / 3.0);
        after
    }

    #[test]
    fn positive_advantage_gradient_increases_selected_action_probability() {
        assert!(probability_after_sgd_step(1.0) > 1.0 / 3.0);
    }

    #[test]
    fn negative_advantage_gradient_decreases_selected_action_probability() {
        assert!(probability_after_sgd_step(-1.0) < 1.0 / 3.0);
    }

    #[test]
    fn clipped_ppo_positive_advantage_increases_action_probability() {
        assert!(ppo_probability_after_sgd_step(1.0) > 1.0 / 3.0);
    }

    #[test]
    fn clipped_ppo_negative_advantage_decreases_action_probability() {
        assert!(ppo_probability_after_sgd_step(-1.0) < 1.0 / 3.0);
    }

    #[test]
    fn ppo_upper_clip_branch_blocks_excess_positive_update() {
        let after = ppo_probability_after_sgd_with_ratio(1.0, 1.5);
        assert!((after - 1.0 / 3.0).abs() < 1.0e-6);
    }

    #[test]
    fn ppo_lower_clip_branch_blocks_excess_negative_update() {
        let after = ppo_probability_after_sgd_with_ratio(-1.0, 0.5);
        assert!((after - 1.0 / 3.0).abs() < 1.0e-6);
    }

    #[test]
    fn explained_variance_is_undefined_for_near_constant_returns() {
        assert_eq!(
            explained_variance(&[0.1, 0.2, 0.3], &[1.0, 1.00001, 0.99999]),
            None
        );
    }

    #[test]
    fn explained_variance_reports_finite_value_for_variable_returns() {
        assert_eq!(
            explained_variance(&[0.0, 1.0, 2.0], &[0.0, 1.0, 2.0]),
            Some(1.0)
        );
        assert_eq!(explained_variance(&[f32::NAN, 1.0], &[0.0, 1.0]), None);
    }

    #[test]
    fn singleton_episode_advantage_is_not_centered_to_zero() {
        assert_eq!(normalize_episode_advantages(&[-0.75]), vec![-0.75]);
    }

    #[test]
    fn multi_step_episode_advantages_are_standardized() {
        let normalized = normalize_episode_advantages(&[-1.0, 0.0, 1.0]);
        assert!(normalized.iter().sum::<f32>().abs() < 1.0e-6);
        assert!(normalized[0] < 0.0 && normalized[1] == 0.0 && normalized[2] > 0.0);
    }

    #[test]
    fn batch_normalization_keeps_single_step_samples_learnable() {
        let record = || StepRecord {
            observation: vec![],
            valid: vec![0],
            action: 0,
            reward: 0.0,
            value_estimate: 0.0,
            old_log_probability: 0.0,
        };
        let mut batch = vec![
            TrainingEpisode {
                records: vec![record()],
                returns: vec![-1.0],
                advantages: vec![-1.0],
            },
            TrainingEpisode {
                records: vec![record()],
                returns: vec![1.0],
                advantages: vec![1.0],
            },
        ];
        normalize_batch_advantages(&mut batch, AdvantageMode::Batch);
        assert!(batch[0].advantages[0] < 0.0);
        assert!(batch[1].advantages[0] > 0.0);
        assert!(
            batch
                .iter()
                .flat_map(|episode| &episode.advantages)
                .sum::<f32>()
                .abs()
                < 1.0e-6
        );
    }

    #[test]
    fn behavior_cloning_control_uses_heuristic_action_labels() {
        let (records, _) = rollout_heuristic(Environment::new(0xBC));
        let steps = teacher_imitation_steps(records);
        assert!(!steps.is_empty());
        assert!(steps
            .iter()
            .all(|step| step.executed_action == step.teacher_action));
        assert!(steps
            .iter()
            .all(|step| step.valid.contains(&step.teacher_action)));
    }

    #[test]
    fn dagger_teacher_label_does_not_drive_environment_transition() {
        let mut policy_env = Environment::new(0x00DA_66E2);
        let mut teacher_env = policy_env.clone();
        let observation = policy_env.observation();
        let valid = policy_env.valid_actions();
        let teacher_action = heuristic_action(&teacher_env, &valid);
        let policy_action = *valid
            .iter()
            .find(|action| **action != teacher_action)
            .expect("initial state exposes a learner alternative");
        teacher_env.step(Action::from(teacher_action));

        let (step, _) = apply_dagger_policy_action(
            &mut policy_env,
            observation.clone(),
            valid.clone(),
            policy_action,
        );

        assert_eq!(step.observation, observation);
        assert_eq!(step.valid, valid);
        assert_eq!(step.teacher_action, teacher_action);
        assert_eq!(step.executed_action, policy_action);
        assert_ne!(step.teacher_action, step.executed_action);
        assert_ne!(policy_env.observation(), teacher_env.observation());
        let mut learner_labeled_step = step.clone();
        learner_labeled_step.teacher_action = learner_labeled_step.executed_action;
        assert_eq!(step.observation, learner_labeled_step.observation);
        let mut teacher_digest = Sha256::new();
        let mut learner_digest = Sha256::new();
        update_imitation_digest(&mut teacher_digest, &step);
        update_imitation_digest(&mut learner_digest, &learner_labeled_step);
        assert_ne!(teacher_digest.finalize(), learner_digest.finalize());
        match Action::from(policy_action) {
            Action::Stop => assert!(policy_env.terminal),
            Action::Decompose => assert!(policy_env.decomposed),
            Action::SelectOtherTask => assert_eq!(policy_env.active, 1),
            _ => panic!("initial state selected an unexpected alternative action"),
        }
    }

    #[test]
    fn behavior_cloning_and_dagger_match_supervised_update_budgets() {
        let budget = supervised_update_budget(32, 1, 3);
        let behavior_cloning_updates = 32 * (1 + 3);
        let dagger_updates = 32 + 32 * 3;
        assert_eq!(budget, behavior_cloning_updates);
        assert_eq!(budget, dagger_updates);
    }

    #[test]
    fn curriculum_starts_independent_then_introduces_task_dependency() {
        let early = training_environment(7, 0, 4, true);
        let late = training_environment(8, 3, 4, true);
        assert_eq!(early.tasks[1].dependency, None);
        assert_eq!(late.tasks[1].dependency, Some(0));
        assert_eq!(
            training_environment(7, 0, 4, false).tasks[1].dependency,
            Environment::new(7).tasks[1].dependency
        );
    }

    #[test]
    fn dependencies_block_execution_until_verified() {
        let mut env = Environment::new(5);
        env.decomposed = true;
        env.active = 1;
        env.tasks[1].dependency = Some(0);
        assert!(!env.valid_actions().contains(&(Action::Execute as usize)));
    }

    #[test]
    fn exhausted_compute_can_be_reallocated_for_later_tasks() {
        let mut env = Environment::new(54);
        env.decomposed = true;
        env.tasks[0].expert = Some(env.tasks[0].kind);
        env.tasks[1].dependency = None;
        env.step(Action::AllocateSmall);
        env.compute_left = 0;
        env.active = 1;
        assert!(env
            .valid_actions()
            .contains(&(Action::AllocateSmall as usize)));
    }

    #[test]
    fn independent_task_can_run_without_first_task_verification() {
        let mut env = Environment::new(54);
        env.decomposed = true;
        env.tasks[0].outcome = Some(false);
        env.tasks[0].attempts = 2;
        env.tasks[1].dependency = None;
        assert!(env
            .valid_actions()
            .contains(&(Action::SelectOtherTask as usize)));
        env.step(Action::SelectOtherTask);
        assert_eq!(env.active, 1);
    }

    #[test]
    fn exhausted_independent_tasks_cannot_be_selected_in_a_free_loop() {
        let mut env = Environment::new(54);
        env.decomposed = true;
        env.tasks[0].dependency = None;
        env.tasks[1].dependency = None;
        for task in &mut env.tasks {
            task.outcome = Some(false);
            task.attempts = 2;
            task.verification_completed = true;
        }
        assert!(!env
            .valid_actions()
            .contains(&(Action::SelectOtherTask as usize)));
        assert_eq!(env.valid_actions(), vec![Action::Stop as usize]);
    }

    #[test]
    fn compute_and_tool_resources_are_conserved() {
        let mut env = Environment::new(9);
        env.decomposed = true;
        env.step(Action::AllocateSmall);
        assert_eq!(env.compute_left, 2);
        assert_eq!(env.budget, INITIAL_BUDGET - 1);
        env.tasks[0].tool_available = true;
        env.tasks[0].uncertainty = 0.9;
        env.step(Action::UseTool);
        assert_eq!(env.tool_calls_left, 1);
        assert!(env.tasks[0].uncertainty < 0.9);
    }

    #[test]
    fn outcome_requires_independent_verification_for_progress() {
        let mut env = Environment::new(2);
        env.decomposed = true;
        env.tasks[0].expert = Some(env.tasks[0].kind);
        env.allocated_slots = 2;
        env.compute_left = 2;
        env.tasks[0].outcome = Some(true);
        assert_eq!(env.evidence, 0);
        env.step(Action::Verify);
        assert_eq!(env.evidence, 1);
        assert!(env.tasks[0].verified);
    }

    #[test]
    fn failed_verification_is_once_only_and_recovery_requires_its_evidence() {
        let mut env = Environment::new(29);
        env.decomposed = true;
        env.tasks[0].outcome = Some(false);
        env.tasks[0].attempts = 1;
        assert!(env.valid_actions().contains(&(Action::Verify as usize)));
        assert!(!env.valid_actions().contains(&(Action::Recover as usize)));
        env.step(Action::Verify);
        assert!(!env.valid_actions().contains(&(Action::Verify as usize)));
        assert!(env.valid_actions().contains(&(Action::Recover as usize)));
    }

    #[test]
    fn recovery_clears_failed_candidate_but_conserves_cost() {
        let mut env = Environment::new(3);
        env.decomposed = true;
        env.tasks[0].outcome = Some(false);
        env.tasks[0].attempts = 1;
        env.tasks[0].verification_completed = true;
        let before = env.budget;
        env.step(Action::Recover);
        assert_eq!(env.tasks[0].outcome, None);
        assert!(!env.tasks[0].verification_completed);
        assert_eq!(env.tasks[0].expert, None);
        assert_eq!(env.budget, before - 1);
    }

    #[test]
    fn finite_oracle_has_at_least_random_expected_utility_and_is_finite() {
        let env = Environment::new(87);
        let value = exact_expected_utility(&env);
        assert!(value.is_finite() && value > 0.0);
        assert!(env.tasks.iter().all(|task| task.kind < EXPERTS));
    }

    #[test]
    fn every_nonterminal_state_has_a_valid_bounded_action() {
        for seed in 0..128 {
            let mut env = Environment::new(seed);
            let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0x5445_5354);
            for _ in 0..HORIZON {
                let valid = env.valid_actions();
                assert!(!valid.is_empty());
                let action = valid[rng.next_u32() as usize % valid.len()];
                env.step(Action::from(action));
                assert!(env.budget <= INITIAL_BUDGET);
                assert!(env.tool_calls_left <= 2);
                assert!(env.compute_left <= 4);
                if env.done() {
                    break;
                }
            }
        }
    }

    #[test]
    fn praxis_preparation_pins_disjoint_repeatable_splits_and_update_budget() {
        let args = Args::try_parse_from([
            "praxis_orchestration",
            "--episodes",
            "16",
            "--epochs",
            "2",
            "--seed",
            "7",
            "--prepare-only",
        ])
        .unwrap();
        let report = prepare_praxis_dataset(&args).unwrap();
        let repeated = prepare_praxis_dataset(&args).unwrap();
        assert_eq!(
            report.dataset_identities.train_split_sha256,
            repeated.dataset_identities.train_split_sha256
        );
        assert_eq!(
            report.dataset_identities.validation_split_sha256,
            repeated.dataset_identities.validation_split_sha256
        );
        assert_eq!(
            report.dataset_identities.test_split_sha256,
            repeated.dataset_identities.test_split_sha256
        );
        assert_ne!(
            report.dataset_identities.train_split_sha256,
            report.dataset_identities.validation_split_sha256
        );
        assert_ne!(
            report.dataset_identities.train_split_sha256,
            report.dataset_identities.test_split_sha256
        );
        assert_ne!(
            report.dataset_identities.validation_split_sha256,
            report.dataset_identities.test_split_sha256
        );
        assert_eq!(report.validation_episodes, 8);
        assert_eq!(report.test_episodes, 8);
        assert_eq!(report.max_optimizer_updates, 32);
        assert_eq!(report.parameter_count, 21_849);
        assert_eq!(
            report.dataset_identities.dataset_sha256,
            repeated.dataset_identities.dataset_sha256
        );
    }

    #[test]
    fn praxis_preparation_rejects_curriculum_and_over_budget_update_counts() {
        let mut args = Args::try_parse_from([
            "praxis_orchestration",
            "--episodes",
            "4096",
            "--epochs",
            "100",
            "--seed",
            "7",
            "--prepare-only",
        ])
        .unwrap();
        assert!(prepare_praxis_dataset(&args).is_err());
        args.episodes = 16;
        args.epochs = 2;
        args.curriculum = true;
        assert!(prepare_praxis_dataset(&args).is_err());
    }

    #[test]
    fn durable_dataset_pins_must_be_complete_and_match_before_training() {
        let report = prepare_praxis_dataset(
            &Args::try_parse_from([
                "praxis_orchestration",
                "--episodes",
                "16",
                "--epochs",
                "1",
                "--seed",
                "7",
                "--prepare-only",
            ])
            .unwrap(),
        )
        .unwrap();
        let mut args = Args::try_parse_from([
            "praxis_orchestration",
            "--episodes",
            "16",
            "--epochs",
            "1",
            "--seed",
            "7",
            "--expected-dataset-sha256",
            &report.dataset_identities.dataset_sha256,
            "--expected-train-split-sha256",
            &report.dataset_identities.train_split_sha256,
            "--expected-validation-split-sha256",
            &report.dataset_identities.validation_split_sha256,
            "--expected-test-split-sha256",
            &report.dataset_identities.test_split_sha256,
        ])
        .unwrap();
        validate_expected_dataset_pins(&args, &report.dataset_identities).unwrap();
        args.expected_test_split_sha256 = Some("0".repeat(64));
        assert!(validate_expected_dataset_pins(&args, &report.dataset_identities).is_err());
        args.expected_test_split_sha256 = None;
        assert!(validate_expected_dataset_pins(&args, &report.dataset_identities).is_err());
    }
}
