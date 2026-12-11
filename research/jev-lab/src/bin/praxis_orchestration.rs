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
    tensor::{activation, Device, Int, Tensor, TensorData},
};
use clap::{Parser, ValueEnum};
use cogfabric_jev_model::{ArtifactManifest, PraxisModel};
use rand_chacha::ChaCha8Rng;
use rand_core::{RngCore, SeedableRng};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{fs, path::PathBuf, time::Instant};

const TASKS: usize = 2;
const EXPERTS: usize = 3;
const HEADER: usize = 17;
const TASK_FEATURES: usize = 8;
const OBS: usize = HEADER + TASKS * TASK_FEATURES;
const ACTIONS: usize = 12;
const HORIZON: usize = 28;
const INITIAL_BUDGET: u8 = 12;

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
    #[arg(long, value_enum, default_value_t = AdvantageMode::Episode)]
    advantage_mode: AdvantageMode,
    #[arg(long, value_enum, default_value_t = PolicyObjective::ActorCritic)]
    objective: PolicyObjective,
    #[arg(long, default_value_t = 73191)]
    seed: u64,
    #[arg(long)]
    output_dir: Option<PathBuf>,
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

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Action {
    Decompose = 0,
    RouteExpert0 = 1,
    RouteExpert1 = 2,
    RouteExpert2 = 3,
    AllocateSmall = 4,
    AllocateLarge = 5,
    UseTool = 6,
    Execute = 7,
    Verify = 8,
    Recover = 9,
    SelectOtherTask = 10,
    Stop = 11,
}

impl Action {
    fn from(index: usize) -> Self {
        match index {
            0 => Self::Decompose,
            1 => Self::RouteExpert0,
            2 => Self::RouteExpert1,
            3 => Self::RouteExpert2,
            4 => Self::AllocateSmall,
            5 => Self::AllocateLarge,
            6 => Self::UseTool,
            7 => Self::Execute,
            8 => Self::Verify,
            9 => Self::Recover,
            10 => Self::SelectOtherTask,
            _ => Self::Stop,
        }
    }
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
        let mut out = vec![0.0; OBS];
        out[0] = self.decomposed as u8 as f32;
        out[1] = self.allocated_slots as f32 / 4.0;
        out[2] = self.compute_left as f32 / 4.0;
        out[3] = self.budget as f32 / INITIAL_BUDGET as f32;
        out[4] = self.tool_calls_left as f32 / 2.0;
        out[5] = self.evidence as f32 / TASKS as f32;
        out[6] = self.active as f32 / (TASKS - 1) as f32;
        out[7] = self.invalid_actions as f32 / HORIZON as f32;
        out[8] = self.tasks.iter().filter(|task| task.verified).count() as f32 / TASKS as f32;
        out[9] = self
            .tasks
            .iter()
            .filter(|task| task.outcome == Some(false))
            .count() as f32
            / TASKS as f32;
        if let Some(expert) = self.tasks[self.active].expert {
            out[10 + expert] = 1.0;
        }
        out[13] = match self.tasks[self.active].outcome {
            None => 1.0,
            Some(false) => -1.0,
            Some(true) => 0.5,
        };
        out[14] = self.tasks[self.active].attempts as f32 / 2.0;
        out[15] = self.tasks[self.active].tool_used as u8 as f32;
        out[16] = self.tasks[self.active].verification_completed as u8 as f32;
        for (index, task) in self.tasks.iter().enumerate() {
            let start = HEADER + index * TASK_FEATURES;
            out[start + task.kind] = 1.0;
            out[start + 3] = task.difficulty;
            out[start + 4] = task.uncertainty;
            out[start + 5] = task.tool_available as u8 as f32;
            out[start + 6] = task.verified as u8 as f32;
            out[start + 7] = task
                .dependency
                .map_or(0.0, |dependency| 1.0 + dependency as f32);
        }
        out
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
    optimizer: &'static str,
    evaluation_protocol: &'static str,
    seed: u64,
    train_episodes: usize,
    evaluation_episodes: usize,
    parameter_count: usize,
    optimizer_updates: usize,
    pretrain_epochs: usize,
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
    training_millis: u128,
    peak_rss_kib: Option<u64>,
    caveat: &'static str,
}

fn main() -> Result<()> {
    let args = Args::parse();
    if !(16..=4096).contains(&args.episodes)
        || args.epochs > 100
        || (args.epochs == 0 && args.pretrain_epochs == 0)
        || !(0.00001..=0.05).contains(&args.learning_rate)
        || !(0.0..=0.1).contains(&args.entropy_coefficient)
        || args.pretrain_epochs > 100
        || args.learning_rate == 0.0
    {
        bail!("Praxis orchestration run exceeds supported bounds");
    }
    if args.output_dir.as_ref().is_some_and(|path| path.exists()) {
        bail!("refusing to overwrite experiment output");
    }
    let device = Device::flex();
    device.seed(args.seed);
    let train_device = device.clone().autodiff();
    let mut model = PraxisModel::new(OBS, 64, 12, ACTIONS, &train_device)?;
    let mut optimizer = AdamConfig::new().init();
    let ce = CrossEntropyLossConfig::new().init(&train_device);
    let training_start = Instant::now();
    let mut updates = 0;
    for epoch in 0..args.pretrain_epochs {
        for episode_index in 0..args.episodes {
            let seed = derive_seed(args.seed ^ 0x4845_5552_5052_4554, epoch, episode_index);
            let (records, _) = rollout_heuristic(Environment::new(seed));
            if records.is_empty() {
                continue;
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
        }
    }
    for epoch in 0..args.epochs {
        let batch_size = if args.advantage_mode == AdvantageMode::Batch {
            8
        } else {
            1
        };
        for batch_start in (0..args.episodes).step_by(batch_size) {
            // Collection is on-policy within each small batch. We retain one
            // optimizer step per trajectory to keep the historical update
            // budget comparable while bounding policy staleness.
            let mut batch = Vec::with_capacity(batch_size);
            for episode_index in batch_start..(batch_start + batch_size).min(args.episodes) {
                let seed = derive_seed(args.seed, epoch, episode_index);
                let (records, _) =
                    rollout_model(&model, &device, Environment::new(seed), seed, false)?;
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
            }
        }
    }
    let training_millis = training_start.elapsed().as_millis();
    let model = model.valid();
    let evaluation_count = args.episodes.min(256);
    let mut learned = Vec::new();
    let mut learned_greedy = Vec::new();
    let mut heuristic = Vec::new();
    let mut random = Vec::new();
    let mut oracle_expected = 0.0;
    for index in 0..evaluation_count {
        let seed = derive_seed(args.seed ^ 0x4556_414c_0000_0001, 0, index);
        let initial = Environment::new(seed);
        oracle_expected += exact_expected_utility(&initial);
        learned.push(rollout_model(&model, &device, initial.clone(), seed, false)?.1);
        learned_greedy.push(rollout_model(&model, &device, initial.clone(), seed, true)?.1);
        heuristic.push(run_baseline(initial.clone(), seed, Baseline::Heuristic));
        random.push(run_baseline(initial, seed, Baseline::Random));
    }
    let mean = |items: &[EpisodeResult], select: fn(&EpisodeResult) -> f64| -> f64 {
        items.iter().map(select).sum::<f64>() / items.len().max(1) as f64
    };
    let report = Report {
        experiment: "jev_praxis_outcome_orchestration_v6",
        status: "experimental_not_engine_integrated",
        objective: if args.pretrain_epochs == 0 {
            "On-policy outcome optimization over executable task, expert, resource, tool, uncertainty, verification, and recovery transitions; no teacher action labels"
        } else if args.epochs == 0 {
            "Heuristic trajectory behavior-cloning warm start without outcome-based fine-tuning"
        } else {
            "Heuristic trajectory behavior-cloning warm start followed by on-policy outcome optimization over executable orchestration transitions"
        },
        optimizer: match args.objective {
            PolicyObjective::Reinforce => "REINFORCE outcome return with masked categorical entropy regularization",
            PolicyObjective::ActorCritic => "Correct-sign actor-critic policy gradient with recurrent value loss",
            PolicyObjective::Ppo => "Clipped PPO ratio objective with recurrent value loss",
        },
        evaluation_protocol: match args.advantage_mode {
            AdvantageMode::None => "Fresh procedural evaluation; unnormalized advantages; no task-family shift",
            AdvantageMode::Episode => "Fresh procedural evaluation; per-episode advantage normalization (single-step episodes retain raw advantage); no task-family shift",
            AdvantageMode::Batch => "Fresh procedural evaluation; advantages normalized over each 8-episode collection batch; no task-family shift",
        },
        seed: args.seed,
        train_episodes: args.episodes,
        evaluation_episodes: evaluation_count,
        parameter_count: model.parameter_count(),
        optimizer_updates: updates,
        pretrain_epochs: args.pretrain_epochs,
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
        dataset_sha256: dataset_hash(args.seed, args.episodes, args.epochs),
        training_millis,
        peak_rss_kib: peak_rss_kib(),
        caveat: "Procedural two-task benchmark, small sample and one seed. The finite-plan oracle exhaustively selects static per-task expert/tool/retry choices under conservative worst-case budget feasibility and computes expected return under the environment's stochastic model; it is an optimal restricted static plan, not an optimal dynamic policy. The heuristic uses task labels directly. Results do not establish external transfer or deployment capability.",
    };
    if let Some(directory) = args.output_dir {
        fs::create_dir_all(&directory)?;
        let checkpoint_path = directory.join("praxis-orchestration.bpk");
        model.clone().save_file(&checkpoint_path)?;
        let checkpoint = fs::read(&checkpoint_path)?;
        let manifest = ArtifactManifest::for_praxis(
            "praxis.outcome-orchestration.v6.64",
            &model,
            updates as u64,
            &checkpoint,
        );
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
    let clipped = ratio.clamp(0.8, 1.2) * advantage;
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

fn dataset_hash(seed: u64, episodes: usize, epochs: usize) -> String {
    let mut digest = Sha256::new();
    digest.update(b"jev-praxis-orchestration-v2\0");
    digest.update(seed.to_le_bytes());
    digest.update((episodes as u64).to_le_bytes());
    digest.update((epochs as u64).to_le_bytes());
    for epoch in 0..epochs {
        for episode in 0..episodes {
            let environment = Environment::new(derive_seed(seed, epoch, episode));
            for task in environment.tasks {
                digest.update((task.kind as u64).to_le_bytes());
                digest.update(task.difficulty.to_bits().to_le_bytes());
                digest.update(task.uncertainty.to_bits().to_le_bytes());
                digest.update([task.tool_available as u8]);
                digest.update([task.dependency.map_or(u8::MAX, |value| value as u8)]);
            }
        }
    }
    format!("{:x}", digest.finalize())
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
        let loss = clipped_ppo_policy_loss(logits.clone(), 1, advantage, (1.0_f32 / 3.0).ln());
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
}
