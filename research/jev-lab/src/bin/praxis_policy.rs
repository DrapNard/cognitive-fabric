//! Experimental recurrent Praxis policy for bounded tool orchestration.
//!
//! This is an imitation-learning experiment over a synthetic decision simulator,
//! not a production router or evidence of general cognitive ability.  The policy
//! maintains a learned latent state and chooses among typed cognitive actions.

use anyhow::{bail, Context, Result};
use burn::{
    module::Module,
    nn::loss::CrossEntropyLossConfig,
    optim::AdamConfig,
    tensor::{Device, Int, Tensor, TensorData},
};
use clap::Parser;
use cogfabric_jev_lab::jev_model::PraxisModel;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{fs, path::PathBuf, time::Instant};

const INPUT: usize = 8;
const STATE: usize = 16;
const MESSAGE: usize = 8;
const ACTIONS: usize = 5;
const HORIZON: usize = 6;
const SEED: u64 = 0x5052_4158_4953_3031;

#[derive(Module, Debug)]
struct Praxis {
    model: PraxisModel,
}

impl Praxis {
    fn new(device: &Device) -> Result<Self> {
        Ok(Self {
            model: PraxisModel::new(INPUT, STATE, MESSAGE, ACTIONS, device)?,
        })
    }

    fn step(
        &self,
        observation: Tensor<2>,
        latent: Tensor<2>,
    ) -> Result<(Tensor<2>, Tensor<2>, Tensor<2>)> {
        let batch = observation.shape()[0];
        let device = observation.device();
        let message = Tensor::zeros([batch, MESSAGE], &device);
        let output = self.model.forward(observation, latent, message)?;
        Ok((output.latent, output.action_logits, output.value))
    }

    fn initial_state(&self, batch: usize, device: &Device) -> Result<Tensor<2>> {
        self.model.core.initial_state(batch, device)
    }

    fn parameter_count(&self) -> usize {
        self.model.parameter_count()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
enum Action {
    Plan = 0,
    Execute = 1,
    Explore = 2,
    Verify = 3,
    Stop = 4,
}

#[derive(Clone, Copy, Debug)]
struct State {
    family: usize,
    progress: f32,
    confidence: f32,
    disagreement: f32,
    budget: f32,
    difficulty: f32,
    corrupted: bool,
    verified: bool,
    planned: bool,
    memory: f32,
}

impl State {
    fn observation(self, step: usize, rng: &mut Rng) -> [f32; INPUT] {
        // The accumulated evidence is intentionally omitted: the recurrent model
        // must infer it from the sequence of noisy evidence observations.
        let confidence_noise = if self.corrupted { 0.35 } else { 0.0 };
        let observed_confidence =
            (self.confidence + confidence_noise + rng.range(-0.15, 0.15)).clamp(0.0, 1.0);
        let evidence_truth = if self.corrupted {
            self.difficulty
        } else {
            1.0 - self.difficulty
        };
        let evidence = (evidence_truth + rng.range(-0.2, 0.2)).clamp(0.0, 1.0);
        [
            (self.family == 0) as u8 as f32,
            (self.family == 1) as u8 as f32,
            observed_confidence,
            self.progress,
            self.disagreement,
            self.budget,
            evidence,
            step as f32 / HORIZON as f32,
        ]
    }

    fn teacher_action(self) -> Action {
        // Hidden accumulated evidence makes the optimal decision depend on prior
        // observations, rather than a fixed one-step routing threshold.
        if !self.planned && self.budget > 0.08 {
            return Action::Plan;
        }
        if self.disagreement > 0.62 && self.budget > 0.12 {
            return Action::Verify;
        }
        if self.confidence > 0.83 && self.progress > 0.78 && self.verified {
            return Action::Stop;
        }
        if self.memory < 0.38 && self.budget > 0.22 {
            return Action::Explore;
        }
        if self.disagreement > 0.35 && self.budget > 0.1 {
            return Action::Verify;
        }
        if self.budget < 0.11 {
            return Action::Stop;
        }
        Action::Execute
    }

    fn ingest_evidence(&mut self, evidence: f32) {
        self.memory = (self.memory + (evidence - self.memory) * 0.35).clamp(0.0, 1.0);
    }

    fn apply(&mut self, action: Action) -> bool {
        let cost = match action {
            Action::Plan => 0.04,
            Action::Execute => 0.11,
            Action::Explore => 0.13,
            Action::Verify => 0.10,
            Action::Stop => 0.0,
        };
        if self.budget + f32::EPSILON < cost {
            return false;
        }
        let reliability = 1.0 - self.difficulty;
        match action {
            Action::Plan => {
                self.planned = true;
                self.budget -= 0.04;
            }
            Action::Execute => {
                let gain = 0.17 * reliability;
                self.progress = (self.progress + gain).clamp(0.0, 1.0);
                self.confidence = (self.confidence + gain * 0.75).clamp(0.0, 1.0);
                self.disagreement =
                    (self.disagreement + self.difficulty * 0.08 - 0.05).clamp(0.0, 1.0);
                self.budget -= 0.11;
            }
            Action::Explore => {
                self.memory = (self.memory + (reliability - self.memory) * 0.55).clamp(0.0, 1.0);
                self.disagreement = (self.disagreement - reliability * 0.12).clamp(0.0, 1.0);
                self.budget -= 0.13;
            }
            Action::Verify => {
                self.verified = true;
                self.disagreement =
                    (self.disagreement * (0.25 + self.difficulty * 0.4)).clamp(0.0, 1.0);
                self.confidence = (self.confidence * (0.7 + reliability * 0.3)).clamp(0.0, 1.0);
                self.budget -= 0.1;
            }
            Action::Stop => self.budget = 0.0,
        }
        self.budget = self.budget.max(0.0);
        true
    }

    fn task_succeeded(self) -> bool {
        self.progress >= 0.55 && self.verified && self.disagreement < 0.3
    }

    fn utility(self) -> f64 {
        (self.task_succeeded() as u8 as f64) - (1.0 - self.budget as f64) * 0.1
    }
}

#[derive(Clone)]
struct Episode {
    initial: State,
    observations: [[f32; INPUT]; HORIZON],
    labels: [i32; HORIZON],
    values: [f32; HORIZON],
}

#[derive(Parser)]
#[command(about = "Train and evaluate a synthetic recurrent Praxis orchestration policy")]
struct Args {
    #[arg(long, default_value_t = 2048)]
    episodes: usize,
    #[arg(long, default_value_t = 50)]
    epochs: usize,
    #[arg(long, default_value_t = 64)]
    batch_size: usize,
    #[arg(long, default_value_t = 0.003)]
    learning_rate: f64,
    #[arg(long, default_value_t = SEED)]
    seed: u64,
    #[arg(long)]
    output: PathBuf,
}

#[derive(Serialize)]
struct Report {
    experiment: &'static str,
    seed: u64,
    train_episodes: usize,
    train_corrupted_episodes: usize,
    clean_heldout_episodes: usize,
    corrupted_heldout_episodes: usize,
    shifted_heldout_episodes: usize,
    epochs: usize,
    parameter_count: usize,
    recurrent_action_accuracy: f64,
    stateless_action_accuracy: f64,
    corrupted_recurrent_action_accuracy: f64,
    corrupted_stateless_action_accuracy: f64,
    shifted_recurrent_action_accuracy: f64,
    shifted_stateless_action_accuracy: f64,
    clean_recurrent_utility: f64,
    clean_stateless_utility: f64,
    clean_teacher_utility: f64,
    clean_recurrent_success: f64,
    clean_stateless_success: f64,
    clean_teacher_success: f64,
    clean_recurrent_wins_ties_losses_vs_teacher: [usize; 3],
    corrupted_recurrent_utility: f64,
    corrupted_stateless_utility: f64,
    corrupted_teacher_utility: f64,
    corrupted_recurrent_success: f64,
    corrupted_stateless_success: f64,
    corrupted_teacher_success: f64,
    shifted_recurrent_utility: f64,
    shifted_stateless_utility: f64,
    shifted_teacher_utility: f64,
    shifted_recurrent_success: f64,
    shifted_stateless_success: f64,
    shifted_teacher_success: f64,
    shifted_oracle_utility: f64,
    shifted_oracle_success: f64,
    shifted_oracle_feasible_episodes: usize,
    stateless_parameter_count: usize,
    recurrent_parameter_count: usize,
    training_micros: u128,
    evaluation_micros: u128,
    peak_rss_kib: Option<u64>,
    dataset_sha256: String,
    checkpoint_sha256: String,
    provider_calls: usize,
    caveat: &'static str,
}

fn main() -> Result<()> {
    let args = Args::parse();
    if args.episodes < 64 || args.episodes > 100_000 || args.epochs == 0 || args.epochs > 500 {
        bail!("episodes must be 64..=100000 and epochs must be 1..=500");
    }
    if args.batch_size == 0
        || args.batch_size > args.episodes
        || !(0.0..=0.1).contains(&args.learning_rate)
    {
        bail!("batch-size or learning-rate is outside supported bounds");
    }
    let started = Instant::now();
    let mut rng = Rng(args.seed.max(1));
    let train = (0..args.episodes)
        .map(|_| make_episode(&mut rng, None, false))
        .collect::<Vec<_>>();
    let heldout_seed = args.seed ^ 0xa5a5_5a5a_d3c4_b2e1;
    let mut heldout_rng = Rng(heldout_seed.max(1));
    let clean = (0..512)
        .map(|_| make_episode(&mut heldout_rng, Some(false), false))
        .collect::<Vec<_>>();
    let corrupted = (0..512)
        .map(|_| make_episode(&mut heldout_rng, Some(true), false))
        .collect::<Vec<_>>();
    let shifted = (0..512)
        .map(|_| make_episode(&mut heldout_rng, None, true))
        .collect::<Vec<_>>();
    let shifted_oracle = shifted
        .iter()
        .map(|episode| optimal_outcome(episode.initial))
        .collect::<Vec<_>>();
    if shifted_oracle.iter().any(|outcome| !outcome.success) {
        bail!("redesigned shifted split contains a task with no feasible action sequence");
    }
    let shifted_oracle_summary = summarize(
        shifted_oracle
            .iter()
            .map(|outcome| outcome.utility)
            .collect(),
    );
    let dataset_sha256 = hash_episodes(&train, &clean, &corrupted, &shifted);
    let device = Device::flex();
    let train_started = Instant::now();
    let mut model_rng = Rng(args.seed ^ 0x4d4f_4445_4c31);
    let mut stateless_rng = Rng(args.seed ^ 0x4d4f_4445_4c31);
    device.seed(args.seed);
    let model = train_model(
        &train,
        args.epochs,
        args.batch_size,
        args.learning_rate,
        &mut model_rng,
        &device,
        true,
    )?;
    device.seed(args.seed);
    let stateless = train_model(
        &train,
        args.epochs,
        args.batch_size,
        args.learning_rate,
        &mut stateless_rng,
        &device,
        false,
    )?;
    let training_micros = train_started.elapsed().as_micros();
    if args.output.exists() {
        bail!("refusing to overwrite an existing Praxis checkpoint");
    }
    if let Some(parent) = args.output.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    model
        .clone()
        .save_file(&args.output)
        .context("saving Praxis candidate")?;
    let checkpoint_sha256 = hash_file(&args.output)?;
    let evaluation_started = Instant::now();
    let recurrent_action_accuracy = action_accuracy(&model, &clean, &device, true)?;
    let stateless_action_accuracy = action_accuracy(&stateless, &clean, &device, false)?;
    let corrupted_recurrent_action_accuracy = action_accuracy(&model, &corrupted, &device, true)?;
    let corrupted_stateless_action_accuracy =
        action_accuracy(&stateless, &corrupted, &device, false)?;
    let shifted_recurrent_action_accuracy = action_accuracy(&model, &shifted, &device, true)?;
    let shifted_stateless_action_accuracy = action_accuracy(&stateless, &shifted, &device, false)?;
    let clean_recurrent = evaluate_policy(&model, &clean, &device, true)?;
    let clean_stateless = evaluate_policy(&stateless, &clean, &device, false)?;
    let clean_teacher = evaluate_teacher(&clean);
    let corrupted_recurrent = evaluate_policy(&model, &corrupted, &device, true)?;
    let corrupted_stateless = evaluate_policy(&stateless, &corrupted, &device, false)?;
    let corrupted_teacher = evaluate_teacher(&corrupted);
    let shifted_recurrent = evaluate_policy(&model, &shifted, &device, true)?;
    let shifted_stateless = evaluate_policy(&stateless, &shifted, &device, false)?;
    let shifted_teacher = evaluate_teacher(&shifted);
    let wins = paired_outcomes(&clean_recurrent, &clean_teacher);
    let evaluation_micros = evaluation_started.elapsed().as_micros();
    let report = Report {
        experiment: "synthetic_two_family_recurrent_orchestration_optimal_policy_supervision",
        seed: args.seed,
        train_episodes: train.len(),
        train_corrupted_episodes: train.iter().filter(|episode| episode.initial.corrupted).count(),
        clean_heldout_episodes: clean.len(),
        corrupted_heldout_episodes: corrupted.len(),
        shifted_heldout_episodes: shifted.len(),
        epochs: args.epochs,
        parameter_count: model.parameter_count(),
        recurrent_action_accuracy,
        stateless_action_accuracy,
        corrupted_recurrent_action_accuracy,
        corrupted_stateless_action_accuracy,
        shifted_recurrent_action_accuracy,
        shifted_stateless_action_accuracy,
        clean_recurrent_utility: clean_recurrent.mean_utility,
        clean_stateless_utility: clean_stateless.mean_utility,
        clean_teacher_utility: clean_teacher.mean_utility,
        clean_recurrent_success: clean_recurrent.success_rate,
        clean_stateless_success: clean_stateless.success_rate,
        clean_teacher_success: clean_teacher.success_rate,
        clean_recurrent_wins_ties_losses_vs_teacher: wins,
        corrupted_recurrent_utility: corrupted_recurrent.mean_utility,
        corrupted_stateless_utility: corrupted_stateless.mean_utility,
        corrupted_teacher_utility: corrupted_teacher.mean_utility,
        corrupted_recurrent_success: corrupted_recurrent.success_rate,
        corrupted_stateless_success: corrupted_stateless.success_rate,
        corrupted_teacher_success: corrupted_teacher.success_rate,
        shifted_recurrent_utility: shifted_recurrent.mean_utility,
        shifted_stateless_utility: shifted_stateless.mean_utility,
        shifted_teacher_utility: shifted_teacher.mean_utility,
        shifted_recurrent_success: shifted_recurrent.success_rate,
        shifted_stateless_success: shifted_stateless.success_rate,
        shifted_teacher_success: shifted_teacher.success_rate,
        shifted_oracle_utility: shifted_oracle_summary.mean_utility,
        shifted_oracle_success: shifted_oracle_summary.success_rate,
        shifted_oracle_feasible_episodes: shifted_oracle.iter().filter(|outcome| outcome.success).count(),
        stateless_parameter_count: stateless.parameter_count(),
        recurrent_parameter_count: model.parameter_count(),
        training_micros,
        evaluation_micros,
        peak_rss_kib: peak_rss_kib(),
        dataset_sha256,
        checkpoint_sha256,
        provider_calls: 0,
        caveat: "Synthetic trajectories use exhaustive full-state optimal action sequences for supervised labels and an independently evaluated feasibility/utility upper bound. The shifted split is generated and oracle-checked before training. This remains a simulator experiment, not evidence of natural-task reasoning or production routing.",
    };
    println!("{}", serde_json::to_string_pretty(&report)?);
    eprintln!(
        "Praxis checkpoint: {} ({} bytes, elapsed {} ms)",
        args.output.display(),
        fs::metadata(&args.output)?.len(),
        started.elapsed().as_millis()
    );
    Ok(())
}

fn make_episode(rng: &mut Rng, force_corrupted: Option<bool>, shifted: bool) -> Episode {
    let corrupted = if shifted {
        false
    } else {
        force_corrupted.unwrap_or_else(|| rng.usize(4) == 0)
    };
    let mut state = State {
        family: if shifted { 1 } else { rng.usize(2) },
        progress: if shifted {
            // Shifted tasks have low confidence and high difficulty, but start
            // with enough verified progress to remain feasible within six
            // actions. The exhaustive oracle checks every held-out instance.
            rng.range(0.37, 0.44)
        } else {
            rng.range(0.0, 0.28)
        },
        confidence: if shifted {
            rng.range(0.05, 0.4)
        } else {
            rng.range(0.12, 0.62)
        },
        disagreement: if shifted {
            rng.range(0.05, 0.40)
        } else if corrupted {
            rng.range(0.66, 0.98)
        } else {
            rng.range(0.05, 0.62)
        },
        budget: if shifted {
            rng.range(0.7, 1.0)
        } else {
            rng.range(0.58, 1.0)
        },
        difficulty: if shifted {
            rng.range(0.62, 0.78)
        } else {
            rng.range(0.08, 0.82)
        },
        corrupted,
        verified: false,
        planned: false,
        memory: rng.range(0.05, 0.75),
    };
    let mut observations = [[0.0; INPUT]; HORIZON];
    let mut labels = [Action::Stop as i32; HORIZON];
    let initial = state;
    let oracle = optimal_outcome(initial);
    let oracle_actions = oracle.actions;
    let values = [oracle.utility as f32; HORIZON];
    for step in 0..HORIZON {
        observations[step] = state.observation(step, rng);
        state.ingest_evidence(observations[step][6]);
        let action = oracle_actions.get(step).copied().unwrap_or(Action::Stop);
        labels[step] = action as i32;
        assert!(state.apply(action), "oracle emitted an unaffordable action");
        if action == Action::Stop {
            break;
        }
    }
    Episode {
        initial,
        observations,
        labels,
        values,
    }
}

fn episode_tensors<'a>(
    episodes: impl Iterator<Item = &'a Episode>,
    step: usize,
    device: &Device,
) -> (Tensor<2>, Tensor<1, Int>) {
    let episodes = episodes.collect::<Vec<_>>();
    let inputs = episodes
        .iter()
        .flat_map(|ep| ep.observations[step])
        .collect::<Vec<_>>();
    let targets = episodes
        .iter()
        .map(|ep| ep.labels[step])
        .collect::<Vec<_>>();
    (
        Tensor::from_data(TensorData::new(inputs, [episodes.len(), INPUT]), device),
        Tensor::from_data(TensorData::new(targets, [episodes.len()]), device),
    )
}

#[derive(Default)]
struct Outcomes {
    values: Vec<f64>,
    mean_utility: f64,
    success_rate: f64,
}

fn train_model(
    episodes: &[Episode],
    epochs: usize,
    batch_size: usize,
    learning_rate: f64,
    rng: &mut Rng,
    device: &Device,
    recurrent: bool,
) -> Result<Praxis> {
    let train_device = device.clone().autodiff();
    let mut model = Praxis::new(&train_device)?;
    let mut optimizer = AdamConfig::new().init();
    let loss = CrossEntropyLossConfig::new().init(&train_device);
    for _ in 0..epochs {
        let mut order = (0..episodes.len()).collect::<Vec<_>>();
        deterministic_shuffle(&mut order, rng);
        for batch in order.chunks(batch_size) {
            let mut latent = model.initial_state(batch.len(), &train_device)?;
            let mut aggregate_loss = None;
            for step in 0..HORIZON {
                let (inputs, targets) =
                    episode_tensors(batch.iter().map(|&i| &episodes[i]), step, &train_device);
                let (next, logits, value) = model.step(inputs, latent)?;
                latent = if recurrent {
                    next
                } else {
                    Tensor::<2>::zeros([batch.len(), STATE], &train_device)
                };
                let action_loss = loss.forward(logits, targets).mean();
                let returns = batch
                    .iter()
                    .map(|&index| episodes[index].values[step])
                    .collect::<Vec<_>>();
                let value_targets =
                    Tensor::from_data(TensorData::new(returns, [batch.len(), 1]), &train_device);
                let value_loss = (value - value_targets).powf_scalar(2.0).mean();
                let step_loss = action_loss + value_loss * 0.2;
                aggregate_loss = Some(match aggregate_loss {
                    None => step_loss,
                    Some(total) => total + step_loss,
                });
            }
            let loss_value = aggregate_loss.context("empty sequence loss")? / HORIZON as f32;
            let grads = burn::optim::GradientsParams::from_grads(loss_value.backward(), &model);
            model = optimizer.step(learning_rate, model, grads);
        }
    }
    Ok(model.valid())
}

fn action_accuracy(
    model: &Praxis,
    episodes: &[Episode],
    device: &Device,
    recurrent: bool,
) -> Result<f64> {
    let mut correct = 0usize;
    let mut total = 0usize;
    for episode in episodes {
        let mut latent = model.initial_state(1, device)?;
        for step in 0..HORIZON {
            let input = Tensor::from_data(
                TensorData::new(episode.observations[step].to_vec(), [1, INPUT]),
                device,
            );
            let (next, logits, _) = model.step(input, latent)?;
            correct += (logits.argmax(1).into_data().as_slice::<i32>()?[0] == episode.labels[step])
                as usize;
            total += 1;
            latent = if recurrent {
                next
            } else {
                Tensor::<2>::zeros([1, STATE], device)
            };
        }
    }
    Ok(correct as f64 / total as f64)
}

fn evaluate_policy(
    model: &Praxis,
    episodes: &[Episode],
    device: &Device,
    recurrent: bool,
) -> Result<Outcomes> {
    let values = episodes
        .iter()
        .enumerate()
        .map(|(index, episode)| {
            let mut rng = Rng(0x1234_9876 ^ index as u64);
            rollout_policy(model, episode.initial, device, recurrent, &mut rng)
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(summarize(values))
}

fn evaluate_teacher(episodes: &[Episode]) -> Outcomes {
    let values = episodes
        .iter()
        .enumerate()
        .map(|(index, episode)| {
            let mut state = episode.initial;
            let mut rng = Rng(0x1234_9876 ^ index as u64);
            for step in 0..HORIZON {
                let obs = state.observation(step, &mut rng);
                state.ingest_evidence(obs[6]);
                let action = state.teacher_action();
                if !state.apply(action) {
                    return -1.0;
                }
                if action == Action::Stop {
                    break;
                }
            }
            state.utility()
        })
        .collect::<Vec<_>>();
    summarize(values)
}

fn rollout_policy(
    model: &Praxis,
    mut state: State,
    device: &Device,
    recurrent: bool,
    rng: &mut Rng,
) -> Result<f64> {
    let mut latent = model.initial_state(1, device)?;
    for step in 0..HORIZON {
        let obs = state.observation(step, rng);
        state.ingest_evidence(obs[6]);
        let input = Tensor::from_data(TensorData::new(obs.to_vec(), [1, INPUT]), device);
        let (next, logits, _) = model.step(input, latent)?;
        latent = if recurrent {
            next
        } else {
            Tensor::<2>::zeros([1, STATE], device)
        };
        let action = match logits.argmax(1).into_data().as_slice::<i32>()?[0] {
            0 => Action::Plan,
            1 => Action::Execute,
            2 => Action::Explore,
            3 => Action::Verify,
            _ => Action::Stop,
        };
        if !state.apply(action) {
            return Ok(-1.0);
        }
        if action == Action::Stop {
            break;
        }
    }
    Ok(state.utility())
}

fn summarize(values: Vec<f64>) -> Outcomes {
    let mean_utility = values.iter().sum::<f64>() / values.len() as f64;
    let success_rate =
        values.iter().filter(|&&value| value > 0.0).count() as f64 / values.len() as f64;
    Outcomes {
        values,
        mean_utility,
        success_rate,
    }
}

#[derive(Clone, Debug)]
struct OracleOutcome {
    success: bool,
    verified: bool,
    utility: f64,
    progress: f32,
    actions: Vec<Action>,
}

/// Exhaustive full-state oracle over every affordable action sequence up to the
/// episode horizon. It optimizes verified success first, then residual budget;
/// the oracle is an evaluation bound, never a model input or training label.
fn optimal_outcome(initial: State) -> OracleOutcome {
    fn search(state: State, remaining: usize) -> OracleOutcome {
        let terminal = OracleOutcome {
            success: state.task_succeeded(),
            verified: state.verified,
            utility: state.utility(),
            progress: state.progress,
            actions: Vec::new(),
        };
        if remaining == 0 {
            return terminal;
        }
        let mut best = terminal;
        for action in [
            Action::Plan,
            Action::Execute,
            Action::Explore,
            Action::Verify,
            Action::Stop,
        ] {
            let mut next = state;
            if !next.apply(action) {
                continue;
            }
            let mut candidate = if action == Action::Stop {
                OracleOutcome {
                    success: next.task_succeeded(),
                    verified: next.verified,
                    utility: next.utility(),
                    progress: next.progress,
                    actions: Vec::new(),
                }
            } else {
                search(next, remaining - 1)
            };
            candidate.actions.insert(0, action);
            if (candidate.success && !best.success)
                || (candidate.success && best.success && candidate.utility > best.utility)
                || (!candidate.success
                    && !best.success
                    && ((candidate.verified && !best.verified)
                        || (candidate.verified == best.verified
                            && candidate.progress > best.progress)))
            {
                best = candidate;
            }
        }
        best
    }
    search(initial, HORIZON)
}

fn paired_outcomes(policy: &Outcomes, teacher: &Outcomes) -> [usize; 3] {
    policy
        .values
        .iter()
        .zip(&teacher.values)
        .fold([0; 3], |mut counts, (p, t)| {
            counts[if p > t {
                0
            } else if p == t {
                1
            } else {
                2
            }] += 1;
            counts
        })
}

fn hash_episodes(
    train: &[Episode],
    clean: &[Episode],
    corrupted: &[Episode],
    shifted: &[Episode],
) -> String {
    let mut hasher = Sha256::new();
    for episode in train.iter().chain(clean).chain(corrupted).chain(shifted) {
        hasher.update((episode.initial.family as u64).to_le_bytes());
        for value in [
            episode.initial.progress,
            episode.initial.confidence,
            episode.initial.disagreement,
            episode.initial.budget,
            episode.initial.difficulty,
            episode.initial.memory,
        ] {
            hasher.update(value.to_le_bytes());
        }
        hasher.update([episode.initial.corrupted as u8]);
        for obs in episode.observations {
            for value in obs {
                hasher.update(value.to_le_bytes());
            }
        }
        for label in episode.labels {
            hasher.update(label.to_le_bytes());
        }
        for value in episode.values {
            hasher.update(value.to_le_bytes());
        }
    }
    format!("{:x}", hasher.finalize())
}

fn hash_file(path: &PathBuf) -> Result<String> {
    let bytes = fs::read(path).with_context(|| format!("reading checkpoint {}", path.display()))?;
    Ok(format!("{:x}", Sha256::digest(bytes)))
}

fn peak_rss_kib() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let status = fs::read_to_string("/proc/self/status").ok()?;
        status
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

fn deterministic_shuffle(items: &mut [usize], rng: &mut Rng) {
    for index in (1..items.len()).rev() {
        let other = rng.usize(index + 1);
        items.swap(index, other);
    }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn usize(&mut self, upper: usize) -> usize {
        (self.next() as usize) % upper
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u32 << 24) as f32
    }
    fn range(&mut self, min: f32, max: f32) -> f32 {
        min + (max - min) * self.unit()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn praxis_has_separate_recurrent_parameters_and_distinct_action_space() {
        let model = Praxis::new(&Device::flex()).unwrap();
        assert!(model.parameter_count() > 485);
        let observation = Tensor::from_data(
            TensorData::new(vec![0.1; INPUT], [1, INPUT]),
            &Device::flex(),
        );
        let latent = model.initial_state(1, &Device::flex()).unwrap();
        let (next, logits, value) = model.step(observation, latent).unwrap();
        assert_eq!(next.dims(), [1, STATE]);
        assert_eq!(logits.dims(), [1, ACTIONS]);
        assert_eq!(value.dims(), [1, 1]);
    }

    #[test]
    fn praxis_checkpoint_roundtrips_with_its_recurrent_policy_parameters() {
        let device = Device::flex();
        let model = Praxis::new(&device).unwrap();
        let path = std::env::temp_dir().join(format!("praxis-{}.bpk", uuid::Uuid::new_v4()));
        model.clone().save_file(&path).unwrap();
        let loaded = Praxis::new(&device).unwrap().try_load_file(&path).unwrap();
        let input = Tensor::from_data(TensorData::new(vec![0.2; INPUT], [1, INPUT]), &device);
        let latent = model.initial_state(1, &device).unwrap();
        let (_, expected, expected_value) = model.step(input.clone(), latent.clone()).unwrap();
        let (_, actual, actual_value) = loaded.step(input, latent).unwrap();
        assert_eq!(
            expected.into_data().as_slice::<f32>().unwrap(),
            actual.into_data().as_slice::<f32>().unwrap()
        );
        assert_eq!(
            expected_value.into_data().as_slice::<f32>().unwrap(),
            actual_value.into_data().as_slice::<f32>().unwrap()
        );
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn shared_praxis_model_can_overfit_a_repeated_episode() {
        let mut rng = Rng(0x4f56_4552_4649_5401);
        let sample = make_episode(&mut rng, Some(false), false);
        let episodes = vec![sample; 16];
        let device = Device::flex();
        device.seed(41);
        let model = train_model(&episodes, 240, 16, 0.003, &mut Rng(7), &device, true).unwrap();
        let accuracy = action_accuracy(&model, &episodes, &device, true).unwrap();
        assert!(accuracy >= 0.95, "repeated-episode accuracy={accuracy}");
    }

    #[test]
    fn teacher_requires_prior_plan_before_execution() {
        let state = State {
            family: 0,
            progress: 0.0,
            confidence: 0.2,
            disagreement: 0.1,
            budget: 0.9,
            difficulty: 0.4,
            corrupted: false,
            verified: false,
            planned: false,
            memory: 0.8,
        };
        assert_eq!(state.teacher_action(), Action::Plan);
    }

    #[test]
    fn corrupted_trajectory_preserves_a_disagreement_signal_for_critic_action() {
        let mut rng = Rng(12345);
        let episode = make_episode(&mut rng, Some(true), false);
        assert!(episode.initial.corrupted);
        assert!(episode.initial.disagreement > 0.62);
        assert!(episode.labels.contains(&(Action::Verify as i32)));
    }

    #[test]
    fn explore_applies_one_memory_transition_and_one_budget_charge() {
        let mut state = State {
            family: 0,
            progress: 0.0,
            confidence: 0.2,
            disagreement: 0.5,
            budget: 0.8,
            difficulty: 0.4,
            corrupted: false,
            verified: false,
            planned: true,
            memory: 0.2,
        };
        assert!(state.apply(Action::Explore));
        assert!((state.memory - 0.42).abs() < 1e-6);
        assert!((state.disagreement - (0.5 - 0.6 * 0.12)).abs() < 1e-6);
        assert!((state.budget - 0.67).abs() < 1e-6);
    }

    #[test]
    fn unaffordable_action_is_rejected_without_free_progress_or_budget_clamping() {
        let mut state = State {
            family: 0,
            progress: 0.2,
            confidence: 0.3,
            disagreement: 0.2,
            budget: 0.05,
            difficulty: 0.4,
            corrupted: false,
            verified: false,
            planned: true,
            memory: 0.2,
        };
        let before = state;
        assert!(!state.apply(Action::Execute));
        assert_eq!(state.progress, before.progress);
        assert_eq!(state.budget, before.budget);
        assert!(!state.verified);
    }

    #[test]
    fn exhaustive_oracle_confirms_the_original_shift_was_unsolvable() {
        let state = State {
            family: 1,
            progress: 0.16,
            confidence: 0.2,
            disagreement: 0.05,
            budget: 1.0,
            difficulty: 0.62,
            corrupted: false,
            verified: false,
            planned: true,
            memory: 0.8,
        };
        let oracle = optimal_outcome(state);
        assert!(!oracle.success);
        assert!(oracle.actions.len() <= HORIZON);
        assert!(oracle.actions.contains(&Action::Verify));
        let progress_ceiling: f32 = 0.16 + 5.0 * 0.17 * (1.0 - 0.62);
        assert!((progress_ceiling - 0.483).abs() < 1e-6);
        assert!(progress_ceiling < 0.55);
        assert!((oracle.progress - progress_ceiling).abs() < 1e-5);
    }

    #[test]
    fn redesigned_shifted_distribution_is_feasible_under_the_exhaustive_oracle() {
        let mut rng = Rng(0x5155_4152_414e_5449);
        for _ in 0..128 {
            let episode = make_episode(&mut rng, None, true);
            let oracle = optimal_outcome(episode.initial);
            assert!(oracle.success, "initial={:?}", episode.initial);
            assert!(oracle.actions.len() <= HORIZON);
            let mut final_state = episode.initial;
            for action in oracle.actions {
                assert!(final_state.apply(action), "oracle overspent task budget");
            }
            assert!(final_state.task_succeeded());
            assert!(final_state.budget >= 0.0);
        }
    }
}
