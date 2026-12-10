//! Research experiment for learned Noesis-to-Praxis latent communication.
//!
//! Three jointly trained policy pairs differ only in which Noesis message fields
//! are exposed to Praxis: latent+structured, structured-only, or zero-message.
//! All results use a synthetic task simulator and are not production evidence.

use anyhow::{bail, Context, Result};
use burn::{
    module::Module,
    nn::{loss::CrossEntropyLossConfig, Linear, LinearConfig},
    optim::AdamConfig,
    tensor::{activation, Device, Int, Tensor, TensorData},
};
use clap::Parser;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

const OBS: usize = 8;
const NOESIS_STATE: usize = 8;
const PRAXIS_STATE: usize = 12;
const ACTIONS: usize = 5;
const HORIZON: usize = 6;
const SEED: u64 = 0x4a45_565f_434f_4f52;
const MESSAGE: usize = NOESIS_STATE + 1 + ACTIONS;

#[derive(Module, Debug)]
struct Noesis {
    recurrent: Linear,
    message_head: Linear,
    confidence_head: Linear,
    proposal_head: Linear,
}

impl Noesis {
    fn new(device: &Device) -> Self {
        Self {
            recurrent: LinearConfig::new(OBS + NOESIS_STATE, NOESIS_STATE).init(device),
            message_head: LinearConfig::new(NOESIS_STATE, NOESIS_STATE).init(device),
            confidence_head: LinearConfig::new(NOESIS_STATE, 1).init(device),
            proposal_head: LinearConfig::new(NOESIS_STATE, ACTIONS).init(device),
        }
    }

    fn step(&self, observation: Tensor<2>, state: Tensor<2>) -> NoesisOutput {
        let hidden = self
            .recurrent
            .forward(Tensor::cat(vec![observation, state], 1))
            .tanh();
        let latent_message = self.message_head.forward(hidden.clone()).tanh();
        let confidence = activation::sigmoid(self.confidence_head.forward(hidden.clone()));
        let proposal_logits = self.proposal_head.forward(hidden.clone());
        let proposal = activation::softmax(proposal_logits.clone(), 1);
        NoesisOutput {
            state: hidden,
            latent_message,
            confidence,
            proposal,
            proposal_logits,
        }
    }
}

struct NoesisOutput {
    state: Tensor<2>,
    latent_message: Tensor<2>,
    confidence: Tensor<2>,
    proposal: Tensor<2>,
    proposal_logits: Tensor<2>,
}

#[derive(Module, Debug)]
struct Praxis {
    recurrent: Linear,
    action: Linear,
}

#[derive(Module, Debug)]
struct CognitivePair {
    noesis: Noesis,
    praxis: Praxis,
}

impl Praxis {
    fn new(device: &Device) -> Self {
        Self {
            recurrent: LinearConfig::new(OBS + MESSAGE + PRAXIS_STATE, PRAXIS_STATE).init(device),
            action: LinearConfig::new(PRAXIS_STATE, ACTIONS).init(device),
        }
    }

    fn step(
        &self,
        observation: Tensor<2>,
        message: Tensor<2>,
        state: Tensor<2>,
    ) -> (Tensor<2>, Tensor<2>) {
        let hidden = self
            .recurrent
            .forward(Tensor::cat(vec![observation, message, state], 1))
            .tanh();
        let logits = self.action.forward(hidden.clone());
        (hidden, logits)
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
struct SimState {
    family: usize,
    progress: f32,
    confidence: f32,
    disagreement: f32,
    budget: f32,
    difficulty: f32,
    evidence_memory: f32,
    planned: bool,
    verified: bool,
    corrupted: bool,
}

impl SimState {
    fn observe(self, step: usize, rng: &mut Rng) -> [f32; OBS] {
        let confidence_bias = if self.corrupted { 0.35 } else { 0.0 };
        let evidence_truth = if self.corrupted {
            self.difficulty
        } else {
            1.0 - self.difficulty
        };
        [
            (self.family == 0) as u8 as f32,
            (self.family == 1) as u8 as f32,
            (self.confidence + confidence_bias + rng.range(-0.15, 0.15)).clamp(0.0, 1.0),
            self.progress,
            self.disagreement,
            self.budget,
            (evidence_truth + rng.range(-0.2, 0.2)).clamp(0.0, 1.0),
            step as f32 / HORIZON as f32,
        ]
    }

    fn teacher(self) -> Action {
        if !self.planned && self.budget > 0.08 {
            return Action::Plan;
        }
        if self.disagreement > 0.62 && self.budget > 0.12 {
            return Action::Verify;
        }
        if self.progress > 0.78 && self.confidence > 0.83 && self.verified {
            return Action::Stop;
        }
        if self.evidence_memory < 0.38 && self.budget > 0.22 {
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

    fn target_message(self) -> [f32; NOESIS_STATE] {
        [
            self.difficulty,
            self.evidence_memory,
            self.progress,
            self.confidence,
            self.disagreement,
            self.budget,
            self.planned as u8 as f32,
            self.verified as u8 as f32,
        ]
    }

    fn update_evidence(&mut self, evidence: f32) {
        self.evidence_memory =
            (self.evidence_memory + (evidence - self.evidence_memory) * 0.35).clamp(0.0, 1.0);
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
                self.confidence = (self.confidence + 0.75 * gain).clamp(0.0, 1.0);
                self.disagreement =
                    (self.disagreement + self.difficulty * 0.08 - 0.05).clamp(0.0, 1.0);
                self.budget -= 0.11;
            }
            Action::Explore => {
                self.evidence_memory = (self.evidence_memory
                    + (reliability - self.evidence_memory) * 0.55)
                    .clamp(0.0, 1.0);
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

    fn success(self) -> bool {
        self.progress >= 0.55 && self.verified && self.disagreement < 0.3
    }
    fn utility(self) -> f64 {
        self.success() as u8 as f64 - (1.0 - self.budget as f64) * 0.1
    }
}

#[derive(Clone)]
struct Episode {
    initial: SimState,
    obs: [[f32; OBS]; HORIZON],
    actions: [i32; HORIZON],
    messages: [[f32; NOESIS_STATE]; HORIZON],
    confidences: [f32; HORIZON],
    verified_outcome: bool,
}

#[derive(Clone, Copy)]
enum Mode {
    Full,
    StructuredOnly,
    Zero,
}
impl Mode {
    fn name(self) -> &'static str {
        match self {
            Self::Full => "latent_plus_structured",
            Self::StructuredOnly => "structured_only",
            Self::Zero => "zero_message",
        }
    }
    fn mask_latent(self) -> bool {
        matches!(self, Self::Full)
    }
    fn mask_structured(self) -> bool {
        !matches!(self, Self::Zero)
    }
}

#[derive(Parser)]
#[command(about = "Compare learned Noesis-to-Praxis communication under matched budgets")]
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
    output_dir: PathBuf,
}

#[derive(Serialize)]
struct VariantReport {
    mode: &'static str,
    noesis_parameters: usize,
    praxis_parameters: usize,
    recurrent_action_accuracy: f64,
    corrupted_action_accuracy: f64,
    shifted_action_accuracy: f64,
    clean_utility: f64,
    clean_success: f64,
    clean_teacher_utility: f64,
    clean_teacher_success: f64,
    corrupted_utility: f64,
    corrupted_success: f64,
    corrupted_teacher_utility: f64,
    corrupted_teacher_success: f64,
    shifted_utility: f64,
    shifted_success: f64,
    shifted_teacher_utility: f64,
    shifted_teacher_success: f64,
    shifted_oracle_utility: f64,
    shifted_oracle_success: f64,
    shifted_oracle_feasible_episodes: usize,
    paired_clean_wins_ties_losses_vs_teacher: [usize; 3],
    noesis_checkpoint_sha256: String,
    praxis_checkpoint_sha256: String,
}

#[derive(Serialize)]
struct Report {
    seed: u64,
    train_episodes: usize,
    train_corrupted_episodes: usize,
    train_verified_success_rate: f64,
    clean_test_episodes: usize,
    corrupted_test_episodes: usize,
    shifted_test_episodes: usize,
    epochs: usize,
    batch_size: usize,
    updates_per_variant: usize,
    data_sha256: String,
    training_micros: u128,
    evaluation_micros: u128,
    peak_rss_kib: Option<u64>,
    paired_full_vs_structured_clean: [usize; 3],
    paired_full_vs_zero_clean: [usize; 3],
    paired_full_vs_structured_corrupted: [usize; 3],
    paired_full_vs_zero_corrupted: [usize; 3],
    variants: Vec<VariantReport>,
    provider_calls: usize,
    caveat: &'static str,
}

fn main() -> Result<()> {
    let args = Args::parse();
    if args.episodes < 64
        || args.episodes > 100_000
        || args.epochs == 0
        || args.epochs > 500
        || args.batch_size == 0
        || args.batch_size > args.episodes
        || !(0.0..=0.1).contains(&args.learning_rate)
    {
        bail!("training arguments outside bounded supported range");
    }
    if args.output_dir.exists() {
        bail!("refusing to overwrite an existing coordination checkpoint directory");
    }
    fs::create_dir_all(&args.output_dir)?;
    let started = Instant::now();
    let mut data_rng = Rng(args.seed.max(1));
    let train = (0..args.episodes)
        .map(|_| make_episode(&mut data_rng, None, false))
        .collect::<Vec<_>>();
    let mut test_rng = Rng((args.seed ^ 0xa5a5_5a5a_d3c4_b2e1).max(1));
    let clean = (0..512)
        .map(|_| make_episode(&mut test_rng, Some(false), false))
        .collect::<Vec<_>>();
    let corrupt = (0..512)
        .map(|_| make_episode(&mut test_rng, Some(true), false))
        .collect::<Vec<_>>();
    let shifted = (0..512)
        .map(|_| make_episode(&mut test_rng, None, true))
        .collect::<Vec<_>>();
    let shifted_oracle = shifted
        .iter()
        .map(|episode| optimal_outcome(episode.initial))
        .collect::<Vec<_>>();
    if shifted_oracle.iter().any(|outcome| !outcome.success) {
        bail!("redesigned coordination split contains an infeasible held-out task");
    }
    let shifted_oracle_utility = mean(
        &shifted_oracle
            .iter()
            .map(|outcome| outcome.utility)
            .collect::<Vec<_>>(),
    );
    let data_sha256 = hash_data(&[&train, &clean, &corrupt, &shifted]);
    let device = Device::flex();
    let mut training_micros = 0u128;
    let mut evaluation_micros = 0u128;
    let mut results = Vec::new();
    let mut clean_outcomes = Vec::new();
    let mut corrupt_outcomes = Vec::new();
    for (mode, mode_seed) in [
        (Mode::Full, args.seed),
        (Mode::StructuredOnly, args.seed),
        (Mode::Zero, args.seed),
    ] {
        device.seed(mode_seed);
        let mut shuffle_rng = Rng(mode_seed ^ 0x5452_4149_4e53_4551);
        let train_start = Instant::now();
        let (noesis, praxis) = train_pair(&train, &args, &mut shuffle_rng, &device, mode)?;
        training_micros += train_start.elapsed().as_micros();
        let key = mode.name();
        let noesis_path = args.output_dir.join(format!("{key}-noesis.bpk"));
        let praxis_path = args.output_dir.join(format!("{key}-praxis.bpk"));
        noesis.clone().save_file(&noesis_path)?;
        praxis.clone().save_file(&praxis_path)?;
        let eval_start = Instant::now();
        let clean_actions = action_accuracy(&noesis, &praxis, &clean, &device, mode)?;
        let corrupt_actions = action_accuracy(&noesis, &praxis, &corrupt, &device, mode)?;
        let shift_actions = action_accuracy(&noesis, &praxis, &shifted, &device, mode)?;
        let clean_values = rollout(&noesis, &praxis, &clean, &device, mode)?;
        let corrupt_values = rollout(&noesis, &praxis, &corrupt, &device, mode)?;
        let shifted_values = rollout(&noesis, &praxis, &shifted, &device, mode)?;
        let clean_teacher = teacher_values(&clean);
        let corrupt_teacher = teacher_values(&corrupt);
        let shifted_teacher = teacher_values(&shifted);
        clean_outcomes.push(clean_values.clone());
        corrupt_outcomes.push(corrupt_values.clone());
        evaluation_micros += eval_start.elapsed().as_micros();
        results.push(VariantReport {
            mode: key,
            noesis_parameters: count_noesis(),
            praxis_parameters: count_praxis(),
            recurrent_action_accuracy: clean_actions,
            corrupted_action_accuracy: corrupt_actions,
            shifted_action_accuracy: shift_actions,
            clean_utility: mean(&clean_values),
            clean_success: success_rate(&clean_values),
            clean_teacher_utility: mean(&clean_teacher),
            clean_teacher_success: success_rate(&clean_teacher),
            corrupted_utility: mean(&corrupt_values),
            corrupted_success: success_rate(&corrupt_values),
            corrupted_teacher_utility: mean(&corrupt_teacher),
            corrupted_teacher_success: success_rate(&corrupt_teacher),
            shifted_utility: mean(&shifted_values),
            shifted_success: success_rate(&shifted_values),
            shifted_teacher_utility: mean(&shifted_teacher),
            shifted_teacher_success: success_rate(&shifted_teacher),
            shifted_oracle_utility,
            shifted_oracle_success: 1.0,
            shifted_oracle_feasible_episodes: shifted_oracle
                .iter()
                .filter(|outcome| outcome.success)
                .count(),
            paired_clean_wins_ties_losses_vs_teacher: paired(&clean_values, &clean_teacher),
            noesis_checkpoint_sha256: hash_file(&noesis_path)?,
            praxis_checkpoint_sha256: hash_file(&praxis_path)?,
        });
    }
    let report = Report {
        seed: args.seed,
        train_episodes: train.len(),
        train_corrupted_episodes: train.iter().filter(|x| x.initial.corrupted).count(),
        train_verified_success_rate: train.iter().filter(|x| x.verified_outcome).count() as f64 / train.len() as f64,
        clean_test_episodes: clean.len(),
        corrupted_test_episodes: corrupt.len(),
        shifted_test_episodes: shifted.len(),
        epochs: args.epochs,
        batch_size: args.batch_size,
        updates_per_variant: args.epochs * train.len().div_ceil(args.batch_size),
        data_sha256,
        training_micros,
        evaluation_micros,
        peak_rss_kib: peak_rss(),
        paired_full_vs_structured_clean: paired(&clean_outcomes[0], &clean_outcomes[1]),
        paired_full_vs_zero_clean: paired(&clean_outcomes[0], &clean_outcomes[2]),
        paired_full_vs_structured_corrupted: paired(&corrupt_outcomes[0], &corrupt_outcomes[1]),
        paired_full_vs_zero_corrupted: paired(&corrupt_outcomes[0], &corrupt_outcomes[2]),
        variants: results,
        provider_calls: 0,
    caveat: "Synthetic simulator trajectories use exhaustive full-state optimal action sequences for task labels and a held-out feasibility/utility oracle. Communication ablations establish only simulator behavior, not independent reasoning, natural tasks, or production performance. Permissions and tool authority remain outside both models.",
    };
    println!("{}", serde_json::to_string_pretty(&report)?);
    eprintln!(
        "Coordination model candidates saved under {} (elapsed {} ms)",
        args.output_dir.display(),
        started.elapsed().as_millis()
    );
    Ok(())
}

fn train_pair(
    data: &[Episode],
    args: &Args,
    rng: &mut Rng,
    device: &Device,
    mode: Mode,
) -> Result<(Noesis, Praxis)> {
    let train_device = device.clone().autodiff();
    let mut pair = CognitivePair {
        noesis: Noesis::new(&train_device),
        praxis: Praxis::new(&train_device),
    };
    let mut optimizer = AdamConfig::new().init();
    let ce = CrossEntropyLossConfig::new().init(&train_device);
    for _ in 0..args.epochs {
        let mut order = (0..data.len()).collect::<Vec<_>>();
        shuffle(&mut order, rng);
        for batch in order.chunks(args.batch_size) {
            let mut n_state = Tensor::<2>::zeros([batch.len(), NOESIS_STATE], &train_device);
            let mut p_state = Tensor::<2>::zeros([batch.len(), PRAXIS_STATE], &train_device);
            let mut total_loss = None;
            for step in 0..HORIZON {
                let (obs, actions, target_message, target_confidence) =
                    batch_tensors(batch.iter().map(|&i| &data[i]), step, &train_device);
                let n = pair.noesis.step(obs.clone(), n_state);
                n_state = n.state.clone();
                let message = communication(&n, mode);
                let (p_next, action_logits) = pair.praxis.step(obs, message, p_state);
                p_state = p_next;
                let action_loss = ce.forward(action_logits, actions).mean();
                let proposal_loss = ce
                    .forward(
                        n.proposal_logits,
                        target_actions(batch.iter().map(|&i| &data[i]), step, &train_device),
                    )
                    .mean();
                let message_loss = (n.latent_message.clone() - target_message)
                    .powf_scalar(2.0)
                    .mean();
                let confidence_loss = (n.confidence.clone() - target_confidence)
                    .powf_scalar(2.0)
                    .mean();
                let step_loss =
                    action_loss + proposal_loss * 0.2 + message_loss * 0.35 + confidence_loss * 0.2;
                total_loss = Some(match total_loss {
                    None => step_loss,
                    Some(acc) => acc + step_loss,
                });
            }
            let loss = total_loss.context("empty coordination trajectory")? / HORIZON as f32;
            let grads = burn::optim::GradientsParams::from_grads(loss.backward(), &pair);
            pair = optimizer.step(args.learning_rate, pair, grads);
        }
    }
    Ok((pair.noesis.valid(), pair.praxis.valid()))
}

fn communication(output: &NoesisOutput, mode: Mode) -> Tensor<2> {
    let batch = output.latent_message.dims()[0];
    let latent = if mode.mask_latent() {
        output.latent_message.clone()
    } else {
        Tensor::<2>::zeros([batch, NOESIS_STATE], &output.latent_message.device())
    };
    let structured = if mode.mask_structured() {
        Tensor::cat(vec![output.confidence.clone(), output.proposal.clone()], 1)
    } else {
        Tensor::<2>::zeros([batch, 1 + ACTIONS], &output.confidence.device())
    };
    Tensor::cat(vec![latent, structured], 1)
}

fn batch_tensors<'a>(
    episodes: impl Iterator<Item = &'a Episode>,
    step: usize,
    device: &Device,
) -> (Tensor<2>, Tensor<1, Int>, Tensor<2>, Tensor<2>) {
    let episodes = episodes.collect::<Vec<_>>();
    let obs = episodes
        .iter()
        .flat_map(|x| x.obs[step])
        .collect::<Vec<_>>();
    let actions = episodes.iter().map(|x| x.actions[step]).collect::<Vec<_>>();
    let messages = episodes
        .iter()
        .flat_map(|x| x.messages[step])
        .collect::<Vec<_>>();
    let confidence = episodes
        .iter()
        .map(|x| x.confidences[step])
        .collect::<Vec<_>>();
    (
        Tensor::from_data(TensorData::new(obs, [episodes.len(), OBS]), device),
        Tensor::from_data(TensorData::new(actions, [episodes.len()]), device),
        Tensor::from_data(
            TensorData::new(messages, [episodes.len(), NOESIS_STATE]),
            device,
        ),
        Tensor::from_data(TensorData::new(confidence, [episodes.len(), 1]), device),
    )
}

fn target_actions<'a>(
    episodes: impl Iterator<Item = &'a Episode>,
    step: usize,
    device: &Device,
) -> Tensor<1, Int> {
    let targets = episodes.map(|x| x.actions[step]).collect::<Vec<_>>();
    Tensor::from_data(TensorData::new(targets.clone(), [targets.len()]), device)
}

fn action_accuracy(
    noesis: &Noesis,
    praxis: &Praxis,
    data: &[Episode],
    device: &Device,
    mode: Mode,
) -> Result<f64> {
    let mut correct = 0usize;
    let mut total = 0usize;
    for episode in data {
        let mut ns = Tensor::<2>::zeros([1, NOESIS_STATE], device);
        let mut ps = Tensor::<2>::zeros([1, PRAXIS_STATE], device);
        for step in 0..HORIZON {
            let obs = Tensor::from_data(
                TensorData::new(episode.obs[step].to_vec(), [1, OBS]),
                device,
            );
            let n = noesis.step(obs.clone(), ns);
            ns = n.state.clone();
            let (next, logits) = praxis.step(obs, communication(&n, mode), ps);
            ps = next;
            correct += (logits.argmax(1).into_data().as_slice::<i32>()?[0] == episode.actions[step])
                as usize;
            total += 1;
        }
    }
    Ok(correct as f64 / total as f64)
}

fn rollout(
    noesis: &Noesis,
    praxis: &Praxis,
    episodes: &[Episode],
    device: &Device,
    mode: Mode,
) -> Result<Vec<f64>> {
    episodes
        .iter()
        .enumerate()
        .map(|(index, episode)| {
            let mut rng = Rng(0x1234_9876 ^ index as u64);
            let mut state = episode.initial;
            let mut ns = Tensor::<2>::zeros([1, NOESIS_STATE], device);
            let mut ps = Tensor::<2>::zeros([1, PRAXIS_STATE], device);
            for step in 0..HORIZON {
                let obs_arr = state.observe(step, &mut rng);
                state.update_evidence(obs_arr[6]);
                let obs = Tensor::from_data(TensorData::new(obs_arr.to_vec(), [1, OBS]), device);
                let n = noesis.step(obs.clone(), ns);
                ns = n.state.clone();
                let (next, logits) = praxis.step(obs, communication(&n, mode), ps);
                ps = next;
                let action = action_from(logits.argmax(1).into_data().as_slice::<i32>()?[0]);
                if !state.apply(action) {
                    return Ok(-1.0);
                }
                if action == Action::Stop {
                    break;
                }
            }
            Ok(state.utility())
        })
        .collect()
}

fn teacher_values(data: &[Episode]) -> Vec<f64> {
    data.iter()
        .enumerate()
        .map(|(index, ep)| {
            let mut state = ep.initial;
            let mut rng = Rng(0x1234_9876 ^ index as u64);
            for step in 0..HORIZON {
                let obs = state.observe(step, &mut rng);
                state.update_evidence(obs[6]);
                let action = state.teacher();
                if !state.apply(action) {
                    return -1.0;
                }
                if action == Action::Stop {
                    break;
                }
            }
            state.utility()
        })
        .collect()
}

#[derive(Clone, Debug)]
struct OracleOutcome {
    success: bool,
    verified: bool,
    utility: f64,
    progress: f32,
    actions: Vec<Action>,
}

/// Full-state exhaustive feasibility and optimal-utility oracle. The bounded
/// action tree is used only to audit benchmark feasibility and baseline scores.
fn optimal_outcome(initial: SimState) -> OracleOutcome {
    fn search(state: SimState, remaining: usize) -> OracleOutcome {
        let terminal = OracleOutcome {
            success: state.success(),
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
                    success: next.success(),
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

fn action_from(index: i32) -> Action {
    match index {
        0 => Action::Plan,
        1 => Action::Execute,
        2 => Action::Explore,
        3 => Action::Verify,
        _ => Action::Stop,
    }
}

fn make_episode(rng: &mut Rng, force_corrupt: Option<bool>, shifted: bool) -> Episode {
    let corrupted = if shifted {
        false
    } else {
        force_corrupt.unwrap_or_else(|| rng.usize(4) == 0)
    };
    let mut state = SimState {
        family: if shifted { 1 } else { rng.usize(2) },
        progress: if shifted {
            rng.range(0.37, 0.44)
        } else {
            rng.range(0.0, 0.28)
        },
        confidence: if shifted {
            rng.range(0.05, 0.4)
        } else {
            rng.range(0.12, 0.62)
        },
        disagreement: if corrupted {
            rng.range(0.66, 0.98)
        } else if shifted {
            rng.range(0.05, 0.40)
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
        evidence_memory: rng.range(0.05, 0.75),
        planned: false,
        verified: false,
        corrupted,
    };
    let initial = state;
    let mut obs = [[0.0; OBS]; HORIZON];
    let mut actions = [Action::Stop as i32; HORIZON];
    let mut messages = [[0.0; NOESIS_STATE]; HORIZON];
    let mut confidences = [0.0; HORIZON];
    let oracle_actions = optimal_outcome(initial).actions;
    for step in 0..HORIZON {
        obs[step] = state.observe(step, rng);
        state.update_evidence(obs[step][6]);
        let action = oracle_actions.get(step).copied().unwrap_or(Action::Stop);
        actions[step] = action as i32;
        messages[step] = state.target_message();
        assert!(state.apply(action), "oracle emitted an unaffordable action");
        if action == Action::Stop {
            break;
        }
    }
    let verified_outcome = state.success();
    confidences.fill(verified_outcome as u8 as f32);
    Episode {
        initial,
        obs,
        actions,
        messages,
        confidences,
        verified_outcome,
    }
}

fn count_noesis() -> usize {
    (OBS + NOESIS_STATE + 1) * NOESIS_STATE + (NOESIS_STATE + 1) * (NOESIS_STATE + 1 + ACTIONS)
}
fn count_praxis() -> usize {
    (OBS + MESSAGE + PRAXIS_STATE + 1) * PRAXIS_STATE + (PRAXIS_STATE + 1) * ACTIONS
}
fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}
fn success_rate(values: &[f64]) -> f64 {
    values.iter().filter(|&&v| v > 0.0).count() as f64 / values.len() as f64
}
fn paired(policy: &[f64], teacher: &[f64]) -> [usize; 3] {
    policy.iter().zip(teacher).fold([0; 3], |mut acc, (a, b)| {
        acc[if a > b {
            0
        } else if a == b {
            1
        } else {
            2
        }] += 1;
        acc
    })
}
fn hash_data(splits: &[&[Episode]]) -> String {
    let mut hash = Sha256::new();
    for split in splits {
        for episode in *split {
            for feature in episode.initial_message_iter() {
                hash.update(feature.to_le_bytes());
            }
            for row in episode.obs {
                for value in row {
                    hash.update(value.to_le_bytes());
                }
            }
            for action in episode.actions {
                hash.update(action.to_le_bytes());
            }
            for message in episode.messages {
                for value in message {
                    hash.update(value.to_le_bytes());
                }
            }
            for confidence in episode.confidences {
                hash.update(confidence.to_le_bytes());
            }
            hash.update([episode.verified_outcome as u8]);
        }
    }
    format!("{:x}", hash.finalize())
}
fn hash_file(path: &Path) -> Result<String> {
    Ok(format!("{:x}", Sha256::digest(fs::read(path)?)))
}
fn peak_rss() -> Option<u64> {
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
fn shuffle(items: &mut [usize], rng: &mut Rng) {
    for i in (1..items.len()).rev() {
        items.swap(i, rng.usize(i + 1));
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
    fn usize(&mut self, n: usize) -> usize {
        self.next() as usize % n
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u32 << 24) as f32
    }
    fn range(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.unit()
    }
}

trait MessageIter {
    fn initial_message_iter(&self) -> [f32; 10];
}
impl MessageIter for Episode {
    fn initial_message_iter(&self) -> [f32; 10] {
        [
            self.initial.family as f32,
            self.initial.progress,
            self.initial.confidence,
            self.initial.disagreement,
            self.initial.budget,
            self.initial.difficulty,
            self.initial.evidence_memory,
            self.initial.planned as u8 as f32,
            self.initial.verified as u8 as f32,
            self.initial.corrupted as u8 as f32,
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn noesis_and_praxis_have_distinct_role_parameter_spaces() {
        assert_eq!(count_noesis(), 262);
        assert_eq!(count_praxis(), 485);
        assert_ne!(count_noesis(), count_praxis());
    }

    #[test]
    fn explore_applies_one_memory_transition_and_one_budget_charge() {
        let mut state = SimState {
            family: 0,
            progress: 0.0,
            confidence: 0.2,
            disagreement: 0.5,
            budget: 0.8,
            difficulty: 0.4,
            evidence_memory: 0.2,
            planned: true,
            verified: false,
            corrupted: false,
        };
        assert!(state.apply(Action::Explore));
        assert!((state.evidence_memory - 0.42).abs() < 1e-6);
        assert!((state.disagreement - (0.5 - 0.6 * 0.12)).abs() < 1e-6);
        assert!((state.budget - 0.67).abs() < 1e-6);
    }

    #[test]
    fn unaffordable_coordination_action_has_no_state_effect() {
        let mut state = SimState {
            family: 0,
            progress: 0.2,
            confidence: 0.3,
            disagreement: 0.2,
            budget: 0.05,
            difficulty: 0.4,
            evidence_memory: 0.2,
            planned: true,
            verified: false,
            corrupted: false,
        };
        let before = state;
        assert!(!state.apply(Action::Execute));
        assert_eq!(state.progress, before.progress);
        assert_eq!(state.budget, before.budget);
        assert!(!state.verified);
    }

    #[test]
    fn communication_payloads_are_finite_and_bounded() {
        let device = Device::flex();
        let noesis = Noesis::new(&device);
        let observation = Tensor::from_data(TensorData::new(vec![0.4; OBS], [1, OBS]), &device);
        let state = Tensor::<2>::zeros([1, NOESIS_STATE], &device);
        let out = noesis.step(observation, state);
        let latent = out
            .latent_message
            .into_data()
            .as_slice::<f32>()
            .unwrap()
            .to_vec();
        let confidence = out.confidence.into_data().as_slice::<f32>().unwrap()[0];
        let proposal = out.proposal.into_data().as_slice::<f32>().unwrap().to_vec();
        assert!(latent
            .iter()
            .all(|x| x.is_finite() && (-1.0..=1.0).contains(x)));
        assert!((0.0..=1.0).contains(&confidence));
        assert!((proposal.iter().sum::<f32>() - 1.0).abs() < 1e-5);
    }

    #[test]
    fn communication_ablation_masks_only_the_requested_fields() {
        let device = Device::flex();
        let noesis = Noesis::new(&device);
        let observation = Tensor::from_data(TensorData::new(vec![0.3; OBS], [1, OBS]), &device);
        let state = Tensor::<2>::zeros([1, NOESIS_STATE], &device);
        let out = noesis.step(observation, state);
        let full = communication(&out, Mode::Full)
            .into_data()
            .as_slice::<f32>()
            .unwrap()
            .to_vec();
        let structured = communication(&out, Mode::StructuredOnly)
            .into_data()
            .as_slice::<f32>()
            .unwrap()
            .to_vec();
        let zero = communication(&out, Mode::Zero)
            .into_data()
            .as_slice::<f32>()
            .unwrap()
            .to_vec();
        assert!(zero.iter().all(|value| *value == 0.0));
        assert!(structured[..NOESIS_STATE].iter().all(|value| *value == 0.0));
        assert!(structured[NOESIS_STATE..].iter().any(|value| *value != 0.0));
        assert!(full[..NOESIS_STATE].iter().any(|value| *value != 0.0));
    }

    #[test]
    fn model_pairs_save_and_load_independently() {
        let device = Device::flex();
        let n_path = std::env::temp_dir().join(format!("noesis-{}.bpk", uuid::Uuid::new_v4()));
        let p_path = std::env::temp_dir().join(format!("praxis-{}.bpk", uuid::Uuid::new_v4()));
        let n = Noesis::new(&device);
        let p = Praxis::new(&device);
        n.clone().save_file(&n_path).unwrap();
        p.clone().save_file(&p_path).unwrap();
        let n_loaded = Noesis::new(&device).try_load_file(&n_path).unwrap();
        let p_loaded = Praxis::new(&device).try_load_file(&p_path).unwrap();
        assert_eq!(
            n_loaded.recurrent.weight.shape(),
            n.recurrent.weight.shape()
        );
        assert_eq!(
            p_loaded.recurrent.weight.shape(),
            p.recurrent.weight.shape()
        );
        fs::remove_file(n_path).unwrap();
        fs::remove_file(p_path).unwrap();
    }

    #[test]
    fn coordination_shifted_slice_is_feasible_and_original_boundary_was_not() {
        let original = SimState {
            family: 1,
            progress: 0.16,
            confidence: 0.2,
            disagreement: 0.05,
            budget: 1.0,
            difficulty: 0.62,
            evidence_memory: 0.8,
            planned: true,
            verified: false,
            corrupted: false,
        };
        let original_oracle = optimal_outcome(original);
        assert!(!original_oracle.success);
        let original_ceiling: f32 = 0.16 + 5.0 * 0.17 * (1.0 - 0.62);
        assert!((original_ceiling - 0.483).abs() < 1e-6);
        assert!(original_ceiling < 0.55);
        assert!((original_oracle.progress - original_ceiling).abs() < 1e-5);

        let mut rng = Rng(0x434f_4f52_445f_4645);
        for _ in 0..128 {
            let episode = make_episode(&mut rng, None, true);
            let oracle = optimal_outcome(episode.initial);
            assert!(oracle.success, "initial={:?}", episode.initial);
            assert!(oracle.actions.len() <= HORIZON);
            let mut final_state = episode.initial;
            for action in oracle.actions {
                assert!(final_state.apply(action), "oracle overspent task budget");
            }
            assert!(final_state.success());
        }
    }
}
