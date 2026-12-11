//! Multitask recurrent Praxis orchestration curriculum.
//!
//! This generated-data experiment learns decomposition, expert routing, tool
//! selection, resource allocation, exploration, verification, execution, and
//! stopping across six task families. It is an experimental baseline, not a
//! production policy or evidence of broad generalization.

use anyhow::{bail, Context, Result};
use burn::{
    module::Module,
    nn::loss::CrossEntropyLossConfig,
    optim::AdamConfig,
    tensor::{Device, Int, Tensor, TensorData},
};
use clap::Parser;
use cogfabric_jev_lab::jev_model::{ArtifactManifest, PraxisModel};
use rand_chacha::ChaCha8Rng;
use rand_core::{RngCore, SeedableRng};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{fs, path::PathBuf, time::Instant};

const FAMILIES: usize = 6;
const OBSERVATION: usize = 20;
const HIDDEN: usize = 128;
const MESSAGE: usize = 16;
const ACTIONS: usize = 8;
const HORIZON: usize = 12;

#[derive(Parser)]
#[command(about = "Train/evaluate a generated multitask recurrent Praxis curriculum")]
struct Args {
    #[arg(long, default_value_t = 2048)]
    episodes: usize,
    #[arg(long, default_value_t = 40)]
    epochs: usize,
    #[arg(long, default_value_t = 32)]
    batch_size: usize,
    #[arg(long, default_value_t = 0.002)]
    learning_rate: f64,
    #[arg(long, default_value_t = 20261211)]
    seed: u64,
    #[arg(long)]
    output_dir: PathBuf,
}

#[derive(Clone, Copy, Debug, Serialize)]
#[serde(rename_all = "snake_case")]
enum Action {
    Decompose = 0,
    SelectExpert = 1,
    UseTool = 2,
    AllocateResources = 3,
    Explore = 4,
    Verify = 5,
    Execute = 6,
    Stop = 7,
}

#[derive(Clone, Copy, Debug, Serialize)]
struct State {
    family: usize,
    complexity: f32,
    uncertainty: f32,
    budget: f32,
    tool_available: bool,
    decomposed: bool,
    expert_selected: bool,
    resources_allocated: bool,
    tool_used: bool,
    explored: bool,
    verified: bool,
    progress: f32,
    evidence: f32,
}

impl State {
    fn observation(self, step: usize) -> [f32; OBSERVATION] {
        let mut values = [0.0; OBSERVATION];
        values[self.family] = 1.0;
        values[6] = self.complexity;
        values[7] = self.uncertainty;
        values[8] = self.budget;
        values[9] = self.progress;
        values[10] = self.evidence;
        values[11] = self.tool_available as u8 as f32;
        values[12] = self.decomposed as u8 as f32;
        values[13] = self.expert_selected as u8 as f32;
        values[14] = self.resources_allocated as u8 as f32;
        values[15] = self.tool_used as u8 as f32;
        values[16] = self.explored as u8 as f32;
        values[17] = self.verified as u8 as f32;
        values[18] = step as f32 / HORIZON as f32;
        values[19] = (1.0 - self.evidence).abs();
        values
    }

    fn teacher(self) -> Action {
        if self.success() {
            Action::Stop
        } else if self.complexity > 0.55 && !self.decomposed {
            Action::Decompose
        } else if !self.expert_selected {
            Action::SelectExpert
        } else if self.budget < 0.58 && !self.resources_allocated {
            Action::AllocateResources
        } else if self.tool_available
            && !self.tool_used
            && (self.family == 3 || self.uncertainty > 0.66)
        {
            Action::UseTool
        } else if self.uncertainty > 0.62 && !self.explored {
            Action::Explore
        } else if self.progress >= 0.4 && !self.verified {
            Action::Verify
        } else if self.progress < 0.94 && self.budget > 0.08 {
            Action::Execute
        } else {
            Action::Stop
        }
    }

    fn apply(&mut self, action: Action) {
        let reliability = (1.0 - self.uncertainty * 0.55 - self.complexity * 0.15).clamp(0.1, 0.95);
        match action {
            Action::Decompose => {
                self.decomposed = true;
                self.uncertainty = (self.uncertainty - 0.12).max(0.0);
                self.budget -= 0.035;
            }
            Action::SelectExpert => {
                self.expert_selected = true;
                self.evidence = (self.evidence + 0.15).min(1.0);
                self.budget -= 0.025;
            }
            Action::UseTool => {
                self.tool_used = true;
                self.uncertainty = (self.uncertainty - 0.2).max(0.0);
                self.evidence = (self.evidence + 0.2).min(1.0);
                self.budget -= 0.09;
            }
            Action::AllocateResources => {
                self.resources_allocated = true;
                self.budget = (self.budget + 0.4).min(1.0) - 0.035;
            }
            Action::Explore => {
                self.explored = true;
                self.uncertainty = (self.uncertainty - 0.25).max(0.0);
                self.evidence = (self.evidence + 0.18).min(1.0);
                self.budget -= 0.08;
            }
            Action::Verify => {
                self.verified = true;
                self.uncertainty = (self.uncertainty * 0.35).clamp(0.0, 1.0);
                self.budget -= 0.055;
            }
            Action::Execute => {
                let gain = 0.23 * reliability;
                self.progress = (self.progress + gain).min(1.0);
                self.evidence = (self.evidence + gain * 0.35).min(1.0);
                self.uncertainty =
                    (self.uncertainty + self.complexity * 0.035 - 0.04).clamp(0.0, 1.0);
                self.budget -= 0.15;
            }
            Action::Stop => self.budget = 0.0,
        }
        self.budget = self.budget.max(0.0);
    }

    fn success(self) -> bool {
        self.progress >= 0.4 && self.verified && self.uncertainty < 0.35
    }

    fn utility(self) -> f32 {
        self.success() as u8 as f32 - (1.0 - self.budget) * 0.1
    }
}

#[derive(Clone, Serialize)]
struct Episode {
    observations: [[f32; OBSERVATION]; HORIZON],
    actions: [i32; HORIZON],
    returns: [f32; HORIZON],
    initial: State,
}

#[derive(Serialize)]
struct Report {
    experiment: &'static str,
    claim: &'static str,
    seed: u64,
    train_episodes: usize,
    validation_episodes: usize,
    heldout_episodes: usize,
    device: &'static str,
    peak_rss_kib: Option<u64>,
    train_data: DatasetDiagnostics,
    validation_data: DatasetDiagnostics,
    heldout_data: DatasetDiagnostics,
    dataset_sha256: String,
    checkpoint_sha256: String,
    parameter_count: usize,
    optimizer_updates: usize,
    epochs: usize,
    action_accuracy: f64,
    per_family_action_accuracy: [f64; FAMILIES],
    validation_action_accuracy: f64,
    validation_recurrent_success_rate: f64,
    recurrent_success_rate: f64,
    teacher_success_rate: f64,
    recurrent_mean_utility: f64,
    teacher_mean_utility: f64,
    training_millis: u128,
    evaluation_millis: u128,
    provider_calls: usize,
    caveat: &'static str,
}

#[derive(Serialize)]
struct DatasetDiagnostics {
    examples: usize,
    unique_full_episodes: usize,
    unique_initial_states: usize,
    unique_complexities: usize,
    complexity_mean: f64,
    complexity_standard_deviation: f64,
    complexity_index_correlation: f64,
    action_counts: [usize; ACTIONS],
}

fn make_episode(seed: u64, index: usize, heldout: bool) -> Episode {
    let split_tag = if heldout {
        0x4845_4c44_4f55_5401
    } else {
        0x5452_4149_4e5f_0001
    };
    let episode_seed = derive_episode_seed(seed, index, split_tag);
    let mut rng = Rng::seeded(episode_seed);
    let family = (index + usize::from(heldout)) % FAMILIES;
    let mut state = State {
        family,
        complexity: rng.rangef(0.25, 0.95),
        uncertainty: rng.rangef(0.2, 0.95),
        budget: rng.rangef(if heldout { 0.3 } else { 0.4 }, 0.95),
        tool_available: rng.bit() == 1,
        decomposed: false,
        expert_selected: false,
        resources_allocated: false,
        tool_used: false,
        explored: false,
        verified: false,
        progress: 0.0,
        evidence: rng.rangef(0.0, 0.55),
    };
    if family == 3 {
        state.tool_available = true;
    }
    let initial = state;
    let mut observations = [[0.0; OBSERVATION]; HORIZON];
    let mut actions = [Action::Stop as i32; HORIZON];
    for step in 0..HORIZON {
        observations[step] = state.observation(step);
        let action = state.teacher();
        actions[step] = action as i32;
        state.apply(action);
    }
    let reward = state.utility();
    Episode {
        observations,
        actions,
        returns: [reward; HORIZON],
        initial,
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    if !(128..=50_000).contains(&args.episodes)
        || !(1..=500).contains(&args.epochs)
        || !(1..=256).contains(&args.batch_size)
        || args.batch_size > args.episodes
        || !(0.00001..=0.1).contains(&args.learning_rate)
        || args.output_dir.exists()
    {
        bail!("Praxis curriculum arguments are outside supported bounds")
    }
    fs::create_dir_all(&args.output_dir)?;
    let train = (0..args.episodes)
        .map(|index| make_episode(args.seed, index, false))
        .collect::<Vec<_>>();
    let validation = (0..384)
        .map(|index| make_episode(args.seed ^ 0x5641_4c49_4441_5445, index, false))
        .collect::<Vec<_>>();
    let heldout = (0..384)
        .map(|index| make_episode(args.seed ^ 0x4845_4c44_4f55_5401, index, true))
        .collect::<Vec<_>>();
    let dataset_sha256 = format!(
        "{:x}",
        Sha256::digest(serde_json::to_vec(&(
            args.seed,
            &train,
            &validation,
            &heldout
        ))?)
    );
    let device = Device::flex();
    device.seed(args.seed);
    let train_device = device.clone().autodiff();
    let mut model = PraxisModel::new(OBSERVATION, HIDDEN, MESSAGE, ACTIONS, &train_device)?;
    let mut optimizer = AdamConfig::new().init();
    let ce = CrossEntropyLossConfig::new().init(&train_device);
    let started = Instant::now();
    let mut updates = 0;
    for epoch in 0..args.epochs {
        let mut order = (0..train.len()).collect::<Vec<_>>();
        shuffle(&mut order, args.seed.wrapping_add(epoch as u64));
        for batch in order.chunks(args.batch_size) {
            let mut state = model.core.initial_state(batch.len(), &train_device)?;
            let mut loss_total = None;
            for step in 0..HORIZON {
                let observations = batch
                    .iter()
                    .flat_map(|index| train[*index].observations[step])
                    .collect::<Vec<_>>();
                let labels = batch
                    .iter()
                    .map(|index| train[*index].actions[step])
                    .collect::<Vec<_>>();
                let returns = batch
                    .iter()
                    .map(|index| train[*index].returns[step])
                    .collect::<Vec<_>>();
                let output = model.forward(
                    Tensor::from_data(
                        TensorData::new(observations, [batch.len(), OBSERVATION]),
                        &train_device,
                    ),
                    state,
                    Tensor::zeros([batch.len(), MESSAGE], &train_device),
                )?;
                state = output.latent.clone();
                let action_loss = ce
                    .forward(
                        output.action_logits,
                        Tensor::<1, Int>::from_data(
                            TensorData::new(labels, [batch.len()]),
                            &train_device,
                        ),
                    )
                    .mean();
                let value_targets =
                    Tensor::from_data(TensorData::new(returns, [batch.len(), 1]), &train_device);
                let value_loss = (output.value - value_targets).powf_scalar(2.0).mean();
                let step_loss = action_loss + value_loss * 0.1;
                loss_total = Some(match loss_total {
                    Some(total) => total + step_loss,
                    None => step_loss,
                });
            }
            let loss = loss_total.context("empty Praxis episode batch")? / HORIZON as f32;
            let gradients = burn::optim::GradientsParams::from_grads(loss.backward(), &model);
            model = optimizer.step(args.learning_rate, model, gradients);
            updates += 1;
        }
    }
    let training_millis = started.elapsed().as_millis();
    let model = model.valid();
    let evaluation_started = Instant::now();
    let (validation_action_accuracy, _) = evaluate_actions(&model, &validation, &device)?;
    let (validation_recurrent_success_rate, _) = evaluate_policy(&model, &validation, &device)?;
    let (action_accuracy, per_family_action_accuracy) =
        evaluate_actions(&model, &heldout, &device)?;
    let (recurrent_success_rate, recurrent_mean_utility) =
        evaluate_policy(&model, &heldout, &device)?;
    let (teacher_success_rate, teacher_mean_utility) = evaluate_teacher(&heldout);
    let evaluation_millis = evaluation_started.elapsed().as_millis();
    let checkpoint_path = args.output_dir.join("praxis.manifest.bpk");
    model.clone().save_file(&checkpoint_path)?;
    let checkpoint = fs::read(&checkpoint_path)?;
    let checkpoint_sha256 = format!("{:x}", Sha256::digest(&checkpoint));
    let manifest = ArtifactManifest::for_praxis(
        format!("praxis.multitask.{}", HIDDEN),
        &model,
        updates as u64,
        &checkpoint,
    );
    fs::write(
        args.output_dir.join("praxis.manifest.json"),
        manifest.to_json_bytes()?,
    )?;
    let report = Report {
        experiment: "jev_praxis_multitask_orchestration_v1",
        claim: "Recurrent Praxis trained on generated curricula across six task families; experimental candidate only",
        seed: args.seed,
        train_episodes: train.len(),
        validation_episodes: validation.len(),
        heldout_episodes: heldout.len(),
        device: "flex",
        peak_rss_kib: peak_rss_kib(),
        train_data: dataset_diagnostics(&train)?,
        validation_data: dataset_diagnostics(&validation)?,
        heldout_data: dataset_diagnostics(&heldout)?,
        dataset_sha256,
        checkpoint_sha256,
        parameter_count: model.parameter_count(),
        optimizer_updates: updates,
        epochs: args.epochs,
        action_accuracy,
        per_family_action_accuracy,
        validation_action_accuracy,
        validation_recurrent_success_rate,
        recurrent_success_rate,
        teacher_success_rate,
        recurrent_mean_utility,
        teacher_mean_utility,
        training_millis,
        evaluation_millis,
        provider_calls: 0,
        caveat: "The task families and action labels are procedurally generated from a hand-authored oracle policy. The validation episodes are held out by seed and test difficulty is shifted, but this does not meet the independent-source dataset requirement or demonstrate autonomous policy improvement.",
    };
    let report_bytes = serde_json::to_vec_pretty(&report)?;
    fs::write(args.output_dir.join("report.json"), &report_bytes)?;
    println!("{}", String::from_utf8_lossy(&report_bytes));
    Ok(())
}

fn evaluate_actions(
    model: &PraxisModel,
    episodes: &[Episode],
    device: &Device,
) -> Result<(f64, [f64; FAMILIES])> {
    let mut correct = [0usize; FAMILIES];
    let mut total = [0usize; FAMILIES];
    for episode in episodes {
        let mut state = model.core.initial_state(1, device)?;
        for step in 0..HORIZON {
            let output = model.forward(
                Tensor::from_data(
                    TensorData::new(episode.observations[step].to_vec(), [1, OBSERVATION]),
                    device,
                ),
                state,
                Tensor::zeros([1, MESSAGE], device),
            )?;
            state = output.latent;
            let chosen = output
                .action_logits
                .argmax(1)
                .into_data()
                .as_slice::<i32>()?[0];
            total[episode.initial.family] += 1;
            correct[episode.initial.family] += usize::from(chosen == episode.actions[step]);
        }
    }
    let by_family =
        std::array::from_fn(|family| correct[family] as f64 / total[family].max(1) as f64);
    let overall = correct.iter().sum::<usize>() as f64 / total.iter().sum::<usize>().max(1) as f64;
    Ok((overall, by_family))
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

fn dataset_diagnostics(episodes: &[Episode]) -> Result<DatasetDiagnostics> {
    use std::collections::BTreeSet;

    let unique_full_episodes = episodes
        .iter()
        .map(serde_json::to_vec)
        .collect::<std::result::Result<BTreeSet<_>, _>>()?
        .len();
    let unique_initial_states = episodes
        .iter()
        .map(|episode| {
            let state = episode.initial;
            vec![
                state.family as u32,
                state.complexity.to_bits(),
                state.uncertainty.to_bits(),
                state.budget.to_bits(),
                state.tool_available as u32,
                state.evidence.to_bits(),
            ]
        })
        .collect::<BTreeSet<_>>()
        .len();
    let complexity_values = episodes
        .iter()
        .map(|episode| episode.initial.complexity.to_bits())
        .collect::<BTreeSet<_>>();
    let count = episodes.len().max(1) as f64;
    let mean = episodes
        .iter()
        .map(|episode| episode.initial.complexity as f64)
        .sum::<f64>()
        / count;
    let variance = episodes
        .iter()
        .map(|episode| (episode.initial.complexity as f64 - mean).powi(2))
        .sum::<f64>()
        / count;
    let index_mean = (episodes.len().saturating_sub(1)) as f64 / 2.0;
    let covariance = episodes
        .iter()
        .enumerate()
        .map(|(index, episode)| {
            (index as f64 - index_mean) * (episode.initial.complexity as f64 - mean)
        })
        .sum::<f64>()
        / count;
    let index_variance = episodes
        .iter()
        .enumerate()
        .map(|(index, _)| (index as f64 - index_mean).powi(2))
        .sum::<f64>()
        / count;
    let correlation = if variance > 0.0 && index_variance > 0.0 {
        covariance / (variance * index_variance).sqrt()
    } else {
        0.0
    };
    let mut action_counts = [0; ACTIONS];
    for action in episodes.iter().flat_map(|episode| episode.actions) {
        if let Some(count) = action_counts.get_mut(action as usize) {
            *count += 1;
        }
    }
    Ok(DatasetDiagnostics {
        examples: episodes.len(),
        unique_full_episodes,
        unique_initial_states,
        unique_complexities: complexity_values.len(),
        complexity_mean: mean,
        complexity_standard_deviation: variance.sqrt(),
        complexity_index_correlation: correlation,
        action_counts,
    })
}

fn evaluate_policy(
    model: &PraxisModel,
    episodes: &[Episode],
    device: &Device,
) -> Result<(f64, f64)> {
    let mut success = 0usize;
    let mut utility = 0.0_f64;
    for episode in episodes {
        let mut task = episode.initial;
        let mut latent = model.core.initial_state(1, device)?;
        for step in 0..HORIZON {
            let output = model.forward(
                Tensor::from_data(
                    TensorData::new(task.observation(step).to_vec(), [1, OBSERVATION]),
                    device,
                ),
                latent,
                Tensor::zeros([1, MESSAGE], device),
            )?;
            latent = output.latent;
            let action = decode_action(
                output
                    .action_logits
                    .argmax(1)
                    .into_data()
                    .as_slice::<i32>()?[0],
            );
            task.apply(action);
            if matches!(action, Action::Stop) {
                break;
            }
        }
        success += usize::from(task.success());
        utility += task.utility() as f64;
    }
    Ok((
        success as f64 / episodes.len() as f64,
        utility / episodes.len() as f64,
    ))
}

fn evaluate_teacher(episodes: &[Episode]) -> (f64, f64) {
    let mut success = 0usize;
    let mut utility = 0.0_f64;
    for episode in episodes {
        let mut state = episode.initial;
        for _ in 0..HORIZON {
            let action = state.teacher();
            state.apply(action);
            if matches!(action, Action::Stop) {
                break;
            }
        }
        success += usize::from(state.success());
        utility += state.utility() as f64;
    }
    (
        success as f64 / episodes.len() as f64,
        utility / episodes.len() as f64,
    )
}

fn decode_action(action: i32) -> Action {
    match action.clamp(0, (ACTIONS - 1) as i32) {
        0 => Action::Decompose,
        1 => Action::SelectExpert,
        2 => Action::UseTool,
        3 => Action::AllocateResources,
        4 => Action::Explore,
        5 => Action::Verify,
        6 => Action::Execute,
        _ => Action::Stop,
    }
}

fn shuffle(values: &mut [usize], seed: u64) {
    let mut rng = Rng::seeded(derive_episode_seed(seed, 0, 0x5348_5546_464c_4501));
    for index in (1..values.len()).rev() {
        let other = rng.range(index + 1);
        values.swap(index, other);
    }
}

fn derive_episode_seed(seed: u64, index: usize, split_tag: u64) -> u64 {
    let mut value = seed ^ split_tag ^ (index as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

struct Rng(ChaCha8Rng);
impl Rng {
    fn seeded(seed: u64) -> Self {
        Self(ChaCha8Rng::seed_from_u64(seed))
    }
    fn next(&mut self) -> u64 {
        self.0.next_u64()
    }
    fn range(&mut self, upper: usize) -> usize {
        (self.next() as usize) % upper
    }
    fn unit(&mut self) -> f32 {
        ((self.next() >> 40) as f32) / ((1_u32 << 24) as f32)
    }
    fn bit(&mut self) -> u8 {
        (self.next() & 1) as u8
    }
    fn rangef(&mut self, min: f32, max: f32) -> f32 {
        min + self.unit() * (max - min)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn curriculum_covers_every_family_and_typed_action() {
        let episodes = (0..FAMILIES * 32)
            .map(|i| make_episode(31, i, false))
            .collect::<Vec<_>>();
        for family in 0..FAMILIES {
            assert!(episodes
                .iter()
                .any(|episode| episode.initial.family == family));
        }
        let actions = episodes
            .iter()
            .flat_map(|episode| episode.actions)
            .collect::<std::collections::BTreeSet<_>>();
        assert!(actions.len() >= 6);
        assert!(episodes.iter().all(|episode| episode
            .observations
            .iter()
            .flatten()
            .all(|value| value.is_finite())));
    }

    #[test]
    fn generated_teacher_episodes_are_soluble_and_verified() {
        for index in 0..FAMILIES * 64 {
            let episode = make_episode(97, index, true);
            let (success, _) = evaluate_teacher(std::slice::from_ref(&episode));
            let mut final_state = episode.initial;
            for _ in 0..HORIZON {
                let action = final_state.teacher();
                final_state.apply(action);
                if matches!(action, Action::Stop) {
                    break;
                }
            }
            assert_eq!(
                success, 1.0,
                "episode {index}: {:?} -> {:?}",
                episode.initial, final_state
            );
        }
    }

    #[test]
    fn default_seed_splits_have_independent_high_entropy_episode_streams() {
        let seed = 20261211;
        let train = (0..512)
            .map(|index| make_episode(seed, index, false))
            .collect::<Vec<_>>();
        let validation = (0..512)
            .map(|index| make_episode(seed ^ 0x5641_4c49_4441_5445, index, false))
            .collect::<Vec<_>>();
        let heldout = (0..512)
            .map(|index| make_episode(seed ^ 0x4845_4c44_4f55_5401, index, true))
            .collect::<Vec<_>>();
        for split in [&train, &validation, &heldout] {
            let diagnostics = dataset_diagnostics(split).unwrap();
            assert_eq!(diagnostics.unique_full_episodes, split.len());
            assert_eq!(diagnostics.unique_initial_states, split.len());
            assert_eq!(diagnostics.unique_complexities, split.len());
            assert!(diagnostics.complexity_standard_deviation > 0.15);
            assert!(diagnostics.complexity_index_correlation.abs() < 0.2);
            assert!(
                diagnostics
                    .action_counts
                    .iter()
                    .filter(|count| **count > 0)
                    .count()
                    >= 6
            );
        }
        let repeated = (0..512)
            .map(|index| make_episode(seed, index, false))
            .collect::<Vec<_>>();
        assert_eq!(
            serde_json::to_vec(&train).unwrap(),
            serde_json::to_vec(&repeated).unwrap()
        );
        let serialized = |episodes: &[Episode]| {
            episodes
                .iter()
                .map(serde_json::to_vec)
                .collect::<std::result::Result<std::collections::BTreeSet<_>, _>>()
                .unwrap()
        };
        let train_examples = serialized(&train);
        let validation_examples = serialized(&validation);
        let heldout_examples = serialized(&heldout);
        assert!(train_examples.is_disjoint(&validation_examples));
        assert!(train_examples.is_disjoint(&heldout_examples));
        assert!(validation_examples.is_disjoint(&heldout_examples));
        let train_initials = train
            .iter()
            .map(|episode| episode.initial.complexity.to_bits())
            .collect::<std::collections::BTreeSet<_>>();
        let validation_initials = validation
            .iter()
            .map(|episode| episode.initial.complexity.to_bits())
            .collect::<std::collections::BTreeSet<_>>();
        let heldout_initials = heldout
            .iter()
            .map(|episode| episode.initial.complexity.to_bits())
            .collect::<std::collections::BTreeSet<_>>();
        assert!(train_initials.is_disjoint(&validation_initials));
        assert!(train_initials.is_disjoint(&heldout_initials));
        assert!(validation_initials.is_disjoint(&heldout_initials));
    }
}
