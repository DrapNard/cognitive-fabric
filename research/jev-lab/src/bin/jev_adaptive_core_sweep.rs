//! Controlled training comparison of recursive and fast/slow Jev cores.
//!
//! The task is iterative reachability on generated directed acyclic graphs.
//! Exact graph closure is used only to label intermediate states and verify
//! predictions. This is a narrow algorithmic-reasoning experiment, not an HRM
//! or TRM reproduction and not evidence of general reasoning.

use anyhow::{bail, Result};
use burn::{
    module::{Module, ModuleVisitor, Param},
    nn::{Linear, LinearConfig},
    optim::{AdamConfig, GradientsParams},
    tensor::{activation, Device, Tensor, TensorData},
};
use clap::{Parser, ValueEnum};
use cogfabric_jev_lab::jev_model::{FastSlowJevCore, RecursiveJevCore};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{fs, path::PathBuf, time::Instant};

const NODES: usize = 8;
const OBS_WIDTH: usize = NODES * NODES + NODES;
const MAX_HOPS: usize = NODES - 1;
const MESSAGE_WIDTH: usize = 12;
const BATCH_SIZE: usize = 32;
const HALT_LOSS_WEIGHT: f32 = 0.2;

#[derive(Clone, Copy, Debug, ValueEnum)]
enum DeviceChoice {
    Flex,
    Cuda,
}

#[derive(Parser, Debug)]
#[command(about = "Train/evaluate recursive and fast/slow Jev cores on iterative reachability")]
struct Args {
    #[arg(long, default_value_t = 512)]
    graphs: usize,
    #[arg(long, default_value_t = 4096)]
    updates: usize,
    #[arg(long, default_value_t = 0.001)]
    learning_rate: f64,
    #[arg(long, default_value_t = 20261210)]
    seed: u64,
    #[arg(long, value_enum, default_value_t = DeviceChoice::Flex)]
    device: DeviceChoice,
    #[arg(long, default_value = "/tmp/jev-adaptive-core-sweep.json")]
    report: PathBuf,
    #[arg(long, default_value = "/tmp/jev-adaptive-core-sweep-checkpoints")]
    checkpoint_dir: PathBuf,
}

#[derive(Clone, Debug)]
struct Graph {
    adjacency: [[f32; NODES]; NODES],
    source: usize,
    closure_by_hop: Vec<[f32; NODES]>,
    depth: usize,
}

impl Graph {
    fn observation(&self) -> Vec<f32> {
        let mut values = Vec::with_capacity(OBS_WIDTH);
        for row in &self.adjacency {
            values.extend(row);
        }
        for node in 0..NODES {
            values.push((node == self.source) as u8 as f32);
        }
        values
    }

    fn target(&self, hop: usize) -> [f32; NODES] {
        self.closure_by_hop[hop.min(MAX_HOPS)]
    }
}

#[derive(Clone, Copy)]
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1_u32 << 24) as f32
    }

    fn range(&mut self, end: usize) -> usize {
        (self.next() as usize) % end
    }
}

fn generate_graphs(count: usize, seed: u64, min_density: f32, max_density: f32) -> Vec<Graph> {
    let mut rng = Rng(seed.max(1));
    (0..count)
        .map(|_| {
            let density = min_density + rng.unit() * (max_density - min_density);
            let mut adjacency = [[0.0; NODES]; NODES];
            // Random topological order keeps the graph acyclic while preventing
            // a fixed node index from encoding source distance.
            let mut order: Vec<usize> = (0..NODES).collect();
            for i in (1..NODES).rev() {
                let j = rng.range(i + 1);
                order.swap(i, j);
            }
            let reachable_prefix = 2 + rng.range(NODES - 1);
            for i in 0..NODES {
                for j in i + 1..NODES {
                    let same_component = (j < reachable_prefix) || (i >= reachable_prefix);
                    let backbone = j == i + 1 && j < reachable_prefix;
                    if same_component && (backbone || rng.unit() < density) {
                        adjacency[order[i]][order[j]] = 1.0;
                    }
                }
            }
            let source = order[0];
            let mut reach = [0.0; NODES];
            reach[source] = 1.0;
            let mut closure_by_hop = vec![reach];
            for _ in 0..MAX_HOPS {
                let prior = *closure_by_hop.last().unwrap();
                let mut next = prior;
                for from in 0..NODES {
                    if prior[from] > 0.5 {
                        for to in 0..NODES {
                            if adjacency[from][to] > 0.5 {
                                next[to] = 1.0;
                            }
                        }
                    }
                }
                closure_by_hop.push(next);
            }
            let full = closure_by_hop[MAX_HOPS];
            let depth = closure_by_hop
                .iter()
                .position(|candidate| candidate == &full)
                .unwrap_or(MAX_HOPS)
                .max(1);
            Graph {
                adjacency,
                source,
                closure_by_hop,
                depth,
            }
        })
        .collect()
}

#[derive(Module, Debug)]
struct RecursiveHead {
    core: RecursiveJevCore,
    reachability: Linear,
}

impl RecursiveHead {
    fn new(device: &Device) -> Result<Self> {
        let hidden = 25;
        Ok(Self {
            core: RecursiveJevCore::new(OBS_WIDTH, hidden, MESSAGE_WIDTH, device)?,
            reachability: LinearConfig::new(hidden, NODES).init(device),
        })
    }

    fn parameters(&self) -> usize {
        self.num_params()
    }
}

#[derive(Module, Debug)]
struct FastSlowHead {
    core: FastSlowJevCore,
    reachability: Linear,
}

impl FastSlowHead {
    fn new(device: &Device) -> Result<Self> {
        let hidden = 22;
        Ok(Self {
            core: FastSlowJevCore::new(OBS_WIDTH, hidden, MESSAGE_WIDTH, device)?,
            reachability: LinearConfig::new(hidden, NODES).init(device),
        })
    }

    fn parameters(&self) -> usize {
        self.num_params()
    }
}

#[derive(Serialize)]
struct SweepReport {
    candidate: &'static str,
    implementation_note: &'static str,
    seed: u64,
    train_graphs: usize,
    validation_graphs: usize,
    heldout_graphs: usize,
    optimizer_updates: usize,
    batch_size: usize,
    learning_rate: f64,
    parameter_count: usize,
    checkpoint: String,
    checkpoint_sha256: String,
    train_loss_before_after: [f64; 2],
    first_last_gradient_l2: [f64; 2],
    first_last_nonzero_gradient_tensors: [usize; 2],
    finite_gradients: bool,
    train_seconds: f64,
    peak_rss_kib: Option<u64>,
    validation_reach_logit_threshold: f32,
    validation_halt_probability_threshold: f32,
    validation_fixed: Metrics,
    validation_adaptive: Metrics,
    heldout_fixed: Metrics,
    heldout_adaptive: Metrics,
    recurrent_state: StateDiagnostics,
    overfit: OverfitDiagnostics,
    dataset_hashes: DatasetHashes,
    caveat: &'static str,
}

#[derive(Serialize, Clone)]
struct Metrics {
    node_accuracy: f64,
    exact_graph_accuracy: f64,
    mean_reasoning_steps: f64,
    mean_computational_updates: f64,
    halt_decision_accuracy: f64,
    examples: usize,
}

#[derive(Serialize)]
struct StateDiagnostics {
    observed_latent_abs_max: f64,
    observed_latent_variance: f64,
    mean_step_output_delta: f64,
    learned_halt_probability_mean: f64,
}

#[derive(Serialize)]
struct OverfitDiagnostics {
    examples: usize,
    loss_before_after: [f64; 2],
    gradient_l2: f64,
    finite_nonzero_gradient_tensors: usize,
    parameter_update_l2: f64,
}

struct Trained<M> {
    model: M,
    loss_before_after: [f64; 2],
    gradient_l2: [f64; 2],
    nonzero_gradient_tensors: [usize; 2],
    train_seconds: f64,
}

#[derive(Clone, Serialize)]
struct DatasetHashes {
    train: String,
    validation: String,
    heldout: String,
}

fn tensor(values: Vec<f32>, shape: [usize; 2], device: &Device) -> Tensor<2> {
    Tensor::from_data(TensorData::new(values, shape), device)
}

fn packed_inputs(graphs: &[Graph]) -> Vec<f32> {
    graphs.iter().flat_map(Graph::observation).collect()
}

fn packed_targets(graphs: &[Graph], hop: usize) -> Vec<f32> {
    graphs.iter().flat_map(|graph| graph.target(hop)).collect()
}

fn bce_logits(logits: Tensor<2>, target: Tensor<2>) -> Tensor<1> {
    let probability = activation::sigmoid(logits).clamp(1.0e-6, 1.0 - 1.0e-6);
    let one = probability.ones_like();
    -((target.clone() * probability.clone().log())
        + ((one.clone() - target) * (one - probability).log()))
    .mean()
}

fn recursive_objective(
    model: &RecursiveHead,
    graphs: &[Graph],
    device: &Device,
) -> Result<Tensor<1>> {
    let batch = graphs.len();
    let observation = tensor(packed_inputs(graphs), [batch, OBS_WIDTH], device);
    let message = Tensor::zeros([batch, MESSAGE_WIDTH], device);
    let mut state = model.core.initial_state(batch, device)?;
    let mut losses = Vec::with_capacity(MAX_HOPS);
    for step in 1..=MAX_HOPS {
        let (next_state, halt_probability) =
            model
                .core
                .recursive_step(observation.clone(), state, message.clone())?;
        state = next_state;
        let target = tensor(packed_targets(graphs, step), [batch, NODES], device);
        let reach_loss = bce_logits(
            model.reachability.forward(state.candidate_y.clone()),
            target,
        );
        let halt_target: Vec<f32> = graphs
            .iter()
            .map(|graph| (step >= graph.depth) as u8 as f32)
            .collect();
        let halt_target = tensor(halt_target, [batch, 1], device);
        let p = halt_probability.clamp(1.0e-6, 1.0 - 1.0e-6);
        let one = p.ones_like();
        let halt_loss = -((halt_target.clone() * p.clone().log())
            + ((one.clone() - halt_target) * (one - p).log()))
        .mean();
        losses.push(reach_loss + halt_loss * HALT_LOSS_WEIGHT);
    }
    Ok(losses
        .into_iter()
        .reduce(|left, right| left + right)
        .unwrap()
        / MAX_HOPS as f32)
}

fn fastslow_objective(
    model: &FastSlowHead,
    graphs: &[Graph],
    device: &Device,
) -> Result<Tensor<1>> {
    let batch = graphs.len();
    let observation = tensor(packed_inputs(graphs), [batch, OBS_WIDTH], device);
    let message = Tensor::zeros([batch, MESSAGE_WIDTH], device);
    let mut state = model.core.initial_state(batch, device)?;
    let mut losses = Vec::with_capacity(MAX_HOPS.div_ceil(2));
    for cycle in 1..=MAX_HOPS.div_ceil(2) {
        let (next_state, halt_probability) =
            model
                .core
                .cycle(observation.clone(), state, message.clone(), 2)?;
        state = next_state;
        let hop = (cycle * 2).min(MAX_HOPS);
        let target = tensor(packed_targets(graphs, hop), [batch, NODES], device);
        let reach_loss = bce_logits(model.reachability.forward(state.slow.clone()), target);
        let halt_target: Vec<f32> = graphs
            .iter()
            .map(|graph| (cycle >= graph.depth.div_ceil(2)) as u8 as f32)
            .collect();
        let halt_target = tensor(halt_target, [batch, 1], device);
        let p = halt_probability.clamp(1.0e-6, 1.0 - 1.0e-6);
        let one = p.ones_like();
        let halt_loss = -((halt_target.clone() * p.clone().log())
            + ((one.clone() - halt_target) * (one - p).log()))
        .mean();
        losses.push(reach_loss + halt_loss * HALT_LOSS_WEIGHT);
    }
    Ok(losses
        .into_iter()
        .reduce(|left, right| left + right)
        .unwrap()
        / MAX_HOPS.div_ceil(2) as f32)
}

fn batches(graphs: &[Graph], updates: usize, seed: u64) -> Vec<Vec<usize>> {
    let mut rng = Rng(seed.max(1));
    (0..updates)
        .map(|_| (0..BATCH_SIZE).map(|_| rng.range(graphs.len())).collect())
        .collect()
}

fn select_graphs(graphs: &[Graph], indices: &[usize]) -> Vec<Graph> {
    indices.iter().map(|index| graphs[*index].clone()).collect()
}

fn train_recursive(
    graphs: &[Graph],
    updates: usize,
    lr: f64,
    seed: u64,
    device: &Device,
) -> Result<Trained<RecursiveHead>> {
    let autodiff = device.clone().autodiff();
    let mut model = RecursiveHead::new(&autodiff)?;
    let before_loss = recursive_objective(&model, &graphs[..BATCH_SIZE], &autodiff)?
        .into_data()
        .try_to_vec::<f32>()?[0] as f64;
    let mut optimizer = AdamConfig::new().init();
    let order = batches(graphs, updates, seed);
    let mut gradient_norms = [0.0; 2];
    let mut nonzero_tensors = [0; 2];
    let start = Instant::now();
    for (index, batch_indices) in order.iter().enumerate() {
        let batch = select_graphs(graphs, batch_indices);
        let loss = recursive_objective(&model, &batch, &autodiff)?;
        let value = loss.clone().into_data().try_to_vec::<f32>()?[0];
        if !value.is_finite() || value < 0.0 {
            bail!("recursive candidate produced an invalid BCE objective: {value}")
        }
        let grads = GradientsParams::from_grads(loss.backward(), &model);
        let (norm, nonzero) = gradient_summary(&model, &grads);
        if !norm.is_finite() {
            bail!("recursive candidate produced non-finite gradients")
        }
        if index == 0 {
            gradient_norms[0] = norm;
            nonzero_tensors[0] = nonzero;
        }
        gradient_norms[1] = norm;
        nonzero_tensors[1] = nonzero;
        model = optimizer.step(lr, model, grads);
    }
    let elapsed = start.elapsed().as_secs_f64();
    let after_loss = recursive_objective(&model, &graphs[..BATCH_SIZE], &autodiff)?
        .into_data()
        .try_to_vec::<f32>()?[0] as f64;
    Ok(Trained {
        model: model.valid(),
        loss_before_after: [before_loss, after_loss],
        gradient_l2: gradient_norms,
        nonzero_gradient_tensors: nonzero_tensors,
        train_seconds: elapsed,
    })
}

fn train_fastslow(
    graphs: &[Graph],
    updates: usize,
    lr: f64,
    seed: u64,
    device: &Device,
) -> Result<Trained<FastSlowHead>> {
    let autodiff = device.clone().autodiff();
    let mut model = FastSlowHead::new(&autodiff)?;
    let before_loss = fastslow_objective(&model, &graphs[..BATCH_SIZE], &autodiff)?
        .into_data()
        .try_to_vec::<f32>()?[0] as f64;
    let mut optimizer = AdamConfig::new().init();
    let order = batches(graphs, updates, seed);
    let mut gradient_norms = [0.0; 2];
    let mut nonzero_tensors = [0; 2];
    let start = Instant::now();
    for (index, batch_indices) in order.iter().enumerate() {
        let batch = select_graphs(graphs, batch_indices);
        let loss = fastslow_objective(&model, &batch, &autodiff)?;
        let value = loss.clone().into_data().try_to_vec::<f32>()?[0];
        if !value.is_finite() || value < 0.0 {
            bail!("fast/slow candidate produced an invalid BCE objective: {value}")
        }
        let grads = GradientsParams::from_grads(loss.backward(), &model);
        let (norm, nonzero) = gradient_summary(&model, &grads);
        if !norm.is_finite() {
            bail!("fast/slow candidate produced non-finite gradients")
        }
        if index == 0 {
            gradient_norms[0] = norm;
            nonzero_tensors[0] = nonzero;
        }
        gradient_norms[1] = norm;
        nonzero_tensors[1] = nonzero;
        model = optimizer.step(lr, model, grads);
    }
    let elapsed = start.elapsed().as_secs_f64();
    let after_loss = fastslow_objective(&model, &graphs[..BATCH_SIZE], &autodiff)?
        .into_data()
        .try_to_vec::<f32>()?[0] as f64;
    Ok(Trained {
        model: model.valid(),
        loss_before_after: [before_loss, after_loss],
        gradient_l2: gradient_norms,
        nonzero_gradient_tensors: nonzero_tensors,
        train_seconds: elapsed,
    })
}

fn gradient_summary<M: Module>(model: &M, gradients: &GradientsParams) -> (f64, usize) {
    struct Visitor<'a> {
        grads: &'a GradientsParams,
        squared: f64,
        nonzero: usize,
    }
    impl ModuleVisitor for Visitor<'_> {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            if let Some(gradient) = self.grads.get::<D>(param.id) {
                if let Ok(values) = gradient.into_data().try_to_vec::<f32>() {
                    if values.iter().any(|value| *value != 0.0) {
                        self.nonzero += 1;
                    }
                    self.squared += values
                        .iter()
                        .map(|value| (*value as f64).powi(2))
                        .sum::<f64>();
                }
            }
        }
    }
    let mut visitor = Visitor {
        grads: gradients,
        squared: 0.0,
        nonzero: 0,
    };
    model.visit(&mut visitor);
    (visitor.squared.sqrt(), visitor.nonzero)
}

fn evaluate_recursive(
    model: &RecursiveHead,
    graphs: &[Graph],
    reach_threshold: f32,
    halt_threshold: f32,
    device: &Device,
) -> (Metrics, StateDiagnostics) {
    let mut node_correct = 0;
    let mut nodes = 0;
    let mut exact_graphs = 0;
    let mut steps_total = 0;
    let mut compute_total = 0;
    let mut halt_correct = 0;
    let mut halt_total = 0;
    let mut latent_values = Vec::new();
    let mut deltas = Vec::new();
    let mut halt_values = Vec::new();
    for graph in graphs {
        let input = tensor(graph.observation(), [1, OBS_WIDTH], device);
        let msg = Tensor::zeros([1, MESSAGE_WIDTH], device);
        let mut state = model.core.initial_state(1, device).unwrap();
        let mut previous = vec![0.0; NODES];
        let mut solved = false;
        let mut final_halt = 0.0;
        let final_truth = graph.target(MAX_HOPS);
        let mut final_logits = vec![0.0; NODES];
        for step in 1..=MAX_HOPS {
            let (next, halt) = model
                .core
                .recursive_step(input.clone(), state, msg.clone())
                .unwrap();
            state = next;
            let logits = model
                .reachability
                .forward(state.candidate_y.clone())
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            let h = halt.into_data().try_to_vec::<f32>().unwrap()[0];
            final_halt = h;
            let prediction: Vec<bool> = logits
                .iter()
                .map(|value| *value >= reach_threshold)
                .collect();
            let exact = prediction
                .iter()
                .zip(final_truth)
                .all(|(pred, target)| *pred == (target > 0.5));
            final_logits.clone_from(&logits);
            let z = state
                .latent_z
                .clone()
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            let y = state
                .candidate_y
                .clone()
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            latent_values.extend(z.iter().copied());
            latent_values.extend(y.iter().copied());
            deltas.extend(logits.iter().zip(&previous).map(|(a, b)| (*a - *b).abs()));
            previous = logits;
            halt_correct += ((h >= halt_threshold) == (step >= graph.depth)) as usize;
            halt_total += 1;
            if h >= halt_threshold {
                solved = exact;
                steps_total += step;
                compute_total += step;
                break;
            }
            if step == MAX_HOPS {
                solved = exact;
                steps_total += step;
                compute_total += step;
            }
        }
        let mut exact = true;
        for (logit, target) in final_logits.iter().zip(final_truth) {
            let predicted = *logit >= reach_threshold;
            let expected = target > 0.5;
            node_correct += (predicted == expected) as usize;
            nodes += 1;
            exact &= predicted == expected;
        }
        halt_values.push(final_halt as f64);
        exact_graphs += (solved && exact) as usize;
    }
    let metrics = Metrics {
        node_accuracy: node_correct as f64 / nodes.max(1) as f64,
        exact_graph_accuracy: exact_graphs as f64 / graphs.len().max(1) as f64,
        mean_reasoning_steps: steps_total as f64 / graphs.len().max(1) as f64,
        mean_computational_updates: compute_total as f64 / graphs.len().max(1) as f64,
        halt_decision_accuracy: halt_correct as f64 / halt_total.max(1) as f64,
        examples: graphs.len(),
    };
    let diag = state_diagnostics(&latent_values, &deltas, &halt_values);
    (metrics, diag)
}

fn evaluate_fastslow(
    model: &FastSlowHead,
    graphs: &[Graph],
    reach_threshold: f32,
    halt_threshold: f32,
    device: &Device,
) -> (Metrics, StateDiagnostics) {
    let mut node_correct = 0;
    let mut nodes = 0;
    let mut exact_graphs = 0;
    let mut steps_total = 0;
    let mut compute_total = 0;
    let mut halt_correct = 0;
    let mut halt_total = 0;
    let mut latent_values = Vec::new();
    let mut deltas = Vec::new();
    let mut halt_values = Vec::new();
    for graph in graphs {
        let input = tensor(graph.observation(), [1, OBS_WIDTH], device);
        let msg = Tensor::zeros([1, MESSAGE_WIDTH], device);
        let mut state = model.core.initial_state(1, device).unwrap();
        let mut previous = vec![0.0; NODES];
        let mut solved = false;
        let mut final_halt = 0.0;
        let final_truth = graph.target(MAX_HOPS);
        let mut final_logits = vec![0.0; NODES];
        for cycle in 1..=MAX_HOPS.div_ceil(2) {
            let (next, halt) = model
                .core
                .cycle(input.clone(), state, msg.clone(), 2)
                .unwrap();
            state = next;
            let hop = (cycle * 2).min(MAX_HOPS);
            let logits = model
                .reachability
                .forward(state.slow.clone())
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            let h = halt.into_data().try_to_vec::<f32>().unwrap()[0];
            final_halt = h;
            let prediction: Vec<bool> = logits
                .iter()
                .map(|value| *value >= reach_threshold)
                .collect();
            let exact = prediction
                .iter()
                .zip(final_truth)
                .all(|(pred, target)| *pred == (target > 0.5));
            final_logits.clone_from(&logits);
            let fast = state.fast.clone().into_data().try_to_vec::<f32>().unwrap();
            let slow = state.slow.clone().into_data().try_to_vec::<f32>().unwrap();
            latent_values.extend(fast.iter().copied());
            latent_values.extend(slow.iter().copied());
            deltas.extend(logits.iter().zip(&previous).map(|(a, b)| (*a - *b).abs()));
            previous = logits;
            halt_correct += ((h >= halt_threshold) == (cycle >= graph.depth.div_ceil(2))) as usize;
            halt_total += 1;
            if h >= halt_threshold {
                solved = exact;
                steps_total += cycle * 2;
                compute_total += cycle * 3;
                break;
            }
            if cycle == MAX_HOPS.div_ceil(2) {
                solved = exact;
                steps_total += hop;
                compute_total += cycle * 3;
            }
        }
        let mut exact = true;
        for (logit, target) in final_logits.iter().zip(final_truth) {
            let predicted = *logit >= reach_threshold;
            let expected = target > 0.5;
            node_correct += (predicted == expected) as usize;
            nodes += 1;
            exact &= predicted == expected;
        }
        halt_values.push(final_halt as f64);
        exact_graphs += (solved && exact) as usize;
    }
    let metrics = Metrics {
        node_accuracy: node_correct as f64 / nodes.max(1) as f64,
        exact_graph_accuracy: exact_graphs as f64 / graphs.len().max(1) as f64,
        mean_reasoning_steps: steps_total as f64 / graphs.len().max(1) as f64,
        mean_computational_updates: compute_total as f64 / graphs.len().max(1) as f64,
        halt_decision_accuracy: halt_correct as f64 / halt_total.max(1) as f64,
        examples: graphs.len(),
    };
    let diag = state_diagnostics(&latent_values, &deltas, &halt_values);
    (metrics, diag)
}

fn state_diagnostics(latents: &[f32], deltas: &[f32], halts: &[f64]) -> StateDiagnostics {
    let mean = if latents.is_empty() {
        0.0
    } else {
        latents.iter().map(|value| *value as f64).sum::<f64>() / latents.len() as f64
    };
    let variance = if latents.is_empty() {
        0.0
    } else {
        latents
            .iter()
            .map(|value| (*value as f64 - mean).powi(2))
            .sum::<f64>()
            / latents.len() as f64
    };
    StateDiagnostics {
        observed_latent_abs_max: latents
            .iter()
            .map(|value| value.abs() as f64)
            .fold(0.0, f64::max),
        observed_latent_variance: variance,
        mean_step_output_delta: deltas.iter().map(|value| *value as f64).sum::<f64>()
            / deltas.len().max(1) as f64,
        learned_halt_probability_mean: halts.iter().sum::<f64>() / halts.len().max(1) as f64,
    }
}

fn choose_threshold_recursive(model: &RecursiveHead, val: &[Graph], device: &Device) -> (f32, f32) {
    choose_threshold(val, |graphs, reach, halt| {
        evaluate_recursive(model, graphs, reach, halt, device).0
    })
}

fn choose_threshold_fastslow(model: &FastSlowHead, val: &[Graph], device: &Device) -> (f32, f32) {
    choose_threshold(val, |graphs, reach, halt| {
        evaluate_fastslow(model, graphs, reach, halt, device).0
    })
}

fn choose_threshold(
    val: &[Graph],
    mut evaluate: impl FnMut(&[Graph], f32, f32) -> Metrics,
) -> (f32, f32) {
    let mut best = (-1.0_f64, 0.0_f32, 0.5_f32, 0.0_f64);
    for reach_idx in -40..=40 {
        let reach = reach_idx as f32 / 10.0;
        for halt_idx in 1..=9 {
            let halt = halt_idx as f32 / 10.0;
            let metric = evaluate(val, reach, halt);
            // Select exact graph score first, then node score, then the least
            // compute among equally accurate validation settings.
            let rank = metric.exact_graph_accuracy * 100.0 + metric.node_accuracy
                - metric.mean_computational_updates * 1.0e-3;
            if rank > best.0 {
                best = (rank, reach, halt, metric.exact_graph_accuracy);
            }
        }
    }
    (best.1, best.2)
}

fn evaluate_fixed_recursive(
    model: &RecursiveHead,
    graphs: &[Graph],
    threshold: f32,
    device: &Device,
) -> Metrics {
    evaluate_fixed(
        graphs,
        threshold,
        MAX_HOPS,
        MAX_HOPS,
        MAX_HOPS,
        |graph, step| {
            let input = tensor(graph.observation(), [1, OBS_WIDTH], device);
            let message = Tensor::zeros([1, MESSAGE_WIDTH], device);
            let mut state = model.core.initial_state(1, device).unwrap();
            let mut output = vec![0.0; NODES];
            for _ in 0..step {
                let (next, _) = model
                    .core
                    .recursive_step(input.clone(), state, message.clone())
                    .unwrap();
                state = next;
                output = model
                    .reachability
                    .forward(state.candidate_y.clone())
                    .into_data()
                    .try_to_vec::<f32>()
                    .unwrap();
            }
            output
        },
    )
}

fn evaluate_fixed_fastslow(
    model: &FastSlowHead,
    graphs: &[Graph],
    threshold: f32,
    device: &Device,
) -> Metrics {
    let cycles = MAX_HOPS.div_ceil(2);
    evaluate_fixed(
        graphs,
        threshold,
        cycles * 2,
        cycles * 3,
        cycles,
        |graph, cycles| {
            let input = tensor(graph.observation(), [1, OBS_WIDTH], device);
            let message = Tensor::zeros([1, MESSAGE_WIDTH], device);
            let mut state = model.core.initial_state(1, device).unwrap();
            let mut output = vec![0.0; NODES];
            for _ in 0..cycles {
                let (next, _) = model
                    .core
                    .cycle(input.clone(), state, message.clone(), 2)
                    .unwrap();
                state = next;
                output = model
                    .reachability
                    .forward(state.slow.clone())
                    .into_data()
                    .try_to_vec::<f32>()
                    .unwrap();
            }
            output
        },
    )
}

fn evaluate_fixed(
    graphs: &[Graph],
    threshold: f32,
    reasoning_steps: usize,
    computational_updates: usize,
    model_steps: usize,
    mut predict: impl FnMut(&Graph, usize) -> Vec<f32>,
) -> Metrics {
    let mut correct = 0;
    let mut count = 0;
    let mut exact_graphs = 0;
    for graph in graphs {
        let prediction = predict(graph, model_steps);
        let target = graph.target(MAX_HOPS);
        let mut exact = true;
        for (logit, value) in prediction.iter().zip(target) {
            let predicted = *logit >= threshold;
            let expected = value > 0.5;
            correct += (predicted == expected) as usize;
            count += 1;
            exact &= predicted == expected;
        }
        exact_graphs += exact as usize;
    }
    Metrics {
        node_accuracy: correct as f64 / count.max(1) as f64,
        exact_graph_accuracy: exact_graphs as f64 / graphs.len().max(1) as f64,
        mean_reasoning_steps: reasoning_steps as f64,
        mean_computational_updates: computational_updates as f64,
        halt_decision_accuracy: 0.0,
        examples: graphs.len(),
    }
}

fn constant_and_oracle_baselines(graphs: &[Graph]) -> serde_json::Value {
    let mut constant_correct = 0;
    let mut total_nodes = 0;
    let mut constant_exact = 0;
    let mut oracle_steps = 0;
    for graph in graphs {
        let truth = graph.target(MAX_HOPS);
        let exact = truth.iter().all(|value| *value > 0.5);
        constant_exact += exact as usize;
        constant_correct += truth.iter().filter(|value| **value > 0.5).count();
        total_nodes += NODES;
        oracle_steps += graph.depth;
    }
    serde_json::json!({
        "constant_predict_all_nodes_reachable": {
            "node_accuracy": constant_correct as f64 / total_nodes.max(1) as f64,
            "exact_graph_accuracy": constant_exact as f64 / graphs.len().max(1) as f64
        },
        "exact_transitive_closure_teacher": {
            "node_accuracy": 1.0,
            "exact_graph_accuracy": 1.0,
            "mean_reasoning_steps": oracle_steps as f64 / graphs.len().max(1) as f64
            ,"mean_computational_updates": oracle_steps as f64 / graphs.len().max(1) as f64
        }
    })
}

fn dataset_hash(graphs: &[Graph]) -> String {
    let mut hasher = Sha256::new();
    for graph in graphs {
        hasher.update(
            graph
                .observation()
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect::<Vec<_>>(),
        );
        hasher.update(
            graph
                .target(MAX_HOPS)
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect::<Vec<_>>(),
        );
    }
    format!("{:x}", hasher.finalize())
}

fn depth_histogram(graphs: &[Graph]) -> Vec<usize> {
    let mut counts = vec![0; MAX_HOPS + 1];
    for graph in graphs {
        counts[graph.depth] += 1;
    }
    counts
}

fn peak_rss_kib() -> Option<u64> {
    let status = fs::read_to_string("/proc/self/status").ok()?;
    status.lines().find_map(|line| {
        line.strip_prefix("VmHWM:")?
            .split_whitespace()
            .next()?
            .parse()
            .ok()
    })
}

fn hash_file(path: &std::path::Path) -> Result<String> {
    let bytes = fs::read(path)?;
    Ok(format!("{:x}", Sha256::digest(bytes)))
}

fn main() -> Result<()> {
    let args = Args::parse();
    if args.graphs < BATCH_SIZE
        || args.graphs > 10_000
        || args.updates == 0
        || args.updates > 50_000
    {
        bail!("graphs must be 32..=10000 and updates 1..=50000")
    }
    let device = match args.device {
        DeviceChoice::Flex => Device::flex(),
        DeviceChoice::Cuda => {
            #[cfg(feature = "cuda")]
            {
                Device::cuda(0)
            }
            #[cfg(not(feature = "cuda"))]
            {
                bail!("CUDA requested; rebuild cogfabric-jev-lab with --features cuda")
            }
        }
    };
    let train = generate_graphs(args.graphs, args.seed ^ 0x31a5, 0.12, 0.38);
    let val = generate_graphs(256, args.seed ^ 0x72b9, 0.15, 0.35);
    let heldout = generate_graphs(512, args.seed ^ 0x9d37, 0.20, 0.32);
    let hashes = DatasetHashes {
        train: dataset_hash(&train),
        validation: dataset_hash(&val),
        heldout: dataset_hash(&heldout),
    };
    let overfit_examples: Vec<Graph> = train.iter().take(8).cloned().collect();

    device.seed(args.seed);
    let start = Instant::now();
    let recursive_training = train_recursive(
        &train,
        args.updates,
        args.learning_rate,
        args.seed + 11,
        &device,
    )?;
    let recursive = recursive_training.model;
    let recursive_loss = recursive_training.loss_before_after;
    let recursive_grads = recursive_training.gradient_l2;
    let recursive_nonzero = recursive_training.nonzero_gradient_tensors;
    let recursive_seconds = recursive_training.train_seconds;
    let recursive_train_seconds = start.elapsed().as_secs_f64();
    fs::create_dir_all(&args.checkpoint_dir)?;
    let recursive_checkpoint = args.checkpoint_dir.join("recursive_jev_core.bpk");
    recursive.clone().save_file(&recursive_checkpoint)?;
    let recursive_checkpoint_sha256 = hash_file(&recursive_checkpoint)?;
    let recursive_overfit = overfit_recursive(&recursive, &overfit_examples, &device)?;
    let (recursive_reach_threshold, recursive_halt_threshold) =
        choose_threshold_recursive(&recursive, &val, &device);
    let val_fixed = evaluate_fixed_recursive(&recursive, &val, recursive_reach_threshold, &device);
    let (val_adaptive, recursive_state) = evaluate_recursive(
        &recursive,
        &val,
        recursive_reach_threshold,
        recursive_halt_threshold,
        &device,
    );
    let test_fixed =
        evaluate_fixed_recursive(&recursive, &heldout, recursive_reach_threshold, &device);
    let (test_adaptive, _) = evaluate_recursive(
        &recursive,
        &heldout,
        recursive_reach_threshold,
        recursive_halt_threshold,
        &device,
    );
    let recursive_report = SweepReport {
        candidate: "recursive_jev_core_reachability_v1",
        implementation_note: "Jev RecursiveJevCore with separate z and y carries; learned halt trained against exact closure depth; independent output head",
        seed: args.seed,
        train_graphs: train.len(),
        validation_graphs: val.len(),
        heldout_graphs: heldout.len(),
        optimizer_updates: args.updates,
        batch_size: BATCH_SIZE,
        learning_rate: args.learning_rate,
        parameter_count: recursive.parameters(),
        checkpoint: recursive_checkpoint.display().to_string(),
        checkpoint_sha256: recursive_checkpoint_sha256,
        train_loss_before_after: recursive_loss,
        first_last_gradient_l2: recursive_grads,
        first_last_nonzero_gradient_tensors: recursive_nonzero,
        finite_gradients: recursive_grads.iter().all(|value| value.is_finite()),
        train_seconds: recursive_seconds.min(recursive_train_seconds),
        peak_rss_kib: peak_rss_kib(),
        validation_reach_logit_threshold: recursive_reach_threshold,
        validation_halt_probability_threshold: recursive_halt_threshold,
        validation_fixed: val_fixed,
        validation_adaptive: val_adaptive,
        heldout_fixed: test_fixed,
        heldout_adaptive: test_adaptive,
        recurrent_state: recursive_state,
        overfit: recursive_overfit,
        dataset_hashes: hashes.clone(),
        caveat: "Procedural eight-node DAG reachability only. Heldout uses same generator family at a changed density; no cross-domain generalization or Engine integration is tested.",
    };

    device.seed(args.seed);
    let start = Instant::now();
    let fastslow_training = train_fastslow(
        &train,
        args.updates,
        args.learning_rate,
        args.seed + 11,
        &device,
    )?;
    let fastslow = fastslow_training.model;
    let fastslow_loss = fastslow_training.loss_before_after;
    let fastslow_grads = fastslow_training.gradient_l2;
    let fastslow_nonzero = fastslow_training.nonzero_gradient_tensors;
    let fastslow_seconds = fastslow_training.train_seconds;
    let fastslow_train_seconds = start.elapsed().as_secs_f64();
    let fastslow_checkpoint = args.checkpoint_dir.join("fast_slow_jev_core.bpk");
    fastslow.clone().save_file(&fastslow_checkpoint)?;
    let fastslow_checkpoint_sha256 = hash_file(&fastslow_checkpoint)?;
    let fastslow_overfit = overfit_fastslow(&fastslow, &overfit_examples, &device)?;
    let (fastslow_reach_threshold, fastslow_halt_threshold) =
        choose_threshold_fastslow(&fastslow, &val, &device);
    let fastslow_val_fixed =
        evaluate_fixed_fastslow(&fastslow, &val, fastslow_reach_threshold, &device);
    let (fastslow_val_adaptive, fastslow_state) = evaluate_fastslow(
        &fastslow,
        &val,
        fastslow_reach_threshold,
        fastslow_halt_threshold,
        &device,
    );
    let fastslow_test_fixed =
        evaluate_fixed_fastslow(&fastslow, &heldout, fastslow_reach_threshold, &device);
    let (fastslow_test_adaptive, _) = evaluate_fastslow(
        &fastslow,
        &heldout,
        fastslow_reach_threshold,
        fastslow_halt_threshold,
        &device,
    );
    let fastslow_report = SweepReport {
        candidate: "fast_slow_jev_core_reachability_v1",
        implementation_note: "Jev FastSlowJevCore with fast recurrent carry and slow workspace; learned halt trained against exact closure depth; two fast updates per slow cycle",
        seed: args.seed,
        train_graphs: train.len(),
        validation_graphs: val.len(),
        heldout_graphs: heldout.len(),
        optimizer_updates: args.updates,
        batch_size: BATCH_SIZE,
        learning_rate: args.learning_rate,
        parameter_count: fastslow.parameters(),
        checkpoint: fastslow_checkpoint.display().to_string(),
        checkpoint_sha256: fastslow_checkpoint_sha256,
        train_loss_before_after: fastslow_loss,
        first_last_gradient_l2: fastslow_grads,
        first_last_nonzero_gradient_tensors: fastslow_nonzero,
        finite_gradients: fastslow_grads.iter().all(|value| value.is_finite()),
        train_seconds: fastslow_seconds.min(fastslow_train_seconds),
        peak_rss_kib: peak_rss_kib(),
        validation_reach_logit_threshold: fastslow_reach_threshold,
        validation_halt_probability_threshold: fastslow_halt_threshold,
        validation_fixed: fastslow_val_fixed,
        validation_adaptive: fastslow_val_adaptive,
        heldout_fixed: fastslow_test_fixed,
        heldout_adaptive: fastslow_test_adaptive,
        recurrent_state: fastslow_state,
        overfit: fastslow_overfit,
        dataset_hashes: hashes,
        caveat: "Procedural eight-node DAG reachability only. Heldout uses same generator family at a changed density; no cross-domain generalization or Engine integration is tested.",
    };
    let output = serde_json::json!({
        "experiment": "matched_recursive_and_fast_slow_jev_core_reachability",
        "seed": args.seed,
        "device": match args.device { DeviceChoice::Flex => "flex/cpu", DeviceChoice::Cuda => "cuda:0" },
        "train_graphs": train.len(),
        "closure_depth_histograms": {
            "train": depth_histogram(&train),
            "validation": depth_histogram(&val),
            "heldout": depth_histogram(&heldout)
        },
        "heldout_baselines": constant_and_oracle_baselines(&heldout),
        "optimizer_updates_per_model": args.updates,
        "batch_size": BATCH_SIZE,
        "parameter_match_delta": recursive.parameters().abs_diff(fastslow.parameters()),
        "parameter_match_fraction": recursive.parameters().abs_diff(fastslow.parameters()) as f64 / recursive.parameters().max(fastslow.parameters()) as f64,
        "peak_rss_kib": peak_rss_kib(),
        "models": [recursive_report, fastslow_report],
        "overall_caveat": "A single procedural graph task is a mechanism test, not a general Jev capability benchmark. Thresholds were selected on validation only; heldout labels were evaluated once after selection."
    });
    let serialized = serde_json::to_vec_pretty(&output)?;
    if let Some(parent) = args.report.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&args.report, &serialized)?;
    println!("{}", String::from_utf8_lossy(&serialized));
    Ok(())
}

fn overfit_recursive(
    model: &RecursiveHead,
    graphs: &[Graph],
    device: &Device,
) -> Result<OverfitDiagnostics> {
    let autodiff = device.clone().autodiff();
    let mut trainable = RecursiveHead::new(&autodiff)?;
    // The loaded learned model is not mutated. This fixture uses the same
    // initial seed path to test whether gradients can fit an eight-graph slice.
    let before = recursive_objective(&trainable, graphs, &autodiff)?
        .into_data()
        .try_to_vec::<f32>()?[0] as f64;
    let grads = recursive_objective(&trainable, graphs, &autodiff)?.backward();
    let gradients = GradientsParams::from_grads(grads, &trainable);
    let (gradient_l2, nonzero) = gradient_summary(&trainable, &gradients);
    let before_params = parameter_values(&trainable);
    let mut optimizer = AdamConfig::new().init();
    for _ in 0..250 {
        let loss = recursive_objective(&trainable, graphs, &autodiff)?;
        let gradients = GradientsParams::from_grads(loss.backward(), &trainable);
        trainable = optimizer.step(0.003, trainable, gradients);
    }
    let after = recursive_objective(&trainable, graphs, &autodiff)?
        .into_data()
        .try_to_vec::<f32>()?[0] as f64;
    let update = parameter_delta(&before_params, &parameter_values(&trainable));
    let _ = model;
    Ok(OverfitDiagnostics {
        examples: graphs.len(),
        loss_before_after: [before, after],
        gradient_l2,
        finite_nonzero_gradient_tensors: nonzero,
        parameter_update_l2: update,
    })
}

fn overfit_fastslow(
    model: &FastSlowHead,
    graphs: &[Graph],
    device: &Device,
) -> Result<OverfitDiagnostics> {
    let autodiff = device.clone().autodiff();
    let mut trainable = FastSlowHead::new(&autodiff)?;
    let before = fastslow_objective(&trainable, graphs, &autodiff)?
        .into_data()
        .try_to_vec::<f32>()?[0] as f64;
    let grads = fastslow_objective(&trainable, graphs, &autodiff)?.backward();
    let gradients = GradientsParams::from_grads(grads, &trainable);
    let (gradient_l2, nonzero) = gradient_summary(&trainable, &gradients);
    let before_params = parameter_values(&trainable);
    let mut optimizer = AdamConfig::new().init();
    for _ in 0..250 {
        let loss = fastslow_objective(&trainable, graphs, &autodiff)?;
        let gradients = GradientsParams::from_grads(loss.backward(), &trainable);
        trainable = optimizer.step(0.003, trainable, gradients);
    }
    let after = fastslow_objective(&trainable, graphs, &autodiff)?
        .into_data()
        .try_to_vec::<f32>()?[0] as f64;
    let update = parameter_delta(&before_params, &parameter_values(&trainable));
    let _ = model;
    Ok(OverfitDiagnostics {
        examples: graphs.len(),
        loss_before_after: [before, after],
        gradient_l2,
        finite_nonzero_gradient_tensors: nonzero,
        parameter_update_l2: update,
    })
}

fn parameter_values<M: Module>(model: &M) -> Vec<f32> {
    struct Visitor(Vec<f32>);
    impl ModuleVisitor for Visitor {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            self.0.extend(
                param
                    .val()
                    .into_data()
                    .try_to_vec::<f32>()
                    .unwrap_or_default(),
            );
        }
    }
    let mut visitor = Visitor(Vec::new());
    model.visit(&mut visitor);
    visitor.0
}

fn parameter_delta(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(left, right)| (*left as f64 - *right as f64).powi(2))
        .sum::<f64>()
        .sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graph_oracle_computes_bounded_transitive_reachability() {
        let mut adjacency = [[0.0; NODES]; NODES];
        adjacency[0][1] = 1.0;
        adjacency[1][2] = 1.0;
        let graph = Graph {
            adjacency,
            source: 0,
            closure_by_hop: vec![
                [1., 0., 0., 0., 0., 0., 0., 0.],
                [1., 1., 0., 0., 0., 0., 0., 0.],
                [1., 1., 1., 0., 0., 0., 0., 0.],
                [1., 1., 1., 0., 0., 0., 0., 0.],
                [1., 1., 1., 0., 0., 0., 0., 0.],
                [1., 1., 1., 0., 0., 0., 0., 0.],
                [1., 1., 1., 0., 0., 0., 0., 0.],
                [1., 1., 1., 0., 0., 0., 0., 0.],
            ],
            depth: 2,
        };
        assert_eq!(graph.target(1)[2], 0.0);
        assert_eq!(graph.target(2)[2], 1.0);
        assert_eq!(graph.target(99)[2], 1.0);
    }

    #[test]
    fn capacities_are_close_enough_for_controlled_comparison() {
        let device = Device::flex();
        let recursive = RecursiveHead::new(&device).unwrap();
        let fastslow = FastSlowHead::new(&device).unwrap();
        assert!(recursive.parameters().abs_diff(fastslow.parameters()) < 300);
    }

    #[test]
    fn halt_bce_is_finite_and_nonzero_for_positive_and_negative_targets() {
        let device = Device::flex();
        let positive = bce_logits(
            tensor(vec![0.3], [1, 1], &device),
            tensor(vec![1.0], [1, 1], &device),
        )
        .into_data()
        .try_to_vec::<f32>()
        .unwrap()[0];
        let negative = bce_logits(
            tensor(vec![-0.4], [1, 1], &device),
            tensor(vec![0.0], [1, 1], &device),
        )
        .into_data()
        .try_to_vec::<f32>()
        .unwrap()[0];
        assert!(positive.is_finite() && positive > 0.0);
        assert!(negative.is_finite() && negative > 0.0);
    }

    #[test]
    fn generated_data_hashes_are_reproducible_and_splits_differ() {
        let first = generate_graphs(16, 9, 0.1, 0.3);
        let same = generate_graphs(16, 9, 0.1, 0.3);
        let other = generate_graphs(16, 10, 0.1, 0.3);
        assert_eq!(dataset_hash(&first), dataset_hash(&same));
        assert_ne!(dataset_hash(&first), dataset_hash(&other));
        assert!(first
            .iter()
            .all(|graph| (1..=MAX_HOPS).contains(&graph.depth)));
    }
}
