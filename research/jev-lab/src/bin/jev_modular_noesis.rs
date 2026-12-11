//! Modular Noesis experiment: independently train a recurrent Solver, freeze it,
//! then train a candidate-conditioned Critic over fixed Solver-generated pools.
//!
//! This is an isolated graph-coloring research slice, not production readiness.
//! The recurrent relation step is adapted from HRM/TRM's repeated latent updates:
//! each bounded cycle reinjects the observation and exchanges hidden messages
//! over the graph. Unlike HRM, there is no hierarchical Transformer or learned
//! ACT halting; the cycle budget is fixed and reported explicitly.

use anyhow::{bail, ensure, Context, Result};
use burn::{
    module::Module,
    nn::{
        loss::{BinaryCrossEntropyLossConfig, CrossEntropyLossConfig},
        Linear, LinearConfig,
    },
    optim::{AdamConfig, GradientsParams},
    tensor::{activation, Device, Int, Tensor, TensorData},
};
use clap::Parser;
use cogfabric_jev_model::Arche;
use rand_chacha::ChaCha8Rng;
use rand_core::{RngCore, SeedableRng};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{fs, path::PathBuf, time::Instant};

const SCHEMA_VERSION: u16 = 1;
const N: usize = 8;
const COLORS: usize = 3;
const OBS: usize = N + 2; // active flag, normalized degree, adjacency row
const CRITIC_OBS: usize = OBS + COLORS + 1; // graph, candidate color, confidence
const HIDDEN: usize = 24;
const RELATIONAL_CYCLES: usize = 4;

#[derive(Parser)]
#[command(about = "Train a frozen Noesis Solver and an independent candidate-conditioned Critic")]
struct Args {
    #[arg(long, default_value = "/tmp/jev-modular-solver.bpk")]
    solver_checkpoint: PathBuf,
    #[arg(long, default_value = "/tmp/jev-modular-critic.bpk")]
    critic_checkpoint: PathBuf,
    #[arg(long, default_value = "/tmp/jev-modular-noesis-report.json")]
    report: PathBuf,
    #[arg(long, default_value_t = 384)]
    train_graphs: usize,
    #[arg(long, default_value_t = 128)]
    test_graphs: usize,
    #[arg(long, default_value_t = 8)]
    solver_epochs: usize,
    #[arg(long, default_value_t = 5)]
    critic_epochs: usize,
    #[arg(long, default_value_t = 8)]
    candidates_per_graph: usize,
    #[arg(long, default_value_t = 0.002)]
    learning_rate: f64,
    #[arg(long, default_value_t = 0x4a45564d4f443031)]
    seed: u64,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum CandidateSource {
    SolverSample,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
enum ReasoningAction {
    AssignColor { node: usize, color: u8 },
    Terminate,
}

/// Candidate values and actions have their own typed fields; they are never
/// packed into graph coordinates or observation features.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct TypedCandidateV1 {
    schema_version: u16,
    source: CandidateSource,
    colors: Vec<u8>,
    confidence: f32,
    actions: Vec<ReasoningAction>,
}

impl TypedCandidateV1 {
    fn validate(&self) -> Result<()> {
        ensure!(
            self.schema_version == SCHEMA_VERSION,
            "unsupported candidate schema"
        );
        ensure!(
            self.colors.len() == N && self.colors.iter().all(|c| (*c as usize) < COLORS),
            "invalid typed color assignment"
        );
        ensure!(
            self.actions.len() == N + 1,
            "candidate must carry one action per entity and a termination action"
        );
        Ok(())
    }
}

#[derive(Clone)]
struct Graph {
    adjacency: Vec<f32>,
    target: Vec<u8>,
    obs: Vec<f32>,
}

#[derive(Module, Debug)]
struct Solver {
    core: Arche,
    color_head: Linear,
}

impl Solver {
    fn new(device: &Device) -> Self {
        Self {
            core: Arche::new(OBS, HIDDEN, HIDDEN, device).expect("valid solver dimensions"),
            color_head: LinearConfig::new(HIDDEN, COLORS).init(device),
        }
    }

    fn forward(&self, obs: Tensor<2>, adjacency: Tensor<2>) -> Tensor<2> {
        let rows = obs.dims()[0];
        let device = obs.device();
        let mut state = self.core.initial_state(rows, &device).expect("valid state");
        for _ in 0..RELATIONAL_CYCLES {
            let peer = adjacency.clone().matmul(state.clone());
            state = self
                .core
                .step(obs.clone(), state, peer)
                .expect("valid solver step");
        }
        self.color_head.forward(state)
    }
}

#[derive(Module, Debug)]
struct Critic {
    core: Arche,
    conflict_head: Linear,
}

impl Critic {
    fn new(device: &Device) -> Self {
        Self {
            core: Arche::new(CRITIC_OBS, HIDDEN, HIDDEN, device).expect("valid critic dimensions"),
            conflict_head: LinearConfig::new(HIDDEN, 1).init(device),
        }
    }

    fn forward(&self, obs: Tensor<2>, adjacency: Tensor<2>) -> Tensor<2> {
        let rows = obs.dims()[0];
        let device = obs.device();
        let mut state = self.core.initial_state(rows, &device).expect("valid state");
        for _ in 0..RELATIONAL_CYCLES {
            let peer = adjacency.clone().matmul(state.clone());
            state = self
                .core
                .step(obs.clone(), state, peer)
                .expect("valid critic step");
        }
        self.conflict_head.forward(state)
    }
}

#[derive(Clone)]
struct PoolItem {
    graph_index: usize,
    candidate: TypedCandidateV1,
    node_errors: Vec<f32>,
    exact_conflicts: usize,
}

#[derive(Serialize)]
struct Report {
    experiment: &'static str,
    candidate_schema_version: u16,
    task: &'static str,
    train_graphs: usize,
    test_graphs: usize,
    seed: u64,
    learning_rate: f64,
    solver_epochs: usize,
    critic_epochs: usize,
    candidates_per_graph: usize,
    solver_parameters: usize,
    critic_parameters: usize,
    solver_checkpoint_sha256: String,
    critic_checkpoint_sha256: String,
    solver_training_seconds: f64,
    critic_training_seconds: f64,
    solver_train_loss_start: f64,
    solver_train_loss_end: f64,
    critic_train_loss_start: f64,
    critic_train_loss_end: f64,
    pass_at_k: f64,
    confidence_selected_success: f64,
    random_selected_success: f64,
    critic_selected_success: f64,
    oracle_selected_success: f64,
    critic_pairwise_ranking_accuracy: f64,
    critic_correction_rate: f64,
    unsupported_claims: &'static str,
}

fn main() -> Result<()> {
    let args = Args::parse();
    if args.train_graphs < 4
        || args.test_graphs == 0
        || args.solver_epochs == 0
        || args.critic_epochs == 0
        || args.candidates_per_graph < 2
        || !(0.0..=0.1).contains(&args.learning_rate)
        || args.learning_rate == 0.0
    {
        bail!("invalid training or evaluation configuration");
    }
    for path in [
        &args.solver_checkpoint,
        &args.critic_checkpoint,
        &args.report,
    ] {
        if path.exists() {
            bail!("refusing to overwrite {}", path.display());
        }
    }
    let mut rng = ChaCha8Rng::seed_from_u64(args.seed);
    let train = (0..args.train_graphs)
        .map(|_| make_graph(&mut rng))
        .collect::<Vec<_>>();
    let test = (0..args.test_graphs)
        .map(|_| make_graph(&mut rng))
        .collect::<Vec<_>>();
    let device = Device::flex();
    device.seed(args.seed);

    let train_device = device.clone().autodiff();
    let mut solver = Solver::new(&train_device);
    let solver_params = solver.num_params();
    let ce = CrossEntropyLossConfig::new().init(&train_device);
    let first_solver_loss = solver_loss(&solver, &train, &ce, &train_device);
    let mut solver_optim = AdamConfig::new().init();
    let start = Instant::now();
    for _ in 0..args.solver_epochs {
        for graph in &train {
            let logits = solver.forward(
                tensor2(graph.obs.clone(), [N, OBS], &train_device),
                tensor2(graph.adjacency.clone(), [N, N], &train_device),
            );
            let target = Tensor::<1, Int>::from_data(
                TensorData::new(
                    graph.target.iter().map(|&c| c as i32).collect::<Vec<_>>(),
                    [N],
                ),
                &train_device,
            );
            let loss = ce.forward(logits, target);
            let grads = GradientsParams::from_grads(loss.backward(), &solver);
            solver = solver_optim.step(args.learning_rate, solver, grads);
        }
    }
    let solver_seconds = start.elapsed().as_secs_f64();
    let final_solver_loss = solver_loss(&solver, &train, &ce, &train_device);
    let solver = solver.valid(); // immutable from this point onward; Critic never owns these parameters.
    if let Some(parent) = args.solver_checkpoint.parent() {
        fs::create_dir_all(parent)?;
    }
    solver
        .clone()
        .save_file(&args.solver_checkpoint)
        .context("saving independently trained Solver")?;
    let solver_hash = hash_file(&args.solver_checkpoint)?;
    let frozen_solver = Solver::new(&device)
        .try_load_file(&args.solver_checkpoint)
        .context("reloading the frozen Solver checkpoint")?
        .valid();

    let train_pools = make_pools(
        &frozen_solver,
        &train,
        args.candidates_per_graph,
        args.seed ^ 0x51,
        &device,
    );
    let test_pools = make_pools(
        &frozen_solver,
        &test,
        args.candidates_per_graph,
        args.seed ^ 0x91,
        &device,
    );
    // Freeze candidate identity/order before Critic training. The same test pools
    // are scored by confidence, random, Critic, and exact oracle selectors.
    let critic_device = device.clone().autodiff();
    let mut critic = Critic::new(&critic_device);
    let critic_params = critic.num_params();
    let bce = BinaryCrossEntropyLossConfig::new()
        .with_logits(true)
        .init(&critic_device);
    let first_critic_loss = critic_loss(&critic, &train_pools, &train, &bce, &critic_device);
    let mut critic_optim = AdamConfig::new().init();
    let start = Instant::now();
    for _ in 0..args.critic_epochs {
        for item in &train_pools {
            let graph = &train[item.graph_index];
            let features = critic_features(graph, &item.candidate);
            let logits = critic.forward(
                tensor2(features, [N, CRITIC_OBS], &critic_device),
                tensor2(graph.adjacency.clone(), [N, N], &critic_device),
            );
            let labels = Tensor::<2, Int>::from_data(
                TensorData::new(
                    item.node_errors
                        .iter()
                        .map(|&x| i32::from(x > 0.5))
                        .collect::<Vec<_>>(),
                    [N, 1],
                ),
                &critic_device,
            );
            let loss = bce.forward(logits, labels);
            let grads = GradientsParams::from_grads(loss.backward(), &critic);
            critic = critic_optim.step(args.learning_rate, critic, grads);
        }
    }
    let critic_seconds = start.elapsed().as_secs_f64();
    let final_critic_loss = critic_loss(&critic, &train_pools, &train, &bce, &critic_device);
    let critic = critic.valid();
    if let Some(parent) = args.critic_checkpoint.parent() {
        fs::create_dir_all(parent)?;
    }
    critic
        .clone()
        .save_file(&args.critic_checkpoint)
        .context("saving independently trained Critic")?;
    let critic_hash = hash_file(&args.critic_checkpoint)?;

    let metrics = evaluate(&critic, &test_pools, &test, &device, args.seed ^ 0xe7)?;
    let report = Report {
        experiment: "jev_modular_noesis_solver_critic_v1", candidate_schema_version: SCHEMA_VERSION,
        task: "procedurally generated planted 3-coloring on fixed 8-node graphs; exact validity checks every edge",
        train_graphs: train.len(), test_graphs: test.len(), seed: args.seed, learning_rate: args.learning_rate,
        solver_epochs: args.solver_epochs, critic_epochs: args.critic_epochs, candidates_per_graph: args.candidates_per_graph,
        solver_parameters: solver_params, critic_parameters: critic_params,
        solver_checkpoint_sha256: solver_hash, critic_checkpoint_sha256: critic_hash,
        solver_training_seconds: solver_seconds, critic_training_seconds: critic_seconds,
        solver_train_loss_start: first_solver_loss, solver_train_loss_end: final_solver_loss,
        critic_train_loss_start: first_critic_loss, critic_train_loss_end: final_critic_loss,
        pass_at_k: metrics.pass_at_k, confidence_selected_success: metrics.confidence, random_selected_success: metrics.random,
        critic_selected_success: metrics.critic, oracle_selected_success: metrics.oracle,
        critic_pairwise_ranking_accuracy: metrics.pairwise, critic_correction_rate: metrics.correction,
        unsupported_claims: "Synthetic fixed-size coloring only; no learned Explorer/Reflector, no out-of-family generalization, and no production Engine integration.",
    };
    if let Some(parent) = args.report.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&args.report, serde_json::to_vec_pretty(&report)?)?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

struct Metrics {
    pass_at_k: f64,
    confidence: f64,
    random: f64,
    critic: f64,
    oracle: f64,
    pairwise: f64,
    correction: f64,
}

fn evaluate(
    critic: &Critic,
    pools: &[PoolItem],
    graphs: &[Graph],
    device: &Device,
    seed: u64,
) -> Result<Metrics> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut totals = [0usize; 6]; // pass, confidence, random, critic, oracle, correction
    let mut pairs = 0usize;
    let mut pair_correct = 0usize;
    for (g, graph) in graphs.iter().enumerate() {
        let items = pools
            .iter()
            .filter(|x| x.graph_index == g)
            .collect::<Vec<_>>();
        ensure!(!items.is_empty(), "candidate pool missing graph");
        totals[0] += usize::from(items.iter().any(|x| x.exact_conflicts == 0));
        let confidence_idx = items
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.candidate.confidence.total_cmp(&b.candidate.confidence))
            .map(|(i, _)| i)
            .unwrap();
        let random_idx = (rng.next_u32() as usize) % items.len();
        let critic_scores = items
            .iter()
            .map(|item| critic_score(critic, item, graph, device))
            .collect::<Result<Vec<_>>>()?;
        let critic_idx = critic_scores
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(i, _)| i)
            .unwrap();
        let oracle_idx = items
            .iter()
            .enumerate()
            .min_by_key(|(_, item)| item.exact_conflicts)
            .map(|(i, _)| i)
            .unwrap();
        totals[1] += usize::from(items[confidence_idx].exact_conflicts == 0);
        totals[2] += usize::from(items[random_idx].exact_conflicts == 0);
        totals[3] += usize::from(items[critic_idx].exact_conflicts == 0);
        totals[4] += usize::from(items[oracle_idx].exact_conflicts == 0);
        totals[5] += usize::from(
            items[confidence_idx].exact_conflicts > 0 && items[critic_idx].exact_conflicts == 0,
        );
        for i in 0..items.len() {
            for j in i + 1..items.len() {
                let err_order = items[i].exact_conflicts.cmp(&items[j].exact_conflicts);
                if err_order != std::cmp::Ordering::Equal {
                    pairs += 1;
                    let score_order = critic_scores[i].total_cmp(&critic_scores[j]);
                    if (err_order == std::cmp::Ordering::Less
                        && score_order == std::cmp::Ordering::Less)
                        || (err_order == std::cmp::Ordering::Greater
                            && score_order == std::cmp::Ordering::Greater)
                    {
                        pair_correct += 1;
                    }
                }
            }
        }
    }
    let denom = graphs.len() as f64;
    Ok(Metrics {
        pass_at_k: totals[0] as f64 / denom,
        confidence: totals[1] as f64 / denom,
        random: totals[2] as f64 / denom,
        critic: totals[3] as f64 / denom,
        oracle: totals[4] as f64 / denom,
        correction: totals[5] as f64 / denom,
        pairwise: if pairs == 0 {
            0.0
        } else {
            pair_correct as f64 / pairs as f64
        },
    })
}

fn solver_loss(
    model: &Solver,
    graphs: &[Graph],
    loss_fn: &burn::nn::loss::CrossEntropyLoss,
    device: &Device,
) -> f64 {
    let sum = graphs
        .iter()
        .map(|g| {
            let logits = model.forward(
                tensor2(g.obs.clone(), [N, OBS], device),
                tensor2(g.adjacency.clone(), [N, N], device),
            );
            let y = Tensor::<1, Int>::from_data(
                TensorData::new(g.target.iter().map(|&x| x as i32).collect::<Vec<_>>(), [N]),
                device,
            );
            loss_fn.forward(logits, y).into_scalar::<f32>() as f64
        })
        .sum::<f64>();
    sum / graphs.len() as f64
}

fn critic_loss(
    model: &Critic,
    pools: &[PoolItem],
    graphs: &[Graph],
    loss_fn: &burn::nn::loss::BinaryCrossEntropyLoss,
    device: &Device,
) -> f64 {
    let sum = pools
        .iter()
        .map(|item| {
            let g = &graphs[item.graph_index];
            let logits = model.forward(
                tensor2(critic_features(g, &item.candidate), [N, CRITIC_OBS], device),
                tensor2(g.adjacency.clone(), [N, N], device),
            );
            let y = Tensor::<2, Int>::from_data(
                TensorData::new(
                    item.node_errors
                        .iter()
                        .map(|&x| i32::from(x > 0.5))
                        .collect::<Vec<_>>(),
                    [N, 1],
                ),
                device,
            );
            loss_fn.forward(logits, y).into_scalar::<f32>() as f64
        })
        .sum::<f64>();
    sum / pools.len() as f64
}

fn make_pools(
    solver: &Solver,
    graphs: &[Graph],
    k: usize,
    seed: u64,
    device: &Device,
) -> Vec<PoolItem> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut out = Vec::with_capacity(graphs.len() * k);
    for (gi, g) in graphs.iter().enumerate() {
        let logits = solver.forward(
            tensor2(g.obs.clone(), [N, OBS], device),
            tensor2(g.adjacency.clone(), [N, N], device),
        );
        let probabilities = activation::softmax(logits.clone(), 1)
            .into_data()
            .try_to_vec::<f32>()
            .expect("solver probability conversion");
        drop(logits);
        for _ in 0..k {
            let mut colors = Vec::with_capacity(N);
            let mut confidence = 0.0;
            for i in 0..N {
                let p = &probabilities[i * COLORS..(i + 1) * COLORS];
                confidence += p.iter().copied().fold(0.0, f32::max);
                let color = sample(p, &mut rng);
                colors.push(color as u8);
            }
            confidence /= N as f32;
            let mut actions = (0..N)
                .map(|node| ReasoningAction::AssignColor {
                    node,
                    color: colors[node],
                })
                .collect::<Vec<_>>();
            actions.push(ReasoningAction::Terminate);
            let candidate = TypedCandidateV1 {
                schema_version: SCHEMA_VERSION,
                source: CandidateSource::SolverSample,
                colors,
                confidence,
                actions,
            };
            candidate.validate().expect("generated candidate schema");
            let errors = conflict_labels(g, &candidate.colors);
            let exact_conflicts = errors.iter().filter(|&&e| e > 0.5).count();
            out.push(PoolItem {
                graph_index: gi,
                candidate,
                node_errors: errors,
                exact_conflicts,
            });
        }
    }
    out
}

fn critic_score(model: &Critic, item: &PoolItem, g: &Graph, device: &Device) -> Result<f32> {
    let logits = model.forward(
        tensor2(critic_features(g, &item.candidate), [N, CRITIC_OBS], device),
        tensor2(g.adjacency.clone(), [N, N], device),
    );
    let probabilities = activation::sigmoid(logits)
        .into_data()
        .try_to_vec::<f32>()?;
    Ok(probabilities.iter().sum::<f32>() / N as f32)
}

fn critic_features(g: &Graph, c: &TypedCandidateV1) -> Vec<f32> {
    let mut out = Vec::with_capacity(N * CRITIC_OBS);
    for i in 0..N {
        out.extend_from_slice(&g.obs[i * OBS..(i + 1) * OBS]);
        for color in 0..COLORS {
            out.push(if c.colors[i] as usize == color {
                1.0
            } else {
                0.0
            });
        }
        out.push(c.confidence);
    }
    out
}

fn make_graph(rng: &mut ChaCha8Rng) -> Graph {
    let target = (0..N)
        .map(|_| (rng.next_u32() as usize % COLORS) as u8)
        .collect::<Vec<_>>();
    let mut adj = vec![0.0; N * N];
    for i in 0..N {
        for j in i + 1..N {
            if target[i] != target[j] && rng.next_u32() % 100 < 34 {
                adj[i * N + j] = 1.0;
                adj[j * N + i] = 1.0;
            }
        }
    }
    let mut obs = Vec::with_capacity(N * OBS);
    for i in 0..N {
        let deg = adj[i * N..(i + 1) * N].iter().sum::<f32>();
        obs.extend([1.0, deg / (N as f32 - 1.0)]);
        obs.extend_from_slice(&adj[i * N..(i + 1) * N]);
    }
    Graph {
        adjacency: adj,
        target,
        obs,
    }
}

fn conflict_labels(g: &Graph, colors: &[u8]) -> Vec<f32> {
    (0..N)
        .map(|i| {
            let mut bad = false;
            for j in 0..N {
                if g.adjacency[i * N + j] > 0.5 && colors[i] == colors[j] {
                    bad = true;
                    break;
                }
            }
            f32::from(bad)
        })
        .collect()
}

fn sample(p: &[f32], rng: &mut ChaCha8Rng) -> usize {
    let x = (rng.next_u32() as f64 / u32::MAX as f64) as f32;
    let mut sum = 0.0;
    for (i, &v) in p.iter().enumerate() {
        sum += v;
        if x <= sum {
            return i;
        }
    }
    p.len() - 1
}

fn tensor2(values: Vec<f32>, shape: [usize; 2], device: &Device) -> Tensor<2> {
    Tensor::from_data(TensorData::new(values, shape), device)
}
fn hash_file(path: &PathBuf) -> Result<String> {
    let bytes = fs::read(path)?;
    Ok(format!("{:x}", Sha256::digest(bytes)))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn candidate_v1_keeps_payload_and_actions_separate() {
        let c = TypedCandidateV1 {
            schema_version: 1,
            source: CandidateSource::SolverSample,
            colors: vec![0; N],
            confidence: 0.5,
            actions: (0..N)
                .map(|node| ReasoningAction::AssignColor { node, color: 0 })
                .chain([ReasoningAction::Terminate])
                .collect(),
        };
        c.validate().unwrap();
        let json = serde_json::to_value(&c).unwrap();
        assert!(json.get("colors").is_some());
        assert!(json.get("actions").is_some());
        assert!(json.get("confidence").is_some());
    }
    #[test]
    fn verifier_flags_both_endpoints_of_a_conflict() {
        let mut g = make_graph(&mut ChaCha8Rng::seed_from_u64(7));
        g.adjacency.fill(0.0);
        g.adjacency[2] = 1.0;
        g.adjacency[2 * N] = 1.0;
        let mut colors = g.target.clone();
        colors[0] = 1;
        colors[2] = 1;
        let labels = conflict_labels(&g, &colors);
        assert_eq!(labels.iter().filter(|&&x| x > 0.5).count(), 2);
    }
}
