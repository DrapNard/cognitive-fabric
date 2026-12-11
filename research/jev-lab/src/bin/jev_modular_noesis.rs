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

const SCHEMA_VERSION: u16 = 2;
const N: usize = 8;
const COLORS: usize = 3;
const OBS: usize = N + 2; // active flag, normalized degree, adjacency row
const CRITIC_OBS: usize = OBS + COLORS + 1; // graph, candidate color, confidence
const HIDDEN: usize = 24;
const RELATIONAL_CYCLES: usize = 4;
const COLOR_PERMUTATIONS: [[u8; COLORS]; 6] = [
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
];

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
    validation_graphs: usize,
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
struct TypedCandidateV2 {
    schema_version: u16,
    source: CandidateSource,
    graph_size: usize,
    colors: Vec<u8>,
    confidence: f32,
    actions: Vec<ReasoningAction>,
}

impl TypedCandidateV2 {
    fn validate(&self) -> Result<()> {
        ensure!(
            self.schema_version == SCHEMA_VERSION,
            "unsupported candidate schema"
        );
        ensure!(
            (1..=N).contains(&self.graph_size)
                && self.colors.len() == N
                && self.colors.iter().all(|c| (*c as usize) < COLORS),
            "invalid typed color assignment"
        );
        ensure!(
            self.actions.len() == self.graph_size + 1,
            "candidate must carry one action per active entity and a termination action"
        );
        ensure!(
            self.actions
                .iter()
                .take(self.graph_size)
                .enumerate()
                .all(|(node, action)| matches!(action, ReasoningAction::AssignColor { node: action_node, color }
                    if *action_node == node && *color as usize == self.colors[node] as usize))
                && matches!(self.actions.last(), Some(ReasoningAction::Terminate)),
            "candidate reasoning actions disagree with its structured assignment"
        );
        Ok(())
    }
}

#[derive(Clone)]
struct Graph {
    adjacency: Vec<f32>,
    target: Vec<u8>,
    obs: Vec<f32>,
    node_count: usize,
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
    candidate: TypedCandidateV2,
    normalized_log_likelihood: f32,
    node_errors: Vec<f32>,
    exact_conflicts: usize,
}

#[derive(Serialize)]
struct Report {
    experiment: &'static str,
    candidate_schema_version: u16,
    task: &'static str,
    train_graphs: usize,
    validation_graphs: usize,
    test_graphs: usize,
    min_test_graph_nodes: usize,
    max_test_graph_nodes: usize,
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
    confidence_brier_score: f64,
    confidence_calibration_slope: f64,
    confidence_calibration_intercept: f64,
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
        || args.validation_graphs < 4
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
    let train = make_graphs(args.train_graphs, args.seed ^ 0x0054_5241_494e);
    let validation = make_graphs(args.validation_graphs, args.seed ^ 0x0056_414c_4944);
    let test = make_graphs(args.test_graphs, args.seed ^ 0x5445_5354);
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
            let loss = permutation_invariant_ce(
                logits,
                &graph.target,
                graph.node_count,
                &ce,
                &train_device,
            );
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

    let mut train_pools = make_pools(
        &frozen_solver,
        &train,
        args.candidates_per_graph,
        args.seed ^ 0x51,
        &device,
    );
    let validation_pools = make_pools(
        &frozen_solver,
        &validation,
        args.candidates_per_graph,
        args.seed ^ 0x91 ^ 0x0056_414c_4944,
        &device,
    );
    let mut test_pools = make_pools(
        &frozen_solver,
        &test,
        args.candidates_per_graph,
        args.seed ^ 0x91,
        &device,
    );
    let confidence_calibration = Calibrator::fit(&validation_pools)?;
    apply_calibration(&mut train_pools, confidence_calibration);
    apply_calibration(&mut test_pools, confidence_calibration);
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
        experiment: "jev_modular_noesis_solver_critic_v2", candidate_schema_version: SCHEMA_VERSION,
        task: "procedurally generated planted 3-coloring on variable 4-8 node graphs padded to 8; exact active-edge validity checks",
        train_graphs: train.len(), validation_graphs: validation.len(), test_graphs: test.len(),
        min_test_graph_nodes: test.iter().map(|graph| graph.node_count).min().unwrap_or(0),
        max_test_graph_nodes: test.iter().map(|graph| graph.node_count).max().unwrap_or(0),
        seed: args.seed, learning_rate: args.learning_rate,
        solver_epochs: args.solver_epochs, critic_epochs: args.critic_epochs, candidates_per_graph: args.candidates_per_graph,
        solver_parameters: solver_params, critic_parameters: critic_params,
        solver_checkpoint_sha256: solver_hash, critic_checkpoint_sha256: critic_hash,
        solver_training_seconds: solver_seconds, critic_training_seconds: critic_seconds,
        solver_train_loss_start: first_solver_loss, solver_train_loss_end: final_solver_loss,
        critic_train_loss_start: first_critic_loss, critic_train_loss_end: final_critic_loss,
        pass_at_k: metrics.pass_at_k, confidence_selected_success: metrics.confidence, confidence_brier_score: metrics.confidence_brier,
        confidence_calibration_slope: confidence_calibration.slope as f64,
        confidence_calibration_intercept: confidence_calibration.intercept as f64,
        random_selected_success: metrics.random,
        critic_selected_success: metrics.critic, oracle_selected_success: metrics.oracle,
        critic_pairwise_ranking_accuracy: metrics.pairwise, critic_correction_rate: metrics.correction,
        unsupported_claims: "Synthetic 4-8 node coloring only; supervision is invariant to global color renaming but does not cover every valid coloring; no learned Explorer/Reflector, no out-of-family generalization, and no production Engine integration.",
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
    confidence_brier: f64,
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
    let mut confidence_brier = 0.0_f64;
    for (g, graph) in graphs.iter().enumerate() {
        let items = pools
            .iter()
            .filter(|x| x.graph_index == g)
            .collect::<Vec<_>>();
        ensure!(!items.is_empty(), "candidate pool missing graph");
        for item in &items {
            let valid = f64::from(item.exact_conflicts == 0);
            confidence_brier += (item.candidate.confidence as f64 - valid).powi(2);
        }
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
        confidence_brier: confidence_brier / pools.len() as f64,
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
            permutation_invariant_ce(logits, &g.target, g.node_count, loss_fn, device)
                .into_scalar::<f32>() as f64
        })
        .sum::<f64>();
    sum / graphs.len() as f64
}

fn permutation_invariant_ce(
    logits: Tensor<2>,
    target: &[u8],
    graph_size: usize,
    loss_fn: &burn::nn::loss::CrossEntropyLoss,
    device: &Device,
) -> Tensor<1> {
    assert_eq!(target.len(), N);
    assert!((1..=N).contains(&graph_size));
    // Padded nodes do not participate in coloring semantics. Excluding them
    // prevents their arbitrary sentinel color from choosing the preferred
    // global color permutation.
    let active_logits = logits.slice([0..graph_size, 0..COLORS]);
    let losses = COLOR_PERMUTATIONS
        .iter()
        .map(|permutation| {
            let labels = target
                .iter()
                .take(graph_size)
                .map(|&color| permutation[color as usize] as i32)
                .collect::<Vec<_>>();
            let labels = Tensor::<1, Int>::from_data(TensorData::new(labels, [graph_size]), device);
            loss_fn.forward(active_logits.clone(), labels)
        })
        .collect::<Vec<_>>();
    Tensor::stack::<2>(losses, 0).min_dim(0).reshape([1])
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
            for i in 0..N {
                let p = &probabilities[i * COLORS..(i + 1) * COLORS];
                let color = sample(p, &mut rng);
                colors.push(color as u8);
            }
            let normalized_log_likelihood =
                candidate_log_likelihood(&probabilities, &colors, g.node_count)
                    .expect("sampled candidate shape");
            let mut actions = (0..g.node_count)
                .map(|node| ReasoningAction::AssignColor {
                    node,
                    color: colors[node],
                })
                .collect::<Vec<_>>();
            actions.push(ReasoningAction::Terminate);
            let candidate = TypedCandidateV2 {
                schema_version: SCHEMA_VERSION,
                source: CandidateSource::SolverSample,
                graph_size: g.node_count,
                colors,
                confidence: 0.0,
                actions,
            };
            candidate.validate().expect("generated candidate schema");
            let errors = conflict_labels(g, &candidate.colors);
            let exact_conflicts = errors.iter().filter(|&&e| e > 0.5).count();
            out.push(PoolItem {
                graph_index: gi,
                candidate,
                normalized_log_likelihood,
                node_errors: errors,
                exact_conflicts,
            });
        }
    }
    out
}

fn candidate_log_likelihood(
    probabilities: &[f32],
    colors: &[u8],
    graph_size: usize,
) -> Result<f32> {
    ensure!(
        (1..=N).contains(&graph_size) && colors.len() == N && probabilities.len() == N * COLORS,
        "candidate probability shape mismatch"
    );
    let mut total = 0.0_f64;
    for (node, &color) in colors.iter().take(graph_size).enumerate() {
        ensure!((color as usize) < COLORS, "candidate color out of range");
        let probability = probabilities[node * COLORS + color as usize];
        ensure!(
            probability.is_finite() && (0.0..=1.0).contains(&probability),
            "invalid candidate probability"
        );
        total += (probability.max(f32::MIN_POSITIVE) as f64).ln();
    }
    Ok((total / graph_size as f64) as f32)
}

#[derive(Clone, Copy, Debug)]
struct Calibrator {
    slope: f32,
    intercept: f32,
}

impl Calibrator {
    fn fit(validation_pools: &[PoolItem]) -> Result<Self> {
        ensure!(
            validation_pools.len() >= 4,
            "confidence calibration requires at least four candidates"
        );
        let positives = validation_pools
            .iter()
            .filter(|item| item.exact_conflicts == 0)
            .count();
        let prevalence = (positives as f64 + 0.5) / (validation_pools.len() as f64 + 1.0);
        let mut slope = 0.0_f64;
        let mut intercept = (prevalence / (1.0 - prevalence)).ln();
        for _ in 0..100 {
            let (mut grad_slope, mut grad_intercept) = (1.0e-4 * slope, 0.0);
            let (mut h_ss, mut h_si, mut h_ii) = (1.0e-4, 0.0, 0.0);
            for item in validation_pools {
                let x = item.normalized_log_likelihood as f64;
                let y = f64::from(item.exact_conflicts == 0);
                let p = logistic(slope * x + intercept);
                let residual = p - y;
                let weight = p * (1.0 - p);
                grad_slope += residual * x;
                grad_intercept += residual;
                h_ss += weight * x * x;
                h_si += weight * x;
                h_ii += weight;
            }
            let determinant = h_ss * h_ii - h_si * h_si;
            if determinant.abs() < 1.0e-12 {
                break;
            }
            let step_slope = (h_ii * grad_slope - h_si * grad_intercept) / determinant;
            let step_intercept = (-h_si * grad_slope + h_ss * grad_intercept) / determinant;
            slope = (slope - step_slope).clamp(-100.0, 100.0);
            intercept = (intercept - step_intercept).clamp(-20.0, 20.0);
            if step_slope.abs() + step_intercept.abs() < 1.0e-8 {
                break;
            }
        }
        Ok(Self {
            slope: slope as f32,
            intercept: intercept as f32,
        })
    }

    fn predict(self, normalized_log_likelihood: f32) -> f32 {
        logistic((self.slope * normalized_log_likelihood + self.intercept) as f64) as f32
    }
}

fn logistic(value: f64) -> f64 {
    if value >= 0.0 {
        1.0 / (1.0 + (-value).exp())
    } else {
        let exp = value.exp();
        exp / (1.0 + exp)
    }
}

fn apply_calibration(pools: &mut [PoolItem], calibrator: Calibrator) {
    for item in pools {
        item.candidate.confidence = calibrator.predict(item.normalized_log_likelihood);
    }
}

fn make_graphs(count: usize, seed: u64) -> Vec<Graph> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    (0..count).map(|_| make_graph(&mut rng)).collect()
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

fn critic_features(g: &Graph, c: &TypedCandidateV2) -> Vec<f32> {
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
    let node_count = 4 + rng.next_u32() as usize % (N - 3);
    let mut target = vec![0_u8; N];
    for color in target.iter_mut().take(node_count) {
        *color = (rng.next_u32() as usize % COLORS) as u8;
    }
    let mut adj = vec![0.0; N * N];
    for i in 0..node_count {
        for j in i + 1..node_count {
            if target[i] != target[j] && rng.next_u32() % 100 < 34 {
                adj[i * N + j] = 1.0;
                adj[j * N + i] = 1.0;
            }
        }
    }
    let mut obs = Vec::with_capacity(N * OBS);
    for i in 0..N {
        if i >= node_count {
            obs.extend([0.0, 0.0]);
            obs.extend(std::iter::repeat_n(0.0, N));
            continue;
        }
        let deg = adj[i * N..(i + 1) * N].iter().sum::<f32>();
        obs.extend([1.0, deg / (node_count as f32 - 1.0)]);
        obs.extend_from_slice(&adj[i * N..(i + 1) * N]);
    }
    Graph {
        adjacency: adj,
        target,
        obs,
        node_count,
    }
}

fn conflict_labels(g: &Graph, colors: &[u8]) -> Vec<f32> {
    (0..N)
        .map(|i| {
            if i >= g.node_count {
                return 0.0;
            }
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
    fn candidate_v2_keeps_size_payload_and_actions_separate() {
        let c = TypedCandidateV2 {
            schema_version: SCHEMA_VERSION,
            source: CandidateSource::SolverSample,
            graph_size: N,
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

    #[test]
    fn sampled_candidate_log_likelihood_is_assignment_specific_and_repeatable() {
        let mut probabilities = vec![1.0 / COLORS as f32; N * COLORS];
        for node in 0..N {
            probabilities[node * COLORS] = 0.8;
            probabilities[node * COLORS + 1] = 0.1;
            probabilities[node * COLORS + 2] = 0.1;
        }
        let favored = vec![0; N];
        let disfavored = vec![1; N];
        let favored_score = candidate_log_likelihood(&probabilities, &favored, N).unwrap();
        let repeated_score = candidate_log_likelihood(&probabilities, &favored, N).unwrap();
        let disfavored_score = candidate_log_likelihood(&probabilities, &disfavored, N).unwrap();
        assert_eq!(favored_score, repeated_score);
        assert!(favored_score > disfavored_score);

        let calibrator = Calibrator {
            slope: 2.0,
            intercept: 0.0,
        };
        let mut candidates = [
            (vec![0; N], favored_score),
            (vec![1; N], disfavored_score),
            (vec![0; N], repeated_score),
        ]
        .into_iter()
        .map(|(colors, score)| PoolItem {
            graph_index: 0,
            candidate: TypedCandidateV2 {
                schema_version: SCHEMA_VERSION,
                source: CandidateSource::SolverSample,
                graph_size: N,
                colors,
                confidence: 0.0,
                actions: (0..N)
                    .map(|node| ReasoningAction::AssignColor { node, color: 0 })
                    .chain([ReasoningAction::Terminate])
                    .collect(),
            },
            normalized_log_likelihood: score,
            node_errors: vec![0.0; N],
            exact_conflicts: 0,
        })
        .collect::<Vec<_>>();
        apply_calibration(&mut candidates, calibrator);
        assert!(candidates[0].candidate.confidence > candidates[1].candidate.confidence);
        assert_eq!(
            candidates[0].candidate.confidence, candidates[2].candidate.confidence,
            "identical sampled assignments must receive identical confidence"
        );
        assert!((0.0..=1.0).contains(&candidates[0].candidate.confidence));
    }

    #[test]
    fn validation_platt_calibration_is_candidate_specific_and_finite() {
        let calibration_pools = (-16..16)
            .map(|index| {
                let score = index as f32 / 32.0 - 0.5;
                PoolItem {
                    graph_index: 0,
                    candidate: TypedCandidateV2 {
                        schema_version: SCHEMA_VERSION,
                        source: CandidateSource::SolverSample,
                        graph_size: N,
                        colors: vec![0; N],
                        confidence: 0.0,
                        actions: (0..N)
                            .map(|node| ReasoningAction::AssignColor { node, color: 0 })
                            .chain([ReasoningAction::Terminate])
                            .collect(),
                    },
                    normalized_log_likelihood: score,
                    node_errors: vec![0.0; N],
                    exact_conflicts: usize::from(score < -0.05),
                }
            })
            .collect::<Vec<_>>();
        let calibrator = Calibrator::fit(&calibration_pools).unwrap();
        assert!(calibrator.slope.is_finite() && calibrator.intercept.is_finite());
        let low_likelihood = calibrator.predict(-0.45);
        let high_likelihood = calibrator.predict(-0.05);
        assert!((0.0..=1.0).contains(&low_likelihood));
        assert!((0.0..=1.0).contains(&high_likelihood));
        assert!(high_likelihood > low_likelihood);
    }

    #[test]
    fn permutation_invariant_supervision_treats_global_color_renamings_equally() {
        let device = Device::flex().autodiff();
        let loss_fn = CrossEntropyLossConfig::new().init(&device);
        let target = (0..N).map(|node| (node % COLORS) as u8).collect::<Vec<_>>();
        let renamed = target
            .iter()
            .map(|&color| COLOR_PERMUTATIONS[4][color as usize])
            .collect::<Vec<_>>();
        let logits = target
            .iter()
            .flat_map(|&color| {
                (0..COLORS).map(move |candidate| if candidate as u8 == color { 2.0 } else { -1.0 })
            })
            .collect::<Vec<_>>();
        let original_loss = permutation_invariant_ce(
            tensor2(logits.clone(), [N, COLORS], &device),
            &target,
            N,
            &loss_fn,
            &device,
        )
        .into_scalar::<f32>();
        let renamed_loss = permutation_invariant_ce(
            tensor2(logits, [N, COLORS], &device),
            &renamed,
            N,
            &loss_fn,
            &device,
        )
        .into_scalar::<f32>();
        assert!((original_loss - renamed_loss).abs() < 1.0e-5);
    }

    #[test]
    fn permutation_invariant_supervision_ignores_padded_nodes() {
        let device = Device::flex().autodiff();
        let loss_fn = CrossEntropyLossConfig::new().init(&device);
        let graph_size = 4;
        let target = vec![0, 1, 2, 0, 0, 0, 0, 0];
        let renamed = target
            .iter()
            .take(graph_size)
            .map(|&color| COLOR_PERMUTATIONS[3][color as usize])
            .chain(std::iter::repeat(0).take(N - graph_size))
            .collect::<Vec<_>>();
        let active_logits = target
            .iter()
            .take(graph_size)
            .flat_map(|&color| {
                (0..COLORS).map(move |candidate| if candidate as u8 == color { 2.0 } else { -1.0 })
            })
            .collect::<Vec<_>>();
        // Padded rows intentionally favor one color strongly. They must not
        // bias which global color permutation is selected by the objective.
        let mut logits = active_logits;
        logits.extend((0..N - graph_size).flat_map(|_| [9.0, -9.0, -9.0]));
        let original_loss = permutation_invariant_ce(
            tensor2(logits.clone(), [N, COLORS], &device),
            &target,
            graph_size,
            &loss_fn,
            &device,
        )
        .into_scalar::<f32>();
        let renamed_loss = permutation_invariant_ce(
            tensor2(logits, [N, COLORS], &device),
            &renamed,
            graph_size,
            &loss_fn,
            &device,
        )
        .into_scalar::<f32>();
        assert!((original_loss - renamed_loss).abs() < 1.0e-5);
    }

    #[test]
    fn graph_generation_covers_variable_active_sizes_with_fixed_padding() {
        let graphs = make_graphs(256, 91);
        let sizes = graphs
            .iter()
            .map(|graph| graph.node_count)
            .collect::<std::collections::BTreeSet<_>>();
        assert!((4..=N).all(|size| sizes.contains(&size)));
        for graph in graphs {
            assert_eq!(graph.obs.len(), N * OBS);
            assert_eq!(graph.adjacency.len(), N * N);
            for inactive in graph.node_count..N {
                let offset = inactive * OBS;
                assert_eq!(graph.obs[offset], 0.0);
                assert!(graph.obs[offset..offset + OBS]
                    .iter()
                    .all(|value| *value == 0.0));
            }
            let candidate = TypedCandidateV2 {
                schema_version: SCHEMA_VERSION,
                source: CandidateSource::SolverSample,
                graph_size: graph.node_count,
                colors: vec![0; N],
                confidence: 0.5,
                actions: (0..graph.node_count)
                    .map(|node| ReasoningAction::AssignColor { node, color: 0 })
                    .chain([ReasoningAction::Terminate])
                    .collect(),
            };
            candidate.validate().unwrap();
        }
    }
}
