//! Train a Noesis reflection critic on actual recurrent-model trajectories.
//!
//! The Noesis checkpoint supplies every intermediate proposal. Exact shortest
//! paths are computed from graph edges only for critic labels and final scoring.
//! No language model or synthetic output corruption is used in this experiment.

use anyhow::{bail, Context, Result};
use burn::{
    module::{Module, ModuleVisitor, Param},
    nn::{loss::BinaryCrossEntropyLossConfig, Linear, LinearConfig, Tanh},
    optim::AdamConfig,
    tensor::{activation, Device, Tensor, TensorData},
};
use clap::Parser;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
    time::Instant,
};

const HIDDEN: usize = 32;
const FEATURE_WIDTH: usize = 10;
const MAX_NODES: usize = 64;
const MAX_STEPS: usize = 64;
const MAX_SPLIT_BYTES: u64 = 512 * 1024 * 1024;
const MAX_ROW_BYTES: usize = 2_000_000;

#[derive(Parser)]
#[command(about = "Train/evaluate reflection on saved recurrent Noesis trajectories")]
struct Args {
    #[arg(long, default_value = "/tmp/jev-clrs30-dag")]
    dataset: PathBuf,
    #[arg(long)]
    noesis_checkpoint: PathBuf,
    #[arg(long, default_value = "/tmp/jev-trajectory-critic.bpk")]
    output: PathBuf,
    #[arg(long, default_value = "/tmp/jev-trajectory-critic-report.json")]
    report: PathBuf,
    #[arg(long, default_value_t = 64)]
    train_graphs: usize,
    #[arg(long, default_value_t = 8)]
    epochs: usize,
    #[arg(long, default_value_t = 30)]
    overfit_epochs: usize,
    #[arg(long, default_value_t = 4)]
    overfit_graphs: usize,
    #[arg(long, default_value_t = 0.001)]
    learning_rate: f64,
    #[arg(long, default_value_t = 0x4a45565452414a31)]
    seed: u64,
    #[arg(long, default_value_t = 0x4252414e434831)]
    branch_seed: u64,
}

/// Type and parameter order match recurrent_noesis::RecurrentGraphModel.
#[derive(Module, Debug)]
struct NoesisProducer {
    edge_message: Linear,
    state_update: Linear,
    readout: Linear,
}

impl NoesisProducer {
    fn new(device: &Device) -> Self {
        Self {
            edge_message: LinearConfig::new(HIDDEN + 1, HIDDEN).init(device),
            state_update: LinearConfig::new(HIDDEN * 2 + 2, HIDDEN * 2).init(device),
            readout: LinearConfig::new(HIDDEN, 1).init(device),
        }
    }

    fn step(&self, state: Tensor<2>, graph: &GraphTensor) -> Tensor<2> {
        let source_state = graph.source_incidence.clone().matmul(state.clone());
        let edge_input = Tensor::cat(vec![source_state, graph.edge_weights.clone()], 1);
        let messages = self.edge_message.forward(edge_input).tanh();
        let incoming = graph.target_incidence.clone().matmul(messages);
        let gates = self.state_update.forward(Tensor::cat(
            vec![state.clone(), incoming, graph.source_task.clone()],
            1,
        ));
        let n = state.shape()[0];
        let update_gate = activation::sigmoid(gates.clone().slice([0..n, 0..HIDDEN]));
        let candidate = gates.slice([0..n, HIDDEN..HIDDEN * 2]).tanh();
        update_gate.clone() * state + (update_gate.ones_like() - update_gate) * candidate
    }
}

#[derive(Module, Debug)]
struct TrajectoryCritic {
    encode: Linear,
    message: Linear,
    update: Linear,
    error_logit: Linear,
    tanh: Tanh,
}

impl TrajectoryCritic {
    fn new(device: &Device) -> Self {
        Self {
            encode: LinearConfig::new(FEATURE_WIDTH, HIDDEN).init(device),
            message: LinearConfig::new(HIDDEN, HIDDEN).init(device),
            update: LinearConfig::new(HIDDEN * 2, HIDDEN).init(device),
            error_logit: LinearConfig::new(HIDDEN, 1).init(device),
            tanh: Tanh::new(),
        }
    }

    fn forward(&self, features: Tensor<2>, adjacency: &Tensor<2>) -> Tensor<2> {
        let mut state = self.tanh.forward(self.encode.forward(features));
        for _ in 0..3 {
            let neighbors = self
                .message
                .forward(adjacency.clone().matmul(state.clone()));
            state = self
                .tanh
                .forward(self.update.forward(Tensor::cat(vec![state, neighbors], 1)));
        }
        self.error_logit.forward(state)
    }
}

struct GraphTensor {
    source_incidence: Tensor<2>,
    target_incidence: Tensor<2>,
    edge_weights: Tensor<2>,
    source_task: Tensor<2>,
    adjacency: Vec<f32>,
}

#[derive(Clone, Debug, Deserialize)]
struct Edge {
    from: usize,
    to: usize,
    weight: f32,
}

#[derive(Clone, Debug, Deserialize)]
struct Graph {
    nodes: usize,
    source: usize,
    edges: Vec<Edge>,
    distances: Vec<Option<f32>>,
}

#[derive(Deserialize)]
struct Manifest {
    dataset: String,
    version: String,
    archive_sha256: String,
    splits: std::collections::BTreeMap<String, SplitMeta>,
}

#[derive(Deserialize)]
struct SplitMeta {
    graphs: usize,
    sha256: String,
}

#[derive(Clone)]
struct Candidate {
    features: Vec<f32>,
    predictions: Vec<f32>,
    errors: Vec<f32>,
    graph_error_count: usize,
    graph_exact: bool,
    adjacency: Vec<f32>,
    nodes: usize,
    graph_index: usize,
    step: usize,
    branch: bool,
}

#[derive(Clone, Copy)]
struct CandidateContext<'a> {
    graph: &'a Graph,
    target: &'a [Option<f32>],
    static_features: &'a [f32],
    scale: f32,
    adjacency: &'a [f32],
    graph_index: usize,
    steps: usize,
}

#[derive(Serialize)]
struct SplitMetrics {
    graphs: usize,
    candidate_states: usize,
    final_no_reflection_exact_graphs: usize,
    critic_selected_exact_graphs: usize,
    critic_selected_branch_graphs: usize,
    mean_selected_exact_graphs: usize,
    oracle_temporal_selection_exact_graphs: usize,
    final_mean_bad_nodes: f64,
    critic_mean_bad_nodes: f64,
    mean_selected_bad_nodes: f64,
    oracle_mean_bad_nodes: f64,
    error_brier: f64,
    error_auroc: f64,
    selected_mean_step: f64,
    selected_backtrack_rate: f64,
    selected_branch_rate: f64,
}

#[derive(Serialize)]
struct Report {
    candidate: &'static str,
    producer: &'static str,
    noesis_checkpoint_sha256: String,
    dataset_manifest_sha256: String,
    archive_sha256: String,
    train_split_sha256: String,
    validation_split_sha256: String,
    test_split_sha256: String,
    seed: u64,
    branch_seed: u64,
    exact_command: String,
    critic_checkpoint_sha256: String,
    error_label_rule: &'static str,
    branch_perturbation_amplitude: f32,
    branch_count_per_graph: usize,
    branch_rollout_transition_steps_per_graph: usize,
    parameters: usize,
    train_graphs: usize,
    candidate_trajectory_steps: usize,
    overfit: OverfitReport,
    epochs: usize,
    training_seconds: f64,
    critic_parameter_update_l2: f64,
    train_bce_first_last: [f64; 2],
    test: SplitMetrics,
    validation: SplitMetrics,
    cpu_rss_peak_kib: Option<u64>,
    compute_control: &'static str,
    limitations: Vec<&'static str>,
}

#[derive(Serialize)]
struct OverfitReport {
    graphs: usize,
    candidate_states: usize,
    epochs: usize,
    bce_first: f64,
    bce_last: f64,
    initial_gradient_l2: f64,
    positive_labels: usize,
    negative_labels: usize,
    parameter_update_l2: f64,
    probability_standard_deviation: f64,
}

fn main() -> Result<()> {
    let args = Args::parse();
    if args.train_graphs < 2 || args.train_graphs > 1000 || args.epochs == 0 || args.epochs > 500 {
        bail!("train_graphs must be in 2..=1000 and epochs in 1..=500")
    }
    if args.overfit_graphs == 0
        || args.overfit_graphs > args.train_graphs
        || args.overfit_epochs == 0
    {
        bail!("overfit graph/epoch settings are invalid")
    }
    let producer_hash = hash_file(&args.noesis_checkpoint)?;
    let (manifest, manifest_hash) = read_manifest(&args.dataset)?;
    let (train, train_hash) = read_split(&args.dataset, "train", &manifest, args.train_graphs)?;
    let (validation, val_hash) = read_split(&args.dataset, "val", &manifest, usize::MAX)?;
    let (test, test_hash) = read_split(&args.dataset, "test", &manifest, usize::MAX)?;
    for graph in train.iter().chain(&validation).chain(&test) {
        if graph.nodes != 16 && graph.nodes != 64 {
            bail!("expected CLRS 16-node train/validation or 64-node held-out graphs")
        }
        if !same_distances(&exact_solver(graph), &graph.distances) {
            bail!("edge-derived exact solver disagrees with official labels")
        }
    }

    let device = Device::flex();
    device.seed(args.seed);
    let producer = NoesisProducer::new(&device)
        .try_load_file(&args.noesis_checkpoint)
        .context("loading the trained recurrent Noesis producer checkpoint")?
        .valid();
    let max_steps = MAX_STEPS.min(train.first().map_or(MAX_STEPS, |g| g.nodes));
    let train_candidates =
        make_candidates(&producer, &train, max_steps, &device, args.branch_seed)?;
    let validation_candidates =
        make_candidates(&producer, &validation, max_steps, &device, args.branch_seed)?;
    let test_candidates = make_candidates(&producer, &test, max_steps, &device, args.branch_seed)?;

    // Verify critic capacity on a deliberately tiny subset before generalization.
    let overfit_candidates = train_candidates
        .iter()
        .filter(|candidate| candidate.graph_index < args.overfit_graphs)
        .cloned()
        .collect::<Vec<_>>();
    let overfit_device = device.clone().autodiff();
    let mut overfit_model = TrajectoryCritic::new(&overfit_device);
    let overfit_parameters_before = parameter_values(&overfit_model);
    let overfit_loss_fn = BinaryCrossEntropyLossConfig::new()
        .with_logits(true)
        .init(&overfit_device);
    let overfit_bce_first = mean_bce(
        &overfit_model,
        &overfit_candidates,
        &overfit_loss_fn,
        &overfit_device,
    );
    let overfit_gradient_l2 = first_gradient_l2(
        &overfit_model,
        &overfit_candidates[0],
        &overfit_loss_fn,
        &overfit_device,
    );
    let mut overfit_optim = AdamConfig::new().init();
    for _ in 0..args.overfit_epochs {
        overfit_model = train_epoch(
            overfit_model,
            &overfit_candidates,
            &overfit_loss_fn,
            &overfit_device,
            &mut overfit_optim,
            args.learning_rate,
        );
    }
    let overfit_bce_last = mean_bce(
        &overfit_model,
        &overfit_candidates,
        &overfit_loss_fn,
        &overfit_device,
    );
    let overfit_update = parameter_update_l2(
        &overfit_parameters_before,
        &parameter_values(&overfit_model),
    );
    let overfit_probabilities =
        candidate_probabilities(&overfit_model, &overfit_candidates, &overfit_device);
    let overfit_report = OverfitReport {
        graphs: args.overfit_graphs,
        candidate_states: overfit_candidates.len(),
        epochs: args.overfit_epochs,
        bce_first: overfit_bce_first,
        bce_last: overfit_bce_last,
        initial_gradient_l2: overfit_gradient_l2,
        positive_labels: overfit_candidates
            .iter()
            .flat_map(|candidate| candidate.errors.iter())
            .filter(|&&label| label > 0.5)
            .count(),
        negative_labels: overfit_candidates
            .iter()
            .flat_map(|candidate| candidate.errors.iter())
            .filter(|&&label| label <= 0.5)
            .count(),
        parameter_update_l2: overfit_update,
        probability_standard_deviation: standard_deviation(&overfit_probabilities),
    };

    let train_device = device.clone().autodiff();
    let mut critic = TrajectoryCritic::new(&train_device);
    let params_before = parameter_values(&critic);
    let loss_fn = BinaryCrossEntropyLossConfig::new()
        .with_logits(true)
        .init(&train_device);
    let train_bce_first = mean_bce(&critic, &train_candidates, &loss_fn, &train_device);
    let mut optimizer = AdamConfig::new().init();
    let started = Instant::now();
    for _ in 0..args.epochs {
        critic = train_epoch(
            critic,
            &train_candidates,
            &loss_fn,
            &train_device,
            &mut optimizer,
            args.learning_rate,
        );
    }
    let training_seconds = started.elapsed().as_secs_f64();
    let train_bce_last = mean_bce(&critic, &train_candidates, &loss_fn, &train_device);
    let update_l2 = parameter_update_l2(&params_before, &parameter_values(&critic));
    let critic = critic.valid();
    if args.output.exists() {
        bail!("refusing to overwrite an existing reflection checkpoint")
    }
    if let Some(parent) = args.output.parent() {
        fs::create_dir_all(parent)?;
    }
    let temp = args
        .output
        .with_extension(format!("tmp-{}.bpk", std::process::id()));
    critic.clone().save_file(&temp)?;
    fs::hard_link(&temp, &args.output).context("publishing immutable trajectory critic")?;
    fs::remove_file(temp)?;
    let critic_hash = hash_file(&args.output)?;

    let validation_metrics = evaluate(&critic, &validation_candidates, &device)?;
    let test_metrics = evaluate(&critic, &test_candidates, &device)?;
    let report = Report {
        candidate: "jev_noesis_trajectory_reflection_v1",
        producer: "recurrent_graph_state_noesis_v0 loaded from immutable checkpoint",
        noesis_checkpoint_sha256: producer_hash,
        dataset_manifest_sha256: manifest_hash,
        archive_sha256: manifest.archive_sha256,
        train_split_sha256: train_hash,
        validation_split_sha256: val_hash,
        test_split_sha256: test_hash,
        seed: args.seed,
        branch_seed: args.branch_seed,
        exact_command: std::env::args().collect::<Vec<_>>().join(" "),
        critic_checkpoint_sha256: critic_hash,
        error_label_rule: "A reachable node is erroneous when its absolute Noesis prediction differs from exact Bellman-Ford distance by more than max(0.05, 5% of absolute target); all unreachable nodes are marked erroneous because this regression-only producer has no reachability output.",
        branch_perturbation_amplitude: 0.15,
        branch_count_per_graph: 2,
        branch_rollout_transition_steps_per_graph: 2 * (max_steps - (max_steps / 2).max(1)),
        parameters: critic.num_params(),
        train_graphs: train.len(),
        candidate_trajectory_steps: max_steps,
        overfit: overfit_report,
        epochs: args.epochs,
        training_seconds,
        critic_parameter_update_l2: update_l2,
        train_bce_first_last: [train_bce_first, train_bce_last],
        test: test_metrics,
        validation: validation_metrics,
        cpu_rss_peak_kib: peak_rss_kib(),
        compute_control: "Fixed-final, nearest-to-mean, and critic arms share the same precomputed Noesis trajectory plus two bounded latent branches and score the same candidate set. Fixed-final returns the final unbranched Noesis state; critic selects the candidate with minimum summed predicted node-error probability; exact oracle uses hidden labels only as an upper bound.",
        limitations: vec![
            "Temporal proposals are authentic recurrent Noesis outputs; they are not synthetic corruption of the answer.",
            "Uncertainty is proxied by recurrent output change and critic error probability; it is not calibrated epistemic uncertainty.",
            "Backtracking selects among stored Noesis proposals, including bounded perturb-and-rollout branches.",
            "This experiment does not yet include independently generated diverse strategies or non-shortest-path tasks.",
            "Test labels are used only for evaluation and oracle upper bound; no threshold or epoch is chosen from the held-out test.",
            "An exact solver is used only to generate verifier labels and baselines; it is never passed into producer or critic features.",
        ],
    };
    let serialized = serde_json::to_string_pretty(&report)?;
    fs::write(&args.report, &serialized)?;
    println!("{serialized}");
    Ok(())
}

fn make_candidates(
    producer: &NoesisProducer,
    graphs: &[Graph],
    steps: usize,
    device: &Device,
    branch_seed: u64,
) -> Result<Vec<Candidate>> {
    let mut candidates = Vec::new();
    for (graph_index, graph) in graphs.iter().enumerate() {
        let scale = graph_scale(graph);
        let target = exact_solver(graph);
        let context = graph_tensors(graph, device);
        let mut state = Tensor::zeros([graph.nodes, HIDDEN], device);
        let mut previous = vec![0.0; graph.nodes];
        let static_features = static_node_features(graph, scale);
        let steps = steps.min(MAX_STEPS);
        let candidate_context = CandidateContext {
            graph,
            target: &target,
            static_features: &static_features,
            scale,
            adjacency: &context.adjacency,
            graph_index,
            steps,
        };
        let fork_after = (steps / 2).max(1);
        let mut fork_state = None;
        let mut fork_prediction = Vec::new();
        for step in 0..steps {
            state = producer.step(state, &context);
            let prediction = producer
                .readout
                .forward(state.clone())
                .into_data()
                .try_to_vec::<f32>()?;
            if prediction.len() != graph.nodes {
                bail!("Noesis producer returned invalid node output shape")
            }
            candidates.push(build_candidate(
                &candidate_context,
                &prediction,
                &previous,
                step,
                false,
            ));
            previous = prediction.clone();
            if step + 1 == fork_after {
                fork_state = Some(state.clone());
                fork_prediction = prediction;
            }
        }

        // Two deterministic, bounded alternatives branch from the same uncertain
        // recurrent state and then use the unchanged Noesis transition model.
        if let Some(base_state) = fork_state {
            let noise = latent_perturbation(graph.nodes, graph_index, branch_seed, device);
            for sign in [-1.0_f32, 1.0] {
                let mut branch_state = base_state.clone() + noise.clone().mul_scalar(sign * 0.15);
                let mut branch_previous = fork_prediction.clone();
                for step in fork_after..steps {
                    branch_state = producer.step(branch_state, &context);
                    let prediction = producer
                        .readout
                        .forward(branch_state.clone())
                        .into_data()
                        .try_to_vec::<f32>()?;
                    candidates.push(build_candidate(
                        &candidate_context,
                        &prediction,
                        &branch_previous,
                        step,
                        true,
                    ));
                    branch_previous = prediction;
                }
            }
        }
    }
    Ok(candidates)
}

fn build_candidate(
    context: &CandidateContext<'_>,
    prediction: &[f32],
    previous: &[f32],
    step: usize,
    branch: bool,
) -> Candidate {
    let CandidateContext {
        graph,
        target,
        static_features,
        scale,
        adjacency,
        graph_index,
        steps,
    } = *context;
    let deltas = prediction
        .iter()
        .zip(previous)
        .map(|(value, old)| (value - old).abs())
        .collect::<Vec<_>>();
    let mean_delta = deltas.iter().sum::<f32>() / graph.nodes as f32;
    let max_delta = deltas.iter().copied().fold(0.0, f32::max);
    let mut features = Vec::with_capacity(graph.nodes * FEATURE_WIDTH);
    let mut errors = Vec::with_capacity(graph.nodes);
    let mut graph_error_count = 0;
    for node in 0..graph.nodes {
        let bad = match target[node] {
            Some(expected) => {
                (prediction[node] - expected).abs() > 0.05_f32.max(expected.abs() * 0.05)
            }
            None => true,
        };
        graph_error_count += bad as usize;
        errors.push(bad as u8 as f32);
        features.extend_from_slice(&[
            static_features[node * 5],
            static_features[node * 5 + 1],
            static_features[node * 5 + 2],
            static_features[node * 5 + 3],
            static_features[node * 5 + 4],
            prediction[node] / scale,
            deltas[node] / scale,
            step as f32 / steps.max(1) as f32,
            mean_delta / scale,
            max_delta / scale,
        ]);
    }
    Candidate {
        features,
        predictions: prediction.to_vec(),
        errors,
        graph_error_count,
        graph_exact: graph_error_count == 0,
        adjacency: adjacency.to_vec(),
        nodes: graph.nodes,
        graph_index,
        step,
        branch,
    }
}

fn latent_perturbation(nodes: usize, graph_index: usize, seed: u64, device: &Device) -> Tensor<2> {
    let mut noise = Vec::with_capacity(nodes * HIDDEN);
    for node in 0..nodes {
        for dimension in 0..HIDDEN {
            let key =
                seed ^ ((graph_index as u64) << 40) ^ ((node as u64) << 16) ^ dimension as u64;
            let mixed = splitmix64(key);
            let unit = (mixed >> 40) as f32 / ((1_u32 << 24) - 1) as f32;
            noise.push(unit * 2.0 - 1.0);
        }
    }
    Tensor::from_data(TensorData::new(noise, [nodes, HIDDEN]), device)
}

fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(0x9e3779b97f4a7c15);
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d049bb133111eb);
    value ^ (value >> 31)
}

fn train_epoch(
    mut model: TrajectoryCritic,
    candidates: &[Candidate],
    loss_fn: &burn::nn::loss::BinaryCrossEntropyLoss,
    device: &Device,
    optimizer: &mut burn::optim::ModuleOptimizer,
    learning_rate: f64,
) -> TrajectoryCritic {
    for candidate in candidates {
        let (features, adjacency, labels) = candidate_tensors(candidate, device);
        let logits = model.forward(features, &adjacency);
        let loss = loss_fn
            .forward(logits, labels.cast(burn::tensor::IntDType::I32))
            .mean();
        let gradients = burn::optim::GradientsParams::from_grads(loss.backward(), &model);
        model = optimizer.step(learning_rate, model, gradients);
    }
    model
}

fn first_gradient_l2(
    model: &TrajectoryCritic,
    candidate: &Candidate,
    loss_fn: &burn::nn::loss::BinaryCrossEntropyLoss,
    device: &Device,
) -> f64 {
    let (features, adjacency, labels) = candidate_tensors(candidate, device);
    let loss = loss_fn
        .forward(
            model.forward(features, &adjacency),
            labels.cast(burn::tensor::IntDType::I32),
        )
        .mean();
    let gradients = loss.backward();
    struct GradientNorm<'a> {
        gradients: &'a burn::tensor::Gradients,
        squared: f64,
    }
    impl ModuleVisitor for GradientNorm<'_> {
        fn visit_float<const D: usize>(&mut self, parameter: &Param<Tensor<D>>) {
            if let Some(gradient) = parameter.val().grad(self.gradients) {
                if let Ok(values) = gradient.into_data().try_to_vec::<f32>() {
                    self.squared += values
                        .iter()
                        .map(|value| (*value as f64).powi(2))
                        .sum::<f64>();
                }
            }
        }
    }
    let mut norm = GradientNorm {
        gradients: &gradients,
        squared: 0.0,
    };
    model.visit(&mut norm);
    norm.squared.sqrt()
}

fn mean_bce(
    model: &TrajectoryCritic,
    candidates: &[Candidate],
    loss_fn: &burn::nn::loss::BinaryCrossEntropyLoss,
    device: &Device,
) -> f64 {
    let mut total = 0.0;
    let mut count = 0;
    for candidate in candidates {
        let (features, adjacency, labels) = candidate_tensors(candidate, device);
        let loss = loss_fn
            .forward(
                model.forward(features, &adjacency),
                labels.cast(burn::tensor::IntDType::I32),
            )
            .mean()
            .into_data()
            .try_to_vec::<f32>()
            .expect("BCE scalar extraction")[0] as f64;
        total += loss;
        count += 1;
    }
    total / count.max(1) as f64
}

fn candidate_probabilities(
    model: &TrajectoryCritic,
    candidates: &[Candidate],
    device: &Device,
) -> Vec<f64> {
    candidates
        .iter()
        .flat_map(|candidate| {
            let (features, adjacency, _) = candidate_tensors(candidate, device);
            activation::sigmoid(model.forward(features, &adjacency))
                .into_data()
                .try_to_vec::<f32>()
                .expect("critic probabilities")
                .into_iter()
                .map(|value| value as f64)
                .collect::<Vec<_>>()
        })
        .collect()
}

fn evaluate(
    model: &TrajectoryCritic,
    candidates: &[Candidate],
    device: &Device,
) -> Result<SplitMetrics> {
    let mut by_graph = std::collections::BTreeMap::<usize, Vec<(&Candidate, f64)>>::new();
    let mut scores = Vec::new();
    let mut labels = Vec::new();
    for candidate in candidates {
        let (features, adjacency, _) = candidate_tensors(candidate, device);
        let probs = activation::sigmoid(model.forward(features, &adjacency))
            .into_data()
            .try_to_vec::<f32>()?;
        let aggregate_score = probs.iter().map(|p| *p as f64).sum::<f64>();
        by_graph
            .entry(candidate.graph_index)
            .or_default()
            .push((candidate, aggregate_score));
        for (p, label) in probs.iter().zip(&candidate.errors) {
            scores.push(*p as f64);
            labels.push(*label);
        }
    }
    let mut final_exact = 0;
    let mut reflected_exact = 0;
    let mut branch_exact = 0;
    let mut mean_exact = 0;
    let mut oracle_exact = 0;
    let mut final_bad = 0usize;
    let mut reflected_bad = 0usize;
    let mut mean_bad = 0usize;
    let mut oracle_bad = 0usize;
    let mut selected_steps = Vec::new();
    let mut backtracks = 0;
    let mut branch_selected = 0;
    for (_graph, options) in by_graph {
        let final_state = options
            .iter()
            .filter(|(candidate, _)| !candidate.branch)
            .max_by_key(|(candidate, _)| candidate.step)
            .unwrap();
        let critic_state = options.iter().min_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
        let oracle_state = options
            .iter()
            .min_by_key(|(candidate, _)| candidate.graph_error_count)
            .unwrap();
        let mean_nodes = final_state.0.nodes;
        let mut mean_prediction = vec![0.0_f64; mean_nodes];
        let unbranched = options
            .iter()
            .filter(|(candidate, _)| !candidate.branch)
            .collect::<Vec<_>>();
        for (candidate, _) in &unbranched {
            for (sum, prediction) in mean_prediction.iter_mut().zip(&candidate.predictions) {
                *sum += *prediction as f64 / unbranched.len() as f64;
            }
        }
        let mean_state = unbranched
            .iter()
            .min_by(|(a, _), (b, _)| {
                mean_distance(&a.predictions, &mean_prediction)
                    .total_cmp(&mean_distance(&b.predictions, &mean_prediction))
            })
            .unwrap();
        final_exact += final_state.0.graph_exact as usize;
        reflected_exact += critic_state.0.graph_exact as usize;
        branch_exact += (critic_state.0.branch && critic_state.0.graph_exact) as usize;
        mean_exact += mean_state.0.graph_exact as usize;
        oracle_exact += oracle_state.0.graph_exact as usize;
        final_bad += final_state.0.graph_error_count;
        reflected_bad += critic_state.0.graph_error_count;
        mean_bad += mean_state.0.graph_error_count;
        oracle_bad += oracle_state.0.graph_error_count;
        selected_steps.push(critic_state.0.step as f64);
        backtracks += (critic_state.0.step < final_state.0.step) as usize;
        branch_selected += critic_state.0.branch as usize;
    }
    let error_brier = scores
        .iter()
        .zip(&labels)
        .map(|(p, y)| (*p - *y as u8 as f64).powi(2))
        .sum::<f64>()
        / scores.len().max(1) as f64;
    Ok(SplitMetrics {
        graphs: by_graph_len(candidates),
        candidate_states: candidates.len(),
        final_no_reflection_exact_graphs: final_exact,
        critic_selected_exact_graphs: reflected_exact,
        critic_selected_branch_graphs: branch_exact,
        mean_selected_exact_graphs: mean_exact,
        oracle_temporal_selection_exact_graphs: oracle_exact,
        final_mean_bad_nodes: final_bad as f64 / by_graph_len(candidates).max(1) as f64,
        critic_mean_bad_nodes: reflected_bad as f64 / by_graph_len(candidates).max(1) as f64,
        mean_selected_bad_nodes: mean_bad as f64 / by_graph_len(candidates).max(1) as f64,
        oracle_mean_bad_nodes: oracle_bad as f64 / by_graph_len(candidates).max(1) as f64,
        error_brier,
        error_auroc: auroc(&scores, &labels),
        selected_mean_step: selected_steps.iter().sum::<f64>() / selected_steps.len().max(1) as f64,
        selected_backtrack_rate: backtracks as f64 / selected_steps.len().max(1) as f64,
        selected_branch_rate: branch_selected as f64 / selected_steps.len().max(1) as f64,
    })
}

fn mean_distance(prediction: &[f32], mean: &[f64]) -> f64 {
    prediction
        .iter()
        .zip(mean)
        .map(|(value, average)| (*value as f64 - average).powi(2))
        .sum::<f64>()
        / prediction.len().max(1) as f64
}

fn by_graph_len(candidates: &[Candidate]) -> usize {
    candidates
        .iter()
        .map(|candidate| candidate.graph_index)
        .collect::<std::collections::BTreeSet<_>>()
        .len()
}

fn candidate_tensors(candidate: &Candidate, device: &Device) -> (Tensor<2>, Tensor<2>, Tensor<2>) {
    (
        tensor2(
            candidate.features.clone(),
            [candidate.nodes, FEATURE_WIDTH],
            device,
        ),
        tensor2(
            candidate.adjacency.clone(),
            [candidate.nodes, candidate.nodes],
            device,
        ),
        tensor2(candidate.errors.clone(), [candidate.nodes, 1], device),
    )
}

fn graph_tensors(graph: &Graph, device: &Device) -> GraphTensor {
    let n = graph.nodes;
    let e = graph.edges.len();
    let mut source = vec![0.0; e * n];
    let mut target = vec![0.0; n * e];
    let mut weights = vec![0.0; e];
    let mut adjacency = vec![0.0; n * n];
    let mut incoming = vec![0usize; n];
    for (index, edge) in graph.edges.iter().enumerate() {
        source[index * n + edge.from] = 1.0;
        target[edge.to * e + index] = 1.0;
        weights[index] = edge.weight;
        adjacency[edge.to * n + edge.from] = 1.0;
        incoming[edge.to] += 1;
    }
    for node in 0..n {
        if incoming[node] > 0 {
            for from in 0..n {
                adjacency[node * n + from] /= incoming[node] as f32;
            }
        }
    }
    let mut source_task = vec![0.0; n * 2];
    source_task[graph.source * 2] = 1.0;
    for node in 0..n {
        source_task[node * 2 + 1] = 0.0;
    }
    GraphTensor {
        source_incidence: tensor2(source, [e, n], device),
        target_incidence: tensor2(target, [n, e], device),
        edge_weights: tensor2(weights, [e, 1], device),
        source_task: tensor2(source_task, [n, 2], device),
        adjacency,
    }
}

fn static_node_features(graph: &Graph, scale: f32) -> Vec<f32> {
    let n = graph.nodes;
    let mut incoming = vec![0.0_f32; n];
    let mut outgoing = vec![0.0_f32; n];
    let mut weight_sum = vec![0.0_f32; n];
    let mut weight_min = vec![f32::INFINITY; n];
    for edge in &graph.edges {
        incoming[edge.to] += 1.0;
        outgoing[edge.from] += 1.0;
        weight_sum[edge.to] += edge.weight;
        weight_min[edge.to] = weight_min[edge.to].min(edge.weight);
    }
    let mut features = Vec::with_capacity(n * 5);
    for node in 0..n {
        features.extend_from_slice(&[
            (node == graph.source) as u8 as f32,
            incoming[node] / n as f32,
            outgoing[node] / n as f32,
            if incoming[node] == 0.0 {
                0.0
            } else {
                weight_sum[node] / incoming[node] / scale
            },
            if incoming[node] == 0.0 || !weight_min[node].is_finite() {
                0.0
            } else {
                weight_min[node] / scale
            },
        ]);
    }
    features
}

fn exact_solver(graph: &Graph) -> Vec<Option<f32>> {
    let mut distance = vec![None; graph.nodes];
    distance[graph.source] = Some(0.0);
    for _ in 0..graph.nodes {
        let mut changed = false;
        for edge in &graph.edges {
            if let Some(source) = distance[edge.from] {
                let candidate = source + edge.weight;
                if distance[edge.to].is_none_or(|old| candidate < old) {
                    distance[edge.to] = Some(candidate);
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    distance
}

fn same_distances(left: &[Option<f32>], right: &[Option<f32>]) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right)
            .all(|(left, right)| match (left, right) {
                (None, None) => true,
                (Some(left), Some(right)) => (left - right).abs() <= 1.0e-4,
                _ => false,
            })
}

fn graph_scale(graph: &Graph) -> f32 {
    (graph
        .edges
        .iter()
        .map(|edge| edge.weight)
        .fold(0.0, f32::max)
        * graph.nodes as f32)
        .max(1.0)
}

fn read_manifest(dir: &Path) -> Result<(Manifest, String)> {
    let bytes = fs::read(dir.join("manifest.json"))?;
    if bytes.len() > 16_384 {
        bail!("manifest exceeds size bound")
    }
    let manifest: Manifest = serde_json::from_slice(&bytes)?;
    if manifest.dataset != "CLRS-30 DAG shortest paths" || manifest.version != "1.0.0" {
        bail!("unexpected CLRS dataset identity")
    }
    Ok((manifest, hex(&Sha256::digest(bytes))))
}

fn read_split(
    dir: &Path,
    name: &str,
    manifest: &Manifest,
    limit: usize,
) -> Result<(Vec<Graph>, String)> {
    let path = dir.join(format!("{name}.jsonl"));
    let metadata = fs::metadata(&path)?;
    if metadata.len() > MAX_SPLIT_BYTES {
        bail!("split exceeds size bound")
    }
    let digest = hash_file(&path)?;
    let expected = manifest.splits.get(name).context("manifest misses split")?;
    if expected.sha256 != digest {
        bail!("split checksum mismatch")
    }
    let count = limit.min(expected.graphs);
    let mut graphs = Vec::with_capacity(count);
    for line in BufReader::new(File::open(path)?).lines() {
        if graphs.len() == count {
            break;
        }
        let line = line?;
        if line.len() > MAX_ROW_BYTES {
            bail!("graph row exceeds size bound")
        }
        let graph: Graph = serde_json::from_str(&line)?;
        if graph.nodes < 2
            || graph.nodes > MAX_NODES
            || graph.source >= graph.nodes
            || graph.distances.len() != graph.nodes
        {
            bail!("invalid graph dimensions")
        }
        if graph.edges.iter().any(|e| {
            e.from >= graph.nodes || e.to >= graph.nodes || !e.weight.is_finite() || e.weight < 0.0
        }) {
            bail!("invalid graph edge")
        }
        graphs.push(graph);
    }
    if graphs.len() != count {
        bail!("split graph count mismatch")
    }
    Ok((graphs, digest))
}

fn tensor2(values: Vec<f32>, shape: [usize; 2], device: &Device) -> Tensor<2> {
    Tensor::from_data(TensorData::new(values, shape), device)
}

fn auroc(scores: &[f64], labels: &[f32]) -> f64 {
    let positives = labels.iter().filter(|&&y| y > 0.5).count();
    let negatives = labels.len().saturating_sub(positives);
    if positives == 0 || negatives == 0 {
        return f64::NAN;
    }
    let mut ranked = scores
        .iter()
        .copied()
        .zip(labels.iter().map(|&y| y > 0.5))
        .collect::<Vec<_>>();
    ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut sum = 0.0;
    let mut start = 0;
    while start < ranked.len() {
        let mut end = start + 1;
        while end < ranked.len() && ranked[end].0 == ranked[start].0 {
            end += 1;
        }
        let rank = (start as f64 + 1.0 + end as f64) / 2.0;
        sum += ranked[start..end].iter().filter(|(_, y)| *y).count() as f64 * rank;
        start = end;
    }
    (sum - (positives * (positives + 1) / 2) as f64) / (positives * negatives) as f64
}

fn standard_deviation(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    (values
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f64>()
        / values.len() as f64)
        .sqrt()
}

fn parameter_values(model: &TrajectoryCritic) -> Vec<f32> {
    struct Collector(Vec<f32>);
    impl ModuleVisitor for Collector {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            self.0.extend(
                param
                    .val()
                    .into_data()
                    .try_to_vec::<f32>()
                    .expect("parameter extraction"),
            );
        }
    }
    let mut collector = Collector(Vec::new());
    model.visit(&mut collector);
    collector.0
}

fn parameter_update_l2(before: &[f32], after: &[f32]) -> f64 {
    before
        .iter()
        .zip(after)
        .map(|(a, b)| ((*a as f64) - (*b as f64)).powi(2))
        .sum::<f64>()
        .sqrt()
}

fn peak_rss_kib() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        fs::read_to_string("/proc/self/status")
            .ok()?
            .lines()
            .find_map(|line| {
                line.strip_prefix("VmHWM:")?
                    .split_whitespace()
                    .next()?
                    .parse()
                    .ok()
            })
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

fn hash_file(path: &Path) -> Result<String> {
    let bytes = fs::read(path)?;
    if bytes.len() as u64 > MAX_SPLIT_BYTES {
        bail!("file exceeds hash size bound")
    }
    Ok(hex(&Sha256::digest(bytes)))
}

fn hex(digest: &[u8]) -> String {
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}
