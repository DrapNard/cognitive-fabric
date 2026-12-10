//! Isolated native recurrent GNN experiment on the official CLRS-30 BFS task.
//!
//! Inputs are only the official source marker and adjacency matrix. Official
//! predecessor/reachability outputs are supervised targets; queue BFS is an
//! independent exact baseline. This is a task benchmark, not a general
//! reasoning claim or a production CGF runtime component.

use anyhow::{bail, Context, Result};
use burn::{
    module::{Module, ModuleVisitor, Param},
    nn::{Linear, LinearConfig},
    optim::{AdamConfig, GradientsParams},
    tensor::{activation, Device, Tensor, TensorData},
};
use clap::{Parser, ValueEnum};
use cogfabric_jev_lab::jev_model::JevCore;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, VecDeque},
    fs::{self, File},
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
    time::Instant,
};

const HIDDEN: usize = 32;
const TRAIN_NODES: usize = 16;
const TEST_NODES: usize = 64;
const MAX_STEPS: usize = 64;
const MAX_LINE_BYTES: usize = 2_000_000;
const MAX_FILE_BYTES: u64 = 512 * 1024 * 1024;
const MAX_GRAPHS: usize = 1_000;
const MAX_EPOCHS: usize = 100;
const EXPECTED_ARCHIVE_SHA256: &str =
    "7743b2f14459c34eb25f1eb6a70047924634bfd00f2ddf5872456b75f73c93b3";

#[derive(Parser, Debug)]
#[command(about = "Train/evaluate a recurrent Noesis candidate on official CLRS-30 BFS")]
struct Args {
    #[arg(long)]
    dataset: PathBuf,
    #[arg(long)]
    checkpoint: PathBuf,
    #[arg(long, default_value_t = 256)]
    graphs: usize,
    #[arg(long, default_value_t = 4)]
    epochs: usize,
    #[arg(long, default_value_t = 0.001)]
    learning_rate: f64,
    #[arg(long, default_value_t = 13)]
    seed: u64,
    /// Train/select using validation only; do not load or score test labels.
    #[arg(long)]
    validation_only: bool,
    /// Train final outputs, BFS-layer intermediate states, or a depth curriculum.
    #[arg(long, value_enum, default_value_t = Supervision::Intermediate)]
    supervision: Supervision,
    /// Parent scoring mechanism to compare on the identical data and budget.
    #[arg(long, value_enum, default_value_t = PointerKind::Concat)]
    pointer: PointerKind,
}

#[derive(Clone, Copy, Debug, ValueEnum, Serialize)]
#[serde(rename_all = "snake_case")]
enum Supervision {
    Final,
    Intermediate,
    Curriculum,
    Reinforce,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, ValueEnum, Serialize)]
#[serde(rename_all = "snake_case")]
enum PointerKind {
    /// Linear scorer over concatenated parent and child states.
    #[default]
    Concat,
    /// Separately learned query/key projections with scaled dot-product score.
    QueryKey,
    /// Full bilinear form over the outer product of parent and child states.
    Bilinear,
}

#[derive(Module, Debug)]
struct ConcatPointer {
    score: Linear,
}

#[derive(Module, Debug)]
struct QueryKeyPointer {
    query: Linear,
    key: Linear,
}

#[derive(Module, Debug)]
struct BilinearPointer {
    score: Linear,
}

#[derive(Module, Debug)]
enum PointerScorer {
    Concat(ConcatPointer),
    QueryKey(QueryKeyPointer),
    Bilinear(BilinearPointer),
}

impl PointerScorer {
    fn new(kind: PointerKind, device: &Device) -> Self {
        match kind {
            PointerKind::Concat => Self::Concat(ConcatPointer {
                score: LinearConfig::new(HIDDEN * 2, 1).init(device),
            }),
            PointerKind::QueryKey => Self::QueryKey(QueryKeyPointer {
                query: LinearConfig::new(HIDDEN, HIDDEN).init(device),
                key: LinearConfig::new(HIDDEN, HIDDEN).init(device),
            }),
            PointerKind::Bilinear => Self::Bilinear(BilinearPointer {
                score: LinearConfig::new(HIDDEN * HIDDEN, 1).init(device),
            }),
        }
    }

    fn score(&self, parent: Tensor<2>, child: Tensor<2>) -> Tensor<2> {
        let pair_count = parent.shape()[0];
        match self {
            Self::Concat(scorer) => scorer.score.forward(Tensor::cat(vec![parent, child], 1)),
            Self::QueryKey(scorer) => {
                (scorer.query.forward(parent) * scorer.key.forward(child)).sum_dim(1)
                    / (HIDDEN as f32).sqrt()
            }
            Self::Bilinear(scorer) => scorer.score.forward(
                (parent.unsqueeze_dim::<3>(2) * child.unsqueeze_dim::<3>(1))
                    .reshape([pair_count, HIDDEN * HIDDEN]),
            ),
        }
    }
}

#[derive(Module, Debug)]
struct NoesisBfs {
    message: Linear,
    core: JevCore,
    pointer: PointerScorer,
    reachability: Linear,
}

impl NoesisBfs {
    fn new(device: &Device, pointer: PointerKind) -> Self {
        Self {
            message: LinearConfig::new(HIDDEN, HIDDEN).init(device),
            core: JevCore::new(HIDDEN + 1, HIDDEN, HIDDEN, device).expect("valid Jev core widths"),
            pointer: PointerScorer::new(pointer, device),
            reachability: LinearConfig::new(HIDDEN, 1).init(device),
        }
    }

    fn step(&self, state: Tensor<2>, graph: &GraphTensors) -> Tensor<2> {
        let edge_sources = graph.source_incidence.clone().matmul(state.clone());
        let messages = self.message.forward(edge_sources).tanh();
        let incoming = graph.target_incidence.clone().matmul(messages) / graph.degree.clone();
        let observation = Tensor::cat(vec![incoming, graph.source_marker.clone()], 1);
        let peer_message = Tensor::zeros([state.shape()[0], HIDDEN], &state.device());
        // This isolated BFS task has no peer model. Peer messages are zero;
        // communication is evaluated separately in the cooperation study.
        self.core
            .step(observation, state, peer_message)
            .expect("validated BFS core shapes")
    }

    fn outputs(&self, state: Tensor<2>, graph: &GraphTensors) -> (Tensor<2>, Tensor<2>) {
        let parent_states = graph.parent_pairs.clone().matmul(state.clone());
        let child_states = graph.child_pairs.clone().matmul(state.clone());
        (
            self.pointer.score(parent_states, child_states),
            self.reachability.forward(state),
        )
    }

    fn infer(
        &self,
        graph: &Graph,
        device: &Device,
    ) -> (Vec<usize>, Vec<f32>, usize, f64, f64, f64, f64, f64, bool) {
        let context = graph_tensors(graph, device);
        let mut state = Tensor::zeros([graph.nodes, HIDDEN], device);
        let mut previous: Option<Vec<f32>> = None;
        let mut stable = 0;
        let mut steps = 0;
        let mut pair = Vec::new();
        let mut reach = Vec::new();
        let mut latent_variance = 0.0;
        let mut final_output_delta = 0.0;
        let mut final_state_delta = 0.0;
        let mut pointer_variance = 0.0;
        let mut reach_variance = 0.0;
        let mut previous_state: Option<Vec<f32>> = None;
        for _ in 0..graph.nodes.min(MAX_STEPS) {
            state = self.step(state, &context);
            let state_values = state
                .clone()
                .into_data()
                .try_to_vec::<f32>()
                .unwrap_or_default();
            latent_variance = feature_variance(&state_values, graph.nodes, HIDDEN);
            if let Some(old) = &previous_state {
                final_state_delta = state_values
                    .iter()
                    .zip(old)
                    .map(|(new, old)| (new - old).abs() as f64)
                    .sum::<f64>()
                    / state_values.len() as f64;
            }
            previous_state = Some(state_values);
            let (pair_tensor, reach_tensor) = self.outputs(state.clone(), &context);
            pair = pair_tensor
                .into_data()
                .try_to_vec::<f32>()
                .unwrap_or_default();
            reach = reach_tensor
                .into_data()
                .try_to_vec::<f32>()
                .unwrap_or_default();
            pointer_variance = flat_variance(&pair);
            reach_variance = flat_variance(&reach);
            steps += 1;
            if let Some(old) = &previous {
                let delta = pair
                    .iter()
                    .chain(reach.iter())
                    .zip(old)
                    .map(|(new, old)| (new - old).abs())
                    .fold(0.0_f32, f32::max);
                final_output_delta = delta as f64;
                stable = if delta < 1e-4 { stable + 1 } else { 0 };
                if steps >= 2 && stable >= 2 {
                    break;
                }
            }
            previous = Some(pair.iter().chain(reach.iter()).copied().collect());
        }
        let mut parent = vec![0; graph.nodes];
        for child in 0..graph.nodes {
            if child == graph.source {
                parent[child] = child;
                continue;
            }
            let mut best = None;
            for candidate in 0..graph.nodes {
                if graph.adjacency[candidate * graph.nodes + child] == 0 {
                    continue;
                }
                let score = pair[child * graph.nodes + candidate];
                if best.is_none_or(|(_, old)| score > old) {
                    best = Some((candidate, score));
                }
            }
            parent[child] = best.map_or(child, |(node, _)| node);
        }
        (
            parent,
            reach,
            steps,
            latent_variance,
            pointer_variance,
            reach_variance,
            final_state_delta,
            final_output_delta,
            stable >= 2,
        )
    }
}

struct GraphTensors {
    source_incidence: Tensor<2>,
    target_incidence: Tensor<2>,
    source_marker: Tensor<2>,
    degree: Tensor<2>,
    parent_pairs: Tensor<2>,
    child_pairs: Tensor<2>,
    parent_edge_mask: Tensor<2>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct Graph {
    nodes: usize,
    source: usize,
    adjacency: Vec<u8>,
    predecessor: Vec<usize>,
    reachable: Vec<u8>,
}

#[derive(Deserialize)]
struct Manifest {
    dataset: String,
    version: String,
    upstream_archive_sha256: String,
    splits: BTreeMap<String, SplitDigest>,
}

type VerifiedManifest = (
    String,
    Manifest,
    BTreeMap<String, String>,
    BTreeMap<String, String>,
);

#[derive(Deserialize)]
struct SplitDigest {
    graphs: usize,
    nodes: Vec<usize>,
    export_sha256: String,
    raw_sha256: String,
    raw_bytes: u64,
}

#[derive(Serialize)]
struct Metrics {
    graphs: usize,
    nodes: usize,
    reachable_node_recall: f64,
    reachable_node_count: usize,
    predecessor_accuracy: f64,
    predecessor_node_count: usize,
    reachability_accuracy: f64,
    predecessor_graph_accuracy: f64,
    joint_graph_accuracy: f64,
    mean_recurrent_steps: f64,
    inference_micros: u128,
    exact_bfs_predecessor_label_accuracy: f64,
    exact_bfs_reachability_accuracy: f64,
    exact_bfs_official_parent_graph_agreement: f64,
    exact_bfs_valid_forest_graph_accuracy: f64,
    shortest_parent_accuracy: f64,
    shortest_parent_graph_accuracy: f64,
    mean_latent_feature_variance: f64,
    mean_pointer_output_variance: f64,
    mean_reachability_output_variance: f64,
    /// Logit threshold selected on validation by balanced accuracy.
    reachability_threshold_logit: f32,
    reachability_balanced_accuracy: Option<f64>,
    /// Sigmoid's conventional p>=0.5 decision (`logit >= 0`) before calibration.
    reachability_accuracy_at_logit_zero: f64,
    reachability_balanced_accuracy_at_logit_zero: Option<f64>,
    mean_final_state_delta: f64,
    mean_final_output_delta: f64,
    early_stability_stop_rate: f64,
    invalid_parent_edge_count: usize,
}

#[derive(Serialize)]
struct PhaseProfile {
    elapsed_millis: u128,
    rss_before_kib: Option<u64>,
    rss_after_kib: Option<u64>,
    process_high_water_kib: Option<u64>,
}

#[derive(Serialize)]
struct Report {
    candidate: &'static str,
    scope: &'static str,
    seed: u64,
    train_graphs_per_epoch: usize,
    official_train_graphs: usize,
    epochs: usize,
    supervision: Supervision,
    pointer: PointerKind,
    parameter_count: usize,
    parameter_comparison: &'static str,
    training_millis: u128,
    final_training_loss: f64,
    initial_training_loss: f64,
    optimizer_updates: usize,
    last_gradient_l2: f64,
    first_gradient_l2: f64,
    nonzero_gradient_tensors: usize,
    first_nonzero_gradient_tensors: usize,
    total_wall_millis: u128,
    peak_rss_kib: Option<u64>,
    dataset_preparation_profile: PhaseProfile,
    training_profile: PhaseProfile,
    validation_profile: PhaseProfile,
    held_out_test_profile: Option<PhaseProfile>,
    checkpoint: String,
    checkpoint_sha256: String,
    manifest_sha256: String,
    archive_sha256: String,
    raw_split_sha256: BTreeMap<String, String>,
    exported_split_sha256: BTreeMap<String, String>,
    validation: Metrics,
    training: Metrics,
    untouched_official_test_64_nodes: Option<Metrics>,
    fresh_graph_distribution: Option<Metrics>,
    fresh_graph_distribution_sha256: Option<String>,
    fresh_graph_distribution_description: &'static str,
    exact_baseline: &'static str,
}

fn main() -> Result<()> {
    let total_start = Instant::now();
    let args = Args::parse();
    if args.graphs == 0 || args.graphs > MAX_GRAPHS || args.epochs == 0 || args.epochs > MAX_EPOCHS
    {
        bail!("graphs must be in 1..={MAX_GRAPHS} and epochs in 1..={MAX_EPOCHS}")
    }
    let dataset_before = current_rss_kib();
    let dataset_start = Instant::now();
    let (manifest_hash, manifest, raw_hashes, exported_hashes) =
        verify_manifest(&args.dataset, !args.validation_only)?;
    let train = read_split(&args.dataset.join("train.jsonl"), args.graphs, TRAIN_NODES)?;
    let validation = read_split(&args.dataset.join("val.jsonl"), usize::MAX, TRAIN_NODES)?;
    let test = if args.validation_only {
        Vec::new()
    } else {
        read_split(&args.dataset.join("test.jsonl"), usize::MAX, TEST_NODES)?
    };
    if validation.len() != 32 || (!args.validation_only && test.len() != 32) {
        bail!("official CLRS BFS validation/test split counts changed")
    }
    let fresh_graphs = if args.validation_only {
        Vec::new()
    } else {
        fresh_graph_distribution(args.seed ^ 0x4652_4553_485f_4253)
    };
    let fresh_graph_distribution_sha256 = if args.validation_only {
        None
    } else {
        Some(hex(&Sha256::digest(serde_json::to_vec(&fresh_graphs)?)))
    };
    let dataset_profile = phase_profile(dataset_start, dataset_before);

    let device = Device::flex();
    device.seed(args.seed);
    let training_before = current_rss_kib();
    let training_start = Instant::now();
    let mut model = NoesisBfs::new(&device.clone().autodiff(), args.pointer);
    let mut optimizer = AdamConfig::new().init();
    let initial_training_loss = mean_training_loss(
        &model.clone().valid(),
        &train,
        args.supervision,
        0,
        args.epochs,
        &device,
    );
    let mut last_gradient_l2 = 0.0_f64;
    let mut first_gradient_l2 = 0.0_f64;
    let mut nonzero_gradient_tensors = 0_usize;
    let mut first_nonzero_gradient_tensors = 0_usize;
    let mut optimizer_updates = 0_usize;
    for epoch in 0..args.epochs {
        for graph in &train {
            let loss = training_loss(
                &model,
                graph,
                args.supervision,
                epoch,
                args.epochs,
                &device.clone().autodiff(),
            );
            let gradients = GradientsParams::from_grads(loss.backward(), &model);
            let (gradient_l2, nonzero) = gradient_summary(&model, &gradients);
            if !gradient_l2.is_finite() {
                bail!("non-finite gradient norm during BFS training")
            }
            last_gradient_l2 = gradient_l2;
            nonzero_gradient_tensors = nonzero;
            if optimizer_updates == 0 {
                first_gradient_l2 = gradient_l2;
                first_nonzero_gradient_tensors = nonzero;
            }
            model = optimizer.step(args.learning_rate, model, gradients);
            optimizer_updates += 1;
        }
    }
    let final_training_loss = mean_training_loss(
        &model.clone().valid(),
        &train,
        args.supervision,
        args.epochs - 1,
        args.epochs,
        &device,
    );
    let training_millis = training_start.elapsed().as_millis();
    let training_profile = phase_profile(training_start, training_before);
    let model = model.valid();
    save_checkpoint(&model, &args.checkpoint)?;
    let checkpoint_sha256 = hash_file(&args.checkpoint)?;
    let parameter_count = model.num_params();

    let validation_before = current_rss_kib();
    let validation_start = Instant::now();
    let reachability_threshold = calibrate_reachability_threshold(&model, &validation, &device)?;
    let validation_metrics = evaluate(&model, &validation, &device, reachability_threshold)?;
    let validation_profile = phase_profile(validation_start, validation_before);
    let training_metrics = evaluate(&model, &train, &device, reachability_threshold)?;
    let (test_metrics, test_profile) = if args.validation_only {
        (None, None)
    } else {
        let test_before = current_rss_kib();
        let test_start = Instant::now();
        let metrics = evaluate(&model, &test, &device, reachability_threshold)?;
        let profile = phase_profile(test_start, test_before);
        (Some(metrics), Some(profile))
    };
    let fresh_metrics = if args.validation_only {
        None
    } else {
        Some(evaluate(
            &model,
            &fresh_graphs,
            &device,
            reachability_threshold,
        )?)
    };
    let report = Report {
        candidate: "noesis_recurrent_graph_bfs_v0",
        scope: "Official CLRS-30 BFS predecessor/reachability task; experimental candidate, no broad reasoning claim",
        seed: args.seed,
        train_graphs_per_epoch: train.len(),
        official_train_graphs: manifest.splits["train"].graphs,
        epochs: args.epochs,
        supervision: args.supervision,
        pointer: args.pointer,
        parameter_count,
        parameter_comparison: "9,506 parameters; the shared JevCore has a task-specific pairwise pointer and reachability head; no same-task architecture control is claimed",
        training_millis,
        final_training_loss,
        initial_training_loss,
        optimizer_updates,
        last_gradient_l2,
        first_gradient_l2,
        nonzero_gradient_tensors,
        first_nonzero_gradient_tensors,
        total_wall_millis: total_start.elapsed().as_millis(),
        peak_rss_kib: peak_rss_kib(),
        dataset_preparation_profile: dataset_profile,
        training_profile,
        validation_profile,
        held_out_test_profile: test_profile,
        checkpoint: args.checkpoint.display().to_string(),
        checkpoint_sha256,
        manifest_sha256: manifest_hash,
        archive_sha256: manifest.upstream_archive_sha256,
        raw_split_sha256: raw_hashes,
        exported_split_sha256: exported_hashes,
        validation: validation_metrics,
        training: training_metrics,
        untouched_official_test_64_nodes: test_metrics,
        fresh_graph_distribution: fresh_metrics,
        fresh_graph_distribution_sha256,
        fresh_graph_distribution_description: "64 deterministic, independently generated undirected graphs: 16 long paths, 16 sparse random graphs, 16 disconnected multi-component graphs, and 16 denser random graphs, all with 64 nodes; labels generated by queue BFS after model selection",
        exact_baseline: "Queue-based BFS over supplied undirected input_A; reachability is checked against official labels, while predecessor targets are checked as valid shortest-path-tree edges (tie-breaking can differ)",
    };
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

fn graph_tensors(graph: &Graph, device: &Device) -> GraphTensors {
    let n = graph.nodes;
    let mut edges = Vec::new();
    let mut degree = vec![0.0_f32; n];
    for from in 0..n {
        for (to, to_degree) in degree.iter_mut().enumerate() {
            if from != to && graph.adjacency[from * n + to] == 1 {
                edges.push((from, to));
                *to_degree += 1.0;
            }
        }
    }
    let e = edges.len().max(1);
    let mut source_incidence = vec![0.0; e * n];
    let mut target_incidence = vec![0.0; n * e];
    for (index, (from, to)) in edges.iter().enumerate() {
        source_incidence[index * n + from] = 1.0;
        target_incidence[to * e + index] = 1.0;
    }
    for value in &mut degree {
        *value = value.max(1.0);
    }
    let mut source_marker = vec![0.0; n];
    source_marker[graph.source] = 1.0;
    let mut parent_pairs = vec![0.0; n * n * n];
    let mut child_pairs = vec![0.0; n * n * n];
    let mut parent_edge_mask = vec![0.0_f32; n * n];
    for child in 0..n {
        for parent in 0..n {
            let pair = child * n + parent;
            parent_pairs[pair * n + parent] = 1.0;
            child_pairs[pair * n + child] = 1.0;
            if graph.adjacency[parent * n + child] == 1 {
                parent_edge_mask[pair] = 1.0;
            }
        }
    }
    GraphTensors {
        source_incidence: Tensor::from_data(TensorData::new(source_incidence, [e, n]), device),
        target_incidence: Tensor::from_data(TensorData::new(target_incidence, [n, e]), device),
        source_marker: Tensor::from_data(TensorData::new(source_marker, [n, 1]), device),
        degree: Tensor::from_data(TensorData::new(degree, [n, 1]), device),
        parent_pairs: Tensor::from_data(TensorData::new(parent_pairs, [n * n, n]), device),
        child_pairs: Tensor::from_data(TensorData::new(child_pairs, [n * n, n]), device),
        parent_edge_mask: Tensor::from_data(TensorData::new(parent_edge_mask, [n, n]), device),
    }
}

fn training_loss(
    model: &NoesisBfs,
    graph: &Graph,
    supervision: Supervision,
    epoch: usize,
    epochs: usize,
    device: &Device,
) -> Tensor<1> {
    let context = graph_tensors(graph, device);
    let distances = queue_bfs(graph).2;
    let rollout_depth = match supervision {
        Supervision::Final | Supervision::Intermediate | Supervision::Reinforce => graph.nodes,
        Supervision::Curriculum => {
            (((epoch + 1) * graph.nodes).div_ceil(epochs)).clamp(1, graph.nodes)
        }
    };
    let mut state = Tensor::zeros([graph.nodes, HIDDEN], device);
    let mut losses = Vec::new();
    for step in 0..rollout_depth {
        state = model.step(state, &context);
        if matches!(supervision, Supervision::Intermediate) || step + 1 == rollout_depth {
            let target_depth = match supervision {
                Supervision::Intermediate => Some(step + 1),
                Supervision::Final | Supervision::Curriculum | Supervision::Reinforce => None,
            };
            losses.push(if matches!(supervision, Supervision::Reinforce) {
                verifier_policy_gradient_loss(
                    model,
                    state.clone(),
                    &context,
                    graph,
                    &distances,
                    epoch,
                    device,
                )
            } else {
                supervised_loss(
                    model,
                    state.clone(),
                    &context,
                    graph,
                    &distances,
                    target_depth,
                    device,
                )
            });
        }
    }
    let loss_count = losses.len();
    losses
        .into_iter()
        .reduce(|left, right| left + right)
        .expect("non-empty recurrent trajectory")
        / loss_count as f32
}

fn mean_training_loss(
    model: &NoesisBfs,
    graphs: &[Graph],
    mode: Supervision,
    epoch: usize,
    epochs: usize,
    device: &Device,
) -> f64 {
    graphs
        .iter()
        .map(|graph| {
            training_loss(model, graph, mode, epoch, epochs, device)
                .into_data()
                .try_to_vec::<f32>()
                .unwrap_or_default()
                .first()
                .copied()
                .unwrap_or(f32::NAN) as f64
        })
        .sum::<f64>()
        / graphs.len() as f64
}

fn training_targets(
    graph: &Graph,
    distances: &[Option<usize>],
    depth: Option<usize>,
    device: &Device,
) -> (Tensor<2>, Tensor<2>, Tensor<2>) {
    let n = graph.nodes;
    let mut reach_target = Vec::with_capacity(n);
    let mut parent_target = vec![0.0_f32; n * n];
    let mut parent_mask = vec![0.0_f32; n];
    for child in 0..n {
        let reached = graph.reachable[child] == 1
            && depth.is_none_or(|limit| distances[child].is_some_and(|distance| distance <= limit));
        reach_target.push(f32::from(reached));
        if reached && child != graph.source {
            parent_target[child * n + graph.predecessor[child]] = 1.0;
            parent_mask[child] = 1.0;
        }
    }
    (
        Tensor::from_data(TensorData::new(reach_target, [n, 1]), device),
        Tensor::from_data(TensorData::new(parent_target, [n, n]), device),
        Tensor::from_data(TensorData::new(parent_mask, [n, 1]), device),
    )
}

fn supervised_loss(
    model: &NoesisBfs,
    state: Tensor<2>,
    context: &GraphTensors,
    graph: &Graph,
    distances: &[Option<usize>],
    depth: Option<usize>,
    device: &Device,
) -> Tensor<1> {
    let (parent_logits, reach_logits) = model.outputs(state, context);
    let (reach_target, parent_target, parent_mask) =
        training_targets(graph, distances, depth, device);
    let n = graph.nodes;
    // Pointer CE only normalizes over real incoming edges. The source node's
    // predecessor is intentionally ignored because its self-parent is a root convention.
    let valid_edges = context.parent_edge_mask.clone();
    let invalid_edges = valid_edges.ones_like() - valid_edges;
    let masked_logits = parent_logits.reshape([n, n]) + invalid_edges * -1.0e9;
    let parent_log_probability = activation::log_softmax(masked_logits, 1);
    let per_child_loss = (parent_target * parent_log_probability).sum_dim(1).neg();
    let parent_loss =
        (per_child_loss * parent_mask.clone()).sum() / parent_mask.sum().clamp_min(1.0);
    let reach_probability = activation::sigmoid(reach_logits).clamp(1e-6, 1.0 - 1e-6);
    let one = reach_probability.ones_like();
    let reach_loss = -((reach_target.clone() * reach_probability.clone().log())
        + ((one.clone() - reach_target) * (one - reach_probability).log()))
    .mean();
    parent_loss + reach_loss
}

/// A small REINFORCE baseline with exact shortest-path-forest rewards.
/// One parent action is sampled for each reachable non-source node; sampled
/// legal edges receive +1 when they advance one shortest-path layer, else 0.
/// The fixed 0.5 baseline makes this a stochastic policy-gradient objective,
/// while the reachability head remains supervised by exact BFS labels.
fn verifier_policy_gradient_loss(
    model: &NoesisBfs,
    state: Tensor<2>,
    context: &GraphTensors,
    graph: &Graph,
    distances: &[Option<usize>],
    epoch: usize,
    device: &Device,
) -> Tensor<1> {
    let (parent_logits, reach_logits) = model.outputs(state, context);
    let n = graph.nodes;
    let raw_logits = parent_logits
        .clone()
        .into_data()
        .try_to_vec::<f32>()
        .unwrap_or_default();
    let mut sampled_actions = vec![0.0_f32; n * n];
    let mut advantages = vec![0.0_f32; n];
    let mut rng = graph
        .adjacency
        .iter()
        .fold(0x9e37_79b9_u64 ^ epoch as u64, |h, bit| {
            h.rotate_left(5) ^ (*bit as u64).wrapping_add(0x517c_c1b7)
        });
    for child in 0..n {
        if child == graph.source || graph.reachable[child] == 0 {
            continue;
        }
        let valid: Vec<usize> = (0..n)
            .filter(|&parent| graph.adjacency[parent * n + child] == 1)
            .collect();
        if valid.is_empty() {
            continue;
        }
        let max_logit = valid
            .iter()
            .map(|&parent| raw_logits[child * n + parent])
            .fold(f32::NEG_INFINITY, f32::max);
        let weights: Vec<f64> = valid
            .iter()
            .map(|&parent| (raw_logits[child * n + parent] - max_logit).exp() as f64)
            .collect();
        let total: f64 = weights.iter().sum();
        // Deterministic xorshift sampling keeps runs reproducible without adding
        // a random-number dependency; the selected action still uses policy log p.
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        let threshold = (rng as f64 / u64::MAX as f64) * total;
        let mut cumulative = 0.0;
        let mut selected = *valid.last().expect("nonempty legal parent set");
        for (&candidate, weight) in valid.iter().zip(weights) {
            cumulative += weight;
            if threshold <= cumulative {
                selected = candidate;
                break;
            }
        }
        sampled_actions[child * n + selected] = 1.0;
        let valid_shortest = distances[selected].is_some()
            && distances[child] == distances[selected].map(|distance| distance + 1);
        advantages[child] = f32::from(valid_shortest) - 0.5;
    }
    let valid_edges = context.parent_edge_mask.clone();
    let masked_logits =
        parent_logits.reshape([n, n]) + (valid_edges.ones_like() - valid_edges) * -1.0e9;
    let log_probability = activation::log_softmax(masked_logits, 1);
    let action_target = Tensor::from_data(TensorData::new(sampled_actions, [n, n]), device);
    let advantage = Tensor::from_data(TensorData::new(advantages, [n, 1]), device);
    let policy_loss = -((action_target * log_probability).sum_dim(1) * advantage).mean();
    let (reach_target, _, _) = training_targets(graph, distances, None, device);
    let reach_probability = activation::sigmoid(reach_logits).clamp(1e-6, 1.0 - 1e-6);
    let one = reach_probability.ones_like();
    let reach_loss = -((reach_target.clone() * reach_probability.clone().log())
        + ((one.clone() - reach_target) * (one - reach_probability).log()))
    .mean();
    policy_loss + reach_loss
}

fn gradient_summary(model: &NoesisBfs, gradients: &GradientsParams) -> (f64, usize) {
    struct GradientVisitor<'a> {
        gradients: &'a GradientsParams,
        squared_norm: f64,
        nonzero: usize,
    }
    impl ModuleVisitor for GradientVisitor<'_> {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            if let Some(gradient) = self.gradients.get::<D>(param.id) {
                let values = gradient.into_data().try_to_vec::<f32>().unwrap_or_default();
                self.nonzero += usize::from(values.iter().any(|value| *value != 0.0));
                self.squared_norm += values
                    .iter()
                    .map(|value| (*value as f64).powi(2))
                    .sum::<f64>();
            }
        }
    }
    let mut visitor = GradientVisitor {
        gradients,
        squared_norm: 0.0,
        nonzero: 0,
    };
    model.visit(&mut visitor);
    (visitor.squared_norm.sqrt(), visitor.nonzero)
}

fn feature_variance(values: &[f32], nodes: usize, width: usize) -> f64 {
    if nodes == 0 || width == 0 || values.len() != nodes * width {
        return 0.0;
    }
    let mut total = 0.0_f64;
    for feature in 0..width {
        let mean = (0..nodes)
            .map(|node| values[node * width + feature] as f64)
            .sum::<f64>()
            / nodes as f64;
        total += (0..nodes)
            .map(|node| {
                let delta = values[node * width + feature] as f64 - mean;
                delta * delta
            })
            .sum::<f64>()
            / nodes as f64;
    }
    total / width as f64
}

fn flat_variance(values: &[f32]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mean = values.iter().map(|value| *value as f64).sum::<f64>() / values.len() as f64;
    values
        .iter()
        .map(|value| (*value as f64 - mean).powi(2))
        .sum::<f64>()
        / values.len() as f64
}

fn calibrate_reachability_threshold(
    model: &NoesisBfs,
    graphs: &[Graph],
    device: &Device,
) -> Result<f32> {
    if graphs.is_empty() {
        bail!("cannot calibrate reachability on an empty validation set")
    }
    let mut scores = Vec::new();
    let mut labels = Vec::new();
    for graph in graphs {
        let (_, logits, ..) = model.infer(graph, device);
        scores.extend(logits);
        labels.extend(graph.reachable.iter().map(|value| *value == 1));
    }
    if scores.len() != labels.len() || !scores.iter().all(|score| score.is_finite()) {
        bail!("reachability calibration received invalid logits")
    }
    let positives = labels.iter().filter(|label| **label).count();
    let negatives = labels.len().saturating_sub(positives);
    if positives == 0 || negatives == 0 {
        bail!("reachability calibration requires both classes")
    }
    let mut thresholds = scores.clone();
    thresholds.sort_by(f32::total_cmp);
    thresholds.dedup_by(|left, right| left.to_bits() == right.to_bits());
    let min_score = scores.iter().copied().fold(f32::INFINITY, f32::min);
    let max_score = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let epsilon = ((max_score - min_score).abs() * 1e-5).max(1e-6);
    thresholds.insert(0, min_score - epsilon);
    thresholds.push(max_score + epsilon);
    let mut best = (f64::NEG_INFINITY, f32::INFINITY, 0.0_f32);
    for threshold in thresholds {
        let mut true_positive = 0_usize;
        let mut true_negative = 0_usize;
        for (score, label) in scores.iter().zip(&labels) {
            match (*score >= threshold, *label) {
                (true, true) => true_positive += 1,
                (false, false) => true_negative += 1,
                _ => {}
            }
        }
        let balanced_accuracy = 0.5
            * (true_positive as f64 / positives as f64 + true_negative as f64 / negatives as f64);
        if balanced_accuracy > best.0 || (balanced_accuracy == best.0 && threshold.abs() < best.1) {
            best = (balanced_accuracy, threshold.abs(), threshold);
        }
    }
    Ok(best.2)
}

fn evaluate(
    model: &NoesisBfs,
    graphs: &[Graph],
    device: &Device,
    reachability_threshold: f32,
) -> Result<Metrics> {
    let mut reachable_correct = 0;
    let mut reachable_total = 0;
    let mut parent_correct = 0;
    let mut parent_total = 0;
    let mut reach_correct = 0;
    let mut node_total = 0;
    let mut parent_graphs = 0;
    let mut joint_graphs = 0;
    let mut exact_joint = 0;
    let mut valid_forest_graphs = 0;
    let mut exact_parent_nodes = 0;
    let mut exact_reach_nodes = 0;
    let mut official_parent_nodes = 0;
    let mut exact_reach_nodes_total = 0;
    let mut shortest_parent_correct = 0;
    let mut shortest_parent_total = 0;
    let mut shortest_parent_graphs = 0;
    let mut invalid_parent_edge_count = 0;
    let mut latent_variance_sum = 0.0;
    let mut pointer_variance_sum = 0.0;
    let mut reach_variance_sum = 0.0;
    let mut state_delta_sum = 0.0;
    let mut final_delta_sum = 0.0;
    let mut early_stops = 0;
    let mut reach_true_positive = 0;
    let mut reach_true_negative = 0;
    let mut zero_true_positive = 0;
    let mut zero_true_negative = 0;
    let mut reach_positive_count = 0;
    let mut reach_negative_count = 0;
    let mut steps = 0;
    let mut inference_micros = 0;
    for graph in graphs {
        let inference_start = Instant::now();
        let (
            predicted_parent,
            reach_logits,
            graph_steps,
            latent_variance,
            pointer_variance,
            reach_variance,
            state_delta,
            final_delta,
            early_stop,
        ) = model.infer(graph, device);
        let predicted_reach = reach_logits
            .iter()
            .map(|value| *value >= reachability_threshold)
            .collect::<Vec<_>>();
        inference_micros += inference_start.elapsed().as_micros();
        steps += graph_steps;
        latent_variance_sum += latent_variance;
        pointer_variance_sum += pointer_variance;
        reach_variance_sum += reach_variance;
        state_delta_sum += state_delta;
        final_delta_sum += final_delta;
        early_stops += usize::from(early_stop);
        let (solver_parent, solver_reach, solver_distance) = queue_bfs(graph);
        if solver_reach != graph.reachable
            || !official_tree_is_valid(graph, &solver_distance)
            || !bfs_forest_is_valid(graph, &solver_parent, &solver_reach, &solver_distance)
        {
            bail!("official BFS targets disagree with graph reachability or shortest-path constraints")
        }
        valid_forest_graphs += 1;
        let mut graph_parent_correct = true;
        let mut graph_joint_correct = true;
        let mut exact_graph_parent = true;
        let mut exact_graph_reach = true;
        let mut valid_shortest_graph = true;
        for node in 0..graph.nodes {
            let expected_reach = graph.reachable[node] == 1;
            let reach_match = predicted_reach[node] == expected_reach;
            let zero_match = (reach_logits[node] >= 0.0) == expected_reach;
            match (zero_match, expected_reach) {
                (true, true) => zero_true_positive += 1,
                (true, false) => zero_true_negative += 1,
                _ => {}
            }
            reach_correct += usize::from(reach_match);
            match (reach_match, expected_reach) {
                (true, true) => reach_true_positive += 1,
                (true, false) => reach_true_negative += 1,
                _ => {}
            }
            if expected_reach {
                reach_positive_count += 1;
            } else {
                reach_negative_count += 1;
            }
            node_total += 1;
            if !reach_match {
                graph_joint_correct = false;
            }
            if (solver_reach[node] == 1) != expected_reach {
                exact_graph_reach = false;
            }
            exact_reach_nodes += usize::from((solver_reach[node] == 1) == expected_reach);
            exact_reach_nodes_total += 1;
            if expected_reach {
                reachable_total += 1;
                reachable_correct += usize::from(reach_match);
                if node != graph.source {
                    parent_total += 1;
                    let match_parent = predicted_parent[node] == graph.predecessor[node];
                    parent_correct += usize::from(match_parent);
                    graph_parent_correct &= match_parent;
                    shortest_parent_total += 1;
                    let predicted = predicted_parent[node];
                    let valid_shortest = predicted < graph.nodes
                        && graph.adjacency[predicted * graph.nodes + node] == 1
                        && solver_distance[predicted].is_some()
                        && solver_distance[node] == solver_distance[predicted].map(|d| d + 1);
                    shortest_parent_correct += usize::from(valid_shortest);
                    invalid_parent_edge_count += usize::from(!valid_shortest);
                    valid_shortest_graph &= valid_shortest;
                }
                if solver_parent[node] != graph.predecessor[node] {
                    exact_graph_parent = false;
                }
                if node != graph.source {
                    exact_parent_nodes +=
                        usize::from(solver_parent[node] == graph.predecessor[node]);
                    official_parent_nodes += 1;
                }
            }
        }
        parent_graphs += usize::from(graph_parent_correct);
        shortest_parent_graphs += usize::from(valid_shortest_graph);
        joint_graphs += usize::from(graph_joint_correct && graph_parent_correct);
        exact_joint += usize::from(exact_graph_parent && exact_graph_reach);
    }
    if graphs.is_empty() || parent_total == 0 {
        bail!("evaluation split has no graphs or predecessor targets")
    }
    Ok(Metrics {
        graphs: graphs.len(),
        nodes: graphs.iter().map(|graph| graph.nodes).sum(),
        reachable_node_recall: reachable_correct as f64 / reachable_total as f64,
        reachable_node_count: reachable_total,
        predecessor_accuracy: parent_correct as f64 / parent_total as f64,
        predecessor_node_count: parent_total,
        reachability_accuracy: reach_correct as f64 / node_total as f64,
        predecessor_graph_accuracy: parent_graphs as f64 / graphs.len() as f64,
        joint_graph_accuracy: joint_graphs as f64 / graphs.len() as f64,
        mean_recurrent_steps: steps as f64 / graphs.len() as f64,
        inference_micros,
        exact_bfs_predecessor_label_accuracy: exact_parent_nodes as f64
            / official_parent_nodes as f64,
        exact_bfs_reachability_accuracy: exact_reach_nodes as f64 / exact_reach_nodes_total as f64,
        exact_bfs_official_parent_graph_agreement: exact_joint as f64 / graphs.len() as f64,
        exact_bfs_valid_forest_graph_accuracy: valid_forest_graphs as f64 / graphs.len() as f64,
        shortest_parent_accuracy: shortest_parent_correct as f64 / shortest_parent_total as f64,
        shortest_parent_graph_accuracy: shortest_parent_graphs as f64 / graphs.len() as f64,
        mean_latent_feature_variance: latent_variance_sum / graphs.len() as f64,
        mean_pointer_output_variance: pointer_variance_sum / graphs.len() as f64,
        mean_reachability_output_variance: reach_variance_sum / graphs.len() as f64,
        reachability_threshold_logit: reachability_threshold,
        reachability_balanced_accuracy: (reach_positive_count > 0 && reach_negative_count > 0)
            .then(|| {
                0.5 * (reach_true_positive as f64 / reach_positive_count as f64
                    + reach_true_negative as f64 / reach_negative_count as f64)
            }),
        reachability_accuracy_at_logit_zero: (zero_true_positive + zero_true_negative) as f64
            / node_total as f64,
        reachability_balanced_accuracy_at_logit_zero: (reach_positive_count > 0
            && reach_negative_count > 0)
            .then(|| {
                0.5 * (zero_true_positive as f64 / reach_positive_count as f64
                    + zero_true_negative as f64 / reach_negative_count as f64)
            }),
        mean_final_state_delta: state_delta_sum / graphs.len() as f64,
        mean_final_output_delta: final_delta_sum / graphs.len() as f64,
        early_stability_stop_rate: early_stops as f64 / graphs.len() as f64,
        invalid_parent_edge_count,
    })
}

fn queue_bfs(graph: &Graph) -> (Vec<usize>, Vec<u8>, Vec<Option<usize>>) {
    let n = graph.nodes;
    let mut parent: Vec<usize> = (0..n).collect();
    let mut reachable = vec![0_u8; n];
    let mut distance = vec![None; n];
    let mut queue = VecDeque::new();
    reachable[graph.source] = 1;
    distance[graph.source] = Some(0);
    parent[graph.source] = graph.source;
    queue.push_back(graph.source);
    while let Some(from) = queue.pop_front() {
        for to in 0..n {
            if from != to && graph.adjacency[from * n + to] == 1 && reachable[to] == 0 {
                reachable[to] = 1;
                parent[to] = from;
                distance[to] = Some(distance[from].expect("queued nodes have a distance") + 1);
                queue.push_back(to);
            }
        }
    }
    (parent, reachable, distance)
}

fn fresh_graph_distribution(seed: u64) -> Vec<Graph> {
    const NODES: usize = 64;
    const PER_FAMILY: usize = 16;
    let mut rng = seed.max(1);
    let mut graphs = Vec::with_capacity(PER_FAMILY * 4);
    for family in 0..4 {
        for _ in 0..PER_FAMILY {
            let mut adjacency = vec![0_u8; NODES * NODES];
            let source = if family == 0 {
                0
            } else {
                (next_random(&mut rng) as usize) % NODES
            };
            let mut add_edge = |left: usize, right: usize| {
                if left != right {
                    adjacency[left * NODES + right] = 1;
                    adjacency[right * NODES + left] = 1;
                }
            };
            match family {
                // A long chain forces information to travel 63 edges.
                0 => {
                    for node in 1..NODES {
                        add_edge(node - 1, node);
                    }
                }
                // Sparse Erdos-Renyi graphs include both connected and
                // disconnected cases under this fixed probability.
                1 => {
                    for left in 0..NODES {
                        for right in left + 1..NODES {
                            if next_random(&mut rng) % 10_000 < 450 {
                                add_edge(left, right);
                            }
                        }
                    }
                }
                // Four components retain local paths while denying cross-
                // component shortcuts; source reachability is nontrivial.
                2 => {
                    let component_width = NODES / 4;
                    for left in 0..NODES {
                        let end = ((left / component_width) + 1) * component_width;
                        if left + 1 < end {
                            add_edge(left, left + 1);
                        }
                        for right in left + 2..end {
                            if next_random(&mut rng) % 10_000 < 300 {
                                add_edge(left, right);
                            }
                        }
                    }
                }
                // Denser graphs are a connectivity/control family.
                _ => {
                    for left in 0..NODES {
                        for right in left + 1..NODES {
                            if next_random(&mut rng) % 10_000 < 1_800 {
                                add_edge(left, right);
                            }
                        }
                    }
                }
            }
            let mut graph = Graph {
                nodes: NODES,
                source,
                adjacency,
                predecessor: (0..NODES).collect(),
                reachable: vec![0; NODES],
            };
            let (predecessor, reachable, _) = queue_bfs(&graph);
            graph.predecessor = predecessor;
            graph.reachable = reachable;
            graphs.push(graph);
        }
    }
    graphs
}

fn next_random(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

fn official_tree_is_valid(graph: &Graph, shortest_distance: &[Option<usize>]) -> bool {
    for node in 0..graph.nodes {
        if graph.reachable[node] == 0 {
            continue;
        }
        if node == graph.source {
            if graph.predecessor[node] != node {
                return false;
            }
            continue;
        }
        let parent = graph.predecessor[node];
        if graph.adjacency[parent * graph.nodes + node] == 0
            || shortest_distance[parent].is_none()
            || shortest_distance[node] != shortest_distance[parent].map(|distance| distance + 1)
        {
            return false;
        }
    }
    true
}

fn bfs_forest_is_valid(
    graph: &Graph,
    parent: &[usize],
    reachable: &[u8],
    distance: &[Option<usize>],
) -> bool {
    if reachable != graph.reachable || parent.len() != graph.nodes || distance.len() != graph.nodes
    {
        return false;
    }
    for node in 0..graph.nodes {
        if reachable[node] == 0 {
            if distance[node].is_some() {
                return false;
            }
            continue;
        }
        if node == graph.source {
            if parent[node] != node || distance[node] != Some(0) {
                return false;
            }
            continue;
        }
        let predecessor = parent[node];
        if predecessor >= graph.nodes
            || graph.adjacency[predecessor * graph.nodes + node] == 0
            || distance[predecessor].is_none()
            || distance[node] != distance[predecessor].map(|level| level + 1)
        {
            return false;
        }
    }
    true
}

fn read_split(path: &Path, max_graphs: usize, expected_nodes: usize) -> Result<Vec<Graph>> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    if file.metadata()?.len() > MAX_FILE_BYTES {
        bail!("dataset split exceeds byte bound")
    }
    let mut graphs = Vec::new();
    for (index, line) in BufReader::new(file).lines().enumerate() {
        let line = line?;
        if line.len() > MAX_LINE_BYTES {
            bail!("graph row exceeds byte limit")
        }
        let graph: Graph =
            serde_json::from_str(&line).with_context(|| format!("parsing row {index}"))?;
        if graph.nodes != expected_nodes
            || graph.nodes > TEST_NODES
            || graph.nodes < 2
            || graph.source >= graph.nodes
            || graph.adjacency.len() != graph.nodes * graph.nodes
            || graph.predecessor.len() != graph.nodes
            || graph.reachable.len() != graph.nodes
        {
            bail!("graph row {index} violates official BFS dimensions")
        }
        if graph.adjacency.iter().any(|value| *value > 1)
            || graph.reachable.iter().any(|value| *value > 1)
            || graph.predecessor.iter().any(|value| *value >= graph.nodes)
        {
            bail!("graph row {index} contains invalid bounded input/label values")
        }
        for from in 0..graph.nodes {
            for to in 0..graph.nodes {
                if graph.adjacency[from * graph.nodes + to]
                    != graph.adjacency[to * graph.nodes + from]
                {
                    bail!("graph row {index} is not undirected")
                }
            }
        }
        graphs.push(graph);
        if graphs.len() >= max_graphs {
            break;
        }
    }
    if graphs.is_empty() {
        bail!("empty dataset split")
    }
    Ok(graphs)
}

fn verify_manifest(dir: &Path, verify_test_file: bool) -> Result<VerifiedManifest> {
    let path = dir.join("manifest.json");
    let bytes = fs::read(&path)?;
    if bytes.len() > 16_384 {
        bail!("manifest exceeds size bound")
    }
    let manifest: Manifest = serde_json::from_slice(&bytes)?;
    if manifest.dataset != "CLRS-30 BFS" || manifest.version != "1.0.0" {
        bail!("unexpected CLRS BFS dataset identity")
    }
    if manifest.upstream_archive_sha256 != EXPECTED_ARCHIVE_SHA256 {
        bail!("upstream CLRS archive digest is not the pinned version")
    }
    let mut raw = BTreeMap::new();
    let mut exported = BTreeMap::new();
    for (name, expected_nodes, expected_count) in [
        ("train", TRAIN_NODES, 1_000),
        ("val", TRAIN_NODES, 32),
        ("test", TEST_NODES, 32),
    ] {
        let split = manifest
            .splits
            .get(name)
            .context("manifest split missing")?;
        if split.graphs != expected_count
            || split.nodes != [expected_nodes]
            || split.raw_bytes > MAX_FILE_BYTES
            || split.raw_sha256.len() != 64
        {
            bail!("official {name} split metadata differs from pinned CLRS release")
        }
        let (expected_raw, expected_export) = match name {
            "train" => (
                "ec837edb8b38a7b68d486d8c47b2cf1b129a0c51fbf767df73cde04d8a054271",
                "59c4b1130c9fd3f45d6ae1f568ee7ce8812613039ea0c7680bff6239012eb6da",
            ),
            "val" => (
                "6a9e4e3ae0745bea3bfe7b249a2b04b160fc8ca2afbdafb4a6149dab9e903000",
                "d0a76e77a094adab8290026ef00e24f67a4f529cfa44c790e82b94f7940ca568",
            ),
            "test" => (
                "2c9547740c4bdc82cf9a9a6cc7507f6048494da097644e9f62ddaad9fb44c785",
                "6ed10d367ddb7d25dc312adaf12c26227d4426349191ecd427f9ad01a62b103a",
            ),
            _ => unreachable!(),
        };
        if split.raw_sha256 != expected_raw || split.export_sha256 != expected_export {
            bail!("official {name} raw/exported digest does not match the pinned archive export")
        }
        let split_path = dir.join(format!("{name}.jsonl"));
        if (name != "test" || verify_test_file) && hash_file(&split_path)? != split.export_sha256 {
            bail!("exported {name} split hash mismatch")
        }
        raw.insert(name.to_string(), split.raw_sha256.clone());
        exported.insert(name.to_string(), split.export_sha256.clone());
    }
    Ok((hex(&Sha256::digest(&bytes)), manifest, raw, exported))
}

fn save_checkpoint(model: &NoesisBfs, path: &Path) -> Result<()> {
    if path.exists() {
        bail!("refusing to overwrite checkpoint")
    }
    if let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        fs::create_dir_all(parent)?;
    }
    let temporary = path.with_extension(format!("candidate-{}.bpk", std::process::id()));
    model.clone().save_file(&temporary)?;
    fs::hard_link(&temporary, path).context("publishing immutable checkpoint")?;
    fs::remove_file(temporary)?;
    Ok(())
}

fn hash_file(path: &Path) -> Result<String> {
    let metadata = fs::metadata(path)?;
    if metadata.len() > MAX_FILE_BYTES {
        bail!("file exceeds hash size bound")
    }
    let bytes = fs::read(path)?;
    Ok(hex(&Sha256::digest(bytes)))
}

fn hex(digest: &[u8]) -> String {
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn phase_profile(start: Instant, rss_before_kib: Option<u64>) -> PhaseProfile {
    PhaseProfile {
        elapsed_millis: start.elapsed().as_millis(),
        rss_before_kib,
        rss_after_kib: current_rss_kib(),
        process_high_water_kib: peak_rss_kib(),
    }
}

fn current_rss_kib() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let status = fs::read_to_string("/proc/self/status").ok()?;
        status.lines().find_map(|line| {
            line.strip_prefix("VmRSS:")
                .and_then(|value| value.split_whitespace().next()?.parse().ok())
        })
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

fn peak_rss_kib() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let status = fs::read_to_string("/proc/self/status").ok()?;
        status.lines().find_map(|line| {
            line.strip_prefix("VmHWM:")
                .and_then(|value| value.split_whitespace().next()?.parse().ok())
        })
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn graph() -> Graph {
        let nodes = 5;
        let edges = [
            (0, 1),
            (1, 0),
            (0, 2),
            (2, 0),
            (1, 3),
            (3, 1),
            (2, 3),
            (3, 2),
        ];
        let mut adjacency = vec![0; nodes * nodes];
        for (from, to) in edges {
            adjacency[from * nodes + to] = 1;
        }
        Graph {
            nodes,
            source: 0,
            adjacency,
            predecessor: vec![0, 0, 0, 1, 4],
            reachable: vec![1, 1, 1, 1, 0],
        }
    }

    #[test]
    fn queue_bfs_matches_official_predecessor_and_reachability_conventions() {
        let graph = graph();
        let (parent, reachable, distance) = queue_bfs(&graph);
        assert_eq!(parent, graph.predecessor);
        assert_eq!(reachable, graph.reachable);
        assert!(official_tree_is_valid(&graph, &distance));
        assert!(bfs_forest_is_valid(&graph, &parent, &reachable, &distance));
        assert!(!bfs_forest_is_valid(&graph, &[0; 5], &reachable, &distance));
    }

    #[test]
    fn fresh_distribution_covers_long_sparse_disconnected_and_dense_graphs() {
        let graphs = fresh_graph_distribution(0x4652_4553_485f_4253);
        assert_eq!(graphs.len(), 64);
        assert!(graphs.iter().all(|graph| graph.nodes == 64));
        let first = &graphs[0];
        let distances = queue_bfs(first).2;
        assert_eq!(distances[63], Some(63), "path family must require 63 hops");
        assert!(graphs[32..48].iter().all(|graph| graph
            .reachable
            .iter()
            .filter(|value| **value == 1)
            .count()
            == 16));
        assert!(graphs[48..]
            .iter()
            .all(|graph| graph.reachable.iter().all(|value| *value == 1)));
        assert!(graphs
            .iter()
            .any(|graph| graph.reachable.contains(&0)));
    }

    #[test]
    fn targets_are_not_part_of_the_model_input_tensors() {
        let original = graph();
        let mut changed_labels = original.clone();
        changed_labels.predecessor.reverse();
        changed_labels.reachable.reverse();
        let device = Device::flex();
        let first = graph_tensors(&original, &device);
        let second = graph_tensors(&changed_labels, &device);
        assert_eq!(
            first.source_marker.into_data().try_to_vec::<f32>().unwrap(),
            second
                .source_marker
                .into_data()
                .try_to_vec::<f32>()
                .unwrap()
        );
        assert_eq!(
            first
                .source_incidence
                .into_data()
                .try_to_vec::<f32>()
                .unwrap(),
            second
                .source_incidence
                .into_data()
                .try_to_vec::<f32>()
                .unwrap()
        );
    }

    #[test]
    fn pointer_candidates_are_edge_masked_and_source_has_no_parent_target() {
        let graph = graph();
        let device = Device::flex();
        let tensors = graph_tensors(&graph, &device);
        let mask = tensors
            .parent_edge_mask
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let n = graph.nodes;
        assert_eq!(mask[n], 1.0, "edge 0 -> 1 is a legal parent candidate");
        assert_eq!(mask[n + 4], 0.0, "non-edge 4 -> 1 must be excluded");
        let distances = queue_bfs(&graph).2;
        let (_, _, pointer_mask) = training_targets(&graph, &distances, None, &device);
        let pointer_mask = pointer_mask.into_data().try_to_vec::<f32>().unwrap();
        assert_eq!(
            pointer_mask[graph.source], 0.0,
            "the source root's self-parent is ignored"
        );
        assert_eq!(
            pointer_mask[4], 0.0,
            "unreachable nodes have no parent target"
        );
    }

    #[test]
    fn model_has_recurrent_node_state_and_independent_pair_reach_heads() {
        let device = Device::flex();
        let model = NoesisBfs::new(&device, PointerKind::Concat);
        let graph = graph();
        let tensors = graph_tensors(&graph, &device);
        let first = model.step(Tensor::zeros([graph.nodes, HIDDEN], &device), &tensors);
        let second = model.step(first.clone(), &tensors);
        let (pair, reach) = model.outputs(second, &tensors);
        assert_eq!(pair.shape(), [graph.nodes * graph.nodes, 1].into());
        assert_eq!(reach.shape(), [graph.nodes, 1].into());
        assert!(model.num_params() > 5_000);
    }

    #[test]
    fn categorical_pointer_and_reachability_objectives_overfit_a_tiny_graph_set() {
        let device = Device::flex();
        device.seed(41);
        let graph = graph();
        let model_device = device.clone().autodiff();
        let mut model = NoesisBfs::new(&model_device, PointerKind::Concat);
        let mut optimizer = AdamConfig::new().init();
        let initial_loss = training_loss(
            &model,
            &graph,
            Supervision::Intermediate,
            0,
            1,
            &model_device,
        )
        .into_data()
        .try_to_vec::<f32>()
        .unwrap()[0];
        let mut first_gradient_l2 = 0.0;
        for _ in 0..80 {
            let loss = training_loss(
                &model,
                &graph,
                Supervision::Intermediate,
                0,
                1,
                &model_device,
            );
            let gradients = GradientsParams::from_grads(loss.backward(), &model);
            let (gradient_l2, nonzero_tensors) = gradient_summary(&model, &gradients);
            assert!(gradient_l2.is_finite() && gradient_l2 > 0.0);
            assert!(
                nonzero_tensors >= 4,
                "all cognitive heads/core should learn"
            );
            if first_gradient_l2 == 0.0 {
                first_gradient_l2 = gradient_l2;
            }
            model = optimizer.step(0.01, model, gradients);
        }
        let final_loss = training_loss(
            &model,
            &graph,
            Supervision::Intermediate,
            0,
            1,
            &model_device,
        )
        .into_data()
        .try_to_vec::<f32>()
        .unwrap()[0];
        assert!(
            final_loss < initial_loss * 0.75,
            "tiny-set loss failed to fall: initial={initial_loss}, final={final_loss}"
        );
        assert!(first_gradient_l2.is_finite());

        let trained = model.valid();
        let threshold =
            calibrate_reachability_threshold(&trained, std::slice::from_ref(&graph), &device)
                .unwrap();
        let metrics = evaluate(&trained, std::slice::from_ref(&graph), &device, threshold).unwrap();
        assert!(metrics.reachability_accuracy >= 0.8);
        assert!(metrics.predecessor_accuracy >= 0.5);
    }
}
