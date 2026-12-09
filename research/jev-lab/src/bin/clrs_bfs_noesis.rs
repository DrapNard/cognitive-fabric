//! Isolated native recurrent GNN experiment on the official CLRS-30 BFS task.
//!
//! Inputs are only the official source marker and adjacency matrix. Official
//! predecessor/reachability outputs are supervised targets; queue BFS is an
//! independent exact baseline. This is a task benchmark, not a general
//! reasoning claim or a production CGF runtime component.

use anyhow::{bail, Context, Result};
use burn::{
    module::Module,
    nn::{Linear, LinearConfig},
    optim::AdamConfig,
    tensor::{activation, Device, Tensor, TensorData},
};
use clap::Parser;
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
}

#[derive(Module, Debug)]
struct NoesisBfs {
    message: Linear,
    update: Linear,
    pair_score: Linear,
    reachability: Linear,
}

impl NoesisBfs {
    fn new(device: &Device) -> Self {
        Self {
            message: LinearConfig::new(HIDDEN, HIDDEN).init(device),
            update: LinearConfig::new(HIDDEN * 2 + 1, HIDDEN * 2).init(device),
            pair_score: LinearConfig::new(HIDDEN * 2, 1).init(device),
            reachability: LinearConfig::new(HIDDEN, 1).init(device),
        }
    }

    fn step(&self, state: Tensor<2>, graph: &GraphTensors) -> Tensor<2> {
        let edge_sources = graph.source_incidence.clone().matmul(state.clone());
        let messages = self.message.forward(edge_sources).tanh();
        let incoming = graph.target_incidence.clone().matmul(messages) / graph.degree.clone();
        let input = Tensor::cat(
            vec![state.clone(), incoming, graph.source_marker.clone()],
            1,
        );
        let gates = self.update.forward(input);
        let n = state.shape()[0];
        let gate = activation::sigmoid(gates.clone().slice([0..n, 0..HIDDEN]));
        let candidate = gates.slice([0..n, HIDDEN..HIDDEN * 2]).tanh();
        gate.clone() * state + (gate.ones_like() - gate) * candidate
    }

    fn outputs(&self, state: Tensor<2>, graph: &GraphTensors) -> (Tensor<2>, Tensor<2>) {
        let parent_states = graph.parent_pairs.clone().matmul(state.clone());
        let child_states = graph.child_pairs.clone().matmul(state.clone());
        let pair_features = Tensor::cat(vec![parent_states, child_states], 1);
        (
            self.pair_score.forward(pair_features),
            self.reachability.forward(state),
        )
    }

    fn infer(&self, graph: &Graph, device: &Device) -> (Vec<usize>, Vec<bool>, usize) {
        let context = graph_tensors(graph, device);
        let mut state = Tensor::zeros([graph.nodes, HIDDEN], device);
        let mut previous: Option<Vec<f32>> = None;
        let mut stable = 0;
        let mut steps = 0;
        let mut pair = Vec::new();
        let mut reach = Vec::new();
        for _ in 0..graph.nodes.min(MAX_STEPS) {
            state = self.step(state, &context);
            let (pair_tensor, reach_tensor) = self.outputs(state.clone(), &context);
            pair = pair_tensor
                .into_data()
                .try_to_vec::<f32>()
                .unwrap_or_default();
            reach = reach_tensor
                .into_data()
                .try_to_vec::<f32>()
                .unwrap_or_default();
            steps += 1;
            if let Some(old) = &previous {
                let delta = pair
                    .iter()
                    .chain(reach.iter())
                    .zip(old)
                    .map(|(new, old)| (new - old).abs())
                    .fold(0.0_f32, f32::max);
                stable = if delta < 1e-4 { stable + 1 } else { 0 };
                if steps >= 2 && stable >= 2 {
                    break;
                }
            }
            previous = Some(pair.iter().chain(reach.iter()).copied().collect());
        }
        let reachable: Vec<bool> = reach.iter().map(|value| *value >= 0.5).collect();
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
        (parent, reachable, steps)
    }
}

struct GraphTensors {
    source_incidence: Tensor<2>,
    target_incidence: Tensor<2>,
    source_marker: Tensor<2>,
    degree: Tensor<2>,
    parent_pairs: Tensor<2>,
    child_pairs: Tensor<2>,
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
    parameter_count: usize,
    parameter_comparison: &'static str,
    training_millis: u128,
    total_wall_millis: u128,
    peak_rss_kib: Option<u64>,
    dataset_preparation_profile: PhaseProfile,
    training_profile: PhaseProfile,
    validation_profile: PhaseProfile,
    held_out_test_profile: PhaseProfile,
    checkpoint: String,
    checkpoint_sha256: String,
    manifest_sha256: String,
    archive_sha256: String,
    raw_split_sha256: BTreeMap<String, String>,
    exported_split_sha256: BTreeMap<String, String>,
    validation: Metrics,
    untouched_official_test_64_nodes: Metrics,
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
    let (manifest_hash, manifest, raw_hashes, exported_hashes) = verify_manifest(&args.dataset)?;
    let train = read_split(&args.dataset.join("train.jsonl"), args.graphs, TRAIN_NODES)?;
    let validation = read_split(&args.dataset.join("val.jsonl"), usize::MAX, TRAIN_NODES)?;
    let test = read_split(&args.dataset.join("test.jsonl"), usize::MAX, TEST_NODES)?;
    if validation.len() != 32 || test.len() != 32 {
        bail!("official CLRS BFS validation/test split counts changed")
    }
    let dataset_profile = phase_profile(dataset_start, dataset_before);

    let device = Device::flex();
    device.seed(args.seed);
    let training_before = current_rss_kib();
    let training_start = Instant::now();
    let mut model = NoesisBfs::new(&device.clone().autodiff());
    let mut optimizer = AdamConfig::new().init();
    for _epoch in 0..args.epochs {
        for graph in &train {
            let context = graph_tensors(graph, &device.clone().autodiff());
            let (reach_target, reach_mask, parent_target, parent_mask) =
                training_targets(graph, &device.clone().autodiff());
            let mut state = Tensor::zeros([graph.nodes, HIDDEN], &device.clone().autodiff());
            let mut losses = Vec::new();
            for _ in 0..graph.nodes {
                state = model.step(state, &context);
                let (parent, reach) = model.outputs(state.clone(), &context);
                let reach_loss =
                    ((reach - reach_target.clone()).powf_scalar(2.0) * reach_mask.clone()).sum()
                        / reach_mask.clone().sum();
                let parent_loss =
                    ((parent - parent_target.clone()).powf_scalar(2.0) * parent_mask.clone()).sum()
                        / parent_mask.clone().sum();
                losses.push(reach_loss + parent_loss);
            }
            let loss = losses
                .into_iter()
                .reduce(|left, right| left + right)
                .expect("non-empty recurrent trajectory")
                / graph.nodes as f32;
            let gradients = burn::optim::GradientsParams::from_grads(loss.backward(), &model);
            model = optimizer.step(args.learning_rate, model, gradients);
        }
    }
    let training_millis = training_start.elapsed().as_millis();
    let training_profile = phase_profile(training_start, training_before);
    let model = model.valid();
    save_checkpoint(&model, &args.checkpoint)?;
    let checkpoint_sha256 = hash_file(&args.checkpoint)?;
    let parameter_count = model.num_params();

    let validation_before = current_rss_kib();
    let validation_start = Instant::now();
    let validation_metrics = evaluate(&model, &validation, &device)?;
    let validation_profile = phase_profile(validation_start, validation_before);
    let test_before = current_rss_kib();
    let test_start = Instant::now();
    let test_metrics = evaluate(&model, &test, &device)?;
    let test_profile = phase_profile(test_start, test_before);
    let report = Report {
        candidate: "noesis_recurrent_graph_bfs_v0",
        scope: "Official CLRS-30 BFS predecessor/reachability task; experimental candidate, no broad reasoning claim",
        seed: args.seed,
        train_graphs_per_epoch: train.len(),
        official_train_graphs: manifest.splits["train"].graphs,
        epochs: args.epochs,
        parameter_count,
        parameter_comparison: "5,378 parameters versus the existing 5,409-parameter recurrent DAG candidate; parameter scale is matched, but no same-task control is claimed",
        training_millis,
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
        untouched_official_test_64_nodes: test_metrics,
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
    for child in 0..n {
        for parent in 0..n {
            let pair = child * n + parent;
            parent_pairs[pair * n + parent] = 1.0;
            child_pairs[pair * n + child] = 1.0;
        }
    }
    GraphTensors {
        source_incidence: Tensor::from_data(TensorData::new(source_incidence, [e, n]), device),
        target_incidence: Tensor::from_data(TensorData::new(target_incidence, [n, e]), device),
        source_marker: Tensor::from_data(TensorData::new(source_marker, [n, 1]), device),
        degree: Tensor::from_data(TensorData::new(degree, [n, 1]), device),
        parent_pairs: Tensor::from_data(TensorData::new(parent_pairs, [n * n, n]), device),
        child_pairs: Tensor::from_data(TensorData::new(child_pairs, [n * n, n]), device),
    }
}

fn training_targets(
    graph: &Graph,
    device: &Device,
) -> (Tensor<2>, Tensor<2>, Tensor<2>, Tensor<2>) {
    let n = graph.nodes;
    let mut reach_target = Vec::with_capacity(n);
    for value in &graph.reachable {
        reach_target.push(*value as f32);
    }
    let reach_mask = vec![1.0_f32; n];
    let mut parent_target = vec![0.0_f32; n * n];
    let mut parent_mask = vec![0.0_f32; n * n];
    for child in 0..n {
        if graph.reachable[child] == 1 {
            parent_target[child * n + graph.predecessor[child]] = 1.0;
            if child != graph.source {
                for parent in 0..n {
                    parent_mask[child * n + parent] = 1.0;
                }
            }
        }
    }
    (
        Tensor::from_data(TensorData::new(reach_target, [n, 1]), device),
        Tensor::from_data(TensorData::new(reach_mask, [n, 1]), device),
        Tensor::from_data(TensorData::new(parent_target, [n * n, 1]), device),
        Tensor::from_data(TensorData::new(parent_mask, [n * n, 1]), device),
    )
}

fn evaluate(model: &NoesisBfs, graphs: &[Graph], device: &Device) -> Result<Metrics> {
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
    let mut steps = 0;
    let mut inference_micros = 0;
    for graph in graphs {
        let inference_start = Instant::now();
        let (predicted_parent, predicted_reach, graph_steps) = model.infer(graph, device);
        inference_micros += inference_start.elapsed().as_micros();
        steps += graph_steps;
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
        for node in 0..graph.nodes {
            let expected_reach = graph.reachable[node] == 1;
            let reach_match = predicted_reach[node] == expected_reach;
            reach_correct += usize::from(reach_match);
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

fn verify_manifest(dir: &Path) -> Result<VerifiedManifest> {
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
        if hash_file(&split_path)? != split.export_sha256 {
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
    fn model_has_recurrent_node_state_and_independent_pair_reach_heads() {
        let device = Device::flex();
        let model = NoesisBfs::new(&device);
        let graph = graph();
        let tensors = graph_tensors(&graph, &device);
        let first = model.step(Tensor::zeros([graph.nodes, HIDDEN], &device), &tensors);
        let second = model.step(first.clone(), &tensors);
        let (pair, reach) = model.outputs(second, &tensors);
        assert_eq!(pair.shape(), [graph.nodes * graph.nodes, 1].into());
        assert_eq!(reach.shape(), [graph.nodes, 1].into());
        assert!(model.num_params() > 5_000);
    }
}
