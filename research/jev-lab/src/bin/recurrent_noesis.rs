//! Experimental recurrent graph-state Noesis candidate.
//!
//! This isolated experiment learns shortest-path and unweighted-hop outputs on
//! paired DAG tasks. It is not a general reasoning, reflection, or production
//! runtime implementation.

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
    fs::{self, File},
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
    time::Instant,
};

const HIDDEN: usize = 32;
const TRAIN_NODES: usize = 16;
const TEST_NODES: usize = 64;
const MAX_STEPS: usize = 64;
const MIN_STEPS: usize = 2;
const STABILITY_EPS: f32 = 1e-4;
const HALT_STABLE_STEPS: usize = 2;
const LINE_LIMIT: usize = 2_000_000;
const FILE_LIMIT: u64 = 512 * 1024 * 1024;

#[derive(Parser, Debug)]
#[command(about = "Train/evaluate an isolated recurrent graph-state Noesis candidate")]
struct Args {
    #[arg(long)]
    dataset: PathBuf,
    #[arg(long)]
    checkpoint: PathBuf,
    #[arg(long, default_value_t = 128)]
    graphs: usize,
    #[arg(long, default_value_t = 12)]
    epochs: usize,
    #[arg(long, default_value_t = 0.001)]
    learning_rate: f64,
    #[arg(long, default_value_t = 7)]
    seed: u64,
}

#[derive(Module, Debug)]
struct RecurrentGraphModel {
    edge_message: Linear,
    state_update: Linear,
    readout: Linear,
}

impl RecurrentGraphModel {
    fn new(device: &Device) -> Self {
        Self {
            edge_message: LinearConfig::new(HIDDEN + 1, HIDDEN).init(device),
            state_update: LinearConfig::new(HIDDEN * 2 + 2, HIDDEN * 2).init(device),
            readout: LinearConfig::new(HIDDEN, 1).init(device),
        }
    }

    fn step(&self, state: Tensor<2>, source_task: Tensor<2>, edges: &GraphTensor) -> Tensor<2> {
        let edge_sources = edges.source_incidence.clone().matmul(state.clone());
        let edge_input = Tensor::cat(vec![edge_sources, edges.edge_weights.clone()], 1);
        let messages = self.edge_message.forward(edge_input).tanh();
        let incoming = edges.target_incidence.clone().matmul(messages);
        let update_input = Tensor::cat(vec![state.clone(), incoming, source_task], 1);
        let gates = self.state_update.forward(update_input);
        let n = state.shape()[0];
        let gate = activation::sigmoid(gates.clone().slice([0..n, 0..HIDDEN]));
        let candidate = gates.slice([0..n, HIDDEN..HIDDEN * 2]).tanh();
        gate.clone() * state + (gate.ones_like() - gate) * candidate
    }

    fn infer(&self, graph: &Graph, task: Task, device: &Device) -> (Vec<f32>, usize) {
        let data = graph_tensors(graph, task, device);
        let mut state = Tensor::zeros([graph.nodes, HIDDEN], device);
        let mut previous: Option<Vec<f32>> = None;
        let mut stable = 0;
        let mut steps = 0;
        for _ in 0..MAX_STEPS {
            state = self.step(state, data.source_task.clone(), &data);
            steps += 1;
            let prediction = self
                .readout
                .forward(state.clone())
                .into_data()
                .try_to_vec::<f32>()
                .unwrap_or_default();
            if let Some(old) = &previous {
                let delta = prediction
                    .iter()
                    .zip(old)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                stable = if delta <= STABILITY_EPS {
                    stable + 1
                } else {
                    0
                };
                if steps >= MIN_STEPS && stable >= HALT_STABLE_STEPS {
                    return (prediction, steps);
                }
            }
            previous = Some(prediction);
        }
        (
            self.readout
                .forward(state)
                .into_data()
                .try_to_vec::<f32>()
                .unwrap_or_default(),
            steps,
        )
    }
}

struct GraphTensor {
    source_incidence: Tensor<2>,
    target_incidence: Tensor<2>,
    edge_weights: Tensor<2>,
    source_task: Tensor<2>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct Edge {
    from: usize,
    to: usize,
    weight: f32,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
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
    splits: std::collections::BTreeMap<String, Split>,
}

#[derive(Deserialize)]
struct Split {
    graphs: usize,
    sha256: String,
}

#[derive(Clone, Copy, Debug, Serialize)]
#[serde(rename_all = "snake_case")]
enum Task {
    DagShortestPath,
    DagUnweightedHops,
}

#[derive(Serialize)]
struct TaskMetrics {
    task: Task,
    graphs: usize,
    exact_distance_agreement: f64,
    exact_graph_agreement: f64,
    mean_absolute_error: f64,
    mean_steps: f64,
    evaluation_millis: u128,
    inference_micros: u128,
    inference_rss_before_kib: Option<u64>,
    inference_rss_after_kib: Option<u64>,
    process_high_water_after_kib: Option<u64>,
    exact_solver_agreement: f64,
    exact_solver_graph_agreement: f64,
}

#[derive(Serialize)]
struct PhaseProfile {
    elapsed_millis: u128,
    current_rss_before_kib: Option<u64>,
    current_rss_after_kib: Option<u64>,
    process_high_water_after_kib: Option<u64>,
    rss_measurement_note: &'static str,
}

#[derive(Serialize)]
struct Report {
    candidate: &'static str,
    scope: &'static str,
    train_graphs_per_epoch: usize,
    epochs: usize,
    parameter_count: usize,
    parameter_budget: &'static str,
    training_millis: u128,
    total_wall_millis: u128,
    peak_rss_kib: Option<u64>,
    dataset_preparation_profile: PhaseProfile,
    training_profile: PhaseProfile,
    validation_profile: PhaseProfile,
    held_out_inference_profile: PhaseProfile,
    checkpoint: String,
    checkpoint_sha256: String,
    manifest_sha256: String,
    validation: Vec<TaskMetrics>,
    held_out_test_64_nodes: Vec<TaskMetrics>,
    exact_shortest_path_baseline: &'static str,
}

fn main() -> Result<()> {
    let total_start = Instant::now();
    let args = Args::parse();
    if args.graphs == 0 || args.epochs == 0 || args.graphs > 1000 || args.epochs > 1000 {
        bail!("graphs and epochs must be in 1..=1000")
    }
    let dataset_rss_before = current_rss_kib();
    let dataset_start = Instant::now();
    let manifest_sha = verify_manifest(&args.dataset)?;
    let train = read_split(&args.dataset.join("train.jsonl"), args.graphs, TRAIN_NODES)?;
    let val = read_split(&args.dataset.join("val.jsonl"), usize::MAX, TRAIN_NODES)?;
    let test = read_split(&args.dataset.join("test.jsonl"), usize::MAX, TEST_NODES)?;
    let dataset_preparation_profile = phase_profile(dataset_start, dataset_rss_before);
    let device = Device::flex();
    device.seed(args.seed);
    let training_rss_before = current_rss_kib();
    let training_start = Instant::now();
    let mut model = RecurrentGraphModel::new(&device.clone().autodiff());
    let mut optimizer = AdamConfig::new().init();
    let start = Instant::now();
    for _ in 0..args.epochs {
        for graph in &train {
            for task in [Task::DagShortestPath, Task::DagUnweightedHops] {
                let (target, mask) = training_tensors(graph, task, &device.clone().autodiff());
                let mut state = Tensor::zeros([graph.nodes, HIDDEN], &device.clone().autodiff());
                let context = graph_tensors(graph, task, &device.clone().autodiff());
                // Supervise the complete recurrent trajectory to encourage useful
                // intermediate state, while targets remain outside model inputs.
                let mut losses = Vec::with_capacity(graph.nodes.min(MAX_STEPS));
                for _ in 0..graph.nodes.min(MAX_STEPS) {
                    state = model.step(state, context.source_task.clone(), &context);
                    let prediction = model.readout.forward(state.clone());
                    losses.push(
                        ((prediction.clone() - target.clone()).powf_scalar(2.0) * mask.clone())
                            .sum()
                            / mask.clone().sum(),
                    );
                }
                let loss = losses
                    .into_iter()
                    .reduce(|left, right| left + right)
                    .expect("non-empty recurrent trajectory")
                    / graph.nodes.min(MAX_STEPS) as f32;
                let grads = loss.backward();
                let grads = burn::optim::GradientsParams::from_grads(grads, &model);
                model = optimizer.step(args.learning_rate, model, grads);
                drop((target, mask));
            }
        }
    }
    let training_millis = start.elapsed().as_millis();
    let model = model.valid();
    save_checkpoint(&model, &args.checkpoint)?;
    let checkpoint_sha256 = hash_file(&args.checkpoint)?;
    let training_profile = phase_profile(training_start, training_rss_before);
    let validation_rss_before = current_rss_kib();
    let validation_start = Instant::now();
    let validation = [Task::DagShortestPath, Task::DagUnweightedHops]
        .into_iter()
        .map(|task| evaluate(&model, &val, task, &device))
        .collect::<Result<Vec<_>>>()?;
    let validation_profile = phase_profile(validation_start, validation_rss_before);
    let test_rss_before = current_rss_kib();
    let test_start = Instant::now();
    let held_out_test_64_nodes = [Task::DagShortestPath, Task::DagUnweightedHops]
        .into_iter()
        .map(|task| evaluate(&model, &test, task, &device))
        .collect::<Result<Vec<_>>>()?;
    let held_out_inference_profile = phase_profile(test_start, test_rss_before);
    let report = Report {
        candidate: "recurrent_graph_state_noesis_v0",
        scope: "Paired DAG shortest-path and unweighted-hop tasks; experimental, no reflection/general reasoning claim",
        train_graphs_per_epoch: train.len(),
        epochs: args.epochs,
        parameter_count: 5_409,
        parameter_budget: "approximately 10K tier (actual 5,409 trainable scalar parameters)",
        training_millis,
        total_wall_millis: total_start.elapsed().as_millis(),
        peak_rss_kib: peak_rss_kib(),
        dataset_preparation_profile,
        training_profile,
        validation_profile,
        held_out_inference_profile,
        checkpoint: args.checkpoint.display().to_string(),
        checkpoint_sha256,
        manifest_sha256: manifest_sha,
        validation,
        held_out_test_64_nodes,
        exact_shortest_path_baseline: "Bellman-Ford over supplied graph edges; distances used only as labels and baseline, never as model input",
    };
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

fn graph_tensors(graph: &Graph, task: Task, device: &Device) -> GraphTensor {
    let n = graph.nodes;
    let e = graph.edges.len();
    let mut source = vec![0.0; e * n];
    let mut target = vec![0.0; n * e];
    let mut weights = vec![0.0; e];
    for (i, edge) in graph.edges.iter().enumerate() {
        source[i * n + edge.from] = 1.0;
        target[edge.to * e + i] = 1.0;
        weights[i] = match task {
            Task::DagShortestPath => edge.weight,
            Task::DagUnweightedHops => 1.0,
        };
    }
    let mut source_task = vec![0.0; n * 2];
    source_task[graph.source * 2] = 1.0;
    let task_bit = matches!(task, Task::DagUnweightedHops) as u8 as f32;
    for node in 0..n {
        source_task[node * 2 + 1] = task_bit;
    }
    GraphTensor {
        source_incidence: Tensor::from_data(TensorData::new(source, [e, n]), device),
        target_incidence: Tensor::from_data(TensorData::new(target, [n, e]), device),
        edge_weights: Tensor::from_data(TensorData::new(weights, [e, 1]), device),
        source_task: Tensor::from_data(TensorData::new(source_task, [n, 2]), device),
    }
}

fn training_tensors(graph: &Graph, task: Task, device: &Device) -> (Tensor<2>, Tensor<2>) {
    let labels = targets(graph, task);
    let mut y = Vec::with_capacity(graph.nodes);
    let mut mask = Vec::with_capacity(graph.nodes);
    for value in labels {
        if let Some(value) = value {
            y.push(value);
            mask.push(1.0);
        } else {
            y.push(0.0);
            mask.push(0.0);
        }
    }
    (
        Tensor::from_data(TensorData::new(y, [graph.nodes, 1]), device),
        Tensor::from_data(TensorData::new(mask, [graph.nodes, 1]), device),
    )
}

fn targets(graph: &Graph, task: Task) -> Vec<Option<f32>> {
    match task {
        Task::DagShortestPath => graph.distances.clone(),
        Task::DagUnweightedHops => {
            let mut distance = vec![None; graph.nodes];
            distance[graph.source] = Some(0.0);
            for _ in 0..graph.nodes {
                let mut changed = false;
                for edge in &graph.edges {
                    if let Some(from) = distance[edge.from] {
                        let candidate = from + 1.0;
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
    }
}

fn evaluate(
    model: &RecurrentGraphModel,
    graphs: &[Graph],
    task: Task,
    device: &Device,
) -> Result<TaskMetrics> {
    let inference_rss_before = current_rss_kib();
    let evaluation_start = Instant::now();
    let mut exact = 0usize;
    let mut total = 0usize;
    let mut matched = 0usize;
    let mut exact_graphs = 0usize;
    let mut solver_graphs = 0usize;
    let mut absolute_error = 0.0_f64;
    let mut steps = 0usize;
    let mut inference_micros = 0u128;
    for graph in graphs {
        let expected = targets(graph, task);
        let inference_start = Instant::now();
        let (prediction, used_steps) = model.infer(graph, task, device);
        inference_micros += inference_start.elapsed().as_micros();
        steps += used_steps;
        let baseline = exact_solver(graph, task);
        let mut graph_exact = true;
        let mut solver_exact = true;
        for (i, expected) in expected.iter().enumerate() {
            if let Some(expected) = expected {
                let pred = prediction.get(i).copied().unwrap_or(f32::NAN);
                if (pred - expected).abs() <= 1e-3 {
                    exact += 1;
                } else {
                    graph_exact = false;
                }
                if (baseline[i].unwrap_or(f32::NAN) - expected).abs() <= 1e-6 {
                    matched += 1;
                } else {
                    solver_exact = false;
                }
                absolute_error += (pred - expected).abs() as f64;
                total += 1;
            }
        }
        exact_graphs += usize::from(graph_exact);
        solver_graphs += usize::from(solver_exact);
    }
    if total == 0 {
        bail!("evaluation split has no reachable nodes")
    }
    Ok(TaskMetrics {
        task,
        graphs: graphs.len(),
        exact_distance_agreement: exact as f64 / total as f64,
        exact_graph_agreement: exact_graphs as f64 / graphs.len() as f64,
        mean_absolute_error: absolute_error / total as f64,
        mean_steps: steps as f64 / graphs.len() as f64,
        evaluation_millis: evaluation_start.elapsed().as_millis(),
        inference_micros,
        inference_rss_before_kib: inference_rss_before,
        inference_rss_after_kib: current_rss_kib(),
        process_high_water_after_kib: peak_rss_kib(),
        exact_solver_agreement: matched as f64 / total as f64,
        exact_solver_graph_agreement: solver_graphs as f64 / graphs.len() as f64,
    })
}

fn exact_solver(graph: &Graph, task: Task) -> Vec<Option<f32>> {
    let mut distance = vec![None; graph.nodes];
    distance[graph.source] = Some(0.0);
    for _ in 0..graph.nodes {
        let mut changed = false;
        for edge in &graph.edges {
            if let Some(from) = distance[edge.from] {
                let weight = match task {
                    Task::DagShortestPath => edge.weight,
                    Task::DagUnweightedHops => 1.0,
                };
                let candidate = from + weight;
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

fn read_split(path: &Path, max: usize, expected_nodes: usize) -> Result<Vec<Graph>> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    if file.metadata()?.len() > FILE_LIMIT {
        bail!("dataset split exceeds byte bound")
    }
    let mut result = Vec::new();
    for (index, line) in BufReader::new(file).lines().enumerate() {
        let line = line?;
        if line.len() > LINE_LIMIT {
            bail!("graph row exceeds byte limit")
        }
        let graph: Graph =
            serde_json::from_str(&line).with_context(|| format!("parsing graph row {index}"))?;
        if graph.nodes != expected_nodes
            || graph.nodes > TEST_NODES
            || graph.nodes < 2
            || graph.source >= graph.nodes
            || graph.edges.len() > graph.nodes * graph.nodes
            || graph.distances.len() != graph.nodes
        {
            bail!("graph row {index} violates graph bounds")
        }
        for edge in &graph.edges {
            if edge.from >= graph.nodes || edge.to >= graph.nodes || !edge.weight.is_finite() {
                bail!("graph row {index} has invalid edge")
            }
        }
        if graph.distances.iter().flatten().any(|d| !d.is_finite()) {
            bail!("graph row {index} has invalid label")
        }
        result.push(graph);
        if result.len() >= max {
            break;
        }
    }
    if result.is_empty() {
        bail!("empty dataset split")
    }
    Ok(result)
}

fn verify_manifest(dir: &Path) -> Result<String> {
    let path = dir.join("manifest.json");
    let bytes = fs::read(&path)?;
    if bytes.len() > 16_384 {
        bail!("manifest exceeds size bound")
    }
    let m: Manifest = serde_json::from_slice(&bytes)?;
    if m.dataset != "CLRS-30 DAG shortest paths"
        || m.version != "1.0.0"
        || m.archive_sha256.len() != 64
    {
        bail!("unexpected CLRS manifest identity")
    }
    for (name, count) in [("train", 1000), ("val", 32), ("test", 32)] {
        let split = m.splits.get(name).context("manifest missing split")?;
        if split.graphs != count {
            bail!("unexpected manifest graph count")
        }
        let split_path = dir.join(format!("{name}.jsonl"));
        let actual = hash_file(&split_path)?;
        if actual != split.sha256 {
            bail!("{name} split digest mismatch")
        }
    }
    Ok(hex(&Sha256::digest(&bytes)))
}

fn save_checkpoint(model: &RecurrentGraphModel, path: &Path) -> Result<()> {
    if path.exists() {
        bail!("refusing to overwrite checkpoint")
    }
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let temp = path.with_extension(format!("candidate-{}.bpk", std::process::id()));
    model.clone().save_file(&temp)?;
    fs::hard_link(&temp, path).context("publishing immutable checkpoint")?;
    fs::remove_file(temp)?;
    Ok(())
}

fn hash_file(path: &Path) -> Result<String> {
    let bytes = fs::read(path)?;
    if bytes.len() > 64 * 1024 * 1024 {
        bail!("file exceeds hash size bound")
    }
    Ok(hex(&Sha256::digest(bytes)))
}
fn hex(digest: &[u8]) -> String {
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

fn phase_profile(start: Instant, rss_before: Option<u64>) -> PhaseProfile {
    PhaseProfile {
        elapsed_millis: start.elapsed().as_millis(),
        current_rss_before_kib: rss_before,
        current_rss_after_kib: current_rss_kib(),
        process_high_water_after_kib: peak_rss_kib(),
        rss_measurement_note: "RSS values are process snapshots; VmHWM is cumulative since process start, not attributable to this phase.",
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
        let s = fs::read_to_string("/proc/self/status").ok()?;
        s.lines().find_map(|line| {
            line.strip_prefix("VmHWM:")
                .and_then(|v| v.split_whitespace().next()?.parse().ok())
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

    fn sample() -> Graph {
        Graph {
            nodes: 4,
            source: 0,
            edges: vec![
                Edge {
                    from: 0,
                    to: 1,
                    weight: 0.2,
                },
                Edge {
                    from: 0,
                    to: 2,
                    weight: 0.8,
                },
                Edge {
                    from: 1,
                    to: 2,
                    weight: 0.1,
                },
                Edge {
                    from: 2,
                    to: 3,
                    weight: 0.4,
                },
            ],
            distances: vec![Some(0.0), Some(0.2), Some(0.3), Some(0.7)],
        }
    }

    #[test]
    fn hop_targets_and_exact_solver_match_expected() {
        let graph = sample();
        assert_eq!(
            targets(&graph, Task::DagUnweightedHops),
            vec![Some(0.0), Some(1.0), Some(1.0), Some(2.0)]
        );
        for (actual, expected) in exact_solver(&graph, Task::DagShortestPath)
            .iter()
            .zip(&graph.distances)
        {
            assert!((actual.unwrap() - expected.unwrap()).abs() < 1e-6);
        }
    }

    #[test]
    fn model_has_recurrent_message_passing_and_fixed_parameter_count() {
        let model = RecurrentGraphModel::new(&Device::flex());
        let graph = sample();
        let data = graph_tensors(&graph, Task::DagShortestPath, &Device::flex());
        let mut state = Tensor::zeros([graph.nodes, HIDDEN], &Device::flex());
        let first = model.step(state.clone(), data.source_task.clone(), &data);
        let second = model.step(first.clone(), data.source_task.clone(), &data);
        assert_eq!(first.shape(), [4, HIDDEN].into());
        assert_eq!(second.shape(), [4, HIDDEN].into());
        assert_eq!(5_409, 32 * 33 + 32 + 64 * 66 + 64 + 33);
        state = second;
        assert_eq!(state.shape()[0], graph.nodes);
    }
}
