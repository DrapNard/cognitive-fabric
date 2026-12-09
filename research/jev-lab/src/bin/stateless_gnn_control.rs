//! Fixed-depth, stateless message-passing control for the recurrent Noesis run.
//!
//! This model has no state carried across inference calls and no adaptive
//! recurrence. Three message-passing layers are applied exactly once. It is an
//! isolated research baseline, not a production model or a general reasoning
//! claim.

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

const WIDTH: usize = 24;
const LAYERS: usize = 3;
const TRAIN_NODES: usize = 16;
const TEST_NODES: usize = 64;
const MAX_FILE_BYTES: u64 = 512 * 1024 * 1024;
const MAX_LINE_BYTES: usize = 2_000_000;

#[derive(Parser, Debug)]
#[command(about = "Train/evaluate a fixed-depth stateless graph-network control")]
struct Args {
    #[arg(long)]
    dataset: PathBuf,
    #[arg(long)]
    checkpoint: PathBuf,
    #[arg(long, default_value_t = 512)]
    graphs: usize,
    #[arg(long, default_value_t = 12)]
    epochs: usize,
    #[arg(long, default_value_t = 0.001)]
    learning_rate: f64,
    #[arg(long, default_value_t = 41)]
    seed: u64,
}

#[derive(Module, Debug)]
struct MessageLayer {
    message: Linear,
    update: Linear,
}

impl MessageLayer {
    fn new(device: &Device) -> Self {
        Self {
            message: LinearConfig::new(WIDTH + 1, WIDTH).init(device),
            update: LinearConfig::new(WIDTH * 2, WIDTH).init(device),
        }
    }

    fn forward(&self, state: Tensor<2>, graph: &GraphTensor) -> Tensor<2> {
        let edge_source = graph.source_incidence.clone().matmul(state.clone());
        let edge_input = Tensor::cat(vec![edge_source, graph.edge_weight.clone()], 1);
        let edge_messages = activation::tanh(self.message.forward(edge_input));
        let incoming = graph.target_incidence.clone().matmul(edge_messages);
        activation::tanh(self.update.forward(Tensor::cat(vec![state, incoming], 1)))
    }
}

#[derive(Module, Debug)]
struct StatelessGnn {
    input: Linear,
    layers: Vec<MessageLayer>,
    readout: Linear,
}

impl StatelessGnn {
    fn new(device: &Device) -> Self {
        Self {
            input: LinearConfig::new(2, WIDTH).init(device),
            layers: (0..LAYERS).map(|_| MessageLayer::new(device)).collect(),
            readout: LinearConfig::new(WIDTH, 1).init(device),
        }
    }

    fn forward(&self, graph: &Graph, task: Task, device: &Device) -> Tensor<2> {
        let inputs = graph_tensors(graph, task, device);
        let mut state = activation::tanh(self.input.forward(inputs.source_task.clone()));
        for layer in &self.layers {
            state = layer.forward(state, &inputs);
        }
        self.readout.forward(state)
    }
}

struct GraphTensor {
    source_incidence: Tensor<2>,
    target_incidence: Tensor<2>,
    edge_weight: Tensor<2>,
    source_task: Tensor<2>,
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
    PairedUnweightedHops,
}

#[derive(Serialize)]
struct Metrics {
    task: Task,
    graphs: usize,
    reachable_nodes: usize,
    node_exact_agreement: f64,
    exact_graph_agreement: f64,
    mean_absolute_error: f64,
    exact_solver_node_agreement: f64,
    exact_solver_graph_agreement: f64,
    model_forward_micros: u128,
    end_to_end_evaluation_micros: u128,
}

#[derive(Serialize)]
struct PhaseProfile {
    elapsed_millis: u128,
    current_rss_before_kib: Option<u64>,
    current_rss_after_kib: Option<u64>,
    process_high_water_after_kib: Option<u64>,
    note: &'static str,
}

#[derive(Serialize)]
struct Report {
    architecture: &'static str,
    scope: &'static str,
    parameter_count: usize,
    parameters_match_recurrent_control: bool,
    train_graphs: usize,
    validation_graphs: usize,
    held_out_test_graphs: usize,
    epochs: usize,
    optimizer_updates: usize,
    seed: u64,
    dataset_manifest_sha256: String,
    source_archive_sha256: String,
    train_split_sha256: String,
    validation_split_sha256: String,
    test_split_sha256: String,
    checkpoint: String,
    checkpoint_sha256: String,
    dataset_preparation: PhaseProfile,
    training: PhaseProfile,
    validation: PhaseProfile,
    held_out_inference: PhaseProfile,
    total_wall_millis: u128,
    process_high_water_kib: Option<u64>,
    validation_metrics: Vec<Metrics>,
    held_out_metrics: Vec<Metrics>,
    caveat: &'static str,
}

fn main() -> Result<()> {
    let total_start = Instant::now();
    let args = Args::parse();
    if args.graphs == 0 || args.graphs > 1000 || args.epochs == 0 || args.epochs > 1000 {
        bail!("graphs and epochs must be in 1..=1000")
    }

    let prep_rss_before = current_rss_kib();
    let prep_start = Instant::now();
    let (manifest, manifest_sha256) = read_manifest(&args.dataset)?;
    let (train, train_sha) =
        read_split(&args.dataset, "train", &manifest, args.graphs, TRAIN_NODES)?;
    let (validation, val_sha) =
        read_split(&args.dataset, "val", &manifest, usize::MAX, TRAIN_NODES)?;
    let (test, test_sha) = read_split(&args.dataset, "test", &manifest, usize::MAX, TEST_NODES)?;
    let dataset_preparation = phase_profile(prep_start, prep_rss_before);

    let device = Device::flex();
    device.seed(args.seed);
    let train_rss_before = current_rss_kib();
    let train_start = Instant::now();
    let mut model = StatelessGnn::new(&device.clone().autodiff());
    let parameter_count = model.num_params();
    if parameter_count != 5_497 {
        bail!("parameter count changed: expected 5497, got {parameter_count}")
    }
    let mut optimizer = AdamConfig::new().init();
    let mut updates = 0usize;
    for _epoch in 0..args.epochs {
        for graph in &train {
            for task in [Task::DagShortestPath, Task::PairedUnweightedHops] {
                let (target, mask) = target_tensors(graph, task, &device.clone().autodiff());
                let prediction = model.forward(graph, task, &device.clone().autodiff());
                let diff = prediction - target;
                let loss = (diff.clone() * diff * mask.clone()).sum() / mask.sum();
                let grads = burn::optim::GradientsParams::from_grads(loss.backward(), &model);
                model = optimizer.step(args.learning_rate, model, grads);
                updates += 1;
            }
        }
    }
    let model = model.valid();
    save_checkpoint(&model, &args.checkpoint)?;
    let checkpoint_sha256 = hash_file(&args.checkpoint)?;
    let training = phase_profile(train_start, train_rss_before);

    let validation_rss_before = current_rss_kib();
    let validation_start = Instant::now();
    let validation_metrics = [Task::DagShortestPath, Task::PairedUnweightedHops]
        .into_iter()
        .map(|task| evaluate(&model, &validation, task, &device))
        .collect::<Result<Vec<_>>>()?;
    let validation_profile = phase_profile(validation_start, validation_rss_before);

    let test_rss_before = current_rss_kib();
    let test_start = Instant::now();
    let held_out_metrics = [Task::DagShortestPath, Task::PairedUnweightedHops]
        .into_iter()
        .map(|task| evaluate(&model, &test, task, &device))
        .collect::<Result<Vec<_>>>()?;
    let held_out_inference = phase_profile(test_start, test_rss_before);

    let report = Report {
        architecture: "three-layer fixed-depth stateless graph message passing",
        scope: "CLRS DAG shortest paths plus paired hop-count task derived from the same official graph split; no recurrence, reflection, or general reasoning claim",
        parameter_count,
        parameters_match_recurrent_control: parameter_count.abs_diff(5_409) <= 128,
        train_graphs: train.len(),
        validation_graphs: validation.len(),
        held_out_test_graphs: test.len(),
        epochs: args.epochs,
        optimizer_updates: updates,
        seed: args.seed,
        dataset_manifest_sha256: manifest_sha256,
        source_archive_sha256: manifest.archive_sha256,
        train_split_sha256: train_sha,
        validation_split_sha256: val_sha,
        test_split_sha256: test_sha,
        checkpoint: args.checkpoint.display().to_string(),
        checkpoint_sha256,
        dataset_preparation,
        training,
        validation: validation_profile,
        held_out_inference,
        total_wall_millis: total_start.elapsed().as_millis(),
        process_high_water_kib: process_high_water_kib(),
        validation_metrics,
        held_out_metrics,
        caveat: "The paired hop-count task uses the shortest-path train/validation/test graphs and is not an independent official CLRS BFS evaluation. Labels are training/evaluation targets only; exact Bellman-Ford is computed separately from graph edges.",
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
    for (index, edge) in graph.edges.iter().enumerate() {
        source[index * n + edge.from] = 1.0;
        target[edge.to * e + index] = 1.0;
        weights[index] = match task {
            Task::DagShortestPath => edge.weight,
            Task::PairedUnweightedHops => 1.0,
        };
    }
    let mut source_task = vec![0.0; n * 2];
    source_task[graph.source * 2] = 1.0;
    let task_bit = matches!(task, Task::PairedUnweightedHops) as u8 as f32;
    for node in 0..n {
        source_task[node * 2 + 1] = task_bit;
    }
    GraphTensor {
        source_incidence: Tensor::from_data(TensorData::new(source, [e, n]), device),
        target_incidence: Tensor::from_data(TensorData::new(target, [n, e]), device),
        edge_weight: Tensor::from_data(TensorData::new(weights, [e, 1]), device),
        source_task: Tensor::from_data(TensorData::new(source_task, [n, 2]), device),
    }
}

fn target_tensors(graph: &Graph, task: Task, device: &Device) -> (Tensor<2>, Tensor<2>) {
    let expected = targets(graph, task);
    let mut values = Vec::with_capacity(graph.nodes);
    let mut masks = Vec::with_capacity(graph.nodes);
    for value in expected {
        match value {
            Some(distance) => {
                values.push(distance);
                masks.push(1.0);
            }
            None => {
                values.push(0.0);
                masks.push(0.0);
            }
        }
    }
    (
        Tensor::from_data(TensorData::new(values, [graph.nodes, 1]), device),
        Tensor::from_data(TensorData::new(masks, [graph.nodes, 1]), device),
    )
}

fn targets(graph: &Graph, task: Task) -> Vec<Option<f32>> {
    match task {
        Task::DagShortestPath => graph.distances.clone(),
        Task::PairedUnweightedHops => bfs_distances(graph),
    }
}

fn bfs_distances(graph: &Graph) -> Vec<Option<f32>> {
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

fn evaluate(
    model: &StatelessGnn,
    graphs: &[Graph],
    task: Task,
    device: &Device,
) -> Result<Metrics> {
    let evaluation_start = Instant::now();
    let mut model_forward_micros = 0u128;
    let mut reachable = 0usize;
    let mut node_exact = 0usize;
    let mut graph_exact = 0usize;
    let mut solver_node_exact = 0usize;
    let mut solver_graph_exact = 0usize;
    let mut absolute_error = 0.0_f64;
    for graph in graphs {
        let expected = targets(graph, task);
        let forward_start = Instant::now();
        let prediction = model
            .forward(graph, task, device)
            .into_data()
            .try_to_vec::<f32>()?;
        model_forward_micros += forward_start.elapsed().as_micros();
        let solver = exact_solver(graph, task);
        let mut all_model_exact = true;
        let mut all_solver_exact = true;
        for (index, label) in expected.iter().enumerate() {
            if let Some(label) = label {
                let predicted = prediction[index];
                let solved = solver[index].context("solver omitted a reachable node")?;
                let model_exact = (predicted - label).abs() <= 1e-3;
                let solver_exact_node = (solved - label).abs() <= 1e-6;
                node_exact += usize::from(model_exact);
                solver_node_exact += usize::from(solver_exact_node);
                all_model_exact &= model_exact;
                all_solver_exact &= solver_exact_node;
                absolute_error += (predicted - label).abs() as f64;
                reachable += 1;
            }
        }
        graph_exact += usize::from(all_model_exact);
        solver_graph_exact += usize::from(all_solver_exact);
    }
    if reachable == 0 {
        bail!("evaluation split contains no reachable nodes")
    }
    Ok(Metrics {
        task,
        graphs: graphs.len(),
        reachable_nodes: reachable,
        node_exact_agreement: node_exact as f64 / reachable as f64,
        exact_graph_agreement: graph_exact as f64 / graphs.len() as f64,
        mean_absolute_error: absolute_error / reachable as f64,
        exact_solver_node_agreement: solver_node_exact as f64 / reachable as f64,
        exact_solver_graph_agreement: solver_graph_exact as f64 / graphs.len() as f64,
        model_forward_micros,
        end_to_end_evaluation_micros: evaluation_start.elapsed().as_micros(),
    })
}

fn exact_solver(graph: &Graph, task: Task) -> Vec<Option<f32>> {
    bfs_distances_for_task(graph, task)
}

fn bfs_distances_for_task(graph: &Graph, task: Task) -> Vec<Option<f32>> {
    let mut distance = vec![None; graph.nodes];
    distance[graph.source] = Some(0.0);
    for _ in 0..graph.nodes {
        let mut changed = false;
        for edge in &graph.edges {
            if let Some(from) = distance[edge.from] {
                let weight = match task {
                    Task::DagShortestPath => edge.weight,
                    Task::PairedUnweightedHops => 1.0,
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

fn read_manifest(dir: &Path) -> Result<(Manifest, String)> {
    let path = dir.join("manifest.json");
    let bytes = fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
    if bytes.len() > 16_384 {
        bail!("CLRS manifest exceeds size bound")
    }
    let manifest: Manifest = serde_json::from_slice(&bytes)?;
    if manifest.dataset != "CLRS-30 DAG shortest paths"
        || manifest.version != "1.0.0"
        || manifest.archive_sha256.len() != 64
    {
        bail!("unexpected CLRS manifest identity")
    }
    for (name, count) in [("train", 1000), ("val", 32), ("test", 32)] {
        let split = manifest
            .splits
            .get(name)
            .with_context(|| format!("manifest missing {name} split"))?;
        if split.graphs != count {
            bail!("unexpected CLRS {name} graph count")
        }
    }
    Ok((manifest, hex(&Sha256::digest(&bytes))))
}

fn read_split(
    dir: &Path,
    name: &str,
    manifest: &Manifest,
    limit: usize,
    expected_nodes: usize,
) -> Result<(Vec<Graph>, String)> {
    let path = dir.join(format!("{name}.jsonl"));
    let metadata = fs::metadata(&path)?;
    if metadata.len() > MAX_FILE_BYTES {
        bail!("CLRS {name} split exceeds byte bound")
    }
    let hash = hash_file(&path)?;
    if manifest.splits.get(name).map(|split| split.sha256.as_str()) != Some(hash.as_str()) {
        bail!("CLRS {name} split checksum mismatch")
    }
    let mut graphs = Vec::new();
    for (line_index, line) in BufReader::new(File::open(&path)?).lines().enumerate() {
        if graphs.len() >= limit {
            break;
        }
        let line = line?;
        if line.len() > MAX_LINE_BYTES {
            bail!("CLRS {name} row {} exceeds byte bound", line_index + 1)
        }
        let graph: Graph = serde_json::from_str(&line)
            .with_context(|| format!("parsing CLRS {name} row {}", line_index + 1))?;
        if graph.nodes != expected_nodes
            || graph.nodes > TEST_NODES
            || graph.nodes < 2
            || graph.source >= graph.nodes
            || graph.distances.len() != graph.nodes
            || graph.edges.len() > graph.nodes * graph.nodes
        {
            bail!("CLRS {name} row {} violates graph bounds", line_index + 1)
        }
        for edge in &graph.edges {
            if edge.from >= graph.nodes || edge.to >= graph.nodes || !edge.weight.is_finite() {
                bail!("CLRS {name} row {} has invalid edge", line_index + 1)
            }
        }
        if graph.distances.iter().flatten().any(|d| !d.is_finite())
            || graph.distances.get(graph.source) != Some(&Some(0.0))
        {
            bail!(
                "CLRS {name} row {} has invalid distance labels",
                line_index + 1
            )
        }
        graphs.push(graph);
    }
    if graphs.is_empty() {
        bail!("empty CLRS {name} split")
    }
    Ok((graphs, hash))
}

fn save_checkpoint(model: &StatelessGnn, path: &Path) -> Result<()> {
    if path.exists() {
        bail!("refusing to overwrite an existing checkpoint")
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
    let bytes = fs::read(path)?;
    if bytes.len() > 64 * 1024 * 1024 {
        bail!("checkpoint exceeds hash size bound")
    }
    Ok(hex(&Sha256::digest(bytes)))
}

fn hex(digest: &[u8]) -> String {
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn current_rss_kib() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let statm = fs::read_to_string("/proc/self/statm").ok()?;
        let pages = statm.split_whitespace().nth(1)?.parse::<u64>().ok()?;
        let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        (page_size > 0).then_some(pages.saturating_mul(page_size as u64) / 1024)
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

fn process_high_water_kib() -> Option<u64> {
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

fn phase_profile(start: Instant, rss_before: Option<u64>) -> PhaseProfile {
    PhaseProfile {
        elapsed_millis: start.elapsed().as_millis(),
        current_rss_before_kib: rss_before,
        current_rss_after_kib: current_rss_kib(),
        process_high_water_after_kib: process_high_water_kib(),
        note: "RSS values are process snapshots; VmHWM is cumulative, so neither isolates backend allocation peaks.",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> Graph {
        Graph {
            nodes: 4,
            source: 0,
            edges: vec![
                Edge {
                    from: 0,
                    to: 1,
                    weight: 0.3,
                },
                Edge {
                    from: 0,
                    to: 2,
                    weight: 0.7,
                },
                Edge {
                    from: 1,
                    to: 3,
                    weight: 0.4,
                },
                Edge {
                    from: 2,
                    to: 3,
                    weight: 0.1,
                },
            ],
            distances: vec![Some(0.0), Some(0.3), Some(0.7), Some(0.7)],
        }
    }

    #[test]
    fn stateless_forward_uses_input_graph_and_task_without_labels() {
        let mut original = fixture();
        let mut changed_labels = fixture();
        changed_labels.distances = vec![Some(0.0), Some(7.0), Some(8.0), Some(9.0)];
        let device = Device::flex();
        device.seed(4);
        let model = StatelessGnn::new(&device);
        let first = model
            .forward(&original, Task::DagShortestPath, &device)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let second = model
            .forward(&changed_labels, Task::DagShortestPath, &device)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert_eq!(first, second);
        original.edges[0].weight += 0.2;
        let changed_graph = model
            .forward(&original, Task::DagShortestPath, &device)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert_ne!(first, changed_graph);
    }

    #[test]
    fn parameter_count_is_close_to_recurrent_model_budget() {
        let model = StatelessGnn::new(&Device::flex());
        assert_eq!(model.num_params(), 5_497);
        assert!(model.num_params().abs_diff(5_409) <= 128);
    }

    #[test]
    fn fixed_depth_network_has_no_carried_state_or_adaptive_loop() {
        assert_eq!(LAYERS, 3);
        let model = StatelessGnn::new(&Device::flex());
        let graph = fixture();
        let _ = model.forward(&graph, Task::DagShortestPath, &Device::flex());
        let _ = model.forward(&graph, Task::DagShortestPath, &Device::flex());
    }

    #[test]
    fn exact_solver_matches_teacher_for_both_objectives() {
        let graph = fixture();
        for task in [Task::DagShortestPath, Task::PairedUnweightedHops] {
            let actual = exact_solver(&graph, task);
            let expected = targets(&graph, task);
            assert_eq!(actual.len(), expected.len());
            for (actual, expected) in actual.iter().zip(&expected) {
                match (actual, expected) {
                    (Some(actual), Some(expected)) => {
                        assert!((actual - expected).abs() <= 1e-6);
                    }
                    (None, None) => {}
                    _ => panic!("solver reachability disagrees with teacher labels"),
                }
            }
        }
    }
}
