//! Offline training experiment for a learned Noesis graph-transition policy.
//!
//! The task is a bounded Bellman-Ford transition prediction problem. Graphs are
//! generated from a documented procedural distribution; held-out evaluation
//! uses larger graph sizes than training. This is a research benchmark slice,
//! not evidence of general reasoning or a production Engine integration.

use anyhow::{bail, Context, Result};
use burn::{
    module::Module,
    nn::{loss::CrossEntropyLossConfig, Linear, LinearConfig, Relu},
    optim::AdamConfig,
    tensor::{Device, Int, Tensor, TensorData},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::Path,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc,
    },
    thread,
    time::Duration,
};

pub mod developer_episode;
pub mod developer_episode_conversion;
pub mod experiment;
pub mod joint_developer_artifact;
pub mod joint_developer_evaluation;
pub mod joint_developer_training;
pub mod noesis_graph_explorer_snapshot;
pub mod noesis_graph_outcome_evaluation;
pub mod noesis_graph_outcome_snapshot;
pub mod noesis_graph_verifier_snapshot;
pub mod noesis_maze_snapshot;
pub mod noesis_pair_evaluation;
pub mod noesis_waypoint_planner_snapshot;
pub mod praxis_maze_evaluation;
pub mod source_pretraining;
pub mod training_resources;
pub use cogfabric_jev_model as jev_model;

const INPUT_WIDTH: usize = 8;
const HIDDEN_WIDTH: usize = 32;
const TRAIN_MIN_NODES: usize = 5;
const TRAIN_MAX_NODES: usize = 10;
const TEST_MIN_NODES: usize = 12;
const TEST_MAX_NODES: usize = 18;
const INFINITY_DISTANCE: f32 = 1.0;
const DISTANCE_CAP: f32 = 1_000_000.0;
const MAX_EXAMPLES: usize = 1_000_000;
const MAX_OPTIMIZER_UPDATES: usize = 20_000;
const MAX_GRAPHS_PER_SPLIT: usize = 10_000;
const MAX_CLRS_LINE_BYTES: usize = 2_000_000;
const MAX_CLRS_SPLIT_BYTES: usize = 512 * 1024 * 1024;

#[derive(Module, Debug)]
struct TransitionPolicy {
    hidden: Linear,
    activation: Relu,
    output: Linear,
}

impl TransitionPolicy {
    fn new(device: &Device) -> Self {
        Self {
            hidden: LinearConfig::new(INPUT_WIDTH, HIDDEN_WIDTH).init(device),
            activation: Relu::new(),
            output: LinearConfig::new(HIDDEN_WIDTH, 2).init(device),
        }
    }

    fn forward(&self, input: Tensor<2>) -> Tensor<2> {
        self.output
            .forward(self.activation.forward(self.hidden.forward(input)))
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TrainConfig {
    pub graph_count: usize,
    pub epochs: usize,
    pub batch_size: usize,
    pub learning_rate: f64,
    pub seed: u64,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            graph_count: 512,
            epochs: 12,
            batch_size: 256,
            learning_rate: 0.003,
            seed: 0x4a45564e4f455349,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Evaluation {
    pub dataset: &'static str,
    pub transition_label_source: &'static str,
    pub seed: u64,
    pub split_seed: u64,
    pub validation_seed: u64,
    pub optimizer: &'static str,
    pub split: &'static str,
    pub graphs: usize,
    pub training_graphs: usize,
    pub min_nodes: usize,
    pub max_nodes: usize,
    pub validation_graphs: usize,
    /// Learned policy accuracy against replay-generated transition labels.
    pub validation_learned_transition_label_accuracy: f64,
    pub validation_exact_distance_agreement: f64,
    pub transitions: usize,
    /// Learned policy accuracy against replay-generated transition labels.
    pub learned_transition_label_accuracy: f64,
    /// Deterministic `candidate < target_distance` baseline; not a model score.
    pub sign_baseline_transition_accuracy: f64,
    pub positive_precision: f64,
    pub positive_recall: f64,
    pub exact_distance_agreement: f64,
    pub exact_solver_distance_agreement: f64,
    pub model_parameters: usize,
    pub training_examples: usize,
    pub epochs: usize,
    pub batch_size: usize,
    pub learning_rate: f64,
    pub model_sha256: String,
    pub dataset_manifest_sha256: Option<String>,
    pub training_micros: u128,
    pub evaluation_micros: u128,
    pub peak_rss_kib: Option<u64>,
    pub input_loading_absolute_peak_rss_kib: Option<u64>,
    pub dataset_preparation_absolute_peak_rss_kib: Option<u64>,
    pub training_absolute_peak_rss_kib: Option<u64>,
    pub evaluation_absolute_peak_rss_kib: Option<u64>,
    pub provider_calls: usize,
    pub caveat: &'static str,
}

#[derive(Clone, Debug, Deserialize)]
struct Edge {
    from: usize,
    to: usize,
    weight: f32,
}

#[derive(Clone, Debug)]
struct Graph {
    nodes: usize,
    edges: Vec<Edge>,
    source: usize,
    expected_distance: Option<Vec<f32>>,
    out_degree: Vec<usize>,
    max_out_degree: usize,
    weight_scale: f32,
}

impl Graph {
    fn new(
        nodes: usize,
        edges: Vec<Edge>,
        source: usize,
        expected_distance: Option<Vec<f32>>,
    ) -> Self {
        let mut out_degree = vec![0; nodes];
        for edge in &edges {
            out_degree[edge.from] += 1;
        }
        let max_out_degree = out_degree.iter().copied().max().unwrap_or(1).max(1);
        let weight_scale = edges
            .iter()
            .map(|edge| edge.weight.abs())
            .fold(1.0_f32, f32::max);
        Self {
            nodes,
            edges,
            source,
            expected_distance,
            out_degree,
            max_out_degree,
            weight_scale,
        }
    }
}

#[derive(Clone, Debug)]
struct Example {
    features: [f32; INPUT_WIDTH],
    target: i32,
    /// Kept outside model inputs for the deterministic sign baseline only.
    transition_margin: f32,
}

#[derive(Clone, Debug)]
struct GraphTransitions {
    graph: Graph,
    examples: Vec<Example>,
    oracle_distance: Vec<f32>,
    exact_solver_matches: bool,
}

#[derive(Deserialize)]
struct ClrsGraph {
    nodes: usize,
    source: usize,
    edges: Vec<Edge>,
    distances: Vec<Option<f32>>,
}

#[derive(Deserialize)]
struct ClrsManifest {
    dataset: String,
    version: String,
    archive_sha256: String,
    splits: std::collections::BTreeMap<String, ClrsSplitManifest>,
}

#[derive(Deserialize)]
struct ClrsSplitManifest {
    graphs: usize,
    sha256: String,
}

#[derive(Clone, Debug)]
struct SplitMetadata {
    dataset: &'static str,
    split: &'static str,
    validation_seed: u64,
    caveat: &'static str,
    dataset_manifest_sha256: Option<String>,
    input_loading_absolute_peak_rss_kib: Option<u64>,
}

#[derive(Clone, Copy)]
struct EvaluationMetadata {
    training_examples: usize,
    epochs: usize,
    seed: u64,
    split_seed: u64,
    dataset: &'static str,
    split: &'static str,
    caveat: &'static str,
}

/// Train the Noesis transition model with reverse-mode autodiff and Adam.
/// Model weights are saved as a backend-independent Burn checkpoint.
pub fn train(config: &TrainConfig, device: Device, output: &Path) -> Result<Evaluation> {
    validate_config(config)?;
    device.seed(config.seed);
    let train_graphs = make_split(
        config.graph_count,
        TRAIN_MIN_NODES,
        TRAIN_MAX_NODES,
        config.seed,
    );
    let test_graphs = make_split(
        (config.graph_count / 4).max(64),
        TEST_MIN_NODES,
        TEST_MAX_NODES,
        config.seed ^ 0x9e3779b97f4a7c15,
    );
    let validation_seed = config.seed ^ 0xd1b54a32d192ed03;
    let validation_graphs = make_split(
        (config.graph_count / 8).max(64),
        TRAIN_MIN_NODES,
        TRAIN_MAX_NODES,
        validation_seed,
    );
    train_splits(
        config,
        device,
        output,
        train_graphs,
        validation_graphs,
        test_graphs,
        SplitMetadata {
            dataset: "jev_generated_bellman_ford_v1",
            split: "held_out_graph_sizes",
            validation_seed,
            caveat: "Procedurally generated DAG shortest-path transition task; not an external benchmark or evidence of general reasoning.",
            dataset_manifest_sha256: None,
            input_loading_absolute_peak_rss_kib: None,
        },
    )
}

/// Train on the official CLRS-30 DAG shortest-path train/eval/test split files.
/// Files are produced by `tools/export_clrs_dag.py` from the upstream TFRecords.
pub fn train_clrs(
    config: &TrainConfig,
    dataset_dir: &Path,
    device: Device,
    output: &Path,
) -> Result<Evaluation> {
    validate_config(config)?;
    device.seed(config.seed);
    let ((manifest_sha256, train_graphs, validation_graphs, test_graphs), input_peak) =
        measure_peak_rss(|| {
            let manifest_sha256 = verify_clrs_manifest(dataset_dir)?;
            let train_graphs =
                read_clrs_split(&dataset_dir.join("train.jsonl"), config.graph_count)?;
            let validation_graphs = read_clrs_split(&dataset_dir.join("val.jsonl"), 32)?;
            let test_graphs = read_clrs_split(&dataset_dir.join("test.jsonl"), 32)?;
            Ok((
                manifest_sha256,
                train_graphs,
                validation_graphs,
                test_graphs,
            ))
        })?;
    train_splits(
        config,
        device,
        output,
        train_graphs,
        validation_graphs,
        test_graphs,
        SplitMetadata {
            dataset: "clrs30_dag_shortest_paths_v1.0.0",
            split: "official_16_node_train_64_node_test",
            validation_seed: 0,
            caveat: "Official CLRS-30 DAG shortest-path split with algorithmically generated graph instances; one task does not establish general cognitive reasoning.",
            dataset_manifest_sha256: Some(manifest_sha256),
            input_loading_absolute_peak_rss_kib: input_peak,
        },
    )
}

fn verify_clrs_manifest(dataset_dir: &Path) -> Result<String> {
    let raw = fs::read(dataset_dir.join("manifest.json"))?;
    if raw.len() > 16_384 {
        bail!("CLRS manifest exceeds its byte bound")
    }
    let manifest: ClrsManifest = serde_json::from_slice(&raw)?;
    if manifest.dataset != "CLRS-30 DAG shortest paths"
        || manifest.version != "1.0.0"
        || !valid_sha256(&manifest.archive_sha256)
    {
        bail!("CLRS manifest identity or archive digest is invalid")
    }
    for (name, expected_count) in [("train", 1000), ("val", 32), ("test", 32)] {
        let split = manifest
            .splits
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("CLRS manifest is missing the {name} split"))?;
        if split.graphs != expected_count || !valid_sha256(&split.sha256) {
            bail!("CLRS {name} split manifest has invalid metadata")
        }
        let path = dataset_dir.join(format!("{name}.jsonl"));
        let mut file = fs::File::open(&path)
            .with_context(|| format!("opening CLRS split {}", path.display()))?;
        if file.metadata()?.len() > MAX_CLRS_SPLIT_BYTES as u64 {
            bail!("CLRS {name} split exceeds its file size bound")
        }
        let mut digest = Sha256::new();
        std::io::copy(&mut file, &mut DigestWriter(&mut digest))?;
        let actual = format!("{:x}", digest.finalize());
        if actual != split.sha256 {
            bail!("CLRS {name} split digest does not match its manifest")
        }
    }
    Ok(format!("{:x}", Sha256::digest(&raw)))
}

fn sha256_file(path: &Path) -> Result<String> {
    let mut file = fs::File::open(path)?;
    if file.metadata()?.len() > 64 * 1024 * 1024 {
        bail!("Candidate checkpoint exceeds its hash bound")
    }
    let mut digest = Sha256::new();
    std::io::copy(&mut file, &mut DigestWriter(&mut digest))?;
    Ok(format!("{:x}", digest.finalize()))
}

struct DigestWriter<'a>(&'a mut Sha256);

impl std::io::Write for DigestWriter<'_> {
    fn write(&mut self, buffer: &[u8]) -> std::io::Result<usize> {
        self.0.update(buffer);
        Ok(buffer.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn valid_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn train_splits(
    config: &TrainConfig,
    device: Device,
    output: &Path,
    train_graphs: Vec<Graph>,
    validation_graphs: Vec<Graph>,
    test_graphs: Vec<Graph>,
    metadata: SplitMetadata,
) -> Result<Evaluation> {
    let ((train_examples, test_examples, validation_examples), dataset_preparation_peak) =
        measure_peak_rss(|| {
            Ok((
                transitions(&train_graphs)?,
                transitions(&test_graphs)?,
                transitions(&validation_graphs)?,
            ))
        })?;
    let example_count = train_examples
        .iter()
        .map(|graph| graph.examples.len())
        .sum::<usize>();
    if example_count == 0 || example_count > MAX_EXAMPLES {
        bail!("Generated Noesis dataset exceeds its example bound")
    }
    let update_count = example_count.div_ceil(config.batch_size) * config.epochs;
    if update_count > MAX_OPTIMIZER_UPDATES {
        bail!("Training configuration exceeds the optimizer-update budget")
    }

    let ((model, training_micros), training_peak) = measure_peak_rss(|| {
        let train_device = device.clone().autodiff();
        let mut model = TransitionPolicy::new(&train_device);
        let mut optimizer = AdamConfig::new().init();
        let loss = CrossEntropyLossConfig::new()
            .with_weights(Some(vec![1.0, 8.0]))
            .init(&train_device);
        let started = std::time::Instant::now();

        let mut flat = train_examples
            .iter()
            .flat_map(|graph| graph.examples.iter().cloned())
            .collect::<Vec<_>>();
        let mut shuffle = config.seed.max(1);
        for _epoch in 0..config.epochs {
            deterministic_shuffle(&mut flat, &mut shuffle);
            for batch in flat.chunks(config.batch_size) {
                let (inputs, targets) = tensors(batch, &train_device);
                let logits = model.forward(inputs);
                let loss_value = loss.forward(logits, targets).mean();
                let grads = loss_value.backward();
                let grads = burn::optim::GradientsParams::from_grads(grads, &model);
                model = optimizer.step(config.learning_rate, model, grads);
            }
        }
        let training_micros = started.elapsed().as_micros();
        let model = model.valid();
        if let Some(parent) = output.parent().filter(|path| !path.as_os_str().is_empty()) {
            fs::create_dir_all(parent)?;
        }
        publish_checkpoint(&model, output)?;
        Ok((model, training_micros))
    })?;

    let ((validation_report, report, evaluation_micros), evaluation_peak) =
        measure_peak_rss(|| {
            let evaluation_started = std::time::Instant::now();
            let validation_metadata = EvaluationMetadata {
                training_examples: example_count,
                epochs: config.epochs,
                seed: config.seed,
                split_seed: metadata.validation_seed,
                dataset: metadata.dataset,
                split: metadata.split,
                caveat: metadata.caveat,
            };
            let validation_report =
                evaluate(&model, &validation_examples, &device, validation_metadata)?;
            let test_metadata = EvaluationMetadata {
                split_seed: if metadata.dataset.starts_with("clrs30_") {
                    0
                } else {
                    config.seed ^ 0x9e3779b97f4a7c15
                },
                ..validation_metadata
            };
            let report = evaluate(&model, &test_examples, &device, test_metadata)?;
            Ok((
                validation_report,
                report,
                evaluation_started.elapsed().as_micros(),
            ))
        })?;
    let mut report = Evaluation {
        training_micros,
        evaluation_micros,
        peak_rss_kib: peak_rss_kib(),
        validation_graphs: validation_report.graphs,
        validation_learned_transition_label_accuracy: validation_report
            .learned_transition_label_accuracy,
        validation_exact_distance_agreement: validation_report.exact_distance_agreement,
        training_graphs: train_graphs.len(),
        split_seed: if metadata.dataset.starts_with("clrs30_") {
            0
        } else {
            config.seed ^ 0x9e3779b97f4a7c15
        },
        validation_seed: metadata.validation_seed,
        batch_size: config.batch_size,
        learning_rate: config.learning_rate,
        model_sha256: sha256_file(&output.with_extension("bpk"))?,
        dataset_manifest_sha256: metadata.dataset_manifest_sha256,
        input_loading_absolute_peak_rss_kib: metadata.input_loading_absolute_peak_rss_kib,
        dataset_preparation_absolute_peak_rss_kib: dataset_preparation_peak,
        training_absolute_peak_rss_kib: training_peak,
        evaluation_absolute_peak_rss_kib: evaluation_peak,
        ..report
    };
    report.caveat = metadata.caveat;
    Ok(report)
}

fn read_clrs_split(path: &Path, limit: usize) -> Result<Vec<Graph>> {
    if !(1..=MAX_GRAPHS_PER_SPLIT).contains(&limit) {
        bail!("Requested CLRS graph count is outside its bound")
    }
    let file =
        fs::File::open(path).with_context(|| format!("opening CLRS split {}", path.display()))?;
    let mut graphs = Vec::new();
    let mut bytes = 0usize;
    for (line_number, line) in std::io::BufRead::lines(std::io::BufReader::new(file)).enumerate() {
        if graphs.len() == limit {
            break;
        }
        let line = line?;
        bytes = bytes.saturating_add(line.len());
        if line.len() > MAX_CLRS_LINE_BYTES || bytes > MAX_CLRS_SPLIT_BYTES {
            bail!("CLRS split exceeds its input byte bounds")
        }
        let sample: ClrsGraph = serde_json::from_str(&line)
            .with_context(|| format!("parsing CLRS split line {}", line_number + 1))?;
        if !(2..=64).contains(&sample.nodes)
            || sample.source >= sample.nodes
            || sample.distances.len() != sample.nodes
            || sample.edges.len() > sample.nodes * sample.nodes
        {
            bail!("CLRS graph dimensions are outside the supported bounds")
        }
        let distances = sample
            .distances
            .into_iter()
            .map(|value| match value {
                Some(distance) if distance.is_finite() && distance >= 0.0 => Ok(distance),
                None => Ok(DISTANCE_CAP),
                _ => bail!("CLRS oracle distance is invalid"),
            })
            .collect::<Result<Vec<_>>>()?;
        if distances[sample.source] != 0.0
            || sample.edges.iter().any(|edge| {
                edge.from >= sample.nodes
                    || edge.to >= sample.nodes
                    || edge.from == edge.to
                    || !edge.weight.is_finite()
                    || !(0.0..=2.0).contains(&edge.weight)
            })
        {
            bail!("CLRS graph has invalid source, edge or weight values")
        }
        graphs.push(Graph::new(
            sample.nodes,
            sample.edges,
            sample.source,
            Some(distances),
        ));
    }
    if graphs.len() != limit {
        bail!("CLRS split has fewer graphs than requested")
    }
    Ok(graphs)
}

/// Load an independently trained model and infer whether each candidate edge
/// relaxes the current graph distances. The numeric verifier remains separate.
pub fn load_and_predict(
    path: &Path,
    features: &[[f32; INPUT_WIDTH]],
    device: Device,
) -> Result<Vec<bool>> {
    if features.is_empty() || features.len() > MAX_EXAMPLES {
        bail!("Noesis candidate batch is outside the configured limit")
    }
    if features
        .iter()
        .flatten()
        .any(|value| !value.is_finite() || value.abs() > 2.0)
    {
        bail!("Noesis candidate contains a non-finite or out-of-range feature")
    }
    validate_checkpoint(&path.with_extension("bpk"))?;
    let model = TransitionPolicy::new(&device).try_load_file(path)?;
    let rows = features
        .iter()
        .flat_map(|row| row.iter().copied())
        .collect::<Vec<_>>();
    let input = Tensor::<2>::from_data(
        TensorData::new(rows, [features.len(), INPUT_WIDTH]),
        &device,
    );
    let logits = model.forward(input).into_data().try_to_vec::<f32>()?;
    Ok(logits
        .chunks_exact(2)
        .map(|pair| pair[1] > pair[0])
        .collect())
}

fn validate_config(config: &TrainConfig) -> Result<()> {
    if !(64..=10_000).contains(&config.graph_count)
        || !(1..=1_000).contains(&config.epochs)
        || !(8..=4096).contains(&config.batch_size)
        || !config.learning_rate.is_finite()
        || !(0.000001..=0.1).contains(&config.learning_rate)
    {
        bail!("Training bounds are invalid")
    }
    Ok(())
}

fn make_split(count: usize, min_nodes: usize, max_nodes: usize, seed: u64) -> Vec<Graph> {
    let mut rng = seed.max(1);
    (0..count)
        .map(|_| {
            let nodes = min_nodes + (next_u64(&mut rng) as usize % (max_nodes - min_nodes + 1));
            let mut edges = Vec::new();
            // A chain guarantees reachability; additional forward edges make
            // multiple paths and varied transition sequences.
            for from in 0..nodes - 1 {
                edges.push(Edge {
                    from,
                    to: from + 1,
                    weight: 1.0 + (next_u64(&mut rng) % 9) as f32,
                });
            }
            for from in 0..nodes {
                for to in from + 2..nodes {
                    if next_u64(&mut rng) % 100 < 34 {
                        edges.push(Edge {
                            from,
                            to,
                            weight: 1.0 + (next_u64(&mut rng) % 9) as f32,
                        });
                    }
                }
            }
            Graph::new(nodes, edges, 0, None)
        })
        .collect()
}

fn transitions(graphs: &[Graph]) -> Result<Vec<GraphTransitions>> {
    let mut output = Vec::with_capacity(graphs.len());
    let mut total = 0usize;
    for graph in graphs {
        let mut distances = vec![DISTANCE_CAP; graph.nodes];
        distances[graph.source] = 0.0;
        let mut examples = Vec::new();
        for iteration in 0..graph.nodes {
            let mut next = distances.clone();
            for edge in &graph.edges {
                let candidate = (distances[edge.from] + edge.weight).min(DISTANCE_CAP);
                let transition_margin = distances[edge.to] - candidate;
                let target = usize::from(transition_margin > 0.0);
                examples.push(Example {
                    features: features(graph, edge, &distances, iteration),
                    target: target as i32,
                    transition_margin,
                });
                if target == 1 {
                    next[edge.to] = next[edge.to].min(candidate);
                }
            }
            if next == distances {
                break;
            }
            distances = next;
        }
        total = total.saturating_add(examples.len());
        if total > MAX_EXAMPLES {
            bail!("Procedural graph split exceeds the example bound")
        }
        let expected = graph
            .expected_distance
            .clone()
            .unwrap_or_else(|| distances.clone());
        let exact_solver_matches = distances
            .iter()
            .zip(&expected)
            .all(|(actual, target)| (actual - target).abs() <= 1e-4);
        output.push(GraphTransitions {
            graph: graph.clone(),
            examples,
            oracle_distance: expected,
            exact_solver_matches,
        });
    }
    Ok(output)
}

fn features(graph: &Graph, edge: &Edge, distances: &[f32], iteration: usize) -> [f32; INPUT_WIDTH] {
    let weight_scale = graph.weight_scale;
    let scale = (graph.nodes as f32 * weight_scale).max(1.0);
    let degree = graph.out_degree[edge.from] as f32;
    let max_degree = graph.max_out_degree as f32;
    [
        normalized_distance(distances[edge.from], scale),
        edge.weight / weight_scale,
        normalized_distance(distances[edge.to], scale),
        if distances[edge.from] < DISTANCE_CAP {
            1.0
        } else {
            0.0
        },
        edge.from as f32 / graph.nodes.max(1) as f32,
        if edge.to + 1 == graph.nodes { 1.0 } else { 0.0 },
        (degree / max_degree).clamp(0.0, 1.0),
        iteration as f32 / graph.nodes.max(1) as f32,
    ]
}

fn normalized_distance(distance: f32, scale: f32) -> f32 {
    if distance >= DISTANCE_CAP {
        INFINITY_DISTANCE
    } else {
        (distance / scale).clamp(0.0, 1.0)
    }
}

fn tensors(batch: &[Example], device: &Device) -> (Tensor<2>, Tensor<1, Int>) {
    let inputs = batch
        .iter()
        .flat_map(|item| item.features)
        .collect::<Vec<_>>();
    let targets = batch.iter().map(|item| item.target).collect::<Vec<_>>();
    (
        Tensor::from_data(TensorData::new(inputs, [batch.len(), INPUT_WIDTH]), device),
        Tensor::from_data(TensorData::new(targets, [batch.len()]), device),
    )
}

fn evaluate(
    model: &TransitionPolicy,
    graphs: &[GraphTransitions],
    device: &Device,
    metadata: EvaluationMetadata,
) -> Result<Evaluation> {
    let mut total = 0usize;
    let mut correct = 0usize;
    let mut sign_baseline_correct = 0usize;
    let mut tp = 0usize;
    let mut fp = 0usize;
    let mut positives = 0usize;
    let mut exact = 0usize;
    let mut exact_solver = 0usize;
    for graph in graphs {
        let examples = &graph.examples;
        let mut predicted = vec![DISTANCE_CAP; graph.graph.nodes];
        predicted[graph.graph.source] = 0.0;
        let mut relaxed = false;
        for (index, batch) in examples.chunks(4096).enumerate() {
            let (input, _) = tensors(batch, device);
            let logits = model.forward(input).into_data().try_to_vec::<f32>()?;
            for (offset, (sample, pair)) in batch.iter().zip(logits.chunks_exact(2)).enumerate() {
                let prediction = usize::from(pair[1] > pair[0]);
                let actual = sample.target as usize;
                let sign_baseline_prediction = usize::from(sample.transition_margin > 0.0);
                total += 1;
                correct += usize::from(prediction == actual);
                sign_baseline_correct += usize::from(sign_baseline_prediction == actual);
                positives += actual;
                tp += usize::from(prediction == 1 && actual == 1);
                fp += usize::from(prediction == 1 && actual == 0);
                // A fixed feature sequence is replayed over the graph below;
                // the classifier is measured on transition labels here.
                let _ = (index, offset);
            }
        }
        // Evaluate final shortest-path distance agreement by replaying the
        // learned classifier at each bounded Bellman-Ford round.
        for iteration in 0..graph.graph.nodes {
            let previous = predicted.clone();
            let round_features = graph
                .graph
                .edges
                .iter()
                .map(|edge| features(&graph.graph, edge, &previous, iteration))
                .collect::<Vec<_>>();
            let round_predictions = predict_batch(model, &round_features, device)?;
            for (edge, should_relax) in graph.graph.edges.iter().zip(round_predictions) {
                if should_relax && previous[edge.from] < DISTANCE_CAP {
                    let candidate = previous[edge.from] + edge.weight;
                    if candidate < predicted[edge.to] {
                        predicted[edge.to] = candidate;
                        relaxed = true;
                    }
                }
            }
            if !relaxed || predicted == previous {
                break;
            }
            relaxed = false;
        }
        if distances_match(&predicted, &graph.oracle_distance) {
            exact += 1;
        }
        exact_solver += usize::from(graph.exact_solver_matches);
    }
    let nodes = graphs
        .iter()
        .map(|graph| graph.graph.nodes)
        .collect::<Vec<_>>();
    let parameter_count = model.num_params();
    Ok(Evaluation {
        dataset: metadata.dataset,
        transition_label_source: "locally_replayed_bellman_ford_on_graph_inputs",
        seed: metadata.seed,
        split_seed: metadata.split_seed,
        validation_seed: 0,
        optimizer: "Adam",
        split: metadata.split,
        graphs: graphs.len(),
        training_graphs: 0,
        min_nodes: *nodes.iter().min().unwrap_or(&0),
        max_nodes: *nodes.iter().max().unwrap_or(&0),
        validation_graphs: 0,
        validation_learned_transition_label_accuracy: 0.0,
        validation_exact_distance_agreement: 0.0,
        transitions: total,
        learned_transition_label_accuracy: ratio(correct, total),
        sign_baseline_transition_accuracy: ratio(sign_baseline_correct, total),
        positive_precision: ratio(tp, tp + fp),
        positive_recall: ratio(tp, positives),
        exact_distance_agreement: ratio(exact, graphs.len()),
        exact_solver_distance_agreement: ratio(exact_solver, graphs.len()),
        model_parameters: parameter_count,
        training_examples: metadata.training_examples,
        epochs: metadata.epochs,
        batch_size: 0,
        learning_rate: 0.0,
        model_sha256: String::new(),
        dataset_manifest_sha256: None,
        training_micros: 0,
        evaluation_micros: 0,
        peak_rss_kib: None,
        input_loading_absolute_peak_rss_kib: None,
        dataset_preparation_absolute_peak_rss_kib: None,
        training_absolute_peak_rss_kib: None,
        evaluation_absolute_peak_rss_kib: None,
        provider_calls: 0,
        caveat: metadata.caveat,
    })
}

fn predict_batch(
    model: &TransitionPolicy,
    features: &[[f32; INPUT_WIDTH]],
    device: &Device,
) -> Result<Vec<bool>> {
    if features.is_empty() {
        return Ok(Vec::new());
    }
    let values = features
        .iter()
        .flat_map(|row| row.iter().copied())
        .collect::<Vec<_>>();
    let input = Tensor::<2>::from_data(
        TensorData::new(values, [features.len(), INPUT_WIDTH]),
        device,
    );
    let logits = model.forward(input).into_data().try_to_vec::<f32>()?;
    Ok(logits
        .chunks_exact(2)
        .map(|pair| pair[1] > pair[0])
        .collect())
}

fn deterministic_shuffle<T>(items: &mut [T], rng: &mut u64) {
    for index in (1..items.len()).rev() {
        let other = next_u64(rng) as usize % (index + 1);
        items.swap(index, other);
    }
}

fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut value = *state;
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d049bb133111eb);
    value ^ (value >> 31)
}

fn ratio(numerator: usize, denominator: usize) -> f64 {
    numerator as f64 / denominator.max(1) as f64
}

fn distances_match(left: &[f32], right: &[f32]) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right)
            .all(|(actual, expected)| (actual - expected).abs() <= 1e-4)
}

#[cfg(target_os = "linux")]
fn peak_rss_kib() -> Option<u64> {
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::zeroed();
    // getrusage fills the complete struct when it returns success.
    if unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) } != 0 {
        return None;
    }
    let usage = unsafe { usage.assume_init() };
    u64::try_from(usage.ru_maxrss).ok()
}

#[cfg(not(target_os = "linux"))]
fn peak_rss_kib() -> Option<u64> {
    None
}

/// Sample peak process RSS for a bounded synchronous operation on Linux.
///
/// The returned absolute KiB value includes the caller's resident baseline and
/// may miss peaks shorter than the 2 ms sampling interval. Other platforms
/// return `None`; unavailable telemetry never fabricates a value or blocks the
/// operation.
pub fn measure_peak_rss<T>(operation: impl FnOnce() -> Result<T>) -> Result<(T, Option<u64>)> {
    let sampler = ProcessRssSampler::start();
    let result = operation();
    let sampled_peak = sampler.finish();
    result.map(|value| (value, sampled_peak))
}

/// Best-effort absolute RSS sampler for one process phase. `finish` returns
/// `None` when `/proc` is unavailable or the monitor thread could not start.
/// Samples can miss sub-2-ms peaks and exclude accelerator allocations outside
/// process RAM.
pub struct ProcessRssSampler {
    #[cfg(target_os = "linux")]
    running: Arc<AtomicBool>,
    #[cfg(target_os = "linux")]
    peak: Arc<AtomicU64>,
    #[cfg(target_os = "linux")]
    worker: Option<thread::JoinHandle<()>>,
}

impl ProcessRssSampler {
    pub fn start() -> Self {
        #[cfg(target_os = "linux")]
        {
            let running = Arc::new(AtomicBool::new(true));
            let peak = Arc::new(AtomicU64::new(current_rss_kib().unwrap_or(0)));
            let worker_running = Arc::clone(&running);
            let worker_peak = Arc::clone(&peak);
            let worker = thread::Builder::new()
                .name("cgf-process-rss-sampler".into())
                .spawn(move || {
                    while worker_running.load(Ordering::Relaxed) {
                        if let Some(rss) = current_rss_kib() {
                            worker_peak.fetch_max(rss, Ordering::Relaxed);
                        }
                        thread::sleep(Duration::from_millis(2));
                    }
                    if let Some(rss) = current_rss_kib() {
                        worker_peak.fetch_max(rss, Ordering::Relaxed);
                    }
                })
                .ok();
            Self {
                running,
                peak,
                worker,
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            Self {}
        }
    }

    pub fn finish(mut self) -> Option<u64> {
        #[cfg(target_os = "linux")]
        {
            self.running.store(false, Ordering::Relaxed);
            let worker_started = if let Some(worker) = self.worker.take() {
                worker.join().is_ok()
            } else {
                false
            };
            if !worker_started {
                return None;
            }
            match self.peak.load(Ordering::Relaxed) {
                0 => None,
                value => Some(value),
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            None
        }
    }
}

#[cfg(target_os = "linux")]
impl Drop for ProcessRssSampler {
    fn drop(&mut self) {
        self.running.store(false, Ordering::Relaxed);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

#[cfg(target_os = "linux")]
fn current_rss_kib() -> Option<u64> {
    let statm = fs::read_to_string("/proc/self/statm").ok()?;
    let resident_pages = statm.split_whitespace().nth(1)?.parse::<u64>().ok()?;
    let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if page_size <= 0 {
        return None;
    }
    Some(resident_pages.saturating_mul(page_size as u64) / 1024)
}

#[cfg(test)]
mod process_rss_tests {
    use super::{measure_peak_rss, ProcessRssSampler};

    #[test]
    fn rss_measurement_preserves_results_and_returns_only_available_telemetry() {
        let (value, peak) = measure_peak_rss(|| Ok::<_, anyhow::Error>(17)).unwrap();
        assert_eq!(value, 17);
        #[cfg(target_os = "linux")]
        if std::path::Path::new("/proc/self/statm").exists() {
            assert!(peak.is_some());
        }
        #[cfg(not(target_os = "linux"))]
        assert!(peak.is_none());

        assert!(measure_peak_rss::<()>(|| Err(anyhow::anyhow!("fixture failure"))).is_err());
    }

    #[test]
    fn sampler_can_be_started_and_finished_without_affecting_the_caller() {
        let _sample = ProcessRssSampler::start().finish();
    }
}

/// Reject model artifacts that are not regular files or exceed the bounded checkpoint size.
pub fn validate_checkpoint(path: &Path) -> Result<()> {
    let metadata = fs::symlink_metadata(path)?;
    if !metadata.file_type().is_file() || metadata.len() > 64 * 1024 * 1024 {
        bail!("Noesis checkpoint must be a regular file under 64 MiB")
    }
    Ok(())
}

fn publish_checkpoint(model: &TransitionPolicy, output: &Path) -> Result<()> {
    let destination = output.with_extension("bpk");
    if destination.exists() {
        bail!("Refusing to overwrite an existing Noesis checkpoint")
    }
    let parent = destination
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let name = destination
        .file_name()
        .and_then(|value| value.to_str())
        .context("Noesis checkpoint filename is not valid UTF-8")?;
    let temporary = parent.join(format!(".{name}.candidate-{}.bpk", uuid::Uuid::new_v4()));
    let temporary_result = (|| -> Result<()> {
        model.clone().save_file(&temporary)?;
        validate_checkpoint(&temporary)?;
        fs::hard_link(&temporary, &destination)
            .context("publishing immutable Noesis checkpoint")?;
        fs::remove_file(&temporary)?;
        Ok(())
    })();
    if temporary_result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    temporary_result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_splits_are_deterministic_and_hold_out_larger_graph_sizes() {
        let train_a = make_split(12, TRAIN_MIN_NODES, TRAIN_MAX_NODES, 7);
        let train_b = make_split(12, TRAIN_MIN_NODES, TRAIN_MAX_NODES, 7);
        let held_out = make_split(12, TEST_MIN_NODES, TEST_MAX_NODES, 8);
        assert_eq!(train_a[0].nodes, train_b[0].nodes);
        assert_eq!(train_a[0].edges.len(), train_b[0].edges.len());
        assert!(train_a.iter().all(|graph| (5..=10).contains(&graph.nodes)));
        assert!(held_out
            .iter()
            .all(|graph| (12..=18).contains(&graph.nodes)));
    }

    #[test]
    fn learned_inputs_exclude_candidate_and_margin_and_use_current_iteration() {
        let graph = Graph::new(
            4,
            vec![
                Edge {
                    from: 0,
                    to: 3,
                    weight: 2.0,
                },
                Edge {
                    from: 0,
                    to: 1,
                    weight: 5.0,
                },
            ],
            0,
            None,
        );
        let distances = [2.0, 8.0, 7.0, 9.0];
        let first_round = features(&graph, &graph.edges[0], &distances, 0);
        let third_round = features(&graph, &graph.edges[0], &distances, 2);

        // Inputs contain source/target operands and graph structure, but not
        // the computed candidate or candidate-minus-target margin.
        assert_eq!(first_round, [0.1, 0.4, 0.45, 1.0, 0.0, 1.0, 1.0, 0.0]);
        assert_eq!(third_round[7], 0.5);
        assert_ne!(first_round, third_round);
    }

    #[test]
    fn deterministic_sign_baseline_is_kept_outside_learned_inputs() {
        let graph = Graph::new(
            3,
            vec![
                Edge {
                    from: 0,
                    to: 1,
                    weight: 2.0,
                },
                Edge {
                    from: 0,
                    to: 2,
                    weight: 1.0,
                },
            ],
            0,
            None,
        );
        let result = transitions(&[graph]).unwrap();
        assert!(!result[0].examples.is_empty());
        for sample in &result[0].examples {
            assert_eq!(
                usize::from(sample.transition_margin > 0.0),
                sample.target as usize
            );
            assert_eq!(sample.features.len(), INPUT_WIDTH);
        }
    }

    #[test]
    fn trained_noesis_checkpoint_roundtrips_and_runs_structured_inference() {
        let root = std::env::temp_dir().join(format!("jev-training-{}", uuid::Uuid::new_v4()));
        let model_path = root.join("noesis-policy");
        let report = train(
            &TrainConfig {
                graph_count: 64,
                epochs: 1,
                batch_size: 256,
                learning_rate: 0.003,
                seed: 11,
            },
            Device::flex(),
            &model_path,
        )
        .unwrap();
        assert_eq!(report.graphs, 64);
        assert!(report.model_parameters >= HIDDEN_WIDTH * INPUT_WIDTH);
        assert_eq!(report.provider_calls, 0);
        assert!(report.learned_transition_label_accuracy.is_finite());
        assert!(report.sign_baseline_transition_accuracy.is_finite());
        let checkpoint = model_path.with_extension("bpk");
        validate_checkpoint(&checkpoint).unwrap();
        let original = fs::read(&checkpoint).unwrap();
        assert!(publish_checkpoint(&TransitionPolicy::new(&Device::flex()), &model_path).is_err());
        assert_eq!(fs::read(&checkpoint).unwrap(), original);
        let prediction = load_and_predict(
            &model_path,
            &[[0.0, 0.25, 1.0, 0.75, 1.0, 0.0, 1.0, 0.0]],
            Device::flex(),
        )
        .unwrap();
        assert_eq!(prediction.len(), 1);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn clrs_split_loader_preserves_sources_and_checks_official_distances() {
        let path = std::env::temp_dir().join(format!("jev-clrs-{}.jsonl", uuid::Uuid::new_v4()));
        fs::write(
            &path,
            r#"{"nodes":2,"source":1,"edges":[{"from":1,"to":0,"weight":0.5}],"distances":[0.5,0.0]}"#,
        )
        .unwrap();
        let graphs = read_clrs_split(&path, 1).unwrap();
        assert_eq!(graphs[0].source, 1);
        assert_eq!(graphs[0].expected_distance.as_ref().unwrap()[0], 0.5);
        let transitions = transitions(&graphs).unwrap();
        assert!(transitions[0].exact_solver_matches);
        assert_eq!(transitions[0].oracle_distance[0], 0.5);
        fs::remove_file(path).unwrap();
    }
}
