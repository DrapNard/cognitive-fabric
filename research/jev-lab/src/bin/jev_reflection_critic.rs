//! Isolated learned Noesis critic trained on correct and corrupted CLRS states.
//!
//! This is an experimental reflection mechanism, not a production component or
//! evidence of general reasoning. The model receives graph structure and a
//! proposed distance state; reference distances are used only for training
//! targets and final scoring.

use anyhow::{bail, Context, Result};
use burn::{
    module::Module,
    nn::{Linear, LinearConfig, Tanh},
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
const INPUTS: usize = 8;
const MESSAGE_STEPS: usize = 3;
const MAX_FILE_BYTES: u64 = 512 * 1024 * 1024;
const MAX_ROW_BYTES: usize = 2_000_000;
const FLAG_THRESHOLD: f32 = 0.5;

#[derive(Parser, Debug)]
#[command(about = "Train/evaluate an isolated graph-state reflection critic")]
struct Args {
    #[arg(long, default_value = "/tmp/jev-clrs30-dag")]
    dataset_dir: PathBuf,
    #[arg(long, default_value = "/tmp/jev-reflection-critic.bpk")]
    output: PathBuf,
    #[arg(long, default_value_t = 256)]
    train_graphs: usize,
    #[arg(long, default_value_t = 6)]
    epochs: usize,
    #[arg(long, default_value_t = 0.001)]
    learning_rate: f64,
    #[arg(long, default_value_t = 0x4a45565245464c45)]
    seed: u64,
}

#[derive(Module, Debug)]
struct ReflectionCritic {
    encode: Linear,
    message: Linear,
    update: Linear,
    heads: Linear,
    tanh: Tanh,
}

impl ReflectionCritic {
    fn new(device: &Device) -> Self {
        Self {
            encode: LinearConfig::new(INPUTS, HIDDEN).init(device),
            message: LinearConfig::new(HIDDEN, HIDDEN).init(device),
            update: LinearConfig::new(HIDDEN * 2, HIDDEN).init(device),
            heads: LinearConfig::new(HIDDEN, 3).init(device),
            tanh: Tanh::new(),
        }
    }

    fn forward(&self, inputs: Tensor<2>, adjacency: &Tensor<2>) -> Tensor<2> {
        let mut state = self.tanh.forward(self.encode.forward(inputs));
        for _ in 0..MESSAGE_STEPS {
            let neighbors = self
                .message
                .forward(adjacency.clone().matmul(state.clone()));
            state = self
                .tanh
                .forward(self.update.forward(Tensor::cat(vec![state, neighbors], 1)));
        }
        self.heads.forward(state)
    }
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

#[derive(Debug, Deserialize)]
struct Manifest {
    dataset: String,
    version: String,
    archive_sha256: String,
    splits: std::collections::BTreeMap<String, SplitMeta>,
}

#[derive(Debug, Deserialize)]
struct SplitMeta {
    graphs: usize,
    sha256: String,
}

#[derive(Clone, Copy, Debug)]
enum Corruption {
    Clean,
    Offset,
    ReachabilityFlip,
    SwapPair,
}

impl Corruption {
    fn label(self) -> &'static str {
        match self {
            Self::Clean => "clean",
            Self::Offset => "offset",
            Self::ReachabilityFlip => "reachability_flip",
            Self::SwapPair => "swap_pair",
        }
    }
}

#[derive(Clone)]
struct ProposedState {
    values: Vec<Option<f32>>,
}

#[derive(Clone)]
struct Example {
    graph: Graph,
    state: ProposedState,
    features: Vec<f32>,
    adjacency: Vec<f32>,
    error_targets: Vec<f32>,
    reach_targets: Vec<f32>,
    normalized_targets: Vec<f32>,
    reachable_mask: Vec<f32>,
    scale: f32,
    corruption: Corruption,
}

#[derive(Serialize)]
struct DetectionMetrics {
    states: usize,
    nodes: usize,
    positives: usize,
    auroc: f64,
    precision_at_fixed_threshold: f64,
    recall_at_fixed_threshold: f64,
    false_positive_rate_at_fixed_threshold: f64,
    brier_score: f64,
    expected_calibration_error_10_bins: f64,
}

#[derive(Serialize)]
struct CorrectionMetrics {
    states: usize,
    node_exact_agreement: f64,
    graph_exact_agreement: f64,
    corrupted_node_repair_rate: f64,
    clean_node_change_rate: f64,
    mean_absolute_error: f64,
}

#[derive(Serialize)]
struct SplitReport {
    corruption: &'static str,
    detection: DetectionMetrics,
    equal_compute_no_reflection: CorrectionMetrics,
    learned_reflection: CorrectionMetrics,
    exact_bellman_ford: CorrectionMetrics,
}

#[derive(Serialize)]
struct Report {
    candidate: &'static str,
    claim: &'static str,
    dataset_manifest_sha256: String,
    archive_sha256: String,
    train_split_sha256: String,
    validation_split_sha256: String,
    test_split_sha256: String,
    train_graphs: usize,
    validation_graphs: usize,
    held_out_test_graphs: usize,
    corruption_train_seed: u64,
    corruption_validation_seed: u64,
    corruption_test_seed: u64,
    corruption_test_types: Vec<&'static str>,
    parameters: usize,
    epochs: usize,
    training_seconds: f64,
    validation_inference_seconds: f64,
    test_inference_seconds: f64,
    rss_kib: RssReport,
    checkpoint: String,
    checkpoint_sha256: String,
    validation: Vec<SplitReport>,
    held_out_test: Vec<SplitReport>,
    notes: Vec<&'static str>,
}

#[derive(Serialize)]
struct RssReport {
    before_dataset_kib: Option<u64>,
    after_dataset_kib: Option<u64>,
    after_training_kib: Option<u64>,
    after_validation_kib: Option<u64>,
    after_test_kib: Option<u64>,
    peak_process_kib: Option<u64>,
    limitation: &'static str,
}

fn main() -> Result<()> {
    let args = Args::parse();
    if args.train_graphs == 0 || args.epochs == 0 || args.train_graphs > 1000 || args.epochs > 100 {
        bail!("train_graphs must be in 1..=1000 and epochs in 1..=100")
    }
    let before_dataset = rss_kib();
    let (manifest, manifest_hash) = read_manifest(&args.dataset_dir)?;
    let (train, train_hash) = read_split(&args.dataset_dir, "train", &manifest, args.train_graphs)?;
    let (validation, val_hash) = read_split(&args.dataset_dir, "val", &manifest, usize::MAX)?;
    let (test, test_hash) = read_split(&args.dataset_dir, "test", &manifest, usize::MAX)?;
    if !train.iter().all(|graph| graph.nodes == 16)
        || !validation.iter().all(|graph| graph.nodes == 16)
        || !test.iter().all(|graph| graph.nodes == 64)
    {
        bail!("expected CLRS DAG shortest-path 16-node train/validation and 64-node test")
    }
    let after_dataset = rss_kib();

    let train_examples = make_examples(
        &train,
        &[
            Corruption::Clean,
            Corruption::Offset,
            Corruption::ReachabilityFlip,
        ],
        args.seed,
    )?;
    let device = Device::flex();
    device.seed(args.seed);
    let mut model = ReflectionCritic::new(&device.clone().autodiff());
    let mut optimizer = AdamConfig::new().init();
    let train_started = Instant::now();
    let mut order = (0..train_examples.len()).collect::<Vec<_>>();
    let mut shuffle_seed = args.seed.max(1);
    for _epoch in 0..args.epochs {
        deterministic_shuffle(&mut order, &mut shuffle_seed);
        for &index in &order {
            let example = &train_examples[index];
            let inputs = tensor2(
                example.features.clone(),
                [example.graph.nodes, INPUTS],
                &device.clone().autodiff(),
            );
            let adjacency = tensor2(
                example.adjacency.clone(),
                [example.graph.nodes, example.graph.nodes],
                &device.clone().autodiff(),
            );
            let output = model.forward(inputs, &adjacency);
            let n = example.graph.nodes;
            let error_probability = activation::sigmoid(output.clone().slice([0..n, 0..1]));
            let reach_probability = activation::sigmoid(output.clone().slice([0..n, 1..2]));
            let corrected_distance = output.slice([0..n, 2..3]);
            let error_target = tensor2(
                example.error_targets.clone(),
                [n, 1],
                &device.clone().autodiff(),
            );
            let reach_target = tensor2(
                example.reach_targets.clone(),
                [n, 1],
                &device.clone().autodiff(),
            );
            let value_target = tensor2(
                example.normalized_targets.clone(),
                [n, 1],
                &device.clone().autodiff(),
            );
            let reachable_mask = tensor2(
                example.reachable_mask.clone(),
                [n, 1],
                &device.clone().autodiff(),
            );
            let error_loss = mse(error_probability, error_target);
            let reach_loss = mse(reach_probability, reach_target);
            let value_loss = mse_masked(corrected_distance, value_target, reachable_mask);
            let loss = error_loss + reach_loss * 0.5 + value_loss * 0.5;
            let gradients = burn::optim::GradientsParams::from_grads(loss.backward(), &model);
            model = optimizer.step(args.learning_rate, model, gradients);
        }
    }
    let training_seconds = train_started.elapsed().as_secs_f64();
    let after_training = rss_kib();
    let model = model.valid();
    if args.output.exists() {
        bail!("refusing to overwrite an existing critic checkpoint")
    }
    if let Some(parent) = args.output.parent() {
        fs::create_dir_all(parent)?;
    }
    let temporary = args
        .output
        .with_extension(format!("candidate-{}.bpk", std::process::id()));
    model.clone().save_file(&temporary)?;
    fs::hard_link(&temporary, &args.output).context("publishing immutable critic checkpoint")?;
    fs::remove_file(temporary)?;
    let checkpoint_hash = hash_file(&args.output)?;

    let validation_examples = make_examples(
        &validation,
        &[
            Corruption::Clean,
            Corruption::Offset,
            Corruption::ReachabilityFlip,
        ],
        args.seed ^ 0x56414c4944415445,
    )?;
    let validation_started = Instant::now();
    let validation_reports = evaluate(&model, &validation_examples, &device)?;
    let validation_seconds = validation_started.elapsed().as_secs_f64();
    let after_validation = rss_kib();

    // Test corruption includes SwapPair, absent from training and validation.
    // The test split is used only here for final scoring; no threshold or epoch
    // is selected from these results.
    let test_examples = make_examples(
        &test,
        &[
            Corruption::Clean,
            Corruption::Offset,
            Corruption::ReachabilityFlip,
            Corruption::SwapPair,
        ],
        args.seed ^ 0x544553545f46494e,
    )?;
    let test_started = Instant::now();
    let test_reports = evaluate(&model, &test_examples, &device)?;
    let test_seconds = test_started.elapsed().as_secs_f64();
    let after_test = rss_kib();
    let parameters = parameter_count();
    let report = Report {
        candidate: "jev_recurrent_graph_reflection_critic_v0",
        claim: "learned error detection and bounded state correction on synthetic corruptions of CLRS shortest-path states; not general reflection",
        dataset_manifest_sha256: manifest_hash,
        archive_sha256: manifest.archive_sha256,
        train_split_sha256: train_hash,
        validation_split_sha256: val_hash,
        test_split_sha256: test_hash,
        train_graphs: train.len(),
        validation_graphs: validation.len(),
        held_out_test_graphs: test.len(),
        corruption_train_seed: args.seed,
        corruption_validation_seed: args.seed ^ 0x56414c4944415445,
        corruption_test_seed: args.seed ^ 0x544553545f46494e,
        corruption_test_types: vec!["offset", "reachability_flip", "swap_pair"],
        parameters,
        epochs: args.epochs,
        training_seconds,
        validation_inference_seconds: validation_seconds,
        test_inference_seconds: test_seconds,
        rss_kib: RssReport {
            before_dataset_kib: before_dataset,
            after_dataset_kib: after_dataset,
            after_training_kib: after_training,
            after_validation_kib: after_validation,
            after_test_kib: after_test,
            peak_process_kib: peak_rss_kib(),
            limitation: "RSS phase snapshots and VmHWM are process-wide; allocator-level Burn/backend bytes and sub-snapshot peaks are not available in this experiment",
        },
        checkpoint: args.output.display().to_string(),
        checkpoint_sha256: checkpoint_hash,
        validation: validation_reports,
        held_out_test: test_reports,
        notes: vec![
            "Inputs contain graph structure and proposed values only; reference distances are excluded from inference features.",
            "Corruption labels are generated from CLRS train/validation/test answer states; test answers are used only for final controlled corruption scoring.",
            "Equal-compute no-reflection executes the same recurrent forward pass and discards all critic outputs.",
            "The exact Bellman-Ford baseline is recomputed from graph edges and source, not copied from stored labels.",
            "The one corruption family held out from training and validation is pairwise distance swapping.",
            "No LLM/provider calls, production integration, security promotion, or general reasoning claim is involved.",
        ],
    };
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

fn read_manifest(dir: &Path) -> Result<(Manifest, String)> {
    let path = dir.join("manifest.json");
    let bytes = fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
    if bytes.len() > 16_384 {
        bail!("CLRS manifest exceeds size bound")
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
    max_graphs: usize,
) -> Result<(Vec<Graph>, String)> {
    let path = dir.join(format!("{name}.jsonl"));
    let metadata = fs::metadata(&path)?;
    if metadata.len() > MAX_FILE_BYTES {
        bail!("CLRS {name} split exceeds size bound")
    }
    let digest = hash_file(&path)?;
    let split = manifest.splits.get(name).context("manifest misses split")?;
    if digest != split.sha256 {
        bail!("CLRS {name} checksum mismatch")
    }
    let limit = max_graphs.min(split.graphs);
    let mut graphs = Vec::new();
    for (index, line) in BufReader::new(File::open(path)?).lines().enumerate() {
        if graphs.len() == limit {
            break;
        }
        let line = line?;
        if line.len() > MAX_ROW_BYTES {
            bail!("CLRS graph row {index} exceeds size bound")
        }
        let graph: Graph =
            serde_json::from_str(&line).with_context(|| format!("parsing {name} graph {index}"))?;
        validate_graph(&graph)?;
        graphs.push(graph);
    }
    if graphs.len() != limit {
        bail!("CLRS {name} row count does not match manifest")
    }
    Ok((graphs, digest))
}

fn validate_graph(graph: &Graph) -> Result<()> {
    if graph.nodes < 2
        || graph.nodes > 64
        || graph.source >= graph.nodes
        || graph.distances.len() != graph.nodes
        || graph.edges.len() > graph.nodes * graph.nodes
    {
        bail!("invalid CLRS graph dimensions")
    }
    if graph.distances[graph.source] != Some(0.0) {
        bail!("CLRS source distance must be zero")
    }
    for edge in &graph.edges {
        if edge.from >= graph.nodes
            || edge.to >= graph.nodes
            || !edge.weight.is_finite()
            || edge.weight < 0.0
        {
            bail!("invalid CLRS graph edge")
        }
    }
    if graph
        .distances
        .iter()
        .flatten()
        .any(|distance| !distance.is_finite())
    {
        bail!("non-finite CLRS distance")
    }
    Ok(())
}

fn make_examples(graphs: &[Graph], corruptions: &[Corruption], seed: u64) -> Result<Vec<Example>> {
    let mut examples = Vec::with_capacity(graphs.len() * corruptions.len());
    for (graph_index, graph) in graphs.iter().enumerate() {
        for (corruption_index, corruption) in corruptions.iter().copied().enumerate() {
            let local_seed = seed
                .wrapping_add((graph_index as u64).wrapping_mul(0x9e3779b97f4a7c15))
                .wrapping_add(corruption_index as u64 * 0x100000001b3);
            let state = corrupt(graph, corruption, local_seed);
            examples.push(prepare_example(graph, state, corruption)?);
        }
    }
    Ok(examples)
}

fn corrupt(graph: &Graph, corruption: Corruption, seed: u64) -> ProposedState {
    let mut values = graph.distances.clone();
    let mut rng = StableRng(seed);
    let candidates = (0..graph.nodes)
        .filter(|&node| node != graph.source)
        .collect::<Vec<_>>();
    match corruption {
        Corruption::Clean => {}
        Corruption::Offset => {
            if !candidates.is_empty() {
                let count = 1 + rng.next() as usize % candidates.len().min(3);
                for _ in 0..count {
                    let node = candidates[rng.next() as usize % candidates.len()];
                    let magnitude = graph_scale(graph) * (0.15 + (rng.next() % 60) as f32 / 100.0);
                    let sign = if rng.next() & 1 == 0 { -1.0 } else { 1.0 };
                    values[node] = Some((values[node].unwrap_or(0.0) + sign * magnitude).max(0.0));
                }
            }
        }
        Corruption::ReachabilityFlip => {
            if !candidates.is_empty() {
                let node = candidates[rng.next() as usize % candidates.len()];
                values[node] = match values[node] {
                    Some(_) => None,
                    None => Some(graph_scale(graph) * 0.75),
                };
            }
        }
        Corruption::SwapPair => {
            let reachable = candidates
                .into_iter()
                .filter(|&node| values[node].is_some())
                .collect::<Vec<_>>();
            if reachable.len() >= 2 {
                let first = rng.next() as usize % reachable.len();
                let mut second = rng.next() as usize % reachable.len();
                if second == first {
                    second = (second + 1) % reachable.len();
                }
                values.swap(reachable[first], reachable[second]);
            }
        }
    }
    ProposedState { values }
}

fn prepare_example(graph: &Graph, state: ProposedState, corruption: Corruption) -> Result<Example> {
    let n = graph.nodes;
    let scale = graph_scale(graph);
    let mut incoming = vec![0usize; n];
    let mut outgoing = vec![0usize; n];
    let mut weight_sum = vec![0.0_f32; n];
    let mut weight_min = vec![f32::INFINITY; n];
    let mut adjacency = vec![0.0_f32; n * n];
    let mut best_candidate = vec![f32::INFINITY; n];
    for edge in &graph.edges {
        incoming[edge.to] += 1;
        outgoing[edge.from] += 1;
        weight_sum[edge.to] += edge.weight;
        weight_min[edge.to] = weight_min[edge.to].min(edge.weight);
        adjacency[edge.to * n + edge.from] += 1.0;
        if let Some(distance) = state.values[edge.from] {
            best_candidate[edge.to] = best_candidate[edge.to].min(distance + edge.weight);
        }
    }
    for node in 0..n {
        if incoming[node] > 0 {
            for from in 0..n {
                adjacency[node * n + from] /= incoming[node] as f32;
            }
        }
    }
    let max_degree = n as f32;
    let mut features = Vec::with_capacity(n * INPUTS);
    let mut error_targets = Vec::with_capacity(n);
    let mut reach_targets = Vec::with_capacity(n);
    let mut normalized_targets = Vec::with_capacity(n);
    let mut reachable_mask = Vec::with_capacity(n);
    for node in 0..n {
        let proposal_reachable = state.values[node].is_some();
        let reference = graph.distances[node];
        let mismatch = match (state.values[node], reference) {
            (Some(proposed), Some(target)) => (proposed - target).abs() > 1e-4,
            (None, None) => false,
            _ => true,
        };
        let proposal = state.values[node].unwrap_or(0.0);
        let candidate = best_candidate[node];
        features.extend_from_slice(&[
            (node == graph.source) as u8 as f32,
            incoming[node] as f32 / max_degree,
            outgoing[node] as f32 / max_degree,
            if incoming[node] == 0 {
                0.0
            } else {
                weight_sum[node] / incoming[node] as f32 / scale
            },
            if incoming[node] == 0 {
                0.0
            } else {
                weight_min[node] / scale
            },
            proposal / scale,
            proposal_reachable as u8 as f32,
            if candidate.is_finite() {
                candidate / scale
            } else {
                0.0
            },
        ]);
        error_targets.push(mismatch as u8 as f32);
        reach_targets.push(reference.is_some() as u8 as f32);
        normalized_targets.push(reference.unwrap_or(0.0) / scale);
        reachable_mask.push(reference.is_some() as u8 as f32);
    }
    Ok(Example {
        graph: graph.clone(),
        state,
        features,
        adjacency,
        error_targets,
        reach_targets,
        normalized_targets,
        reachable_mask,
        scale,
        corruption,
    })
}

fn evaluate(
    model: &ReflectionCritic,
    examples: &[Example],
    device: &Device,
) -> Result<Vec<SplitReport>> {
    let mut reports = Vec::new();
    for corruption in [
        Corruption::Clean,
        Corruption::Offset,
        Corruption::ReachabilityFlip,
        Corruption::SwapPair,
    ] {
        let selected = examples
            .iter()
            .filter(|example| example.corruption as u8 == corruption as u8)
            .collect::<Vec<_>>();
        if selected.is_empty() {
            continue;
        }
        let mut scores = Vec::new();
        let mut truth = Vec::new();
        let mut no_reflection_outputs = Vec::new();
        let mut reflected_outputs = Vec::new();
        let mut exact_outputs = Vec::new();
        for example in &selected {
            let predictions = infer(model, example, device)?;
            for node in 0..example.graph.nodes {
                let score = predictions.error_probability[node];
                scores.push(score);
                truth.push(example.error_targets[node] > 0.5);
            }
            let corrected_distances = predictions
                .normalized_distance
                .iter()
                .map(|value| value * example.scale)
                .collect::<Vec<_>>();
            no_reflection_outputs.push(example.state.values.clone());
            reflected_outputs.push(apply_reflection(
                &example.state.values,
                &predictions.error_probability,
                &predictions.reach_probability,
                &corrected_distances,
            ));
            let exact = exact_solver(&example.graph);
            if exact
                .iter()
                .zip(&example.graph.distances)
                .any(|(computed, reference)| !matches_node(*computed, *reference))
            {
                bail!("Bellman-Ford verification disagrees with CLRS labels")
            }
            exact_outputs.push(exact);
        }
        let (error_probabilities, error_labels) = (0..scores.len())
            .map(|index| (scores[index], truth[index]))
            .unzip::<_, _, Vec<_>, Vec<_>>();
        reports.push(SplitReport {
            corruption: corruption.label(),
            detection: detection_metrics(&error_probabilities, &error_labels, selected.len()),
            equal_compute_no_reflection: correction_metrics(&selected, &no_reflection_outputs),
            learned_reflection: correction_metrics(&selected, &reflected_outputs),
            exact_bellman_ford: correction_metrics(&selected, &exact_outputs),
        });
    }
    Ok(reports)
}

struct Predictions {
    error_probability: Vec<f32>,
    reach_probability: Vec<f32>,
    normalized_distance: Vec<f32>,
}

fn infer(model: &ReflectionCritic, example: &Example, device: &Device) -> Result<Predictions> {
    let n = example.graph.nodes;
    let output = model.forward(
        tensor2(example.features.clone(), [n, INPUTS], device),
        &tensor2(example.adjacency.clone(), [n, n], device),
    );
    let values = output.into_data().try_to_vec::<f32>()?;
    if values.len() != n * 3 {
        bail!("critic returned an invalid output width")
    }
    let mut error_probability = Vec::with_capacity(n);
    let mut reach_probability = Vec::with_capacity(n);
    let mut normalized_distance = Vec::with_capacity(n);
    for row in values.chunks_exact(3) {
        error_probability.push(sigmoid(row[0]));
        reach_probability.push(sigmoid(row[1]));
        normalized_distance.push(row[2]);
    }
    Ok(Predictions {
        error_probability,
        reach_probability,
        normalized_distance,
    })
}

fn correction_metrics(examples: &[&Example], outputs: &[Vec<Option<f32>>]) -> CorrectionMetrics {
    let mut exact_nodes = 0usize;
    let mut total_nodes = 0usize;
    let mut exact_graphs = 0usize;
    let mut absolute_error = 0.0_f64;
    let mut originally_corrupted = 0usize;
    let mut originally_clean = 0usize;
    let mut clean_changed = 0usize;
    let mut repaired_corrupted = 0usize;
    for (example, output) in examples.iter().zip(outputs) {
        let mut graph_exact = true;
        for node in 0..example.graph.nodes {
            let expected = example.graph.distances[node];
            let actual = output.get(node).copied().flatten();
            let is_exact = matches_node(actual, expected);
            exact_nodes += is_exact as usize;
            total_nodes += 1;
            graph_exact &= is_exact;
            match (actual, expected) {
                (Some(a), Some(b)) => absolute_error += (a - b).abs() as f64,
                (None, Some(_)) | (Some(_), None) => absolute_error += example.scale as f64,
                (None, None) => {}
            }
            if example.error_targets[node] > 0.5 {
                originally_corrupted += 1;
                if is_exact {
                    repaired_corrupted += 1;
                }
            } else {
                originally_clean += 1;
                if !matches_node(actual, example.state.values[node]) {
                    clean_changed += 1;
                }
            }
        }
        exact_graphs += graph_exact as usize;
    }
    CorrectionMetrics {
        states: examples.len(),
        node_exact_agreement: ratio(exact_nodes, total_nodes),
        graph_exact_agreement: ratio(exact_graphs, examples.len()),
        corrupted_node_repair_rate: if originally_corrupted == 0 {
            1.0
        } else {
            ratio(repaired_corrupted, originally_corrupted)
        },
        clean_node_change_rate: ratio(clean_changed, originally_clean),
        mean_absolute_error: absolute_error / total_nodes.max(1) as f64,
    }
}

fn detection_metrics(scores: &[f32], labels: &[bool], state_count: usize) -> DetectionMetrics {
    let mut tp = 0usize;
    let mut fp = 0usize;
    let mut fn_ = 0usize;
    let mut tn = 0usize;
    let mut brier = 0.0;
    let mut bins = [(0usize, 0.0f64, 0usize); 10];
    for (&score, &label) in scores.iter().zip(labels) {
        let p = score.clamp(0.0, 1.0) as f64;
        let y = label as u8 as f64;
        brier += (p - y).powi(2);
        let predicted = p >= FLAG_THRESHOLD as f64;
        match (predicted, label) {
            (true, true) => tp += 1,
            (true, false) => fp += 1,
            (false, true) => fn_ += 1,
            (false, false) => tn += 1,
        }
        let bin = ((p * 10.0).floor() as usize).min(9);
        bins[bin].0 += 1;
        bins[bin].1 += p;
        bins[bin].2 += label as usize;
    }
    let n = scores.len().max(1);
    let ece = bins
        .iter()
        .map(|(count, confidence, positives)| {
            if *count == 0 {
                0.0
            } else {
                (*count as f64 / n as f64)
                    * (confidence / *count as f64 - *positives as f64 / *count as f64).abs()
            }
        })
        .sum();
    let positives = labels.iter().filter(|&&label| label).count();
    DetectionMetrics {
        states: state_count,
        nodes: scores.len(),
        positives,
        auroc: auroc(scores, labels),
        precision_at_fixed_threshold: ratio(tp, tp + fp),
        recall_at_fixed_threshold: ratio(tp, tp + fn_),
        false_positive_rate_at_fixed_threshold: ratio(fp, fp + tn),
        brier_score: brier / n as f64,
        expected_calibration_error_10_bins: ece,
    }
}

fn auroc(scores: &[f32], labels: &[bool]) -> f64 {
    let positives = labels.iter().filter(|&&label| label).count();
    let negatives = labels.len().saturating_sub(positives);
    if positives == 0 || negatives == 0 {
        return f64::NAN;
    }
    let mut ranked = scores
        .iter()
        .copied()
        .zip(labels.iter().copied())
        .collect::<Vec<_>>();
    ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut rank_sum = 0.0;
    let mut start = 0usize;
    while start < ranked.len() {
        let mut end = start + 1;
        while end < ranked.len() && ranked[end].0 == ranked[start].0 {
            end += 1;
        }
        let average_rank = (start as f64 + 1.0 + end as f64) / 2.0;
        let tied_positives = ranked[start..end]
            .iter()
            .filter(|(_, label)| *label)
            .count();
        rank_sum += tied_positives as f64 * average_rank;
        start = end;
    }
    (rank_sum - (positives * (positives + 1) / 2) as f64) / (positives * negatives) as f64
}

fn exact_solver(graph: &Graph) -> Vec<Option<f32>> {
    let mut distances = vec![None; graph.nodes];
    distances[graph.source] = Some(0.0);
    for _ in 0..graph.nodes {
        let mut changed = false;
        for edge in &graph.edges {
            if let Some(source) = distances[edge.from] {
                let candidate = source + edge.weight;
                if distances[edge.to].is_none_or(|old| candidate < old) {
                    distances[edge.to] = Some(candidate);
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    distances
}

fn matches_node(actual: Option<f32>, expected: Option<f32>) -> bool {
    match (actual, expected) {
        (Some(a), Some(b)) => (a - b).abs() <= 0.05,
        (None, None) => true,
        _ => false,
    }
}

fn graph_scale(graph: &Graph) -> f32 {
    (graph
        .edges
        .iter()
        .map(|edge| edge.weight)
        .fold(0.0_f32, f32::max)
        * graph.nodes as f32)
        .max(1.0)
}

fn tensor2(values: Vec<f32>, dimensions: [usize; 2], device: &Device) -> Tensor<2> {
    Tensor::from_data(TensorData::new(values, dimensions), device)
}

fn mse(prediction: Tensor<2>, target: Tensor<2>) -> Tensor<1> {
    let difference = prediction - target;
    (difference.clone() * difference).mean()
}

fn mse_masked(prediction: Tensor<2>, target: Tensor<2>, mask: Tensor<2>) -> Tensor<1> {
    let difference = prediction - target;
    (difference.clone() * difference * mask).mean()
}

fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value).exp())
}

fn ratio(numerator: usize, denominator: usize) -> f64 {
    if denominator == 0 {
        0.0
    } else {
        numerator as f64 / denominator as f64
    }
}

fn parameter_count() -> usize {
    // Burn Linear defaults include a bias vector.
    INPUTS * HIDDEN
        + HIDDEN
        + HIDDEN * HIDDEN
        + HIDDEN
        + HIDDEN * HIDDEN * 2
        + HIDDEN
        + HIDDEN * 3
        + 3
}

fn deterministic_shuffle(values: &mut [usize], seed: &mut u64) {
    for index in (1..values.len()).rev() {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        values.swap(index, (*seed as usize) % (index + 1));
    }
}

struct StableRng(u64);
impl StableRng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

fn hash_file(path: &Path) -> Result<String> {
    let bytes = fs::read(path)?;
    if bytes.len() as u64 > MAX_FILE_BYTES {
        bail!("file exceeds hash size bound")
    }
    Ok(hex(&Sha256::digest(bytes)))
}

fn hex(digest: &[u8]) -> String {
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn rss_kib() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let content = fs::read_to_string("/proc/self/status").ok()?;
        content.lines().find_map(|line| {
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
        let content = fs::read_to_string("/proc/self/status").ok()?;
        content.lines().find_map(|line| {
            line.strip_prefix("VmHWM:")
                .and_then(|value| value.split_whitespace().next()?.parse().ok())
        })
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

fn apply_reflection(
    proposal: &[Option<f32>],
    error_probability: &[f32],
    reach_probability: &[f32],
    corrected_distance: &[f32],
) -> Vec<Option<f32>> {
    proposal
        .iter()
        .enumerate()
        .map(|(node, original)| {
            if error_probability.get(node).copied().unwrap_or(0.0) < FLAG_THRESHOLD {
                *original
            } else if reach_probability.get(node).copied().unwrap_or(0.0) >= 0.5 {
                Some(
                    corrected_distance
                        .get(node)
                        .copied()
                        .unwrap_or(0.0)
                        .max(0.0),
                )
            } else {
                None
            }
        })
        .collect()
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
                    weight: 1.0,
                },
                Edge {
                    from: 0,
                    to: 2,
                    weight: 4.0,
                },
                Edge {
                    from: 1,
                    to: 2,
                    weight: 1.0,
                },
                Edge {
                    from: 2,
                    to: 3,
                    weight: 2.0,
                },
            ],
            distances: vec![Some(0.0), Some(1.0), Some(2.0), Some(4.0)],
        }
    }

    #[test]
    fn model_features_do_not_change_when_reference_labels_change() {
        let graph = fixture();
        let state = ProposedState {
            values: graph.distances.clone(),
        };
        let first = prepare_example(&graph, state.clone(), Corruption::Clean).unwrap();
        let mut changed_labels = graph.clone();
        changed_labels.distances[2] = Some(3.0);
        let second = prepare_example(&changed_labels, state, Corruption::Clean).unwrap();
        assert_eq!(first.features, second.features);
        assert_ne!(first.error_targets, second.error_targets);
    }

    #[test]
    fn corruption_is_deterministic_and_does_not_mutate_the_graph() {
        let graph = fixture();
        let original = graph.distances.clone();
        let a = corrupt(&graph, Corruption::Offset, 15);
        let b = corrupt(&graph, Corruption::Offset, 15);
        assert_eq!(a.values, b.values);
        assert_eq!(graph.distances, original);
        assert_ne!(a.values, graph.distances);
    }

    #[test]
    fn exact_bellman_ford_is_computed_from_edges() {
        let mut graph = fixture();
        graph.distances = vec![Some(0.0), Some(1.0), Some(99.0), Some(4.0)];
        assert_eq!(
            exact_solver(&graph),
            vec![Some(0.0), Some(1.0), Some(2.0), Some(4.0)]
        );
    }

    #[test]
    fn reflection_replaces_only_flagged_nodes() {
        let proposal = vec![Some(0.0), Some(7.0)];
        let scores = [0.1, 0.9];
        let corrected = apply_reflection(&proposal, &scores, &[1.0, 1.0], &[0.0, 2.0]);
        assert_eq!(corrected, vec![Some(0.0), Some(2.0)]);
    }

    #[test]
    fn auroc_uses_average_ranks_for_tied_scores() {
        assert!((auroc(&[0.5, 0.5, 0.5, 0.5], &[true, true, false, false]) - 0.5).abs() < 1e-12);
        assert_eq!(auroc(&[0.1, 0.9], &[false, true]), 1.0);
    }
}
