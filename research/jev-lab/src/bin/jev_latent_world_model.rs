//! JEPA-inspired action-conditioned latent prediction on structured graph states.
//!
//! This isolated experiment predicts an EMA target encoder's latent after
//! revealing one hidden graph edge. It has no reconstruction decoder, uses no
//! CLRS answer labels, and is not evidence of general world understanding.

use anyhow::{bail, Context, Result};
use burn::{
    module::{Module, ModuleMapper, ModuleVisitor, Param},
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

const WIDTH: usize = 16;
const NODE_INPUTS: usize = 4;
const MESSAGE_STEPS: usize = 2;
const TRAIN_NODES: usize = 16;
const TEST_NODES: usize = 64;
const MAX_FILE_BYTES: u64 = 512 * 1024 * 1024;
const MAX_LINE_BYTES: usize = 2_000_000;
const MAX_GRAPHS: usize = 1000;
const TRANSITIONS_PER_GRAPH: usize = 4;

#[derive(Parser, Debug)]
#[command(about = "Train/evaluate an isolated JEPA-inspired latent graph-state predictor")]
struct Args {
    #[arg(long, default_value = "/tmp/jev-clrs30-dag")]
    dataset_dir: PathBuf,
    #[arg(long, default_value = "/tmp/jev-latent-world-model.bpk")]
    output: PathBuf,
    #[arg(long, default_value_t = 128)]
    train_graphs: usize,
    #[arg(long, default_value_t = 8)]
    epochs: usize,
    #[arg(long, default_value_t = 0.001)]
    learning_rate: f64,
    #[arg(long, default_value_t = 0x4a4556574f524c44)]
    seed: u64,
}

#[derive(Module, Debug)]
struct GraphEncoder {
    input: Linear,
    message: Linear,
    update: Linear,
}

impl GraphEncoder {
    fn new(device: &Device) -> Self {
        Self {
            input: LinearConfig::new(NODE_INPUTS, WIDTH).init(device),
            message: LinearConfig::new(WIDTH, WIDTH).init(device),
            update: LinearConfig::new(WIDTH * 2, WIDTH).init(device),
        }
    }

    fn encode(&self, node_features: Tensor<2>, adjacency: &Tensor<2>) -> Tensor<2> {
        let mut state = activation::tanh(self.input.forward(node_features));
        for _ in 0..MESSAGE_STEPS {
            let aggregated = adjacency.clone().matmul(state.clone());
            let message = activation::tanh(self.message.forward(aggregated));
            state = activation::tanh(self.update.forward(Tensor::cat(vec![state, message], 1)));
        }
        state.mean_dim(0)
    }
}

#[derive(Module, Debug)]
struct LatentWorldModel {
    context: GraphEncoder,
    predictor: Linear,
}

impl LatentWorldModel {
    fn predict(&self, features: Tensor<2>, adjacency: &Tensor<2>, action: Tensor<2>) -> Tensor<2> {
        let latent = self.context.encode(features, adjacency);
        activation::tanh(self.predictor.forward(Tensor::cat(vec![latent, action], 1)))
    }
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
    #[allow(dead_code)]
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

struct LoadedSplits {
    manifest: Manifest,
    hashes: SplitHashes,
    train: Vec<Graph>,
    validation: Vec<Graph>,
    test: Vec<Graph>,
}

struct Transition {
    features: Vec<f32>,
    adjacency: Vec<f32>,
    target_features: Vec<f32>,
    target_adjacency: Vec<f32>,
    action: [f32; 3],
    nodes: usize,
}

#[derive(Serialize)]
struct Metrics {
    transitions: usize,
    graph_count: usize,
    learned_action_mse: f64,
    no_action_mse: f64,
    mean_latent_mse: f64,
    learned_action_cosine: f64,
    no_action_cosine: f64,
    target_mean_dimension_std: f64,
    prediction_mean_dimension_std: f64,
    prediction_collapse: bool,
}

#[derive(Serialize)]
struct Report {
    candidate: &'static str,
    claim: &'static str,
    dataset: &'static str,
    dataset_manifest_sha256: String,
    archive_sha256: String,
    split_sha256: SplitHashes,
    transition_data_sha256: String,
    transition_generation: &'static str,
    seed: u64,
    train_graphs: usize,
    validation_graphs: usize,
    held_out_test_graphs: usize,
    transitions_per_graph: usize,
    epochs: usize,
    trainable_parameters: usize,
    no_action_trainable_parameters: usize,
    target_parameters: usize,
    target_encoder: &'static str,
    training_millis: u128,
    validation_inference_millis: u128,
    test_inference_millis: u128,
    phase_rss_kib: RssReport,
    checkpoint: String,
    checkpoint_sha256: String,
    no_action_checkpoint: String,
    no_action_checkpoint_sha256: String,
    validation: Metrics,
    held_out_64_nodes: Metrics,
    limitations: Vec<&'static str>,
}

#[derive(Serialize)]
struct SplitHashes {
    train: String,
    validation: String,
    test: String,
}

#[derive(Serialize)]
struct RssReport {
    before_dataset_kib: Option<u64>,
    after_dataset_kib: Option<u64>,
    after_training_kib: Option<u64>,
    after_validation_kib: Option<u64>,
    after_test_kib: Option<u64>,
    process_high_water_kib: Option<u64>,
    limitation: &'static str,
}

fn main() -> Result<()> {
    let args = Args::parse();
    if !(1..=MAX_GRAPHS).contains(&args.train_graphs)
        || !(1..=1000).contains(&args.epochs)
        || !args.learning_rate.is_finite()
        || args.learning_rate <= 0.0
    {
        bail!("training arguments are outside the configured bounds")
    }
    let rss_before = current_rss_kib();
    let loaded = load_splits(&args.dataset_dir, args.train_graphs)?;
    let LoadedSplits {
        manifest,
        hashes,
        train: train_graphs,
        validation: validation_graphs,
        test: test_graphs,
    } = loaded;
    if !train_graphs.iter().all(|graph| graph.nodes == TRAIN_NODES)
        || !validation_graphs
            .iter()
            .all(|graph| graph.nodes == TRAIN_NODES)
        || !test_graphs.iter().all(|graph| graph.nodes == TEST_NODES)
    {
        bail!("expected CLRS 16-node train/validation and 64-node held-out test")
    }
    let rss_after_data = current_rss_kib();
    let transition_data_sha256 =
        transition_data_hash(&hashes, args.seed, args.train_graphs, TRANSITIONS_PER_GRAPH);

    let device = Device::flex();
    device.seed(args.seed);
    let mut target_encoder = GraphEncoder::new(&device);
    let target_parameters = target_encoder.num_params();
    let train_device = device.clone().autodiff();
    let mut model = LatentWorldModel {
        context: target_encoder.clone().to_device(&train_device),
        predictor: LinearConfig::new(WIDTH + 3, WIDTH).init(&train_device),
    };
    let mut no_action_model = model.clone();
    let train = build_transitions(&train_graphs, TRANSITIONS_PER_GRAPH, args.seed)?;
    let validation = build_transitions(
        &validation_graphs,
        TRANSITIONS_PER_GRAPH,
        args.seed ^ 0x5641_4c49_4441_5445,
    )?;
    let test = build_transitions(
        &test_graphs,
        TRANSITIONS_PER_GRAPH,
        args.seed ^ 0x5445_5354_5f53_504c,
    )?;

    let training_start = Instant::now();
    let mut optimizer = AdamConfig::new().init();
    let mut no_action_optimizer = AdamConfig::new().init();
    let mut order = (0..train.len()).collect::<Vec<_>>();
    let mut rng = Rng(args.seed ^ 0x5452_4149_4e5f_4f52);
    for _ in 0..args.epochs {
        shuffle(&mut order, &mut rng);
        for &index in &order {
            let example = &train[index];
            let target_values = encode_target(&target_encoder, example, &device)?;
            let features = tensor2(
                example.features.clone(),
                [example.nodes, NODE_INPUTS],
                &train_device,
            );
            let adjacency = tensor2(
                example.adjacency.clone(),
                [example.nodes, example.nodes],
                &train_device,
            );
            let action = tensor2(example.action.to_vec(), [1, 3], &train_device);
            let target = tensor2(target_values.clone(), [1, WIDTH], &train_device);
            let prediction = model.predict(features, &adjacency, action);
            let difference = prediction - target;
            let loss = (difference.clone() * difference).mean();
            let gradients = burn::optim::GradientsParams::from_grads(loss.backward(), &model);
            model = optimizer.step(args.learning_rate, model, gradients);

            let no_action_prediction = no_action_model.predict(
                tensor2(
                    example.features.clone(),
                    [example.nodes, NODE_INPUTS],
                    &train_device,
                ),
                &tensor2(
                    example.adjacency.clone(),
                    [example.nodes, example.nodes],
                    &train_device,
                ),
                tensor2(vec![0.0; 3], [1, 3], &train_device),
            );
            let no_action_target = tensor2(target_values, [1, WIDTH], &train_device);
            let no_action_difference = no_action_prediction - no_action_target;
            let no_action_loss = (no_action_difference.clone() * no_action_difference).mean();
            let no_action_gradients = burn::optim::GradientsParams::from_grads(
                no_action_loss.backward(),
                &no_action_model,
            );
            no_action_model =
                no_action_optimizer.step(args.learning_rate, no_action_model, no_action_gradients);
            target_encoder = ema_update(target_encoder, &model.context, 0.99, &device);
        }
    }
    let training_millis = training_start.elapsed().as_millis();
    let model = model.valid();
    let no_action_model = no_action_model.valid();
    let rss_after_training = current_rss_kib();
    if args.output.exists() {
        bail!("refusing to overwrite an existing checkpoint")
    }
    if let Some(parent) = args.output.parent() {
        fs::create_dir_all(parent)?;
    }
    model.clone().save_file(&args.output)?;
    let checkpoint_sha256 = hash_file(&args.output)?;
    let no_action_path = suffixed_path(&args.output, ".no-action");
    if no_action_path.exists() {
        bail!("refusing to overwrite an existing no-action checkpoint")
    }
    no_action_model.clone().save_file(&no_action_path)?;
    let no_action_checkpoint_sha256 = hash_file(&no_action_path)?;

    let validation_start = Instant::now();
    let target_mean = mean_target_latent(&target_encoder, &train, &device)?;
    let validation_metrics = evaluate(
        &model,
        &no_action_model,
        &target_encoder,
        &validation,
        &target_mean,
        &device,
    )?;
    let validation_inference_millis = validation_start.elapsed().as_millis();
    let rss_after_validation = current_rss_kib();
    let test_start = Instant::now();
    let test_metrics = evaluate(
        &model,
        &no_action_model,
        &target_encoder,
        &test,
        &target_mean,
        &device,
    )?;
    let test_inference_millis = test_start.elapsed().as_millis();
    let rss_after_test = current_rss_kib();

    let report = Report {
        candidate: "jev_jepa_edge_reveal_latent_predictor_v0",
        claim: "EMA-target action-conditioned latent prediction on synthetic CLRS graph observations; not general world understanding",
        dataset: "CLRS-30 DAG shortest paths v1.0.0 graph inputs only",
        dataset_manifest_sha256: hash_file(&args.dataset_dir.join("manifest.json"))?,
        archive_sha256: manifest.archive_sha256,
        split_sha256: hashes,
        transition_data_sha256,
        transition_generation: "deterministic hidden-edge reveal transitions; target latent comes from a train-only EMA graph encoder; CLRS distance labels are not used",
        seed: args.seed,
        train_graphs: train_graphs.len(),
        validation_graphs: validation_graphs.len(),
        held_out_test_graphs: test_graphs.len(),
        transitions_per_graph: TRANSITIONS_PER_GRAPH,
        epochs: args.epochs,
        trainable_parameters: model.num_params(),
        no_action_trainable_parameters: no_action_model.num_params(),
        target_parameters,
        target_encoder: "EMA target graph encoder (0.99 decay) updated from action-model context; target gradients disabled by separate non-autodiff backend",
        training_millis,
        validation_inference_millis,
        test_inference_millis,
        phase_rss_kib: RssReport {
            before_dataset_kib: rss_before,
            after_dataset_kib: rss_after_data,
            after_training_kib: rss_after_training,
            after_validation_kib: rss_after_validation,
            after_test_kib: rss_after_test,
            process_high_water_kib: process_high_water_kib(),
            limitation: "RSS phase values are process-wide snapshots; Burn/backend allocator bytes and between-snapshot peaks are not isolated",
        },
        checkpoint: args.output.display().to_string(),
        checkpoint_sha256,
        no_action_checkpoint: no_action_path.display().to_string(),
        no_action_checkpoint_sha256,
        validation: validation_metrics,
        held_out_64_nodes: test_metrics,
        limitations: vec![
            "Transition examples are synthetic edge-reveal states over algorithmic CLRS graph inputs, not recorded environment trajectories.",
            "The EMA target is learned only indirectly from the action model's graph encoder; this narrow self-supervised experiment does not establish a general world representation.",
            "A 64-node test set is a size shift within one graph task family; no general world model or reasoning claim is supported.",
            "The exact target latent is generated from the next observed graph state; no answer labels or solver outputs enter model inputs.",
        ],
    };
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

fn load_splits(directory: &Path, train_limit: usize) -> Result<LoadedSplits> {
    let manifest_bytes = fs::read(directory.join("manifest.json"))?;
    if manifest_bytes.len() > 16_384 {
        bail!("CLRS manifest exceeds byte bound")
    }
    let manifest: Manifest = serde_json::from_slice(&manifest_bytes)?;
    if manifest.dataset != "CLRS-30 DAG shortest paths" || manifest.version != "1.0.0" {
        bail!("unexpected CLRS dataset identity")
    }
    if manifest.archive_sha256.len() != 64 {
        bail!("invalid archive digest")
    }
    let (train_graphs, train_hash) = read_split(directory, &manifest, "train", train_limit)?;
    let (validation_graphs, validation_hash) = read_split(directory, &manifest, "val", usize::MAX)?;
    let (test_graphs, test_hash) = read_split(directory, &manifest, "test", usize::MAX)?;
    Ok(LoadedSplits {
        manifest,
        hashes: SplitHashes {
            train: train_hash,
            validation: validation_hash,
            test: test_hash,
        },
        train: train_graphs,
        validation: validation_graphs,
        test: test_graphs,
    })
}

fn read_split(
    directory: &Path,
    manifest: &Manifest,
    name: &str,
    limit: usize,
) -> Result<(Vec<Graph>, String)> {
    let path = directory.join(format!("{name}.jsonl"));
    if fs::metadata(&path)?.len() > MAX_FILE_BYTES {
        bail!("CLRS split exceeds byte bound")
    }
    let digest = hash_file(&path)?;
    let expected = manifest
        .splits
        .get(name)
        .with_context(|| format!("manifest misses split {name}"))?;
    if expected.sha256 != digest {
        bail!("CLRS {name} split checksum mismatch")
    }
    let expected_count = match name {
        "train" => MAX_GRAPHS,
        "val" | "test" => 32,
        _ => bail!("unexpected CLRS split name"),
    };
    if expected.graphs != expected_count {
        bail!("unexpected number of graphs in {name} split")
    }
    let mut graphs = Vec::new();
    for (line_index, line) in BufReader::new(File::open(&path)?).lines().enumerate() {
        if graphs.len() >= limit {
            break;
        }
        let line = line?;
        if line.len() > MAX_LINE_BYTES {
            bail!("CLRS row exceeds byte bound")
        }
        let graph: Graph = serde_json::from_str(&line)
            .with_context(|| format!("parsing {name} graph {}", line_index + 1))?;
        validate_graph(&graph)?;
        graphs.push(graph);
    }
    if graphs.is_empty() {
        bail!("empty CLRS split {name}")
    }
    Ok((graphs, digest))
}

fn validate_graph(graph: &Graph) -> Result<()> {
    if !(2..=TEST_NODES).contains(&graph.nodes)
        || graph.source >= graph.nodes
        || graph.edges.len() > graph.nodes * graph.nodes
        || graph.distances.len() != graph.nodes
    {
        bail!("CLRS graph dimensions are outside the supported bound")
    }
    if graph
        .edges
        .iter()
        .any(|edge| edge.from >= graph.nodes || edge.to >= graph.nodes || !edge.weight.is_finite())
    {
        bail!("CLRS graph contains an invalid edge")
    }
    Ok(())
}

fn build_transitions(graphs: &[Graph], per_graph: usize, seed: u64) -> Result<Vec<Transition>> {
    let mut rng = Rng(seed.max(1));
    let mut transitions = Vec::with_capacity(graphs.len() * per_graph);
    for graph in graphs {
        if graph.edges.is_empty() {
            continue;
        }
        for _ in 0..per_graph {
            let mut permutation = (0..graph.edges.len()).collect::<Vec<_>>();
            shuffle(&mut permutation, &mut rng);
            let observed_count = if graph.edges.len() == 1 {
                0
            } else {
                1 + (rng.next_u32() as usize % (graph.edges.len() - 1))
            };
            let action_index = *permutation
                .get(observed_count)
                .context("no hidden edge available for action")?;
            let observed = &permutation[..observed_count];
            let mut next = observed.to_vec();
            next.push(action_index);
            let action_edge = &graph.edges[action_index];
            let action = [
                action_edge.from as f32 / graph.nodes.max(1) as f32,
                action_edge.to as f32 / graph.nodes.max(1) as f32,
                action_edge.weight.clamp(0.0, 1.0),
            ];
            let (features, adjacency) = state_tensors(graph, observed);
            let (target_features, target_adjacency) = state_tensors(graph, &next);
            transitions.push(Transition {
                features,
                adjacency,
                target_features,
                target_adjacency,
                action,
                nodes: graph.nodes,
            });
        }
    }
    if transitions.is_empty() {
        bail!("transition generation produced no examples")
    }
    Ok(transitions)
}

fn state_tensors(graph: &Graph, included: &[usize]) -> (Vec<f32>, Vec<f32>) {
    let n = graph.nodes;
    let mut adjacency = vec![0.0; n * n];
    let mut incoming = vec![0usize; n];
    let mut outgoing = vec![0usize; n];
    let mut in_weight = vec![0.0_f32; n];
    for &edge_index in included {
        let edge = &graph.edges[edge_index];
        adjacency[edge.to * n + edge.from] = edge.weight;
        incoming[edge.to] += 1;
        outgoing[edge.from] += 1;
        in_weight[edge.to] += edge.weight;
    }
    let mut features = Vec::with_capacity(n * NODE_INPUTS);
    for node in 0..n {
        features.extend_from_slice(&[
            (node == graph.source) as u8 as f32,
            incoming[node] as f32 / n as f32,
            outgoing[node] as f32 / n as f32,
            if incoming[node] == 0 {
                0.0
            } else {
                in_weight[node] / incoming[node] as f32
            },
        ]);
    }
    (features, adjacency)
}

fn evaluate(
    model: &LatentWorldModel,
    no_action_model: &LatentWorldModel,
    target_encoder: &GraphEncoder,
    transitions: &[Transition],
    mean_target: &[f32],
    device: &Device,
) -> Result<Metrics> {
    let mut action_error = 0.0_f64;
    let mut no_action_error = 0.0_f64;
    let mut mean_error = 0.0_f64;
    let mut action_cosine = 0.0_f64;
    let mut no_action_cosine = 0.0_f64;
    let mut target_values = Vec::with_capacity(transitions.len() * WIDTH);
    let mut predicted_values = Vec::with_capacity(transitions.len() * WIDTH);
    let mut graph_count = 0usize;
    for example in transitions {
        let target = encode_target(target_encoder, example, device)?;
        let features = tensor2(
            example.features.clone(),
            [example.nodes, NODE_INPUTS],
            device,
        );
        let adjacency = tensor2(
            example.adjacency.clone(),
            [example.nodes, example.nodes],
            device,
        );
        let prediction = model
            .predict(
                features.clone(),
                &adjacency,
                tensor2(example.action.to_vec(), [1, 3], device),
            )
            .into_data()
            .try_to_vec::<f32>()?;
        let no_action = no_action_model
            .predict(features, &adjacency, tensor2(vec![0.0; 3], [1, 3], device))
            .into_data()
            .try_to_vec::<f32>()?;
        action_error += mse(&prediction, &target);
        no_action_error += mse(&no_action, &target);
        mean_error += mse(mean_target, &target);
        action_cosine += cosine(&prediction, &target);
        no_action_cosine += cosine(&no_action, &target);
        target_values.extend_from_slice(&target);
        predicted_values.extend_from_slice(&prediction);
        graph_count += 1;
    }
    let count = transitions.len().max(1) as f64;
    let target_std = mean_dimension_std(&target_values, transitions.len());
    let prediction_std = mean_dimension_std(&predicted_values, transitions.len());
    Ok(Metrics {
        transitions: transitions.len(),
        graph_count: graph_count / TRANSITIONS_PER_GRAPH,
        learned_action_mse: action_error / count,
        no_action_mse: no_action_error / count,
        mean_latent_mse: mean_error / count,
        learned_action_cosine: action_cosine / count,
        no_action_cosine: no_action_cosine / count,
        target_mean_dimension_std: target_std,
        prediction_mean_dimension_std: prediction_std,
        prediction_collapse: prediction_std < 1e-3,
    })
}

fn mean_target_latent(
    target_encoder: &GraphEncoder,
    transitions: &[Transition],
    device: &Device,
) -> Result<Vec<f32>> {
    let mut mean = vec![0.0; WIDTH];
    for transition in transitions {
        let target = encode_target(target_encoder, transition, device)?;
        for (total, value) in mean.iter_mut().zip(&target) {
            *total += value;
        }
    }
    for value in &mut mean {
        *value /= transitions.len().max(1) as f32;
    }
    Ok(mean)
}

fn encode_target(
    encoder: &GraphEncoder,
    example: &Transition,
    device: &Device,
) -> Result<Vec<f32>> {
    let values = encoder
        .encode(
            tensor2(
                example.target_features.clone(),
                [example.nodes, NODE_INPUTS],
                device,
            ),
            &tensor2(
                example.target_adjacency.clone(),
                [example.nodes, example.nodes],
                device,
            ),
        )
        .into_data()
        .try_to_vec::<f32>()?;
    if values.len() != WIDTH || values.iter().any(|value| !value.is_finite()) {
        bail!("EMA target encoder returned an invalid latent")
    }
    Ok(values)
}

struct ParameterCollector {
    values: Vec<Vec<f32>>,
}

impl ModuleVisitor for ParameterCollector {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        self.values.push(
            param
                .val()
                .into_data()
                .try_to_vec::<f32>()
                .expect("Burn parameter must materialize as f32"),
        );
    }
}

struct EmaMapper<'a> {
    source: std::collections::VecDeque<Vec<f32>>,
    decay: f32,
    device: &'a Device,
}

impl ModuleMapper for EmaMapper<'_> {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        param.map(|target| {
            let shape = target.shape();
            let target_values = target
                .into_data()
                .try_to_vec::<f32>()
                .expect("Burn target parameter must materialize as f32");
            let source_values = self
                .source
                .pop_front()
                .unwrap_or_else(|| panic!("EMA source and target module structures must match"));
            assert_eq!(source_values.len(), target_values.len());
            let values = target_values
                .into_iter()
                .zip(source_values)
                .map(|(target, source)| self.decay * target + (1.0 - self.decay) * source)
                .collect();
            Tensor::from_data(TensorData::new(values, shape), self.device)
        })
    }
}

fn ema_update(
    target: GraphEncoder,
    online: &GraphEncoder,
    decay: f32,
    device: &Device,
) -> GraphEncoder {
    let mut collector = ParameterCollector { values: Vec::new() };
    online.visit(&mut collector);
    let mut mapper = EmaMapper {
        source: collector.values.into(),
        decay,
        device,
    };
    let target = target.map(&mut mapper);
    assert!(
        mapper.source.is_empty(),
        "EMA source/target parameter count mismatch"
    );
    target
}

fn suffixed_path(path: &Path, suffix: &str) -> PathBuf {
    let stem = path
        .file_stem()
        .and_then(|value| value.to_str())
        .unwrap_or("model");
    let extension = path
        .extension()
        .and_then(|value| value.to_str())
        .unwrap_or("bpk");
    path.with_file_name(format!("{stem}{suffix}.{extension}"))
}

fn mean_dimension_std(values: &[f32], samples: usize) -> f64 {
    if samples == 0 || values.len() != samples * WIDTH {
        return 0.0;
    }
    let mut means = vec![0.0_f64; WIDTH];
    for row in values.chunks_exact(WIDTH) {
        for (mean, value) in means.iter_mut().zip(row) {
            *mean += *value as f64 / samples as f64;
        }
    }
    let mut variances = [0.0_f64; WIDTH];
    for row in values.chunks_exact(WIDTH) {
        for ((variance, mean), value) in variances.iter_mut().zip(&means).zip(row) {
            *variance += (*value as f64 - mean).powi(2) / samples as f64;
        }
    }
    variances.iter().map(|value| value.sqrt()).sum::<f64>() / WIDTH as f64
}

fn mse(left: &[f32], right: &[f32]) -> f64 {
    if left.len() != right.len() || left.is_empty() {
        return f64::INFINITY;
    }
    left.iter()
        .zip(right)
        .map(|(a, b)| ((*a - *b) as f64).powi(2))
        .sum::<f64>()
        / left.len() as f64
}

fn cosine(left: &[f32], right: &[f32]) -> f64 {
    if left.len() != right.len() || left.is_empty() {
        return 0.0;
    }
    let dot = left
        .iter()
        .zip(right)
        .map(|(a, b)| *a as f64 * *b as f64)
        .sum::<f64>();
    let left_norm = left.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    let right_norm = right
        .iter()
        .map(|x| (*x as f64).powi(2))
        .sum::<f64>()
        .sqrt();
    if left_norm == 0.0 || right_norm == 0.0 {
        0.0
    } else {
        dot / (left_norm * right_norm)
    }
}

fn transition_data_hash(
    hashes: &SplitHashes,
    seed: u64,
    train_graphs: usize,
    per_graph: usize,
) -> String {
    let descriptor = format!(
        "jev-jepa-hidden-edge-v0|{}|{}|{}|seed={seed}|train_graphs={train_graphs}|per_graph={per_graph}",
        hashes.train, hashes.validation, hashes.test
    );
    hex(&Sha256::digest(descriptor.as_bytes()))
}

fn hash_file(path: &Path) -> Result<String> {
    let bytes = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    if bytes.len() as u64 > MAX_FILE_BYTES {
        bail!("file exceeds hash size bound")
    }
    Ok(hex(&Sha256::digest(bytes)))
}

fn hex(digest: &[u8]) -> String {
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn tensor2(values: Vec<f32>, dims: [usize; 2], device: &Device) -> Tensor<2> {
    Tensor::from_data(TensorData::new(values, dims), device)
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

#[derive(Clone, Copy)]
struct Rng(u64);

impl Rng {
    fn next_u32(&mut self) -> u32 {
        let mut value = self.0;
        value ^= value << 13;
        value ^= value >> 7;
        value ^= value << 17;
        self.0 = value;
        (value >> 16) as u32
    }
}

fn shuffle(values: &mut [usize], rng: &mut Rng) {
    for i in (1..values.len()).rev() {
        let j = rng.next_u32() as usize % (i + 1);
        values.swap(i, j);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_graph() -> Graph {
        Graph {
            nodes: 3,
            source: 0,
            edges: vec![
                Edge {
                    from: 0,
                    to: 1,
                    weight: 0.4,
                },
                Edge {
                    from: 1,
                    to: 2,
                    weight: 0.5,
                },
                Edge {
                    from: 0,
                    to: 2,
                    weight: 0.9,
                },
            ],
            distances: vec![Some(0.0), Some(0.4), Some(0.9)],
        }
    }

    #[test]
    fn hidden_edge_action_changes_next_state_features_and_adjacency() {
        let graph = tiny_graph();
        let (before_features, before_adj) = state_tensors(&graph, &[]);
        let (after_features, after_adj) = state_tensors(&graph, &[0]);
        assert_ne!(before_features, after_features);
        assert_ne!(before_adj, after_adj);
        assert_eq!(before_adj.iter().sum::<f32>(), 0.0);
        assert!(after_adj.iter().any(|value| *value > 0.0));
    }

    #[test]
    fn transition_generation_is_deterministic_and_answer_label_independent() {
        let graph = tiny_graph();
        let changed = Graph {
            distances: vec![Some(0.0), Some(40.0), Some(90.0)],
            ..graph.clone()
        };
        let a = build_transitions(&[graph], 2, 19).unwrap();
        let b = build_transitions(&[changed], 2, 19).unwrap();
        assert_eq!(a.len(), b.len());
        for (left, right) in a.iter().zip(b.iter()) {
            assert_eq!(left.features, right.features);
            assert_eq!(left.adjacency, right.adjacency);
            assert_eq!(left.action, right.action);
            assert_eq!(left.target_features, right.target_features);
            assert_eq!(left.target_adjacency, right.target_adjacency);
        }
    }

    #[test]
    fn target_latents_are_not_collapsed_for_distinct_next_states() {
        let graph = tiny_graph();
        let device = Device::flex();
        device.seed(41);
        let encoder = GraphEncoder::new(&device);
        let transitions = build_transitions(&[graph], 2, 8).unwrap();
        let values = transitions
            .iter()
            .flat_map(|transition| encode_target(&encoder, transition, &device).unwrap())
            .collect::<Vec<_>>();
        assert!(mean_dimension_std(&values, transitions.len()) > 1e-5);
    }

    #[test]
    fn model_and_ema_target_have_distinct_parameter_counts() {
        let device = Device::flex();
        let model = LatentWorldModel {
            context: GraphEncoder::new(&device),
            predictor: LinearConfig::new(WIDTH + 3, WIDTH).init(&device),
        };
        let target = GraphEncoder::new(&device);
        assert_eq!(model.num_params(), 1_200);
        assert_eq!(target.num_params(), 880);
    }
}
