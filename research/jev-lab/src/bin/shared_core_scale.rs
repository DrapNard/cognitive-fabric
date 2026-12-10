//! Matched capacity sweep for the shared Jev recurrent core on CLRS DAG shortest paths.
//! Final distance/reachability outputs are supervised identically at every size.

use anyhow::{bail, Context, Result};
use burn::{
    module::{Module, ModuleVisitor, Param},
    nn::{Linear, LinearConfig},
    optim::{AdamConfig, GradientsParams},
    tensor::{activation, Device, Tensor, TensorData},
};
use clap::{Parser, ValueEnum};
use cogfabric_jev_lab::{
    experiment::{
        publish_manifest, CheckpointManifest, CudaBudgetMonitor, DatasetProvenance, Objective,
        Role, TrainingLimits, CHECKPOINT_FORMAT_VERSION,
    },
    jev_model::JevCore,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File, OpenOptions},
    io::Write,
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc,
    },
    thread,
    time::{Duration, Instant},
};

const OBS: usize = 2;
const TRAIN_NODES: usize = 16;
const MAX_GRAPHS: usize = 1000;
const MAX_LINE_BYTES: u64 = 2_000_000;
const MAX_SPLIT_BYTES: u64 = 512 * 1024 * 1024;

#[derive(Clone, Copy, Debug, ValueEnum)]
enum DeviceChoice {
    Flex,
    Cuda,
}

#[derive(Parser, Debug)]
#[command(about = "Matched shared-core Jev capacity sweep on CLRS DAG shortest paths")]
struct Args {
    #[arg(long)]
    dataset: PathBuf,
    /// Optional fresh held-out JSONL. Omit to report validation-only results.
    #[arg(long)]
    held_out: Option<PathBuf>,
    /// Generate 32 fresh weighted DAGs and exact labels with this seed.
    #[arg(long)]
    held_out_seed: Option<u64>,
    #[arg(long, default_value = "/tmp/jev-shared-core-scale")]
    output: PathBuf,
    #[arg(long, value_enum, default_value_t = DeviceChoice::Flex)]
    device: DeviceChoice,
    #[arg(long, default_value_t = 0)]
    gpu_index: usize,
    #[arg(long, default_value_t = 4096)]
    max_vram_mib: u64,
    #[arg(long, default_value = "10000,100000,1000000")]
    budgets: String,
    #[arg(long, default_value_t = 128)]
    train_graphs: usize,
    #[arg(long, default_value_t = 2)]
    epochs: usize,
    #[arg(long, default_value_t = 0.001)]
    learning_rate: f64,
    #[arg(long, default_value_t = 17)]
    seed: u64,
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

#[derive(Module, Debug)]
struct ScaleNoesis {
    core: JevCore,
    distance: Linear,
    reachable: Linear,
}

impl ScaleNoesis {
    fn new(hidden: usize, device: &Device) -> Result<Self> {
        Ok(Self {
            core: JevCore::new(OBS, hidden, hidden, device)?,
            distance: LinearConfig::new(hidden, 1).init(device),
            reachable: LinearConfig::new(hidden, 1).init(device),
        })
    }
    fn params(&self) -> usize {
        self.num_params()
    }
}

struct Tensors {
    observation: Tensor<2>,
    adjacency: Tensor<2>,
    degree: Tensor<2>,
    distance_target: Tensor<2>,
    reach_target: Tensor<2>,
    reach_mask: Tensor<2>,
}

fn tensor(data: Vec<f32>, shape: [usize; 2], device: &Device) -> Tensor<2> {
    Tensor::from_data(TensorData::new(data, shape), device)
}

fn prepare(graph: &Graph, device: &Device) -> Tensors {
    let n = graph.nodes;
    let mut observation = vec![0.0; n * OBS];
    let mut adjacency = vec![0.0; n * n];
    let mut degree = vec![0.0; n];
    let mut targets = vec![0.0; n];
    let mut reach = vec![0.0; n];
    let mut mask = vec![0.0; n];
    for i in 0..n {
        observation[i * OBS] = f32::from(i == graph.source);
    }
    for edge in &graph.edges {
        if edge.from >= n || edge.to >= n || !edge.weight.is_finite() || edge.weight < 0.0 {
            continue;
        }
        // Weighted aggregation exposes edge cost; unweighted adjacency alone
        // cannot identify shortest-path distance.
        adjacency[edge.to * n + edge.from] = edge.weight;
        degree[edge.to] += 1.0;
    }
    for (i, d) in degree.iter_mut().enumerate() {
        observation[i * OBS + 1] = (*d / n.max(1) as f32).min(1.0);
        *d = d.max(1.0);
        if let Some(value) = graph.distances[i] {
            targets[i] = value / 16.0;
            reach[i] = 1.0;
            mask[i] = 1.0;
        }
    }
    Tensors {
        observation: tensor(observation, [n, OBS], device),
        adjacency: tensor(adjacency, [n, n], device),
        degree: tensor(degree, [n, 1], device),
        distance_target: tensor(targets, [n, 1], device),
        reach_target: tensor(reach, [n, 1], device),
        reach_mask: tensor(mask, [n, 1], device),
    }
}

fn forward(
    model: &ScaleNoesis,
    tensors: &Tensors,
    max_steps: usize,
    device: &Device,
) -> (Tensor<2>, Tensor<2>, Tensor<2>) {
    let mut state = model
        .core
        .initial_state(tensors.observation.shape()[0], device)
        .expect("valid batch");
    for _ in 0..max_steps {
        let messages = model
            .core
            .communicate(state.clone())
            .expect("valid recurrent state");
        let incoming = tensors.adjacency.clone().matmul(messages) / tensors.degree.clone();
        state = model
            .core
            .step(tensors.observation.clone(), state, incoming)
            .expect("validated core inputs");
    }
    (
        model.distance.forward(state.clone()),
        model.reachable.forward(state.clone()),
        state,
    )
}

fn loss(model: &ScaleNoesis, graph: &Graph, device: &Device) -> Tensor<1> {
    let tensors = prepare(graph, device);
    let (distance, reach, _) = forward(model, &tensors, graph.nodes.min(64), device);
    let distance_loss =
        ((distance - tensors.distance_target).powf_scalar(2.0) * tensors.reach_mask.clone()).mean();
    let probabilities = activation::sigmoid(reach).clamp(1.0e-6, 1.0 - 1.0e-6);
    let reach_loss = -(tensors.reach_target.clone() * probabilities.clone().log()
        + (tensors.reach_target.ones_like() - tensors.reach_target)
            * (probabilities.ones_like() - probabilities).log())
    .mean();
    (distance_loss + reach_loss).reshape([1])
}

#[derive(Default)]
struct Metrics {
    distance_mae: f64,
    reachability_accuracy: f64,
    latent_variance: f64,
}

fn metric(model: &ScaleNoesis, graphs: &[Graph], device: &Device) -> Result<Metrics> {
    let mut abs_sum = 0.0_f64;
    let mut count = 0_u64;
    let mut reach_correct = 0_u64;
    let mut reach_count = 0_u64;
    let mut latent_variance = 0.0_f64;
    for graph in graphs {
        let tensors = prepare(graph, device);
        let (distance, reach, latent) = forward(model, &tensors, graph.nodes.min(64), device);
        let values = distance.into_data().try_to_vec::<f32>()?;
        let probabilities = activation::sigmoid(reach).into_data().try_to_vec::<f32>()?;
        let latent_values = latent.into_data().try_to_vec::<f32>()?;
        let mean = latent_values.iter().map(|v| *v as f64).sum::<f64>()
            / latent_values.len().max(1) as f64;
        latent_variance += latent_values
            .iter()
            .map(|v| (*v as f64 - mean).powi(2))
            .sum::<f64>()
            / latent_values.len().max(1) as f64;
        for i in 0..graph.nodes {
            if let Some(target) = graph.distances[i] {
                abs_sum += (values[i] * 16.0 - target).abs() as f64;
                count += 1;
            }
            reach_correct += u64::from((probabilities[i] >= 0.5) == graph.distances[i].is_some());
            reach_count += 1;
        }
    }
    Ok(Metrics {
        distance_mae: abs_sum / count.max(1) as f64,
        reachability_accuracy: reach_correct as f64 / reach_count.max(1) as f64,
        latent_variance: latent_variance / graphs.len().max(1) as f64,
    })
}

fn exact_metric(graphs: &[Graph]) -> Metrics {
    let mut error = 0.0_f64;
    let mut reachable = 0_u64;
    let mut correct = 0_u64;
    let mut total = 0_u64;
    for graph in graphs {
        let exact = exact_distances(graph.nodes, graph.source, &graph.edges);
        for (i, exact_value) in exact.iter().enumerate() {
            if let Some(target) = graph.distances[i] {
                if let Some(value) = exact_value {
                    error += (value - target).abs() as f64;
                }
                reachable += 1;
            }
            correct += u64::from(exact_value.is_some() == graph.distances[i].is_some());
            total += 1;
        }
    }
    Metrics {
        distance_mae: error / reachable.max(1) as f64,
        reachability_accuracy: correct as f64 / total.max(1) as f64,
        latent_variance: 0.0,
    }
}

fn read_split(path: &Path, max: usize) -> Result<Vec<Graph>> {
    let metadata = fs::metadata(path)?;
    if metadata.len() > MAX_SPLIT_BYTES {
        bail!("dataset split exceeds byte limit");
    }
    let file = File::open(path)?;
    let mut graphs = Vec::new();
    for line in BufReader::new(file).lines().take(max) {
        let line = line?;
        if line.len() as u64 > MAX_LINE_BYTES {
            bail!("dataset line exceeds byte limit");
        }
        let graph: Graph = serde_json::from_str(&line).context("decoding CLRS graph")?;
        if graph.nodes == 0
            || graph.nodes > 64
            || graph.source >= graph.nodes
            || graph.distances.len() != graph.nodes
        {
            bail!("invalid CLRS graph dimensions");
        }
        if graph.edges.len() > graph.nodes.saturating_mul(graph.nodes)
            || graph.edges.iter().any(|edge| {
                edge.from >= graph.nodes
                    || edge.to >= graph.nodes
                    || !edge.weight.is_finite()
                    || edge.weight < 0.0
            })
            || graph
                .distances
                .iter()
                .flatten()
                .any(|distance| !distance.is_finite() || *distance < 0.0)
        {
            bail!("graph contains invalid edge or distance values");
        }
        graphs.push(graph);
        if graphs.len() > MAX_GRAPHS {
            bail!("graph count exceeds limit");
        }
    }
    if graphs.is_empty() {
        bail!("dataset split is empty");
    }
    Ok(graphs)
}

fn hash_file(path: &Path) -> Result<String> {
    Ok(format!("{:x}", Sha256::digest(fs::read(path)?)))
}

fn hash_prefix_lines(path: &Path, lines: usize) -> Result<String> {
    let file = File::open(path)?;
    let mut digest = Sha256::new();
    let mut count = 0;
    for line in BufReader::new(file).lines().take(lines) {
        digest.update(line?.as_bytes());
        digest.update(b"\n");
        count += 1;
    }
    if count != lines {
        bail!("dataset split has fewer than requested training records");
    }
    Ok(format!("{:x}", digest.finalize()))
}

#[derive(Clone, Copy)]
struct SplitMix64(u64);
impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u32 << 24) as f32
    }
}

fn exact_distances(nodes: usize, source: usize, edges: &[Edge]) -> Vec<Option<f32>> {
    let mut distance = vec![f32::INFINITY; nodes];
    let mut visited = vec![false; nodes];
    distance[source] = 0.0;
    for _ in 0..nodes {
        let next = (0..nodes)
            .filter(|i| !visited[*i])
            .min_by(|a, b| distance[*a].total_cmp(&distance[*b]));
        let Some(node) = next else {
            break;
        };
        if !distance[node].is_finite() {
            break;
        }
        visited[node] = true;
        for edge in edges.iter().filter(|edge| edge.from == node) {
            let candidate = distance[node] + edge.weight;
            if candidate < distance[edge.to] {
                distance[edge.to] = candidate;
            }
        }
    }
    distance
        .into_iter()
        .map(|value| value.is_finite().then_some(value))
        .collect()
}

fn generate_fresh_holdout(path: &Path, seed: u64) -> Result<String> {
    let mut rng = SplitMix64(seed);
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .with_context(|| format!("creating fresh holdout at {}", path.display()))?;
    for _ in 0..32 {
        let nodes = 16;
        let mut order = (0..nodes).collect::<Vec<_>>();
        for i in (1..nodes).rev() {
            let j = (rng.next() as usize) % (i + 1);
            order.swap(i, j);
        }
        let mut edges = Vec::new();
        for i in 0..nodes {
            for j in i + 1..nodes {
                if rng.unit() < 0.24 {
                    edges.push(Edge {
                        from: order[i],
                        to: order[j],
                        weight: 0.05 + rng.unit() * 0.95,
                    });
                }
            }
        }
        let source = (rng.next() as usize) % nodes;
        let distances = exact_distances(nodes, source, &edges);
        let graph = Graph {
            nodes,
            source,
            edges,
            distances,
        };
        serde_json::to_writer(&mut file, &graph)?;
        file.write_all(b"\n")?;
    }
    file.sync_all()?;
    hash_file(path)
}

fn choose_width(target: usize) -> usize {
    (1usize..=2048)
        .min_by_key(|h| {
            // Core: (2+1)H + (3H+1)(2H) + (H+1)H; two scalar task heads.
            let params: usize = 7 * h * h + 8 * h + 2;
            params.abs_diff(target)
        })
        .unwrap_or(1)
}

fn rss_kib() -> Option<u64> {
    let status = fs::read_to_string("/proc/self/status").ok()?;
    status
        .lines()
        .find(|line| line.starts_with("VmRSS:"))
        .and_then(|line| line.split_whitespace().nth(1)?.parse().ok())
}

fn current_rss_kib(pid: u32) -> Option<u64> {
    fs::read_to_string(format!("/proc/{pid}/status"))
        .ok()?
        .lines()
        .find(|line| line.starts_with("VmRSS:"))
        .and_then(|line| line.split_whitespace().nth(1)?.parse().ok())
}

struct RssSampler {
    peak: Arc<AtomicU64>,
    stop: Arc<AtomicBool>,
    worker: Option<thread::JoinHandle<()>>,
}
impl RssSampler {
    fn start() -> Self {
        let peak = Arc::new(AtomicU64::new(
            current_rss_kib(std::process::id()).unwrap_or(0),
        ));
        let stop = Arc::new(AtomicBool::new(false));
        let sample_peak = Arc::clone(&peak);
        let sample_stop = Arc::clone(&stop);
        let pid = std::process::id();
        let worker = thread::spawn(move || {
            while !sample_stop.load(Ordering::Acquire) {
                if let Some(value) = current_rss_kib(pid) {
                    sample_peak.fetch_max(value, Ordering::AcqRel);
                }
                thread::sleep(Duration::from_millis(10));
            }
        });
        Self {
            peak,
            stop,
            worker: Some(worker),
        }
    }
    fn peak(&self) -> u64 {
        self.peak.load(Ordering::Acquire)
    }
}
impl Drop for RssSampler {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

fn gradient_summary(model: &ScaleNoesis, gradients: &GradientsParams) -> (f64, usize) {
    struct Visitor<'a> {
        gradients: &'a GradientsParams,
        squared: f64,
        nonzero: usize,
    }
    impl ModuleVisitor for Visitor<'_> {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            if let Some(gradient) = self.gradients.get::<D>(param.id) {
                if let Ok(values) = gradient.into_data().try_to_vec::<f32>() {
                    self.nonzero += usize::from(values.iter().any(|v| *v != 0.0));
                    self.squared += values.iter().map(|v| (*v as f64).powi(2)).sum::<f64>();
                }
            }
        }
    }
    let mut visitor = Visitor {
        gradients,
        squared: 0.0,
        nonzero: 0,
    };
    model.visit(&mut visitor);
    (visitor.squared.sqrt(), visitor.nonzero)
}

#[derive(Serialize)]
struct RunReport {
    target_parameters: usize,
    hidden_width: usize,
    actual_parameters: usize,
    epochs: usize,
    graphs_per_epoch: usize,
    optimizer_updates: usize,
    learning_rate: f64,
    seed: u64,
    objective: &'static str,
    dataset_preparation_ms: u128,
    training_ms: u128,
    validation_ms: u128,
    test_ms: Option<u128>,
    peak_rss_kib: Option<u64>,
    dataset_peak_rss_kib: Option<u64>,
    validation_peak_rss_kib: Option<u64>,
    held_out_peak_rss_kib: Option<u64>,
    initial_loss: f64,
    final_loss: f64,
    first_gradient_l2: f64,
    last_gradient_l2: f64,
    nonzero_gradient_tensors: usize,
    validation_mae: f64,
    validation_reachability_accuracy: f64,
    validation_latent_variance: f64,
    held_out_test_mae: Option<f64>,
    held_out_test_reachability_accuracy: Option<f64>,
    train_sha256: String,
    validation_sha256: String,
    test_sha256: Option<String>,
    held_out_source: Option<String>,
    held_out_seed: Option<u64>,
    exact_baseline_distance_mae: Option<f64>,
    exact_baseline_reachability_accuracy: Option<f64>,
    checkpoint: String,
    checkpoint_sha256: String,
    checkpoint_manifest: Option<String>,
    checkpoint_manifest_sha256: Option<String>,
    device: String,
    max_cuda_vram_mib: u64,
    measured_process_vram_peak_bytes: Option<u64>,
    gpu_name: Option<String>,
    gpu_total_bytes: Option<u64>,
    gpu_free_bytes_before: Option<u64>,
    cuda_cap_enforcement: &'static str,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let dataset_started = Instant::now();
    let dataset_sampler = RssSampler::start();
    if args.held_out.is_some() && args.held_out_seed.is_some() {
        bail!("choose either a provided held-out JSONL or a generated holdout seed");
    }
    if args.train_graphs == 0
        || args.train_graphs > MAX_GRAPHS
        || args.epochs == 0
        || !args.learning_rate.is_finite()
        || !(0.0..=0.1).contains(&args.learning_rate)
        || args.learning_rate == 0.0
    {
        bail!("invalid train graph or epoch count");
    }
    if args.max_vram_mib > 4096 {
        bail!("CUDA memory cap exceeds 4 GiB");
    }
    let train_path = args.dataset.join("train.jsonl");
    let val_path = args.dataset.join("val.jsonl");
    let train_hash = hash_prefix_lines(&train_path, args.train_graphs)?;
    let val_hash = hash_file(&val_path)?;
    if train_hash == val_hash {
        bail!("training and validation split hashes must be distinct");
    }
    let train = read_split(&train_path, args.train_graphs)?;
    let validation = read_split(&val_path, 32)?;
    let dataset_preparation_ms = dataset_started.elapsed().as_millis();
    let dataset_peak_rss_kib = Some(dataset_sampler.peak());
    drop(dataset_sampler);
    // Test is not parsed or scored until all configurations and validation selection complete.
    let device = match args.device {
        DeviceChoice::Flex => {
            #[cfg(feature = "flex")]
            {
                Device::flex()
            }
            #[cfg(not(feature = "flex"))]
            {
                bail!("Flex/CPU requested but this binary was built without the flex feature");
            }
        }
        DeviceChoice::Cuda => {
            #[cfg(feature = "cuda")]
            {
                Device::cuda(args.gpu_index)
            }
            #[cfg(not(feature = "cuda"))]
            {
                bail!("CUDA requested but this binary was built without --features cuda");
            }
        }
    };
    device.seed(args.seed);
    fs::create_dir_all(&args.output)?;
    let held_out_path = if let Some(seed) = args.held_out_seed {
        let path = args.output.join(format!("fresh-heldout-{seed}.jsonl"));
        let digest = generate_fresh_holdout(&path, seed)?;
        eprintln!(
            "generated fresh held-out DAGs seed={seed} sha256={digest} path={}",
            path.display()
        );
        Some(path)
    } else {
        args.held_out.clone()
    };
    let held_out_hash = held_out_path
        .as_ref()
        .map(|path| hash_file(path))
        .transpose()?;
    let max_steps = train
        .iter()
        .map(|g| g.nodes)
        .max()
        .unwrap_or(TRAIN_NODES)
        .min(64);
    let max_nodes = max_steps;
    let mut reports = Vec::new();
    let mut selected_models = Vec::new();
    for target in args
        .budgets
        .split(',')
        .map(str::parse::<usize>)
        .collect::<std::result::Result<Vec<_>, _>>()?
    {
        let width = choose_width(target);
        device.seed(args.seed);
        let model_device = device.clone().autodiff();
        let mut model = ScaleNoesis::new(width, &model_device)?;
        let params = model.params();
        let estimate = cogfabric_jev_lab::experiment::estimate_training_memory(
            params, max_nodes, width, max_steps,
        )?;
        let monitor = if matches!(args.device, DeviceChoice::Cuda) {
            Some(CudaBudgetMonitor::start(
                args.max_vram_mib * 1024 * 1024,
                estimate,
                args.gpu_index,
            )?)
        } else {
            None
        };
        let mut optimizer = AdamConfig::new().init();
        let started = Instant::now();
        let rss_before = rss_kib();
        let rss_sampler = RssSampler::start();
        let mut initial_loss = f64::NAN;
        let mut final_loss = f64::NAN;
        let mut first_gradient_l2 = 0.0;
        let mut last_gradient_l2 = 0.0;
        let mut nonzero_gradient_tensors = 0;
        let mut best_val = f64::INFINITY;
        let mut best_model = model.clone().valid();
        let mut updates = 0;
        for _epoch in 0..args.epochs {
            for graph in &train {
                let objective = loss(&model, graph, &model_device);
                final_loss = objective.clone().into_data().try_to_vec::<f32>()?[0] as f64;
                if updates == 0 {
                    initial_loss = final_loss;
                }
                let gradients = GradientsParams::from_grads(objective.backward(), &model);
                let (gradient_l2, nonzero) = gradient_summary(&model, &gradients);
                if !gradient_l2.is_finite() {
                    bail!("non-finite gradient norm");
                }
                if updates == 0 {
                    first_gradient_l2 = gradient_l2;
                }
                last_gradient_l2 = gradient_l2;
                nonzero_gradient_tensors = nonzero;
                model = optimizer.step(args.learning_rate, model, gradients);
                updates += 1;
                if let Some(monitor) = &monitor {
                    monitor.check_batch_boundary()?;
                }
            }
            let valid_model = model.clone().valid();
            let val = metric(&valid_model, &validation, &device)?.distance_mae;
            if val < best_val {
                best_val = val;
                best_model = valid_model;
            }
        }
        let training_ms = started.elapsed().as_millis();
        let peak_rss = Some(rss_sampler.peak());
        drop(rss_sampler);
        drop(optimizer);
        drop(model);
        let validation_started = Instant::now();
        let validation_sampler = RssSampler::start();
        let selected_validation = metric(&best_model, &validation, &device)?;
        let validation_peak_rss_kib = Some(validation_sampler.peak());
        drop(validation_sampler);
        let validation_ms = validation_started.elapsed().as_millis();
        let checkpoint = args.output.join(format!("noesis-{target}.bpk"));
        best_model.clone().save_file(&checkpoint)?;
        let digest = hash_file(&checkpoint)?;
        let manifest_path = if let Some(test_hash) = held_out_hash.as_ref() {
            let limits = TrainingLimits {
                epochs: args.epochs,
                batch_size: 1,
                learning_rate: args.learning_rate,
                max_updates: updates,
                max_recurrent_steps: max_steps,
                max_trainable_parameters: params,
                max_cuda_vram_bytes: args.max_vram_mib * 1024 * 1024,
                seed: args.seed,
            };
            let manifest = CheckpointManifest {
                format_version: CHECKPOINT_FORMAT_VERSION,
                role: Role::Noesis,
                architecture_id: "jev_shared_gated_recurrent_noesis".into(),
                architecture_revision: "0.1.0".into(),
                parameter_count: params,
                objective: Objective::ShortestPathRegressionAndReachability,
                dataset: DatasetProvenance {
                    dataset_id: "clrs30_dag_shortest_paths+fresh_seeded_dag_holdout".into(),
                    license: "Apache-2.0 upstream code; dataset terms require separate review"
                        .into(),
                    train_sha256: train_hash.clone(),
                    validation_sha256: val_hash.clone(),
                    test_sha256: test_hash.clone(),
                    source_revision: None,
                },
                training_limits: limits,
                sha256: digest.clone(),
            };
            Some(publish_manifest(&checkpoint, &manifest)?)
        } else {
            None
        };
        let manifest_hash = manifest_path
            .as_ref()
            .map(|path| hash_file(path))
            .transpose()?;
        let peak_vram = monitor.as_ref().map(CudaBudgetMonitor::peak_bytes);
        let gpu_name = monitor.as_ref().map(|m| m.gpu_name().to_owned());
        let gpu_total_bytes = monitor.as_ref().map(CudaBudgetMonitor::gpu_total_bytes);
        let gpu_free_bytes_before = monitor
            .as_ref()
            .map(CudaBudgetMonitor::gpu_free_bytes_before);
        drop(monitor);
        reports.push(RunReport {
            target_parameters: target, hidden_width: width, actual_parameters: params,
            epochs: args.epochs, graphs_per_epoch: train.len(), optimizer_updates: updates,
            learning_rate: args.learning_rate,
            seed: args.seed, objective: "final distance regression over reachable nodes + final reachability binary classification",
            dataset_preparation_ms, training_ms, validation_ms, test_ms: None,
            peak_rss_kib: peak_rss.or(rss_before), dataset_peak_rss_kib,
            validation_peak_rss_kib, held_out_peak_rss_kib: None,
            initial_loss, final_loss, first_gradient_l2, last_gradient_l2, nonzero_gradient_tensors,
            validation_mae: selected_validation.distance_mae,
            validation_reachability_accuracy: selected_validation.reachability_accuracy,
            validation_latent_variance: selected_validation.latent_variance,
            held_out_test_mae: None, held_out_test_reachability_accuracy: None,
            train_sha256: train_hash.clone(), validation_sha256: val_hash.clone(), test_sha256: None,
            held_out_source: held_out_path.as_ref().map(|path| path.display().to_string()),
            held_out_seed: args.held_out_seed,
            exact_baseline_distance_mae: None,
            exact_baseline_reachability_accuracy: None,
            checkpoint: checkpoint.display().to_string(), checkpoint_sha256: digest,
            checkpoint_manifest: manifest_path.as_ref().map(|path| path.display().to_string()),
            checkpoint_manifest_sha256: manifest_hash,
            device: match args.device { DeviceChoice::Flex => "flex/cpu".into(), DeviceChoice::Cuda => format!("cuda:{}", args.gpu_index) },
            max_cuda_vram_mib: args.max_vram_mib, measured_process_vram_peak_bytes: peak_vram,
            gpu_name, gpu_total_bytes, gpu_free_bytes_before,
            cuda_cap_enforcement: "nvidia-smi process sampling every 25ms plus preflight and batch-boundary stop; soft cap, cannot prevent transient driver allocation",
        });
        selected_models.push(best_model);
        eprintln!(
            "finished target={target} actual={} val_mae={:.5} train_ms={training_ms}",
            params, selected_validation.distance_mae
        );
    }
    // The original official test split was touched by a flawed predecessor
    // run, so this corrected sweep stays validation-only unless a fresh external
    // holdout is explicitly supplied.
    if let Some(test_path) = held_out_path.as_ref() {
        let test = read_split(test_path, 32)?;
        let test_hash = hash_file(test_path)?;
        if test_hash == train_hash || test_hash == val_hash {
            bail!("held-out split hash is not independent");
        }
        let selected_index = reports
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| a.validation_mae.total_cmp(&b.validation_mae))
            .map(|(i, _)| i)
            .context("no scale report")?;
        let test_started = Instant::now();
        let held_out_sampler = RssSampler::start();
        let held_out = metric(&selected_models[selected_index], &test, &device)?;
        reports[selected_index].held_out_peak_rss_kib = Some(held_out_sampler.peak());
        drop(held_out_sampler);
        reports[selected_index].held_out_test_mae = Some(held_out.distance_mae);
        reports[selected_index].held_out_test_reachability_accuracy =
            Some(held_out.reachability_accuracy);
        reports[selected_index].test_ms = Some(test_started.elapsed().as_millis());
        reports[selected_index].test_sha256 = Some(test_hash);
        reports[selected_index].held_out_source = Some(test_path.display().to_string());
        reports[selected_index].exact_baseline_distance_mae =
            Some(exact_metric(&test).distance_mae);
        reports[selected_index].exact_baseline_reachability_accuracy =
            Some(exact_metric(&test).reachability_accuracy);
    }
    let report_path = args.output.join("scale-report.json");
    fs::write(&report_path, serde_json::to_vec_pretty(&reports)?)?;
    println!("{}", report_path.display());
    Ok(())
}
