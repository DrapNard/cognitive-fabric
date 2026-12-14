//! Train and evaluate the native Noesis Solver on bounded directed graphs.
//!
//! This procedural CPU experiment uses the graph-path task schema and exact
//! shortest-successor supervision. Its held-out report is same-runner evidence,
//! not an independent evaluation or a claim of broad reasoning competence.

use anyhow::{bail, ensure, Context, Result};
use burn::{
    module::Module,
    optim::{AdamConfig, GradientsParams},
    tensor::{activation, Device, Tensor, TensorData},
};
use clap::Parser;
use cogfabric_jev_model::{
    checkpoint_bytes,
    graph_path_schema::{
        GraphPathTask, GRAPH_PATH_CANDIDATE_WIDTH, GRAPH_PATH_HIDDEN_WIDTH,
        GRAPH_PATH_MESSAGE_WIDTH, GRAPH_PATH_NODE_LIMIT, GRAPH_PATH_OBSERVATION_WIDTH,
        GRAPH_PATH_OUTPUT_WIDTH, GRAPH_PATH_SCHEMA_ID,
    },
    modular_noesis::{
        LoadedModularNoesis, ModularNoesisManifest, ModularNoesisModel, ModularNoesisTrainInput,
        NoesisMechanism, MODULAR_NOESIS_ARCHITECTURE_ID,
        MODULAR_NOESIS_ARTIFACT_VERSION,
    },
};
use rand_chacha::ChaCha8Rng;
use rand_core::{RngCore, SeedableRng};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeSet,
    fs,
    io::Write,
    path::{Path, PathBuf},
    time::Instant,
};

const TRAINER_ID: &str = "jev_lab.noesis_graph_path";
const TRAINER_REVISION: &str = "0.1.0";
const MAX_GRAPHS_PER_SPLIT: usize = 2_000;
const MAX_UPDATES: usize = 20_000;
const MAX_EPOCHS: usize = 1_000;
const REASONING_STEPS: usize = 3;

#[derive(Parser, Debug)]
#[command(about = "Train/evaluate a native Noesis Solver on bounded graph-path tasks")]
struct Args {
    /// Print the immutable trainer contract without training.
    #[arg(long)]
    describe: bool,
    #[arg(long, default_value_t = 20261214)]
    seed: u64,
    #[arg(long, default_value_t = 96)]
    train_graphs: usize,
    #[arg(long, default_value_t = 24)]
    validation_graphs: usize,
    #[arg(long, default_value_t = 32)]
    test_graphs: usize,
    #[arg(long, default_value_t = 16)]
    epochs: usize,
    #[arg(long, default_value_t = 0.001)]
    learning_rate: f64,
    #[arg(long, default_value = "/tmp/jev-graph-path-artifacts")]
    output_dir: PathBuf,
    #[arg(long, default_value = "/tmp/jev-graph-path-report.json")]
    report: PathBuf,
}

#[derive(Serialize)]
struct Descriptor {
    format_version: u16,
    trainer_id: &'static str,
    trainer_revision: &'static str,
    architecture_id: &'static str,
    architecture_revision: String,
    task_schema_id: &'static str,
    role: &'static str,
    capability: &'static str,
    device: &'static str,
    parameter_count: usize,
    max_nodes: usize,
    max_edges: usize,
    max_graphs_per_split: usize,
    max_optimizer_updates: usize,
    supports_resume: bool,
}

#[derive(Clone, Debug, Serialize)]
struct DatasetIdentity {
    seed: u64,
    train_graphs: usize,
    validation_graphs: usize,
    test_graphs: usize,
    train_sha256: String,
    validation_sha256: String,
    test_sha256: String,
    dataset_sha256: String,
}

#[derive(Serialize)]
struct Report {
    format_version: u16,
    trainer_id: &'static str,
    trainer_revision: &'static str,
    architecture_id: &'static str,
    task_schema_id: &'static str,
    role: &'static str,
    capability: &'static str,
    dataset: DatasetIdentity,
    optimizer_updates: usize,
    train_loss_start: f64,
    train_loss_end: f64,
    validation_loss: f64,
    test_graphs: usize,
    test_reachable_tasks: usize,
    test_shortest_paths: usize,
    same_runner_test_success_rate: f64,
    independent_evaluation: bool,
    parameter_count: usize,
    training_seconds: f64,
    artifact_manifest_sha256: String,
    artifact_checkpoint_sha256: String,
}

fn main() -> Result<()> {
    let args = Args::parse();
    if args.describe {
        let model = new_model(&Device::flex())?;
        println!("{}", serde_json::to_string_pretty(&descriptor(model.parameter_count()))?);
        return Ok(());
    }
    validate_args(&args)?;
    ensure!(!args.report.exists(), "refusing to overwrite report {}", args.report.display());
    ensure!(!args.output_dir.exists(), "refusing to overwrite artifact directory {}", args.output_dir.display());

    let mut identities = BTreeSet::new();
    let train = make_split(args.train_graphs, args.seed ^ 0x0054_5241_494e, &mut identities)?;
    let validation = make_split(args.validation_graphs, args.seed ^ 0x0056_414c_4944, &mut identities)?;
    let test = make_split(args.test_graphs, args.seed ^ 0x5445_5354, &mut identities)?;
    let dataset = dataset_identity(args.seed, &train, &validation, &test)?;
    let updates = args.epochs.checked_mul(train.len()).context("optimizer update count overflow")?;
    ensure!(updates <= MAX_UPDATES, "training exceeds the {MAX_UPDATES} update limit");

    let device = Device::flex();
    let train_device = device.clone().autodiff();
    train_device.seed(args.seed);
    let mut model = new_model(&train_device)?;
    let train_loss_start = mean_split_loss(&model, &train, &train_device)?;
    let started = Instant::now();
    let mut optimizer = AdamConfig::new().init();
    for update in 0..updates {
        let task_index = update % train.len();
        let source_nodes = supervised_sources(&train[task_index])?;
        ensure!(!source_nodes.is_empty(), "training graph has no supervised source");
        let source = source_nodes[(update / train.len()) % source_nodes.len()];
        let loss = source_loss(&model, &train[task_index], source, &train_device)?;
        let scalar = loss.clone().into_scalar::<f32>();
        ensure!(scalar.is_finite(), "non-finite graph-path training loss");
        let gradients = GradientsParams::from_grads(loss.backward(), &model);
        model = optimizer.step(args.learning_rate, model, gradients);
    }
    let training_seconds = started.elapsed().as_secs_f64();
    let train_loss_end = mean_split_loss(&model, &train, &train_device)?;
    let validation_loss = mean_split_loss(&model, &validation, &train_device)?;
    let model = model.valid();
    let parameter_count = model.parameter_count();
    let checkpoint = checkpoint_bytes(&model)?;
    let mut manifest = ModularNoesisManifest::for_model(
        format!("noesis.graph_path.seed-{}", args.seed),
        NoesisMechanism::Solver,
        &model,
        updates as u64,
        &checkpoint,
    );
    manifest.task_schema_id = Some(GRAPH_PATH_SCHEMA_ID.to_owned());
    let manifest_bytes = manifest.to_json_bytes()?;
    let loaded = LoadedModularNoesis::load_bytes(&manifest_bytes, &checkpoint, device)?;
    let (test_reachable_tasks, test_shortest_paths) = evaluate(&loaded, &test)?;

    if let Some(parent) = args.output_dir.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    fs::create_dir(&args.output_dir).with_context(|| {
        format!("creating new artifact directory {}", args.output_dir.display())
    })?;
    let manifest_path = args.output_dir.join("graph-path.manifest.json");
    let checkpoint_path = args.output_dir.join("graph-path.manifest.bpk");
    write_new(&manifest_path, &manifest_bytes)?;
    write_new(&checkpoint_path, &checkpoint)?;
    let report = Report {
        format_version: 1,
        trainer_id: TRAINER_ID,
        trainer_revision: TRAINER_REVISION,
        architecture_id: MODULAR_NOESIS_ARCHITECTURE_ID,
        task_schema_id: GRAPH_PATH_SCHEMA_ID,
        role: "solver",
        capability: "path.solve",
        dataset,
        optimizer_updates: updates,
        train_loss_start,
        train_loss_end,
        validation_loss,
        test_graphs: test.len(),
        test_reachable_tasks,
        test_shortest_paths,
        same_runner_test_success_rate: test_shortest_paths as f64 / test_reachable_tasks.max(1) as f64,
        independent_evaluation: false,
        parameter_count,
        training_seconds,
        artifact_manifest_sha256: sha256(&manifest_bytes),
        artifact_checkpoint_sha256: sha256(&checkpoint),
    };
    write_json(&args.report, &report)?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

fn validate_args(args: &Args) -> Result<()> {
    ensure!(
        args.train_graphs > 0
            && args.validation_graphs > 0
            && args.test_graphs > 0
            && [args.train_graphs, args.validation_graphs, args.test_graphs]
                .into_iter()
                .all(|count| count <= MAX_GRAPHS_PER_SPLIT),
        "each split must contain 1..={MAX_GRAPHS_PER_SPLIT} graphs"
    );
    ensure!((1..=MAX_EPOCHS).contains(&args.epochs), "epochs exceed the bounded trainer contract");
    ensure!(args.learning_rate.is_finite() && (0.0..=0.1).contains(&args.learning_rate) && args.learning_rate > 0.0,
        "learning rate must be finite and in (0, 0.1]");
    ensure!(!args.report.as_os_str().is_empty(), "report path must be nonempty");
    Ok(())
}

fn descriptor(parameter_count: usize) -> Descriptor {
    Descriptor {
        format_version: 1,
        trainer_id: TRAINER_ID,
        trainer_revision: TRAINER_REVISION,
        architecture_id: MODULAR_NOESIS_ARCHITECTURE_ID,
        architecture_revision: MODULAR_NOESIS_ARTIFACT_VERSION.to_string(),
        task_schema_id: GRAPH_PATH_SCHEMA_ID,
        role: "solver",
        capability: "path.solve",
        device: "flex-cpu",
        parameter_count,
        max_nodes: GRAPH_PATH_NODE_LIMIT,
        max_edges: 256,
        max_graphs_per_split: MAX_GRAPHS_PER_SPLIT,
        max_optimizer_updates: MAX_UPDATES,
        supports_resume: false,
    }
}

fn new_model(device: &Device) -> Result<ModularNoesisModel> {
    ModularNoesisModel::new(
        NoesisMechanism::Solver,
        GRAPH_PATH_OBSERVATION_WIDTH,
        GRAPH_PATH_CANDIDATE_WIDTH,
        GRAPH_PATH_HIDDEN_WIDTH,
        GRAPH_PATH_MESSAGE_WIDTH,
        GRAPH_PATH_OUTPUT_WIDTH,
        device,
    )
}

fn make_split(count: usize, seed: u64, seen: &mut BTreeSet<String>) -> Result<Vec<GraphPathTask>> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut tasks = Vec::with_capacity(count);
    let mut attempts = 0usize;
    while tasks.len() < count {
        attempts += 1;
        ensure!(attempts <= count.saturating_mul(32).saturating_add(64),
            "could not generate disjoint graph splits within the attempt bound");
        let task = make_graph(&mut rng);
        let identity = digest_json(&task)?;
        if seen.insert(identity) {
            tasks.push(task);
        }
    }
    Ok(tasks)
}

fn make_graph(rng: &mut ChaCha8Rng) -> GraphPathTask {
    let count = 6 + (rng.next_u32() as usize % 11);
    let mut order = (0..count).collect::<Vec<_>>();
    for index in (1..count).rev() {
        order.swap(index, rng.next_u32() as usize % (index + 1));
    }
    let mut edges = BTreeSet::new();
    for pair in order.windows(2) {
        edges.insert([pair[0], pair[1]]);
    }
    for from in 0..count {
        for to in 0..count {
            if from != to && rng.next_u32().is_multiple_of(9) {
                edges.insert([from, to]);
            }
        }
    }
    GraphPathTask {
        node_ids: (0..count).map(|index| format!("n{index}")).collect(),
        edges: edges.into_iter().collect(),
        start: order[0],
        goal: order[count - 1],
    }
}

fn dataset_identity(
    seed: u64,
    train: &[GraphPathTask],
    validation: &[GraphPathTask],
    test: &[GraphPathTask],
) -> Result<DatasetIdentity> {
    let train_sha256 = digest_json(train)?;
    let validation_sha256 = digest_json(validation)?;
    let test_sha256 = digest_json(test)?;
    #[derive(Serialize)]
    struct Identity<'a> {
        trainer_id: &'static str,
        trainer_revision: &'static str,
        task_schema_id: &'static str,
        seed: u64,
        train_sha256: &'a str,
        validation_sha256: &'a str,
        test_sha256: &'a str,
    }
    let identity = Identity {
        trainer_id: TRAINER_ID,
        trainer_revision: TRAINER_REVISION,
        task_schema_id: GRAPH_PATH_SCHEMA_ID,
        seed,
        train_sha256: &train_sha256,
        validation_sha256: &validation_sha256,
        test_sha256: &test_sha256,
    };
    let dataset_sha256 = digest_json(&identity)?;
    Ok(DatasetIdentity {
        seed,
        train_graphs: train.len(),
        validation_graphs: validation.len(),
        test_graphs: test.len(),
        train_sha256,
        validation_sha256,
        test_sha256,
        dataset_sha256,
    })
}

fn digest_json(value: &(impl Serialize + ?Sized)) -> Result<String> {
    Ok(sha256(&serde_json::to_vec(value)?))
}

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn tensor2(values: Vec<f32>, shape: [usize; 2], device: &Device) -> Tensor<2> {
    Tensor::from_data(TensorData::new(values, shape), device)
}

fn training_input(task: &GraphPathTask, current: usize, device: &Device) -> Result<ModularNoesisTrainInput> {
    let (input, attention) = task.model_input(current)?;
    let count = task.node_ids.len();
    Ok(ModularNoesisTrainInput {
        observation: tensor2(input.observation_features, [count, GRAPH_PATH_OBSERVATION_WIDTH], device),
        candidate_features: tensor2(input.candidate_features, [count, GRAPH_PATH_CANDIDATE_WIDTH], device),
        attention_mask: tensor2(attention.into_iter().map(f32::from).collect(), [count, count], device),
        peer_message: Tensor::zeros([count, GRAPH_PATH_MESSAGE_WIDTH], device),
        latent: Tensor::zeros([count, GRAPH_PATH_HIDDEN_WIDTH], device),
        memory: Tensor::zeros([1, GRAPH_PATH_HIDDEN_WIDTH], device),
        steps: REASONING_STEPS,
    })
}

fn source_loss(model: &ModularNoesisModel, task: &GraphPathTask, current: usize, device: &Device) -> Result<Tensor<1>> {
    let (targets, row_weights) = task.shortest_successor_targets()?;
    ensure!(row_weights[current] > 0.0, "selected graph source has no shortest-successor target");
    let output = model.forward_training(training_input(task, current, device)?)?;
    let count = task.node_ids.len();
    let mut legal = vec![0.0_f32; count * GRAPH_PATH_OUTPUT_WIDTH];
    for row in 0..count {
        let mut has_edge = false;
        for [from, to] in &task.edges {
            if *from == row {
                legal[row * GRAPH_PATH_OUTPUT_WIDTH + to] = 1.0;
                has_edge = true;
            }
        }
        if !has_edge {
            legal[row * GRAPH_PATH_OUTPUT_WIDTH + row] = 1.0;
        }
    }
    let selected_weights = (0..count).map(|row| if row == current { 1.0 } else { 0.0 }).collect::<Vec<_>>();
    let masked = output.candidate_logits + (tensor2(legal, [count, GRAPH_PATH_OUTPUT_WIDTH], device).neg() + 1.0) * -10_000.0;
    let probabilities = activation::softmax(masked, 1);
    let target_tensor = tensor2(targets, [count, GRAPH_PATH_OUTPUT_WIDTH], device);
    let weighted_log_success = ((probabilities * target_tensor).sum_dim(1).clamp_min(1.0e-8).log())
        * tensor2(selected_weights, [count, 1], device);
    Ok((weighted_log_success.sum().mean() * -1.0) / row_weights[current].max(1.0))
}

fn supervised_sources(task: &GraphPathTask) -> Result<Vec<usize>> {
    let (_, weights) = task.shortest_successor_targets()?;
    Ok(weights.iter().enumerate().filter_map(|(node, weight)| (*weight > 0.0).then_some(node)).collect())
}

fn mean_split_loss(model: &ModularNoesisModel, tasks: &[GraphPathTask], device: &Device) -> Result<f64> {
    let mut losses = Vec::new();
    for task in tasks {
        for source in supervised_sources(task)? {
            losses.push(source_loss(model, task, source, device)?.into_scalar::<f32>() as f64);
        }
    }
    ensure!(!losses.is_empty(), "graph split contains no reachable non-goal states");
    Ok(losses.iter().sum::<f64>() / losses.len() as f64)
}

fn evaluate(model: &LoadedModularNoesis, tasks: &[GraphPathTask]) -> Result<(usize, usize)> {
    let mut evaluated = 0;
    let mut shortest = 0;
    for task in tasks {
        task.validate()?;
        let mut logits = vec![-1.0e9_f32; task.node_ids.len() * GRAPH_PATH_OUTPUT_WIDTH];
        for current in supervised_sources(task)? {
            let (input, attention) = task.model_input(current)?;
            let state = model.initialize_state(task.node_ids.clone())?;
            let output = model.infer_bounded(&attention, &[0.0; GRAPH_PATH_MESSAGE_WIDTH], &input, state, REASONING_STEPS, 0.0)?;
            let offset = current * GRAPH_PATH_OUTPUT_WIDTH;
            logits[offset..offset + GRAPH_PATH_OUTPUT_WIDTH].copy_from_slice(
                &output.candidate_logits[offset..offset + GRAPH_PATH_OUTPUT_WIDTH],
            );
        }
        let (path, reached) = task.decode_route_prefix(&logits)?;
        evaluated += 1;
        if reached && is_shortest_path_reference(task, &path)? {
            shortest += 1;
        }
    }
    Ok((evaluated, shortest))
}

/// Separate reference BFS used only for the report. It does not influence
/// supervision or route decoding and is intentionally reported as same-runner.
fn is_shortest_path_reference(task: &GraphPathTask, path: &[usize]) -> Result<bool> {
    if path.first() != Some(&task.start) || path.last() != Some(&task.goal) {
        return Ok(false);
    }
    for pair in path.windows(2) {
        if !task.edges.contains(&[pair[0], pair[1]]) {
            return Ok(false);
        }
    }
    let mut distances = vec![None; task.node_ids.len()];
    distances[task.start] = Some(0_usize);
    let mut queue = std::collections::VecDeque::from([task.start]);
    while let Some(node) = queue.pop_front() {
        let next = distances[node].context("queued graph node has no distance")? + 1;
        for [from, to] in &task.edges {
            if *from == node && distances[*to].is_none() {
                distances[*to] = Some(next);
                queue.push_back(*to);
            }
        }
    }
    Ok(distances[task.goal].is_some_and(|distance| path.len() == distance + 1))
}

fn write_json(path: &Path, value: &impl Serialize) -> Result<()> {
    if path.exists() {
        bail!("refusing to overwrite report {}", path.display());
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    write_new(path, &serde_json::to_vec_pretty(value)?)?;
    Ok(())
}

fn write_new(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .with_context(|| format!("creating new file {}", path.display()))?;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_splits_are_deterministic_valid_and_disjoint() {
        let mut seen = BTreeSet::new();
        let train = make_split(12, 101, &mut seen).unwrap();
        let validation = make_split(5, 211, &mut seen).unwrap();
        let test = make_split(7, 307, &mut seen).unwrap();
        let mut replay_seen = BTreeSet::new();
        assert_eq!(train, make_split(12, 101, &mut replay_seen).unwrap());
        for task in train.iter().chain(&validation).chain(&test) {
            task.validate().unwrap();
            assert!(!supervised_sources(task).unwrap().is_empty());
        }
        let train_hash = digest_json(&train).unwrap();
        let validation_hash = digest_json(&validation).unwrap();
        let test_hash = digest_json(&test).unwrap();
        assert_ne!(train_hash, validation_hash);
        assert_ne!(train_hash, test_hash);
        assert_ne!(validation_hash, test_hash);
    }

    #[test]
    fn reference_path_check_requires_a_legal_shortest_route() {
        let task = GraphPathTask {
            node_ids: ["s", "a", "b", "g"].map(str::to_owned).to_vec(),
            edges: vec![[0, 1], [1, 3], [0, 2], [2, 3], [1, 2]],
            start: 0,
            goal: 3,
        };
        assert!(is_shortest_path_reference(&task, &[0, 1, 3]).unwrap());
        assert!(!is_shortest_path_reference(&task, &[0, 1, 2, 3]).unwrap());
        assert!(!is_shortest_path_reference(&task, &[0, 3]).unwrap());
    }
}
