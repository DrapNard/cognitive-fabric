//! Train and evaluate a native graph-path Noesis Critic.
//!
//! The Critic receives an exact typed route proposal and learns a bounded
//! continue/revise decision plus node-level diagnoses. Training examples are
//! generated from disjoint procedural graph splits and deterministic route
//! corruptions; this is a trainer smoke, not independent competence evidence.

use anyhow::{ensure, Context, Result};
use burn::{
    module::Module,
    nn::loss::{BinaryCrossEntropyLossConfig, CrossEntropyLossConfig},
    optim::{AdamConfig, GradientsParams},
    store::ModuleRecord,
    tensor::Bytes,
    tensor::{Device, Int, Tensor, TensorData},
};
use clap::Parser;
use cogfabric_jev_model::{
    checkpoint_bytes,
    graph_path_schema::{
        GraphPathTask, GRAPH_PATH_CRITIC_CANDIDATE_WIDTH, GRAPH_PATH_CRITIC_SCHEMA_ID,
        GRAPH_PATH_HIDDEN_WIDTH, GRAPH_PATH_MESSAGE_WIDTH, GRAPH_PATH_NODE_LIMIT,
        GRAPH_PATH_OBSERVATION_WIDTH, GRAPH_PATH_OUTPUT_WIDTH,
    },
    modular_noesis::{
        LoadedModularNoesis, ModularNoesisManifest, ModularNoesisModel, ModularNoesisTrainInput,
        NoesisMechanism, MODULAR_NOESIS_ARCHITECTURE_ID, MODULAR_NOESIS_ARTIFACT_VERSION,
    },
    training_checkpoint::{
        decode_noesis_training_checkpoint, encode_noesis_training_checkpoint,
        NoesisTrainingCheckpointMetadata, CHECKPOINT_FORMAT_VERSION, MAX_CHECKPOINT_STATE_BYTES,
    },
};
use rand_chacha::ChaCha8Rng;
use rand_core::{RngCore, SeedableRng};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeSet, VecDeque},
    fs,
    io::{Read, Write},
    os::unix::fs::OpenOptionsExt,
    path::{Path, PathBuf},
    time::Instant,
};

const TRAINER_ID: &str = "jev_lab.noesis_graph_critic";
const TRAINER_REVISION: &str = "0.1.0";
const MAX_GRAPHS_PER_SPLIT: usize = 1_000;
const MAX_UPDATES: usize = 20_000;
const MAX_EPOCHS: usize = 1_000;
const REASONING_STEPS: usize = 3;
const DIAGNOSIS_WEIGHT: f32 = 0.1;
const CHECKPOINT_INTERVAL_UPDATES: usize = 8;

#[derive(Clone, Parser, Debug)]
#[command(about = "Train/evaluate a native Noesis Critic on graph-path proposals")]
struct Args {
    /// Print the pinned trainer descriptor.
    #[arg(long)]
    describe: bool,
    /// Print dataset identities and limits without training.
    #[arg(long)]
    prepare_only: bool,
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
    /// Atomically persist versioned model and Adam state at bounded intervals.
    #[arg(long)]
    checkpoint_state: Option<PathBuf>,
    /// Resume from an identity-checked optimizer checkpoint.
    #[arg(long)]
    resume_state: Option<PathBuf>,
    #[arg(long)]
    expected_dataset_sha256: Option<String>,
    #[arg(long)]
    expected_train_split_sha256: Option<String>,
    #[arg(long)]
    expected_validation_split_sha256: Option<String>,
    #[arg(long)]
    expected_test_split_sha256: Option<String>,
    #[arg(long, default_value = "/tmp/jev-graph-critic-artifacts")]
    output_dir: PathBuf,
    #[arg(long, default_value = "/tmp/jev-graph-critic-report.json")]
    report: PathBuf,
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
    max_graphs_per_split: usize,
    max_optimizer_updates: usize,
    positives_per_graph: usize,
    supports_resume: bool,
}

#[derive(Serialize)]
struct PreparationReport {
    format_version: u16,
    experiment: &'static str,
    trainer_id: &'static str,
    trainer_revision: &'static str,
    architecture_id: &'static str,
    task_schema_id: &'static str,
    role: &'static str,
    capability: &'static str,
    seed: u64,
    epochs: usize,
    learning_rate: f64,
    planned_updates: usize,
    dataset: DatasetIdentity,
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
    epochs: usize,
    optimizer_updates: usize,
    learning_rate: f64,
    train_loss_start: f64,
    train_loss_end: f64,
    validation_loss: f64,
    test_examples: usize,
    test_correct: usize,
    test_valid_routes: usize,
    test_valid_routes_correct: usize,
    test_invalid_routes: usize,
    test_invalid_routes_correct: usize,
    always_revise_baseline_correct: usize,
    diagnosis_total: usize,
    diagnosis_correct: usize,
    diagnosis_all_clear_baseline_correct: usize,
    diagnosis_positive_total: usize,
    diagnosis_positive_correct: usize,
    diagnosis_accuracy: f64,
    diagnosis_positive_recall: f64,
    same_runner_accuracy: f64,
    independent_evaluation: bool,
    parameter_count: usize,
    training_seconds: f64,
    artifact_manifest_sha256: String,
    artifact_checkpoint_sha256: String,
}

#[derive(Clone, Debug, Serialize)]
struct Example {
    graph: GraphPathTask,
    proposal: Vec<usize>,
    revise: bool,
    diagnosis: Vec<f32>,
}

#[derive(Clone, Copy)]
struct UpdateRange {
    start: usize,
    end: usize,
    planned: usize,
}

fn main() -> Result<()> {
    let args = Args::parse();
    if args.describe {
        let model = new_model(&Device::flex())?;
        println!(
            "{}",
            serde_json::to_string_pretty(&descriptor(model.parameter_count()))?
        );
        return Ok(());
    }
    validate_args(&args)?;
    ensure!(
        !args.report.exists(),
        "refusing to overwrite report {}",
        args.report.display()
    );

    let (train_graphs, validation_graphs, test_graphs) = graph_splits(&args)?;
    let dataset = dataset_identity(args.seed, &train_graphs, &validation_graphs, &test_graphs)?;
    validate_expected_hash(
        "dataset",
        &args.expected_dataset_sha256,
        &dataset.dataset_sha256,
    )?;
    validate_expected_hash(
        "train split",
        &args.expected_train_split_sha256,
        &dataset.train_sha256,
    )?;
    validate_expected_hash(
        "validation split",
        &args.expected_validation_split_sha256,
        &dataset.validation_sha256,
    )?;
    validate_expected_hash(
        "test split",
        &args.expected_test_split_sha256,
        &dataset.test_sha256,
    )?;

    let train = examples(&train_graphs)?;
    let validation = examples(&validation_graphs)?;
    let test = examples(&test_graphs)?;
    let updates = args
        .epochs
        .checked_mul(train.len())
        .context("optimizer update count overflow")?;
    ensure!(
        updates <= MAX_UPDATES,
        "training exceeds the {MAX_UPDATES} update limit"
    );
    if args.prepare_only {
        let report = PreparationReport {
            format_version: 1,
            experiment: "jev_noesis_graph_critic_dataset_preparation_v1",
            trainer_id: TRAINER_ID,
            trainer_revision: TRAINER_REVISION,
            architecture_id: MODULAR_NOESIS_ARCHITECTURE_ID,
            task_schema_id: GRAPH_PATH_CRITIC_SCHEMA_ID,
            role: "critic",
            capability: "path.critic",
            seed: args.seed,
            epochs: args.epochs,
            learning_rate: args.learning_rate,
            planned_updates: updates,
            dataset,
        };
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }

    let device = Device::flex();
    let train_device = device.clone().autodiff();
    train_device.seed(args.seed);
    let mut model = new_model(&train_device)?;
    let mut optimizer = AdamConfig::new().init();
    let mut completed_updates = 0usize;
    if let Some(resume_path) = &args.resume_state {
        let checkpoint = decode_noesis_training_checkpoint(&read_checkpoint_state(resume_path)?)?;
        validate_checkpoint_identity(&checkpoint.metadata, &args, &dataset, updates, train.len())?;
        model = model.try_load_record(ModuleRecord::from_bytes(Bytes::from_bytes_vec(
            checkpoint.model_state,
        ))?)?;
        optimizer = optimizer.from_bytes(Bytes::from_bytes_vec(checkpoint.optimizer_state))?;
        completed_updates = checkpoint.metadata.completed_updates as usize;
    }
    let train_loss_start = mean_loss(&model, &train, &train_device)?;
    let started = Instant::now();
    train_updates(
        &args,
        &train,
        &dataset,
        &train_device,
        &mut model,
        &mut optimizer,
        UpdateRange {
            start: completed_updates,
            end: updates,
            planned: updates,
        },
    )?;
    let training_seconds = started.elapsed().as_secs_f64();
    let train_loss_end = mean_loss(&model, &train, &train_device)?;
    let validation_loss = mean_loss(&model, &validation, &train_device)?;
    let model = model.valid();
    let parameter_count = model.parameter_count();
    let checkpoint = checkpoint_bytes(&model)?;
    let mut manifest = ModularNoesisManifest::for_model(
        format!("noesis.graph_path_critic.seed-{}", args.seed),
        NoesisMechanism::Critic,
        &model,
        updates as u64,
        &checkpoint,
    );
    manifest.task_schema_id = Some(GRAPH_PATH_CRITIC_SCHEMA_ID.to_owned());
    let manifest_bytes = manifest.to_json_bytes()?;
    write_artifact(&args.output_dir, &manifest_bytes, &checkpoint)?;
    let stored_manifest = fs::read(args.output_dir.join("graph-critic.manifest.json"))?;
    let stored_checkpoint = fs::read(args.output_dir.join("graph-critic.manifest.bpk"))?;
    ensure!(
        stored_manifest == manifest_bytes && stored_checkpoint == checkpoint,
        "stored graph Critic artifact differs from the trained bytes"
    );
    let loaded = LoadedModularNoesis::load_bytes(&stored_manifest, &stored_checkpoint, device)?;
    let metrics = evaluate(&loaded, &test)?;
    let report = Report {
        format_version: 1,
        trainer_id: TRAINER_ID,
        trainer_revision: TRAINER_REVISION,
        architecture_id: MODULAR_NOESIS_ARCHITECTURE_ID,
        task_schema_id: GRAPH_PATH_CRITIC_SCHEMA_ID,
        role: "critic",
        capability: "path.critic",
        dataset,
        epochs: args.epochs,
        optimizer_updates: updates,
        learning_rate: args.learning_rate,
        train_loss_start,
        train_loss_end,
        validation_loss,
        test_examples: metrics.total,
        test_correct: metrics.correct,
        test_valid_routes: metrics.valid_total,
        test_valid_routes_correct: metrics.valid_correct,
        test_invalid_routes: metrics.invalid_total,
        test_invalid_routes_correct: metrics.invalid_correct,
        always_revise_baseline_correct: metrics.always_revise_correct,
        diagnosis_total: metrics.diagnosis_total,
        diagnosis_correct: metrics.diagnosis_correct,
        diagnosis_all_clear_baseline_correct: metrics.diagnosis_all_clear_baseline_correct,
        diagnosis_positive_total: metrics.diagnosis_positive_total,
        diagnosis_positive_correct: metrics.diagnosis_positive_correct,
        diagnosis_accuracy: ratio(metrics.diagnosis_correct, metrics.diagnosis_total),
        diagnosis_positive_recall: ratio(
            metrics.diagnosis_positive_correct,
            metrics.diagnosis_positive_total,
        ),
        same_runner_accuracy: ratio(metrics.correct, metrics.total),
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

fn descriptor(parameter_count: usize) -> Descriptor {
    Descriptor {
        format_version: 1,
        trainer_id: TRAINER_ID,
        trainer_revision: TRAINER_REVISION,
        architecture_id: MODULAR_NOESIS_ARCHITECTURE_ID,
        architecture_revision: MODULAR_NOESIS_ARTIFACT_VERSION.to_string(),
        task_schema_id: GRAPH_PATH_CRITIC_SCHEMA_ID,
        role: "critic",
        capability: "path.critic",
        device: "flex-cpu",
        parameter_count,
        max_nodes: GRAPH_PATH_NODE_LIMIT,
        max_graphs_per_split: MAX_GRAPHS_PER_SPLIT,
        max_optimizer_updates: MAX_UPDATES,
        positives_per_graph: 1,
        supports_resume: true,
    }
}

fn new_model(device: &Device) -> Result<ModularNoesisModel> {
    ModularNoesisModel::new(
        NoesisMechanism::Critic,
        GRAPH_PATH_OBSERVATION_WIDTH,
        GRAPH_PATH_CRITIC_CANDIDATE_WIDTH,
        GRAPH_PATH_HIDDEN_WIDTH,
        GRAPH_PATH_MESSAGE_WIDTH,
        GRAPH_PATH_OUTPUT_WIDTH,
        device,
    )
}

fn train_updates(
    args: &Args,
    train: &[Example],
    dataset: &DatasetIdentity,
    device: &Device,
    model: &mut ModularNoesisModel,
    optimizer: &mut burn::optim::ModuleOptimizer,
    update_range: UpdateRange,
) -> Result<()> {
    let UpdateRange {
        start: start_update,
        end: end_update,
        planned: planned_updates,
    } = update_range;
    ensure!(
        !train.is_empty()
            && start_update <= planned_updates
            && start_update <= end_update
            && end_update <= planned_updates
            && planned_updates <= MAX_UPDATES
            && planned_updates == args.epochs.saturating_mul(train.len()),
        "invalid graph Critic training update cursor"
    );
    let mut order = (0..train.len()).collect::<Vec<_>>();
    let mut rng = ChaCha8Rng::seed_from_u64(args.seed ^ 0x4352_4954_4943);
    let mut cursor = 0usize;
    'training: for _epoch in 0..args.epochs {
        deterministic_shuffle(&mut order, &mut rng);
        for index in &order {
            cursor += 1;
            if cursor <= start_update {
                continue;
            }
            if cursor > end_update {
                break 'training;
            }
            let loss = example_loss(model, &train[*index], device)?;
            ensure!(
                loss.clone().into_scalar::<f32>().is_finite(),
                "non-finite graph Critic training loss"
            );
            let gradients = GradientsParams::from_grads(loss.backward(), model);
            *model = optimizer.step(args.learning_rate, model.clone(), gradients);
            if args.checkpoint_state.is_some()
                && (cursor.is_multiple_of(CHECKPOINT_INTERVAL_UPDATES)
                    || cursor == end_update
                    || cursor == planned_updates)
            {
                write_checkpoint(
                    args.checkpoint_state
                        .as_deref()
                        .expect("checked checkpoint path"),
                    args,
                    dataset,
                    cursor,
                    planned_updates,
                    train.len(),
                    model,
                    optimizer,
                )?;
            }
            if cursor == end_update {
                break 'training;
            }
        }
    }
    ensure!(
        cursor >= end_update,
        "training did not reach its requested update cursor"
    );
    Ok(())
}

fn validate_checkpoint_identity(
    metadata: &NoesisTrainingCheckpointMetadata,
    args: &Args,
    dataset: &DatasetIdentity,
    planned_updates: usize,
    train_examples: usize,
) -> Result<()> {
    ensure!(
        metadata.trainer_id == TRAINER_ID
            && metadata.trainer_revision == TRAINER_REVISION
            && metadata.architecture_id == MODULAR_NOESIS_ARCHITECTURE_ID
            && metadata.architecture_revision == MODULAR_NOESIS_ARTIFACT_VERSION.to_string()
            && metadata.role == "critic"
            && metadata.seed == dataset.seed
            && metadata.max_epochs == args.epochs as u32
            && metadata.train_instances == train_examples as u32
            && metadata.learning_rate_bits == args.learning_rate.to_bits()
            && metadata.dataset_sha256 == dataset.dataset_sha256
            && metadata.train_split_sha256 == dataset.train_sha256
            && metadata.validation_split_sha256 == dataset.validation_sha256
            && metadata.test_split_sha256 == dataset.test_sha256
            && metadata.planned_updates as usize == planned_updates,
        "Graph Critic checkpoint does not match the pinned training identity"
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn write_checkpoint(
    path: &Path,
    args: &Args,
    dataset: &DatasetIdentity,
    completed_updates: usize,
    planned_updates: usize,
    train_examples: usize,
    model: &ModularNoesisModel,
    optimizer: &burn::optim::ModuleOptimizer,
) -> Result<()> {
    let model_state = model.clone().into_record().into_bytes()?.to_vec();
    let optimizer_state = optimizer.clone().into_bytes()?.to_vec();
    let metadata = NoesisTrainingCheckpointMetadata {
        format_version: CHECKPOINT_FORMAT_VERSION,
        trainer_id: TRAINER_ID.into(),
        trainer_revision: TRAINER_REVISION.into(),
        architecture_id: MODULAR_NOESIS_ARCHITECTURE_ID.into(),
        architecture_revision: MODULAR_NOESIS_ARTIFACT_VERSION.to_string(),
        role: "critic".into(),
        seed: dataset.seed,
        max_epochs: args.epochs as u32,
        train_instances: train_examples as u32,
        learning_rate_bits: args.learning_rate.to_bits(),
        dataset_sha256: dataset.dataset_sha256.clone(),
        train_split_sha256: dataset.train_sha256.clone(),
        validation_split_sha256: dataset.validation_sha256.clone(),
        test_split_sha256: dataset.test_sha256.clone(),
        teacher_model_sha256: None,
        pair_run_sha256: None,
        completed_updates: completed_updates as u32,
        planned_updates: planned_updates as u32,
        model_state_sha256: sha256(&model_state),
        optimizer_state_sha256: sha256(&optimizer_state),
    };
    validate_checkpoint_identity(&metadata, args, dataset, planned_updates, train_examples)?;
    let bytes = encode_noesis_training_checkpoint(&metadata, &model_state, &optimizer_state)?;
    atomic_write_checkpoint(path, &bytes)
}

fn read_checkpoint_state(path: &Path) -> Result<Vec<u8>> {
    let metadata = fs::symlink_metadata(path)?;
    ensure!(
        metadata.is_file()
            && !metadata.file_type().is_symlink()
            && metadata.len() > 0
            && metadata.len() <= MAX_CHECKPOINT_STATE_BYTES as u64,
        "Graph Critic checkpoint file is outside its bounds"
    );
    let mut file = fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW)
        .open(path)?;
    let mut bytes = Vec::with_capacity(metadata.len() as usize);
    file.read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() as u64 == metadata.len(),
        "Graph Critic checkpoint changed while it was read"
    );
    Ok(bytes)
}

fn atomic_write_checkpoint(path: &Path, bytes: &[u8]) -> Result<()> {
    ensure!(
        !bytes.is_empty() && bytes.len() <= MAX_CHECKPOINT_STATE_BYTES,
        "Graph Critic checkpoint exceeds its byte limit"
    );
    let parent = path.parent().context("checkpoint path has no parent")?;
    fs::create_dir_all(parent)?;
    let parent_metadata = fs::symlink_metadata(parent)?;
    ensure!(
        parent_metadata.is_dir() && !parent_metadata.file_type().is_symlink(),
        "Graph Critic checkpoint parent must be a real directory"
    );
    if let Ok(existing) = fs::symlink_metadata(path) {
        ensure!(
            existing.is_file() && !existing.file_type().is_symlink(),
            "Graph Critic checkpoint destination must be a regular file"
        );
    }
    let temporary = path.with_extension(format!("tmp-{}", std::process::id()));
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&temporary)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    fs::rename(&temporary, path)?;
    fs::File::open(parent)?.sync_all()?;
    Ok(())
}

fn validate_args(args: &Args) -> Result<()> {
    ensure!(
        (8..=MAX_GRAPHS_PER_SPLIT).contains(&args.train_graphs)
            && (4..=MAX_GRAPHS_PER_SPLIT).contains(&args.validation_graphs)
            && (4..=MAX_GRAPHS_PER_SPLIT).contains(&args.test_graphs),
        "graph split sizes are outside the bounded trainer contract"
    );
    ensure!(
        (1..=MAX_EPOCHS).contains(&args.epochs)
            && args.learning_rate.is_finite()
            && (0.0..=0.02).contains(&args.learning_rate)
            && args.learning_rate > 0.0,
        "invalid epoch or learning-rate configuration"
    );
    ensure!(
        !args.report.as_os_str().is_empty(),
        "report path must be nonempty"
    );
    ensure!(
        args.resume_state.is_none() || args.checkpoint_state.is_some(),
        "resuming requires a checkpoint output path for the next update"
    );
    ensure!(
        !args.prepare_only || (args.checkpoint_state.is_none() && args.resume_state.is_none()),
        "dataset preparation cannot read or write optimizer checkpoints"
    );
    let pins = [
        &args.expected_dataset_sha256,
        &args.expected_train_split_sha256,
        &args.expected_validation_split_sha256,
        &args.expected_test_split_sha256,
    ];
    ensure!(
        pins.iter().all(|pin| pin.is_some()) || pins.iter().all(|pin| pin.is_none()),
        "dataset hash pins must be supplied together"
    );
    ensure!(
        (args.checkpoint_state.is_none() && args.resume_state.is_none())
            || pins.iter().all(|pin| pin.is_some()),
        "checkpointing requires all exact dataset and split hashes"
    );
    for pin in pins.iter().filter_map(|pin| pin.as_ref()) {
        ensure!(
            valid_sha256(pin),
            "dataset pins must be lowercase SHA-256 values"
        );
    }
    Ok(())
}

fn graph_splits(
    args: &Args,
) -> Result<(Vec<GraphPathTask>, Vec<GraphPathTask>, Vec<GraphPathTask>)> {
    let mut identities = BTreeSet::new();
    let train = make_split(
        args.train_graphs,
        args.seed ^ 0x0054_5241_494e,
        &mut identities,
    )?;
    let validation = make_split(
        args.validation_graphs,
        args.seed ^ 0x0056_414c_4944,
        &mut identities,
    )?;
    let test = make_split(args.test_graphs, args.seed ^ 0x5445_5354, &mut identities)?;
    Ok((train, validation, test))
}

fn make_split(count: usize, seed: u64, seen: &mut BTreeSet<String>) -> Result<Vec<GraphPathTask>> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut graphs = Vec::with_capacity(count);
    let mut attempts = 0usize;
    while graphs.len() < count {
        attempts += 1;
        ensure!(
            attempts <= count.saturating_mul(32).saturating_add(64),
            "could not generate disjoint graph splits within the attempt bound"
        );
        let graph = make_graph(&mut rng);
        let identity = digest_json(&graph)?;
        if seen.insert(identity) {
            graphs.push(graph);
        }
    }
    Ok(graphs)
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

fn examples(graphs: &[GraphPathTask]) -> Result<Vec<Example>> {
    let mut result = Vec::with_capacity(graphs.len() * 4);
    for graph in graphs {
        let shortest = shortest_path(graph)?;
        let mut valid_diagnosis = vec![0.0; graph.node_ids.len()];
        result.push(Example {
            graph: graph.clone(),
            proposal: shortest.clone(),
            revise: false,
            diagnosis: std::mem::take(&mut valid_diagnosis),
        });
        result.push(non_edge_example(graph, &shortest)?);
        let mut truncated = shortest.clone();
        truncated.pop();
        if truncated.is_empty() {
            truncated.push(graph.start);
        }
        let mut diagnosis = vec![0.0; graph.node_ids.len()];
        diagnosis[*truncated.last().expect("nonempty truncated proposal")] = 1.0;
        result.push(Example {
            graph: graph.clone(),
            proposal: truncated,
            revise: true,
            diagnosis,
        });
        let mut cyclic = shortest;
        cyclic.push(graph.start);
        let mut diagnosis = vec![0.0; graph.node_ids.len()];
        diagnosis[graph.start] = 1.0;
        result.push(Example {
            graph: graph.clone(),
            proposal: cyclic,
            revise: true,
            diagnosis,
        });
    }
    Ok(result)
}

fn non_edge_example(graph: &GraphPathTask, shortest: &[usize]) -> Result<Example> {
    let count = graph.node_ids.len();
    let mut proposal = shortest.to_vec();
    let mut diagnosed = None;
    if shortest.len() >= 3 {
        for replacement in 0..count {
            if replacement == shortest[1] {
                continue;
            }
            proposal = shortest.to_vec();
            proposal[1] = replacement;
            if !proposal
                .windows(2)
                .all(|pair| graph.edges.contains(&[pair[0], pair[1]]))
            {
                diagnosed = Some(replacement);
                break;
            }
        }
    }
    if diagnosed.is_none() {
        for middle in 0..count {
            if middle == graph.start || middle == graph.goal {
                continue;
            }
            if !graph.edges.contains(&[graph.start, middle])
                || !graph.edges.contains(&[middle, graph.goal])
            {
                proposal = vec![graph.start, middle, graph.goal];
                diagnosed = Some(middle);
                break;
            }
        }
    }
    let diagnosed = diagnosed.context("could not construct a non-edge route negative")?;
    let mut diagnosis = vec![0.0; count];
    diagnosis[diagnosed] = 1.0;
    Ok(Example {
        graph: graph.clone(),
        proposal,
        revise: true,
        diagnosis,
    })
}

fn shortest_path(graph: &GraphPathTask) -> Result<Vec<usize>> {
    graph.validate()?;
    let count = graph.node_ids.len();
    let mut previous = vec![None; count];
    let mut visited = vec![false; count];
    let mut queue = VecDeque::from([graph.start]);
    visited[graph.start] = true;
    while let Some(node) = queue.pop_front() {
        if node == graph.goal {
            break;
        }
        for [from, to] in &graph.edges {
            if *from == node && !visited[*to] {
                visited[*to] = true;
                previous[*to] = Some(node);
                queue.push_back(*to);
            }
        }
    }
    ensure!(
        visited[graph.goal],
        "generated graph is unexpectedly unreachable"
    );
    let mut path = vec![graph.goal];
    while *path.last().expect("path has goal") != graph.start {
        let current = *path.last().expect("path has tail");
        path.push(previous[current].context("broken BFS predecessor")?);
    }
    path.reverse();
    Ok(path)
}

fn candidate_is_shortest(graph: &GraphPathTask, path: &[usize]) -> Result<bool> {
    graph.validate()?;
    if path.first() != Some(&graph.start)
        || path.last() != Some(&graph.goal)
        || path.iter().any(|node| *node >= graph.node_ids.len())
        || path.iter().collect::<BTreeSet<_>>().len() != path.len()
        || !path
            .windows(2)
            .all(|pair| graph.edges.contains(&[pair[0], pair[1]]))
    {
        return Ok(false);
    }
    Ok(shortest_path(graph)?.len() == path.len())
}

fn example_input(example: &Example, device: &Device) -> Result<ModularNoesisTrainInput> {
    let (input, mask) = example.graph.critic_input(&example.proposal)?;
    let count = example.graph.node_ids.len();
    Ok(ModularNoesisTrainInput {
        observation: tensor2(
            input.observation_features,
            [count, GRAPH_PATH_OBSERVATION_WIDTH],
            device,
        ),
        candidate_features: tensor2(
            input.candidate_features,
            [count, GRAPH_PATH_CRITIC_CANDIDATE_WIDTH],
            device,
        ),
        attention_mask: tensor2(
            mask.into_iter().map(f32::from).collect(),
            [count, count],
            device,
        ),
        peer_message: Tensor::zeros([count, GRAPH_PATH_MESSAGE_WIDTH], device),
        latent: Tensor::zeros([count, GRAPH_PATH_HIDDEN_WIDTH], device),
        memory: Tensor::zeros([1, GRAPH_PATH_HIDDEN_WIDTH], device),
        steps: REASONING_STEPS,
    })
}

fn example_loss(
    model: &ModularNoesisModel,
    example: &Example,
    device: &Device,
) -> Result<Tensor<1>> {
    let output = model.forward_training(example_input(example, device)?)?;
    let target = Tensor::<1, Int>::from_data(
        TensorData::new(vec![i32::from(example.revise)], [1]),
        device,
    );
    let diagnosis_target = Tensor::<2, Int>::from_data(
        TensorData::new(
            example
                .diagnosis
                .iter()
                .map(|value| *value as i32)
                .collect(),
            [example.diagnosis.len(), 1],
        ),
        device,
    );
    // Each graph contributes one valid route and three distinct corruptions.
    // Inverse-frequency weights prevent the always-revise rule from
    // minimizing the objective by ignoring valid proposals.
    let control = CrossEntropyLossConfig::new()
        .with_weights(Some(vec![3.0, 1.0, 1.0, 1.0, 1.0]))
        .init(device)
        .forward(output.control_logits, target)
        .mean();
    let diagnosis = BinaryCrossEntropyLossConfig::new()
        .with_logits(true)
        .init(device)
        .forward(output.diagnosis_logits, diagnosis_target)
        .mean();
    Ok(control + diagnosis * DIAGNOSIS_WEIGHT)
}

fn mean_loss(model: &ModularNoesisModel, examples: &[Example], device: &Device) -> Result<f64> {
    ensure!(!examples.is_empty(), "graph Critic split is empty");
    let mut total = 0.0;
    for example in examples {
        total += example_loss(model, example, device)?.into_scalar::<f32>() as f64;
    }
    Ok(total / examples.len() as f64)
}

#[derive(Default)]
struct Metrics {
    total: usize,
    correct: usize,
    valid_total: usize,
    valid_correct: usize,
    invalid_total: usize,
    invalid_correct: usize,
    always_revise_correct: usize,
    diagnosis_total: usize,
    diagnosis_correct: usize,
    diagnosis_all_clear_baseline_correct: usize,
    diagnosis_positive_total: usize,
    diagnosis_positive_correct: usize,
}

fn evaluate(model: &LoadedModularNoesis, examples: &[Example]) -> Result<Metrics> {
    let mut metrics = Metrics::default();
    for example in examples {
        ensure!(
            candidate_is_shortest(&example.graph, &example.proposal)? == !example.revise,
            "graph Critic example label disagrees with the exact path checker"
        );
        let (input, mask) = example.graph.critic_input(&example.proposal)?;
        let state = model.initialize_state(example.graph.node_ids.clone())?;
        let output = model.infer_bounded(
            &mask,
            &[0.0; GRAPH_PATH_MESSAGE_WIDTH],
            &input,
            state,
            REASONING_STEPS,
            0.0,
        )?;
        let prediction = usize::from(recommends_revision(&output.control_logits)?);
        let expected = usize::from(example.revise);
        metrics.total += 1;
        metrics.correct += usize::from(prediction == expected);
        metrics.always_revise_correct += expected;
        if example.revise {
            metrics.invalid_total += 1;
            metrics.invalid_correct += usize::from(prediction == expected);
        } else {
            metrics.valid_total += 1;
            metrics.valid_correct += usize::from(prediction == expected);
        }
        ensure!(
            output.diagnosis_logits.len() == example.diagnosis.len(),
            "graph Critic returned a malformed diagnosis vector"
        );
        for (logit, target) in output.diagnosis_logits.iter().zip(&example.diagnosis) {
            let predicted = usize::from(*logit > 0.0);
            let expected = usize::from(*target >= 0.5);
            metrics.diagnosis_total += 1;
            metrics.diagnosis_correct += usize::from(predicted == expected);
            metrics.diagnosis_all_clear_baseline_correct += usize::from(expected == 0);
            metrics.diagnosis_positive_total += expected;
            metrics.diagnosis_positive_correct += usize::from(predicted == 1 && expected == 1);
        }
    }
    Ok(metrics)
}

fn recommends_revision(control_logits: &[f32]) -> Result<bool> {
    ensure!(
        control_logits.len() == 5 && control_logits.iter().all(|value| value.is_finite()),
        "graph Critic returned malformed control logits"
    );
    let predicted_control = control_logits
        .iter()
        .enumerate()
        .max_by(|left, right| left.1.total_cmp(right.1))
        .map(|(index, _)| index)
        .context("graph Critic returned no control logits")?;
    // Continue is the only non-revision outcome for this binary task. Any
    // other learned control action remains advisory and maps to revise.
    Ok(predicted_control != 0)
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
    let dataset_sha256 = digest_json(&(
        "jev_noesis_graph_critic_dataset_v1",
        seed,
        &train_sha256,
        &validation_sha256,
        &test_sha256,
    ))?;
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

fn validate_expected_hash(name: &str, expected: &Option<String>, actual: &str) -> Result<()> {
    if let Some(expected) = expected {
        ensure!(
            expected == actual,
            "{name} digest differs from its pinned identity"
        );
    }
    Ok(())
}

fn digest_json<T: Serialize + ?Sized>(value: &T) -> Result<String> {
    Ok(sha256(&serde_json::to_vec(value)?))
}

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn valid_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn ratio(numerator: usize, denominator: usize) -> f64 {
    numerator as f64 / denominator.max(1) as f64
}

fn tensor2(values: Vec<f32>, shape: [usize; 2], device: &Device) -> Tensor<2> {
    Tensor::from_data(TensorData::new(values, shape), device)
}

fn deterministic_shuffle<T>(items: &mut [T], rng: &mut ChaCha8Rng) {
    for index in (1..items.len()).rev() {
        items.swap(index, rng.next_u32() as usize % (index + 1));
    }
}

fn write_artifact(directory: &Path, manifest: &[u8], checkpoint: &[u8]) -> Result<()> {
    if let Some(parent) = directory.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    match fs::symlink_metadata(directory) {
        Ok(metadata) => ensure!(
            metadata.is_dir()
                && !metadata.file_type().is_symlink()
                && fs::read_dir(directory)?.next().is_none(),
            "artifact destination must be a new or empty real directory"
        ),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => fs::create_dir(directory)?,
        Err(error) => return Err(error.into()),
    }
    write_new(&directory.join("graph-critic.manifest.json"), manifest)?;
    write_new(&directory.join("graph-critic.manifest.bpk"), checkpoint)?;
    Ok(())
}

fn write_json(path: &Path, value: &impl Serialize) -> Result<()> {
    write_new(path, &serde_json::to_vec_pretty(value)?)
}

fn write_new(path: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)
        .with_context(|| format!("creating new file {}", path.display()))?;
    use std::io::Write;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_splits_are_disjoint_and_repeatable() {
        let mut first_seen = BTreeSet::new();
        let first = make_split(12, 501, &mut first_seen).unwrap();
        let second = make_split(8, 502, &mut first_seen).unwrap();
        let mut replay_seen = BTreeSet::new();
        assert_eq!(first, make_split(12, 501, &mut replay_seen).unwrap());
        assert_eq!(second, make_split(8, 502, &mut replay_seen).unwrap());
        assert!(first
            .iter()
            .chain(&second)
            .all(|graph| graph.validate().is_ok()));
    }

    #[test]
    fn generated_critic_examples_keep_valid_and_invalid_labels_distinct() {
        let graph = make_graph(&mut ChaCha8Rng::seed_from_u64(101));
        let examples = examples(&[graph]).unwrap();
        assert_eq!(examples.len(), 4);
        assert_eq!(examples.iter().filter(|example| !example.revise).count(), 1);
        assert_eq!(examples.iter().filter(|example| example.revise).count(), 3);
        for example in &examples {
            let (_, mask) = example.graph.critic_input(&example.proposal).unwrap();
            assert_eq!(mask.len(), example.graph.node_ids.len().pow(2));
            assert_eq!(example.diagnosis.len(), example.graph.node_ids.len());
        }
        let valid = &examples[0];
        assert_eq!(valid.proposal.first(), Some(&valid.graph.start));
        assert_eq!(valid.proposal.last(), Some(&valid.graph.goal));
        assert!(candidate_is_shortest(&valid.graph, &valid.proposal).unwrap());
        assert!(examples[1..].iter().all(|example| !candidate_is_shortest(
            &example.graph,
            &example.proposal
        )
        .unwrap()));
    }

    #[test]
    fn trained_critic_artifact_roundtrips_with_graph_critic_schema() {
        let device = Device::flex();
        let model = new_model(&device).unwrap();
        let checkpoint = checkpoint_bytes(&model).unwrap();
        let mut manifest = ModularNoesisManifest::for_model(
            "graph-critic-test",
            NoesisMechanism::Critic,
            &model,
            1,
            &checkpoint,
        );
        manifest.task_schema_id = Some(GRAPH_PATH_CRITIC_SCHEMA_ID.into());
        let loaded = LoadedModularNoesis::load_bytes(
            &manifest.to_json_bytes().unwrap(),
            &checkpoint,
            device,
        )
        .unwrap();
        let example = examples(&[make_graph(&mut ChaCha8Rng::seed_from_u64(202))])
            .unwrap()
            .remove(0);
        let (input, mask) = example.graph.critic_input(&example.proposal).unwrap();
        let output = loaded
            .infer_bounded(
                &mask,
                &[0.0; GRAPH_PATH_MESSAGE_WIDTH],
                &input,
                loaded
                    .initialize_state(example.graph.node_ids.clone())
                    .unwrap(),
                REASONING_STEPS,
                0.0,
            )
            .unwrap();
        assert_eq!(output.control_logits.len(), 5);
        assert_eq!(output.diagnosis_logits.len(), example.graph.node_ids.len());
    }

    #[test]
    fn graph_critic_only_treats_the_continue_action_as_nonrevision() {
        assert!(!recommends_revision(&[4.0, 3.0, 0.0, 0.0, 0.0]).unwrap());
        assert!(recommends_revision(&[0.0, 3.0, 4.0, 0.0, 0.0]).unwrap());
        assert!(recommends_revision(&[0.0, 0.0, 0.0, 0.0, 1.0]).unwrap());
        assert!(recommends_revision(&[f32::NAN; 5]).is_err());
    }

    #[test]
    fn dataset_pin_rejects_a_mismatched_digest() {
        let expected = Some("a".repeat(64));
        assert!(validate_expected_hash("test split", &expected, &"b".repeat(64)).is_err());
        assert!(validate_expected_hash("test split", &expected, &"a".repeat(64)).is_ok());
    }

    #[test]
    fn optimizer_checkpoint_resume_matches_uninterrupted_training() {
        let seed = 77124;
        let mut seen = BTreeSet::new();
        let train_graphs = make_split(8, seed ^ 0x0054_5241_494e, &mut seen).unwrap();
        let validation_graphs = make_split(4, seed ^ 0x0056_414c_4944, &mut seen).unwrap();
        let test_graphs = make_split(4, seed ^ 0x5445_5354, &mut seen).unwrap();
        let dataset =
            dataset_identity(seed, &train_graphs, &validation_graphs, &test_graphs).unwrap();
        let train = examples(&train_graphs).unwrap();
        let updates = 1 * train.len();
        let checkpoint_path =
            std::env::temp_dir().join(format!("cgf-graph-critic-{}.ckpt", uuid::Uuid::new_v4()));
        let base_args = Args {
            describe: false,
            prepare_only: false,
            seed,
            train_graphs: 8,
            validation_graphs: 4,
            test_graphs: 4,
            epochs: 1,
            learning_rate: 0.001,
            checkpoint_state: None,
            resume_state: None,
            expected_dataset_sha256: Some(dataset.dataset_sha256.clone()),
            expected_train_split_sha256: Some(dataset.train_sha256.clone()),
            expected_validation_split_sha256: Some(dataset.validation_sha256.clone()),
            expected_test_split_sha256: Some(dataset.test_sha256.clone()),
            output_dir: std::env::temp_dir().join("unused-graph-critic-artifacts"),
            report: std::env::temp_dir().join("unused-graph-critic-report.json"),
        };
        let checkpoint_args = Args {
            checkpoint_state: Some(checkpoint_path.clone()),
            ..base_args.clone()
        };
        let resume_args = Args {
            resume_state: Some(checkpoint_path.clone()),
            ..checkpoint_args.clone()
        };
        validate_args(&checkpoint_args).unwrap();
        validate_args(&resume_args).unwrap();

        let train_device = Device::flex().autodiff();
        train_device.seed(seed);
        let initial_model = new_model(&train_device).unwrap();
        let mut uninterrupted = initial_model.clone();
        let mut uninterrupted_optimizer = AdamConfig::new().init();
        train_updates(
            &base_args,
            &train,
            &dataset,
            &train_device,
            &mut uninterrupted,
            &mut uninterrupted_optimizer,
            UpdateRange {
                start: 0,
                end: updates,
                planned: updates,
            },
        )
        .unwrap();

        let mut interrupted = initial_model;
        let mut interrupted_optimizer = AdamConfig::new().init();
        train_updates(
            &checkpoint_args,
            &train,
            &dataset,
            &train_device,
            &mut interrupted,
            &mut interrupted_optimizer,
            UpdateRange {
                start: 0,
                end: 8,
                planned: updates,
            },
        )
        .unwrap();
        let state =
            decode_noesis_training_checkpoint(&read_checkpoint_state(&checkpoint_path).unwrap())
                .unwrap();
        assert_eq!(state.metadata.completed_updates, 8);
        validate_checkpoint_identity(
            &state.metadata,
            &resume_args,
            &dataset,
            updates,
            train.len(),
        )
        .unwrap();
        let mut mismatched_dataset = state.metadata.clone();
        mismatched_dataset.train_split_sha256 = "0".repeat(64);
        assert!(validate_checkpoint_identity(
            &mismatched_dataset,
            &resume_args,
            &dataset,
            updates,
            train.len(),
        )
        .is_err());
        interrupted = interrupted
            .try_load_record(
                ModuleRecord::from_bytes(Bytes::from_bytes_vec(state.model_state)).unwrap(),
            )
            .unwrap();
        interrupted_optimizer = interrupted_optimizer
            .from_bytes(Bytes::from_bytes_vec(state.optimizer_state))
            .unwrap();
        train_updates(
            &resume_args,
            &train,
            &dataset,
            &train_device,
            &mut interrupted,
            &mut interrupted_optimizer,
            UpdateRange {
                start: 8,
                end: updates,
                planned: updates,
            },
        )
        .unwrap();

        let uninterrupted_loss = mean_loss(&uninterrupted, &train, &train_device).unwrap();
        let resumed_loss = mean_loss(&interrupted, &train, &train_device).unwrap();
        assert!((uninterrupted_loss - resumed_loss).abs() < 1.0e-6);
        fs::remove_file(checkpoint_path).unwrap();
    }
}
