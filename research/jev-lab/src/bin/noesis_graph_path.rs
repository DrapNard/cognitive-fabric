//! Train and evaluate the native Noesis Solver on bounded directed graphs.
//!
//! This procedural CPU experiment uses the graph-path task schema and exact
//! shortest-successor supervision. Its held-out report is same-runner evidence,
//! not an independent evaluation or a claim of broad reasoning competence.

use anyhow::{bail, ensure, Context, Result};
use burn::{
    module::Module,
    optim::{AdamConfig, GradientsParams},
    store::ModuleRecord,
    tensor::{activation, Bytes, Device, Tensor, TensorData},
};
use clap::{Parser, ValueEnum};
use cogfabric_jev_model::{
    checkpoint_bytes,
    graph_path_schema::{
        GraphPathTask, VerifierAdvice, GRAPH_PATH_CANDIDATE_WIDTH,
        GRAPH_PATH_EXPLORER_CANDIDATE_WIDTH, GRAPH_PATH_EXPLORER_SCHEMA_ID,
        GRAPH_PATH_HIDDEN_WIDTH, GRAPH_PATH_MESSAGE_WIDTH, GRAPH_PATH_NODE_LIMIT,
        GRAPH_PATH_OBSERVATION_WIDTH, GRAPH_PATH_OUTPUT_WIDTH, GRAPH_PATH_SCHEMA_ID,
        GRAPH_PATH_VERIFIER_CANDIDATE_WIDTH, GRAPH_PATH_VERIFIER_CLASS_COUNT,
        GRAPH_PATH_VERIFIER_SCHEMA_ID,
    },
    modular_noesis::{
        LoadedModularNoesis, ModularNoesisInput, ModularNoesisManifest, ModularNoesisModel,
        ModularNoesisTrainInput, NoesisMechanism, MODULAR_NOESIS_ARCHITECTURE_ID,
        MODULAR_NOESIS_ARTIFACT_VERSION,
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
    collections::BTreeSet,
    fs,
    io::{Read, Write},
    os::unix::fs::OpenOptionsExt,
    path::{Path, PathBuf},
    time::Instant,
};

const SOLVER_TRAINER_ID: &str = "jev_lab.noesis_graph_path";
const SOLVER_TRAINER_REVISION: &str = "0.1.2";
const EXPLORER_TRAINER_ID: &str = "jev_lab.noesis_graph_explorer";
const EXPLORER_TRAINER_REVISION: &str = "0.1.0";
const VERIFIER_TRAINER_ID: &str = "jev_lab.noesis_graph_verifier";
const VERIFIER_TRAINER_REVISION: &str = "0.1.0";
const MAX_GRAPHS_PER_SPLIT: usize = 2_000;
const MAX_UPDATES: usize = 20_000;
const MAX_EPOCHS: usize = 1_000;
const REASONING_STEPS: usize = 3;
const CHECKPOINT_INTERVAL_UPDATES: usize = 8;
const VERIFIER_INVALID_CLASS: usize = 0;
const VERIFIER_NON_SHORTEST_CLASS: usize = 1;
const VERIFIER_SHORTEST_CLASS: usize = 2;

#[derive(Parser, Debug)]
#[command(about = "Train/evaluate native graph-path Noesis roles on bounded directed graphs")]
struct Args {
    /// Train the Solver policy, candidate-conditioned Explorer, or advisory Verifier.
    #[arg(long, value_enum, default_value = "solver")]
    role: TrainerRole,
    /// Print the immutable trainer contract without training.
    #[arg(long)]
    describe: bool,
    /// Print deterministic dataset and split identities without training.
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
    #[arg(long)]
    checkpoint_state: Option<PathBuf>,
    #[arg(long)]
    resume_state: Option<PathBuf>,
    /// Shared inference-demand directory; checkpoint and pause at update boundaries while busy.
    #[arg(long)]
    training_pause_dir: Option<PathBuf>,
    #[arg(long)]
    expected_dataset_sha256: Option<String>,
    #[arg(long)]
    expected_train_split_sha256: Option<String>,
    #[arg(long)]
    expected_validation_split_sha256: Option<String>,
    #[arg(long)]
    expected_test_split_sha256: Option<String>,
    #[arg(long)]
    output_dir: Option<PathBuf>,
    #[arg(long)]
    report: Option<PathBuf>,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, ValueEnum)]
enum TrainerRole {
    #[default]
    Solver,
    Explorer,
    Verifier,
}

impl TrainerRole {
    fn trainer_id(self) -> &'static str {
        match self {
            Self::Solver => SOLVER_TRAINER_ID,
            Self::Explorer => EXPLORER_TRAINER_ID,
            Self::Verifier => VERIFIER_TRAINER_ID,
        }
    }

    fn trainer_revision(self) -> &'static str {
        match self {
            Self::Solver => SOLVER_TRAINER_REVISION,
            Self::Explorer => EXPLORER_TRAINER_REVISION,
            Self::Verifier => VERIFIER_TRAINER_REVISION,
        }
    }

    fn schema_id(self) -> &'static str {
        match self {
            Self::Solver => GRAPH_PATH_SCHEMA_ID,
            Self::Explorer => GRAPH_PATH_EXPLORER_SCHEMA_ID,
            Self::Verifier => GRAPH_PATH_VERIFIER_SCHEMA_ID,
        }
    }

    fn role_name(self) -> &'static str {
        match self {
            Self::Solver => "solver",
            Self::Explorer => "explorer",
            Self::Verifier => "verifier",
        }
    }

    fn capability(self) -> &'static str {
        match self {
            Self::Solver => "path.solve",
            Self::Explorer => "path.explore",
            Self::Verifier => "path.assess",
        }
    }

    fn mechanism(self) -> NoesisMechanism {
        match self {
            Self::Solver => NoesisMechanism::Solver,
            Self::Explorer => NoesisMechanism::Explorer,
            Self::Verifier => NoesisMechanism::Verifier,
        }
    }

    fn candidate_width(self) -> usize {
        match self {
            Self::Solver => GRAPH_PATH_CANDIDATE_WIDTH,
            Self::Explorer => GRAPH_PATH_EXPLORER_CANDIDATE_WIDTH,
            Self::Verifier => GRAPH_PATH_VERIFIER_CANDIDATE_WIDTH,
        }
    }

    fn output_width(self) -> usize {
        match self {
            Self::Solver | Self::Explorer => GRAPH_PATH_OUTPUT_WIDTH,
            Self::Verifier => GRAPH_PATH_VERIFIER_CLASS_COUNT,
        }
    }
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
    epochs: usize,
    optimizer_updates: usize,
    learning_rate: f64,
    train_loss_start: f64,
    train_loss_end: f64,
    validation_loss: f64,
    test_graphs: usize,
    test_reachable_tasks: usize,
    test_shortest_paths: usize,
    test_alternative_shortest_paths: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    test_correct_predictions: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    test_verifier_accuracy: Option<f64>,
    same_runner_test_success_rate: f64,
    metric_name: &'static str,
    independent_evaluation: bool,
    parameter_count: usize,
    training_seconds: f64,
    artifact_manifest_sha256: String,
    artifact_checkpoint_sha256: String,
}

#[derive(Serialize)]
struct PreparationReport {
    format_version: u16,
    experiment: &'static str,
    trainer_id: &'static str,
    trainer_revision: &'static str,
    architecture_id: &'static str,
    architecture_revision: String,
    task_schema_id: &'static str,
    role: &'static str,
    capability: &'static str,
    seed: u64,
    train_graphs: usize,
    validation_graphs: usize,
    test_graphs: usize,
    epochs: usize,
    learning_rate: f64,
    max_optimizer_updates: usize,
    parameter_count: usize,
    dataset: DatasetIdentity,
}

fn main() -> Result<()> {
    let args = Args::parse();
    if args.describe {
        let model = new_model(&Device::flex(), args.role)?;
        println!(
            "{}",
            serde_json::to_string_pretty(&descriptor(args.role, model.parameter_count()))?
        );
        return Ok(());
    }
    validate_args(&args)?;
    let output_dir = args.output_dir.clone().unwrap_or_else(|| match args.role {
        TrainerRole::Solver => PathBuf::from("/tmp/jev-graph-path-artifacts"),
        TrainerRole::Explorer => PathBuf::from("/tmp/jev-graph-path-explorer-artifacts"),
        TrainerRole::Verifier => PathBuf::from("/tmp/jev-graph-path-verifier-artifacts"),
    });
    let report_path = args.report.clone().unwrap_or_else(|| match args.role {
        TrainerRole::Solver => PathBuf::from("/tmp/jev-graph-path-report.json"),
        TrainerRole::Explorer => PathBuf::from("/tmp/jev-graph-path-explorer-report.json"),
        TrainerRole::Verifier => PathBuf::from("/tmp/jev-graph-path-verifier-report.json"),
    });
    ensure!(
        !report_path.exists(),
        "refusing to overwrite report {}",
        report_path.display()
    );

    let mut identities = BTreeSet::new();
    let train = make_split(
        args.train_graphs,
        args.seed ^ 0x0054_5241_494e,
        &mut identities,
        args.role,
    )?;
    let validation = make_split(
        args.validation_graphs,
        args.seed ^ 0x0056_414c_4944,
        &mut identities,
        args.role,
    )?;
    let test = make_split(
        args.test_graphs,
        args.seed ^ 0x5445_5354,
        &mut identities,
        args.role,
    )?;
    let dataset = dataset_identity(args.role, args.seed, &train, &validation, &test)?;
    let updates = args
        .epochs
        .checked_mul(train.len())
        .context("optimizer update count overflow")?;
    ensure!(
        updates <= MAX_UPDATES,
        "training exceeds the {MAX_UPDATES} update limit"
    );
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

    if args.prepare_only {
        let model = new_model(&Device::flex(), args.role)?;
        let report = PreparationReport {
            format_version: 1,
            experiment: match args.role {
                TrainerRole::Solver => "jev_noesis_graph_path_dataset_preparation_v1",
                TrainerRole::Explorer => "jev_noesis_graph_explorer_dataset_preparation_v1",
                TrainerRole::Verifier => "jev_noesis_graph_verifier_dataset_preparation_v1",
            },
            trainer_id: args.role.trainer_id(),
            trainer_revision: args.role.trainer_revision(),
            architecture_id: MODULAR_NOESIS_ARCHITECTURE_ID,
            architecture_revision: MODULAR_NOESIS_ARTIFACT_VERSION.to_string(),
            task_schema_id: args.role.schema_id(),
            role: args.role.role_name(),
            capability: args.role.capability(),
            seed: args.seed,
            train_graphs: train.len(),
            validation_graphs: validation.len(),
            test_graphs: test.len(),
            epochs: args.epochs,
            learning_rate: args.learning_rate,
            max_optimizer_updates: updates,
            parameter_count: model.parameter_count(),
            dataset,
        };
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }

    let device = Device::flex();
    let train_device = device.clone().autodiff();
    train_device.seed(args.seed);
    let mut model = new_model(&train_device, args.role)?;
    let mut optimizer = AdamConfig::new().init();
    let mut completed_updates = 0usize;
    if let Some(resume_path) = &args.resume_state {
        let checkpoint = decode_noesis_training_checkpoint(&read_checkpoint_state(resume_path)?)?;
        validate_checkpoint_identity(&checkpoint.metadata, &args, &dataset, updates)?;
        model = model.try_load_record(ModuleRecord::from_bytes(Bytes::from_bytes_vec(
            checkpoint.model_state,
        ))?)?;
        optimizer = optimizer.from_bytes(Bytes::from_bytes_vec(checkpoint.optimizer_state))?;
        completed_updates = checkpoint.metadata.completed_updates as usize;
    }
    let train_loss_start = mean_split_loss(&model, &train, &train_device, args.role)?;
    let started = Instant::now();
    train_updates(
        &args,
        &train,
        &dataset,
        &train_device,
        &mut model,
        &mut optimizer,
        completed_updates,
        updates,
        updates,
    )?;
    let training_seconds = started.elapsed().as_secs_f64();
    let train_loss_end = mean_split_loss(&model, &train, &train_device, args.role)?;
    let validation_loss = mean_split_loss(&model, &validation, &train_device, args.role)?;
    let model = model.valid();
    let parameter_count = model.parameter_count();
    let checkpoint = checkpoint_bytes(&model)?;
    let mut manifest = ModularNoesisManifest::for_model(
        format!(
            "noesis.graph_path.{}.seed-{}",
            args.role.role_name(),
            args.seed
        ),
        args.role.mechanism(),
        &model,
        updates as u64,
        &checkpoint,
    );
    manifest.task_schema_id = Some(args.role.schema_id().to_owned());
    let manifest_bytes = manifest.to_json_bytes()?;
    let loaded = LoadedModularNoesis::load_bytes(&manifest_bytes, &checkpoint, device)?;
    let (test_reachable_tasks, test_shortest_paths) = evaluate(&loaded, &test, args.role)?;

    if let Some(parent) = output_dir.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    match fs::symlink_metadata(&output_dir) {
        Ok(metadata) => {
            ensure!(
                metadata.is_dir() && !metadata.file_type().is_symlink(),
                "artifact destination must be a real directory"
            );
            ensure!(
                fs::read_dir(&output_dir)?.next().is_none(),
                "refusing to write into a nonempty artifact directory"
            );
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            fs::create_dir(&output_dir).with_context(|| {
                format!("creating new artifact directory {}", output_dir.display())
            })?;
        }
        Err(error) => return Err(error.into()),
    }
    let artifact_stem = match args.role {
        TrainerRole::Solver => "graph-path",
        TrainerRole::Explorer => "graph-path-explorer",
        TrainerRole::Verifier => "graph-path-verifier",
    };
    let manifest_path = output_dir.join(format!("{artifact_stem}.manifest.json"));
    let checkpoint_path = output_dir.join(format!("{artifact_stem}.manifest.bpk"));
    write_new(&manifest_path, &manifest_bytes)?;
    write_new(&checkpoint_path, &checkpoint)?;
    let report = Report {
        format_version: 1,
        trainer_id: args.role.trainer_id(),
        trainer_revision: args.role.trainer_revision(),
        architecture_id: MODULAR_NOESIS_ARCHITECTURE_ID,
        task_schema_id: args.role.schema_id(),
        role: args.role.role_name(),
        capability: args.role.capability(),
        dataset,
        epochs: args.epochs,
        optimizer_updates: updates,
        learning_rate: args.learning_rate,
        train_loss_start,
        train_loss_end,
        validation_loss,
        test_graphs: test.len(),
        test_reachable_tasks,
        test_shortest_paths: if args.role == TrainerRole::Verifier {
            0
        } else {
            test_shortest_paths
        },
        test_alternative_shortest_paths: if args.role == TrainerRole::Explorer {
            test_shortest_paths
        } else {
            0
        },
        test_correct_predictions: (args.role == TrainerRole::Verifier)
            .then_some(test_shortest_paths),
        test_verifier_accuracy: (args.role == TrainerRole::Verifier)
            .then_some(test_shortest_paths as f64 / test_reachable_tasks.max(1) as f64),
        same_runner_test_success_rate: test_shortest_paths as f64
            / test_reachable_tasks.max(1) as f64,
        metric_name: if args.role == TrainerRole::Verifier {
            "same_runner_verifier_accuracy"
        } else {
            "same_runner_test_success_rate"
        },
        independent_evaluation: false,
        parameter_count,
        training_seconds,
        artifact_manifest_sha256: sha256(&manifest_bytes),
        artifact_checkpoint_sha256: sha256(&checkpoint),
    };
    write_json(&report_path, &report)?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn train_updates(
    args: &Args,
    train: &[GraphPathTask],
    dataset: &DatasetIdentity,
    device: &Device,
    model: &mut ModularNoesisModel,
    optimizer: &mut burn::optim::ModuleOptimizer,
    start_update: usize,
    end_update: usize,
    planned_updates: usize,
) -> Result<()> {
    ensure!(
        start_update <= end_update
            && end_update <= planned_updates
            && planned_updates <= MAX_UPDATES,
        "invalid training update cursor"
    );
    for update in start_update..end_update {
        let task_index = update % train.len();
        let task = &train[task_index];
        let loss = match args.role {
            TrainerRole::Solver => {
                let source_nodes = supervised_sources(task)?;
                ensure!(
                    !source_nodes.is_empty(),
                    "training graph has no supervised source"
                );
                let source = source_nodes[(update / train.len()) % source_nodes.len()];
                source_loss(model, task, source, device)?
            }
            TrainerRole::Explorer => {
                let [first, second] = shortest_route_pair(task)?;
                let (proposal, target) = if (update / train.len()).is_multiple_of(2) {
                    (&first, &second)
                } else {
                    (&second, &first)
                };
                explorer_loss(model, task, proposal, target, device)?
            }
            TrainerRole::Verifier => {
                let examples = verifier_examples(task)?;
                let example_index = ((update / train.len()) + task_index) % examples.len();
                let (proposal, class) = &examples[example_index];
                verifier_loss(model, task, proposal, *class, device)?
            }
        };
        let scalar = loss.clone().into_scalar::<f32>();
        ensure!(scalar.is_finite(), "non-finite graph-path training loss");
        let gradients = GradientsParams::from_grads(loss.backward(), model);
        *model = optimizer.step(args.learning_rate, model.clone(), gradients);
        let completed = update + 1;
        if args.checkpoint_state.is_some()
            && (completed.is_multiple_of(CHECKPOINT_INTERVAL_UPDATES) || completed == end_update)
        {
            write_checkpoint(
                args.checkpoint_state.as_deref().unwrap(),
                args,
                dataset,
                completed,
                planned_updates,
                model,
                optimizer,
            )?;
        }
        if let Some(directory) = &args.training_pause_dir {
            if cogfabric_jev_model::training_control::inference_is_active(directory)? {
                let checkpoint_path = args
                    .checkpoint_state
                    .as_deref()
                    .context("Inference-priority training requires optimizer checkpoints")?;
                // Persist model and optimizer immediately at the safe update boundary
                // before sleeping; continue with the same in-memory state when demand clears.
                write_checkpoint(
                    checkpoint_path,
                    args,
                    dataset,
                    completed,
                    planned_updates,
                    model,
                    optimizer,
                )?;
                cogfabric_jev_model::training_control::wait_until_inference_idle(directory)?;
            }
        }
    }
    Ok(())
}

fn validate_args(args: &Args) -> Result<()> {
    ensure!(
        args.training_pause_dir.is_none() || args.checkpoint_state.is_some(),
        "inference-priority training requires an optimizer checkpoint path"
    );
    ensure!(
        (8..=MAX_GRAPHS_PER_SPLIT).contains(&args.train_graphs)
            && (4..=MAX_GRAPHS_PER_SPLIT).contains(&args.validation_graphs)
            && (4..=MAX_GRAPHS_PER_SPLIT).contains(&args.test_graphs),
        "each split must contain 1..={MAX_GRAPHS_PER_SPLIT} graphs"
    );
    ensure!(
        (1..=MAX_EPOCHS).contains(&args.epochs),
        "epochs exceed the bounded trainer contract"
    );
    ensure!(
        args.learning_rate.is_finite()
            && (0.0..=0.02).contains(&args.learning_rate)
            && args.learning_rate > 0.0,
        "learning rate must be finite and in (0, 0.02]"
    );
    ensure!(
        args.resume_state.is_none() || args.checkpoint_state.is_some(),
        "resuming requires a checkpoint output path for the next update"
    );
    ensure!(
        args.report
            .as_ref()
            .is_none_or(|path| !path.as_os_str().is_empty()),
        "report path must be nonempty"
    );
    ensure!(
        args.output_dir
            .as_ref()
            .is_none_or(|path| !path.as_os_str().is_empty()),
        "output path must be nonempty"
    );
    Ok(())
}

fn descriptor(role: TrainerRole, parameter_count: usize) -> Descriptor {
    Descriptor {
        format_version: 1,
        trainer_id: role.trainer_id(),
        trainer_revision: role.trainer_revision(),
        architecture_id: MODULAR_NOESIS_ARCHITECTURE_ID,
        architecture_revision: MODULAR_NOESIS_ARTIFACT_VERSION.to_string(),
        task_schema_id: role.schema_id(),
        role: role.role_name(),
        capability: role.capability(),
        device: "flex-cpu",
        parameter_count,
        max_nodes: GRAPH_PATH_NODE_LIMIT,
        max_edges: 256,
        max_graphs_per_split: MAX_GRAPHS_PER_SPLIT,
        max_optimizer_updates: MAX_UPDATES,
        supports_resume: true,
    }
}

fn new_model(device: &Device, role: TrainerRole) -> Result<ModularNoesisModel> {
    ModularNoesisModel::new(
        role.mechanism(),
        GRAPH_PATH_OBSERVATION_WIDTH,
        role.candidate_width(),
        GRAPH_PATH_HIDDEN_WIDTH,
        GRAPH_PATH_MESSAGE_WIDTH,
        role.output_width(),
        device,
    )
}

fn make_split(
    count: usize,
    seed: u64,
    seen: &mut BTreeSet<String>,
    role: TrainerRole,
) -> Result<Vec<GraphPathTask>> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut tasks = Vec::with_capacity(count);
    let mut attempts = 0usize;
    while tasks.len() < count {
        attempts += 1;
        ensure!(
            attempts <= count.saturating_mul(32).saturating_add(64),
            "could not generate disjoint graph splits within the attempt bound"
        );
        let mut task = make_graph(&mut rng);
        if role == TrainerRole::Verifier {
            add_verifier_detour(&mut task)?;
        }
        if matches!(role, TrainerRole::Explorer | TrainerRole::Verifier)
            && shortest_route_pair(&task).is_err()
        {
            continue;
        }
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
    // Keep two equal-length branches so Explorer supervision always contains
    // a real alternate shortest route. Additional nodes extend the shared
    // suffix and random topological identities vary action labels per split.
    let mut edges = BTreeSet::from([
        [order[0], order[1]],
        [order[0], order[2]],
        [order[1], order[3]],
        [order[2], order[3]],
    ]);
    for pair in order[3..].windows(2) {
        edges.insert([pair[0], pair[1]]);
    }
    GraphPathTask {
        node_ids: (0..count).map(|index| format!("n{index}")).collect(),
        edges: edges.into_iter().collect(),
        start: order[0],
        goal: order[count - 1],
    }
}

fn add_verifier_detour(task: &mut GraphPathTask) -> Result<()> {
    let mut branches = task
        .edges
        .iter()
        .filter_map(|[from, to]| (*from == task.start).then_some(*to))
        .collect::<Vec<_>>();
    branches.sort_unstable();
    ensure!(
        branches.len() == 2,
        "Verifier graph must have two start branches"
    );
    let detour = [branches[0], branches[1]];
    ensure!(
        task.edges.iter().any(|[from, _]| *from == detour[0])
            && task.edges.iter().any(|[from, _]| *from == detour[1]),
        "Verifier detour branches must reach the goal"
    );
    task.edges.push(detour);
    task.edges.sort_unstable();
    task.edges.dedup();
    task.validate()
}

fn dataset_identity(
    role: TrainerRole,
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
        trainer_id: role.trainer_id(),
        trainer_revision: role.trainer_revision(),
        task_schema_id: role.schema_id(),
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

fn validate_expected_hash(name: &str, expected: &Option<String>, actual: &str) -> Result<()> {
    if let Some(expected) = expected {
        ensure!(
            is_sha256(expected) && expected == actual,
            "{name} SHA-256 does not match the durable job pin"
        );
    }
    Ok(())
}

fn is_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn validate_checkpoint_identity(
    metadata: &NoesisTrainingCheckpointMetadata,
    args: &Args,
    dataset: &DatasetIdentity,
    planned_updates: usize,
) -> Result<()> {
    ensure!(
        metadata.trainer_id == args.role.trainer_id()
            && metadata.trainer_revision == args.role.trainer_revision()
            && metadata.architecture_id == MODULAR_NOESIS_ARCHITECTURE_ID
            && metadata.architecture_revision == MODULAR_NOESIS_ARTIFACT_VERSION.to_string()
            && metadata.role == args.role.role_name()
            && metadata.seed == dataset.seed
            && metadata.max_epochs == args.epochs as u32
            && metadata.train_instances == dataset.train_graphs as u32
            && metadata.learning_rate_bits == args.learning_rate.to_bits()
            && metadata.dataset_sha256 == dataset.dataset_sha256
            && metadata.train_split_sha256 == dataset.train_sha256
            && metadata.validation_split_sha256 == dataset.validation_sha256
            && metadata.test_split_sha256 == dataset.test_sha256
            && metadata.planned_updates as usize == planned_updates,
        "Graph-path checkpoint does not match the pinned training job"
    );
    Ok(())
}

fn write_checkpoint(
    path: &Path,
    args: &Args,
    dataset: &DatasetIdentity,
    completed_updates: usize,
    planned_updates: usize,
    model: &ModularNoesisModel,
    optimizer: &burn::optim::ModuleOptimizer,
) -> Result<()> {
    let model_state = model.clone().into_record().into_bytes()?.to_vec();
    let optimizer_state = optimizer.clone().into_bytes()?.to_vec();
    let metadata = NoesisTrainingCheckpointMetadata {
        format_version: CHECKPOINT_FORMAT_VERSION,
        trainer_id: args.role.trainer_id().into(),
        trainer_revision: args.role.trainer_revision().into(),
        architecture_id: MODULAR_NOESIS_ARCHITECTURE_ID.into(),
        architecture_revision: MODULAR_NOESIS_ARTIFACT_VERSION.to_string(),
        role: args.role.role_name().into(),
        seed: dataset.seed,
        max_epochs: args.epochs as u32,
        train_instances: dataset.train_graphs as u32,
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
    validate_checkpoint_identity(&metadata, args, dataset, planned_updates)?;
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
        "Graph-path checkpoint file is outside its bounds"
    );
    let mut file = fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW)
        .open(path)?;
    let mut bytes = Vec::with_capacity(metadata.len() as usize);
    file.read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() as u64 == metadata.len(),
        "Graph-path checkpoint changed while it was read"
    );
    Ok(bytes)
}

fn atomic_write_checkpoint(path: &Path, bytes: &[u8]) -> Result<()> {
    ensure!(
        !bytes.is_empty() && bytes.len() <= MAX_CHECKPOINT_STATE_BYTES,
        "Graph-path checkpoint exceeds its byte limit"
    );
    let parent = path.parent().context("checkpoint path has no parent")?;
    fs::create_dir_all(parent)?;
    let parent_metadata = fs::symlink_metadata(parent)?;
    ensure!(
        parent_metadata.is_dir() && !parent_metadata.file_type().is_symlink(),
        "Graph-path checkpoint parent must be a real directory"
    );
    if let Ok(existing) = fs::symlink_metadata(path) {
        ensure!(
            existing.is_file() && !existing.file_type().is_symlink(),
            "Graph-path checkpoint destination must be a regular file"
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

fn tensor2(values: Vec<f32>, shape: [usize; 2], device: &Device) -> Tensor<2> {
    Tensor::from_data(TensorData::new(values, shape), device)
}

fn training_input(
    task: &GraphPathTask,
    current: usize,
    device: &Device,
) -> Result<ModularNoesisTrainInput> {
    let (input, attention) = task.model_input(current)?;
    training_input_from(task, input, attention, GRAPH_PATH_CANDIDATE_WIDTH, device)
}

fn explorer_training_input(
    task: &GraphPathTask,
    proposal: &[usize],
    device: &Device,
) -> Result<ModularNoesisTrainInput> {
    let (input, attention) = task.explorer_input(proposal)?;
    training_input_from(
        task,
        input,
        attention,
        GRAPH_PATH_EXPLORER_CANDIDATE_WIDTH,
        device,
    )
}

fn verifier_training_input(
    task: &GraphPathTask,
    proposal: &[usize],
    device: &Device,
) -> Result<ModularNoesisTrainInput> {
    let (input, attention) = task.verifier_input(proposal)?;
    training_input_from(
        task,
        input,
        attention,
        GRAPH_PATH_VERIFIER_CANDIDATE_WIDTH,
        device,
    )
}

fn training_input_from(
    task: &GraphPathTask,
    input: ModularNoesisInput,
    attention: Vec<u8>,
    candidate_width: usize,
    device: &Device,
) -> Result<ModularNoesisTrainInput> {
    let count = task.node_ids.len();
    Ok(ModularNoesisTrainInput {
        observation: tensor2(
            input.observation_features,
            [count, GRAPH_PATH_OBSERVATION_WIDTH],
            device,
        ),
        candidate_features: tensor2(input.candidate_features, [count, candidate_width], device),
        attention_mask: tensor2(
            attention.into_iter().map(f32::from).collect(),
            [count, count],
            device,
        ),
        peer_message: Tensor::zeros([count, GRAPH_PATH_MESSAGE_WIDTH], device),
        latent: Tensor::zeros([count, GRAPH_PATH_HIDDEN_WIDTH], device),
        memory: Tensor::zeros([1, GRAPH_PATH_HIDDEN_WIDTH], device),
        steps: REASONING_STEPS,
    })
}

fn source_loss(
    model: &ModularNoesisModel,
    task: &GraphPathTask,
    current: usize,
    device: &Device,
) -> Result<Tensor<1>> {
    let (targets, row_weights) = task.shortest_successor_targets()?;
    ensure!(
        row_weights[current] > 0.0,
        "selected graph source has no shortest-successor target"
    );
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
    let selected_weights = (0..count)
        .map(|row| if row == current { 1.0 } else { 0.0 })
        .collect::<Vec<_>>();
    let masked = output.candidate_logits
        + (tensor2(legal, [count, GRAPH_PATH_OUTPUT_WIDTH], device).neg() + 1.0) * -10_000.0;
    let probabilities = activation::softmax(masked, 1);
    let target_tensor = tensor2(targets, [count, GRAPH_PATH_OUTPUT_WIDTH], device);
    let weighted_log_success = ((probabilities * target_tensor)
        .sum_dim(1)
        .clamp_min(1.0e-8)
        .log())
        * tensor2(selected_weights, [count, 1], device);
    Ok((weighted_log_success.sum().mean() * -1.0) / row_weights[current].max(1.0))
}

fn explorer_loss(
    model: &ModularNoesisModel,
    task: &GraphPathTask,
    proposal: &[usize],
    target_path: &[usize],
    device: &Device,
) -> Result<Tensor<1>> {
    ensure!(
        target_path.len() >= 2
            && target_path.first() == Some(&task.start)
            && target_path.last() == Some(&task.goal)
            && target_path
                .windows(2)
                .all(|pair| task.edges.contains(&[pair[0], pair[1]])),
        "Explorer target must be a complete legal route"
    );
    let input = explorer_training_input(task, proposal, device)?;
    let output = model.forward_training(input)?;
    let count = task.node_ids.len();
    let (_, all_weights) = task.shortest_successor_targets()?;
    let mut targets = vec![0.0_f32; count * GRAPH_PATH_OUTPUT_WIDTH];
    let mut weights = vec![0.0_f32; count];
    for pair in target_path.windows(2) {
        targets[pair[0] * GRAPH_PATH_OUTPUT_WIDTH + pair[1]] = 1.0;
        weights[pair[0]] = 1.0;
    }
    ensure!(
        target_path
            .windows(2)
            .all(|pair| all_weights[pair[0]] > 0.0),
        "Explorer target includes a node without a shortest-successor label"
    );
    let mut legal = vec![0.0_f32; count * GRAPH_PATH_OUTPUT_WIDTH];
    for [from, to] in &task.edges {
        legal[*from * GRAPH_PATH_OUTPUT_WIDTH + *to] = 1.0;
    }
    for node in 0..count {
        if !legal[node * GRAPH_PATH_OUTPUT_WIDTH..(node + 1) * GRAPH_PATH_OUTPUT_WIDTH]
            .iter()
            .any(|value| *value > 0.0)
        {
            legal[node * GRAPH_PATH_OUTPUT_WIDTH + node] = 1.0;
        }
    }
    let masked = output.candidate_logits
        + (tensor2(legal, [count, GRAPH_PATH_OUTPUT_WIDTH], device).neg() + 1.0) * -10_000.0;
    let probabilities = activation::softmax(masked, 1);
    let weighted_log_success = ((probabilities
        * tensor2(targets, [count, GRAPH_PATH_OUTPUT_WIDTH], device))
    .sum_dim(1)
    .clamp_min(1.0e-8)
    .log())
        * tensor2(weights, [count, 1], device);
    Ok((weighted_log_success.sum().mean() * -1.0) / target_path.len().saturating_sub(1) as f32)
}

fn verifier_loss(
    model: &ModularNoesisModel,
    task: &GraphPathTask,
    proposal: &[usize],
    target_class: usize,
    device: &Device,
) -> Result<Tensor<1>> {
    ensure!(
        target_class < GRAPH_PATH_VERIFIER_CLASS_COUNT
            && route_class(task, proposal)? == target_class,
        "Verifier target class disagrees with the graph-path reference"
    );
    let output = model.forward_training(verifier_training_input(task, proposal, device)?)?;
    let count = task.node_ids.len();
    ensure!(
        output.candidate_logits.dims() == [count, GRAPH_PATH_VERIFIER_CLASS_COUNT],
        "Verifier model output does not match its three-class contract"
    );
    let probabilities = activation::softmax(output.candidate_logits, 1);
    let mut targets = vec![0.0_f32; count * GRAPH_PATH_VERIFIER_CLASS_COUNT];
    for row in 0..count {
        targets[row * GRAPH_PATH_VERIFIER_CLASS_COUNT + target_class] = 1.0;
    }
    let correct_class_probability = (probabilities
        * tensor2(targets, [count, GRAPH_PATH_VERIFIER_CLASS_COUNT], device))
    .sum_dim(1)
    .clamp_min(1.0e-8)
    .log();
    Ok(correct_class_probability.mean() * -1.0)
}

fn supervised_sources(task: &GraphPathTask) -> Result<Vec<usize>> {
    let (_, weights) = task.shortest_successor_targets()?;
    Ok(weights
        .iter()
        .enumerate()
        .filter_map(|(node, weight)| (*weight > 0.0).then_some(node))
        .collect())
}

fn shortest_route_pair(task: &GraphPathTask) -> Result<[Vec<usize>; 2]> {
    task.validate()?;
    let count = task.node_ids.len();
    let mut reverse = vec![Vec::new(); count];
    for [from, to] in &task.edges {
        reverse[*to].push(*from);
    }
    let mut distance = vec![None; count];
    distance[task.goal] = Some(0_usize);
    let mut queue = std::collections::VecDeque::from([task.goal]);
    while let Some(node) = queue.pop_front() {
        let next = distance[node].expect("queued nodes have a distance") + 1;
        for predecessor in &reverse[node] {
            if distance[*predecessor].is_none() {
                distance[*predecessor] = Some(next);
                queue.push_back(*predecessor);
            }
        }
    }
    ensure!(
        distance[task.start].is_some(),
        "graph-path goal is unreachable"
    );

    fn collect(
        task: &GraphPathTask,
        distance: &[Option<usize>],
        current: usize,
        path: &mut Vec<usize>,
        routes: &mut Vec<Vec<usize>>,
    ) {
        if routes.len() >= 2 {
            return;
        }
        if current == task.goal {
            routes.push(path.clone());
            return;
        }
        let remaining = distance[current].expect("reachable route node has a distance");
        let mut successors = task
            .edges
            .iter()
            .filter_map(|[from, to]| {
                (*from == current && distance[*to].is_some_and(|next| next + 1 == remaining))
                    .then_some(*to)
            })
            .collect::<Vec<_>>();
        successors.sort_unstable();
        for next in successors {
            path.push(next);
            collect(task, distance, next, path, routes);
            path.pop();
            if routes.len() >= 2 {
                break;
            }
        }
    }

    let mut routes = Vec::with_capacity(2);
    collect(
        task,
        &distance,
        task.start,
        &mut vec![task.start],
        &mut routes,
    );
    ensure!(
        routes.len() >= 2,
        "graph does not contain two shortest routes"
    );
    Ok([routes.remove(0), routes.remove(0)])
}

fn enumerate_simple_paths(task: &GraphPathTask) -> Result<Vec<Vec<usize>>> {
    task.validate()?;
    fn visit(
        task: &GraphPathTask,
        current: usize,
        path: &mut Vec<usize>,
        routes: &mut Vec<Vec<usize>>,
        expanded: &mut usize,
    ) -> Result<()> {
        *expanded = expanded.saturating_add(1);
        ensure!(
            *expanded <= 4096,
            "Verifier route enumeration exceeded its bound"
        );
        if current == task.goal {
            if routes.len() < 64 {
                routes.push(path.clone());
            }
            return Ok(());
        }
        if path.len() >= GRAPH_PATH_NODE_LIMIT || routes.len() >= 64 {
            return Ok(());
        }
        let mut successors = task
            .edges
            .iter()
            .filter_map(|[from, to]| (*from == current).then_some(*to))
            .filter(|next| !path.contains(next))
            .collect::<Vec<_>>();
        successors.sort_unstable();
        for next in successors {
            path.push(next);
            visit(task, next, path, routes, expanded)?;
            path.pop();
            if routes.len() >= 64 {
                break;
            }
        }
        Ok(())
    }

    let mut routes = Vec::new();
    let mut expanded = 0;
    visit(
        task,
        task.start,
        &mut vec![task.start],
        &mut routes,
        &mut expanded,
    )?;
    routes.sort_by(|left, right| left.len().cmp(&right.len()).then_with(|| left.cmp(right)));
    Ok(routes)
}

fn route_class(task: &GraphPathTask, path: &[usize]) -> Result<usize> {
    task.validate()?;
    let mut visited = BTreeSet::new();
    let valid = path.len() >= 2
        && path.len() <= GRAPH_PATH_NODE_LIMIT
        && path.first() == Some(&task.start)
        && path.last() == Some(&task.goal)
        && path
            .iter()
            .all(|node| *node < task.node_ids.len() && visited.insert(*node))
        && path
            .windows(2)
            .all(|pair| task.edges.contains(&[pair[0], pair[1]]));
    if !valid {
        return Ok(VERIFIER_INVALID_CLASS);
    }
    if is_shortest_path_reference(task, path)? {
        Ok(VERIFIER_SHORTEST_CLASS)
    } else {
        Ok(VERIFIER_NON_SHORTEST_CLASS)
    }
}

fn verifier_examples(task: &GraphPathTask) -> Result<Vec<(Vec<usize>, usize)>> {
    let [first, second] = shortest_route_pair(task)?;
    let routes = enumerate_simple_paths(task)?;
    let non_shortest = routes
        .into_iter()
        .find(|path| path.len() > first.len())
        .ok_or_else(|| anyhow::anyhow!("Verifier graph has no valid non-shortest route"))?;
    let invalid = if task.edges.contains(&[task.start, task.goal]) {
        vec![task.start, task.start, task.goal]
    } else {
        vec![task.start, task.goal]
    };
    let examples = vec![
        (first, VERIFIER_SHORTEST_CLASS),
        (second, VERIFIER_SHORTEST_CLASS),
        (non_shortest, VERIFIER_NON_SHORTEST_CLASS),
        (invalid, VERIFIER_INVALID_CLASS),
    ];
    for (path, class) in &examples {
        ensure!(
            route_class(task, path)? == *class,
            "Verifier example labels do not match the independent route checker"
        );
    }
    Ok(examples)
}

fn mean_split_loss(
    model: &ModularNoesisModel,
    tasks: &[GraphPathTask],
    device: &Device,
    role: TrainerRole,
) -> Result<f64> {
    let mut losses = Vec::new();
    for task in tasks {
        match role {
            TrainerRole::Solver => {
                for source in supervised_sources(task)? {
                    losses.push(
                        source_loss(model, task, source, device)?.into_scalar::<f32>() as f64,
                    );
                }
            }
            TrainerRole::Explorer => {
                let [first, second] = shortest_route_pair(task)?;
                losses.push(
                    explorer_loss(model, task, &first, &second, device)?.into_scalar::<f32>()
                        as f64,
                );
                losses.push(
                    explorer_loss(model, task, &second, &first, device)?.into_scalar::<f32>()
                        as f64,
                );
            }
            TrainerRole::Verifier => {
                for (proposal, class) in verifier_examples(task)? {
                    losses.push(
                        verifier_loss(model, task, &proposal, class, device)?.into_scalar::<f32>()
                            as f64,
                    );
                }
            }
        }
    }
    ensure!(
        !losses.is_empty(),
        "graph split contains no reachable non-goal states"
    );
    Ok(losses.iter().sum::<f64>() / losses.len() as f64)
}

fn evaluate(
    model: &LoadedModularNoesis,
    tasks: &[GraphPathTask],
    role: TrainerRole,
) -> Result<(usize, usize)> {
    let mut evaluated = 0;
    let mut shortest = 0;
    for task in tasks {
        task.validate()?;
        match role {
            TrainerRole::Solver => {
                let mut logits = vec![-1.0e9_f32; task.node_ids.len() * GRAPH_PATH_OUTPUT_WIDTH];
                for current in supervised_sources(task)? {
                    let (input, attention) = task.model_input(current)?;
                    let state = model.initialize_state(task.node_ids.clone())?;
                    let output = model.infer_bounded(
                        &attention,
                        &[0.0; GRAPH_PATH_MESSAGE_WIDTH],
                        &input,
                        state,
                        REASONING_STEPS,
                        0.0,
                    )?;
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
            TrainerRole::Explorer => {
                let [first, second] = shortest_route_pair(task)?;
                for proposal in [&first, &second] {
                    let (input, attention) = task.explorer_input(proposal)?;
                    let state = model.initialize_state(task.node_ids.clone())?;
                    let output = model.infer_bounded(
                        &attention,
                        &[0.0; GRAPH_PATH_MESSAGE_WIDTH],
                        &input,
                        state,
                        REASONING_STEPS,
                        0.0,
                    )?;
                    let (path, reached) = task.decode_route_prefix(&output.candidate_logits)?;
                    evaluated += 1;
                    if reached && path != *proposal && is_shortest_path_reference(task, &path)? {
                        // A distinct shortest path is accepted as exploration;
                        // it need not reproduce the one deterministic teacher.
                        shortest += 1;
                    }
                }
            }
            TrainerRole::Verifier => {
                for (proposal, expected_class) in verifier_examples(task)? {
                    let (input, attention) = task.verifier_input(&proposal)?;
                    let state = model.initialize_state(task.node_ids.clone())?;
                    let output = model.infer_bounded(
                        &attention,
                        &[0.0; GRAPH_PATH_MESSAGE_WIDTH],
                        &input,
                        state,
                        REASONING_STEPS,
                        0.0,
                    )?;
                    let advice = task.decode_verifier_advice(&output.candidate_logits)?;
                    evaluated += 1;
                    if verifier_advice_class(advice) == expected_class {
                        shortest += 1;
                    }
                }
            }
        }
    }
    Ok((evaluated, shortest))
}

fn verifier_advice_class(advice: VerifierAdvice) -> usize {
    match advice {
        VerifierAdvice::Invalid => VERIFIER_INVALID_CLASS,
        VerifierAdvice::ValidButNonShortest => VERIFIER_NON_SHORTEST_CLASS,
        VerifierAdvice::ValidShortest => VERIFIER_SHORTEST_CLASS,
    }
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

    fn test_args(
        seed: u64,
        checkpoint_state: Option<PathBuf>,
        resume_state: Option<PathBuf>,
    ) -> Args {
        Args {
            role: TrainerRole::Solver,
            describe: false,
            prepare_only: false,
            seed,
            train_graphs: 8,
            validation_graphs: 4,
            test_graphs: 4,
            epochs: 2,
            learning_rate: 0.001,
            checkpoint_state,
            resume_state,
            training_pause_dir: None,
            expected_dataset_sha256: None,
            expected_train_split_sha256: None,
            expected_validation_split_sha256: None,
            expected_test_split_sha256: None,
            output_dir: Some(PathBuf::from("unused-artifacts")),
            report: Some(PathBuf::from("unused-report.json")),
        }
    }

    #[test]
    fn generated_splits_are_deterministic_valid_and_disjoint() {
        let mut seen = BTreeSet::new();
        let train = make_split(12, 101, &mut seen, TrainerRole::Solver).unwrap();
        let validation = make_split(5, 211, &mut seen, TrainerRole::Solver).unwrap();
        let test = make_split(7, 307, &mut seen, TrainerRole::Solver).unwrap();
        let mut replay_seen = BTreeSet::new();
        assert_eq!(
            train,
            make_split(12, 101, &mut replay_seen, TrainerRole::Solver).unwrap()
        );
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
    fn explorer_training_data_contains_two_distinct_shortest_routes() {
        let task = make_graph(&mut ChaCha8Rng::seed_from_u64(7751));
        let [first, second] = shortest_route_pair(&task).unwrap();
        assert_ne!(first, second);
        assert!(is_shortest_path_reference(&task, &first).unwrap());
        assert!(is_shortest_path_reference(&task, &second).unwrap());
        let (input, _) = task.explorer_input(&first).unwrap();
        assert_eq!(input.candidate_features.len(), task.node_ids.len() * 2);
    }

    #[test]
    fn verifier_examples_cover_three_distinct_assessments_and_exact_route_encoding() {
        let mut task = make_graph(&mut ChaCha8Rng::seed_from_u64(7752));
        add_verifier_detour(&mut task).unwrap();
        let examples = verifier_examples(&task).unwrap();
        assert_eq!(examples.len(), 4);
        assert_eq!(examples[0].1, VERIFIER_SHORTEST_CLASS);
        assert_eq!(examples[1].1, VERIFIER_SHORTEST_CLASS);
        assert_eq!(examples[2].1, VERIFIER_NON_SHORTEST_CLASS);
        assert_eq!(examples[3].1, VERIFIER_INVALID_CLASS);
        assert!(is_shortest_path_reference(&task, &examples[0].0).unwrap());
        assert!(is_shortest_path_reference(&task, &examples[1].0).unwrap());
        assert_eq!(
            route_class(&task, &examples[2].0).unwrap(),
            VERIFIER_NON_SHORTEST_CLASS
        );
        assert_eq!(
            route_class(&task, &examples[3].0).unwrap(),
            VERIFIER_INVALID_CLASS
        );
        let (input, _) = task.verifier_input(&examples[2].0).unwrap();
        assert_eq!(
            input.candidate_features.len(),
            task.node_ids.len() * GRAPH_PATH_VERIFIER_CANDIDATE_WIDTH
        );
        assert_eq!(input.candidate_hypothesis.unwrap().values.len(), 1);
    }

    #[test]
    fn verifier_role_trains_and_reloads_an_advisory_artifact() {
        let seed = 55222;
        let mut seen = BTreeSet::new();
        let train =
            make_split(8, seed ^ 0x0054_5241_494e, &mut seen, TrainerRole::Verifier).unwrap();
        let validation =
            make_split(4, seed ^ 0x0056_414c_4944, &mut seen, TrainerRole::Verifier).unwrap();
        let test =
            make_split(4, seed ^ 0x0000_5445_5354, &mut seen, TrainerRole::Verifier).unwrap();
        let dataset =
            dataset_identity(TrainerRole::Verifier, seed, &train, &validation, &test).unwrap();
        let device = Device::flex();
        let train_device = device.clone().autodiff();
        train_device.seed(seed);
        let mut model = new_model(&train_device, TrainerRole::Verifier).unwrap();
        let initial_loss =
            mean_split_loss(&model, &train, &train_device, TrainerRole::Verifier).unwrap();
        let args = Args {
            role: TrainerRole::Verifier,
            ..test_args(seed, None, None)
        };
        let mut optimizer = AdamConfig::new().init();
        train_updates(
            &args,
            &train,
            &dataset,
            &train_device,
            &mut model,
            &mut optimizer,
            0,
            16,
            16,
        )
        .unwrap();
        let trained_loss =
            mean_split_loss(&model, &train, &train_device, TrainerRole::Verifier).unwrap();
        assert!(initial_loss.is_finite() && trained_loss.is_finite());
        let valid_model = model.valid();
        let checkpoint = checkpoint_bytes(&valid_model).unwrap();
        let mut manifest = ModularNoesisManifest::for_model(
            "graph-path-verifier-training-test",
            NoesisMechanism::Verifier,
            &valid_model,
            16,
            &checkpoint,
        );
        manifest.task_schema_id = Some(GRAPH_PATH_VERIFIER_SCHEMA_ID.into());
        let manifest_bytes = manifest.to_json_bytes().unwrap();
        let loaded = LoadedModularNoesis::load_bytes(&manifest_bytes, &checkpoint, device).unwrap();
        let (evaluated, correct) = evaluate(&loaded, &test, TrainerRole::Verifier).unwrap();
        assert_eq!(evaluated, test.len() * 4);
        assert!(correct <= evaluated);
        assert!(
            mean_split_loss(&model, &validation, &train_device, TrainerRole::Verifier)
                .unwrap()
                .is_finite()
        );
    }

    #[test]
    fn explorer_role_trains_and_evaluates_candidate_conditioned_alternatives() {
        let seed = 55221;
        let mut seen = BTreeSet::new();
        let train =
            make_split(8, seed ^ 0x0054_5241_494e, &mut seen, TrainerRole::Explorer).unwrap();
        let validation =
            make_split(4, seed ^ 0x0056_414c_4944, &mut seen, TrainerRole::Explorer).unwrap();
        let test =
            make_split(4, seed ^ 0x0000_5445_5354, &mut seen, TrainerRole::Explorer).unwrap();
        let dataset =
            dataset_identity(TrainerRole::Explorer, seed, &train, &validation, &test).unwrap();
        let device = Device::flex();
        let train_device = device.clone().autodiff();
        train_device.seed(seed);
        let mut model = new_model(&train_device, TrainerRole::Explorer).unwrap();
        let initial_loss =
            mean_split_loss(&model, &train, &train_device, TrainerRole::Explorer).unwrap();
        let args = Args {
            role: TrainerRole::Explorer,
            ..test_args(seed, None, None)
        };
        let mut optimizer = AdamConfig::new().init();
        train_updates(
            &args,
            &train,
            &dataset,
            &train_device,
            &mut model,
            &mut optimizer,
            0,
            16,
            16,
        )
        .unwrap();
        let trained_loss =
            mean_split_loss(&model, &train, &train_device, TrainerRole::Explorer).unwrap();
        assert!(initial_loss.is_finite() && trained_loss.is_finite());
        let valid_model = model.valid();
        let checkpoint = checkpoint_bytes(&valid_model).unwrap();
        let mut manifest = ModularNoesisManifest::for_model(
            "graph-path-explorer-training-test",
            NoesisMechanism::Explorer,
            &valid_model,
            16,
            &checkpoint,
        );
        manifest.task_schema_id = Some(GRAPH_PATH_EXPLORER_SCHEMA_ID.into());
        let manifest_bytes = manifest.to_json_bytes().unwrap();
        let loaded = LoadedModularNoesis::load_bytes(&manifest_bytes, &checkpoint, device).unwrap();
        let (evaluated, alternatives) = evaluate(&loaded, &test, TrainerRole::Explorer).unwrap();
        assert_eq!(evaluated, test.len() * 2);
        assert!(alternatives <= evaluated);
        assert!(
            mean_split_loss(&model, &validation, &train_device, TrainerRole::Explorer)
                .unwrap()
                .is_finite()
        );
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

    #[test]
    fn optimizer_checkpoint_resume_matches_uninterrupted_training() {
        let seed = 48127;
        let mut seen = BTreeSet::new();
        let train = make_split(8, seed ^ 0x0054_5241_494e, &mut seen, TrainerRole::Solver).unwrap();
        let validation =
            make_split(4, seed ^ 0x0056_414c_4944, &mut seen, TrainerRole::Solver).unwrap();
        let test = make_split(4, seed ^ 0x0000_5445_5354, &mut seen, TrainerRole::Solver).unwrap();
        let dataset =
            dataset_identity(TrainerRole::Solver, seed, &train, &validation, &test).unwrap();
        let checkpoint_path = std::env::temp_dir().join(format!(
            "cgf-graph-path-checkpoint-{}-{}.ckpt",
            std::process::id(),
            seed
        ));
        let _ = fs::remove_file(&checkpoint_path);
        let args = test_args(seed, Some(checkpoint_path.clone()), None);

        let first_device = Device::flex().autodiff();
        first_device.seed(seed);
        let mut partial_model = new_model(&first_device, TrainerRole::Solver).unwrap();
        let mut partial_optimizer = AdamConfig::new().init();
        train_updates(
            &args,
            &train,
            &dataset,
            &first_device,
            &mut partial_model,
            &mut partial_optimizer,
            0,
            8,
            16,
        )
        .unwrap();

        let state =
            decode_noesis_training_checkpoint(&read_checkpoint_state(&checkpoint_path).unwrap())
                .unwrap();
        assert_eq!(state.metadata.completed_updates, 8);
        let resume_args = test_args(
            seed,
            Some(checkpoint_path.clone()),
            Some(checkpoint_path.clone()),
        );
        validate_checkpoint_identity(&state.metadata, &resume_args, &dataset, 16).unwrap();
        let resume_device = Device::flex().autodiff();
        resume_device.seed(seed);
        let mut resumed_model = new_model(&resume_device, TrainerRole::Solver)
            .unwrap()
            .try_load_record(
                ModuleRecord::from_bytes(Bytes::from_bytes_vec(state.model_state)).unwrap(),
            )
            .unwrap();
        let mut resumed_optimizer = AdamConfig::new()
            .init()
            .from_bytes(Bytes::from_bytes_vec(state.optimizer_state))
            .unwrap();
        train_updates(
            &resume_args,
            &train,
            &dataset,
            &resume_device,
            &mut resumed_model,
            &mut resumed_optimizer,
            8,
            16,
            16,
        )
        .unwrap();

        let full_device = Device::flex().autodiff();
        full_device.seed(seed);
        let mut full_model = new_model(&full_device, TrainerRole::Solver).unwrap();
        let mut full_optimizer = AdamConfig::new().init();
        train_updates(
            &test_args(seed, None, None),
            &train,
            &dataset,
            &full_device,
            &mut full_model,
            &mut full_optimizer,
            0,
            16,
            16,
        )
        .unwrap();
        let resumed_loss = mean_split_loss(
            &resumed_model,
            &validation,
            &resume_device,
            TrainerRole::Solver,
        )
        .unwrap();
        let full_loss =
            mean_split_loss(&full_model, &validation, &full_device, TrainerRole::Solver).unwrap();
        assert!((resumed_loss - full_loss).abs() < 1.0e-6);
        fs::remove_file(checkpoint_path).unwrap();
    }
}
