//! Learned Praxis/Noesis coordination on typed task graphs with an exact oracle.
//!
//! This is an offline, opt-in research experiment. The oracle defines the
//! solvable decision problem and never runs in model inference. Tool actions
//! are bounded enum choices; no shell, network, filesystem or permission
//! decisions are learned here.

use anyhow::{bail, Context, Result};
use burn::{
    module::{Module, ModuleVisitor, Param},
    nn::loss::CrossEntropyLossConfig,
    optim::{AdamConfig, GradientsParams},
    tensor::{activation, Device, Tensor, TensorData},
};
use clap::{Parser, ValueEnum};
use cogfabric_jev_lab::{
    experiment::{estimate_training_memory, CudaBudgetMonitor, CUDA_VRAM_CAP_BYTES},
    jev_model::{ArtifactManifest, NoesisModel, PraxisModel},
};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

const MAX_TASKS: usize = 6;
const TASK_TYPES: usize = 4;
const TOOLS: usize = 3;
const NODE_INPUTS: usize = 24;
const GRAPH_INPUTS: usize = MAX_TASKS * NODE_INPUTS + MAX_TASKS * MAX_TASKS;
const HIDDEN: usize = 24;
const MESSAGE: usize = 12;
const ACTIONS: usize = MAX_TASKS * TOOLS + 1;
const INNER_STEPS: usize = 3;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, ValueEnum)]
enum DeviceChoice {
    #[default]
    Flex,
    Cuda,
}

#[derive(Parser, Debug)]
#[command(
    about = "Train independently parameterized Praxis and Noesis models on exact-oracle task DAGs"
)]
struct Args {
    #[arg(long, default_value_t = 1024)]
    train_episodes: usize,
    #[arg(long, default_value_t = 24)]
    epochs: usize,
    #[arg(long, default_value_t = 32)]
    batch_size: usize,
    #[arg(long, default_value_t = 0.0015)]
    learning_rate: f64,
    #[arg(long, default_value_t = 20261210)]
    seed: u64,
    #[arg(long, value_enum, default_value_t = DeviceChoice::Flex)]
    device: DeviceChoice,
    #[arg(long, default_value_t = 0)]
    gpu_index: usize,
    #[arg(long, default_value_t = 4096)]
    max_vram_mib: u64,
    #[arg(long)]
    output_dir: PathBuf,
}

#[derive(Clone, Debug, Serialize)]
struct Task {
    kind: usize,
    prerequisites: u8,
    value: f32,
    critical: bool,
    costs: [u8; TOOLS],
    quality: [f32; TOOLS],
}

#[derive(Clone, Debug, Serialize)]
struct Episode {
    tasks: Vec<Task>,
    initial_budget: u8,
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
struct State {
    done: u8,
    budget: u8,
}

#[derive(Clone, Debug)]
struct DecisionExample {
    node_features: [f32; MAX_TASKS * NODE_INPUTS],
    graph_features: [f32; GRAPH_INPUTS],
    action_mask: [f32; ACTIONS],
    optimal_action: i32,
    planner_targets: [f32; MAX_TASKS],
    value_target: f32,
}

#[derive(Clone, Copy, Debug)]
struct Plan {
    utility: f32,
    action: usize,
}

#[derive(Clone, Copy, Debug)]
enum MessageMode {
    Full,
    StructuredOnly,
    Zero,
    Shuffled,
}

impl MessageMode {
    fn label(self) -> &'static str {
        match self {
            Self::Full => "latent_plus_structured",
            Self::StructuredOnly => "structured_only",
            Self::Zero => "zero_message",
            Self::Shuffled => "shuffled_peer_message",
        }
    }
}

#[derive(Module, Debug)]
struct NoesisPlanner {
    model: NoesisModel,
}

impl NoesisPlanner {
    fn new(device: &Device) -> Result<Self> {
        Ok(Self {
            model: NoesisModel::new(NODE_INPUTS, HIDDEN, MESSAGE, device)?,
        })
    }
}

#[derive(Module, Debug)]
struct CognitivePair {
    noesis: NoesisPlanner,
    praxis: PraxisModel,
}

impl CognitivePair {
    fn new(device: &Device) -> Result<Self> {
        Ok(Self {
            noesis: NoesisPlanner::new(device)?,
            // Both roles exchange the same learned latent width. Planner scores
            // travel as typed structured input alongside the graph observation.
            praxis: PraxisModel::new(GRAPH_INPUTS + MAX_TASKS, HIDDEN, MESSAGE, ACTIONS, device)?,
        })
    }

    fn forward(
        &self,
        node_features: Tensor<2>,
        graph_features: Tensor<2>,
        state: PairLatentState,
        device: &Device,
        mode: MessageMode,
    ) -> Result<PolicyOutput> {
        let batch = graph_features.shape()[0];
        anyhow::ensure!(
            node_features.shape()[0] == batch * MAX_TASKS,
            "model batch dimensions disagree"
        );
        let rows = batch * MAX_TASKS;
        let mut noesis_state = state.noesis;
        let mut praxis_state = state.praxis;
        let mut praxis_to_noesis = state.praxis_to_noesis;
        let mut noesis_to_praxis = state.noesis_to_praxis;
        let mut task_scores = Tensor::zeros([batch, MAX_TASKS], device);
        let mut output = None;
        for _ in 0..INNER_STEPS {
            let noesis_peer = praxis_to_noesis
                .clone()
                .reshape([batch, 1, MESSAGE])
                .repeat_dim(1, MAX_TASKS)
                .reshape([rows, MESSAGE]);
            let noesis_peer = if matches!(mode, MessageMode::Full | MessageMode::Shuffled) {
                noesis_peer
            } else {
                Tensor::zeros([rows, MESSAGE], device)
            };
            let noesis_output =
                self.noesis
                    .model
                    .forward(node_features.clone(), noesis_state, noesis_peer)?;
            noesis_state = noesis_output.latent;
            task_scores = noesis_output.planning_logits.reshape([batch, MAX_TASKS]);
            noesis_to_praxis = self
                .noesis
                .model
                .core
                .communicate(noesis_state.clone())?
                .reshape([batch, MAX_TASKS, MESSAGE])
                .mean_dim(1)
                .reshape([batch, MESSAGE]);
            if matches!(mode, MessageMode::StructuredOnly | MessageMode::Zero) {
                noesis_to_praxis = Tensor::zeros([batch, MESSAGE], device);
            }
            let structured = if matches!(mode, MessageMode::Zero) {
                Tensor::zeros([batch, MAX_TASKS], device)
            } else {
                activation::sigmoid(task_scores.clone())
            };
            let praxis_observation = Tensor::cat(vec![graph_features.clone(), structured], 1);
            let praxis_output =
                self.praxis
                    .forward(praxis_observation, praxis_state, noesis_to_praxis.clone())?;
            praxis_state = praxis_output.latent.clone();
            praxis_to_noesis = self.praxis.core.communicate(praxis_state.clone())?;
            output = Some(praxis_output);
        }
        let output = output.context("Praxis-Noesis recurrent cycle did not execute")?;
        Ok(PolicyOutput {
            logits: output.action_logits,
            values: output.value,
            planner_scores: task_scores,
            state: PairLatentState {
                noesis: noesis_state,
                praxis: praxis_state,
                praxis_to_noesis,
                noesis_to_praxis,
            },
        })
    }

    fn initial_state(&self, batch: usize, device: &Device) -> Result<PairLatentState> {
        let noesis = self
            .noesis
            .model
            .core
            .initial_state(batch * MAX_TASKS, device)?;
        let praxis = self.praxis.core.initial_state(batch, device)?;
        Ok(PairLatentState {
            noesis,
            praxis,
            praxis_to_noesis: Tensor::zeros([batch, MESSAGE], device),
            noesis_to_praxis: Tensor::zeros([batch, MESSAGE], device),
        })
    }

    fn parameter_count(&self) -> (usize, usize, usize) {
        let noesis = self.noesis.model.parameter_count();
        let praxis = self.praxis.parameter_count();
        (noesis, praxis, noesis + praxis)
    }
}

struct PolicyOutput {
    logits: Tensor<2>,
    values: Tensor<2>,
    planner_scores: Tensor<2>,
    state: PairLatentState,
}

struct PairLatentState {
    noesis: Tensor<2>,
    praxis: Tensor<2>,
    praxis_to_noesis: Tensor<2>,
    noesis_to_praxis: Tensor<2>,
}

struct InferenceInput<'a> {
    nodes: &'a [f32; MAX_TASKS * NODE_INPUTS],
    graph: &'a [f32; GRAPH_INPUTS],
    mask: &'a [f32; ACTIONS],
    decoy_nodes: &'a [f32; MAX_TASKS * NODE_INPUTS],
}

#[derive(Serialize)]
struct ModeReport {
    mode: &'static str,
    episodes: usize,
    exact_critical_success_rate: f64,
    mean_utility: f64,
    mean_oracle_utility: f64,
    mean_utility_regret: f64,
    mean_budget_spent: f64,
    oracle_critical_success_rate: f64,
    action_agreement_with_receding_oracle: f64,
}

#[derive(Serialize)]
struct Report {
    experiment: &'static str,
    claim: &'static str,
    seed: u64,
    device: String,
    train_episodes: usize,
    validation_episodes: usize,
    shifted_test_episodes: usize,
    train_decisions: usize,
    epochs: usize,
    batch_size: usize,
    optimizer_updates: usize,
    train_loss_initial: f64,
    train_loss_final: f64,
    first_gradient_l2: f64,
    last_gradient_l2: f64,
    nonzero_gradient_tensors_first: usize,
    nonzero_gradient_tensors_last: usize,
    noesis_parameters: usize,
    praxis_parameters: usize,
    total_parameters: usize,
    training_millis: u128,
    validation_millis: u128,
    shifted_test_millis: u128,
    peak_rss_kib: Option<u64>,
    configured_cuda_cap_bytes: u64,
    measured_process_vram_peak_bytes: Option<u64>,
    cuda_gpu_name: Option<String>,
    cuda_free_bytes_before: Option<u64>,
    data_sha256: String,
    checkpoint_sha256: String,
    praxis_artifact_sha256: String,
    noesis_artifact_sha256: String,
    validation: Vec<ModeReport>,
    shifted_test: Vec<ModeReport>,
    oracle: &'static str,
    security_boundary: &'static str,
    limitations: Vec<&'static str>,
}

fn main() -> Result<()> {
    let args = Args::parse();
    if !(64..=20_000).contains(&args.train_episodes)
        || !(1..=500).contains(&args.epochs)
        || !(1..=512).contains(&args.batch_size)
        || args.batch_size > args.train_episodes
        || !(0.00001..=0.1).contains(&args.learning_rate)
        || args.max_vram_mib == 0
        || args.max_vram_mib * 1024 * 1024 > CUDA_VRAM_CAP_BYTES
        || args.output_dir.exists()
    {
        bail!("arguments exceed configured bounds or output path already exists")
    }
    fs::create_dir_all(&args.output_dir)?;
    let data_started = Instant::now();
    let train = (0..args.train_episodes)
        .map(|index| make_episode(args.seed.wrapping_add(index as u64), false))
        .collect::<Vec<_>>();
    let validation = (0..256)
        .map(|index| make_episode(args.seed ^ 0x5641_4c49_4441_5445 ^ index as u64, false))
        .collect::<Vec<_>>();
    let shifted_test = (0..256)
        .map(|index| make_episode(args.seed ^ 0x5445_5354_5f53_4545 ^ index as u64, true))
        .collect::<Vec<_>>();
    let train_examples = build_examples(&train)?;
    let data_sha256 = hash_json(&(&train, &validation, &shifted_test))?;
    let data_preparation_millis = data_started.elapsed().as_millis();

    let device = match args.device {
        DeviceChoice::Flex => Device::flex(),
        DeviceChoice::Cuda => {
            #[cfg(feature = "cuda")]
            {
                Device::cuda(args.gpu_index)
            }
            #[cfg(not(feature = "cuda"))]
            {
                bail!("CUDA requested; rebuild research lab with --features cuda")
            }
        }
    };
    device.seed(args.seed);
    let train_device = device.clone().autodiff();
    let mut model = CognitivePair::new(&train_device)?;
    let (noesis_parameters, praxis_parameters, total_parameters) = model.parameter_count();
    let monitor = if matches!(args.device, DeviceChoice::Cuda) {
        let estimate =
            estimate_training_memory(total_parameters, args.batch_size, HIDDEN, INNER_STEPS)?;
        Some(CudaBudgetMonitor::start(
            args.max_vram_mib * 1024 * 1024,
            estimate,
            args.gpu_index,
        )?)
    } else {
        None
    };
    let mut optimizer = AdamConfig::new().init();
    let ce = CrossEntropyLossConfig::new().init(&train_device);
    let mut first_gradient_l2 = 0.0;
    let mut last_gradient_l2 = 0.0;
    let mut nonzero_first = 0;
    let mut nonzero_last = 0;
    let mut optimizer_updates = 0;
    let mut order = (0..train_examples.len()).collect::<Vec<_>>();
    let initial_loss =
        mean_training_loss(&model, &train_examples, args.batch_size, &train_device, &ce)?;
    let train_start = Instant::now();
    for epoch in 0..args.epochs {
        shuffle(&mut order, args.seed.wrapping_add(epoch as u64));
        for indices in order.chunks(args.batch_size) {
            if let Some(monitor) = &monitor {
                monitor.check_batch_boundary()?;
            }
            let batch = batch_tensors(&train_examples, indices, &train_device);
            let loss = training_loss(&model, batch, &train_device, &ce)?;
            let gradients = GradientsParams::from_grads(loss.backward(), &model);
            let (gradient_l2, nonzero) = gradient_summary(&model, &gradients);
            if !gradient_l2.is_finite() || gradient_l2 <= 0.0 || nonzero == 0 {
                bail!("Praxis/Noesis training produced invalid or zero gradients")
            }
            if optimizer_updates == 0 {
                first_gradient_l2 = gradient_l2;
                nonzero_first = nonzero;
            }
            last_gradient_l2 = gradient_l2;
            nonzero_last = nonzero;
            model = optimizer.step(args.learning_rate, model, gradients);
            optimizer_updates += 1;
        }
    }
    let training_millis = train_start.elapsed().as_millis();
    let final_loss =
        mean_training_loss(&model, &train_examples, args.batch_size, &train_device, &ce)?;
    if let Some(monitor) = &monitor {
        monitor.check_batch_boundary()?;
    }
    let process_vram_peak_bytes = monitor.as_ref().map(CudaBudgetMonitor::peak_bytes);
    let cuda_gpu_name = monitor.as_ref().map(|value| value.gpu_name().to_owned());
    let cuda_free_bytes_before = monitor
        .as_ref()
        .map(CudaBudgetMonitor::gpu_free_bytes_before);
    drop(monitor);
    let model = model.valid();
    let checkpoint = args.output_dir.join("praxis-noesis-pair.bpk");
    model.clone().save_file(&checkpoint)?;
    let checkpoint_sha256 = hash_file(&checkpoint)?;
    let praxis_weights = cogfabric_jev_model::checkpoint_bytes(&model.praxis)?;
    let noesis_weights = cogfabric_jev_model::checkpoint_bytes(&model.noesis.model)?;
    let praxis_manifest = ArtifactManifest::for_praxis(
        "praxis.task-dag.v1",
        &model.praxis,
        optimizer_updates as u64,
        &praxis_weights,
    );
    let noesis_manifest = ArtifactManifest::for_noesis(
        "noesis.task-dag.v1",
        &model.noesis.model,
        optimizer_updates as u64,
        &noesis_weights,
    );
    let praxis_manifest_path = args.output_dir.join("praxis.manifest.json");
    let noesis_manifest_path = args.output_dir.join("noesis.manifest.json");
    let praxis_weights_path = praxis_manifest_path.with_extension("bpk");
    let noesis_weights_path = noesis_manifest_path.with_extension("bpk");
    fs::write(&praxis_weights_path, &praxis_weights)?;
    fs::write(&noesis_weights_path, &noesis_weights)?;
    fs::write(&praxis_manifest_path, praxis_manifest.to_json_bytes()?)?;
    fs::write(&noesis_manifest_path, noesis_manifest.to_json_bytes()?)?;
    let praxis_artifact_sha256 = hash_file(&praxis_weights_path)?;
    let noesis_artifact_sha256 = hash_file(&noesis_weights_path)?;
    let validation_start = Instant::now();
    let validation_reports = evaluate_modes(&model, &validation, &device)?;
    let validation_millis = validation_start.elapsed().as_millis();
    let test_start = Instant::now();
    let test_reports = evaluate_modes(&model, &shifted_test, &device)?;
    let shifted_test_millis = test_start.elapsed().as_millis();
    let report = Report {
        experiment: "praxis_noesis_task_dag_v1",
        claim: "Experimental narrow task-DAG routing/resource allocation; not general cognition or production integration",
        seed: args.seed,
        device: match args.device {
            DeviceChoice::Flex => "flex",
            DeviceChoice::Cuda => "cuda",
        }
        .into(),
        train_episodes: train.len(),
        validation_episodes: validation.len(),
        shifted_test_episodes: shifted_test.len(),
        train_decisions: train_examples.len(),
        epochs: args.epochs,
        batch_size: args.batch_size,
        optimizer_updates,
        train_loss_initial: initial_loss,
        train_loss_final: final_loss,
        first_gradient_l2,
        last_gradient_l2,
        nonzero_gradient_tensors_first: nonzero_first,
        nonzero_gradient_tensors_last: nonzero_last,
        noesis_parameters,
        praxis_parameters,
        total_parameters,
        training_millis,
        validation_millis,
        shifted_test_millis,
        peak_rss_kib: peak_rss_kib(),
        configured_cuda_cap_bytes: args.max_vram_mib * 1024 * 1024,
        measured_process_vram_peak_bytes: process_vram_peak_bytes,
        cuda_gpu_name,
        cuda_free_bytes_before,
        data_sha256,
        checkpoint_sha256,
        praxis_artifact_sha256,
        noesis_artifact_sha256,
        validation: validation_reports,
        shifted_test: test_reports,
        oracle: "Exact memoized dynamic program over all legal ready-task/tool sequences and the stop action; maximizes task value, quality and critical-goal completion under the finite resource budget.",
        security_boundary: "The model proposes a typed task/tool index. The evaluator's independent legality mask rejects actions with unmet prerequisites, completed tasks or insufficient budget; no permissions are represented or learned.",
        limitations: vec![
            "Procedurally generated finite task graphs; no external task corpus or Engine traces.",
            "The test distribution increases task count and dependency density but remains in the same known task schema.",
            "The learned planner and executive share training examples and a joint loss; specialization is architectural, not fully independent optimization.",
            "No measured physical energy or hard VRAM quota; CUDA telemetry cap is a soft monitor.",
            "A single random seed is a pilot; repeat seeds and held-out task families before drawing conclusions.",
        ],
    };
    let report_path = args.output_dir.join("report.json");
    fs::write(&report_path, serde_json::to_vec_pretty(&report)?)?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    eprintln!(
        "dataset preparation: {data_preparation_millis} ms; report: {}",
        report_path.display()
    );
    Ok(())
}

struct BatchTensors {
    node_features: Tensor<2>,
    graph_features: Tensor<2>,
    action_mask: Vec<f32>,
    actions: Vec<i32>,
    planner_targets: Vec<f32>,
    values: Vec<f32>,
}

fn training_loss(
    model: &CognitivePair,
    batch: BatchTensors,
    device: &Device,
    ce: &burn::nn::loss::CrossEntropyLoss,
) -> Result<Tensor<1>> {
    let rows = batch.actions.len();
    let output = model.forward(
        batch.node_features,
        batch.graph_features,
        model.initial_state(rows, device)?,
        device,
        MessageMode::Full,
    )?;
    let mask = Tensor::from_data(TensorData::new(batch.action_mask, [rows, ACTIONS]), device);
    let masked_logits = output.logits + (mask.ones_like() - mask) * -1.0e9;
    let actions = Tensor::from_data(TensorData::new(batch.actions, [rows]), device);
    let action_loss = ce.forward(masked_logits, actions).mean();
    let planner_targets = Tensor::from_data(
        TensorData::new(batch.planner_targets, [rows, MAX_TASKS]),
        device,
    );
    let planner_prob = activation::sigmoid(output.planner_scores);
    let planner_loss = (planner_prob - planner_targets).powf_scalar(2.0).mean();
    let value_targets = Tensor::from_data(TensorData::new(batch.values, [rows, 1]), device);
    let value_loss = (output.values - value_targets).powf_scalar(2.0).mean();
    Ok(action_loss + planner_loss * 0.15 + value_loss * 0.1)
}

fn mean_training_loss(
    model: &CognitivePair,
    examples: &[DecisionExample],
    batch_size: usize,
    device: &Device,
    ce: &burn::nn::loss::CrossEntropyLoss,
) -> Result<f64> {
    let mut weighted_sum = 0.0_f64;
    let mut count = 0_usize;
    for start in (0..examples.len()).step_by(batch_size) {
        let end = (start + batch_size).min(examples.len());
        let indices = (start..end).collect::<Vec<_>>();
        let batch = batch_tensors(examples, &indices, device);
        let loss = training_loss(model, batch, device, ce)?
            .into_data()
            .try_to_vec::<f32>()?[0] as f64;
        weighted_sum += loss * (end - start) as f64;
        count += end - start;
    }
    anyhow::ensure!(count > 0, "training loss requested for an empty dataset");
    Ok(weighted_sum / count as f64)
}

fn batch_tensors(data: &[DecisionExample], indices: &[usize], device: &Device) -> BatchTensors {
    let mut nodes = Vec::with_capacity(indices.len() * MAX_TASKS * NODE_INPUTS);
    let mut graph = Vec::with_capacity(indices.len() * GRAPH_INPUTS);
    let mut masks = Vec::with_capacity(indices.len() * ACTIONS);
    let mut actions = Vec::with_capacity(indices.len());
    let mut planner_targets = Vec::with_capacity(indices.len() * MAX_TASKS);
    let mut values = Vec::with_capacity(indices.len());
    for &index in indices {
        let example = &data[index];
        nodes.extend_from_slice(&example.node_features);
        graph.extend_from_slice(&example.graph_features);
        masks.extend_from_slice(&example.action_mask);
        actions.push(example.optimal_action);
        planner_targets.extend_from_slice(&example.planner_targets);
        values.push(example.value_target);
    }
    BatchTensors {
        node_features: Tensor::from_data(
            TensorData::new(nodes, [indices.len() * MAX_TASKS, NODE_INPUTS]),
            device,
        ),
        graph_features: Tensor::from_data(
            TensorData::new(graph, [indices.len(), GRAPH_INPUTS]),
            device,
        ),
        action_mask: masks,
        actions,
        planner_targets,
        values,
    }
}

fn make_episode(seed: u64, shifted: bool) -> Episode {
    let mut rng = Rng(seed | 1);
    let count = if shifted {
        5 + rng.range(0, 1) as usize
    } else {
        4 + rng.range(0, 1) as usize
    };
    let dependency_probability = if shifted { 0.42 } else { 0.24 };
    let mut tasks = Vec::with_capacity(count);
    for index in 0..count {
        let kind = rng.range(0, TASK_TYPES as u32 - 1) as usize;
        let mut prerequisites = 0_u8;
        for predecessor in 0..index {
            let toss = rng.unit();
            if toss < dependency_probability {
                prerequisites |= 1 << predecessor;
            }
        }
        let costs = std::array::from_fn(|tool| {
            let match_tool = (kind + 1) % TOOLS == tool;
            if match_tool {
                1
            } else {
                2 + rng.range(0, 1) as u8
            }
        });
        let quality = std::array::from_fn(|tool| {
            let match_tool = (kind + 1) % TOOLS == tool;
            let central = if match_tool { 0.91 } else { 0.58 };
            (central + rng.range_float(-0.15, 0.08)).clamp(0.35, 0.98)
        });
        tasks.push(Task {
            kind,
            prerequisites,
            value: rng.range_float(0.45, 1.5),
            critical: false,
            costs,
            quality,
        });
    }
    let first_critical = rng.range(0, count as u32 - 1) as usize;
    tasks[first_critical].critical = true;
    if count >= 4 && rng.unit() < 0.30 {
        let mut second_critical = rng.range(0, count as u32 - 1) as usize;
        while second_critical == first_critical {
            second_critical = rng.range(0, count as u32 - 1) as usize;
        }
        tasks[second_critical].critical = true;
    }
    let mut required = 0_u8;
    for (index, task) in tasks.iter().enumerate() {
        if task.critical {
            required |= 1 << index;
        }
    }
    loop {
        let previous = required;
        for (index, task) in tasks.iter().enumerate() {
            if required & (1 << index) != 0 {
                required |= task.prerequisites;
            }
        }
        if required == previous {
            break;
        }
    }
    let base_budget = if shifted {
        rng.range(7, 11) as u8
    } else {
        rng.range(6, 10) as u8
    };
    Episode {
        tasks,
        initial_budget: base_budget.max(required.count_ones() as u8),
    }
}

fn build_examples(episodes: &[Episode]) -> Result<Vec<DecisionExample>> {
    let mut examples = Vec::new();
    for episode in episodes {
        let mut state = State {
            done: 0,
            budget: episode.initial_budget,
        };
        let mut oracle_steps = 0;
        loop {
            let plan = optimal_action(episode, state);
            let legal = legal_mask(episode, state);
            if plan.action < ACTIONS - 1 && legal[plan.action] == 0.0 {
                bail!("oracle returned an illegal task-DAG action")
            }
            let (nodes, graph) = encode_state(episode, state);
            let mut action_mask = legal;
            action_mask[ACTIONS - 1] = 1.0;
            let mut planner_targets = [0.0; MAX_TASKS];
            if plan.action < ACTIONS - 1 {
                planner_targets[plan.action / TOOLS] = 1.0;
            }
            examples.push(DecisionExample {
                node_features: nodes,
                graph_features: graph,
                action_mask,
                optimal_action: plan.action as i32,
                planner_targets,
                value_target: (plan.utility / (MAX_TASKS as f32 * 1.5)).clamp(-1.0, 1.0),
            });
            if plan.action == ACTIONS - 1 {
                break;
            }
            state = transition(episode, state, plan.action)?;
            oracle_steps += 1;
            if oracle_steps > MAX_TASKS {
                bail!("oracle episode exceeded task-count horizon")
            }
        }
    }
    if examples.is_empty() {
        bail!("task-DAG training set generated no decisions")
    }
    Ok(examples)
}

fn encode_state(
    episode: &Episode,
    state: State,
) -> ([f32; MAX_TASKS * NODE_INPUTS], [f32; GRAPH_INPUTS]) {
    let mut nodes = [0.0; MAX_TASKS * NODE_INPUTS];
    let mut graph = [0.0; GRAPH_INPUTS];
    for index in 0..MAX_TASKS {
        let start = index * NODE_INPUTS;
        if let Some(task) = episode.tasks.get(index) {
            let active = true;
            let completed = state.done & (1 << index) != 0;
            let prereq_count = task.prerequisites.count_ones() as f32;
            let prereqs_done = (task.prerequisites & state.done).count_ones() as f32;
            let ready = !completed && prereqs_done == prereq_count;
            let mut features = Vec::with_capacity(NODE_INPUTS);
            features.push(f32::from(active));
            for kind in 0..TASK_TYPES {
                features.push(f32::from(task.kind == kind));
            }
            features.extend_from_slice(&[
                f32::from(completed),
                f32::from(ready),
                prereq_count / MAX_TASKS as f32,
                if prereq_count > 0.0 {
                    prereqs_done / prereq_count
                } else {
                    1.0
                },
                task.value / 1.5,
                f32::from(task.critical),
            ]);
            features.extend(task.costs.iter().map(|cost| *cost as f32 / 3.0));
            features.extend(task.quality.iter().copied());
            features.push(state.budget as f32 / 11.0);
            for predecessor in 0..MAX_TASKS {
                features.push(f32::from(task.prerequisites & (1 << predecessor) != 0));
            }
            if features.len() != NODE_INPUTS {
                unreachable!("task node input schema size must remain fixed")
            }
            nodes[start..start + NODE_INPUTS].copy_from_slice(&features);
            for predecessor in 0..MAX_TASKS {
                graph[MAX_TASKS * NODE_INPUTS + index * MAX_TASKS + predecessor] =
                    f32::from(task.prerequisites & (1 << predecessor) != 0);
            }
        }
    }
    (nodes, graph)
}

fn legal_mask(episode: &Episode, state: State) -> [f32; ACTIONS] {
    let mut mask = [0.0; ACTIONS];
    mask[ACTIONS - 1] = 1.0;
    for (index, task) in episode.tasks.iter().enumerate() {
        let completed = state.done & (1 << index) != 0;
        let ready = task.prerequisites & state.done == task.prerequisites;
        if completed || !ready {
            continue;
        }
        for tool in 0..TOOLS {
            if task.costs[tool] <= state.budget {
                mask[index * TOOLS + tool] = 1.0;
            }
        }
    }
    mask
}

fn transition(episode: &Episode, state: State, action: usize) -> Result<State> {
    if action >= MAX_TASKS * TOOLS {
        bail!("stop action has no transition")
    }
    let task_index = action / TOOLS;
    let tool = action % TOOLS;
    if legal_mask(episode, state)[action] != 1.0 {
        bail!("host feasibility kernel rejected illegal task/tool action")
    }
    let task = episode
        .tasks
        .get(task_index)
        .context("task index out of range")?;
    Ok(State {
        done: state.done | (1 << task_index),
        budget: state.budget - task.costs[tool],
    })
}

fn terminal_utility(episode: &Episode, state: State) -> f32 {
    let mut score = 0.0;
    for (index, task) in episode.tasks.iter().enumerate() {
        if task.critical {
            if state.done & (1 << index) != 0 {
                score += 1.25;
            } else {
                score -= 1.25;
            }
        }
    }
    score
}

fn action_reward(episode: &Episode, action: usize) -> f32 {
    let task = &episode.tasks[action / TOOLS];
    let tool = action % TOOLS;
    task.value * task.quality[tool] - 0.16 * task.costs[tool] as f32
}

fn optimal_action(episode: &Episode, state: State) -> Plan {
    fn solve(episode: &Episode, state: State, memo: &mut HashMap<(u8, u8), Plan>) -> Plan {
        if let Some(plan) = memo.get(&(state.done, state.budget)) {
            return *plan;
        }
        let mut best = Plan {
            utility: terminal_utility(episode, state),
            action: ACTIONS - 1,
        };
        let legal = legal_mask(episode, state);
        for (action, allowed) in legal.iter().enumerate().take(ACTIONS - 1) {
            if *allowed == 0.0 {
                continue;
            }
            let next = transition(episode, state, action).expect("legal action transitions");
            let candidate = Plan {
                utility: action_reward(episode, action) + solve(episode, next, memo).utility,
                action,
            };
            if candidate.utility > best.utility {
                best = candidate;
            }
        }
        memo.insert((state.done, state.budget), best);
        best
    }
    solve(episode, state, &mut HashMap::new())
}

fn utility(episode: &Episode, state: State, history: &[usize]) -> f32 {
    history
        .iter()
        .map(|action| action_reward(episode, *action))
        .sum::<f32>()
        + terminal_utility(episode, state)
}

fn critical_success(episode: &Episode, state: State) -> bool {
    episode
        .tasks
        .iter()
        .enumerate()
        .all(|(index, task)| !task.critical || state.done & (1 << index) != 0)
}

fn evaluate_modes(
    model: &CognitivePair,
    episodes: &[Episode],
    device: &Device,
) -> Result<Vec<ModeReport>> {
    [
        MessageMode::Full,
        MessageMode::StructuredOnly,
        MessageMode::Zero,
        MessageMode::Shuffled,
    ]
    .into_iter()
    .map(|mode| evaluate_mode(model, episodes, device, mode))
    .collect()
}

fn evaluate_mode(
    model: &CognitivePair,
    episodes: &[Episode],
    device: &Device,
    mode: MessageMode,
) -> Result<ModeReport> {
    let mut successes = 0;
    let mut utilities = Vec::new();
    let mut oracle_utilities = Vec::new();
    let mut spent = Vec::new();
    let mut oracle_successes = 0;
    let mut action_correct = 0;
    let mut decision_count = 0;
    for (episode_index, episode) in episodes.iter().enumerate() {
        let initial = State {
            done: 0,
            budget: episode.initial_budget,
        };
        let oracle = optimal_action(episode, initial);
        let mut state = initial;
        let mut history = Vec::new();
        let mut recurrent = model.initial_state(1, device)?;
        let decoy = &episodes[(episode_index + 1) % episodes.len()];
        let mut decoy_state = State {
            done: 0,
            budget: decoy.initial_budget,
        };
        for _ in 0..MAX_TASKS {
            let (nodes, graph) = encode_state(episode, state);
            let (decoy_nodes, _decoy_graph) = encode_state(decoy, decoy_state);
            // The state persists across decisions for the entire episode.
            let action = inference(
                model,
                InferenceInput {
                    nodes: &nodes,
                    graph: &graph,
                    mask: &legal_mask(episode, state),
                    decoy_nodes: &decoy_nodes,
                },
                device,
                mode,
                &mut recurrent,
            )?;
            let oracle_action = optimal_action(episode, state).action;
            action_correct += usize::from(action == oracle_action);
            decision_count += 1;
            if action == ACTIONS - 1 {
                break;
            }
            state = transition(episode, state, action)?;
            history.push(action);
            let decoy_action = optimal_action(decoy, decoy_state).action;
            if decoy_action < ACTIONS - 1 {
                decoy_state = transition(decoy, decoy_state, decoy_action)?;
            }
        }
        successes += usize::from(critical_success(episode, state));
        utilities.push(utility(episode, state, &history));
        let oracle_state = apply_oracle(episode, initial);
        oracle_successes += usize::from(critical_success(episode, oracle_state.0));
        oracle_utilities.push(oracle.utility);
        spent.push((episode.initial_budget - state.budget) as f32);
    }
    let mean = |values: &[f32]| values.iter().map(|v| *v as f64).sum::<f64>() / values.len() as f64;
    let mean_util = mean(&utilities);
    let mean_oracle = mean(&oracle_utilities);
    Ok(ModeReport {
        mode: mode.label(),
        episodes: episodes.len(),
        exact_critical_success_rate: successes as f64 / episodes.len() as f64,
        mean_utility: mean_util,
        mean_oracle_utility: mean_oracle,
        mean_utility_regret: mean_oracle - mean_util,
        mean_budget_spent: mean(&spent),
        oracle_critical_success_rate: oracle_successes as f64 / episodes.len() as f64,
        action_agreement_with_receding_oracle: action_correct as f64 / decision_count as f64,
    })
}

fn apply_oracle(episode: &Episode, state: State) -> (State, Vec<usize>) {
    let mut current = state;
    let mut actions = Vec::new();
    for _ in 0..MAX_TASKS {
        let action = optimal_action(episode, current).action;
        if action == ACTIONS - 1 {
            break;
        }
        actions.push(action);
        current = transition(episode, current, action).expect("oracle action is legal");
    }
    (current, actions)
}

fn inference(
    model: &CognitivePair,
    input: InferenceInput<'_>,
    device: &Device,
    mode: MessageMode,
    recurrent: &mut PairLatentState,
) -> Result<usize> {
    let node_observation = if matches!(mode, MessageMode::Shuffled) {
        input.decoy_nodes
    } else {
        input.nodes
    };
    let output = model.forward(
        Tensor::from_data(
            TensorData::new(node_observation.to_vec(), [MAX_TASKS, NODE_INPUTS]),
            device,
        ),
        Tensor::from_data(
            TensorData::new(input.graph.to_vec(), [1, GRAPH_INPUTS]),
            device,
        ),
        std::mem::replace(recurrent, model.initial_state(1, device)?),
        device,
        mode,
    )?;
    *recurrent = output.state;
    let mask_tensor = Tensor::from_data(TensorData::new(input.mask.to_vec(), [1, ACTIONS]), device);
    let logits = output.logits + (mask_tensor.ones_like() - mask_tensor) * -1.0e9;
    let values = logits.into_data().try_to_vec::<f32>()?;
    let best = values
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .context("no legal action logits")?;
    Ok(best)
}

fn gradient_summary(model: &CognitivePair, gradients: &GradientsParams) -> (f64, usize) {
    struct Visitor<'a> {
        gradients: &'a GradientsParams,
        norm: f64,
        nonzero: usize,
    }
    impl ModuleVisitor for Visitor<'_> {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            if let Some(gradient) = self.gradients.get::<D>(param.id) {
                let values = gradient.into_data().try_to_vec::<f32>().unwrap_or_default();
                self.nonzero += usize::from(values.iter().any(|value| *value != 0.0));
                self.norm += values
                    .iter()
                    .map(|value| (*value as f64).powi(2))
                    .sum::<f64>();
            }
        }
    }
    let mut visitor = Visitor {
        gradients,
        norm: 0.0,
        nonzero: 0,
    };
    model.visit(&mut visitor);
    (visitor.norm.sqrt(), visitor.nonzero)
}

fn shuffle(values: &mut [usize], seed: u64) {
    let mut rng = Rng(seed | 1);
    for index in (1..values.len()).rev() {
        let other = rng.range(0, index as u32) as usize;
        values.swap(index, other);
    }
}

#[derive(Clone, Copy)]
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f32 {
        (self.next() as f64 / u64::MAX as f64) as f32
    }
    fn range(&mut self, min: u32, max: u32) -> u32 {
        min + (self.next() % (u64::from(max - min) + 1)) as u32
    }
    fn range_float(&mut self, min: f32, max: f32) -> f32 {
        min + self.unit() * (max - min)
    }
}

fn hash_json(value: &impl Serialize) -> Result<String> {
    Ok(format!("{:x}", Sha256::digest(serde_json::to_vec(value)?)))
}
fn hash_file(path: &Path) -> Result<String> {
    Ok(format!("{:x}", Sha256::digest(fs::read(path)?)))
}
fn peak_rss_kib() -> Option<u64> {
    let status = fs::read_to_string("/proc/self/status").ok()?;
    status.lines().find_map(|line| {
        line.strip_prefix("VmHWM:")?
            .split_whitespace()
            .next()?
            .parse()
            .ok()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_task_dag_oracle_returns_only_legal_resource_feasible_actions() {
        for seed in 0..64 {
            let episode = make_episode(seed + 1, seed % 2 == 0);
            let mut state = State {
                done: 0,
                budget: episode.initial_budget,
            };
            let oracle = optimal_action(&episode, state);
            assert!(oracle.utility.is_finite());
            let (oracle_state, oracle_actions) = apply_oracle(&episode, state);
            assert!(
                critical_success(&episode, oracle_state),
                "the oracle must reach every feasible critical goal (seed {seed})"
            );
            assert!(
                (utility(&episode, oracle_state, &oracle_actions) - oracle.utility).abs() < 1e-4
            );
            let mut steps = 0;
            loop {
                let action = optimal_action(&episode, state).action;
                if action == ACTIONS - 1 {
                    break;
                }
                assert_eq!(legal_mask(&episode, state)[action], 1.0);
                state = transition(&episode, state, action).unwrap();
                steps += 1;
                assert!(steps <= episode.tasks.len());
            }
            assert!(state.budget <= episode.initial_budget);
        }
    }

    #[test]
    fn coupled_praxis_noesis_pair_overfits_repeated_oracle_decisions() {
        let device = Device::flex();
        device.seed(99);
        let train_device = device.clone().autodiff();
        let episodes = (0..3)
            .map(|index| make_episode(10_000 + index, false))
            .collect::<Vec<_>>();
        let examples = build_examples(&episodes).unwrap();
        let indices = (0..examples.len()).collect::<Vec<_>>();
        let batch = batch_tensors(&examples, &indices, &train_device);
        let mut model = CognitivePair::new(&train_device).unwrap();
        let mut optimizer = AdamConfig::new().init();
        let ce = CrossEntropyLossConfig::new().init(&train_device);
        let initial = training_loss(
            &model,
            batch_tensors(&examples, &indices, &train_device),
            &train_device,
            &ce,
        )
        .unwrap()
        .into_data()
        .try_to_vec::<f32>()
        .unwrap()[0];
        let mut first_gradient = 0.0;
        let mut last_gradient = 0.0;
        for update in 0..100 {
            let loss = training_loss(
                &model,
                batch_tensors(&examples, &indices, &train_device),
                &train_device,
                &ce,
            )
            .unwrap();
            let gradients = GradientsParams::from_grads(loss.backward(), &model);
            let (norm, nonzero) = gradient_summary(&model, &gradients);
            assert!(norm.is_finite() && norm > 0.0);
            assert!(
                nonzero >= 8,
                "both specialized model heads must receive gradients"
            );
            if update == 0 {
                first_gradient = norm;
            }
            last_gradient = norm;
            model = optimizer.step(0.01, model, gradients);
        }
        let final_loss = training_loss(&model, batch, &train_device, &ce)
            .unwrap()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()[0];
        assert!(first_gradient.is_finite() && last_gradient.is_finite());
        assert!(
            final_loss < initial * 0.65,
            "loss did not fall: {initial} -> {final_loss}"
        );
    }
}
