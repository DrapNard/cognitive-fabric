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
use rand_chacha::ChaCha8Rng;
use rand_core::{RngCore, SeedableRng};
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
const BPTT_STEPS: usize = 3;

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
    attention_mask: [u8; MAX_TASKS * MAX_TASKS],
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
    PraxisToNoesisOnly,
    NoesisToPraxisOnly,
    Zero,
    Shuffled,
}

impl MessageMode {
    fn label(self) -> &'static str {
        match self {
            Self::Full => "latent_plus_structured",
            Self::PraxisToNoesisOnly => "praxis_to_noesis_only",
            Self::NoesisToPraxisOnly => "noesis_to_praxis_only",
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
            praxis: PraxisModel::new(GRAPH_INPUTS, HIDDEN, MESSAGE, ACTIONS, device)?,
        })
    }

    fn forward(
        &self,
        node_features: Tensor<2>,
        graph_features: Tensor<2>,
        attention_mask: Tensor<2>,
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
        // Both models consume only previous-cycle state/messages. Their current
        // outputs are independent and become available together after this step.
        let noesis_peer = state
            .praxis_to_noesis
            .clone()
            .reshape([batch, 1, MESSAGE])
            .repeat_dim(1, MAX_TASKS)
            .reshape([rows, MESSAGE]);
        let noesis_peer = if matches!(
            mode,
            MessageMode::Full | MessageMode::PraxisToNoesisOnly | MessageMode::Shuffled
        ) {
            noesis_peer
        } else {
            Tensor::zeros([rows, MESSAGE], device)
        };
        let noesis_output = self.noesis.model.forward_graph(
            node_features,
            state.noesis,
            noesis_peer,
            attention_mask,
        )?;
        let noesis_state = noesis_output.latent;
        let task_scores = noesis_output.planning_logits.reshape([batch, MAX_TASKS]);
        // Praxis consumes the previous-cycle Noesis message, exactly as the
        // Engine does. The current Noesis output is produced concurrently and
        // is stored only for the next cycle.
        let praxis_peer = if matches!(
            mode,
            MessageMode::Full | MessageMode::NoesisToPraxisOnly | MessageMode::Shuffled
        ) {
            state.noesis_to_praxis.clone()
        } else {
            Tensor::zeros([batch, MESSAGE], device)
        };
        let praxis_output = self
            .praxis
            .forward(graph_features, state.praxis, praxis_peer)?;
        let praxis_state = praxis_output.latent.clone();
        let praxis_message = self.praxis.core.communicate(praxis_state.clone())?;
        let noesis_messages = self.noesis.model.core.communicate(noesis_state.clone())?;
        let noesis_to_praxis = noesis_messages
            .reshape([batch, MAX_TASKS, MESSAGE])
            .mean_dim(1)
            .reshape([batch, MESSAGE]);
        let praxis_to_noesis = if matches!(
            mode,
            MessageMode::Full | MessageMode::PraxisToNoesisOnly | MessageMode::Shuffled
        ) {
            praxis_message
        } else {
            Tensor::zeros([batch, MESSAGE], device)
        };
        Ok(PolicyOutput {
            logits: praxis_output.action_logits,
            values: praxis_output.value,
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

impl PairLatentState {
    fn detach(self) -> Self {
        Self {
            noesis: self.noesis.detach(),
            praxis: self.praxis.detach(),
            praxis_to_noesis: self.praxis_to_noesis.detach(),
            noesis_to_praxis: self.noesis_to_praxis.detach(),
        }
    }
}

struct InferenceInput<'a> {
    nodes: &'a [f32; MAX_TASKS * NODE_INPUTS],
    graph: &'a [f32; GRAPH_INPUTS],
    mask: &'a [f32; ACTIONS],
    decoy_nodes: &'a [f32; MAX_TASKS * NODE_INPUTS],
    attention_mask: &'a [u8; MAX_TASKS * MAX_TASKS],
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
        .map(|index| {
            make_episode(
                derive_seed(args.seed, index as u64, 0x5452_4149_4e5f_4550),
                false,
            )
        })
        .collect::<Vec<_>>();
    let validation = (0..256)
        .map(|index| {
            make_episode(
                derive_seed(args.seed, index as u64, 0x5641_4c49_4441_5445),
                false,
            )
        })
        .collect::<Vec<_>>();
    let shifted_test = (0..256)
        .map(|index| {
            make_episode(
                derive_seed(args.seed, index as u64, 0x5445_5354_5f53_4545),
                true,
            )
        })
        .collect::<Vec<_>>();
    let train_sequences = build_sequences(&train)?;
    let train_decisions = train_sequences.iter().map(Vec::len).sum::<usize>();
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
            estimate_training_memory(total_parameters, args.batch_size, HIDDEN, BPTT_STEPS)?;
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
    let mut order = (0..train_sequences.len()).collect::<Vec<_>>();
    let initial_loss = mean_sequence_loss(
        &model,
        &train_sequences,
        args.batch_size,
        BPTT_STEPS,
        &train_device,
        &ce,
    )?;
    let train_start = Instant::now();
    for epoch in 0..args.epochs {
        shuffle(
            &mut order,
            derive_seed(args.seed, epoch as u64, 0x5348_5546_464c_455f),
        );
        for indices in order.chunks(args.batch_size) {
            if let Some(monitor) = &monitor {
                monitor.check_batch_boundary()?;
            }
            let sequences = indices
                .iter()
                .map(|&index| train_sequences[index].as_slice())
                .collect::<Vec<_>>();
            let loss = sequence_training_loss(&model, &sequences, BPTT_STEPS, &train_device, &ce)?;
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
    let final_loss = mean_sequence_loss(
        &model,
        &train_sequences,
        args.batch_size,
        BPTT_STEPS,
        &train_device,
        &ce,
    )?;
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
        train_decisions,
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
    attention_mask: Tensor<2>,
    action_mask: Vec<f32>,
    actions: Vec<i32>,
    planner_targets: Vec<f32>,
    values: Vec<f32>,
    active: Vec<f32>,
}

fn sequence_training_loss(
    model: &CognitivePair,
    sequences: &[&[DecisionExample]],
    bptt_steps: usize,
    device: &Device,
    ce: &burn::nn::loss::CrossEntropyLoss,
) -> Result<Tensor<1>> {
    anyhow::ensure!(
        !sequences.is_empty() && bptt_steps > 0,
        "episode training batch and BPTT horizon must be nonempty"
    );
    let max_steps = sequences
        .iter()
        .map(|sequence| sequence.len())
        .max()
        .unwrap_or(0);
    anyhow::ensure!(max_steps > 0, "episode training sequence is empty");
    let mut state = model.initial_state(sequences.len(), device)?;
    let mut total_loss = Tensor::zeros([1], device);
    for step in 0..max_steps {
        let batch = sequence_step_tensors(sequences, step, device);
        let rows = sequences.len();
        let output = model.forward(
            batch.node_features,
            batch.graph_features,
            batch.attention_mask,
            state,
            device,
            MessageMode::Full,
        )?;
        state = output.state;
        let active = Tensor::from_data(TensorData::new(batch.active, [rows]), device);
        let active_count = active.clone().sum().clamp_min(1.0);
        let mask = Tensor::from_data(TensorData::new(batch.action_mask, [rows, ACTIONS]), device);
        let masked_logits = output.logits + (mask.ones_like() - mask) * -1.0e9;
        let actions = Tensor::from_data(TensorData::new(batch.actions, [rows]), device);
        let action_loss =
            (ce.forward(masked_logits, actions) * active.clone()).sum() / active_count.clone();
        let planner_targets = Tensor::from_data(
            TensorData::new(batch.planner_targets, [rows, MAX_TASKS]),
            device,
        );
        let planner_loss = ((activation::sigmoid(output.planner_scores) - planner_targets)
            .powf_scalar(2.0)
            .mean_dim(1)
            .reshape([rows])
            * active.clone())
        .sum()
            / active_count.clone();
        let value_targets = Tensor::from_data(TensorData::new(batch.values, [rows, 1]), device);
        let value_loss = ((output.values - value_targets)
            .powf_scalar(2.0)
            .reshape([rows])
            * active)
            .sum()
            / active_count;
        total_loss = total_loss + action_loss + planner_loss * 0.15 + value_loss * 0.1;
        if (step + 1) % bptt_steps == 0 {
            state = state.detach();
        }
    }
    Ok(total_loss / max_steps as f32)
}

fn mean_sequence_loss(
    model: &CognitivePair,
    sequences: &[Vec<DecisionExample>],
    batch_size: usize,
    bptt_steps: usize,
    device: &Device,
    ce: &burn::nn::loss::CrossEntropyLoss,
) -> Result<f64> {
    let mut sum = 0.0_f64;
    let mut batches = 0_usize;
    for chunk in sequences.chunks(batch_size) {
        let refs = chunk.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let loss = sequence_training_loss(model, &refs, bptt_steps, device, ce)?
            .into_data()
            .try_to_vec::<f32>()?[0] as f64;
        sum += loss;
        batches += 1;
    }
    anyhow::ensure!(batches > 0, "training loss requested for an empty dataset");
    Ok(sum / batches as f64)
}

fn sequence_step_tensors(
    sequences: &[&[DecisionExample]],
    step: usize,
    device: &Device,
) -> BatchTensors {
    let rows = sequences.len();
    let mut nodes = vec![0.0; rows * MAX_TASKS * NODE_INPUTS];
    let mut graph = vec![0.0; rows * GRAPH_INPUTS];
    let mut relation = vec![0.0; rows * MAX_TASKS * rows * MAX_TASKS];
    let mut masks = vec![0.0; rows * ACTIONS];
    let mut actions = vec![(ACTIONS - 1) as i32; rows];
    let mut planner_targets = vec![0.0; rows * MAX_TASKS];
    let mut values = vec![0.0; rows];
    let mut active = vec![0.0; rows];
    for (batch_index, sequence) in sequences.iter().enumerate() {
        let relation_base = batch_index * MAX_TASKS * rows * MAX_TASKS + batch_index * MAX_TASKS;
        for entity in 0..MAX_TASKS {
            relation[relation_base + entity * rows * MAX_TASKS + entity] = 1.0;
        }
        masks[batch_index * ACTIONS + ACTIONS - 1] = 1.0;
        let Some(example) = sequence.get(step) else {
            continue;
        };
        active[batch_index] = 1.0;
        let node_base = batch_index * MAX_TASKS * NODE_INPUTS;
        nodes[node_base..node_base + MAX_TASKS * NODE_INPUTS]
            .copy_from_slice(&example.node_features);
        let graph_base = batch_index * GRAPH_INPUTS;
        graph[graph_base..graph_base + GRAPH_INPUTS].copy_from_slice(&example.graph_features);
        for row in 0..MAX_TASKS {
            for col in 0..MAX_TASKS {
                let target = batch_index * MAX_TASKS * rows * MAX_TASKS
                    + row * rows * MAX_TASKS
                    + batch_index * MAX_TASKS
                    + col;
                relation[target] = f32::from(example.attention_mask[row * MAX_TASKS + col]);
            }
        }
        masks[batch_index * ACTIONS..(batch_index + 1) * ACTIONS]
            .copy_from_slice(&example.action_mask);
        actions[batch_index] = example.optimal_action;
        planner_targets[batch_index * MAX_TASKS..(batch_index + 1) * MAX_TASKS]
            .copy_from_slice(&example.planner_targets);
        values[batch_index] = example.value_target;
    }
    BatchTensors {
        node_features: Tensor::from_data(
            TensorData::new(nodes, [rows * MAX_TASKS, NODE_INPUTS]),
            device,
        ),
        graph_features: Tensor::from_data(TensorData::new(graph, [rows, GRAPH_INPUTS]), device),
        attention_mask: Tensor::from_data(
            TensorData::new(relation, [rows * MAX_TASKS, rows * MAX_TASKS]),
            device,
        ),
        action_mask: masks,
        actions,
        planner_targets,
        values,
        active,
    }
}

fn make_episode(seed: u64, shifted: bool) -> Episode {
    let mut rng = Rng::seeded(seed);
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

fn build_sequences(episodes: &[Episode]) -> Result<Vec<Vec<DecisionExample>>> {
    anyhow::ensure!(!episodes.is_empty(), "training episode set is empty");
    episodes.iter().map(build_episode_sequence).collect()
}

fn build_episode_sequence(episode: &Episode) -> Result<Vec<DecisionExample>> {
    let mut examples = Vec::new();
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
        let attention_mask = episode_attention_mask(episode);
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
            attention_mask,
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
    Ok(examples)
}

fn episode_attention_mask(episode: &Episode) -> [u8; MAX_TASKS * MAX_TASKS] {
    let (_, graph) = encode_state(
        episode,
        State {
            done: 0,
            budget: episode.initial_budget,
        },
    );
    let mut mask = [0_u8; MAX_TASKS * MAX_TASKS];
    for entity in 0..MAX_TASKS {
        mask[entity * MAX_TASKS + entity] = 1;
    }
    for task_index in 0..episode.tasks.len() {
        for related_entity in 0..episode.tasks.len() {
            let related =
                graph[MAX_TASKS * NODE_INPUTS + task_index * MAX_TASKS + related_entity] == 1.0;
            if related {
                mask[task_index * MAX_TASKS + related_entity] = 1;
                mask[related_entity * MAX_TASKS + task_index] = 1;
            }
        }
    }
    mask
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
        MessageMode::PraxisToNoesisOnly,
        MessageMode::NoesisToPraxisOnly,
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
                    attention_mask: &episode_attention_mask(episode),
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
        Tensor::from_data(
            TensorData::new(input.attention_mask.to_vec(), [MAX_TASKS, MAX_TASKS]),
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
    let mut rng = Rng::seeded(seed);
    for index in (1..values.len()).rev() {
        let other = rng.range(0, index as u32) as usize;
        values.swap(index, other);
    }
}

#[derive(Clone)]
struct Rng(ChaCha8Rng);
impl Rng {
    fn seeded(seed: u64) -> Self {
        Self(ChaCha8Rng::seed_from_u64(seed))
    }
    fn next(&mut self) -> u64 {
        self.0.next_u64()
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

fn derive_seed(seed: u64, index: u64, domain: u64) -> u64 {
    let mut value = seed ^ domain.rotate_left(17) ^ index.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    value = value.wrapping_add(0x9E37_79B9_7F4A_7C15);
    value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^ (value >> 31)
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
    use cogfabric_jev_lab::jev_model::{
        CognitiveRole, LoadedJevArtifact, PersistentCognitiveState,
    };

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
        let sequences = build_sequences(&episodes).unwrap();
        let refs = sequences.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let mut model = CognitivePair::new(&train_device).unwrap();
        let mut optimizer = AdamConfig::new().init();
        let ce = CrossEntropyLossConfig::new().init(&train_device);
        let initial = sequence_training_loss(&model, &refs, BPTT_STEPS, &train_device, &ce)
            .unwrap()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()[0];
        let mut first_gradient = 0.0;
        let mut last_gradient = 0.0;
        for update in 0..100 {
            let loss =
                sequence_training_loss(&model, &refs, BPTT_STEPS, &train_device, &ce).unwrap();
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
        let final_loss = sequence_training_loss(&model, &refs, BPTT_STEPS, &train_device, &ce)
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

    #[test]
    fn episode_training_forward_matches_loaded_engine_role_steps_for_same_history() {
        let device = Device::flex();
        device.seed(713);
        let model = CognitivePair::new(&device).unwrap();
        let praxis_checkpoint = cogfabric_jev_model::checkpoint_bytes(&model.praxis).unwrap();
        let noesis_checkpoint = cogfabric_jev_model::checkpoint_bytes(&model.noesis.model).unwrap();
        let praxis_manifest = ArtifactManifest::for_praxis(
            "praxis.equivalence.v1",
            &model.praxis,
            3,
            &praxis_checkpoint,
        );
        let noesis_manifest = ArtifactManifest::for_noesis(
            "noesis.equivalence.v1",
            &model.noesis.model,
            3,
            &noesis_checkpoint,
        );
        let praxis_runtime = LoadedJevArtifact::load_bytes(
            &praxis_manifest.to_json_bytes().unwrap(),
            &praxis_checkpoint,
            CognitiveRole::Praxis,
            device.clone(),
        )
        .unwrap();
        let noesis_runtime = LoadedJevArtifact::load_bytes(
            &noesis_manifest.to_json_bytes().unwrap(),
            &noesis_checkpoint,
            CognitiveRole::Noesis,
            device.clone(),
        )
        .unwrap();
        let episode = make_episode(812_001, false);
        let examples = build_episode_sequence(&episode).unwrap();
        let ids = (0..MAX_TASKS)
            .map(|index| format!("task-{index}"))
            .collect::<Vec<_>>();
        let mut persisted =
            PersistentCognitiveState::initialize_graph(&praxis_runtime, &noesis_runtime, ids)
                .unwrap();
        let mut recurrent = model.initial_state(1, &device).unwrap();
        for example in examples {
            let previous_praxis = recurrent
                .praxis
                .clone()
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            let previous_noesis = recurrent
                .noesis
                .clone()
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            let previous_praxis_message = recurrent
                .praxis_to_noesis
                .clone()
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            let previous_noesis_message = recurrent
                .noesis_to_praxis
                .clone()
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            assert_eq!(previous_praxis, persisted.praxis_latent);
            assert_eq!(previous_noesis, persisted.noesis_latent);
            assert_eq!(previous_praxis_message, persisted.praxis_to_noesis);
            assert_eq!(previous_noesis_message, persisted.noesis_to_praxis);

            let praxis = praxis_runtime
                .infer_step(
                    &example.graph_features,
                    &previous_praxis,
                    &previous_noesis_message,
                )
                .unwrap();
            let noesis_nodes = noesis_runtime
                .infer_graph_step(
                    &example.node_features,
                    &previous_noesis,
                    &previous_praxis_message,
                    MAX_TASKS,
                    &example.attention_mask,
                )
                .unwrap();
            let output = model
                .forward(
                    Tensor::from_data(
                        TensorData::new(example.node_features.to_vec(), [MAX_TASKS, NODE_INPUTS]),
                        &device,
                    ),
                    Tensor::from_data(
                        TensorData::new(example.graph_features.to_vec(), [1, GRAPH_INPUTS]),
                        &device,
                    ),
                    Tensor::from_data(
                        TensorData::new(
                            example
                                .attention_mask
                                .iter()
                                .map(|value| *value as f32)
                                .collect(),
                            [MAX_TASKS, MAX_TASKS],
                        ),
                        &device,
                    ),
                    recurrent,
                    &device,
                    MessageMode::Full,
                )
                .unwrap();
            let praxis_latent = output
                .state
                .praxis
                .clone()
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            let noesis_latent = output
                .state
                .noesis
                .clone()
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            let praxis_message = output
                .state
                .praxis_to_noesis
                .clone()
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            let noesis_message = output
                .state
                .noesis_to_praxis
                .clone()
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            assert_close(&praxis.latent, &praxis_latent);
            assert_close(&praxis.peer_message, &praxis_message);
            assert_close(
                &praxis.proposal_logits,
                &output
                    .logits
                    .clone()
                    .into_data()
                    .try_to_vec::<f32>()
                    .unwrap(),
            );
            assert_eq!(
                praxis.value,
                Some(
                    output
                        .values
                        .clone()
                        .into_data()
                        .try_to_vec::<f32>()
                        .unwrap()[0]
                )
            );
            assert_close(
                &noesis_nodes
                    .iter()
                    .flat_map(|node| node.latent.clone())
                    .collect::<Vec<_>>(),
                &noesis_latent,
            );
            assert_close(
                &noesis_nodes
                    .iter()
                    .map(|node| node.planning_logits[0])
                    .collect::<Vec<_>>(),
                &output
                    .planner_scores
                    .clone()
                    .into_data()
                    .try_to_vec::<f32>()
                    .unwrap(),
            );
            let pooled_message = (0..MESSAGE)
                .map(|index| {
                    noesis_nodes
                        .iter()
                        .map(|node| node.peer_message[index])
                        .sum::<f32>()
                        / MAX_TASKS as f32
                })
                .collect::<Vec<_>>();
            assert_close(&pooled_message, &noesis_message);
            persisted = PersistentCognitiveState {
                cycle: persisted.cycle + 1,
                praxis_latent,
                noesis_latent,
                praxis_to_noesis: praxis_message,
                noesis_to_praxis: noesis_message,
                ..persisted
            };
            recurrent = output.state;
        }
        persisted
            .validate(&praxis_runtime, &noesis_runtime)
            .unwrap();
    }

    fn assert_close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(expected) {
            assert!(
                (actual - expected).abs() <= 1.0e-6,
                "{actual} != {expected}"
            );
        }
    }
}
