//! Multitask recurrent Noesis candidate with verifier-feedback revision.
//!
//! The generated suite spans relational logic, constraint coloring, prefix
//! arithmetic, delayed associative memory and grid transformations. The task
//! DAG runner remains a separate coordination regression. This binary trains
//! the shared production Noesis architecture and emits a normal Jev artifact.

use anyhow::{bail, Result};
use burn::{
    module::{Module, ModuleVisitor, Param},
    optim::{AdamConfig, GradientsParams},
    tensor::{activation, Device, Tensor, TensorData},
};
use clap::{Parser, ValueEnum};
use cogfabric_jev_lab::{
    experiment::{
        estimate_training_memory, CudaBudgetMonitor, MemoryEstimate, CUDA_VRAM_CAP_BYTES,
    },
    jev_model::{checkpoint_bytes, ArtifactManifest, NoesisModel},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fs, path::PathBuf, time::Instant};

const OBSERVATION_WIDTH: usize = 24;
const MESSAGE_WIDTH: usize = 16;
const MAX_NODES: usize = 25;
const MAX_STEPS: usize = 8;
const TASK_COUNT: usize = 5;
const PREVIOUS_PREDICTION: usize = 14;
const VERIFIER_FEEDBACK: usize = 15;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, ValueEnum)]
enum DeviceChoice {
    #[default]
    Flex,
    Cuda,
}

#[derive(Parser, Debug)]
#[command(about = "Train a shared recurrent Noesis model across structured task families")]
struct Args {
    #[arg(long, default_value_t = 1024)]
    train_examples: usize,
    #[arg(long, default_value_t = 64)]
    epochs: usize,
    #[arg(long, default_value_t = 8)]
    batch_size: usize,
    #[arg(long, default_value_t = 128)]
    hidden_width: usize,
    #[arg(long, default_value_t = 0.001)]
    learning_rate: f64,
    #[arg(long, default_value_t = 20261211)]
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

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum TaskFamily {
    RelationalLogic,
    ConstraintColoring,
    PrefixArithmetic,
    DelayedMemory,
    GridAbstraction,
}

#[derive(Clone, Copy)]
enum FeedbackMode {
    None,
    LearnedCritic,
    Verifier,
}

impl TaskFamily {
    const ALL: [Self; TASK_COUNT] = [
        Self::RelationalLogic,
        Self::ConstraintColoring,
        Self::PrefixArithmetic,
        Self::DelayedMemory,
        Self::GridAbstraction,
    ];

    fn index(self) -> usize {
        match self {
            Self::RelationalLogic => 0,
            Self::ConstraintColoring => 1,
            Self::PrefixArithmetic => 2,
            Self::DelayedMemory => 3,
            Self::GridAbstraction => 4,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::RelationalLogic => "relational_logic",
            Self::ConstraintColoring => "constraint_coloring",
            Self::PrefixArithmetic => "prefix_arithmetic",
            Self::DelayedMemory => "delayed_memory",
            Self::GridAbstraction => "grid_abstraction",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Example {
    task: TaskFamily,
    active_nodes: usize,
    initial_observation: Vec<f32>,
    query_observation: Vec<f32>,
    targets: Vec<f32>,
    labels_available_at_store: bool,
    label_mask: Vec<f32>,
    attention_mask: Vec<u8>,
    held_out_rule: Option<u8>,
}

#[derive(Clone, Debug, Serialize)]
struct Metrics {
    examples: usize,
    initial_accuracy: f64,
    initial_exact_episode_accuracy: f64,
    final_accuracy: f64,
    final_exact_episode_accuracy: f64,
    final_accuracy_by_task: BTreeMap<String, f64>,
    critic_precision: f64,
    critic_recall: f64,
}

#[derive(Clone, Debug, Serialize)]
struct Report {
    experiment: &'static str,
    claim: &'static str,
    seed: u64,
    device: &'static str,
    hidden_width: usize,
    parameter_count: usize,
    train_examples: usize,
    trainable_tasks: Vec<TaskFamily>,
    validation_examples: usize,
    test_examples: usize,
    test_size_shift: &'static str,
    test_withheld_grid_composition: &'static str,
    epochs: usize,
    batch_size: usize,
    optimizer_updates: usize,
    train_loss_initial: f64,
    train_loss_final: f64,
    first_gradient_l2: f64,
    last_gradient_l2: f64,
    training_millis: u128,
    validation_millis: u128,
    test_millis: u128,
    peak_rss_kib: Option<u64>,
    estimated_training_bytes: u64,
    configured_cuda_cap_bytes: u64,
    measured_process_vram_peak_bytes: Option<u64>,
    cuda_gpu_name: Option<String>,
    dataset_sha256: String,
    checkpoint_sha256: String,
    noesis_artifact_sha256: String,
    validation_equal_compute: Metrics,
    validation_with_learned_critic: Metrics,
    validation_with_verifier_feedback: Metrics,
    calibrated_critic_threshold: f32,
    test_equal_compute: Metrics,
    test_with_learned_critic: Metrics,
    test_with_verifier_feedback: Metrics,
    limitations: Vec<&'static str>,
}

#[derive(Clone, Copy, Debug)]
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn range(&mut self, minimum: usize, maximum: usize) -> usize {
        minimum + (self.next() % (maximum - minimum + 1) as u64) as usize
    }

    fn unit(&mut self) -> f32 {
        (self.next() as f64 / u64::MAX as f64) as f32
    }

    fn bit(&mut self) -> u8 {
        (self.next() & 1) as u8
    }
}

impl Example {
    fn generate(seed: u64, index: usize, shifted: bool) -> Self {
        let task = TaskFamily::ALL[index % TASK_COUNT];
        let mut rng = Rng(seed.wrapping_add(index as u64).max(1));
        let mut observation = vec![0.0; MAX_NODES * OBSERVATION_WIDTH];
        let mut query_observation = vec![0.0; MAX_NODES * OBSERVATION_WIDTH];
        let mut targets = vec![0.0; MAX_NODES];
        let mut label_mask = vec![0.0; MAX_NODES];
        let mut attention_mask = vec![0_u8; MAX_NODES * MAX_NODES];
        for node in 0..MAX_NODES {
            attention_mask[node * MAX_NODES + node] = 1;
        }
        let mut held_out_rule = None;

        match task {
            TaskFamily::RelationalLogic => {
                let active = if shifted {
                    rng.range(17, 24)
                } else {
                    rng.range(6, 16)
                };
                let source = rng.range(0, active - 1);
                let mut edges = vec![Vec::new(); active];
                for from in 0..active {
                    for to in 0..active {
                        if from != to && rng.unit() < if shifted { 0.12 } else { 0.18 } {
                            edges[from].push(to);
                            attention_mask[to * MAX_NODES + from] = 1;
                        }
                    }
                }
                let mut reachable = vec![false; active];
                reachable[source] = true;
                let mut stack = vec![source];
                while let Some(node) = stack.pop() {
                    for &next in &edges[node] {
                        if !reachable[next] {
                            reachable[next] = true;
                            stack.push(next);
                        }
                    }
                }
                for node in 0..active {
                    set_feature(&mut observation, node, task.index(), 13, 1.0);
                    set_feature(&mut observation, node, 5, 5, f32::from(node == source));
                    targets[node] = f32::from(reachable[node]);
                    label_mask[node] = 1.0;
                }
                query_observation.clone_from(&observation);
                Self::finish(
                    task,
                    active,
                    observation,
                    query_observation,
                    targets,
                    true,
                    label_mask,
                    attention_mask,
                    held_out_rule,
                )
            }
            TaskFamily::ConstraintColoring => {
                let active = if shifted {
                    rng.range(17, 24)
                } else {
                    rng.range(6, 16)
                };
                let mut colors = vec![0_u8; active];
                for node in 1..active {
                    colors[node] = colors[node - 1] ^ 1;
                    attention_mask[node * MAX_NODES + node - 1] = 1;
                    attention_mask[(node - 1) * MAX_NODES + node] = 1;
                }
                for left in 0..active {
                    for right in (left + 1)..active {
                        if colors[left] != colors[right] && rng.unit() < 0.12 {
                            attention_mask[left * MAX_NODES + right] = 1;
                            attention_mask[right * MAX_NODES + left] = 1;
                        }
                    }
                }
                let source_color = colors[0];
                for node in 0..active {
                    set_feature(&mut observation, node, task.index(), 13, 1.0);
                    set_feature(&mut observation, node, 5, 5, f32::from(node == 0));
                    targets[node] = f32::from(colors[node] ^ source_color);
                    label_mask[node] = 1.0;
                }
                query_observation.clone_from(&observation);
                Self::finish(
                    task,
                    active,
                    observation,
                    query_observation,
                    targets,
                    true,
                    label_mask,
                    attention_mask,
                    held_out_rule,
                )
            }
            TaskFamily::PrefixArithmetic => {
                let active = if shifted {
                    rng.range(17, 24)
                } else {
                    rng.range(6, 16)
                };
                let mut parity = 0_u8;
                for node in 0..active {
                    let bit = rng.bit();
                    parity ^= bit;
                    set_feature(&mut observation, node, task.index(), 13, 1.0);
                    set_feature(&mut observation, node, 7, 7, f32::from(bit));
                    set_feature(&mut observation, node, 16, 16, node as f32 / active as f32);
                    targets[node] = f32::from(parity);
                    label_mask[node] = 1.0;
                    if node > 0 {
                        attention_mask[node * MAX_NODES + node - 1] = 1;
                    }
                }
                query_observation.clone_from(&observation);
                Self::finish(
                    task,
                    active,
                    observation,
                    query_observation,
                    targets,
                    true,
                    label_mask,
                    attention_mask,
                    held_out_rule,
                )
            }
            TaskFamily::DelayedMemory => {
                let cells = if shifted {
                    rng.range(21, 23)
                } else {
                    rng.range(4, 20)
                };
                let active = cells + 1;
                let query_node = cells;
                let mut keys = (0..32).collect::<Vec<_>>();
                for index in (1..keys.len()).rev() {
                    let other = rng.range(0, index);
                    keys.swap(index, other);
                }
                let query_key = keys[rng.range(0, cells - 1)];
                let values = (0..cells).map(|_| rng.bit()).collect::<Vec<_>>();
                for node in 0..cells {
                    set_feature(&mut observation, node, task.index(), 13, 1.0);
                    set_feature(&mut observation, node, 8, 8, (keys[node] & 1) as f32);
                    set_feature(&mut observation, node, 9, 9, ((keys[node] >> 1) & 1) as f32);
                    set_feature(
                        &mut observation,
                        node,
                        10,
                        10,
                        ((keys[node] >> 2) & 1) as f32,
                    );
                    set_feature(
                        &mut observation,
                        node,
                        11,
                        11,
                        ((keys[node] >> 3) & 1) as f32,
                    );
                    set_feature(
                        &mut observation,
                        node,
                        22,
                        22,
                        ((keys[node] >> 4) & 1) as f32,
                    );
                    set_feature(&mut observation, node, 12, 12, f32::from(values[node]));
                    set_feature(&mut query_observation, node, task.index(), 13, 1.0);
                    attention_mask[query_node * MAX_NODES + node] = 1;
                }
                set_feature(&mut observation, query_node, task.index(), 13, 1.0);
                set_feature(&mut query_observation, query_node, task.index(), 13, 1.0);
                set_feature(&mut query_observation, query_node, 6, 6, 1.0);
                set_feature(
                    &mut query_observation,
                    query_node,
                    8,
                    8,
                    (query_key & 1) as f32,
                );
                set_feature(
                    &mut query_observation,
                    query_node,
                    9,
                    9,
                    ((query_key >> 1) & 1) as f32,
                );
                set_feature(
                    &mut query_observation,
                    query_node,
                    10,
                    10,
                    ((query_key >> 2) & 1) as f32,
                );
                set_feature(
                    &mut query_observation,
                    query_node,
                    11,
                    11,
                    ((query_key >> 3) & 1) as f32,
                );
                set_feature(
                    &mut query_observation,
                    query_node,
                    22,
                    22,
                    ((query_key >> 4) & 1) as f32,
                );
                let selected = keys.iter().position(|key| *key == query_key).unwrap();
                targets[query_node] = f32::from(values[selected]);
                label_mask[query_node] = 1.0;
                attention_mask[query_node * MAX_NODES + query_node] = 1;
                Self::finish(
                    task,
                    active,
                    observation,
                    query_observation,
                    targets,
                    false,
                    label_mask,
                    attention_mask,
                    held_out_rule,
                )
            }
            TaskFamily::GridAbstraction => {
                let side = if shifted { 5 } else { rng.range(2, 4) };
                let active = side * side;
                // Training uses each primitive transform alone (or identity).
                // The test split composes horizontal and vertical reflection.
                let rule = if shifted { 4 } else { rng.range(0, 3) as u8 };
                let input = (0..active).map(|_| rng.bit()).collect::<Vec<_>>();
                for row in 0..side {
                    for col in 0..side {
                        let node = row * side + col;
                        set_feature(&mut observation, node, task.index(), 13, 1.0);
                        set_feature(&mut observation, node, 7, 7, f32::from(input[node]));
                        set_feature(
                            &mut observation,
                            node,
                            16,
                            16,
                            row as f32 / (side - 1).max(1) as f32,
                        );
                        set_feature(
                            &mut observation,
                            node,
                            17,
                            17,
                            col as f32 / (side - 1).max(1) as f32,
                        );
                        set_feature(
                            &mut observation,
                            node,
                            18,
                            18,
                            f32::from(rule == 0 || rule == 4),
                        );
                        set_feature(
                            &mut observation,
                            node,
                            19,
                            19,
                            f32::from(rule == 1 || rule == 4),
                        );
                        set_feature(&mut observation, node, 20, 20, f32::from(rule == 2));
                        for other in 0..active {
                            attention_mask[node * MAX_NODES + other] = 1;
                        }
                        let source_row = if rule == 1 || rule == 4 {
                            side - 1 - row
                        } else {
                            row
                        };
                        let source_col = if rule == 0 || rule == 4 {
                            side - 1 - col
                        } else {
                            col
                        };
                        let source_index = source_row * side + source_col;
                        targets[node] = if rule == 2 {
                            f32::from(input[source_index] ^ 1)
                        } else {
                            f32::from(input[source_index])
                        };
                        label_mask[node] = 1.0;
                    }
                }
                held_out_rule = (shifted && rule == 4).then_some(rule);
                query_observation.clone_from(&observation);
                Self::finish(
                    task,
                    active,
                    observation,
                    query_observation,
                    targets,
                    true,
                    label_mask,
                    attention_mask,
                    held_out_rule,
                )
            }
        }
    }

    // This constructor mirrors every serialized Example field; splitting its
    // inputs would add an intermediate type without reducing the data contract.
    #[allow(clippy::too_many_arguments)]
    fn finish(
        task: TaskFamily,
        active_nodes: usize,
        initial_observation: Vec<f32>,
        query_observation: Vec<f32>,
        targets: Vec<f32>,
        labels_available_at_store: bool,
        label_mask: Vec<f32>,
        attention_mask: Vec<u8>,
        held_out_rule: Option<u8>,
    ) -> Self {
        Self {
            task,
            active_nodes,
            initial_observation,
            query_observation,
            targets,
            labels_available_at_store,
            label_mask,
            attention_mask,
            held_out_rule,
        }
    }

    fn observations_at(&self, step: usize, previous: &[f32], feedback: &[f32]) -> Vec<f32> {
        let base = if self.task == TaskFamily::DelayedMemory && step > 0 {
            &self.query_observation
        } else {
            &self.initial_observation
        };
        let mut observation = base.clone();
        if step > 0 {
            for node in 0..MAX_NODES {
                set_feature(
                    &mut observation,
                    node,
                    PREVIOUS_PREDICTION,
                    PREVIOUS_PREDICTION,
                    previous[node],
                );
                set_feature(
                    &mut observation,
                    node,
                    VERIFIER_FEEDBACK,
                    VERIFIER_FEEDBACK,
                    feedback[node],
                );
            }
        }
        observation
    }

    fn labels_at(&self, step: usize) -> Vec<f32> {
        if self.task == TaskFamily::DelayedMemory && step == 0 && !self.labels_available_at_store {
            vec![0.0; MAX_NODES]
        } else {
            self.label_mask.clone()
        }
    }
}

fn set_feature(data: &mut [f32], node: usize, first: usize, second: usize, value: f32) {
    data[node * OBSERVATION_WIDTH + first] = value;
    data[node * OBSERVATION_WIDTH + second] = value;
}

fn main() -> Result<()> {
    let args = Args::parse();
    if !(128..=20_000).contains(&args.train_examples)
        || !(1..=1000).contains(&args.epochs)
        || !(1..=32).contains(&args.batch_size)
        || args.batch_size > args.train_examples
        || !(64..=1024).contains(&args.hidden_width)
        || !(0.00001..=0.1).contains(&args.learning_rate)
        || args.max_vram_mib == 0
        || args.max_vram_mib * 1024 * 1024 > CUDA_VRAM_CAP_BYTES
        || args.output_dir.exists()
    {
        bail!("arguments exceed configured bounds or output path already exists")
    }
    fs::create_dir_all(&args.output_dir)?;

    let data_started = Instant::now();
    let train = (0..args.train_examples)
        .map(|index| Example::generate(args.seed, index, false))
        .collect::<Vec<_>>();
    let validation = (0..TASK_COUNT * 64)
        .map(|index| Example::generate(args.seed ^ 0x5641_4c49_4441_5445, index, false))
        .collect::<Vec<_>>();
    let test = (0..TASK_COUNT * 64)
        .map(|index| Example::generate(args.seed ^ 0x5445_5354_5f53_4545, index, true))
        .collect::<Vec<_>>();
    let dataset_sha256 = hash_json(&(&train, &validation, &test))?;
    let data_prep_millis = data_started.elapsed().as_millis();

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
    let mut model = NoesisModel::new(
        OBSERVATION_WIDTH,
        args.hidden_width,
        MESSAGE_WIDTH,
        &train_device,
    )?;
    let parameters = model.parameter_count();
    if !(100_000..=5_000_000).contains(&parameters) {
        bail!("configured model falls outside the 100K–5M research budget: {parameters}")
    }
    let rows = args.batch_size * MAX_NODES;
    let base_estimate = estimate_training_memory(parameters, rows, args.hidden_width, MAX_STEPS)?;
    let attention_workspace = (rows * rows * std::mem::size_of::<f32>() * 4 * MAX_STEPS) as u64;
    let estimated_training_bytes = base_estimate.training_bytes + attention_workspace;
    if estimated_training_bytes > args.max_vram_mib * 1024 * 1024 {
        bail!("training memory estimate exceeds the configured VRAM budget")
    }
    let monitor = if matches!(args.device, DeviceChoice::Cuda) {
        let monitor_estimate = MemoryEstimate {
            parameters,
            training_bytes: estimated_training_bytes,
        };
        Some(CudaBudgetMonitor::start(
            args.max_vram_mib * 1024 * 1024,
            monitor_estimate,
            args.gpu_index,
        )?)
    } else {
        None
    };

    let data_hash = dataset_sha256.clone();
    let train_loss_initial = mean_loss(&model, &train, args.batch_size, &train_device)?;
    let mut optimizer = AdamConfig::new().init();
    let mut order = (0..train.len()).collect::<Vec<_>>();
    let mut optimizer_updates = 0;
    let mut first_gradient_l2 = 0.0;
    let mut last_gradient_l2 = 0.0;
    let training_start = Instant::now();
    for epoch in 0..args.epochs {
        shuffle(&mut order, args.seed.wrapping_add(epoch as u64));
        for batch in order.chunks(args.batch_size) {
            if let Some(monitor) = &monitor {
                monitor.check_batch_boundary()?;
            }
            let samples = batch.iter().map(|&index| &train[index]).collect::<Vec<_>>();
            let loss = episode_loss(&model, &samples, &train_device)?;
            let gradients = GradientsParams::from_grads(loss.backward(), &model);
            let gradient_l2 = gradient_norm(&model, &gradients);
            if !gradient_l2.is_finite() || gradient_l2 <= 0.0 {
                bail!("multitask Noesis training produced invalid or zero gradients")
            }
            if optimizer_updates == 0 {
                first_gradient_l2 = gradient_l2;
            }
            last_gradient_l2 = gradient_l2;
            model = optimizer.step(args.learning_rate, model, gradients);
            optimizer_updates += 1;
        }
    }
    let training_millis = training_start.elapsed().as_millis();
    let train_loss_final = mean_loss(&model, &train, args.batch_size, &train_device)?;
    if let Some(monitor) = &monitor {
        monitor.check_batch_boundary()?;
    }
    let measured_process_vram_peak_bytes = monitor.as_ref().map(CudaBudgetMonitor::peak_bytes);
    let cuda_gpu_name = monitor
        .as_ref()
        .map(|monitor| monitor.gpu_name().to_owned());
    drop(monitor);

    let model = model.valid();
    let calibrated_critic_threshold = calibrate_critic_threshold(&model, &validation, &device)?;
    let validation_start = Instant::now();
    let no_feedback_validation = evaluate(
        &model,
        &validation,
        &device,
        FeedbackMode::None,
        calibrated_critic_threshold,
    )?;
    let learned_critic_validation = evaluate(
        &model,
        &validation,
        &device,
        FeedbackMode::LearnedCritic,
        calibrated_critic_threshold,
    )?;
    let feedback_validation = evaluate(
        &model,
        &validation,
        &device,
        FeedbackMode::Verifier,
        calibrated_critic_threshold,
    )?;
    let validation_millis = validation_start.elapsed().as_millis();
    let test_start = Instant::now();
    let no_feedback_test = evaluate(
        &model,
        &test,
        &device,
        FeedbackMode::None,
        calibrated_critic_threshold,
    )?;
    let learned_critic_test = evaluate(
        &model,
        &test,
        &device,
        FeedbackMode::LearnedCritic,
        calibrated_critic_threshold,
    )?;
    let feedback_test = evaluate(
        &model,
        &test,
        &device,
        FeedbackMode::Verifier,
        calibrated_critic_threshold,
    )?;
    let test_millis = test_start.elapsed().as_millis();

    let checkpoint = checkpoint_bytes(&model)?;
    let checkpoint_sha256 = format!("{:x}", Sha256::digest(&checkpoint));
    let manifest = ArtifactManifest::for_noesis(
        format!("noesis.multitask.{}", args.hidden_width),
        &model,
        optimizer_updates as u64,
        &checkpoint,
    );
    let noesis_artifact_sha256 = manifest.checkpoint_sha256.clone();
    let manifest_path = args.output_dir.join("noesis.manifest.json");
    fs::write(manifest_path, manifest.to_json_bytes()?)?;
    fs::write(args.output_dir.join("noesis.bpk"), &checkpoint)?;
    let report = Report {
        experiment: "jev_multitask_noesis_reflection_v1",
        claim: "Shared Noesis architecture trained across five generated structured task families; experimental, not general reasoning proof",
        seed: args.seed,
        device: match args.device {
            DeviceChoice::Flex => "flex",
            DeviceChoice::Cuda => "cuda",
        },
        hidden_width: args.hidden_width,
        parameter_count: parameters,
        train_examples: train.len(),
        trainable_tasks: TaskFamily::ALL.to_vec(),
        validation_examples: validation.len(),
        test_examples: test.len(),
        test_size_shift: "larger graphs and memories; 5x5 grids",
        test_withheld_grid_composition:
            "horizontal_reflection + vertical_reflection (both primitives trained alone)",
        epochs: args.epochs,
        batch_size: args.batch_size,
        optimizer_updates,
        train_loss_initial,
        train_loss_final,
        first_gradient_l2,
        last_gradient_l2,
        training_millis,
        validation_millis,
        test_millis,
        peak_rss_kib: peak_rss_kib(),
        estimated_training_bytes,
        configured_cuda_cap_bytes: args.max_vram_mib * 1024 * 1024,
        measured_process_vram_peak_bytes,
        cuda_gpu_name,
        dataset_sha256: data_hash,
        checkpoint_sha256,
        noesis_artifact_sha256,
        validation_equal_compute: no_feedback_validation,
        validation_with_learned_critic: learned_critic_validation,
        validation_with_verifier_feedback: feedback_validation,
        calibrated_critic_threshold,
        test_equal_compute: no_feedback_test,
        test_with_learned_critic: learned_critic_test,
        test_with_verifier_feedback: feedback_test,
        limitations: vec![
            "All task families are procedurally generated and share a binary node-output contract; this does not establish transfer to arbitrary reasoning tasks.",
            "The composed grid rule and larger-size split are held out; each primitive transform and the task family are present in training.",
            "Verifier feedback is an exact binary error signal; this is narrower than free-form diagnosis or learned alternative-strategy generation.",
            "Praxis is not trained by this runner; the existing task-DAG model remains only the coordination regression.",
            "The CUDA memory limit is a soft monitor and the estimator includes a conservative attention workspace allowance, not allocator-level enforcement.",
        ],
    };
    let report_json = serde_json::to_vec_pretty(&report)?;
    fs::write(args.output_dir.join("report.json"), &report_json)?;
    println!("{}", String::from_utf8_lossy(&report_json));
    eprintln!("data preparation: {data_prep_millis} ms");
    Ok(())
}

fn episode_loss(model: &NoesisModel, samples: &[&Example], device: &Device) -> Result<Tensor<1>> {
    anyhow::ensure!(!samples.is_empty(), "episode batch cannot be empty");
    let batch = samples.len();
    let rows = batch * MAX_NODES;
    let attention = batch_attention(samples);
    let attention = Tensor::from_data(TensorData::new(attention, [rows, rows]), device);
    let mut state = model.core.initial_state(rows, device)?;
    let mut previous = vec![0.0_f32; rows];
    let mut feedback = vec![0.0_f32; rows];
    let mut total_loss = Tensor::zeros([1], device);
    for step in 0..MAX_STEPS {
        let (observation, targets, label_mask) = batch_step(samples, step, &previous, &feedback);
        let observation = Tensor::from_data(
            TensorData::new(observation, [rows, OBSERVATION_WIDTH]),
            device,
        );
        let peer = Tensor::zeros([rows, MESSAGE_WIDTH], device);
        let output = model.forward_graph(observation, state, peer, attention.clone())?;
        state = output.latent.clone();
        let target = Tensor::from_data(TensorData::new(targets.clone(), [rows]), device);
        let mask = Tensor::from_data(TensorData::new(label_mask.clone(), [rows]), device);
        let count = mask.clone().sum().clamp_min(1.0);
        let predicted = activation::sigmoid(output.reachability_logits.clone()).reshape([rows]);
        let task_loss = ((predicted.clone() - target.clone()).powf_scalar(2.0) * mask.clone())
            .sum()
            / count.clone();

        let guesses = predicted.into_data().try_to_vec::<f32>()?;
        let mut wrong = vec![0.0_f32; rows];
        for row in 0..rows {
            if label_mask[row] > 0.0 {
                wrong[row] = f32::from((guesses[row] >= 0.5) != (targets[row] >= 0.5));
            }
        }
        let wrong_tensor = Tensor::from_data(TensorData::new(wrong.clone(), [rows]), device);
        let criticism_logits = output.criticism_logits.reshape([rows]);
        let positive_count = wrong.iter().sum::<f32>();
        let negative_count = label_mask.iter().sum::<f32>() - positive_count;
        let positive_weight = (negative_count / positive_count.max(1.0)).clamp(1.0, 10.0);
        let critic_weights = (wrong_tensor.clone() * (positive_weight - 1.0) + 1.0) * mask;
        let critic_normalizer = critic_weights.clone().sum().clamp_min(1.0);
        let critic_bce =
            activation::softplus(criticism_logits.clone(), 1.0) - criticism_logits * wrong_tensor;
        let critic_loss = (critic_bce * critic_weights).sum() / critic_normalizer;
        total_loss = total_loss + task_loss + critic_loss;
        previous = guesses
            .into_iter()
            .map(|value| f32::from(value >= 0.5))
            .collect();
        feedback = wrong
            .into_iter()
            .enumerate()
            .map(|(row, is_wrong)| {
                if label_mask[row] == 0.0 {
                    0.0
                } else if is_wrong > 0.5 {
                    1.0
                } else {
                    -1.0
                }
            })
            .collect();
    }
    Ok(total_loss / MAX_STEPS as f32)
}

fn batch_step(
    samples: &[&Example],
    step: usize,
    previous: &[f32],
    feedback: &[f32],
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let rows = samples.len() * MAX_NODES;
    let mut observations = vec![0.0; rows * OBSERVATION_WIDTH];
    let mut targets = vec![0.0; rows];
    let mut masks = vec![0.0; rows];
    for (sample_index, sample) in samples.iter().enumerate() {
        let sample_observation = sample.observations_at(
            step,
            &previous[sample_index * MAX_NODES..(sample_index + 1) * MAX_NODES],
            &feedback[sample_index * MAX_NODES..(sample_index + 1) * MAX_NODES],
        );
        let base = sample_index * MAX_NODES;
        observations[base * OBSERVATION_WIDTH..(base + MAX_NODES) * OBSERVATION_WIDTH]
            .copy_from_slice(&sample_observation);
        targets[base..base + MAX_NODES].copy_from_slice(&sample.targets);
        masks[base..base + MAX_NODES].copy_from_slice(&sample.labels_at(step));
    }
    (observations, targets, masks)
}

fn batch_attention(samples: &[&Example]) -> Vec<f32> {
    let rows = samples.len() * MAX_NODES;
    let mut attention = vec![0.0; rows * rows];
    for (sample_index, sample) in samples.iter().enumerate() {
        let base = sample_index * MAX_NODES;
        for row in 0..MAX_NODES {
            for col in 0..MAX_NODES {
                attention[(base + row) * rows + base + col] =
                    f32::from(sample.attention_mask[row * MAX_NODES + col]);
            }
        }
    }
    attention
}

fn mean_loss(
    model: &NoesisModel,
    examples: &[Example],
    batch_size: usize,
    device: &Device,
) -> Result<f64> {
    let mut total = 0.0_f64;
    let mut batches = 0;
    for chunk in examples.chunks(batch_size) {
        let refs = chunk.iter().collect::<Vec<_>>();
        total += episode_loss(model, &refs, device)?
            .into_data()
            .try_to_vec::<f32>()?[0] as f64;
        batches += 1;
    }
    anyhow::ensure!(batches > 0, "loss requested for an empty dataset");
    Ok(total / batches as f64)
}

fn calibrate_critic_threshold(
    model: &NoesisModel,
    examples: &[Example],
    device: &Device,
) -> Result<f32> {
    let mut selected = 0.5_f32;
    let mut best_accuracy = -1.0_f64;
    for tick in (10..=90).step_by(5) {
        let threshold = tick as f32 / 100.0;
        let metrics = evaluate(
            model,
            examples,
            device,
            FeedbackMode::LearnedCritic,
            threshold,
        )?;
        if metrics.final_accuracy > best_accuracy {
            best_accuracy = metrics.final_accuracy;
            selected = threshold;
        }
    }
    Ok(selected)
}

fn evaluate(
    model: &NoesisModel,
    examples: &[Example],
    device: &Device,
    feedback_mode: FeedbackMode,
    critic_threshold: f32,
) -> Result<Metrics> {
    let mut initial_correct = 0_usize;
    let mut initial_total = 0_usize;
    let mut initial_exact_episodes = 0_usize;
    let mut final_correct = 0_usize;
    let mut final_total = 0_usize;
    let mut final_exact_episodes = 0_usize;
    let mut critic_tp = 0_usize;
    let mut critic_fp = 0_usize;
    let mut critic_fn = 0_usize;
    let mut per_task = BTreeMap::<String, (usize, usize)>::new();
    for example in examples {
        let attention = Tensor::from_data(
            TensorData::new(
                example
                    .attention_mask
                    .iter()
                    .map(|value| *value as f32)
                    .collect(),
                [MAX_NODES, MAX_NODES],
            ),
            device,
        );
        let mut state = model.core.initial_state(MAX_NODES, device)?;
        let mut previous = vec![0.0_f32; MAX_NODES];
        let mut feedback = vec![0.0_f32; MAX_NODES];
        let mut initial_episode_correct = true;
        let mut final_episode_correct = true;
        let mut initial_labels_seen = false;
        let mut final_labels_seen = false;
        for step in 0..MAX_STEPS {
            let no_feedback = [0.0; MAX_NODES];
            // Both arms receive the model's previous candidate; only the
            // reflection arm receives verifier feedback about that candidate.
            let input_previous: &[f32] = previous.as_slice();
            let input_feedback: &[f32] = if matches!(feedback_mode, FeedbackMode::None) {
                &no_feedback
            } else {
                feedback.as_slice()
            };
            let obs = example.observations_at(step, input_previous, input_feedback);
            let output = model.forward_graph(
                Tensor::from_data(TensorData::new(obs, [MAX_NODES, OBSERVATION_WIDTH]), device),
                state,
                Tensor::zeros([MAX_NODES, MESSAGE_WIDTH], device),
                attention.clone(),
            )?;
            state = output.latent;
            let probabilities = activation::sigmoid(output.reachability_logits)
                .into_data()
                .try_to_vec::<f32>()?;
            let critic = activation::sigmoid(output.criticism_logits)
                .into_data()
                .try_to_vec::<f32>()?;
            let labels = example.labels_at(step);
            let mut next_feedback = vec![0.0; MAX_NODES];
            for node in 0..MAX_NODES {
                if labels[node] == 0.0 {
                    continue;
                }
                let guess = f32::from(probabilities[node] >= 0.5);
                let wrong = guess != example.targets[node];
                if (example.task != TaskFamily::DelayedMemory && step == 0)
                    || (example.task == TaskFamily::DelayedMemory && step == 1)
                {
                    initial_labels_seen = true;
                    initial_episode_correct &= !wrong;
                    initial_total += 1;
                    initial_correct += usize::from(!wrong);
                }
                if step + 1 == MAX_STEPS {
                    final_labels_seen = true;
                    final_episode_correct &= !wrong;
                    final_total += 1;
                    final_correct += usize::from(!wrong);
                    let entry = per_task.entry(example.task.label().to_owned()).or_default();
                    entry.0 += usize::from(!wrong);
                    entry.1 += 1;
                }
                let critic_positive = critic[node] >= critic_threshold;
                critic_tp += usize::from(critic_positive && wrong);
                critic_fp += usize::from(critic_positive && !wrong);
                critic_fn += usize::from(!critic_positive && wrong);
                next_feedback[node] = match feedback_mode {
                    FeedbackMode::None => 0.0,
                    FeedbackMode::Verifier => {
                        if wrong {
                            1.0
                        } else {
                            -1.0
                        }
                    }
                    FeedbackMode::LearnedCritic => {
                        if critic_positive {
                            1.0
                        } else {
                            -1.0
                        }
                    }
                };
            }
            previous = probabilities
                .into_iter()
                .map(|probability| f32::from(probability >= 0.5))
                .collect();
            feedback = next_feedback;
        }
        initial_exact_episodes += usize::from(initial_labels_seen && initial_episode_correct);
        final_exact_episodes += usize::from(final_labels_seen && final_episode_correct);
    }
    let ratio = |numerator: usize, denominator: usize| {
        if denominator == 0 {
            0.0
        } else {
            numerator as f64 / denominator as f64
        }
    };
    Ok(Metrics {
        examples: examples.len(),
        initial_accuracy: ratio(initial_correct, initial_total),
        initial_exact_episode_accuracy: ratio(initial_exact_episodes, examples.len()),
        final_accuracy: ratio(final_correct, final_total),
        final_exact_episode_accuracy: ratio(final_exact_episodes, examples.len()),
        final_accuracy_by_task: per_task
            .into_iter()
            .map(|(task, (correct, total))| (task, ratio(correct, total)))
            .collect(),
        critic_precision: ratio(critic_tp, critic_tp + critic_fp),
        critic_recall: ratio(critic_tp, critic_tp + critic_fn),
    })
}

fn gradient_norm(model: &NoesisModel, gradients: &GradientsParams) -> f64 {
    struct Visitor<'a> {
        gradients: &'a GradientsParams,
        squared: f64,
    }
    impl ModuleVisitor for Visitor<'_> {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            if let Some(gradient) = self.gradients.get::<D>(param.id) {
                self.squared += gradient
                    .into_data()
                    .try_to_vec::<f32>()
                    .unwrap_or_default()
                    .into_iter()
                    .map(|value| (value as f64).powi(2))
                    .sum::<f64>();
            }
        }
    }
    let mut visitor = Visitor {
        gradients,
        squared: 0.0,
    };
    model.visit(&mut visitor);
    visitor.squared.sqrt()
}

fn shuffle(values: &mut [usize], seed: u64) {
    let mut rng = Rng(seed.max(1));
    for index in (1..values.len()).rev() {
        let other = rng.range(0, index);
        values.swap(index, other);
    }
}

fn hash_json(value: &impl Serialize) -> Result<String> {
    Ok(format!("{:x}", Sha256::digest(serde_json::to_vec(value)?)))
}

fn peak_rss_kib() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let mut usage = std::mem::MaybeUninit::<libc::rusage>::zeroed();
        // SAFETY: getrusage writes one rusage record to the valid pointer.
        let result = unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) };
        if result == 0 {
            // SAFETY: successful getrusage initialized the record.
            Some(unsafe { usage.assume_init() }.ru_maxrss as u64)
        } else {
            None
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_multitask_examples_have_bounded_masked_observations() {
        for (index, task) in TaskFamily::ALL.into_iter().enumerate() {
            let sample = Example::generate(91, index, false);
            assert_eq!(sample.task, task);
            assert!((1..=MAX_NODES).contains(&sample.active_nodes));
            assert_eq!(
                sample.initial_observation.len(),
                MAX_NODES * OBSERVATION_WIDTH
            );
            assert!((0..sample.active_nodes)
                .all(|node| { sample.initial_observation[node * OBSERVATION_WIDTH + 13] == 1.0 }));
            assert!(sample
                .attention_mask
                .chunks_exact(MAX_NODES)
                .enumerate()
                .all(|(node, row)| row[node] == 1));
            assert!(sample
                .targets
                .iter()
                .all(|target| *target == 0.0 || *target == 1.0));
        }
    }

    #[test]
    fn delayed_memory_hides_the_query_until_after_the_write_step() {
        let sample = (0..TASK_COUNT)
            .map(|index| Example::generate(19, index, false))
            .find(|sample| sample.task == TaskFamily::DelayedMemory)
            .unwrap();
        assert!(!sample.labels_available_at_store);
        let query = sample
            .query_observation
            .chunks_exact(OBSERVATION_WIDTH)
            .position(|row| row[6] == 1.0)
            .unwrap();
        assert_eq!(sample.labels_at(0).iter().sum::<f32>(), 0.0);
        assert_eq!(sample.labels_at(1)[query], 1.0);
        for node in 0..sample.active_nodes - 1 {
            assert_eq!(sample.query_observation[node * OBSERVATION_WIDTH + 12], 0.0);
        }
    }

    #[test]
    fn test_split_uses_larger_entities_and_a_held_out_grid_composition() {
        let samples = (0..TASK_COUNT).map(|index| Example::generate(37, index, true));
        let test = samples.collect::<Vec<_>>();
        assert!(test.iter().all(|sample| {
            sample.active_nodes
                >= if sample.task == TaskFamily::DelayedMemory {
                    22
                } else {
                    17
                }
        }));
        let grid = test
            .iter()
            .find(|sample| sample.task == TaskFamily::GridAbstraction)
            .unwrap();
        assert_eq!(grid.held_out_rule, Some(4));
    }

    #[test]
    fn batched_attention_cannot_connect_distinct_examples() {
        let left = Example::generate(3, 0, false);
        let right = Example::generate(7, 1, false);
        let mask = batch_attention(&[&left, &right]);
        let rows = MAX_NODES * 2;
        for row in 0..MAX_NODES {
            for col in MAX_NODES..rows {
                assert_eq!(mask[row * rows + col], 0.0);
                assert_eq!(mask[col * rows + row], 0.0);
            }
        }
    }
}
