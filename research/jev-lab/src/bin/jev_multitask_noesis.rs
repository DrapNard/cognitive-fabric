//! Multitask recurrent Noesis candidate with verifier-feedback revision.
//!
//! The generated suite spans relational logic, constraint coloring, prefix
//! arithmetic, delayed associative memory and grid transformations. The task
//! DAG runner remains a separate coordination regression. This binary trains
//! the shared production Noesis architecture and emits a normal Jev artifact.

use anyhow::{bail, Context, Result};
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
    jev_model::{
        checkpoint_bytes, ArtifactManifest, NoesisModel, NoesisObservationField,
        NoesisObservationV2, NOESIS_OBSERVATION_SCHEMA_V2_WIDTH,
    },
};
use rand_chacha::ChaCha8Rng;
use rand_core::{RngCore, SeedableRng};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashSet},
    fs,
    path::PathBuf,
    time::Instant,
};

const OBSERVATION_WIDTH: usize = NOESIS_OBSERVATION_SCHEMA_V2_WIDTH;
const MESSAGE_WIDTH: usize = 16;
const MAX_NODES: usize = 25;
const MAX_STEPS: usize = 8;
const TASK_COUNT: usize = 5;
// First RTX 3060 candidate-evaluation profiling run measured 2.59 GB process
// VRAM despite a 14 MB tensor estimate. Keep a 3 GiB CUDA runtime/backend
// reserve until allocator-level workspace telemetry is available.
const CUDA_BACKEND_RESERVE_BYTES: u64 = 3 * 1024 * 1024 * 1024;
const PREVIOUS_PREDICTION: NoesisObservationField = NoesisObservationField::PreviousCandidate;
const VERIFIER_FEEDBACK: NoesisObservationField = NoesisObservationField::VerifierFeedback;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, ValueEnum)]
enum DeviceChoice {
    #[default]
    Flex,
    Cuda,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, ValueEnum, Serialize)]
#[serde(rename_all = "snake_case")]
enum TrainingMode {
    /// Train a separately initialized role model without critic or feedback.
    NoFeedback,
    /// Progressively replace aggregate process-checker cues with the learned critic.
    #[default]
    ScheduledDiagnosis,
    /// Historical mismatch control: exposes per-output binary correctness.
    AnswerOracleControl,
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
    /// Number of recurrent steps to retain in each backward graph (1..=8).
    #[arg(long, default_value_t = MAX_STEPS)]
    tbptt_window: usize,
    #[arg(long, default_value_t = 128)]
    hidden_width: usize,
    #[arg(long, default_value_t = 0.001)]
    learning_rate: f64,
    #[arg(long, value_enum, default_value_t = TrainingMode::ScheduledDiagnosis)]
    training_mode: TrainingMode,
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
    /// Run only the fixed candidate-pool evaluation from a saved manifest and
    /// its sibling .bpk checkpoint; do not train or overwrite either artifact.
    #[arg(long)]
    fixed_pool_checkpoint: Option<PathBuf>,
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
    AdaptiveLearned,
    ProcessVerifier,
    AnswerOracleControl,
    RandomRevision,
}

impl TaskFamily {
    const ALL: [Self; TASK_COUNT] = [
        Self::RelationalLogic,
        Self::ConstraintColoring,
        Self::PrefixArithmetic,
        Self::DelayedMemory,
        Self::GridAbstraction,
    ];

    #[cfg(test)]
    fn index(self) -> usize {
        match self {
            Self::RelationalLogic => 0,
            Self::ConstraintColoring => 1,
            Self::PrefixArithmetic => 2,
            Self::DelayedMemory => 3,
            Self::GridAbstraction => 4,
        }
    }

    fn observation_field(self) -> NoesisObservationField {
        match self {
            Self::RelationalLogic => NoesisObservationField::TaskRelationalLogic,
            Self::ConstraintColoring => NoesisObservationField::TaskConstraintColoring,
            Self::PrefixArithmetic => NoesisObservationField::TaskPrefixArithmetic,
            Self::DelayedMemory => NoesisObservationField::TaskDelayedMemory,
            Self::GridAbstraction => NoesisObservationField::TaskGridAbstraction,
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

#[derive(Clone, Debug)]
struct CandidateSnapshot {
    proposal: Vec<f32>,
    critic_score: f32,
    diagnostic: Option<f32>,
}

/// Selects one internally consistent proposal record. The boolean tells the
/// recurrent-state selector whether to retain the current evaluation or restore
/// the snapshot associated with the selected historical proposal.
fn rank_candidate(
    current: CandidateSnapshot,
    previous_best: Option<&CandidateSnapshot>,
) -> (CandidateSnapshot, bool) {
    match previous_best {
        Some(best) if best.critic_score < current.critic_score => (best.clone(), false),
        _ => (current, true),
    }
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
    candidate_ranking_accuracy: f64,
    corrected_episode_rate: f64,
    regression_episode_rate: f64,
    mean_candidates_evaluated: f64,
    reachability_adversarial_cases: usize,
    reachability_false_acceptances: usize,
}

#[derive(Clone, Debug, Serialize)]
struct FixedPoolMetrics {
    examples: usize,
    candidates_per_example: usize,
    pass_at_k: f64,
    confidence_selected_success: f64,
    random_selected_success: f64,
    learned_critic_selected_success: f64,
    oracle_selected_success: f64,
    critic_selection_matches_oracle: f64,
    candidate_generation_forward_passes: usize,
    candidate_evaluation_forward_passes: usize,
    evaluation_micros: u128,
    caveat: &'static str,
}

#[derive(Clone, Debug, Serialize)]
struct Report {
    experiment: &'static str,
    claim: &'static str,
    seed: u64,
    device: &'static str,
    training_mode: TrainingMode,
    training_objective: &'static str,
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
    tbptt_window: usize,
    optimizer_updates: usize,
    train_loss_initial: f64,
    train_loss_final: f64,
    first_gradient_l2: f64,
    last_gradient_l2: f64,
    training_millis: u128,
    validation_millis: u128,
    test_millis: u128,
    fixed_candidate_pool: FixedPoolMetrics,
    peak_rss_after_data_kib: Option<u64>,
    peak_rss_after_training_kib: Option<u64>,
    peak_rss_kib: Option<u64>,
    estimated_training_bytes: u64,
    estimated_model_and_activation_bytes: u64,
    cuda_backend_reserve_bytes: u64,
    configured_cuda_cap_bytes: u64,
    cuda_process_baseline_bytes: Option<u64>,
    measured_process_vram_training_peak_bytes: Option<u64>,
    measured_process_vram_evaluation_peak_bytes: Option<u64>,
    measured_process_vram_evaluation_increment_bytes: Option<u64>,
    measured_process_vram_peak_bytes: Option<u64>,
    cuda_gpu_name: Option<String>,
    dataset_sha256: String,
    checkpoint_sha256: String,
    noesis_artifact_sha256: String,
    validation_equal_compute: Metrics,
    validation_with_learned_critic: Metrics,
    validation_with_process_diagnosis: Metrics,
    validation_with_answer_oracle_control: Metrics,
    validation_with_random_revision: Metrics,
    validation_with_adaptive_learned_control: Metrics,
    calibrated_critic_threshold: f32,
    calibrated_stop_threshold: f32,
    test_equal_compute: Metrics,
    test_with_learned_critic: Metrics,
    test_with_process_diagnosis: Metrics,
    test_with_answer_oracle_control: Metrics,
    test_with_random_revision: Metrics,
    test_with_adaptive_learned_control: Metrics,
    limitations: Vec<&'static str>,
}

#[derive(Clone, Debug)]
struct Rng(ChaCha8Rng);

impl Rng {
    fn seeded(seed: u64) -> Self {
        Self(ChaCha8Rng::seed_from_u64(seed))
    }

    fn next(&mut self) -> u64 {
        self.0.next_u64()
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
        let mut rng = Rng::seeded(derive_seed(seed, index as u64, 0x4558_414d_504c_4501));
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
                    set_feature(
                        &mut observation,
                        node,
                        task.observation_field(),
                        NoesisObservationField::ActiveEntity,
                        1.0,
                    );
                    set_feature(
                        &mut observation,
                        node,
                        NoesisObservationField::SourceNode,
                        NoesisObservationField::SourceNode,
                        f32::from(node == source),
                    );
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
                    set_feature(
                        &mut observation,
                        node,
                        task.observation_field(),
                        NoesisObservationField::ActiveEntity,
                        1.0,
                    );
                    set_feature(
                        &mut observation,
                        node,
                        NoesisObservationField::SourceNode,
                        NoesisObservationField::SourceNode,
                        f32::from(node == 0),
                    );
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
                    set_feature(
                        &mut observation,
                        node,
                        task.observation_field(),
                        NoesisObservationField::ActiveEntity,
                        1.0,
                    );
                    set_feature(
                        &mut observation,
                        node,
                        NoesisObservationField::SymbolInput,
                        NoesisObservationField::SymbolInput,
                        f32::from(bit),
                    );
                    set_feature(
                        &mut observation,
                        node,
                        NoesisObservationField::Position,
                        NoesisObservationField::Position,
                        node as f32 / active as f32,
                    );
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
                    set_feature(
                        &mut observation,
                        node,
                        task.observation_field(),
                        NoesisObservationField::ActiveEntity,
                        1.0,
                    );
                    set_feature(
                        &mut observation,
                        node,
                        NoesisObservationField::MemoryKeyBit0,
                        NoesisObservationField::MemoryKeyBit0,
                        (keys[node] & 1) as f32,
                    );
                    set_feature(
                        &mut observation,
                        node,
                        NoesisObservationField::MemoryKeyBit1,
                        NoesisObservationField::MemoryKeyBit1,
                        ((keys[node] >> 1) & 1) as f32,
                    );
                    set_feature(
                        &mut observation,
                        node,
                        NoesisObservationField::MemoryKeyBit2,
                        NoesisObservationField::MemoryKeyBit2,
                        ((keys[node] >> 2) & 1) as f32,
                    );
                    set_feature(
                        &mut observation,
                        node,
                        NoesisObservationField::MemoryKeyBit3,
                        NoesisObservationField::MemoryKeyBit3,
                        ((keys[node] >> 3) & 1) as f32,
                    );
                    set_feature(
                        &mut observation,
                        node,
                        NoesisObservationField::MemoryKeyBit4,
                        NoesisObservationField::MemoryKeyBit4,
                        ((keys[node] >> 4) & 1) as f32,
                    );
                    set_feature(
                        &mut observation,
                        node,
                        NoesisObservationField::MemoryValue,
                        NoesisObservationField::MemoryValue,
                        f32::from(values[node]),
                    );
                    set_feature(
                        &mut query_observation,
                        node,
                        task.observation_field(),
                        NoesisObservationField::ActiveEntity,
                        1.0,
                    );
                    attention_mask[query_node * MAX_NODES + node] = 1;
                }
                set_feature(
                    &mut observation,
                    query_node,
                    task.observation_field(),
                    NoesisObservationField::ActiveEntity,
                    1.0,
                );
                set_feature(
                    &mut query_observation,
                    query_node,
                    task.observation_field(),
                    NoesisObservationField::ActiveEntity,
                    1.0,
                );
                set_feature(
                    &mut query_observation,
                    query_node,
                    NoesisObservationField::QueryNode,
                    NoesisObservationField::QueryNode,
                    1.0,
                );
                set_feature(
                    &mut query_observation,
                    query_node,
                    NoesisObservationField::MemoryKeyBit0,
                    NoesisObservationField::MemoryKeyBit0,
                    (query_key & 1) as f32,
                );
                set_feature(
                    &mut query_observation,
                    query_node,
                    NoesisObservationField::MemoryKeyBit1,
                    NoesisObservationField::MemoryKeyBit1,
                    ((query_key >> 1) & 1) as f32,
                );
                set_feature(
                    &mut query_observation,
                    query_node,
                    NoesisObservationField::MemoryKeyBit2,
                    NoesisObservationField::MemoryKeyBit2,
                    ((query_key >> 2) & 1) as f32,
                );
                set_feature(
                    &mut query_observation,
                    query_node,
                    NoesisObservationField::MemoryKeyBit3,
                    NoesisObservationField::MemoryKeyBit3,
                    ((query_key >> 3) & 1) as f32,
                );
                set_feature(
                    &mut query_observation,
                    query_node,
                    NoesisObservationField::MemoryKeyBit4,
                    NoesisObservationField::MemoryKeyBit4,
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
                        set_feature(
                            &mut observation,
                            node,
                            task.observation_field(),
                            NoesisObservationField::ActiveEntity,
                            1.0,
                        );
                        set_feature(
                            &mut observation,
                            node,
                            NoesisObservationField::SymbolInput,
                            NoesisObservationField::SymbolInput,
                            f32::from(input[node]),
                        );
                        set_feature(
                            &mut observation,
                            node,
                            NoesisObservationField::Position,
                            NoesisObservationField::Position,
                            row as f32 / (side - 1).max(1) as f32,
                        );
                        set_feature(
                            &mut observation,
                            node,
                            NoesisObservationField::GridColumn,
                            NoesisObservationField::GridColumn,
                            col as f32 / (side - 1).max(1) as f32,
                        );
                        set_feature(
                            &mut observation,
                            node,
                            NoesisObservationField::GridReflectHorizontal,
                            NoesisObservationField::GridReflectHorizontal,
                            f32::from(rule == 0 || rule == 4),
                        );
                        set_feature(
                            &mut observation,
                            node,
                            NoesisObservationField::GridReflectVertical,
                            NoesisObservationField::GridReflectVertical,
                            f32::from(rule == 1 || rule == 4),
                        );
                        set_feature(
                            &mut observation,
                            node,
                            NoesisObservationField::GridInvertSymbol,
                            NoesisObservationField::GridInvertSymbol,
                            f32::from(rule == 2),
                        );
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

    fn feature(&self, node: usize, field: NoesisObservationField) -> f32 {
        self.initial_observation[node * OBSERVATION_WIDTH + field.index()]
    }
}

fn set_feature(
    data: &mut [f32],
    node: usize,
    first: NoesisObservationField,
    second: NoesisObservationField,
    value: f32,
) {
    let offset = node * OBSERVATION_WIDTH;
    data[offset + first.index()] = value;
    data[offset + second.index()] = value;
}

fn main() -> Result<()> {
    let args = Args::parse();
    if !(128..=20_000).contains(&args.train_examples)
        || !(1..=1000).contains(&args.epochs)
        || !(1..=32).contains(&args.batch_size)
        || args.batch_size > args.train_examples
        || !(1..=MAX_STEPS).contains(&args.tbptt_window)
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
    let mut seen_examples = HashSet::new();
    let train = generate_split(args.seed, args.train_examples, false, &mut seen_examples)?;
    let validation = generate_split(
        args.seed ^ 0x5641_4c49_4441_5445,
        TASK_COUNT * 64,
        false,
        &mut seen_examples,
    )?;
    let test = generate_split(
        args.seed ^ 0x5445_5354_5f53_4545,
        TASK_COUNT * 64,
        true,
        &mut seen_examples,
    )?;
    let dataset_sha256 = hash_json(&(&train, &validation, &test))?;
    let data_prep_millis = data_started.elapsed().as_millis();
    let peak_rss_after_data_kib = peak_rss_kib();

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
    if let Some(manifest_path) = &args.fixed_pool_checkpoint {
        let manifest: ArtifactManifest = serde_json::from_slice(&fs::read(manifest_path)?)?;
        anyhow::ensure!(
            manifest.observation_schema_id == "jev.noesis.entity/v2"
                && manifest.observation_width == OBSERVATION_WIDTH,
            "fixed-pool checkpoint does not use Noesis observation schema v2"
        );
        let checkpoint_path = manifest_path.with_extension("bpk");
        let model = NoesisModel::new(
            manifest.observation_width,
            manifest.hidden_width,
            manifest.message_width,
            &device,
        )?
        .try_load_file(checkpoint_path)
        .context("loading fixed-pool Noesis checkpoint")?
        .valid();
        let metrics = evaluate_fixed_candidate_pools(
            &model,
            &test,
            &device,
            args.seed ^ 0x504f_4f4c_4556_414c,
        )?;
        let report = serde_json::to_vec_pretty(&metrics)?;
        fs::write(args.output_dir.join("fixed-candidate-pool.json"), &report)?;
        println!("{}", String::from_utf8_lossy(&report));
        return Ok(());
    }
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
    let parameter_storage = (parameters as u64).saturating_mul(16);
    let activation_allowance = base_estimate
        .training_bytes
        .saturating_sub(parameter_storage);
    let estimated_model_and_activation_bytes = parameter_storage
        .saturating_add(activation_allowance.saturating_mul(2))
        .saturating_add(attention_workspace.saturating_mul(2));
    let cuda_backend_reserve_bytes = if matches!(args.device, DeviceChoice::Cuda) {
        CUDA_BACKEND_RESERVE_BYTES
    } else {
        0
    };
    let estimated_training_bytes =
        estimated_model_and_activation_bytes.saturating_add(cuda_backend_reserve_bytes);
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
    let train_loss_initial = mean_loss(
        &model,
        &train,
        args.batch_size,
        &train_device,
        args.training_mode,
        args.seed,
        args.tbptt_window,
    )?;
    let mut optimizer = AdamConfig::new().init();
    let mut order = (0..train.len()).collect::<Vec<_>>();
    let mut optimizer_updates = 0;
    let mut first_gradient_l2 = 0.0;
    let mut last_gradient_l2 = 0.0;
    let training_start = Instant::now();
    let updates_per_epoch = train.len().div_ceil(args.batch_size);
    let total_updates = updates_per_epoch * args.epochs;
    for epoch in 0..args.epochs {
        shuffle(
            &mut order,
            derive_seed(args.seed, epoch as u64, 0x5348_5546_464c_4501),
        );
        for batch in order.chunks(args.batch_size) {
            if let Some(monitor) = &monitor {
                monitor.check_batch_boundary()?;
            }
            let samples = batch.iter().map(|&index| &train[index]).collect::<Vec<_>>();
            let progress = optimizer_updates as f32 / total_updates.max(1) as f32;
            let loss = episode_loss(
                &model,
                &samples,
                &train_device,
                args.training_mode,
                progress,
                args.seed ^ optimizer_updates as u64,
                args.tbptt_window,
            )?;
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
    let peak_rss_after_training_kib = peak_rss_kib();
    let train_loss_final = mean_loss(
        &model,
        &train,
        args.batch_size,
        &train_device,
        args.training_mode,
        derive_seed(args.seed, total_updates as u64, 0x5452_4149_4e5f_5550),
        args.tbptt_window,
    )?;
    if let Some(monitor) = &monitor {
        monitor.check_batch_boundary()?;
    }
    let measured_process_vram_training_peak_bytes =
        monitor.as_ref().map(CudaBudgetMonitor::peak_bytes);
    let cuda_process_baseline_bytes = monitor.as_ref().map(CudaBudgetMonitor::baseline_bytes);
    let cuda_gpu_name = monitor
        .as_ref()
        .map(|monitor| monitor.gpu_name().to_owned());

    let model = model.valid();
    let calibrated_critic_threshold = calibrate_critic_threshold(&model, &validation, &device)?;
    let calibrated_stop_threshold = calibrate_stop_threshold(
        &model,
        &validation,
        &device,
        calibrated_critic_threshold,
        args.seed,
    )?;
    let validation_start = Instant::now();
    let no_feedback_validation = evaluate(
        &model,
        &validation,
        &device,
        FeedbackMode::None,
        calibrated_critic_threshold,
        calibrated_stop_threshold,
        args.seed,
    )?;
    let learned_critic_validation = evaluate(
        &model,
        &validation,
        &device,
        FeedbackMode::LearnedCritic,
        calibrated_critic_threshold,
        calibrated_stop_threshold,
        args.seed,
    )?;
    let feedback_validation = evaluate(
        &model,
        &validation,
        &device,
        FeedbackMode::ProcessVerifier,
        calibrated_critic_threshold,
        calibrated_stop_threshold,
        args.seed,
    )?;
    let answer_oracle_validation = evaluate(
        &model,
        &validation,
        &device,
        FeedbackMode::AnswerOracleControl,
        calibrated_critic_threshold,
        calibrated_stop_threshold,
        args.seed,
    )?;
    let random_revision_validation = evaluate(
        &model,
        &validation,
        &device,
        FeedbackMode::RandomRevision,
        calibrated_critic_threshold,
        calibrated_stop_threshold,
        args.seed,
    )?;
    let adaptive_validation = evaluate(
        &model,
        &validation,
        &device,
        FeedbackMode::AdaptiveLearned,
        calibrated_critic_threshold,
        calibrated_stop_threshold,
        args.seed,
    )?;
    let validation_millis = validation_start.elapsed().as_millis();
    let test_start = Instant::now();
    let no_feedback_test = evaluate(
        &model,
        &test,
        &device,
        FeedbackMode::None,
        calibrated_critic_threshold,
        calibrated_stop_threshold,
        args.seed,
    )?;
    let learned_critic_test = evaluate(
        &model,
        &test,
        &device,
        FeedbackMode::LearnedCritic,
        calibrated_critic_threshold,
        calibrated_stop_threshold,
        args.seed,
    )?;
    let feedback_test = evaluate(
        &model,
        &test,
        &device,
        FeedbackMode::ProcessVerifier,
        calibrated_critic_threshold,
        calibrated_stop_threshold,
        args.seed,
    )?;
    let answer_oracle_test = evaluate(
        &model,
        &test,
        &device,
        FeedbackMode::AnswerOracleControl,
        calibrated_critic_threshold,
        calibrated_stop_threshold,
        args.seed,
    )?;
    let random_revision_test = evaluate(
        &model,
        &test,
        &device,
        FeedbackMode::RandomRevision,
        calibrated_critic_threshold,
        calibrated_stop_threshold,
        args.seed,
    )?;
    let adaptive_test = evaluate(
        &model,
        &test,
        &device,
        FeedbackMode::AdaptiveLearned,
        calibrated_critic_threshold,
        calibrated_stop_threshold,
        args.seed,
    )?;
    let test_millis = test_start.elapsed().as_millis();
    let fixed_candidate_pool =
        evaluate_fixed_candidate_pools(&model, &test, &device, args.seed ^ 0x504f_4f4c_4556_414c)?;
    if let Some(monitor) = &monitor {
        monitor.check_batch_boundary()?;
    }
    let measured_process_vram_peak_bytes = monitor.as_ref().map(CudaBudgetMonitor::peak_bytes);
    let measured_process_vram_evaluation_peak_bytes = measured_process_vram_peak_bytes;
    let measured_process_vram_evaluation_increment_bytes = measured_process_vram_peak_bytes
        .zip(measured_process_vram_training_peak_bytes)
        .map(|(evaluation_peak, training_peak)| evaluation_peak.saturating_sub(training_peak));
    drop(monitor);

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
    fs::write(args.output_dir.join("noesis.manifest.bpk"), &checkpoint)?;
    let report = Report {
        experiment: "jev_multitask_noesis_reflection_v1",
        claim: "Shared Noesis architecture trained across five generated structured task families; experimental, not general reasoning proof",
        seed: args.seed,
        device: match args.device {
            DeviceChoice::Flex => "flex",
            DeviceChoice::Cuda => "cuda",
        },
        training_mode: args.training_mode,
        training_objective: match args.training_mode {
            TrainingMode::NoFeedback => "Sampled on-policy candidates; process/outcome reward baseline; no critic feedback",
            TrainingMode::ScheduledDiagnosis => "Sampled on-policy candidates; aggregate process diagnosis linearly replaced by learned critic; process/outcome reward baseline",
            TrainingMode::AnswerOracleControl => "Historical mismatch control with per-output correctness feedback",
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
        tbptt_window: args.tbptt_window,
        optimizer_updates,
        train_loss_initial,
        train_loss_final,
        first_gradient_l2,
        last_gradient_l2,
        training_millis,
        validation_millis,
        test_millis,
        fixed_candidate_pool,
        peak_rss_after_data_kib,
        peak_rss_after_training_kib,
        peak_rss_kib: peak_rss_kib(),
        estimated_training_bytes,
        estimated_model_and_activation_bytes,
        cuda_backend_reserve_bytes,
        configured_cuda_cap_bytes: args.max_vram_mib * 1024 * 1024,
        cuda_process_baseline_bytes,
        measured_process_vram_training_peak_bytes,
        measured_process_vram_evaluation_peak_bytes,
        measured_process_vram_evaluation_increment_bytes,
        measured_process_vram_peak_bytes,
        cuda_gpu_name,
        dataset_sha256: data_hash,
        checkpoint_sha256,
        noesis_artifact_sha256,
        validation_equal_compute: no_feedback_validation,
        validation_with_learned_critic: learned_critic_validation,
        validation_with_process_diagnosis: feedback_validation,
        validation_with_answer_oracle_control: answer_oracle_validation,
        validation_with_random_revision: random_revision_validation,
        validation_with_adaptive_learned_control: adaptive_validation,
        calibrated_critic_threshold,
        calibrated_stop_threshold,
        test_equal_compute: no_feedback_test,
        test_with_learned_critic: learned_critic_test,
        test_with_process_diagnosis: feedback_test,
        test_with_answer_oracle_control: answer_oracle_test,
        test_with_random_revision: random_revision_test,
        test_with_adaptive_learned_control: adaptive_test,
        limitations: vec![
            "All task families are procedurally generated and share a binary node-output contract; this does not establish transfer to arbitrary reasoning tasks.",
            "The composed grid rule and larger-size split are held out; each primitive transform and the task family are present in training.",
            "Process diagnoses are aggregate constraint-violation rates; delayed memory and grid tasks receive no process-feedback cue.",
            "Stochastic candidates permit learned ranking and latent rollback, but do not yet provide typed strategy proposals or structured backtracking operators.",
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

fn episode_loss(
    model: &NoesisModel,
    samples: &[&Example],
    device: &Device,
    training_mode: TrainingMode,
    progress: f32,
    seed: u64,
    tbptt_window: usize,
) -> Result<Tensor<1>> {
    anyhow::ensure!(!samples.is_empty(), "episode batch cannot be empty");
    let batch = samples.len();
    let rows = batch * MAX_NODES;
    let attention = batch_attention(samples);
    let attention = Tensor::from_data(TensorData::new(attention, [rows, rows]), device);
    let mut state = model.core.initial_state(rows, device)?;
    let mut previous = vec![0.0_f32; rows];
    let mut feedback = vec![0.0_f32; rows];
    let mut random = Rng::seeded(derive_seed(seed, 0, 0x4550_4953_4f44_455f));
    let mut total_loss = Tensor::zeros([1], device);
    let mut best_candidates = vec![None::<CandidateSnapshot>; batch];
    let mut best_state = Tensor::zeros([rows, model.core.hidden_width()], device);
    for step in 0..MAX_STEPS {
        let (observation_values, targets, label_mask) =
            batch_step(samples, step, &previous, &feedback);
        let observation = Tensor::from_data(
            TensorData::new(observation_values.clone(), [rows, OBSERVATION_WIDTH]),
            device,
        );
        let peer = Tensor::zeros([rows, MESSAGE_WIDTH], device);
        let output = model.forward_graph(
            observation.clone(),
            state.clone(),
            peer.clone(),
            attention.clone(),
        )?;
        let logits = output.reachability_logits.clone().reshape([rows]);
        let predicted = activation::sigmoid(logits.clone());
        let probabilities = predicted.clone().into_data().try_to_vec::<f32>()?;
        let candidate = sample_binary(&probabilities, &mut random);
        let conditioned = Tensor::from_data(
            TensorData::new(
                candidate_conditioned_observations(&observation_values, &candidate, rows)?,
                [rows, OBSERVATION_WIDTH],
            ),
            device,
        );
        // The evaluator reprocesses the proposal-conditioned observation from
        // the same pre-proposal state; it cannot score an unseen future answer.
        let evaluated = model.forward_graph(conditioned, state.clone(), peer, attention.clone())?;
        let target = Tensor::from_data(TensorData::new(targets.clone(), [rows]), device);
        let mask = Tensor::from_data(TensorData::new(label_mask.clone(), [rows]), device);
        let count = mask.clone().sum().clamp_min(1.0);
        let task_loss = ((predicted.clone() - target.clone()).powf_scalar(2.0) * mask.clone())
            .sum()
            / count.clone();
        let mut diagnostic_severity = vec![None; batch];
        let mut process_failures = vec![None; batch];
        let mut outcome_rewards = vec![0.0_f32; batch];
        let mut selected_scores = vec![0.0_f32; batch];
        let mut selected_diagnostics = vec![None; batch];
        let mut selected_candidates = candidate.clone();
        let mut choose_current = vec![1.0_f32; rows];
        let mut save_current = vec![0.0_f32; rows];
        let critic_probabilities = activation::sigmoid(evaluated.criticism_logits.clone())
            .reshape([rows])
            .into_data()
            .try_to_vec::<f32>()?;
        for (sample_index, sample) in samples.iter().enumerate() {
            let base = sample_index * MAX_NODES;
            let sample_candidate = &candidate[base..base + MAX_NODES];
            let process_severity = process_diagnostic(sample, sample_candidate);
            let labelled = label_mask[base..base + MAX_NODES]
                .iter()
                .filter(|value| **value > 0.0)
                .count();
            let outcome_severity = if labelled == 0 {
                None
            } else {
                Some(
                    sample_candidate
                        .iter()
                        .zip(&targets[base..base + MAX_NODES])
                        .zip(&label_mask[base..base + MAX_NODES])
                        .filter(|((guess, truth), active)| {
                            **active > 0.0 && ((**guess >= 0.5) != (**truth >= 0.5))
                        })
                        .count() as f32
                        / labelled as f32,
                )
            };
            let severity = process_severity.or(outcome_severity);
            diagnostic_severity[sample_index] = severity;
            process_failures[sample_index] = severity.map(|value| f32::from(value > 0.0));
            let mut correct = true;
            for node in 0..MAX_NODES {
                if label_mask[base + node] > 0.0 {
                    correct &= candidate[base + node] == targets[base + node];
                }
            }
            let outcome_reward = if labelled > 0 && correct { 1.0 } else { 0.0 };
            outcome_rewards[sample_index] = outcome_reward;
            let critic_score = critic_probabilities[base..base + MAX_NODES]
                .iter()
                .zip(&label_mask[base..base + MAX_NODES])
                .map(|(score, active)| score * active)
                .sum::<f32>()
                / label_mask[base..base + MAX_NODES]
                    .iter()
                    .sum::<f32>()
                    .max(1.0);
            selected_scores[sample_index] = critic_score;
            if labelled > 0 && matches!(training_mode, TrainingMode::ScheduledDiagnosis) {
                let current = CandidateSnapshot {
                    proposal: sample_candidate.to_vec(),
                    critic_score,
                    diagnostic: severity,
                };
                let (selected, keep_current) =
                    rank_candidate(current.clone(), best_candidates[sample_index].as_ref());
                selected_candidates[base..base + MAX_NODES].copy_from_slice(&selected.proposal);
                selected_scores[sample_index] = selected.critic_score;
                selected_diagnostics[sample_index] = selected.diagnostic;
                if keep_current {
                    best_candidates[sample_index] = Some(current);
                    save_current[base..base + MAX_NODES].fill(1.0);
                } else {
                    choose_current[base..base + MAX_NODES].fill(0.0);
                    save_current[base..base + MAX_NODES].fill(0.0);
                }
            } else if labelled > 0 {
                selected_diagnostics[sample_index] = severity;
            }
        }

        let current_mask =
            Tensor::from_data(TensorData::new(choose_current.clone(), [rows, 1]), device);
        let restore_mask = current_mask.clone().ones_like() - current_mask.clone();
        let save_mask = Tensor::from_data(TensorData::new(save_current, [rows, 1]), device);
        let best_keep = save_mask.clone().ones_like() - save_mask.clone();
        let evaluated_state = evaluated.latent.clone();
        state = current_mask * evaluated_state.clone() + restore_mask * best_state.clone();
        best_state = save_mask * evaluated_state + best_keep * best_state;

        let criticism_logits = evaluated.criticism_logits.clone().reshape([rows]);
        let value_logits = evaluated.planning_logits.reshape([rows]);
        let critic_target = match training_mode {
            TrainingMode::NoFeedback => vec![0.0; rows],
            TrainingMode::AnswerOracleControl => candidate
                .iter()
                .zip(&targets)
                .zip(&label_mask)
                .map(|((guess, truth), active)| {
                    f32::from(*active > 0.0 && (*guess >= 0.5) != (*truth >= 0.5))
                })
                .collect(),
            TrainingMode::ScheduledDiagnosis => {
                let mut labels = vec![0.0; rows];
                for (sample_index, failure) in process_failures.iter().enumerate() {
                    if let Some(failure) = failure {
                        let base = sample_index * MAX_NODES;
                        for node in 0..MAX_NODES {
                            if label_mask[base + node] > 0.0 {
                                labels[base + node] = *failure;
                            }
                        }
                    }
                }
                labels
            }
        };
        let critic_mask = if matches!(training_mode, TrainingMode::NoFeedback) {
            vec![0.0; rows]
        } else if matches!(training_mode, TrainingMode::ScheduledDiagnosis) {
            let mut applicable = vec![0.0; rows];
            for (sample_index, severity) in diagnostic_severity.iter().enumerate() {
                let base = sample_index * MAX_NODES;
                if severity.is_some() {
                    applicable[base..base + MAX_NODES]
                        .copy_from_slice(&label_mask[base..base + MAX_NODES]);
                }
            }
            applicable
        } else {
            label_mask.clone()
        };
        let critic_target = Tensor::from_data(TensorData::new(critic_target, [rows]), device);
        let critic_mask = Tensor::from_data(TensorData::new(critic_mask, [rows]), device);
        let positive_count: f32 = (critic_target.clone() * critic_mask.clone())
            .sum()
            .into_scalar();
        let total_critic_labels: f32 = critic_mask.clone().sum().into_scalar();
        let negative_count = (total_critic_labels - positive_count).max(0.0);
        let positive_weight = (negative_count / positive_count.max(1.0)).clamp(1.0, 10.0);
        let critic_weights = (critic_target.clone() * (positive_weight - 1.0) + 1.0) * critic_mask;
        let critic_normalizer = critic_weights.clone().sum().clamp_min(1.0);
        let critic_bce = activation::softplus(criticism_logits.clone(), 1.0)
            - criticism_logits * critic_target.clone();
        let critic_loss = (critic_bce * critic_weights).sum() / critic_normalizer;

        let mut reward_targets = vec![0.0; rows];
        for (sample_index, reward) in outcome_rewards.iter().enumerate() {
            let base = sample_index * MAX_NODES;
            for node in 0..MAX_NODES {
                if label_mask[base + node] > 0.0 {
                    reward_targets[base + node] = *reward;
                }
            }
        }
        let reward_targets = Tensor::from_data(TensorData::new(reward_targets, [rows]), device);
        let value_probabilities = activation::sigmoid(value_logits.clone());
        let value_loss = ((value_probabilities.clone() - reward_targets.clone()).powf_scalar(2.0)
            * mask.clone())
        .sum()
            / count.clone();
        let sampled = Tensor::from_data(TensorData::new(candidate.clone(), [rows]), device);
        let log_probability = -activation::softplus(-logits.clone(), 1.0) * sampled.clone()
            - activation::softplus(logits, 1.0) * (sampled.ones_like() - sampled);
        let advantage = (reward_targets - value_probabilities.detach()).detach();
        let policy_loss = -(log_probability * advantage * mask).sum() / count;

        total_loss = total_loss
            + task_loss
            + critic_loss * f32::from(!matches!(training_mode, TrainingMode::NoFeedback))
            + value_loss * 0.1
            + policy_loss * 0.05;

        feedback = vec![0.0; rows];
        for (sample_index, sample) in samples.iter().enumerate() {
            let base = sample_index * MAX_NODES;
            let learned_feedback = selected_scores[sample_index];
            match training_mode {
                TrainingMode::NoFeedback => {}
                TrainingMode::AnswerOracleControl => {
                    for node in 0..MAX_NODES {
                        if label_mask[base + node] > 0.0 {
                            feedback[base + node] = if (candidate[base + node] >= 0.5)
                                != (targets[base + node] >= 0.5)
                            {
                                1.0
                            } else {
                                -1.0
                            };
                        }
                    }
                }
                TrainingMode::ScheduledDiagnosis => {
                    if let Some(severity) = selected_diagnostics[sample_index] {
                        let oracle_ratio = 1.0 - progress.clamp(0.0, 1.0);
                        let signal =
                            oracle_ratio * severity + (1.0 - oracle_ratio) * learned_feedback;
                        feedback[base..base + sample.active_nodes].fill(signal);
                    }
                }
            }
        }
        // The next recurrent observation must consume the candidate whose
        // latent state was selected above, never the rejected fresh proposal.
        previous = selected_candidates;
        if (step + 1) % tbptt_window == 0 && step + 1 < MAX_STEPS {
            state = state.detach();
            best_state = best_state.detach();
        }
    }
    Ok(total_loss / MAX_STEPS as f32)
}

fn sample_binary(probabilities: &[f32], rng: &mut Rng) -> Vec<f32> {
    probabilities
        .iter()
        .map(|probability| f32::from(rng.unit() < *probability))
        .collect()
}

/// Returns only a task-level violation rate. It does not expose a correct bit
/// or identify which entity differs from the target. Tasks without a process
/// constraint deliberately return `None`; they receive outcome rewards during
/// training but no answer-bearing verifier cue at inference.
fn process_diagnostic(example: &Example, candidate: &[f32]) -> Option<f32> {
    let active = example.active_nodes;
    if candidate.len() < active || active == 0 {
        return None;
    }
    let violations = match example.task {
        TaskFamily::RelationalLogic => {
            let source = (0..active)
                .find(|node| example.feature(*node, NoesisObservationField::SourceNode) > 0.5)?;
            let mut reachable = vec![false; active];
            reachable[source] = true;
            let mut frontier = vec![source];
            while let Some(from) = frontier.pop() {
                for (to, is_reachable) in reachable.iter_mut().enumerate() {
                    if from != to
                        && example.attention_mask[to * MAX_NODES + from] != 0
                        && !*is_reachable
                    {
                        *is_reachable = true;
                        frontier.push(to);
                    }
                }
            }
            let mut violations = 0_usize;
            for node in 0..active {
                violations += usize::from((candidate[node] >= 0.5) != reachable[node]);
            }
            (violations, active)
        }
        TaskFamily::ConstraintColoring => {
            let mut violations = usize::from(candidate[0] >= 0.5);
            let mut checked = 1_usize;
            for left in 0..active {
                for right in (left + 1)..active {
                    if example.attention_mask[left * MAX_NODES + right] != 0 {
                        checked += 1;
                        violations +=
                            usize::from((candidate[left] >= 0.5) == (candidate[right] >= 0.5));
                    }
                }
            }
            (violations, checked)
        }
        TaskFamily::PrefixArithmetic => {
            let mut violations = 0_usize;
            for node in 0..active {
                let bit = example.feature(node, NoesisObservationField::SymbolInput) >= 0.5;
                let previous = node > 0 && candidate[node - 1] >= 0.5;
                let expected = previous ^ bit;
                violations += usize::from((candidate[node] >= 0.5) != expected);
            }
            (violations, active)
        }
        TaskFamily::DelayedMemory | TaskFamily::GridAbstraction => return None,
    };
    Some((violations.0 as f32 / violations.1.max(1) as f32).clamp(0.0, 1.0))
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

fn candidate_conditioned_observations(
    observations: &[f32],
    candidates: &[f32],
    rows: usize,
) -> Result<Vec<f32>> {
    anyhow::ensure!(
        rows > 0 && observations.len() == rows * OBSERVATION_WIDTH && candidates.len() == rows,
        "Candidate-conditioned observation dimensions do not match schema v2"
    );
    let mut conditioned = observations.to_vec();
    for (row, candidate) in candidates.iter().copied().enumerate() {
        let start = row * OBSERVATION_WIDTH;
        let mut typed =
            NoesisObservationV2::from_slice(&conditioned[start..start + OBSERVATION_WIDTH])?;
        typed.set(NoesisObservationField::CandidateProposal, candidate)?;
        conditioned[start..start + OBSERVATION_WIDTH].copy_from_slice(typed.as_slice());
    }
    Ok(conditioned)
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
    training_mode: TrainingMode,
    seed: u64,
    tbptt_window: usize,
) -> Result<f64> {
    let mut total = 0.0_f64;
    let mut batches = 0;
    for (batch_index, chunk) in examples.chunks(batch_size).enumerate() {
        let refs = chunk.iter().collect::<Vec<_>>();
        total += episode_loss(
            model,
            &refs,
            device,
            training_mode,
            1.0,
            seed ^ batch_index as u64,
            tbptt_window,
        )?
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
    let calibration_examples = &examples[..examples.len().min(80)];
    for tick in [20, 35, 50, 65, 80] {
        let threshold = tick as f32 / 100.0;
        let metrics = evaluate(
            model,
            calibration_examples,
            device,
            FeedbackMode::LearnedCritic,
            threshold,
            1.1,
            0,
        )?;
        if metrics.final_exact_episode_accuracy > best_accuracy {
            best_accuracy = metrics.final_exact_episode_accuracy;
            selected = threshold;
        }
    }
    Ok(selected)
}

fn calibrate_stop_threshold(
    model: &NoesisModel,
    examples: &[Example],
    device: &Device,
    critic_threshold: f32,
    seed: u64,
) -> Result<f32> {
    let calibration_examples = &examples[..examples.len().min(80)];
    let mut selected = 1.1_f32;
    let mut best_score = f64::NEG_INFINITY;
    for threshold in [0.55_f32, 0.65, 0.75, 0.85, 0.95] {
        let metrics = evaluate(
            model,
            calibration_examples,
            device,
            FeedbackMode::AdaptiveLearned,
            critic_threshold,
            threshold,
            seed,
        )?;
        // Select the validation threshold by exact task success while charging
        // a small, predeclared cost for additional candidate evaluations.
        let score = metrics.final_exact_episode_accuracy
            - 0.01 * metrics.mean_candidates_evaluated / MAX_STEPS as f64;
        if score > best_score {
            best_score = score;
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
    stop_threshold: f32,
    seed: u64,
) -> Result<Metrics> {
    let mut initial_correct = 0_usize;
    let mut initial_total = 0_usize;
    let mut initial_exact_episodes = 0_usize;
    let mut final_correct = 0_usize;
    let mut final_total = 0_usize;
    let mut final_exact_episodes = 0_usize;
    let mut initially_wrong_episodes = 0_usize;
    let mut corrected_episodes = 0_usize;
    let mut initially_correct_episodes = 0_usize;
    let mut regressed_episodes = 0_usize;
    let mut candidates_evaluated = 0_usize;
    let mut critic_tp = 0_usize;
    let mut critic_fp = 0_usize;
    let mut critic_fn = 0_usize;
    let mut correctly_ranked_pairs = 0_usize;
    let mut rankable_candidate_pairs = 0_usize;
    let mut reachability_adversarial_cases = 0_usize;
    let mut reachability_false_acceptances = 0_usize;
    let mut per_task = BTreeMap::<String, (usize, usize)>::new();
    for (example_index, example) in examples.iter().enumerate() {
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
        let mut rng = Rng::seeded(derive_seed(
            seed,
            example_index as u64,
            0x4556_414c_5f52_4556,
        ));
        let mut best_candidate: Option<Vec<f32>> = None;
        let mut best_state = None;
        let mut best_critic_score = f32::INFINITY;
        let mut best_value_score = 0.0_f32;
        let mut best_verifier_score = f32::INFINITY;
        let mut initial_episode_correct = true;
        let mut final_episode_correct = true;
        let mut initial_labels_seen = false;
        let mut final_labels_seen = false;
        let mut candidate_evaluations = Vec::<(f32, bool)>::new();
        if example.task == TaskFamily::RelationalLogic
            && example
                .targets
                .iter()
                .take(example.active_nodes)
                .any(|target| *target < 0.5)
        {
            reachability_adversarial_cases += 1;
            let all_reachable = vec![1.0_f32; MAX_NODES];
            if process_diagnostic(example, &all_reachable) == Some(0.0) {
                reachability_false_acceptances += 1;
            }
        }
        for step in 0..MAX_STEPS {
            let obs = example.observations_at(step, &previous, &feedback);
            let output = model.forward_graph(
                Tensor::from_data(
                    TensorData::new(obs.clone(), [MAX_NODES, OBSERVATION_WIDTH]),
                    device,
                ),
                state.clone(),
                Tensor::zeros([MAX_NODES, MESSAGE_WIDTH], device),
                attention.clone(),
            )?;
            let probabilities = activation::sigmoid(output.reachability_logits)
                .into_data()
                .try_to_vec::<f32>()?;
            let labels = example.labels_at(step);
            let mut candidate = sample_binary(&probabilities, &mut rng);
            let conditioned = Tensor::from_data(
                TensorData::new(
                    candidate_conditioned_observations(&obs, &candidate, MAX_NODES)?,
                    [MAX_NODES, OBSERVATION_WIDTH],
                ),
                device,
            );
            let evaluated = model.forward_graph(
                conditioned,
                state.clone(),
                Tensor::zeros([MAX_NODES, MESSAGE_WIDTH], device),
                attention.clone(),
            )?;
            let critic = activation::sigmoid(evaluated.criticism_logits.clone())
                .into_data()
                .try_to_vec::<f32>()?;
            let value = activation::sigmoid(evaluated.planning_logits.clone())
                .into_data()
                .try_to_vec::<f32>()?;
            let labels_count = labels.iter().filter(|value| **value > 0.0).count();
            let critic_score = critic
                .iter()
                .zip(&labels)
                .map(|(score, active)| score * active)
                .sum::<f32>()
                / labels.iter().sum::<f32>().max(1.0);
            let candidate_value = value
                .iter()
                .zip(&labels)
                .map(|(score, active)| score * active)
                .sum::<f32>()
                / labels.iter().sum::<f32>().max(1.0);
            let candidate_failed = labels_count > 0
                && candidate.iter().zip(&example.targets).zip(&labels).any(
                    |((guess, truth), active)| {
                        *active > 0.0 && ((*guess >= 0.5) != (*truth >= 0.5))
                    },
                );
            if labels_count > 0 {
                candidates_evaluated += 1;
                let critic_positive = critic_score >= critic_threshold;
                critic_tp += usize::from(critic_positive && candidate_failed);
                critic_fp += usize::from(critic_positive && !candidate_failed);
                critic_fn += usize::from(!critic_positive && candidate_failed);
                candidate_evaluations.push((critic_score, candidate_failed));
            }
            let diagnostic = process_diagnostic(example, &candidate);
            let evaluated_state = evaluated.latent.clone();
            let mut selected_critic_score = critic_score;
            let mut selected_value_score = candidate_value;
            let mut selected_diagnostic = diagnostic;
            let has_candidate = labels_count > 0;
            let use_learned_rank = matches!(
                feedback_mode,
                FeedbackMode::LearnedCritic | FeedbackMode::AdaptiveLearned
            );
            let use_verifier_rank =
                matches!(feedback_mode, FeedbackMode::ProcessVerifier) && diagnostic.is_some();
            let use_random_rank = matches!(feedback_mode, FeedbackMode::RandomRevision);
            if has_candidate && use_learned_rank {
                if best_candidate.is_none() || critic_score <= best_critic_score {
                    best_critic_score = critic_score;
                    best_value_score = candidate_value;
                    best_candidate = Some(candidate.clone());
                    best_state = Some(evaluated_state.clone());
                    state = evaluated_state;
                } else {
                    candidate = best_candidate
                        .as_ref()
                        .context("candidate-conditioned ranking lost its saved solution")?
                        .clone();
                    state = best_state.as_ref().unwrap().clone();
                    selected_critic_score = best_critic_score;
                    selected_value_score = best_value_score;
                }
            } else if has_candidate && use_verifier_rank {
                let score = diagnostic.unwrap_or(1.0);
                if best_candidate.is_none() || score <= best_verifier_score {
                    best_verifier_score = score;
                    best_candidate = Some(candidate.clone());
                    best_value_score = candidate_value;
                    best_state = Some(evaluated_state.clone());
                    state = evaluated_state;
                } else {
                    candidate = best_candidate
                        .as_ref()
                        .context("process verifier lost its saved solution")?
                        .clone();
                    state = best_state
                        .as_ref()
                        .context("process verifier lost its saved state")?
                        .clone();
                    selected_diagnostic = Some(best_verifier_score);
                    selected_value_score = best_value_score;
                }
            } else if has_candidate && use_random_rank {
                let accept = best_candidate.is_none() || rng.bit() == 1;
                if accept {
                    best_candidate = Some(candidate.clone());
                    best_value_score = candidate_value;
                    best_state = Some(evaluated_state.clone());
                    state = evaluated_state;
                } else {
                    candidate = best_candidate.as_ref().unwrap().clone();
                    state = best_state.as_ref().unwrap().clone();
                    selected_value_score = best_value_score;
                }
            } else {
                state = evaluated_state;
                if matches!(
                    feedback_mode,
                    FeedbackMode::None | FeedbackMode::AnswerOracleControl
                ) {
                    best_candidate = Some(candidate.clone());
                    best_value_score = candidate_value;
                    best_state = Some(state.clone());
                }
            }

            let mut next_feedback = vec![0.0; MAX_NODES];
            for node in 0..MAX_NODES {
                if labels[node] == 0.0 {
                    continue;
                }
                let guess = candidate[node];
                let wrong = guess != example.targets[node];
                if !initial_labels_seen && labels_count > 0 {
                    initial_episode_correct &= !wrong;
                    initial_total += 1;
                    initial_correct += usize::from(!wrong);
                }
            }
            if !initial_labels_seen && labels_count > 0 {
                initial_labels_seen = true;
            }
            match feedback_mode {
                FeedbackMode::None => {}
                FeedbackMode::ProcessVerifier => {
                    if let Some(severity) = selected_diagnostic {
                        next_feedback[..example.active_nodes].fill(severity);
                    }
                }
                FeedbackMode::LearnedCritic | FeedbackMode::AdaptiveLearned => {
                    if has_candidate && selected_critic_score >= critic_threshold {
                        next_feedback[..example.active_nodes].fill(selected_critic_score);
                    }
                }
                FeedbackMode::AnswerOracleControl => {
                    for node in 0..example.active_nodes {
                        if labels[node] > 0.0 {
                            next_feedback[node] =
                                if (candidate[node] >= 0.5) != (example.targets[node] >= 0.5) {
                                    1.0
                                } else {
                                    -1.0
                                };
                        }
                    }
                }
                FeedbackMode::RandomRevision => {}
            }
            previous = candidate;
            feedback = next_feedback;
            let should_stop = matches!(feedback_mode, FeedbackMode::AdaptiveLearned)
                && has_candidate
                && selected_value_score >= stop_threshold;
            if should_stop {
                break;
            }
        }
        let final_labels = example.labels_at(MAX_STEPS - 1);
        for node in 0..MAX_NODES {
            if final_labels[node] == 0.0 {
                continue;
            }
            final_labels_seen = true;
            let correct = (previous[node] >= 0.5) == (example.targets[node] >= 0.5);
            final_episode_correct &= correct;
            final_total += 1;
            final_correct += usize::from(correct);
            let entry = per_task.entry(example.task.label().to_owned()).or_default();
            entry.0 += usize::from(correct);
            entry.1 += 1;
        }
        for (index, (left_score, left_failed)) in candidate_evaluations.iter().enumerate() {
            for (right_score, right_failed) in candidate_evaluations.iter().skip(index + 1) {
                if left_failed == right_failed {
                    continue;
                }
                rankable_candidate_pairs += 1;
                let pair_correct = if *left_failed {
                    left_score > right_score
                } else {
                    right_score > left_score
                };
                correctly_ranked_pairs += usize::from(pair_correct);
            }
        }
        let initial_success = initial_labels_seen && initial_episode_correct;
        let final_success = final_labels_seen && final_episode_correct;
        initial_exact_episodes += usize::from(initial_success);
        final_exact_episodes += usize::from(final_success);
        initially_wrong_episodes += usize::from(initial_labels_seen && !initial_success);
        corrected_episodes += usize::from(initial_labels_seen && !initial_success && final_success);
        initially_correct_episodes += usize::from(initial_success);
        regressed_episodes += usize::from(initial_success && final_labels_seen && !final_success);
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
        candidate_ranking_accuracy: ratio(correctly_ranked_pairs, rankable_candidate_pairs),
        corrected_episode_rate: ratio(corrected_episodes, initially_wrong_episodes),
        regression_episode_rate: ratio(regressed_episodes, initially_correct_episodes),
        mean_candidates_evaluated: ratio(candidates_evaluated, examples.len()),
        reachability_adversarial_cases,
        reachability_false_acceptances,
    })
}

/// Compares selectors on one immutable candidate pool per example. Candidate
/// generation is autoregressive and uses only model predictions; labels are
/// read only after the pool is complete to calculate the exact oracle ceiling.
fn evaluate_fixed_candidate_pools(
    model: &NoesisModel,
    examples: &[Example],
    device: &Device,
    seed: u64,
) -> Result<FixedPoolMetrics> {
    #[derive(Clone)]
    struct ScoredCandidate {
        proposal: Vec<f32>,
        critic: f32,
        confidence: f32,
        errors: usize,
    }

    let started = Instant::now();
    let mut confidence_success = 0;
    let mut random_success = 0;
    let mut critic_success = 0;
    let mut oracle_success = 0;
    let mut critic_oracle_match = 0;
    let mut pass_at_k = 0;
    let mut random = Rng::seeded(derive_seed(seed, 0, 0x5241_4e44_4f4d_5f43));
    for (example_index, example) in examples.iter().enumerate() {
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
        let labels = example.labels_at(MAX_STEPS - 1);
        let mut state = model.core.initial_state(MAX_NODES, device)?;
        let mut previous = vec![0.0; MAX_NODES];
        let mut feedback = vec![0.0; MAX_NODES];
        let mut episode_rng = Rng::seeded(derive_seed(
            seed,
            example_index as u64,
            0x4f52_4143_4c45_5f43,
        ));
        let mut pool = Vec::with_capacity(MAX_STEPS);
        for step in 0..MAX_STEPS {
            let observation = example.observations_at(step, &previous, &feedback);
            let output = model.forward_graph(
                Tensor::from_data(
                    TensorData::new(observation.clone(), [MAX_NODES, OBSERVATION_WIDTH]),
                    device,
                ),
                state.clone(),
                Tensor::zeros([MAX_NODES, MESSAGE_WIDTH], device),
                attention.clone(),
            )?;
            let probabilities = activation::sigmoid(output.reachability_logits.clone())
                .into_data()
                .try_to_vec::<f32>()?;
            let proposal = sample_binary(&probabilities, &mut episode_rng);
            let conditioned =
                candidate_conditioned_observations(&observation, &proposal, MAX_NODES)?;
            let evaluated = model.forward_graph(
                Tensor::from_data(
                    TensorData::new(conditioned, [MAX_NODES, OBSERVATION_WIDTH]),
                    device,
                ),
                state.clone(),
                Tensor::zeros([MAX_NODES, MESSAGE_WIDTH], device),
                attention.clone(),
            )?;
            let critic_probabilities = activation::sigmoid(evaluated.criticism_logits)
                .into_data()
                .try_to_vec::<f32>()?;
            let critic = critic_probabilities
                .iter()
                .zip(&labels)
                .map(|(score, active)| score * active)
                .sum::<f32>()
                / labels.iter().sum::<f32>().max(1.0);
            let confidence = probabilities
                .iter()
                .zip(&labels)
                .map(|(probability, active)| (2.0 * (probability - 0.5).abs()) * active)
                .sum::<f32>()
                / labels.iter().sum::<f32>().max(1.0);
            let errors = proposal
                .iter()
                .zip(&example.targets)
                .zip(&labels)
                .filter(|((guess, target), active)| {
                    **active > 0.0 && ((**guess >= 0.5) != (**target >= 0.5))
                })
                .count();
            pool.push(ScoredCandidate {
                proposal: proposal.clone(),
                critic,
                confidence,
                errors,
            });
            state = evaluated.latent;
            previous = proposal;
            feedback.fill(0.0);
        }
        let confidence_index = pool
            .iter()
            .enumerate()
            .max_by(|(_, left), (_, right)| left.confidence.total_cmp(&right.confidence))
            .map(|(index, _)| index)
            .unwrap_or(0);
        let critic_index = pool
            .iter()
            .enumerate()
            .min_by(|(_, left), (_, right)| left.critic.total_cmp(&right.critic))
            .map(|(index, _)| index)
            .unwrap_or(0);
        let oracle_index = pool
            .iter()
            .enumerate()
            .min_by_key(|(_, candidate)| candidate.errors)
            .map(|(index, _)| index)
            .unwrap_or(0);
        let random_index = random.range(0, pool.len() - 1);
        confidence_success += usize::from(pool[confidence_index].errors == 0);
        random_success += usize::from(pool[random_index].errors == 0);
        critic_success += usize::from(pool[critic_index].errors == 0);
        oracle_success += usize::from(pool[oracle_index].errors == 0);
        critic_oracle_match += usize::from(pool[critic_index].errors == pool[oracle_index].errors);
        pass_at_k += usize::from(pool.iter().any(|candidate| candidate.errors == 0));
        debug_assert_eq!(pool[oracle_index].proposal.len(), MAX_NODES);
    }
    let examples_count = examples.len().max(1);
    let ratio = |value: usize| value as f64 / examples_count as f64;
    Ok(FixedPoolMetrics {
        examples: examples.len(),
        candidates_per_example: MAX_STEPS,
        pass_at_k: ratio(pass_at_k),
        confidence_selected_success: ratio(confidence_success),
        random_selected_success: ratio(random_success),
        learned_critic_selected_success: ratio(critic_success),
        oracle_selected_success: ratio(oracle_success),
        critic_selection_matches_oracle: ratio(critic_oracle_match),
        candidate_generation_forward_passes: examples.len() * MAX_STEPS,
        candidate_evaluation_forward_passes: examples.len() * MAX_STEPS,
        evaluation_micros: started.elapsed().as_micros(),
        caveat: "The pool contains eight autoregressive binary assignments generated by the evaluated checkpoint; selectors rank the same pool, with exact labels used only for outcome scoring and the oracle ceiling.",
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
    let mut rng = Rng::seeded(seed);
    for index in (1..values.len()).rev() {
        let other = rng.range(0, index);
        values.swap(index, other);
    }
}

fn derive_seed(seed: u64, index: u64, domain: u64) -> u64 {
    // Domain-separated SplitMix64 derivation prevents adjacent episode indices
    // from becoming adjacent RNG states while preserving exact reproducibility.
    let mut value = seed ^ domain.rotate_left(17) ^ index.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    value = value.wrapping_add(0x9E37_79B9_7F4A_7C15);
    value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^ (value >> 31)
}

fn generate_split(
    seed: u64,
    count: usize,
    shifted: bool,
    seen: &mut HashSet<Vec<u8>>,
) -> Result<Vec<Example>> {
    let mut examples = Vec::with_capacity(count);
    for index in 0..count {
        let mut inserted = false;
        for retry in 0..1024_u64 {
            let retry_seed = derive_seed(seed, retry, 0x4445_4455_504c_4943);
            let candidate = Example::generate(retry_seed, index, shifted);
            let encoded = serde_json::to_vec(&candidate)?;
            if seen.insert(encoded) {
                examples.push(candidate);
                inserted = true;
                break;
            }
        }
        anyhow::ensure!(
            inserted,
            "unable to generate a unique example for index {index}; task may have too few distinct states"
        );
    }
    Ok(examples)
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
                .all(|node| { sample.feature(node, NoesisObservationField::ActiveEntity) == 1.0 }));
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
    fn default_seed_splits_have_reproducible_diverse_examples_without_index_trend() {
        fn split(
            seed: u64,
            count: usize,
            shifted: bool,
            seen: &mut HashSet<Vec<u8>>,
        ) -> Vec<Example> {
            generate_split(seed, count, shifted, seen).unwrap()
        }
        fn unique_count(examples: &[Example]) -> usize {
            examples
                .iter()
                .map(|example| serde_json::to_vec(example).unwrap())
                .collect::<std::collections::BTreeSet<_>>()
                .len()
        }
        fn index_correlation(values: &[f64]) -> f64 {
            let mean_x = (values.len() - 1) as f64 / 2.0;
            let mean_y = values.iter().sum::<f64>() / values.len() as f64;
            let covariance = values
                .iter()
                .enumerate()
                .map(|(index, value)| (index as f64 - mean_x) * (value - mean_y))
                .sum::<f64>();
            let variance_x = (0..values.len())
                .map(|index| (index as f64 - mean_x).powi(2))
                .sum::<f64>();
            let variance_y = values
                .iter()
                .map(|value| (value - mean_y).powi(2))
                .sum::<f64>();
            covariance / (variance_x * variance_y).sqrt()
        }

        let mut seen = HashSet::new();
        let train = split(20261211, 512, false, &mut seen);
        let validation = split(
            20261211 ^ 0x5641_4c49_4441_5445,
            TASK_COUNT * 64,
            false,
            &mut seen,
        );
        let test = split(
            20261211 ^ 0x5445_5354_5f53_4545,
            TASK_COUNT * 64,
            true,
            &mut seen,
        );
        for data in [&train, &validation, &test] {
            let uniqueness = unique_count(data) as f64 / data.len() as f64;
            assert_eq!(uniqueness, 1.0, "split must be deduplicated");
            assert_eq!(
                data.iter()
                    .map(|example| example.task.index())
                    .collect::<std::collections::BTreeSet<_>>()
                    .len(),
                TASK_COUNT
            );
        }
        assert_ne!(
            train[0].initial_observation,
            validation[0].initial_observation
        );
        assert_ne!(
            validation[0].initial_observation,
            test[0].initial_observation
        );
        let train_examples = train
            .iter()
            .map(|example| serde_json::to_vec(example).unwrap())
            .collect::<std::collections::BTreeSet<_>>();
        let validation_examples = validation
            .iter()
            .map(|example| serde_json::to_vec(example).unwrap())
            .collect::<std::collections::BTreeSet<_>>();
        assert!(train_examples.is_disjoint(&validation_examples));
        let complexity = |data: &[Example]| {
            data.iter()
                .map(|example| example.active_nodes as f64)
                .collect::<Vec<_>>()
        };
        for data in [&train, &validation, &test] {
            let values = complexity(data);
            let mean = values.iter().sum::<f64>() / values.len() as f64;
            let stddev = (values
                .iter()
                .map(|value| (value - mean).powi(2))
                .sum::<f64>()
                / values.len() as f64)
                .sqrt();
            assert!(stddev > 2.0, "degenerate task-size distribution: {stddev}");
            assert!(index_correlation(&values).abs() < 0.2);
        }
        assert_eq!(
            serde_json::to_vec(&train).unwrap(),
            serde_json::to_vec(&split(20261211, 512, false, &mut HashSet::new())).unwrap()
        );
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
            .position(|row| row[NoesisObservationField::QueryNode.index()] == 1.0)
            .unwrap();
        assert_eq!(sample.labels_at(0).iter().sum::<f32>(), 0.0);
        assert_eq!(sample.labels_at(1)[query], 1.0);
        for node in 0..sample.active_nodes - 1 {
            assert_eq!(
                sample.query_observation
                    [node * OBSERVATION_WIDTH + NoesisObservationField::MemoryValue.index()],
                0.0
            );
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

    #[test]
    fn process_diagnosis_is_an_aggregate_constraint_signal_not_a_target_vector() {
        let coloring = Example::generate(19, TaskFamily::ConstraintColoring.index(), false);
        let valid_coloring = coloring.targets.clone();
        let valid_severity = process_diagnostic(&coloring, &valid_coloring).unwrap();
        assert_eq!(valid_severity, 0.0);

        let mut invalid_coloring = valid_coloring;
        invalid_coloring[1] = invalid_coloring[0];
        let invalid_severity = process_diagnostic(&coloring, &invalid_coloring).unwrap();
        assert!(invalid_severity > 0.0 && invalid_severity <= 1.0);

        let delayed_memory = Example::generate(19, TaskFamily::DelayedMemory.index(), false);
        assert!(process_diagnostic(&delayed_memory, &delayed_memory.targets).is_none());
    }

    #[test]
    fn reachability_verifier_rejects_trivial_all_reachable_predictions() {
        let mut unreachable = Example::generate(19, TaskFamily::RelationalLogic.index(), false);
        for from in 0..unreachable.active_nodes {
            for to in 0..unreachable.active_nodes {
                unreachable.attention_mask[to * MAX_NODES + from] = u8::from(from == to);
            }
        }
        let all_reachable = vec![1.0; MAX_NODES];
        assert!(process_diagnostic(&unreachable, &all_reachable).unwrap() > 0.0);

        let mut all_reachable_graph = unreachable.clone();
        let source = (0..all_reachable_graph.active_nodes)
            .find(|node| {
                all_reachable_graph.feature(*node, NoesisObservationField::SourceNode) > 0.5
            })
            .unwrap();
        for node in 0..all_reachable_graph.active_nodes {
            all_reachable_graph.attention_mask[node * MAX_NODES + source] = 1;
        }
        assert_eq!(
            process_diagnostic(&all_reachable_graph, &all_reachable),
            Some(0.0)
        );
    }

    #[test]
    fn candidate_evaluator_observation_contains_the_actual_proposal() {
        let observation = vec![0.0; MAX_NODES * OBSERVATION_WIDTH];
        let mut candidate = vec![0.0; MAX_NODES];
        candidate[3] = 1.0;
        let mut observation = observation;
        let mut typed = NoesisObservationV2::from_slice(
            &observation[3 * OBSERVATION_WIDTH..4 * OBSERVATION_WIDTH],
        )
        .unwrap();
        typed.set(NoesisObservationField::GridColumn, 0.75).unwrap();
        observation[3 * OBSERVATION_WIDTH..4 * OBSERVATION_WIDTH].copy_from_slice(typed.as_slice());
        let conditioned =
            candidate_conditioned_observations(&observation, &candidate, MAX_NODES).unwrap();
        let typed = NoesisObservationV2::from_slice(
            &conditioned[3 * OBSERVATION_WIDTH..4 * OBSERVATION_WIDTH],
        )
        .unwrap();
        assert_eq!(typed.get(NoesisObservationField::CandidateProposal), 1.0);
        assert_eq!(typed.get(NoesisObservationField::GridColumn), 0.75);
        let unconditioned = NoesisObservationV2::from_slice(
            &conditioned[2 * OBSERVATION_WIDTH..3 * OBSERVATION_WIDTH],
        )
        .unwrap();
        assert_eq!(
            unconditioned.get(NoesisObservationField::CandidateProposal),
            0.0
        );
        assert_ne!(
            NoesisObservationField::GridColumn.index(),
            NoesisObservationField::CandidateProposal.index()
        );
    }

    #[test]
    fn historical_candidate_rollback_preserves_proposal_score_and_diagnostic() {
        let historical = CandidateSnapshot {
            proposal: vec![0.0, 1.0, 1.0],
            critic_score: 0.2,
            diagnostic: Some(0.25),
        };
        let current = CandidateSnapshot {
            proposal: vec![1.0, 0.0, 0.0],
            critic_score: 0.8,
            diagnostic: Some(0.75),
        };
        let (selected, keep_current) = rank_candidate(current, Some(&historical));
        assert!(!keep_current);
        assert_eq!(selected.proposal, historical.proposal);
        assert_eq!(selected.critic_score, historical.critic_score);
        assert_eq!(selected.diagnostic, historical.diagnostic);
    }

    #[test]
    fn adaptive_controller_stops_and_does_not_rank_unlabeled_memory_state() {
        let device = Device::flex();
        let model = NoesisModel::new(OBSERVATION_WIDTH, 64, MESSAGE_WIDTH, &device).unwrap();
        let memory = Example::generate(19, TaskFamily::DelayedMemory.index(), false);
        let metrics = evaluate(
            &model,
            &[memory],
            &device,
            FeedbackMode::AdaptiveLearned,
            0.5,
            0.0,
            3,
        )
        .unwrap();
        assert_eq!(metrics.mean_candidates_evaluated, 1.0);
    }

    #[test]
    fn fixed_candidate_pool_reports_all_selectors_on_the_same_candidates() {
        let device = Device::flex();
        let model = NoesisModel::new(OBSERVATION_WIDTH, 32, MESSAGE_WIDTH, &device).unwrap();
        let example = Example::generate(61, 0, false);
        let metrics = evaluate_fixed_candidate_pools(&model, &[example], &device, 91).unwrap();
        assert_eq!(metrics.examples, 1);
        assert_eq!(metrics.candidates_per_example, MAX_STEPS);
        assert_eq!(metrics.candidate_generation_forward_passes, MAX_STEPS);
        assert_eq!(metrics.candidate_evaluation_forward_passes, MAX_STEPS);
        for value in [
            metrics.pass_at_k,
            metrics.confidence_selected_success,
            metrics.random_selected_success,
            metrics.learned_critic_selected_success,
            metrics.oracle_selected_success,
            metrics.critic_selection_matches_oracle,
        ] {
            assert!((0.0..=1.0).contains(&value));
        }
        assert_eq!(metrics.pass_at_k, metrics.oracle_selected_success);
    }

    #[test]
    fn on_policy_candidate_sampling_is_reproducible_and_not_answer_conditioned() {
        let probabilities = [0.25, 0.5, 0.75];
        let first = sample_binary(&probabilities, &mut Rng::seeded(123));
        let repeat = sample_binary(&probabilities, &mut Rng::seeded(123));
        assert_eq!(first, repeat);
        assert!(first.iter().all(|value| *value == 0.0 || *value == 1.0));
    }

    #[test]
    fn episode_training_supports_bounded_truncated_bptt_windows() {
        let device = Device::flex().autodiff();
        let model = NoesisModel::new(OBSERVATION_WIDTH, 64, MESSAGE_WIDTH, &device).unwrap();
        let examples = (0..TASK_COUNT)
            .map(|index| Example::generate(73131, index, false))
            .collect::<Vec<_>>();
        let refs = examples.iter().collect::<Vec<_>>();
        for window in [1, 2, MAX_STEPS] {
            let loss = episode_loss(
                &model,
                &refs,
                &device,
                TrainingMode::ScheduledDiagnosis,
                0.5,
                17,
                window,
            )
            .unwrap();
            let scalar = loss.into_data().try_to_vec::<f32>().unwrap()[0];
            assert!(scalar.is_finite() && scalar > 0.0);
        }
    }
}
