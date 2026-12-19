//! Durable operator-controlled records for bounded native model training runs.
//!
//! This ledger does not execute trainers or certify model quality. Checkpoint
//! bytes are stored outside SQLite and addressed by their content hash.

use super::{now, sha256, Store};
use anyhow::{bail, ensure, Result};
use rusqlite::{params, OptionalExtension};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt},
    path::{Path, PathBuf},
};

pub const MAX_TRAINING_JOBS: u64 = 1024;
pub const MAX_CHECKPOINT_BYTES: usize = 64_000_000;
pub const MAX_CHECKPOINT_TOTAL_BYTES: u64 = 1_000_000_000;
pub const MAX_JOB_SPEC_BYTES: usize = 16_384;
pub const MAX_JOB_RESULT_BYTES: usize = 16_384;
pub const MAX_CUDA_VRAM_BYTES: u64 = 8 * 1024 * 1024 * 1024;
pub const MAX_JOB_REVISIONS: u32 = 1_000;
pub const MAX_TRAINER_BINARY_BYTES: usize = 512_000_000;
pub const MAX_TRAINER_REGISTRY_BYTES: u64 = 1_000_000_000;
pub const MAX_TRAINER_REGISTRY_ENTRIES: u64 = 64;
pub const NOESIS_ROLE_TRAINER_ID: &str = "jev_lab.noesis_roles";
pub const NOESIS_LEGACY_TRAINER_REVISION: &str = "0.1.4";
pub const NOESIS_PREVIOUS_ROLE_TRAINER_REVISION: &str = "0.1.5";
pub const NOESIS_ROLE_TRAINER_REVISION: &str = "0.1.6";
pub const NOESIS_ROLE_ARCHITECTURE_ID: &str = "jev.arche.modular_noesis/v2";
pub const NOESIS_ROLE_PARAMETER_COUNT: u32 = 9_912;
pub const NOESIS_PAIR_PARAMETER_COUNT: u32 = NOESIS_ROLE_PARAMETER_COUNT * 2;
pub const NOESIS_GRAPH_PATH_TRAINER_ID: &str = "jev_lab.noesis_graph_path";
pub const NOESIS_GRAPH_PATH_TRAINER_REVISION: &str = "0.1.2";
pub const NOESIS_GRAPH_PATH_SCHEMA_ID: &str = "jev.noesis.graph64-shortest-path/v1";
pub const NOESIS_GRAPH_PATH_PARAMETER_COUNT: u32 = 12_731;
pub const NOESIS_GRAPH_EXPLORER_TRAINER_ID: &str = "jev_lab.noesis_graph_explorer";
pub const NOESIS_GRAPH_EXPLORER_TRAINER_REVISION: &str = "0.1.0";
pub const NOESIS_GRAPH_EXPLORER_SCHEMA_ID: &str = "jev.noesis.graph64-path-explorer/v1";
pub const NOESIS_GRAPH_EXPLORER_PARAMETER_COUNT: u32 = 12_755;
pub const NOESIS_GRAPH_VERIFIER_TRAINER_ID: &str = "jev_lab.noesis_graph_verifier";
pub const NOESIS_GRAPH_VERIFIER_TRAINER_REVISION: &str = "0.1.0";
pub const NOESIS_GRAPH_VERIFIER_SCHEMA_ID: &str = "jev.noesis.graph64-path-verifier/v1";
pub const NOESIS_GRAPH_VERIFIER_PARAMETER_COUNT: u32 = 11_254;
pub const NOESIS_GRAPH_CRITIC_TRAINER_ID: &str = "jev_lab.noesis_graph_critic";
pub const NOESIS_GRAPH_CRITIC_TRAINER_REVISION: &str = "0.1.1";
pub const NOESIS_GRAPH_CRITIC_SCHEMA_ID: &str = "jev.noesis.graph64-shortest-path-critic/v1";
pub const NOESIS_GRAPH_CRITIC_PARAMETER_COUNT: u32 = 12_755;
pub const NOESIS_WAYPOINT_PLANNER_TRAINER_ID: &str = "jev_lab.noesis_waypoint_planner";
pub const NOESIS_WAYPOINT_PLANNER_TRAINER_REVISION: &str = "0.1.0";
pub const NOESIS_WAYPOINT_PLANNER_SCHEMA_ID: &str = "jev.noesis.grid36-waypoint-planner/v1";
pub const NOESIS_WAYPOINT_PLANNER_PARAMETER_COUNT: u32 = 16_564;
pub const NOESIS_WAYPOINT_REFLECTOR_TRAINER_ID: &str = "jev_lab.noesis_waypoint_reflector";
pub const NOESIS_WAYPOINT_REFLECTOR_TRAINER_REVISION: &str = "0.1.0";
pub const NOESIS_WAYPOINT_REFLECTOR_SCHEMA_ID: &str = "jev.noesis.grid36-waypoint-reflector/v1";
pub const NOESIS_WAYPOINT_REFLECTOR_PARAMETER_COUNT: u32 = 16_564;
pub const PRAXIS_ORCHESTRATION_TRAINER_ID: &str = "jev_lab.praxis_orchestration";
pub const PRAXIS_ORCHESTRATION_TRAINER_REVISION: &str = "0.1.4";
pub const PRAXIS_ORCHESTRATION_ARCHITECTURE_ID: &str = "jev_shared_recurrent_graph_v2";
pub const PRAXIS_ORCHESTRATION_PARAMETER_COUNT: u32 = 21_849;
pub const PRAXIS_MAZE_DISPATCH_TRAINER_ID: &str = "jev_lab.praxis_maze_dispatch";
pub const PRAXIS_MAZE_DISPATCH_TRAINER_REVISION: &str = "0.1.0";
pub const PRAXIS_MAZE_DISPATCH_PARAMETER_COUNT: u32 = 6_764;
pub const PRAXIS_GRAPH_DISPATCH_TRAINER_ID: &str = "jev_lab.praxis_graph_path_dispatch";
pub const PRAXIS_GRAPH_DISPATCH_PREVIOUS_TRAINER_REVISION: &str = "0.1.0";
pub const PRAXIS_GRAPH_DISPATCH_TRAINER_REVISION: &str = "0.1.1";
pub const PRAXIS_GRAPH_DISPATCH_PARAMETER_COUNT: u32 = 5_516;
pub const JOINT_DEVELOPER_TRAINER_ID: &str = "jev_lab.developer_agent_train";
pub const JOINT_DEVELOPER_TRAINER_REVISION: &str = "0.4.0";
pub const JOINT_DEVELOPER_ARCHITECTURE_ID: &str =
    cogfabric_jev_model::joint_developer::ARCHITECTURE_ID;
pub const JOINT_DEVELOPER_ARCHITECTURE_REVISION: &str =
    cogfabric_jev_model::joint_developer::ARCHITECTURE_REVISION;
pub const JOINT_DEVELOPER_MAX_PARAMETERS: usize =
    cogfabric_jev_model::joint_developer::MAX_DURABLE_TRAINING_PARAMETERS;
pub const SOURCE_CONTINUATION_OBJECTIVE: &str = "source-continuation/v1";
pub const SOURCE_CONTINUATION_CAPABILITY: &str = "developer.agent.pretraining";
const MIB: u64 = 1024 * 1024;

pub fn supports_praxis_graph_dispatch_revision(revision: &str) -> bool {
    matches!(
        revision,
        PRAXIS_GRAPH_DISPATCH_PREVIOUS_TRAINER_REVISION | PRAXIS_GRAPH_DISPATCH_TRAINER_REVISION
    )
}

pub fn supports_noesis_single_role_revision(revision: &str) -> bool {
    matches!(
        revision,
        NOESIS_LEGACY_TRAINER_REVISION
            | NOESIS_PREVIOUS_ROLE_TRAINER_REVISION
            | NOESIS_ROLE_TRAINER_REVISION
    )
}

pub fn supports_noesis_pair_revision(revision: &str) -> bool {
    matches!(
        revision,
        NOESIS_PREVIOUS_ROLE_TRAINER_REVISION | NOESIS_ROLE_TRAINER_REVISION
    )
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TrainingJobSpec {
    pub format_version: u16,
    pub capability: String,
    pub role: String,
    pub architecture_id: String,
    pub architecture_revision: String,
    pub trainer_id: String,
    pub trainer_revision: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trainer_config: Option<TrainingJobConfig>,
    pub dataset_sha256: String,
    pub train_split_sha256: String,
    pub validation_split_sha256: String,
    pub test_split_sha256: String,
    pub source: String,
    pub license: String,
    pub seed: u64,
    pub max_epochs: u32,
    pub max_updates: u32,
    pub max_trainable_parameters: u32,
    pub max_wall_seconds: u32,
    pub max_cuda_vram_bytes: u64,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum TrainingJobConfig {
    NoesisRoles {
        train_instances: u32,
        validation_instances: u32,
        test_instances: u32,
        learning_rate_micros: u32,
    },
    NoesisSolverCriticPair {
        train_instances: u32,
        validation_instances: u32,
        test_instances: u32,
        learning_rate_micros: u32,
        pair_run_sha256: String,
        teacher_model_sha256: String,
    },
    NoesisGraphPath {
        train_graphs: u32,
        validation_graphs: u32,
        test_graphs: u32,
        learning_rate_micros: u32,
        task_schema_id: String,
    },
    NoesisGraphCritic {
        train_graphs: u32,
        validation_graphs: u32,
        test_graphs: u32,
        learning_rate_micros: u32,
        task_schema_id: String,
    },
    NoesisWaypointPlan {
        train_mazes: u32,
        validation_mazes: u32,
        test_mazes: u32,
        learning_rate_micros: u32,
        task_schema_id: String,
    },
    NoesisWaypointReflect {
        train_mazes: u32,
        validation_mazes: u32,
        test_mazes: u32,
        learning_rate_micros: u32,
        task_schema_id: String,
    },
    PraxisOrchestration {
        train_episodes: u32,
        validation_episodes: u32,
        test_episodes: u32,
        learning_rate_micros: u32,
    },
    PraxisMazeDispatch {
        train_examples: u32,
        validation_examples: u32,
        test_examples: u32,
        learning_rate_micros: u32,
    },
    PraxisGraphDispatch {
        train_examples: u32,
        validation_examples: u32,
        test_examples: u32,
        learning_rate_micros: u32,
    },
    JointDeveloperEpisodes {
        train_episodes: u32,
        validation_episodes: u32,
        test_episodes: u32,
        learning_rate_micros: u32,
        max_episode_context_bytes: u32,
        max_episode_target_bytes: u32,
        gradient_accumulation: u8,
        micro_batch_size: u8,
        dimensions: cogfabric_jev_model::joint_developer::JointDeveloperDimensions,
        /// Execution details are immutable and included in checkpoint identity.
        /// Missing legacy values deserialize to the original CPU/F32 profile.
        #[serde(default, skip_serializing_if = "is_legacy_cpu_f32_execution")]
        execution: JointDeveloperExecutionSettings,
        /// Exact retained candidates whose model weights initialize this run.
        /// Empty preserves the existing from-scratch training behavior.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        parent_candidates: Vec<super::native_candidates::NativeModelParentPin>,
        /// Optional completed source-pretraining job whose artifact initializes this run.
        /// Mutually exclusive with `parent_candidates`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pretraining_parent: Option<PretrainingJobPin>,
    },
    SourceContinuation {
        train_examples: u32,
        validation_examples: u32,
        test_examples: u32,
        learning_rate_micros: u32,
        dimensions: cogfabric_jev_model::joint_developer::JointDeveloperDimensions,
        /// Execution details are immutable and included in checkpoint identity.
        /// Missing legacy values deserialize to the original CPU/F32 profile.
        #[serde(default, skip_serializing_if = "is_legacy_cpu_f32_execution")]
        execution: JointDeveloperExecutionSettings,
    },
}

/// Exact completed source-continuation pretraining job pin for warm-start
/// initialization of downstream `JointDeveloperEpisodes` training.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PretrainingJobPin {
    pub job_id: String,
    pub artifact_sha256: String,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum JointDeveloperDevice {
    #[default]
    Cpu,
    Cuda,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum JointDeveloperPrecision {
    #[default]
    F32,
    F16Mixed,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct JointDeveloperExecutionSettings {
    #[serde(default)]
    pub device: JointDeveloperDevice,
    #[serde(default)]
    pub precision: JointDeveloperPrecision,
    #[serde(default)]
    pub activation_checkpointing: bool,
    #[serde(default)]
    pub gpu_index: u32,
    #[serde(default = "default_max_vram_mib")]
    pub max_vram_mib: u64,
    #[serde(default = "default_startup_reserve_mib")]
    pub startup_reserve_mib: u64,
    #[serde(default = "default_monitor_interval_seconds")]
    pub monitor_interval_seconds: u32,
    /// Fixed or initial loss scale represented in thousandths to keep job specs Eq and exact.
    #[serde(default = "default_loss_scale_millis")]
    pub loss_scale_millis: u32,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub dynamic_loss_scale: bool,
    #[serde(
        default = "default_min_loss_scale_millis",
        skip_serializing_if = "is_default_min_loss_scale_millis"
    )]
    pub min_loss_scale_millis: u32,
    #[serde(
        default = "default_max_loss_scale_millis",
        skip_serializing_if = "is_default_max_loss_scale_millis"
    )]
    pub max_loss_scale_millis: u32,
    #[serde(
        default = "default_loss_scale_growth_interval",
        skip_serializing_if = "is_default_loss_scale_growth_interval"
    )]
    pub loss_scale_growth_interval: u32,
}

fn default_startup_reserve_mib() -> u64 {
    2048
}

fn default_max_vram_mib() -> u64 {
    8192
}

fn default_monitor_interval_seconds() -> u32 {
    1
}

fn default_loss_scale_millis() -> u32 {
    // Matches the prior trainer CLI default so old job checkpoints recover exactly.
    128_000
}

fn default_min_loss_scale_millis() -> u32 {
    1_000
}

fn is_default_min_loss_scale_millis(value: &u32) -> bool {
    *value == default_min_loss_scale_millis()
}

fn default_max_loss_scale_millis() -> u32 {
    65_536_000
}

fn is_default_max_loss_scale_millis(value: &u32) -> bool {
    *value == default_max_loss_scale_millis()
}

fn default_loss_scale_growth_interval() -> u32 {
    100
}

fn is_default_loss_scale_growth_interval(value: &u32) -> bool {
    *value == default_loss_scale_growth_interval()
}

impl Default for JointDeveloperExecutionSettings {
    fn default() -> Self {
        Self {
            device: JointDeveloperDevice::Cpu,
            precision: JointDeveloperPrecision::F32,
            activation_checkpointing: false,
            gpu_index: 0,
            max_vram_mib: default_max_vram_mib(),
            startup_reserve_mib: default_startup_reserve_mib(),
            monitor_interval_seconds: default_monitor_interval_seconds(),
            loss_scale_millis: default_loss_scale_millis(),
            dynamic_loss_scale: false,
            min_loss_scale_millis: default_min_loss_scale_millis(),
            max_loss_scale_millis: default_max_loss_scale_millis(),
            loss_scale_growth_interval: default_loss_scale_growth_interval(),
        }
    }
}

fn is_legacy_cpu_f32_execution(settings: &JointDeveloperExecutionSettings) -> bool {
    settings == &JointDeveloperExecutionSettings::default()
}

impl JointDeveloperExecutionSettings {
    pub fn validate(&self, max_cuda_vram_bytes: u64) -> Result<()> {
        ensure!(
            self.gpu_index <= 15
                && (1..=8192).contains(&self.max_vram_mib)
                && (1..=60).contains(&self.monitor_interval_seconds)
                && (1_000..=65_536_000).contains(&self.loss_scale_millis)
                && (1_000..=self.loss_scale_millis).contains(&self.min_loss_scale_millis)
                && (self.loss_scale_millis..=65_536_000).contains(&self.max_loss_scale_millis)
                && (1..=10_000).contains(&self.loss_scale_growth_interval),
            "Joint developer execution settings exceed supported bounds"
        );
        if self.dynamic_loss_scale {
            ensure!(
                self.device == JointDeveloperDevice::Cuda
                    && self.precision == JointDeveloperPrecision::F16Mixed,
                "Dynamic loss scaling requires CUDA execution with F16 mixed precision"
            );
        }
        match self.device {
            JointDeveloperDevice::Cpu => ensure!(
                max_cuda_vram_bytes == 0
                    && self.precision == JointDeveloperPrecision::F32
                    && self.gpu_index == 0,
                "CPU joint developer jobs require zero CUDA memory, F32 precision, and GPU index zero"
            ),
            JointDeveloperDevice::Cuda => {
                ensure!(
                    max_cuda_vram_bytes > 0
                        && max_cuda_vram_bytes <= MAX_CUDA_VRAM_BYTES
                        && max_cuda_vram_bytes.is_multiple_of(MIB),
                    "CUDA joint developer jobs require an exact MiB ceiling within the durable worker limit"
                );
                let ceiling_mib = max_cuda_vram_bytes / MIB;
                ensure!(
                    ceiling_mib == self.max_vram_mib
                        && self.max_vram_mib <= MAX_CUDA_VRAM_BYTES / MIB
                        && self.startup_reserve_mib > 0
                        && self.startup_reserve_mib < ceiling_mib,
                    "CUDA startup reserve must be positive and below the VRAM ceiling"
                );
            }
        }
        Ok(())
    }

    pub fn max_vram_mib(max_cuda_vram_bytes: u64) -> u64 {
        max_cuda_vram_bytes / MIB
    }

    pub fn loss_scale(&self) -> f32 {
        self.loss_scale_millis as f32 / 1000.0
    }

    pub fn min_loss_scale(&self) -> f32 {
        self.min_loss_scale_millis as f32 / 1000.0
    }

    pub fn max_loss_scale(&self) -> f32 {
        self.max_loss_scale_millis as f32 / 1000.0
    }
}

impl TrainingJobSpec {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            matches!(self.format_version, 1 | 2),
            "Unsupported training job format"
        );
        for (name, value, max) in [
            ("capability", self.capability.as_str(), 96),
            ("role", self.role.as_str(), 32),
            ("architecture id", self.architecture_id.as_str(), 96),
            (
                "architecture revision",
                self.architecture_revision.as_str(),
                64,
            ),
            ("trainer id", self.trainer_id.as_str(), 96),
            ("trainer revision", self.trainer_revision.as_str(), 64),
        ] {
            ensure!(
                !value.trim().is_empty() && value.len() <= max,
                "Invalid training {name}"
            );
            ensure!(
                value
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || b"._-+/".contains(&byte)),
                "Invalid characters in training {name}"
            );
        }
        for hash in [
            &self.dataset_sha256,
            &self.train_split_sha256,
            &self.validation_split_sha256,
            &self.test_split_sha256,
        ] {
            ensure!(
                is_sha256(hash),
                "Training dataset identities must be lowercase SHA-256 values"
            );
        }
        ensure!(
            self.train_split_sha256 != self.validation_split_sha256
                && self.train_split_sha256 != self.test_split_sha256
                && self.validation_split_sha256 != self.test_split_sha256,
            "Training splits must have distinct identities"
        );
        crate::security::validate_provenance(&self.source, &self.license)?;
        ensure!(
            matches!(
                self.role.as_str(),
                "praxis"
                    | "planner"
                    | "solver"
                    | "explorer"
                    | "critic"
                    | "verifier"
                    | "reflector"
                    | "solver_critic_pair"
                    | "expert"
                    | "pretraining"
            ),
            "Unsupported native training role"
        );
        ensure!(
            (1..=1000).contains(&self.max_epochs)
                && (1..=20_000).contains(&self.max_updates)
                && (1..=10_000_000).contains(&self.max_trainable_parameters)
                && (1..=86_400).contains(&self.max_wall_seconds)
                && self.max_cuda_vram_bytes <= MAX_CUDA_VRAM_BYTES,
            "Training resource budget exceeds supported bounds"
        );
        match (self.format_version, self.trainer_config.as_ref()) {
            (1, None) => {}
            (
                2,
                Some(TrainingJobConfig::NoesisRoles {
                    train_instances,
                    validation_instances,
                    test_instances,
                    learning_rate_micros,
                }),
            ) => {
                ensure!(
                    self.trainer_id == NOESIS_ROLE_TRAINER_ID
                        && supports_noesis_single_role_revision(&self.trainer_revision)
                        && self.architecture_id == NOESIS_ROLE_ARCHITECTURE_ID
                        && self.architecture_revision == "2"
                        && matches!(
                            self.role.as_str(),
                            "solver" | "critic" | "explorer" | "planner" | "reflector"
                        ),
                    "Durable Noesis jobs require one of the five supported roles"
                );
                ensure!(
                    *train_instances >= 8
                        && *train_instances <= 10_000
                        && (4..=10_000).contains(validation_instances)
                        && (4..=10_000).contains(test_instances)
                        && (1..=20_000).contains(learning_rate_micros),
                    "Noesis training configuration exceeds supported bounds"
                );
                ensure!(
                    self.max_cuda_vram_bytes == 0
                        && self.max_trainable_parameters >= NOESIS_ROLE_PARAMETER_COUNT,
                    "This Noesis trainer requires CPU mode and sufficient parameter capacity"
                );
                let updates = self
                    .max_epochs
                    .checked_mul(*train_instances)
                    .and_then(|updates| {
                        updates.checked_mul(if self.role == "solver" { 1 } else { 2 })
                    })
                    .ok_or_else(|| anyhow::anyhow!("Noesis optimizer update estimate overflow"))?;
                ensure!(
                    updates <= self.max_updates,
                    "Noesis training configuration exceeds the pinned update budget"
                );
            }
            (
                2,
                Some(TrainingJobConfig::NoesisSolverCriticPair {
                    train_instances,
                    validation_instances,
                    test_instances,
                    learning_rate_micros,
                    pair_run_sha256,
                    teacher_model_sha256,
                }),
            ) => {
                ensure!(
                    self.trainer_id == NOESIS_ROLE_TRAINER_ID
                        && supports_noesis_pair_revision(&self.trainer_revision)
                        && self.architecture_id == NOESIS_ROLE_ARCHITECTURE_ID
                        && self.architecture_revision == "2"
                        && self.role == "solver_critic_pair"
                        && is_sha256(pair_run_sha256)
                        && is_sha256(teacher_model_sha256),
                    "Durable Noesis pair jobs require the reviewed Solver→Critic contract"
                );
                ensure!(
                    *train_instances >= 8
                        && *train_instances <= 10_000
                        && (4..=10_000).contains(validation_instances)
                        && (4..=10_000).contains(test_instances)
                        && (1..=20_000).contains(learning_rate_micros),
                    "Noesis pair training configuration exceeds supported bounds"
                );
                ensure!(
                    self.max_cuda_vram_bytes == 0
                        && self.max_trainable_parameters >= NOESIS_PAIR_PARAMETER_COUNT,
                    "This Noesis pair trainer requires CPU mode and combined parameter capacity"
                );
                let updates = self
                    .max_epochs
                    .checked_mul(*train_instances)
                    .and_then(|updates| updates.checked_mul(3))
                    .ok_or_else(|| anyhow::anyhow!("Noesis pair update estimate overflow"))?;
                ensure!(
                    updates <= 20_000 && updates <= self.max_updates,
                    "Noesis pair training exceeds the pinned 3x update budget"
                );
            }
            (
                2,
                Some(TrainingJobConfig::NoesisGraphPath {
                    train_graphs,
                    validation_graphs,
                    test_graphs,
                    learning_rate_micros,
                    task_schema_id,
                }),
            ) => {
                let (trainer_id, trainer_revision, role, capability, schema_id, parameters) =
                    if self.role == "solver" {
                        (
                            NOESIS_GRAPH_PATH_TRAINER_ID,
                            NOESIS_GRAPH_PATH_TRAINER_REVISION,
                            "solver",
                            "path.solve",
                            NOESIS_GRAPH_PATH_SCHEMA_ID,
                            NOESIS_GRAPH_PATH_PARAMETER_COUNT,
                        )
                    } else if self.role == "explorer" {
                        (
                            NOESIS_GRAPH_EXPLORER_TRAINER_ID,
                            NOESIS_GRAPH_EXPLORER_TRAINER_REVISION,
                            "explorer",
                            "path.explore",
                            NOESIS_GRAPH_EXPLORER_SCHEMA_ID,
                            NOESIS_GRAPH_EXPLORER_PARAMETER_COUNT,
                        )
                    } else {
                        (
                            NOESIS_GRAPH_VERIFIER_TRAINER_ID,
                            NOESIS_GRAPH_VERIFIER_TRAINER_REVISION,
                            "verifier",
                            "path.assess",
                            NOESIS_GRAPH_VERIFIER_SCHEMA_ID,
                            NOESIS_GRAPH_VERIFIER_PARAMETER_COUNT,
                        )
                    };
                ensure!(
                    self.trainer_id == trainer_id
                        && self.trainer_revision == trainer_revision
                        && self.architecture_id == NOESIS_ROLE_ARCHITECTURE_ID
                        && self.architecture_revision == "2"
                        && self.role == role
                        && self.capability == capability
                        && task_schema_id == schema_id,
                    "Durable graph-path jobs require a reviewed native Solver, Explorer, or Verifier contract"
                );
                ensure!(
                    (8..=2_000).contains(train_graphs)
                        && (4..=2_000).contains(validation_graphs)
                        && (4..=2_000).contains(test_graphs)
                        && (1..=20_000).contains(learning_rate_micros)
                        && (1..=1_000).contains(&self.max_epochs)
                        && self
                            .max_epochs
                            .checked_mul(*train_graphs)
                            .is_some_and(|updates| {
                                updates <= 20_000 && updates <= self.max_updates
                            }),
                    "Graph-path training configuration exceeds supported bounds"
                );
                ensure!(
                    self.max_cuda_vram_bytes == 0 && self.max_trainable_parameters >= parameters,
                    "Graph-path trainer requires CPU mode and sufficient parameter capacity"
                );
            }
            (
                2,
                Some(TrainingJobConfig::NoesisGraphCritic {
                    train_graphs,
                    validation_graphs,
                    test_graphs,
                    learning_rate_micros,
                    task_schema_id,
                }),
            ) => {
                ensure!(
                    self.trainer_id == NOESIS_GRAPH_CRITIC_TRAINER_ID
                        && self.trainer_revision == NOESIS_GRAPH_CRITIC_TRAINER_REVISION
                        && self.architecture_id == NOESIS_ROLE_ARCHITECTURE_ID
                        && self.architecture_revision == "2"
                        && self.role == "critic"
                        && self.capability == "path.critic"
                        && task_schema_id == NOESIS_GRAPH_CRITIC_SCHEMA_ID,
                    "Durable graph Critic jobs require the reviewed native Critic contract"
                );
                ensure!(
                    (8..=1_000).contains(train_graphs)
                        && (4..=1_000).contains(validation_graphs)
                        && (4..=1_000).contains(test_graphs)
                        && (1..=20_000).contains(learning_rate_micros)
                        && (1..=1_000).contains(&self.max_epochs)
                        && self
                            .max_epochs
                            .checked_mul(*train_graphs)
                            .and_then(|updates| updates.checked_mul(4))
                            .is_some_and(|updates| {
                                updates <= 20_000 && updates <= self.max_updates
                            }),
                    "Graph Critic training configuration exceeds supported bounds"
                );
                ensure!(
                    self.max_cuda_vram_bytes == 0
                        && self.max_trainable_parameters >= NOESIS_GRAPH_CRITIC_PARAMETER_COUNT,
                    "Graph Critic trainer requires CPU mode and sufficient parameter capacity"
                );
            }
            (
                2,
                Some(TrainingJobConfig::NoesisWaypointPlan {
                    train_mazes,
                    validation_mazes,
                    test_mazes,
                    learning_rate_micros,
                    task_schema_id,
                }),
            ) => {
                ensure!(
                    self.trainer_id == NOESIS_WAYPOINT_PLANNER_TRAINER_ID
                        && self.trainer_revision == NOESIS_WAYPOINT_PLANNER_TRAINER_REVISION
                        && self.architecture_id == NOESIS_ROLE_ARCHITECTURE_ID
                        && self.architecture_revision == "2"
                        && self.role == "planner"
                        && self.capability == "waypoint.plan"
                        && task_schema_id == NOESIS_WAYPOINT_PLANNER_SCHEMA_ID,
                    "Durable waypoint Planner jobs require the reviewed native Planner contract"
                );
                ensure!(
                    (16..=512).contains(train_mazes)
                        && (8..=512).contains(validation_mazes)
                        && (8..=512).contains(test_mazes)
                        && (1..=50_000).contains(learning_rate_micros)
                        && (1..=1_000).contains(&self.max_epochs)
                        && self
                            .max_epochs
                            .checked_mul(*train_mazes)
                            .is_some_and(|updates| {
                                updates <= 20_000 && updates <= self.max_updates
                            }),
                    "Waypoint Planner training configuration exceeds supported bounds"
                );
                ensure!(
                    self.max_cuda_vram_bytes == 0
                        && self.max_trainable_parameters >= NOESIS_WAYPOINT_PLANNER_PARAMETER_COUNT,
                    "Waypoint Planner trainer requires CPU mode and sufficient parameter capacity"
                );
            }
            (
                2,
                Some(TrainingJobConfig::NoesisWaypointReflect {
                    train_mazes,
                    validation_mazes,
                    test_mazes,
                    learning_rate_micros,
                    task_schema_id,
                }),
            ) => {
                ensure!(
                    self.trainer_id == NOESIS_WAYPOINT_REFLECTOR_TRAINER_ID
                        && self.trainer_revision == NOESIS_WAYPOINT_REFLECTOR_TRAINER_REVISION
                        && self.architecture_id == NOESIS_ROLE_ARCHITECTURE_ID
                        && self.architecture_revision == "2"
                        && self.role == "reflector"
                        && self.capability == "waypoint.reflect"
                        && task_schema_id == NOESIS_WAYPOINT_REFLECTOR_SCHEMA_ID,
                    "Durable waypoint Reflector jobs require the reviewed native Reflector contract"
                );
                ensure!(
                    (16..=512).contains(train_mazes)
                        && (8..=512).contains(validation_mazes)
                        && (8..=512).contains(test_mazes)
                        && (1..=50_000).contains(learning_rate_micros)
                        && (1..=1_000).contains(&self.max_epochs)
                        && self.max_epochs.checked_mul(*train_mazes)
                            .and_then(|updates| updates.checked_mul(4))
                            .is_some_and(|updates| updates <= 20_000 && updates <= self.max_updates),
                    "Waypoint Reflector training configuration exceeds supported bounds"
                );
                ensure!(
                    self.max_cuda_vram_bytes == 0
                        && self.max_trainable_parameters >= NOESIS_WAYPOINT_REFLECTOR_PARAMETER_COUNT,
                    "Waypoint Reflector trainer requires CPU mode and sufficient parameter capacity"
                );
            }
            (
                2,
                Some(TrainingJobConfig::PraxisOrchestration {
                    train_episodes,
                    validation_episodes,
                    test_episodes,
                    learning_rate_micros,
                }),
            ) => {
                ensure!(
                    self.trainer_id == PRAXIS_ORCHESTRATION_TRAINER_ID
                        && self.trainer_revision == PRAXIS_ORCHESTRATION_TRAINER_REVISION
                        && self.architecture_id == PRAXIS_ORCHESTRATION_ARCHITECTURE_ID
                        && self.architecture_revision == "2"
                        && self.role == "praxis",
                    "Durable Praxis jobs require the reviewed orchestration trainer contract"
                );
                ensure!(
                    (16..=4096).contains(train_episodes)
                        && *validation_episodes == (*train_episodes).min(256) / 2
                        && *test_episodes == (*train_episodes).min(256) - *validation_episodes
                        && (10..=50_000).contains(learning_rate_micros)
                        && (1..=100).contains(&self.max_epochs)
                        && self
                            .max_epochs
                            .checked_mul(*train_episodes)
                            .is_some_and(|updates| {
                                updates <= 20_000 && updates <= self.max_updates
                            }),
                    "Praxis orchestration configuration exceeds supported bounds"
                );
                ensure!(
                    self.max_cuda_vram_bytes == 0
                        && self.max_trainable_parameters >= PRAXIS_ORCHESTRATION_PARAMETER_COUNT,
                    "This Praxis trainer requires CPU mode and sufficient parameter capacity"
                );
            }
            (
                2,
                Some(TrainingJobConfig::PraxisMazeDispatch {
                    train_examples,
                    validation_examples,
                    test_examples,
                    learning_rate_micros,
                }),
            ) => {
                ensure!(
                    self.trainer_id == PRAXIS_MAZE_DISPATCH_TRAINER_ID
                        && self.trainer_revision == PRAXIS_MAZE_DISPATCH_TRAINER_REVISION
                        && self.architecture_id == PRAXIS_ORCHESTRATION_ARCHITECTURE_ID
                        && self.architecture_revision == "2"
                        && self.role == "praxis"
                        && self.capability == "maze.executor.dispatch.v1",
                    "Durable Praxis maze-dispatch jobs require the reviewed task contract"
                );
                ensure!(
                    (8..=10_000).contains(train_examples)
                        && (4..=10_000).contains(validation_examples)
                        && (4..=10_000).contains(test_examples)
                        && (10..=50_000).contains(learning_rate_micros)
                        && (1..=100).contains(&self.max_epochs)
                        && self
                            .max_epochs
                            .checked_mul(*train_examples)
                            .is_some_and(|updates| {
                                updates <= 20_000 && updates <= self.max_updates
                            }),
                    "Praxis maze-dispatch configuration exceeds supported bounds"
                );
                ensure!(
                    self.max_cuda_vram_bytes == 0
                        && self.max_trainable_parameters >= PRAXIS_MAZE_DISPATCH_PARAMETER_COUNT,
                    "This Praxis task trainer requires CPU mode and sufficient parameter capacity"
                );
            }
            (
                2,
                Some(TrainingJobConfig::PraxisGraphDispatch {
                    train_examples,
                    validation_examples,
                    test_examples,
                    learning_rate_micros,
                }),
            ) => {
                ensure!(
                    self.trainer_id == PRAXIS_GRAPH_DISPATCH_TRAINER_ID
                        && supports_praxis_graph_dispatch_revision(&self.trainer_revision)
                        && self.architecture_id == PRAXIS_ORCHESTRATION_ARCHITECTURE_ID
                        && self.architecture_revision == "2"
                        && self.role == "praxis"
                        && self.capability == "path.executor.dispatch.v1",
                    "Durable Praxis graph-dispatch jobs require the reviewed task contract"
                );
                ensure!(
                    (8..=10_000).contains(train_examples)
                        && (4..=10_000).contains(validation_examples)
                        && (4..=10_000).contains(test_examples)
                        && (10..=50_000).contains(learning_rate_micros)
                        && (1..=100).contains(&self.max_epochs)
                        && self
                            .max_epochs
                            .checked_mul(*train_examples)
                            .is_some_and(|updates| {
                                updates <= 20_000 && updates == self.max_updates
                            }),
                    "Praxis graph-dispatch configuration exceeds supported bounds"
                );
                ensure!(
                    self.max_cuda_vram_bytes == 0
                        && self.max_trainable_parameters == PRAXIS_GRAPH_DISPATCH_PARAMETER_COUNT,
                    "Praxis graph-dispatch trainer requires its exact CPU model profile"
                );
            }
            (
                2,
                Some(TrainingJobConfig::JointDeveloperEpisodes {
                    train_episodes,
                    validation_episodes,
                    test_episodes,
                    learning_rate_micros,
                    max_episode_context_bytes,
                    max_episode_target_bytes,
                    gradient_accumulation,
                    micro_batch_size,
                    dimensions,
                    execution,
                    parent_candidates,
                    pretraining_parent,
                }),
            ) => {
                ensure!(
                    self.trainer_id == JOINT_DEVELOPER_TRAINER_ID
                        && self.trainer_revision == JOINT_DEVELOPER_TRAINER_REVISION
                        && self.architecture_id == JOINT_DEVELOPER_ARCHITECTURE_ID
                        && self.architecture_revision == JOINT_DEVELOPER_ARCHITECTURE_REVISION
                        && self.capability == "developer.agent"
                        && self.role == "expert",
                    "Durable developer-agent jobs require the reviewed joint episode trainer contract"
                );
                ensure!(
                    (1..=10_000).contains(train_episodes)
                        && (1..=10_000).contains(validation_episodes)
                        && (1..=10_000).contains(test_episodes)
                        && (1..=50_000).contains(learning_rate_micros)
                        && (1..=16 * 1024 * 1024).contains(max_episode_context_bytes)
                        && (1..=4 * 1024 * 1024).contains(max_episode_target_bytes)
                        && (1..=64).contains(gradient_accumulation)
                        && (1..=16).contains(micro_batch_size)
                        && (1..=20_000).contains(&self.max_updates)
                        && self.max_epochs == 1,
                    "Joint developer episode counts or training limits exceed supported bounds"
                );
                execution.validate(self.max_cuda_vram_bytes)?;
                cogfabric_jev_model::joint_developer::JointDeveloperConfig::from(
                    dimensions.clone(),
                )
                .validate()?;
                let expected_parameters = joint_developer_parameter_count(dimensions)?;
                ensure!(
                    expected_parameters <= JOINT_DEVELOPER_MAX_PARAMETERS as u64
                        && expected_parameters <= u64::from(u32::MAX)
                        && self.max_trainable_parameters == expected_parameters as u32,
                    "Joint developer parameter capacity must equal the pinned dimensions and remain within the durable checkpoint limit"
                );
                ensure!(
                    parent_candidates.len() <= 1,
                    "Joint developer training currently supports one exact parent candidate"
                );
                let mut parent_ids = std::collections::BTreeSet::new();
                for parent in parent_candidates {
                    ensure!(
                        uuid::Uuid::parse_str(&parent.id)
                            .is_ok_and(|parsed| parsed.to_string() == parent.id)
                            && (1..=1_000_000).contains(&parent.version)
                            && is_sha256(&parent.artifact_sha256)
                            && parent_ids.insert(parent.id.as_str()),
                        "Invalid or duplicate joint developer parent candidate pin"
                    );
                }
                if let Some(pin) = pretraining_parent {
                    ensure!(
                        parent_candidates.is_empty(),
                        "Joint developer training cannot pin both parent_candidates and pretraining_parent"
                    );
                    ensure!(
                        uuid::Uuid::parse_str(&pin.job_id)
                            .is_ok_and(|parsed| parsed.to_string() == pin.job_id)
                            && is_sha256(&pin.artifact_sha256),
                        "Invalid joint developer pretraining parent job pin"
                    );
                }
            }
            (
                2,
                Some(TrainingJobConfig::SourceContinuation {
                    train_examples,
                    validation_examples,
                    test_examples,
                    learning_rate_micros,
                    dimensions,
                    execution,
                }),
            ) => {
                ensure!(
                    self.trainer_id == JOINT_DEVELOPER_TRAINER_ID
                        && self.trainer_revision == JOINT_DEVELOPER_TRAINER_REVISION
                        && self.architecture_id == JOINT_DEVELOPER_ARCHITECTURE_ID
                        && self.architecture_revision == JOINT_DEVELOPER_ARCHITECTURE_REVISION
                        && self.capability == SOURCE_CONTINUATION_CAPABILITY
                        && self.role == "pretraining",
                    "Source continuation requires the reviewed non-executable pretraining profile"
                );
                ensure!(
                    (1..=100_000).contains(train_examples)
                        && (1..=100_000).contains(validation_examples)
                        && (1..=100_000).contains(test_examples)
                        && (1..=50_000).contains(learning_rate_micros)
                        && (1..=20_000).contains(&self.max_updates)
                        && self.max_epochs == 1,
                    "Source continuation example counts or training limits exceed supported bounds"
                );
                execution.validate(self.max_cuda_vram_bytes)?;
                cogfabric_jev_model::joint_developer::JointDeveloperConfig::from(
                    dimensions.clone(),
                )
                .validate()?;
                let expected_parameters = joint_developer_parameter_count(dimensions)?;
                ensure!(
                    expected_parameters <= JOINT_DEVELOPER_MAX_PARAMETERS as u64
                        && expected_parameters <= u64::from(u32::MAX)
                        && self.max_trainable_parameters == expected_parameters as u32,
                    "Source continuation parameter capacity must match the pinned model dimensions"
                );
            }
            _ => bail!("Training job format and trainer configuration do not match"),
        }
        let encoded = serde_json::to_vec(self)?;
        ensure!(
            encoded.len() <= MAX_JOB_SPEC_BYTES,
            "Training specification exceeds storage bound"
        );
        Ok(())
    }
}

pub fn joint_developer_parameter_count(
    dimensions: &cogfabric_jev_model::joint_developer::JointDeveloperDimensions,
) -> Result<u64> {
    use cogfabric_jev_model::joint_developer::JointDeveloperDimensions as D;

    fn linear(input: usize, output: usize) -> Result<u64> {
        u64::try_from(input)?
            .checked_mul(u64::try_from(output)?)
            .and_then(|weights| weights.checked_add(output as u64))
            .ok_or_else(|| anyhow::anyhow!("Joint developer parameter count overflow"))
    }

    fn sum(values: impl IntoIterator<Item = Result<u64>>) -> Result<u64> {
        values.into_iter().try_fold(0_u64, |total, value| {
            total
                .checked_add(value?)
                .ok_or_else(|| anyhow::anyhow!("Joint developer parameter count overflow"))
        })
    }

    fn arche(observation: usize, hidden: usize, message: usize) -> Result<u64> {
        let transition_input = hidden
            .checked_mul(2)
            .and_then(|value| value.checked_add(message))
            .ok_or_else(|| anyhow::anyhow!("Joint developer parameter count overflow"))?;
        sum([
            linear(observation, hidden),
            linear(
                transition_input,
                hidden
                    .checked_mul(2)
                    .ok_or_else(|| anyhow::anyhow!("Joint developer parameter count overflow"))?,
            ),
            linear(hidden, message),
        ])
    }

    fn times(value: usize, factor: usize) -> Result<usize> {
        value
            .checked_mul(factor)
            .ok_or_else(|| anyhow::anyhow!("Joint developer parameter count overflow"))
    }

    let D {
        encoder_width,
        encoder_embedding_width,
        encoder_hidden_width,
        encoder_window: _,
        praxis_hidden_width,
        praxis_message_width,
        praxis_actions,
        noesis_candidate_width,
        noesis_hidden_width,
        noesis_message_width,
        noesis_candidates,
        decoder_conditioning_width,
        decoder_hidden_width,
        decoder_embedding_width,
    } = dimensions;

    // Ordered byte embedding + bidirectional-free LSTM + projection.
    let encoder = sum([
        Ok(u64::try_from(times(258, *encoder_embedding_width)?)?),
        Ok(u64::try_from(times(
            times(
                encoder_embedding_width
                    .checked_add(*encoder_hidden_width)
                    .and_then(|value| value.checked_add(2))
                    .ok_or_else(|| anyhow::anyhow!("Joint developer parameter count overflow"))?,
                *encoder_hidden_width,
            )?,
            4,
        )?)?),
        linear(*encoder_hidden_width, *encoder_width),
    ])?;

    let praxis = sum([
        arche(*encoder_width, *praxis_hidden_width, *praxis_message_width),
        linear(*praxis_hidden_width, *praxis_actions),
        linear(*praxis_hidden_width, 1),
    ])?;

    let noesis_hidden = *noesis_hidden_width;
    let noesis = sum([
        arche(*encoder_width, noesis_hidden, *noesis_message_width),
        linear(noesis_hidden, noesis_hidden),
        linear(noesis_hidden, noesis_hidden),
        linear(times(noesis_hidden, 2)?, noesis_hidden),
        linear(noesis_hidden, *noesis_candidates),
        linear(*noesis_candidates, noesis_hidden),
        linear(*noesis_candidate_width, noesis_hidden),
        linear(times(noesis_hidden, 4)?, noesis_hidden),
        linear(noesis_hidden, 1),
        linear(times(noesis_hidden, 2)?, 5),
        linear(times(noesis_hidden, 2)?, noesis_hidden),
        linear(noesis_hidden, 1),
    ])?;

    let decoder_vocabulary = 258usize;
    let decoder = sum([
        linear(decoder_vocabulary, *decoder_embedding_width),
        linear(
            decoder_embedding_width
                .checked_add(*decoder_hidden_width)
                .and_then(|value| value.checked_add(*decoder_conditioning_width))
                .ok_or_else(|| anyhow::anyhow!("Joint developer parameter count overflow"))?,
            *decoder_hidden_width,
        ),
        linear(*decoder_hidden_width, decoder_vocabulary - 1),
    ])?;

    let joint_width = encoder_width
        .checked_add(*praxis_hidden_width)
        .and_then(|value| value.checked_add(*noesis_hidden_width))
        .ok_or_else(|| anyhow::anyhow!("Joint developer parameter count overflow"))?;
    let adapters = sum([
        linear(*encoder_width, *praxis_message_width),
        linear(*noesis_message_width, *praxis_message_width),
        linear(*praxis_hidden_width, *noesis_message_width),
        linear(joint_width, *decoder_conditioning_width),
        linear(joint_width, 1),
        linear(joint_width, 3),
    ])?;

    encoder
        .checked_add(praxis)
        .and_then(|value| value.checked_add(noesis))
        .and_then(|value| value.checked_add(decoder))
        .and_then(|value| value.checked_add(adapters))
        .ok_or_else(|| anyhow::anyhow!("Joint developer parameter count overflow"))
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TrainingJobState {
    Queued,
    Running,
    Checkpointed,
    Interrupted,
    Completed,
    Failed,
    Cancelled,
}

impl TrainingJobState {
    fn as_str(&self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Running => "running",
            Self::Checkpointed => "checkpointed",
            Self::Interrupted => "interrupted",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        }
    }

    fn parse(value: &str) -> Result<Self> {
        match value {
            "queued" => Ok(Self::Queued),
            "running" => Ok(Self::Running),
            "checkpointed" => Ok(Self::Checkpointed),
            "interrupted" => Ok(Self::Interrupted),
            "completed" => Ok(Self::Completed),
            "failed" => Ok(Self::Failed),
            "cancelled" => Ok(Self::Cancelled),
            _ => bail!("Unknown persisted training state"),
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TrainingJob {
    pub id: String,
    pub spec: TrainingJobSpec,
    pub spec_sha256: String,
    pub state: TrainingJobState,
    pub revision: u32,
    pub checkpoint_sha256: Option<String>,
    pub checkpoint_bytes: Option<u64>,
    pub checkpoint_step: Option<u32>,
    pub result_json: Option<String>,
    pub trainer_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expert_requirement: Option<TrainingJobExpertRequirement>,
    pub created: f64,
    pub updated: f64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TrainingJobExpertRequirement {
    pub requirement_id: String,
    pub requirement_version: u32,
    pub requirement_sha256: String,
    pub gap_task_id: String,
    pub gap_event_id: i64,
    pub gap_checksum: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RegisteredTrainingRunner {
    pub trainer_id: String,
    pub trainer_revision: String,
    pub sha256: String,
    pub bytes: u64,
    pub installed: f64,
    pub executable: PathBuf,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TrainingResult {
    pub artifact_sha256: String,
    pub artifact_bytes: u64,
    pub evaluation_sha256: String,
    pub evaluation_bytes: u64,
    pub evaluator_id: String,
    pub held_out_examples: u32,
    pub metric_name: String,
    pub metric_value: f64,
}

impl TrainingResult {
    fn validate(&self) -> Result<()> {
        ensure!(
            is_sha256(&self.artifact_sha256) && is_sha256(&self.evaluation_sha256),
            "Training result hashes are invalid"
        );
        ensure!(
            self.artifact_bytes > 0
                && self.artifact_bytes <= MAX_CHECKPOINT_BYTES as u64
                && self.evaluation_bytes > 0
                && self.evaluation_bytes <= MAX_JOB_RESULT_BYTES as u64,
            "Training result artifact sizes exceed bounds"
        );
        ensure!(
            !self.evaluator_id.trim().is_empty() && self.evaluator_id.len() <= 96,
            "Training result requires a bounded evaluator identity"
        );
        ensure!(
            !self.metric_name.trim().is_empty() && self.metric_name.len() <= 64,
            "Training result requires a bounded metric name"
        );
        ensure!(
            self.held_out_examples > 0 && self.metric_value.is_finite(),
            "Training result must include a finite held-out measurement"
        );
        ensure!(
            serde_json::to_vec(self)?.len() <= MAX_JOB_RESULT_BYTES,
            "Training result exceeds storage bound"
        );
        Ok(())
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct TrainingJobEvent {
    pub revision: u32,
    pub kind: String,
    pub payload: serde_json::Value,
    pub created: f64,
}

struct JobTransition<'a> {
    id: &'a str,
    expected_revision: u32,
    next: TrainingJobState,
    event: &'a str,
    payload: serde_json::Value,
    checkpoint: Option<(&'a str, u64, u32)>,
    result: Option<String>,
    runner_sha256: Option<&'a str>,
    blobs: Vec<(&'a str, &'a str, u64)>,
}

struct TrainingJobRecord {
    spec_json: String,
    spec_sha256: String,
    state: String,
    revision: i64,
    checkpoint_sha256: Option<String>,
    checkpoint_bytes: Option<u64>,
    checkpoint_step: Option<u32>,
    result_json: Option<String>,
    trainer_sha256: Option<String>,
    created: f64,
    updated: f64,
}

impl Store {
    /// Create an immutable bounded job descriptor. No model or task actor may create jobs.
    pub fn create_training_job(&self, spec: TrainingJobSpec) -> Result<TrainingJob> {
        crate::security::authorize("human-cli", "training.job.manage")?;
        spec.validate()?;
        let raw = serde_json::to_string(&spec)?;
        let checksum = sha256(raw.as_bytes());
        let id = uuid::Uuid::new_v4().to_string();
        let mut connection = self.lock()?;
        let tx = connection.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let count: u64 =
            tx.query_row("SELECT count(*) FROM training_jobs", [], |row| row.get(0))?;
        ensure!(count < MAX_TRAINING_JOBS, "Training job capacity exhausted");
        let timestamp = now();
        if let Some(TrainingJobConfig::JointDeveloperEpisodes {
            parent_candidates,
            pretraining_parent,
            dimensions,
            ..
        }) = spec.trainer_config.as_ref()
        {
            // This trainer can initialize from one exact parent artifact. A
            // multi-parent merge requires an explicit model merge policy.
            ensure!(
                parent_candidates.len() <= 1,
                "Joint developer training currently supports one exact parent candidate"
            );
            for parent in parent_candidates {
                let record: Option<(String, String, u32, String, String, String, String)> = tx
                    .query_row(
                        "SELECT capability,role,version,artifact_sha256,architecture_id,architecture_revision,state FROM native_model_candidates WHERE id=?1",
                        [&parent.id],
                        |row| Ok((row.get(0)?,row.get(1)?,row.get(2)?,row.get(3)?,row.get(4)?,row.get(5)?,row.get(6)?)),
                    )
                    .optional()?;
                let (
                    capability,
                    role,
                    version,
                    artifact_sha256,
                    architecture_id,
                    architecture_revision,
                    state,
                ) = record
                    .ok_or_else(|| anyhow::anyhow!("Unknown joint developer parent candidate"))?;
                ensure!(
                    capability == spec.capability
                        && role == spec.role
                        && version == parent.version
                        && artifact_sha256 == parent.artifact_sha256
                        && architecture_id == spec.architecture_id
                        && architecture_revision == spec.architecture_revision
                        && state == "inactive",
                    "Joint developer parent candidate does not match the exact retained model contract"
                );
                let parent_job: Option<String> = tx
                    .query_row(
                        "SELECT spec_json FROM training_jobs WHERE id=(SELECT job_id FROM native_model_candidates WHERE id=?1)",
                        [&parent.id],
                        |row| row.get(0),
                    )
                    .optional()?;
                let parent_spec: TrainingJobSpec = serde_json::from_str(
                    &parent_job
                        .ok_or_else(|| anyhow::anyhow!("Parent training job disappeared"))?,
                )?;
                let Some(TrainingJobConfig::JointDeveloperEpisodes {
                    dimensions: parent_dimensions,
                    ..
                }) = parent_spec.trainer_config
                else {
                    bail!("Joint developer parent has no joint episode training configuration")
                };
                ensure!(
                    &parent_dimensions == dimensions,
                    "Joint developer parent dimensions are incompatible with the child job"
                );
            }
            if let Some(pin) = pretraining_parent {
                validate_pretraining_parent_tx(&tx, &spec, dimensions, pin)?;
            }
        }
        tx.execute(
            "INSERT INTO training_jobs(id,format_version,spec_json,spec_sha256,state,revision,created,updated) VALUES(?1,1,?2,?3,'queued',0,?4,?4)",
            params![id, raw, checksum, timestamp],
        )?;
        insert_event(
            &tx,
            &id,
            0,
            "created",
            serde_json::json!({"spec_sha256":checksum,"permissions_granted":false,"automatic_promotion":false}),
            timestamp,
        )?;
        tx.commit()?;
        drop(connection);
        self.training_job(&id)
    }

    /// Create exactly one durable training job from an immutable gap-bound requirement.
    pub fn create_training_job_from_expert_requirement(
        &self,
        requirement_id: &str,
    ) -> Result<TrainingJob> {
        crate::security::authorize("human-cli", "training.job.manage")?;
        uuid::Uuid::parse_str(requirement_id)?;
        let requirement = self.expert_requirement(requirement_id)?;
        requirement.spec.validate()?;
        let raw = serde_json::to_string(&requirement.spec)?;
        let spec_sha256 = sha256(raw.as_bytes());
        let id = uuid::Uuid::new_v4().to_string();
        let mut connection = self.lock()?;
        let tx = connection.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        if let Some(existing_id) = tx
            .query_row(
                "SELECT job_id FROM training_job_expert_requirements WHERE requirement_id=?1",
                [requirement_id],
                |row| row.get::<_, String>(0),
            )
            .optional()?
        {
            tx.commit()?;
            drop(connection);
            return self.training_job(&existing_id);
        }
        let current = super::expert_requirements::read_requirement(&tx, requirement_id)?
            .ok_or_else(|| anyhow::anyhow!("Expert requirement disappeared before job creation"))?;
        ensure!(
            current.requirement_sha256 == requirement.requirement_sha256
                && current.version == requirement.version
                && current.gap_checksum == requirement.gap_checksum,
            "Expert requirement changed before job creation"
        );
        super::expert_requirements::validate_current_gap_pin(
            &tx,
            &current.gap_task_id,
            current.gap_event_id,
            &current.gap_checksum,
            &current.capability,
        )?;
        let registered: bool = tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM training_runners WHERE trainer_id=?1 AND trainer_revision=?2)",
            params![requirement.spec.trainer_id,requirement.spec.trainer_revision],
            |row| row.get(0),
        )?;
        ensure!(
            registered,
            "Expert requirement trainer is not installed with the exact pinned revision"
        );
        let count: u64 =
            tx.query_row("SELECT count(*) FROM training_jobs", [], |row| row.get(0))?;
        ensure!(count < MAX_TRAINING_JOBS, "Training job capacity exhausted");
        if let Some(TrainingJobConfig::JointDeveloperEpisodes {
            dimensions,
            pretraining_parent: Some(pin),
            ..
        }) = requirement.spec.trainer_config.as_ref()
        {
            validate_pretraining_parent_tx(&tx, &requirement.spec, dimensions, pin)?;
        }
        let timestamp = now();
        tx.execute(
            "INSERT INTO training_jobs(id,format_version,spec_json,spec_sha256,state,revision,created,updated) VALUES(?1,1,?2,?3,'queued',0,?4,?4)",
            params![id,raw,spec_sha256,timestamp],
        )?;
        tx.execute(
            "INSERT INTO training_job_expert_requirements(job_id,requirement_id,requirement_version,requirement_sha256,gap_task_id,gap_event_id,gap_checksum,created) VALUES(?1,?2,?3,?4,?5,?6,?7,?8)",
            params![id,requirement.id,requirement.version,requirement.requirement_sha256,requirement.gap_task_id,requirement.gap_event_id,requirement.gap_checksum,timestamp],
        )?;
        insert_event(
            &tx,
            &id,
            0,
            "created",
            serde_json::json!({
                "spec_sha256":spec_sha256,
                "expert_requirement_id":requirement.id,
                "expert_requirement_version":requirement.version,
                "expert_requirement_sha256":requirement.requirement_sha256,
                "gap_task_id":requirement.gap_task_id,
                "gap_event_id":requirement.gap_event_id,
                "gap_checksum":requirement.gap_checksum,
                "automatic_promotion":false,
                "permissions_granted":false
            }),
            timestamp,
        )?;
        tx.commit()?;
        drop(connection);
        self.training_job(&id)
    }

    /// Bind an already assembled queued joint-developer job to one exact
    /// capability-gap requirement. The stored repository-disjoint dataset,
    /// trainer registration, job spec and current gap are revalidated before
    /// the immutable binding is committed.
    pub fn bind_queued_joint_developer_job_to_requirement(
        &self,
        job_id: &str,
        requirement_id: &str,
        expected_gap_event_id: i64,
        expected_gap_checksum: &str,
    ) -> Result<TrainingJob> {
        crate::security::authorize("human-cli", "training.job.manage")?;
        uuid::Uuid::parse_str(job_id)?;
        uuid::Uuid::parse_str(requirement_id)?;
        let requirement = self.expert_requirement(requirement_id)?;
        ensure!(
            requirement.gap_event_id == expected_gap_event_id
                && requirement.gap_checksum == expected_gap_checksum,
            "Expert requirement does not match the requested exact gap"
        );
        ensure!(
            matches!(
                requirement.spec.trainer_config.as_ref(),
                Some(TrainingJobConfig::JointDeveloperEpisodes { .. })
            ),
            "Only joint developer episode jobs can be bound through this path"
        );
        let _ = self.joint_developer_episode_splits(job_id)?;

        let mut connection = self.lock()?;
        let tx = connection.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let job = read_job(&tx, job_id)?.ok_or_else(|| anyhow::anyhow!("Unknown training job"))?;
        let current_requirement =
            super::expert_requirements::read_requirement(&tx, requirement_id)?
                .ok_or_else(|| anyhow::anyhow!("Unknown expert requirement"))?;
        ensure!(
            job.state == TrainingJobState::Queued
                && job.spec_sha256 == current_requirement.requirement_sha256
                && job.spec_sha256 == requirement.requirement_sha256,
            "Only the exact queued job described by this expert requirement may be bound"
        );
        ensure!(
            current_requirement.gap_event_id == expected_gap_event_id
                && current_requirement.gap_checksum == expected_gap_checksum,
            "Expert requirement gap changed before job binding"
        );
        super::expert_requirements::validate_current_gap_pin(
            &tx,
            &current_requirement.gap_task_id,
            expected_gap_event_id,
            expected_gap_checksum,
            &current_requirement.capability,
        )?;
        let dataset_pins: Option<(String, String, String, String)> = tx
            .query_row(
                "SELECT train_sha256,validation_sha256,test_sha256,manifest_sha256 FROM joint_developer_episode_datasets WHERE job_id=?1",
                [job_id],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
            )
            .optional()?;
        let dataset_pins = dataset_pins.ok_or_else(|| {
            anyhow::anyhow!("Joint developer job has no attached episode dataset")
        })?;
        ensure!(
            dataset_pins.0 == job.spec.train_split_sha256
                && dataset_pins.1 == job.spec.validation_split_sha256
                && dataset_pins.2 == job.spec.test_split_sha256
                && dataset_pins.3 == job.spec.dataset_sha256,
            "Joint developer dataset identity differs from the queued job"
        );
        let runner_registered: bool = tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM training_runners WHERE trainer_id=?1 AND trainer_revision=?2)",
            params![job.spec.trainer_id, job.spec.trainer_revision],
            |row| row.get(0),
        )?;
        ensure!(
            runner_registered,
            "Joint developer job trainer is not installed with the exact pinned revision"
        );
        let existing: Option<(String, u32, String, String, i64, String)> = tx
            .query_row(
                "SELECT requirement_id,requirement_version,requirement_sha256,gap_task_id,gap_event_id,gap_checksum FROM training_job_expert_requirements WHERE job_id=?1",
                [job_id],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?, row.get(4)?, row.get(5)?)),
            )
            .optional()?;
        if let Some(existing) = existing {
            ensure!(
                existing.0 == current_requirement.id
                    && existing.1 == current_requirement.version
                    && existing.2 == current_requirement.requirement_sha256
                    && existing.3 == current_requirement.gap_task_id
                    && existing.4 == current_requirement.gap_event_id
                    && existing.5 == current_requirement.gap_checksum,
                "Queued joint developer job is already bound to another requirement"
            );
            tx.commit()?;
            drop(connection);
            return self.training_job(job_id);
        }
        let requirement_already_bound: bool = tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM training_job_expert_requirements WHERE requirement_id=?1)",
            [requirement_id],
            |row| row.get(0),
        )?;
        ensure!(
            !requirement_already_bound,
            "Expert requirement is already bound to another training job"
        );
        let timestamp = now();
        tx.execute(
            "INSERT INTO training_job_expert_requirements(job_id,requirement_id,requirement_version,requirement_sha256,gap_task_id,gap_event_id,gap_checksum,created) VALUES(?1,?2,?3,?4,?5,?6,?7,?8)",
            params![job.id,current_requirement.id,current_requirement.version,current_requirement.requirement_sha256,current_requirement.gap_task_id,current_requirement.gap_event_id,current_requirement.gap_checksum,timestamp],
        )?;
        tx.commit()?;
        drop(connection);
        self.training_job(job_id)
    }

    /// Register immutable native trainer bytes under a human-controlled identity.
    pub fn register_training_runner(
        &self,
        trainer_id: &str,
        trainer_revision: &str,
        bytes: &[u8],
        runner_root: &Path,
    ) -> Result<RegisteredTrainingRunner> {
        crate::security::authorize("human-cli", "training.job.manage")?;
        validate_runner_identity(trainer_id, trainer_revision)?;
        ensure!(
            !bytes.is_empty()
                && bytes.len() <= MAX_TRAINER_BINARY_BYTES
                && bytes.starts_with(b"\x7fELF"),
            "Training runner must be a bounded native ELF executable"
        );
        let digest = sha256(bytes);
        let executable = publish_runner(runner_root, &digest, bytes)?;
        let timestamp = now();
        let mut connection = self.lock()?;
        let tx = connection.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        tx.execute(
            "INSERT OR IGNORE INTO training_runners(trainer_id,trainer_revision,sha256,bytes,installed) VALUES(?1,?2,?3,?4,?5)",
            params![trainer_id, trainer_revision, digest, bytes.len() as u64, timestamp],
        )?;
        let existing: (String, u64, f64) = tx.query_row(
            "SELECT sha256,bytes,installed FROM training_runners WHERE trainer_id=?1 AND trainer_revision=?2",
            params![trainer_id, trainer_revision],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )?;
        ensure!(
            existing.0 == digest && existing.1 == bytes.len() as u64,
            "Trainer identity is already pinned to different bytes"
        );
        tx.commit()?;
        drop(connection);
        Ok(RegisteredTrainingRunner {
            trainer_id: trainer_id.to_owned(),
            trainer_revision: trainer_revision.to_owned(),
            sha256: digest,
            bytes: existing.1,
            installed: existing.2,
            executable,
        })
    }

    pub fn training_runners(&self, runner_root: &Path) -> Result<Vec<RegisteredTrainingRunner>> {
        crate::security::authorize("human-cli", "training.job.manage")?;
        let db = self.lock()?;
        let mut statement = db.prepare(
            "SELECT trainer_id,trainer_revision,sha256,bytes,installed FROM training_runners ORDER BY trainer_id,trainer_revision LIMIT 64",
        )?;
        let rows = statement
            .query_map([], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, String>(2)?,
                    row.get::<_, u64>(3)?,
                    row.get::<_, f64>(4)?,
                ))
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        rows.into_iter()
            .map(|(trainer_id, trainer_revision, digest, bytes, installed)| {
                validate_runner_identity(&trainer_id, &trainer_revision)?;
                let executable = verify_runner(runner_root, &digest, bytes)?;
                Ok(RegisteredTrainingRunner {
                    trainer_id,
                    trainer_revision,
                    sha256: digest,
                    bytes,
                    installed,
                    executable,
                })
            })
            .collect()
    }

    pub fn training_runner(
        &self,
        trainer_id: &str,
        trainer_revision: &str,
        runner_root: &Path,
    ) -> Result<RegisteredTrainingRunner> {
        crate::security::authorize("human-cli", "training.job.manage")?;
        validate_runner_identity(trainer_id, trainer_revision)?;
        let db = self.lock()?;
        let record = db
            .query_row(
                "SELECT sha256,bytes,installed FROM training_runners WHERE trainer_id=?1 AND trainer_revision=?2",
                params![trainer_id, trainer_revision],
                |row| Ok((row.get::<_, String>(0)?, row.get::<_, u64>(1)?, row.get::<_, f64>(2)?)),
            )
            .optional()?
            .ok_or_else(|| anyhow::anyhow!("No registered binary for the pinned trainer"))?;
        let executable = verify_runner(runner_root, &record.0, record.1)?;
        Ok(RegisteredTrainingRunner {
            trainer_id: trainer_id.to_owned(),
            trainer_revision: trainer_revision.to_owned(),
            sha256: record.0,
            bytes: record.1,
            installed: record.2,
            executable,
        })
    }

    pub fn training_job(&self, id: &str) -> Result<TrainingJob> {
        crate::security::authorize("human-cli", "training.job.manage")?;
        uuid::Uuid::parse_str(id)?;
        let db = self.lock()?;
        read_job(&db, id)?.ok_or_else(|| anyhow::anyhow!("Unknown training job"))
    }

    pub fn training_jobs(&self, limit: u32) -> Result<Vec<TrainingJob>> {
        crate::security::authorize("human-cli", "training.job.manage")?;
        ensure!(
            (1..=256).contains(&limit),
            "Training job list limit must be from 1 to 256"
        );
        let db = self.lock()?;
        let mut statement =
            db.prepare("SELECT id FROM training_jobs ORDER BY updated DESC,id LIMIT ?1")?;
        let ids = statement
            .query_map([limit], |row| row.get::<_, String>(0))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        ids.iter()
            .map(|id| {
                read_job(&db, id)?
                    .ok_or_else(|| anyhow::anyhow!("Training job disappeared during inspection"))
            })
            .collect()
    }

    /// Return the bounded persistent queue in creation order for background
    /// workers. The registry caps the total at `MAX_TRAINING_JOBS`, so this
    /// scan sees old queued work even when recent updates move other jobs to
    /// the front of the operator-facing `training_jobs` listing.
    pub fn training_jobs_for_worker(&self) -> Result<Vec<TrainingJob>> {
        crate::security::authorize("human-cli", "training.job.manage")?;
        let db = self.lock()?;
        let mut statement =
            db.prepare("SELECT id FROM training_jobs ORDER BY created ASC,id ASC LIMIT ?1")?;
        let ids = statement
            .query_map([MAX_TRAINING_JOBS], |row| row.get::<_, String>(0))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        ensure!(
            ids.len() <= MAX_TRAINING_JOBS as usize,
            "Training worker queue exceeds its registry bound"
        );
        ids.iter()
            .map(|id| {
                read_job(&db, id)?
                    .ok_or_else(|| anyhow::anyhow!("Training job disappeared during worker scan"))
            })
            .collect()
    }

    pub fn training_job_events(&self, id: &str) -> Result<Vec<TrainingJobEvent>> {
        crate::security::authorize("human-cli", "training.job.manage")?;
        uuid::Uuid::parse_str(id)?;
        let db = self.lock()?;
        if read_job(&db, id)?.is_none() {
            bail!("Unknown training job")
        }
        let mut statement = db.prepare("SELECT revision,kind,payload_json,created FROM training_job_events WHERE job_id=?1 ORDER BY revision LIMIT 1000")?;
        let rows = statement
            .query_map([id], |row| {
                let raw: String = row.get(2)?;
                let payload = crate::strict_json::value(raw.as_bytes(), 4096).map_err(|error| {
                    rusqlite::Error::FromSqlConversionFailure(
                        2,
                        rusqlite::types::Type::Text,
                        Box::new(std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            error.to_string(),
                        )),
                    )
                })?;
                Ok(TrainingJobEvent {
                    revision: row.get(0)?,
                    kind: row.get(1)?,
                    payload,
                    created: row.get(3)?,
                })
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    /// Start a queued job or explicitly resume a checkpoint after content verification.
    pub fn start_training_job(
        &self,
        id: &str,
        expected_revision: u32,
        checkpoint_root: &Path,
    ) -> Result<TrainingJob> {
        crate::security::authorize("human-cli", "training.job.manage")?;
        uuid::Uuid::parse_str(id)?;
        let current = self.training_job(id)?;
        ensure!(
            current.revision == expected_revision,
            "Training job revision changed"
        );
        let (next_state, event_kind, payload) = match current.state {
            TrainingJobState::Queued => (
                TrainingJobState::Running,
                "started",
                serde_json::json!({"resume":false}),
            ),
            TrainingJobState::Checkpointed | TrainingJobState::Interrupted => {
                self.read_training_checkpoint(&current, checkpoint_root)?;
                (
                    TrainingJobState::Running,
                    "resumed",
                    serde_json::json!({"resume":true,"checkpoint_sha256":current.checkpoint_sha256}),
                )
            }
            _ => bail!("Training job cannot be started from its current state"),
        };
        self.transition(id, expected_revision, next_state, event_kind, payload)
    }

    /// Begin a format-2 run only with a registered, hash-pinned trainer binary.
    pub fn start_training_job_with_runner(
        &self,
        id: &str,
        expected_revision: u32,
        runner_sha256: &str,
    ) -> Result<TrainingJob> {
        crate::security::authorize("human-cli", "training.job.manage")?;
        ensure!(is_sha256(runner_sha256), "Invalid training runner hash");
        let current = self.training_job(id)?;
        ensure!(
            current.revision == expected_revision
                && current.state == TrainingJobState::Queued
                && current.spec.format_version == 2
                && current.trainer_sha256.is_none(),
            "Only a queued, executable training job can be launched"
        );
        // The caller verifies the artifact file under the configured runner root;
        // this database lookup independently binds the expected content digest.
        let db = self.lock()?;
        let expected: Option<String> = db
            .query_row(
                "SELECT sha256 FROM training_runners WHERE trainer_id=?1 AND trainer_revision=?2",
                params![current.spec.trainer_id, current.spec.trainer_revision],
                |row| row.get(0),
            )
            .optional()?;
        ensure!(
            expected.as_deref() == Some(runner_sha256),
            "Training runner hash does not match the registered identity"
        );
        drop(db);
        self.transition_record(JobTransition {
            id,
            expected_revision,
            next: TrainingJobState::Running,
            event: "started",
            payload: serde_json::json!({"resume":false,"runner_sha256":runner_sha256}),
            checkpoint: None,
            result: None,
            runner_sha256: Some(runner_sha256),
            blobs: Vec::new(),
        })
    }

    /// Resume a format-2 run only when its saved checkpoint and pinned runner
    /// still match the durable job identity.
    pub fn resume_training_job_with_runner(
        &self,
        id: &str,
        expected_revision: u32,
        runner_sha256: &str,
        checkpoint_root: &Path,
    ) -> Result<TrainingJob> {
        crate::security::authorize("human-cli", "training.job.manage")?;
        ensure!(is_sha256(runner_sha256), "Invalid training runner hash");
        let current = self.training_job(id)?;
        ensure!(
            current.revision == expected_revision
                && matches!(
                    current.state,
                    TrainingJobState::Checkpointed | TrainingJobState::Interrupted
                )
                && current.spec.format_version == 2
                && current.trainer_sha256.as_deref() == Some(runner_sha256)
                && (current.state == TrainingJobState::Interrupted
                    || current.checkpoint_sha256.is_some()),
            "Only a pinned, recoverable format-2 job can resume"
        );
        let has_checkpoint = current.checkpoint_sha256.is_some();
        if has_checkpoint {
            self.read_training_checkpoint(&current, checkpoint_root)?;
        }
        let db = self.lock()?;
        let expected: Option<String> = db
            .query_row(
                "SELECT sha256 FROM training_runners WHERE trainer_id=?1 AND trainer_revision=?2",
                params![current.spec.trainer_id, current.spec.trainer_revision],
                |row| row.get(0),
            )
            .optional()?;
        ensure!(
            expected.as_deref() == Some(runner_sha256),
            "Training runner hash does not match the registered identity"
        );
        drop(db);
        self.transition(
            id,
            expected_revision,
            TrainingJobState::Running,
            "resumed",
            serde_json::json!({
                "resume": has_checkpoint,
                "restart_from_scratch": !has_checkpoint,
                "runner_sha256": runner_sha256,
                "checkpoint_sha256": current.checkpoint_sha256,
                "step": current.checkpoint_step,
            }),
        )
    }

    /// Persist an immutable checkpoint before atomically advancing the job revision.
    pub fn checkpoint_training_job(
        &self,
        id: &str,
        expected_revision: u32,
        step: u32,
        bytes: &[u8],
        checkpoint_root: &Path,
    ) -> Result<TrainingJob> {
        crate::security::authorize("human-cli", "training.job.manage")?;
        uuid::Uuid::parse_str(id)?;
        let current = self.training_job(id)?;
        ensure!(
            current.revision == expected_revision && current.state == TrainingJobState::Running,
            "Training job is not running at the expected revision"
        );
        ensure!(
            step > current.checkpoint_step.unwrap_or(0) && step <= current.spec.max_updates,
            "Checkpoint step exceeds the pinned job budget"
        );
        ensure!(
            !bytes.is_empty() && bytes.len() <= MAX_CHECKPOINT_BYTES,
            "Checkpoint exceeds its byte bound"
        );
        let digest = sha256(bytes);
        publish_checkpoint(checkpoint_root, id, &digest, bytes)?;
        #[cfg(test)]
        training_publication_test_barrier()?;
        self.transition_with_checkpoint(id, expected_revision, &digest, bytes.len() as u64, step)
    }

    /// Persist an optimizer-boundary checkpoint without pausing a supervised
    /// runner. The immutable job revision still advances, allowing the
    /// supervisor to fence external state changes while the child continues.
    /// If the process exits, orphan recovery adopts this exact snapshot before
    /// a subsequent runner resumes it.
    pub fn checkpoint_running_training_job(
        &self,
        id: &str,
        expected_revision: u32,
        step: u32,
        bytes: &[u8],
        checkpoint_root: &Path,
    ) -> Result<TrainingJob> {
        crate::security::authorize("human-cli", "training.job.manage")?;
        uuid::Uuid::parse_str(id)?;
        let current = self.training_job(id)?;
        ensure!(
            current.revision == expected_revision && current.state == TrainingJobState::Running,
            "Training job is not running at the expected revision"
        );
        ensure!(
            step > current.checkpoint_step.unwrap_or(0) && step <= current.spec.max_updates,
            "Checkpoint step exceeds the pinned job budget"
        );
        ensure!(
            !bytes.is_empty() && bytes.len() <= MAX_CHECKPOINT_BYTES,
            "Checkpoint exceeds its byte bound"
        );
        let digest = sha256(bytes);
        publish_checkpoint(checkpoint_root, id, &digest, bytes)?;
        self.transition_record(JobTransition {
            id,
            expected_revision,
            next: TrainingJobState::Running,
            event: "checkpointed",
            payload: serde_json::json!({"checkpoint_sha256":digest,"bytes":bytes.len(),"step":step,"runner_continues":true}),
            checkpoint: Some((&digest, bytes.len() as u64, step)),
            result: None,
            runner_sha256: None,
            blobs: vec![("checkpoint", &digest, bytes.len() as u64)],
        })
    }

    pub fn read_training_checkpoint(
        &self,
        job: &TrainingJob,
        checkpoint_root: &Path,
    ) -> Result<Vec<u8>> {
        crate::security::authorize("human-cli", "training.job.manage")?;
        uuid::Uuid::parse_str(&job.id)?;
        let digest = job
            .checkpoint_sha256
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("Training job has no resumable checkpoint"))?;
        let relative = PathBuf::from(&job.id).join(format!("{digest}.ckpt"));
        ensure!(
            relative.components().count() == 2 && is_sha256(digest),
            "Stored checkpoint reference is invalid"
        );
        ensure_real_directory(checkpoint_root)?;
        let job_dir = checkpoint_root.join(&job.id);
        ensure_real_directory(&job_dir)?;
        let path = job_dir.join(format!("{digest}.ckpt"));
        let bytes = crate::security::read_regular_bytes(&path, MAX_CHECKPOINT_BYTES)?;
        ensure!(
            sha256(&bytes) == digest && Some(bytes.len() as u64) == job.checkpoint_bytes,
            "Training checkpoint integrity check failed"
        );
        Ok(bytes)
    }

    /// Read a completed run's content-addressed artifact or held-out report.
    pub fn read_training_job_blob(
        &self,
        job: &TrainingJob,
        kind: &str,
        artifact_root: &Path,
    ) -> Result<Vec<u8>> {
        crate::security::authorize("human-cli", "training.job.manage")?;
        uuid::Uuid::parse_str(&job.id)?;
        ensure!(
            job.state == TrainingJobState::Completed,
            "Training job has no completed artifacts"
        );
        let result_bytes = job
            .result_json
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("Completed training job has no result"))?
            .as_bytes();
        let result: TrainingResult = serde_json::from_value(crate::strict_json::value(
            result_bytes,
            MAX_JOB_RESULT_BYTES,
        )?)?;
        let (digest, extension, maximum) = match kind {
            "artifact" => (result.artifact_sha256, "artifact", MAX_CHECKPOINT_BYTES),
            "evaluation" => (result.evaluation_sha256, "evaluation", MAX_JOB_RESULT_BYTES),
            _ => bail!("Unknown training artifact type"),
        };
        ensure!(
            is_sha256(&digest),
            "Stored training artifact digest is invalid"
        );
        ensure_real_directory(artifact_root)?;
        let job_dir = artifact_root.join(&job.id);
        ensure_real_directory(&job_dir)?;
        let bytes = crate::security::read_regular_bytes(
            &job_dir.join(format!("{digest}.{extension}")),
            maximum,
        )?;
        ensure!(
            sha256(&bytes) == digest,
            "Stored training artifact integrity check failed"
        );
        Ok(bytes)
    }

    /// Revalidate a pinned completed source-continuation job and read its
    /// hash-verified artifact bytes from content-addressed training storage.
    pub fn read_completed_pretraining_artifact(
        &self,
        pin: &PretrainingJobPin,
        artifact_root: &Path,
    ) -> Result<Vec<u8>> {
        crate::security::authorize("human-cli", "training.job.manage")?;
        ensure!(
            uuid::Uuid::parse_str(&pin.job_id).is_ok_and(|parsed| parsed.to_string() == pin.job_id)
                && is_sha256(&pin.artifact_sha256),
            "Invalid joint developer pretraining parent job pin"
        );
        let job = self.training_job(&pin.job_id)?;
        ensure!(
            job.state == TrainingJobState::Completed
                && job.spec.format_version == 2
                && job.spec.role == "pretraining"
                && job.spec.capability == SOURCE_CONTINUATION_CAPABILITY
                && matches!(
                    job.spec.trainer_config.as_ref(),
                    Some(TrainingJobConfig::SourceContinuation { .. })
                ),
            "Pinned pretraining parent is not a completed source continuation job"
        );
        let bytes = self.read_training_job_blob(&job, "artifact", artifact_root)?;
        ensure!(
            sha256(&bytes) == pin.artifact_sha256,
            "Pretraining parent artifact hash does not match the pin"
        );
        Ok(bytes)
    }

    pub fn finish_training_job(
        &self,
        id: &str,
        expected_revision: u32,
        result: TrainingResult,
        artifact_bytes: &[u8],
        evaluation_bytes: &[u8],
        artifact_root: &Path,
    ) -> Result<TrainingJob> {
        crate::security::authorize("human-cli", "training.job.manage")?;
        result.validate()?;
        ensure!(
            !artifact_bytes.is_empty()
                && artifact_bytes.len() <= MAX_CHECKPOINT_BYTES
                && artifact_bytes.len() as u64 == result.artifact_bytes
                && sha256(artifact_bytes) == result.artifact_sha256,
            "Training artifact bytes do not match the declared content hash"
        );
        ensure!(
            !evaluation_bytes.is_empty()
                && evaluation_bytes.len() <= MAX_JOB_RESULT_BYTES
                && evaluation_bytes.len() as u64 == result.evaluation_bytes
                && sha256(evaluation_bytes) == result.evaluation_sha256,
            "Evaluation report bytes do not match the declared content hash"
        );
        let evaluation = crate::strict_json::value(evaluation_bytes, MAX_JOB_RESULT_BYTES)?;
        ensure!(
            evaluation
                .get("evaluator_id")
                .and_then(serde_json::Value::as_str)
                == Some(result.evaluator_id.as_str())
                && evaluation
                    .get("held_out_examples")
                    .and_then(serde_json::Value::as_u64)
                    == Some(u64::from(result.held_out_examples))
                && evaluation
                    .get("metric_name")
                    .and_then(serde_json::Value::as_str)
                    == Some(result.metric_name.as_str())
                && evaluation
                    .get("metric_value")
                    .and_then(serde_json::Value::as_f64)
                    == Some(result.metric_value),
            "Evaluation report does not match the recorded result fields"
        );
        let current = self.training_job(id)?;
        ensure!(
            current.revision == expected_revision
                && matches!(
                    current.state,
                    TrainingJobState::Running | TrainingJobState::Checkpointed
                ),
            "Training job is not running or checkpointed at the expected revision"
        );
        ensure!(
            current.checkpoint_sha256.is_some(),
            "Training completion requires a durable checkpoint"
        );
        publish_blob(
            artifact_root,
            id,
            &result.artifact_sha256,
            "artifact",
            artifact_bytes,
        )?;
        publish_blob(
            artifact_root,
            id,
            &result.evaluation_sha256,
            "evaluation",
            evaluation_bytes,
        )?;
        let raw = serde_json::to_string(&result)?;
        self.transition_with_result(id, expected_revision, raw)
    }

    /// Complete a supervised format-2 run whose runner identity was pinned at launch.
    /// Profile-specific optimizer checkpoints are validated and adopted before
    /// this final artifact/evaluation transaction is reached.
    pub fn finish_executed_training_job(
        &self,
        id: &str,
        expected_revision: u32,
        result: TrainingResult,
        artifact_bytes: &[u8],
        evaluation_bytes: &[u8],
        artifact_root: &Path,
    ) -> Result<TrainingJob> {
        crate::security::authorize("human-cli", "training.job.manage")?;
        result.validate()?;
        ensure!(
            !artifact_bytes.is_empty()
                && artifact_bytes.len() <= MAX_CHECKPOINT_BYTES
                && artifact_bytes.len() as u64 == result.artifact_bytes
                && sha256(artifact_bytes) == result.artifact_sha256,
            "Executed training artifact bytes do not match the declared content hash"
        );
        ensure!(
            !evaluation_bytes.is_empty()
                && evaluation_bytes.len() <= MAX_JOB_RESULT_BYTES
                && evaluation_bytes.len() as u64 == result.evaluation_bytes
                && sha256(evaluation_bytes) == result.evaluation_sha256,
            "Executed evaluation report bytes do not match the declared content hash"
        );
        let evaluation = crate::strict_json::value(evaluation_bytes, MAX_JOB_RESULT_BYTES)?;
        ensure!(
            evaluation
                .get("evaluator_id")
                .and_then(serde_json::Value::as_str)
                == Some(result.evaluator_id.as_str())
                && evaluation
                    .get("held_out_examples")
                    .and_then(serde_json::Value::as_u64)
                    == Some(u64::from(result.held_out_examples))
                && evaluation
                    .get("metric_name")
                    .and_then(serde_json::Value::as_str)
                    == Some(result.metric_name.as_str())
                && evaluation
                    .get("metric_value")
                    .and_then(serde_json::Value::as_f64)
                    == Some(result.metric_value),
            "Executed evaluation report does not match the recorded result fields"
        );
        let current = self.training_job(id)?;
        ensure!(
            current.revision == expected_revision
                && current.state == TrainingJobState::Running
                && current.spec.format_version == 2
                && current.trainer_sha256.is_some(),
            "Only a running, runner-pinned format-2 job can use executed completion"
        );
        let (train_instances, test_instances) = match current.spec.trainer_config.as_ref() {
            Some(TrainingJobConfig::NoesisRoles {
                train_instances,
                test_instances,
                ..
            }) => (*train_instances, *test_instances),
            Some(TrainingJobConfig::NoesisSolverCriticPair {
                train_instances,
                test_instances,
                ..
            }) => (*train_instances, *test_instances),
            Some(TrainingJobConfig::NoesisGraphPath {
                train_graphs,
                test_graphs,
                ..
            }) => (
                *train_graphs,
                *test_graphs
                    * match current.spec.role.as_str() {
                        "explorer" => 2,
                        "verifier" => 4,
                        _ => 1,
                    },
            ),
            Some(TrainingJobConfig::NoesisGraphCritic {
                train_graphs,
                test_graphs,
                ..
            }) => (*train_graphs * 4, *test_graphs * 4),
            Some(TrainingJobConfig::NoesisWaypointPlan {
                train_mazes,
                test_mazes,
                ..
            }) => (*train_mazes, *test_mazes),
            Some(TrainingJobConfig::NoesisWaypointReflect {
                train_mazes,
                test_mazes,
                ..
            }) => (*train_mazes * 4, *test_mazes * 4),
            Some(TrainingJobConfig::PraxisOrchestration {
                train_episodes,
                test_episodes,
                ..
            }) => (*train_episodes, *test_episodes),
            Some(TrainingJobConfig::PraxisMazeDispatch {
                train_examples,
                test_examples,
                ..
            }) => (*train_examples, *test_examples),
            Some(TrainingJobConfig::PraxisGraphDispatch {
                train_examples,
                test_examples,
                ..
            }) => (*train_examples, *test_examples),
            Some(TrainingJobConfig::JointDeveloperEpisodes {
                train_episodes,
                test_episodes,
                ..
            }) => (*train_episodes, *test_episodes),
            Some(TrainingJobConfig::SourceContinuation {
                train_examples,
                test_examples,
                ..
            }) => (*train_examples, *test_examples),
            None => bail!("Executed job has no supported trainer configuration"),
        };
        let update_multiplier = if current.spec.trainer_id == NOESIS_GRAPH_CRITIC_TRAINER_ID
            || current.spec.trainer_id == NOESIS_GRAPH_EXPLORER_TRAINER_ID
            || current.spec.trainer_id == NOESIS_GRAPH_VERIFIER_TRAINER_ID
            || current.spec.trainer_id == NOESIS_WAYPOINT_PLANNER_TRAINER_ID
            || current.spec.trainer_id == NOESIS_WAYPOINT_REFLECTOR_TRAINER_ID
            || current.spec.trainer_id == JOINT_DEVELOPER_TRAINER_ID
            || current.spec.role == "solver"
        {
            1
        } else if current.spec.role == "solver_critic_pair" {
            3
        } else {
            2
        };
        let update_multiplier = if current.spec.role == "praxis" {
            1
        } else {
            update_multiplier
        };
        let expected_updates = u64::from(current.spec.max_epochs)
            .checked_mul(u64::from(train_instances))
            .and_then(|updates| updates.checked_mul(update_multiplier))
            .ok_or_else(|| anyhow::anyhow!("Executed update count overflow"))?;
        let expected_updates = if matches!(
            current.spec.trainer_config.as_ref(),
            Some(
                TrainingJobConfig::JointDeveloperEpisodes { .. }
                    | TrainingJobConfig::SourceContinuation { .. }
            )
        ) {
            u64::from(current.spec.max_updates)
        } else {
            expected_updates
        };
        let identity = evaluation.get("dataset_identity");
        ensure!(
            evaluation
                .get("evaluator_independent")
                .and_then(serde_json::Value::as_bool)
                == Some(false)
                && evaluation
                    .get("trainer_sha256")
                    .and_then(serde_json::Value::as_str)
                    == current.trainer_sha256.as_deref()
                && evaluation
                    .get("optimizer_updates")
                    .and_then(serde_json::Value::as_u64)
                    == Some(expected_updates)
                && result.held_out_examples == test_instances
                && identity
                    .and_then(|value| value.get("role"))
                    .and_then(serde_json::Value::as_str)
                    == Some(current.spec.role.as_str())
                && identity
                    .and_then(|value| value.get("seed"))
                    .and_then(serde_json::Value::as_u64)
                    == Some(current.spec.seed)
                && identity
                    .and_then(|value| value.get("dataset_sha256"))
                    .and_then(serde_json::Value::as_str)
                    == Some(current.spec.dataset_sha256.as_str())
                && identity
                    .and_then(|value| value.get("train_split_sha256"))
                    .and_then(serde_json::Value::as_str)
                    == Some(current.spec.train_split_sha256.as_str())
                && identity
                    .and_then(|value| value.get("validation_split_sha256"))
                    .and_then(serde_json::Value::as_str)
                    == Some(current.spec.validation_split_sha256.as_str())
                && identity
                    .and_then(|value| value.get("test_split_sha256"))
                    .and_then(serde_json::Value::as_str)
                    == Some(current.spec.test_split_sha256.as_str()),
            "Executed evaluation does not bind the runner, budget, or dataset pins"
        );
        publish_blob(
            artifact_root,
            id,
            &result.artifact_sha256,
            "artifact",
            artifact_bytes,
        )?;
        publish_blob(
            artifact_root,
            id,
            &result.evaluation_sha256,
            "evaluation",
            evaluation_bytes,
        )?;
        let raw = serde_json::to_string(&result)?;
        self.transition_with_result(id, expected_revision, raw)
    }

    pub fn cancel_training_job(&self, id: &str, expected_revision: u32) -> Result<TrainingJob> {
        crate::security::authorize("human-cli", "training.job.manage")?;
        let current = self.training_job(id)?;
        ensure!(
            matches!(
                current.state,
                TrainingJobState::Queued
                    | TrainingJobState::Running
                    | TrainingJobState::Checkpointed
                    | TrainingJobState::Interrupted
            ),
            "Terminal training job cannot be cancelled"
        );
        self.transition(
            id,
            expected_revision,
            TrainingJobState::Cancelled,
            "cancelled",
            serde_json::json!({"authority":"human-cli"}),
        )
    }

    pub fn interrupt_training_job(&self, id: &str, expected_revision: u32) -> Result<TrainingJob> {
        crate::security::authorize("human-cli", "training.job.manage")?;
        self.transition(
            id,
            expected_revision,
            TrainingJobState::Interrupted,
            "interrupted",
            serde_json::json!({"recovery_required":true}),
        )
    }

    /// Record that a format-2 run has no live lease holder. Callers must acquire
    /// the job's exclusive OS lease before using this recovery transition.
    pub fn recover_orphaned_training_job(
        &self,
        id: &str,
        expected_revision: u32,
    ) -> Result<TrainingJob> {
        crate::security::authorize("human-cli", "training.job.manage")?;
        let current = self.training_job(id)?;
        ensure!(
            current.revision == expected_revision
                && current.state == TrainingJobState::Running
                && current.spec.format_version == 2
                && current.trainer_sha256.is_some(),
            "Only a running, pinned format-2 job can be recovered as orphaned"
        );
        self.transition(
            id,
            expected_revision,
            TrainingJobState::Interrupted,
            "interrupted",
            serde_json::json!({"orphan_recovered":true,"lease":"released","recovery_required":true}),
        )
    }

    pub fn fail_training_job(
        &self,
        id: &str,
        expected_revision: u32,
        reason_code: &str,
    ) -> Result<TrainingJob> {
        crate::security::authorize("human-cli", "training.job.manage")?;
        ensure!(
            (1..=64).contains(&reason_code.len())
                && reason_code.bytes().all(|byte| byte.is_ascii_lowercase()
                    || byte.is_ascii_digit()
                    || b"._-".contains(&byte)),
            "Invalid fixed training failure code"
        );
        self.transition(
            id,
            expected_revision,
            TrainingJobState::Failed,
            "failed",
            serde_json::json!({"reason_code":reason_code}),
        )
    }

    fn transition(
        &self,
        id: &str,
        expected_revision: u32,
        next: TrainingJobState,
        event: &str,
        payload: serde_json::Value,
    ) -> Result<TrainingJob> {
        self.transition_record(JobTransition {
            id,
            expected_revision,
            next,
            event,
            payload,
            checkpoint: None,
            result: None,
            runner_sha256: None,
            blobs: Vec::new(),
        })
    }

    fn transition_with_checkpoint(
        &self,
        id: &str,
        expected_revision: u32,
        digest: &str,
        bytes: u64,
        step: u32,
    ) -> Result<TrainingJob> {
        self.transition_record(JobTransition {
            id,
            expected_revision,
            next: TrainingJobState::Checkpointed,
            event: "checkpointed",
            payload: serde_json::json!({"checkpoint_sha256":digest,"bytes":bytes,"step":step}),
            checkpoint: Some((digest, bytes, step)),
            result: None,
            runner_sha256: None,
            blobs: vec![("checkpoint", digest, bytes)],
        })
    }

    fn transition_with_result(
        &self,
        id: &str,
        expected_revision: u32,
        result_json: String,
    ) -> Result<TrainingJob> {
        let result: serde_json::Value = serde_json::from_str(&result_json)?;
        #[cfg(test)]
        training_publication_test_barrier()?;
        self.transition_record(JobTransition {
            id,
            expected_revision,
            next: TrainingJobState::Completed,
            event: "completed",
            payload: serde_json::json!({
                "result_sha256":sha256(result_json.as_bytes()),
                "artifact_sha256":result["artifact_sha256"],
                "evaluation_sha256":result["evaluation_sha256"],
                "evaluator_id":result["evaluator_id"],
            }),
            checkpoint: None,
            result: Some(result_json),
            runner_sha256: None,
            blobs: vec![
                (
                    "artifact",
                    result["artifact_sha256"].as_str().unwrap_or_default(),
                    result["artifact_bytes"].as_u64().unwrap_or_default(),
                ),
                (
                    "evaluation",
                    result["evaluation_sha256"].as_str().unwrap_or_default(),
                    result["evaluation_bytes"].as_u64().unwrap_or_default(),
                ),
            ],
        })
    }

    fn transition_record(&self, transition: JobTransition<'_>) -> Result<TrainingJob> {
        let JobTransition {
            id,
            expected_revision,
            next,
            event,
            payload,
            checkpoint,
            result,
            runner_sha256,
            blobs,
        } = transition;
        let raw_payload = serde_json::to_string(&payload)?;
        ensure!(
            raw_payload.len() <= 4096,
            "Training event payload exceeds bound"
        );
        let mut connection = self.lock()?;
        let tx = connection.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let current = read_job(&tx, id)?.ok_or_else(|| anyhow::anyhow!("Unknown training job"))?;
        ensure!(
            current.revision == expected_revision,
            "Training job revision changed"
        );
        ensure!(
            allowed_transition(&current.state, &next),
            "Invalid training job state transition"
        );
        if let Some(runner_sha256) = runner_sha256 {
            ensure!(
                is_sha256(runner_sha256)
                    && current.trainer_sha256.is_none()
                    && current.spec.format_version == 2,
                "Training runner cannot be pinned for this job"
            );
        }
        for (kind, digest, bytes) in &blobs {
            ensure!(
                is_sha256(digest) && *bytes > 0 && *bytes <= MAX_CHECKPOINT_BYTES as u64,
                "Invalid training blob reference"
            );
            tx.execute("INSERT OR IGNORE INTO training_job_blobs(job_id,kind,sha256,bytes,created) VALUES(?1,?2,?3,?4,?5)",params![id,kind,digest,bytes,now()])?;
            let recorded_bytes: u64 = tx.query_row(
                "SELECT bytes FROM training_job_blobs WHERE job_id=?1 AND kind=?2 AND sha256=?3",
                params![id, kind, digest],
                |row| row.get(0),
            )?;
            ensure!(
                recorded_bytes == *bytes,
                "Training blob identity conflicts with persisted size"
            );
        }
        let revision = expected_revision
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("Training job revision exhausted"))?;
        ensure!(
            revision <= MAX_JOB_REVISIONS,
            "Training job revision exhausted"
        );
        let timestamp = now();
        let changed = if let Some((digest, bytes, step)) = checkpoint {
            tx.execute("UPDATE training_jobs SET state=?1,revision=?2,checkpoint_sha256=?3,checkpoint_bytes=?4,checkpoint_step=?5,updated=?6 WHERE id=?7 AND revision=?8",params![next.as_str(),revision,digest,bytes,step,timestamp,id,expected_revision])?
        } else if let Some(result) = result {
            tx.execute("UPDATE training_jobs SET state=?1,revision=?2,result_json=?3,updated=?4 WHERE id=?5 AND revision=?6",params![next.as_str(),revision,result,timestamp,id,expected_revision])?
        } else if let Some(runner_sha256) = runner_sha256 {
            tx.execute("UPDATE training_jobs SET state=?1,revision=?2,trainer_sha256=?3,updated=?4 WHERE id=?5 AND revision=?6",params![next.as_str(),revision,runner_sha256,timestamp,id,expected_revision])?
        } else {
            tx.execute("UPDATE training_jobs SET state=?1,revision=?2,updated=?3 WHERE id=?4 AND revision=?5",params![next.as_str(),revision,timestamp,id,expected_revision])?
        };
        ensure!(changed == 1, "Training job changed concurrently");
        insert_event(&tx, id, revision, event, payload, timestamp)?;
        tx.commit()?;
        #[cfg(test)]
        training_transition_commit_test_barrier()?;
        drop(connection);
        self.training_job(id)
    }
}

#[cfg(test)]
fn training_publication_test_barrier() -> Result<()> {
    let Some(marker) = std::env::var_os("CGF_TEST_TRAINING_PUBLICATION_BARRIER") else {
        return Ok(());
    };
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(marker)?;
    use std::io::Write;
    file.write_all(b"training artifacts published")?;
    file.sync_all()?;
    loop {
        std::thread::sleep(std::time::Duration::from_secs(60));
    }
}

#[cfg(test)]
fn training_transition_commit_test_barrier() -> Result<()> {
    let Some(marker) = std::env::var_os("CGF_TEST_TRAINING_TRANSITION_COMMIT_BARRIER") else {
        return Ok(());
    };
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(marker)?;
    use std::io::Write;
    file.write_all(b"training transition committed")?;
    file.sync_all()?;
    loop {
        std::thread::sleep(std::time::Duration::from_secs(60));
    }
}

fn allowed_transition(from: &TrainingJobState, to: &TrainingJobState) -> bool {
    matches!(
        (from, to),
        (
            TrainingJobState::Queued,
            TrainingJobState::Running | TrainingJobState::Cancelled
        ) | (
            TrainingJobState::Running,
            TrainingJobState::Running
                | TrainingJobState::Checkpointed
                | TrainingJobState::Interrupted
                | TrainingJobState::Completed
                | TrainingJobState::Failed
                | TrainingJobState::Cancelled
        ) | (
            TrainingJobState::Checkpointed,
            TrainingJobState::Running
                | TrainingJobState::Completed
                | TrainingJobState::Cancelled
                | TrainingJobState::Failed
        ) | (
            TrainingJobState::Interrupted,
            TrainingJobState::Running | TrainingJobState::Cancelled | TrainingJobState::Failed
        )
    )
}

pub(crate) fn validate_pretraining_parent_tx(
    tx: &rusqlite::Transaction<'_>,
    spec: &TrainingJobSpec,
    dimensions: &cogfabric_jev_model::joint_developer::JointDeveloperDimensions,
    pin: &PretrainingJobPin,
) -> Result<()> {
    ensure!(
        uuid::Uuid::parse_str(&pin.job_id).is_ok_and(|parsed| parsed.to_string() == pin.job_id)
            && is_sha256(&pin.artifact_sha256),
        "Invalid joint developer pretraining parent job pin"
    );
    let parent_job = read_job(tx, &pin.job_id)?
        .ok_or_else(|| anyhow::anyhow!("Unknown pretraining parent training job"))?;
    ensure!(
        parent_job.state == TrainingJobState::Completed,
        "Pretraining parent training job must be completed"
    );
    ensure!(
        parent_job.spec.format_version == 2
            && parent_job.spec.role == "pretraining"
            && parent_job.spec.capability == SOURCE_CONTINUATION_CAPABILITY
            && parent_job.spec.architecture_id == spec.architecture_id
            && parent_job.spec.architecture_revision == spec.architecture_revision
            && parent_job.spec.trainer_id == spec.trainer_id
            && parent_job.spec.trainer_revision == spec.trainer_revision,
        "Pretraining parent job does not match the child architecture or trainer contract"
    );
    let Some(TrainingJobConfig::SourceContinuation {
        dimensions: parent_dims,
        ..
    }) = parent_job.spec.trainer_config.as_ref()
    else {
        bail!("Pretraining parent job is not a source continuation run")
    };
    ensure!(
        parent_dims == dimensions,
        "Pretraining parent dimensions are incompatible with the child job"
    );
    let result_bytes = parent_job
        .result_json
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("Completed pretraining parent job has no result"))?
        .as_bytes();
    let result = crate::strict_json::value(result_bytes, MAX_JOB_RESULT_BYTES)?;
    ensure!(
        result
            .get("artifact_sha256")
            .and_then(serde_json::Value::as_str)
            == Some(pin.artifact_sha256.as_str()),
        "Pretraining parent artifact hash does not match the completed job result"
    );
    Ok(())
}

fn is_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

pub(super) fn read_job(db: &rusqlite::Connection, id: &str) -> Result<Option<TrainingJob>> {
    let raw: Option<TrainingJobRecord> = db.query_row(
        "SELECT spec_json,spec_sha256,state,revision,checkpoint_sha256,checkpoint_bytes,checkpoint_step,result_json,trainer_sha256,created,updated FROM training_jobs WHERE id=?1",[id],
        |row| Ok(TrainingJobRecord {
            spec_json: row.get(0)?,
            spec_sha256: row.get(1)?,
            state: row.get(2)?,
            revision: row.get(3)?,
            checkpoint_sha256: row.get(4)?,
            checkpoint_bytes: row.get(5)?,
            checkpoint_step: row.get(6)?,
            result_json: row.get(7)?,
            trainer_sha256: row.get(8)?,
            created: row.get(9)?,
            updated: row.get(10)?,
        })
    ).optional()?;
    raw.map(|record| {
        ensure!(
            sha256(record.spec_json.as_bytes()) == record.spec_sha256,
            "Training job spec checksum mismatch"
        );
        let spec: TrainingJobSpec = serde_json::from_str(&record.spec_json)?;
        spec.validate()?;
        let expert_requirement = db
            .query_row(
                "SELECT requirement_id,requirement_version,requirement_sha256,gap_task_id,gap_event_id,gap_checksum FROM training_job_expert_requirements WHERE job_id=?1",
                [id],
                |row| Ok(TrainingJobExpertRequirement {
                    requirement_id: row.get(0)?,
                    requirement_version: row.get(1)?,
                    requirement_sha256: row.get(2)?,
                    gap_task_id: row.get(3)?,
                    gap_event_id: row.get(4)?,
                    gap_checksum: row.get(5)?,
                }),
            )
            .optional()?;
        if let Some(pin) = &expert_requirement {
            let requirement = super::expert_requirements::read_requirement(db, &pin.requirement_id)?
                .ok_or_else(|| anyhow::anyhow!("Training job expert requirement is missing"))?;
            ensure!(
                pin.requirement_version == requirement.version
                    && pin.requirement_sha256 == requirement.requirement_sha256
                    && pin.gap_task_id == requirement.gap_task_id
                    && pin.gap_event_id == requirement.gap_event_id
                    && pin.gap_checksum == requirement.gap_checksum
                    && sha256(serde_json::to_string(&requirement.spec)?.as_bytes())
                        == record.spec_sha256,
                "Training job expert requirement provenance mismatch"
            );
        }
        Ok(TrainingJob {
            id: id.to_string(),
            spec,
            spec_sha256: record.spec_sha256,
            state: TrainingJobState::parse(&record.state)?,
            revision: u32::try_from(record.revision)?,
            checkpoint_sha256: record.checkpoint_sha256,
            checkpoint_bytes: record.checkpoint_bytes,
            checkpoint_step: record.checkpoint_step,
            result_json: record.result_json,
            trainer_sha256: record.trainer_sha256,
            expert_requirement,
            created: record.created,
            updated: record.updated,
        })
    })
    .transpose()
}

pub(super) fn insert_event(
    db: &rusqlite::Connection,
    id: &str,
    revision: u32,
    kind: &str,
    payload: serde_json::Value,
    timestamp: f64,
) -> Result<()> {
    let raw = serde_json::to_string(&payload)?;
    ensure!(raw.len() <= 4096, "Training event payload exceeds bound");
    db.execute("INSERT INTO training_job_events(job_id,revision,kind,payload_json,created) VALUES(?1,?2,?3,?4,?5)",params![id,revision,kind,raw,timestamp])?;
    Ok(())
}

fn ensure_real_directory(path: &Path) -> Result<()> {
    let metadata = fs::symlink_metadata(path)?;
    ensure!(
        metadata.is_dir() && !metadata.file_type().is_symlink(),
        "Checkpoint path must be a real directory"
    );
    ensure!(
        metadata.uid() == unsafe { libc::geteuid() } && metadata.mode() & 0o077 == 0,
        "Checkpoint directories must be private and owned by the current user"
    );
    Ok(())
}

fn publish_checkpoint(root: &Path, job_id: &str, digest: &str, bytes: &[u8]) -> Result<()> {
    publish_blob(root, job_id, digest, "ckpt", bytes)
}

fn publish_blob(
    root: &Path,
    job_id: &str,
    digest: &str,
    extension: &str,
    bytes: &[u8],
) -> Result<()> {
    ensure!(
        is_sha256(digest)
            && sha256(bytes) == digest
            && matches!(extension, "ckpt" | "artifact" | "evaluation"),
        "Training artifact content hash or type is invalid"
    );
    if !root.exists() {
        fs::DirBuilder::new().mode(0o700).create(root)?;
    }
    ensure_real_directory(root)?;
    let directory = root.join(job_id);
    if !directory.exists() {
        fs::DirBuilder::new().mode(0o700).create(&directory)?;
        fs::File::open(root)?.sync_all()?;
    }
    ensure_real_directory(&directory)?;
    fs::set_permissions(&directory, fs::Permissions::from_mode(0o700))?;
    let target = directory.join(format!("{digest}.{extension}"));
    if target.exists() {
        let old = crate::security::read_regular_bytes(&target, MAX_CHECKPOINT_BYTES)?;
        ensure!(
            sha256(&old) == digest && old == bytes,
            "Existing checkpoint content does not match its identity"
        );
        return Ok(());
    }
    check_training_artifact_quota(root, bytes.len() as u64)?;
    let temporary = directory.join(format!("{}.tmp", uuid::Uuid::new_v4()));
    let result = (|| -> Result<()> {
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW)
            .open(&temporary)?;
        use std::io::Write;
        file.write_all(bytes)?;
        file.sync_all()?;
        file.set_permissions(fs::Permissions::from_mode(0o400))?;
        file.sync_all()?;
        match fs::hard_link(&temporary, &target) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                let old = crate::security::read_regular_bytes(&target, MAX_CHECKPOINT_BYTES)?;
                ensure!(
                    sha256(&old) == digest && old == bytes,
                    "Training artifact publication race had conflicting content"
                );
            }
            Err(error) => return Err(error.into()),
        }
        fs::File::open(&directory)?.sync_all()?;
        Ok(())
    })();
    let _ = fs::remove_file(temporary);
    result
}

fn validate_runner_identity(trainer_id: &str, trainer_revision: &str) -> Result<()> {
    ensure!(
        (trainer_id == NOESIS_ROLE_TRAINER_ID
            && supports_noesis_single_role_revision(trainer_revision))
            || (trainer_id == NOESIS_GRAPH_PATH_TRAINER_ID
                && trainer_revision == NOESIS_GRAPH_PATH_TRAINER_REVISION)
            || (trainer_id == NOESIS_GRAPH_EXPLORER_TRAINER_ID
                && trainer_revision == NOESIS_GRAPH_EXPLORER_TRAINER_REVISION)
            || (trainer_id == NOESIS_GRAPH_VERIFIER_TRAINER_ID
                && trainer_revision == NOESIS_GRAPH_VERIFIER_TRAINER_REVISION)
            || (trainer_id == NOESIS_GRAPH_CRITIC_TRAINER_ID
                && trainer_revision == NOESIS_GRAPH_CRITIC_TRAINER_REVISION)
            || (trainer_id == NOESIS_WAYPOINT_PLANNER_TRAINER_ID
                && trainer_revision == NOESIS_WAYPOINT_PLANNER_TRAINER_REVISION)
            || (trainer_id == NOESIS_WAYPOINT_REFLECTOR_TRAINER_ID
                && trainer_revision == NOESIS_WAYPOINT_REFLECTOR_TRAINER_REVISION)
            || (trainer_id == PRAXIS_ORCHESTRATION_TRAINER_ID
                && trainer_revision == PRAXIS_ORCHESTRATION_TRAINER_REVISION)
            || (trainer_id == PRAXIS_MAZE_DISPATCH_TRAINER_ID
                && trainer_revision == PRAXIS_MAZE_DISPATCH_TRAINER_REVISION)
            || (trainer_id == PRAXIS_GRAPH_DISPATCH_TRAINER_ID
                && supports_praxis_graph_dispatch_revision(trainer_revision))
            || (trainer_id == JOINT_DEVELOPER_TRAINER_ID
                && trainer_revision == JOINT_DEVELOPER_TRAINER_REVISION),
        "Training runner identity is not in the reviewed native trainer set"
    );
    for (name, value, maximum) in [
        ("trainer id", trainer_id, 96),
        ("trainer revision", trainer_revision, 64),
    ] {
        ensure!(
            !value.trim().is_empty()
                && value.len() <= maximum
                && value
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || b"._-+/".contains(&byte)),
            "Invalid {name}"
        );
    }
    Ok(())
}

fn publish_runner(root: &Path, digest: &str, bytes: &[u8]) -> Result<PathBuf> {
    ensure!(
        is_sha256(digest)
            && sha256(bytes) == digest
            && !bytes.is_empty()
            && bytes.len() <= MAX_TRAINER_BINARY_BYTES
            && bytes.starts_with(b"\x7fELF"),
        "Training runner content identity is invalid"
    );
    if !root.exists() {
        fs::DirBuilder::new().mode(0o700).create(root)?;
    }
    ensure_real_directory(root)?;
    let target = root.join(format!("{digest}.runner"));
    if target.exists() {
        let old = crate::security::read_regular_bytes(&target, MAX_TRAINER_BINARY_BYTES)?;
        ensure!(
            sha256(&old) == digest && old == bytes,
            "Stored training runner is corrupt"
        );
        ensure_runner_mode(&target)?;
        return Ok(target);
    }
    check_runner_quota(root, bytes.len() as u64)?;
    let temporary = root.join(format!("{}.tmp", uuid::Uuid::new_v4()));
    let result = (|| -> Result<()> {
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o700)
            .custom_flags(libc::O_NOFOLLOW)
            .open(&temporary)?;
        use std::io::Write;
        file.write_all(bytes)?;
        file.sync_all()?;
        file.set_permissions(fs::Permissions::from_mode(0o500))?;
        file.sync_all()?;
        match fs::hard_link(&temporary, &target) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                let old = crate::security::read_regular_bytes(&target, MAX_TRAINER_BINARY_BYTES)?;
                ensure!(
                    sha256(&old) == digest && old == bytes,
                    "Training runner publication race had conflicting content"
                );
            }
            Err(error) => return Err(error.into()),
        }
        fs::File::open(root)?.sync_all()?;
        Ok(())
    })();
    let _ = fs::remove_file(temporary);
    result?;
    ensure_runner_mode(&target)?;
    Ok(target)
}

fn check_runner_quota(root: &Path, additional_bytes: u64) -> Result<()> {
    let mut total = 0u64;
    let mut entries = 0u64;
    for item in fs::read_dir(root)? {
        entries += 1;
        ensure!(
            entries <= MAX_TRAINER_REGISTRY_ENTRIES,
            "Training runner artifact count exceeds bound"
        );
        let path = item?.path();
        let metadata = fs::symlink_metadata(&path)?;
        ensure!(
            metadata.is_file() && !metadata.file_type().is_symlink(),
            "Unexpected entry in training runner storage"
        );
        total = total.saturating_add(metadata.len());
        ensure!(
            total <= MAX_TRAINER_REGISTRY_BYTES,
            "Training runner storage exceeds its byte ceiling"
        );
    }
    ensure!(
        total.saturating_add(additional_bytes) <= MAX_TRAINER_REGISTRY_BYTES,
        "Training runner storage capacity exhausted"
    );
    Ok(())
}

fn verify_runner(root: &Path, digest: &str, expected_bytes: u64) -> Result<PathBuf> {
    ensure!(is_sha256(digest), "Stored training runner hash is invalid");
    ensure_real_directory(root)?;
    let path = root.join(format!("{digest}.runner"));
    ensure_runner_mode(&path)?;
    let bytes = crate::security::read_regular_bytes(&path, MAX_TRAINER_BINARY_BYTES)?;
    ensure!(
        bytes.len() as u64 == expected_bytes
            && sha256(&bytes) == digest
            && bytes.starts_with(b"\x7fELF"),
        "Stored training runner failed integrity validation"
    );
    Ok(path)
}

fn ensure_runner_mode(path: &Path) -> Result<()> {
    let metadata = fs::symlink_metadata(path)?;
    ensure!(
        metadata.is_file()
            && !metadata.file_type().is_symlink()
            && metadata.uid() == unsafe { libc::geteuid() }
            && metadata.mode() & 0o077 == 0
            && metadata.mode() & 0o222 == 0
            && metadata.mode() & 0o111 != 0,
        "Training runner must be an owner-only executable owned by the current user"
    );
    Ok(())
}

fn check_training_artifact_quota(root: &Path, additional_bytes: u64) -> Result<()> {
    let mut total = 0u64;
    let mut entries = 0usize;
    for job in fs::read_dir(root)? {
        entries += 1;
        ensure!(
            entries <= MAX_TRAINING_JOBS as usize,
            "Training artifact directory count exceeds bound"
        );
        let job_path = job?.path();
        ensure_real_directory(&job_path)?;
        for artifact in fs::read_dir(job_path)? {
            entries += 1;
            ensure!(
                entries <= 65_536,
                "Training artifact inventory exceeds bound"
            );
            let path = artifact?.path();
            let metadata = fs::symlink_metadata(&path)?;
            ensure!(
                metadata.is_file() && !metadata.file_type().is_symlink(),
                "Unexpected entry in training artifact storage"
            );
            total = total.saturating_add(metadata.len());
            ensure!(
                total <= MAX_CHECKPOINT_TOTAL_BYTES,
                "Training artifact store exceeds its byte ceiling"
            );
        }
    }
    ensure!(
        total.saturating_add(additional_bytes) <= MAX_CHECKPOINT_TOTAL_BYTES,
        "Training artifact store capacity exhausted"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::{Command, Stdio};

    fn spec() -> TrainingJobSpec {
        TrainingJobSpec {
            format_version: 1,
            capability: "noesis.solver".into(),
            role: "solver".into(),
            architecture_id: "arche.graph_recurrent".into(),
            architecture_revision: "0.1.0".into(),
            trainer_id: "jev_lab.noesis_roles".into(),
            trainer_revision: NOESIS_ROLE_TRAINER_REVISION.into(),
            trainer_config: None,
            dataset_sha256: sha256(b"dataset"),
            train_split_sha256: sha256(b"train"),
            validation_split_sha256: sha256(b"validation"),
            test_split_sha256: sha256(b"test"),
            source: "authored-fixture".into(),
            license: "CC0".into(),
            seed: 7,
            max_epochs: 8,
            max_updates: 1000,
            max_trainable_parameters: 100_000,
            max_wall_seconds: 3600,
            max_cuda_vram_bytes: MAX_CUDA_VRAM_BYTES,
        }
    }

    #[test]
    fn legacy_joint_job_without_execution_field_keeps_its_immutable_digest() {
        use cogfabric_jev_model::joint_developer::JointDeveloperDimensions;

        let dimensions = JointDeveloperDimensions {
            encoder_width: 4,
            encoder_embedding_width: 2,
            encoder_hidden_width: 4,
            encoder_window: 16,
            praxis_hidden_width: 4,
            praxis_message_width: 1,
            praxis_actions: 2,
            noesis_candidate_width: 1,
            noesis_hidden_width: 4,
            noesis_message_width: 1,
            noesis_candidates: 2,
            decoder_conditioning_width: 4,
            decoder_hidden_width: 4,
            decoder_embedding_width: 2,
        };
        let mut legacy_spec = spec();
        legacy_spec.format_version = 2;
        legacy_spec.capability = "developer.agent".into();
        legacy_spec.role = "expert".into();
        legacy_spec.architecture_id = JOINT_DEVELOPER_ARCHITECTURE_ID.into();
        legacy_spec.architecture_revision = JOINT_DEVELOPER_ARCHITECTURE_REVISION.into();
        legacy_spec.trainer_id = JOINT_DEVELOPER_TRAINER_ID.into();
        legacy_spec.trainer_revision = JOINT_DEVELOPER_TRAINER_REVISION.into();
        legacy_spec.max_epochs = 1;
        legacy_spec.max_updates = 1;
        legacy_spec.max_cuda_vram_bytes = 0;
        legacy_spec.max_trainable_parameters =
            joint_developer_parameter_count(&dimensions).unwrap() as u32;
        legacy_spec.trainer_config = Some(TrainingJobConfig::JointDeveloperEpisodes {
            train_episodes: 1,
            validation_episodes: 1,
            test_episodes: 1,
            learning_rate_micros: 10_000,
            max_episode_context_bytes: 4096,
            max_episode_target_bytes: 1024,
            gradient_accumulation: 1,
            micro_batch_size: 1,
            dimensions,
            execution: JointDeveloperExecutionSettings::default(),
            parent_candidates: Vec::new(),
            pretraining_parent: None,
        });
        let store = Store::in_memory().unwrap();
        let created = store.create_training_job(legacy_spec).unwrap();

        // This is the exact struct-order JSON produced before the execution
        // field existed; default execution settings remain omitted.
        let old_json = serde_json::to_string(&created.spec).unwrap();
        assert!(!old_json.contains("\"execution\""));
        let old_digest = sha256(old_json.as_bytes());
        {
            let connection = store.lock().unwrap();
            connection
                .execute_batch(
                    "DROP TRIGGER training_jobs_identity_immutable; DROP TRIGGER training_jobs_revision_guard;",
                )
                .unwrap();
            connection
                .execute(
                    "UPDATE training_jobs SET spec_json=?1,spec_sha256=?2 WHERE id=?3",
                    rusqlite::params![old_json, old_digest, created.id],
                )
                .unwrap();
        }

        let recovered = store.training_job(&created.id).unwrap();
        assert_eq!(recovered.spec_sha256, old_digest);
        assert_eq!(
            serde_json::to_string(&recovered.spec).unwrap(),
            old_json,
            "legacy default execution must remain omitted when canonicalized"
        );
    }

    #[test]
    fn background_worker_scan_includes_old_jobs_after_more_than_operator_page_size() {
        let store = Store::in_memory().unwrap();
        let oldest = store.create_training_job(spec()).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(2));
        for _ in 0..256 {
            store.create_training_job(spec()).unwrap();
        }

        let queued = store.training_jobs_for_worker().unwrap();
        assert_eq!(queued.len(), 257);
        assert_eq!(
            queued.first().map(|job| job.id.as_str()),
            Some(oldest.id.as_str())
        );
        assert!(queued.last().unwrap().created >= queued[0].created);
    }

    fn result_fixture() -> (TrainingResult, Vec<u8>, Vec<u8>) {
        let artifact = b"trained model checkpoint artifact".to_vec();
        let evaluation = serde_json::to_vec(&serde_json::json!({
            "evaluator_id": "heldout.fixed.v1",
            "held_out_examples": 12,
            "metric_name": "success_rate",
            "metric_value": 0.5
        }))
        .unwrap();
        let result = TrainingResult {
            artifact_sha256: sha256(&artifact),
            artifact_bytes: artifact.len() as u64,
            evaluation_sha256: sha256(&evaluation),
            evaluation_bytes: evaluation.len() as u64,
            evaluator_id: "heldout.fixed.v1".into(),
            held_out_examples: 12,
            metric_name: "success_rate".into(),
            metric_value: 0.5,
        };
        (result, artifact, evaluation)
    }

    fn assert_committed_transition_survives_child_death(
        action: &'static str,
        test_name: &'static str,
        expected_state: TrainingJobState,
        event_kind: &'static str,
    ) {
        const CHILD_DB: &str = "CGF_TEST_TRANSITION_CHILD_DB";
        const CHILD_JOB: &str = "CGF_TEST_TRANSITION_CHILD_JOB";
        const CHILD_ROOT: &str = "CGF_TEST_TRANSITION_CHILD_ROOT";
        const CHILD_ACTION: &str = "CGF_TEST_TRANSITION_CHILD_ACTION";
        const BARRIER: &str = "CGF_TEST_TRAINING_TRANSITION_COMMIT_BARRIER";

        if let Some(database) = std::env::var_os(CHILD_DB) {
            let id = std::env::var(CHILD_JOB).unwrap();
            let checkpoint_root = PathBuf::from(std::env::var_os(CHILD_ROOT).unwrap());
            let store = Store::open(&PathBuf::from(database)).unwrap();
            let job = store.training_job(&id).unwrap();
            match std::env::var(CHILD_ACTION).unwrap().as_str() {
                "start" => {
                    store
                        .start_training_job(&id, job.revision, &checkpoint_root)
                        .unwrap();
                }
                "cancel" => {
                    store.cancel_training_job(&id, job.revision).unwrap();
                }
                "fail" => {
                    store
                        .fail_training_job(&id, job.revision, "test_failure")
                        .unwrap();
                }
                "interrupt" => {
                    store.interrupt_training_job(&id, job.revision).unwrap();
                }
                "resume" => {
                    store
                        .start_training_job(&id, job.revision, &checkpoint_root)
                        .unwrap();
                }
                other => panic!("unknown child transition action: {other}"),
            }
            panic!("committed transition barrier did not stop the child");
        }

        let root = std::env::temp_dir().join(format!(
            "training-transition-crash-{}",
            uuid::Uuid::new_v4()
        ));
        fs::create_dir(&root).unwrap();
        let database = root.join("fabric.sqlite3");
        let checkpoint_root = root.join("training-checkpoints");
        let store = Store::open(&database).unwrap();
        let mut job = store.create_training_job(spec()).unwrap();
        if matches!(action, "fail" | "interrupt") {
            job = store
                .start_training_job(&job.id, job.revision, &checkpoint_root)
                .unwrap();
            assert_eq!(job.state, TrainingJobState::Running);
        } else if action == "resume" {
            job = store
                .start_training_job(&job.id, job.revision, &checkpoint_root)
                .unwrap();
            job = store
                .checkpoint_training_job(
                    &job.id,
                    job.revision,
                    1,
                    b"checkpoint retained across resume",
                    &checkpoint_root,
                )
                .unwrap();
            assert_eq!(job.state, TrainingJobState::Checkpointed);
            assert_eq!(job.checkpoint_step, Some(1));
        }
        drop(store);

        let marker = root.join("transition-committed");
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args([test_name, "--nocapture"])
            .env(CHILD_DB, &database)
            .env(CHILD_JOB, &job.id)
            .env(CHILD_ROOT, &checkpoint_root)
            .env(CHILD_ACTION, action)
            .env(BARRIER, &marker)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        loop {
            match child.try_wait() {
                Ok(None) if marker.exists() => break,
                Ok(None) if std::time::Instant::now() < deadline => {
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                Ok(None) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    panic!("timed out waiting for committed transition barrier");
                }
                Ok(Some(status)) => {
                    panic!("transition child exited before commit barrier: {status}")
                }
                Err(error) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    panic!("failed to inspect transition child: {error}");
                }
            }
        }
        child.kill().unwrap();
        assert!(!child.wait().unwrap().success());

        let store = Store::open(&database).unwrap();
        let committed = store.training_job(&job.id).unwrap();
        assert_eq!(committed.revision, job.revision + 1);
        assert_eq!(committed.state, expected_state);
        assert_eq!(committed.checkpoint_sha256, job.checkpoint_sha256);
        assert_eq!(committed.checkpoint_bytes, job.checkpoint_bytes);
        assert_eq!(committed.checkpoint_step, job.checkpoint_step);
        let events = store.training_job_events(&job.id).unwrap();
        assert_eq!(
            events
                .iter()
                .filter(|event| event.kind == event_kind)
                .count(),
            1
        );

        let retry = match action {
            "start" => store.start_training_job(&job.id, job.revision, &checkpoint_root),
            "cancel" => store.cancel_training_job(&job.id, job.revision),
            "fail" => store.fail_training_job(&job.id, job.revision, "test_failure"),
            "interrupt" => store.interrupt_training_job(&job.id, job.revision),
            "resume" => store.start_training_job(&job.id, job.revision, &checkpoint_root),
            _ => unreachable!(),
        };
        assert!(retry.is_err());
        let unchanged = store.training_job(&job.id).unwrap();
        assert_eq!(unchanged.revision, committed.revision);
        assert_eq!(unchanged.state, expected_state);
        assert_eq!(
            store
                .training_job_events(&job.id)
                .unwrap()
                .iter()
                .filter(|event| event.kind == event_kind)
                .count(),
            1
        );
        drop(store);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn process_death_after_training_start_commit_keeps_one_started_event() {
        assert_committed_transition_survives_child_death(
            "start",
            "process_death_after_training_start_commit_keeps_one_started_event",
            TrainingJobState::Running,
            "started",
        );
    }

    #[test]
    fn process_death_after_training_cancel_commit_keeps_one_cancelled_event() {
        assert_committed_transition_survives_child_death(
            "cancel",
            "process_death_after_training_cancel_commit_keeps_one_cancelled_event",
            TrainingJobState::Cancelled,
            "cancelled",
        );
    }

    #[test]
    fn process_death_after_training_failure_commit_keeps_one_failed_event() {
        assert_committed_transition_survives_child_death(
            "fail",
            "process_death_after_training_failure_commit_keeps_one_failed_event",
            TrainingJobState::Failed,
            "failed",
        );
    }

    #[test]
    fn process_death_after_training_interrupt_commit_keeps_one_interrupted_event() {
        assert_committed_transition_survives_child_death(
            "interrupt",
            "process_death_after_training_interrupt_commit_keeps_one_interrupted_event",
            TrainingJobState::Interrupted,
            "interrupted",
        );
    }

    #[test]
    fn process_death_after_training_resume_commit_keeps_checkpoint_pin() {
        assert_committed_transition_survives_child_death(
            "resume",
            "process_death_after_training_resume_commit_keeps_checkpoint_pin",
            TrainingJobState::Running,
            "resumed",
        );
    }

    #[test]
    fn process_death_after_orphan_recovery_commit_keeps_one_interrupted_event() {
        const CHILD_DB: &str = "CGF_TEST_ORPHAN_TRANSITION_CHILD_DB";
        const CHILD_JOB: &str = "CGF_TEST_ORPHAN_TRANSITION_CHILD_JOB";
        const CHILD_LEASE: &str = "CGF_TEST_ORPHAN_TRANSITION_CHILD_LEASE";
        const BARRIER: &str = "CGF_TEST_TRAINING_TRANSITION_COMMIT_BARRIER";

        if let Some(database) = std::env::var_os(CHILD_DB) {
            let id = std::env::var(CHILD_JOB).unwrap();
            let lease_path = PathBuf::from(std::env::var_os(CHILD_LEASE).unwrap());
            let _lease =
                crate::training_supervisor::TrainingRunLease::acquire(&lease_path, false).unwrap();
            let store = Store::open(&PathBuf::from(database)).unwrap();
            let running = store.training_job(&id).unwrap();
            store
                .recover_orphaned_training_job(&id, running.revision)
                .unwrap();
            panic!("orphan recovery commit barrier did not stop the child");
        }

        let root = std::env::temp_dir().join(format!(
            "training-orphan-transition-crash-{}",
            uuid::Uuid::new_v4()
        ));
        fs::DirBuilder::new()
            .mode(0o700)
            .recursive(true)
            .create(&root)
            .unwrap();
        let database = root.join("fabric.sqlite3");
        let runner_root = root.join("training-runners");
        fs::DirBuilder::new()
            .mode(0o700)
            .create(&runner_root)
            .unwrap();
        let store = Store::open(&database).unwrap();
        let runner = store
            .register_training_runner(
                NOESIS_ROLE_TRAINER_ID,
                NOESIS_ROLE_TRAINER_REVISION,
                b"\x7fELF-orphan-recovery-commit-test",
                &runner_root,
            )
            .unwrap();
        let job_spec = TrainingJobSpec {
            format_version: 2,
            capability: "noesis.solver.orphan_recovery_test".into(),
            role: "solver".into(),
            architecture_id: NOESIS_ROLE_ARCHITECTURE_ID.into(),
            architecture_revision: "2".into(),
            trainer_config: Some(TrainingJobConfig::NoesisRoles {
                train_instances: 8,
                validation_instances: 4,
                test_instances: 4,
                learning_rate_micros: 1_000,
            }),
            max_epochs: 2,
            max_updates: 16,
            max_trainable_parameters: NOESIS_ROLE_PARAMETER_COUNT,
            max_cuda_vram_bytes: 0,
            ..spec()
        };
        let job = store.create_training_job(job_spec).unwrap();
        let running = store
            .start_training_job_with_runner(&job.id, job.revision, &runner.sha256)
            .unwrap();
        assert_eq!(running.state, TrainingJobState::Running);
        let run_directory = root.join("training-runs").join(&job.id);
        fs::DirBuilder::new()
            .mode(0o700)
            .recursive(true)
            .create(&run_directory)
            .unwrap();
        let lease_path = run_directory.join("runner.lock");
        drop(crate::training_supervisor::TrainingRunLease::acquire(&lease_path, true).unwrap());
        drop(store);

        let marker = root.join("orphan-recovery-committed");
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args([
                "process_death_after_orphan_recovery_commit_keeps_one_interrupted_event",
                "--nocapture",
            ])
            .env(CHILD_DB, &database)
            .env(CHILD_JOB, &job.id)
            .env(CHILD_LEASE, &lease_path)
            .env(BARRIER, &marker)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        loop {
            match child.try_wait() {
                Ok(None) if marker.exists() => break,
                Ok(None) if std::time::Instant::now() < deadline => {
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                Ok(None) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    panic!("timed out waiting for committed orphan recovery");
                }
                Ok(Some(status)) => {
                    panic!("orphan recovery child exited before commit barrier: {status}")
                }
                Err(error) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    panic!("failed to inspect orphan recovery child: {error}");
                }
            }
        }
        child.kill().unwrap();
        assert!(!child.wait().unwrap().success());

        let store = Store::open(&database).unwrap();
        let recovered = store.training_job(&job.id).unwrap();
        assert_eq!(recovered.state, TrainingJobState::Interrupted);
        assert_eq!(recovered.revision, running.revision + 1);
        let events = store.training_job_events(&job.id).unwrap();
        let interrupted = events
            .iter()
            .filter(|event| event.kind == "interrupted")
            .collect::<Vec<_>>();
        assert_eq!(interrupted.len(), 1);
        assert_eq!(
            interrupted[0].payload,
            serde_json::json!({
                "orphan_recovered":true,
                "lease":"released",
                "recovery_required":true
            })
        );
        assert!(store
            .recover_orphaned_training_job(&job.id, running.revision)
            .is_err());
        assert_eq!(
            store.training_job_events(&job.id).unwrap().len(),
            events.len()
        );
        let released =
            crate::training_supervisor::TrainingRunLease::acquire(&lease_path, false).unwrap();
        drop(released);
        drop(store);
        fs::remove_dir_all(root).unwrap();
    }

    fn noesis_pair_spec() -> TrainingJobSpec {
        TrainingJobSpec {
            format_version: 2,
            capability: "noesis.solver_critic_pair.maze4x4.v1".into(),
            role: "solver_critic_pair".into(),
            architecture_id: NOESIS_ROLE_ARCHITECTURE_ID.into(),
            architecture_revision: "2".into(),
            trainer_id: NOESIS_ROLE_TRAINER_ID.into(),
            trainer_revision: NOESIS_ROLE_TRAINER_REVISION.into(),
            trainer_config: Some(TrainingJobConfig::NoesisSolverCriticPair {
                train_instances: 8,
                validation_instances: 4,
                test_instances: 4,
                learning_rate_micros: 1_000,
                pair_run_sha256: "e".repeat(64),
                teacher_model_sha256: "f".repeat(64),
            }),
            dataset_sha256: sha256(b"pair-dataset"),
            train_split_sha256: sha256(b"pair-train"),
            validation_split_sha256: sha256(b"pair-validation"),
            test_split_sha256: sha256(b"pair-test"),
            source: "authored-fixture".into(),
            license: "CC0".into(),
            seed: 7,
            max_epochs: 2,
            max_updates: 48,
            max_trainable_parameters: NOESIS_PAIR_PARAMETER_COUNT,
            max_wall_seconds: 3600,
            max_cuda_vram_bytes: 0,
        }
    }

    fn noesis_graph_path_spec() -> TrainingJobSpec {
        TrainingJobSpec {
            format_version: 2,
            capability: "path.solve".into(),
            role: "solver".into(),
            architecture_id: NOESIS_ROLE_ARCHITECTURE_ID.into(),
            architecture_revision: "2".into(),
            trainer_id: NOESIS_GRAPH_PATH_TRAINER_ID.into(),
            trainer_revision: NOESIS_GRAPH_PATH_TRAINER_REVISION.into(),
            trainer_config: Some(TrainingJobConfig::NoesisGraphPath {
                train_graphs: 8,
                validation_graphs: 4,
                test_graphs: 4,
                learning_rate_micros: 1_000,
                task_schema_id: NOESIS_GRAPH_PATH_SCHEMA_ID.into(),
            }),
            dataset_sha256: sha256(b"graph-dataset"),
            train_split_sha256: sha256(b"graph-train"),
            validation_split_sha256: sha256(b"graph-validation"),
            test_split_sha256: sha256(b"graph-test"),
            source: "authored-fixture".into(),
            license: "CC0".into(),
            seed: 48127,
            max_epochs: 2,
            max_updates: 16,
            max_trainable_parameters: NOESIS_GRAPH_PATH_PARAMETER_COUNT,
            max_wall_seconds: 3600,
            max_cuda_vram_bytes: 0,
        }
    }

    fn noesis_graph_critic_spec() -> TrainingJobSpec {
        TrainingJobSpec {
            format_version: 2,
            capability: "path.critic".into(),
            role: "critic".into(),
            architecture_id: NOESIS_ROLE_ARCHITECTURE_ID.into(),
            architecture_revision: "2".into(),
            trainer_id: NOESIS_GRAPH_CRITIC_TRAINER_ID.into(),
            trainer_revision: NOESIS_GRAPH_CRITIC_TRAINER_REVISION.into(),
            trainer_config: Some(TrainingJobConfig::NoesisGraphCritic {
                train_graphs: 8,
                validation_graphs: 4,
                test_graphs: 4,
                learning_rate_micros: 1_000,
                task_schema_id: NOESIS_GRAPH_CRITIC_SCHEMA_ID.into(),
            }),
            dataset_sha256: sha256(b"graph-critic-dataset"),
            train_split_sha256: sha256(b"graph-critic-train"),
            validation_split_sha256: sha256(b"graph-critic-validation"),
            test_split_sha256: sha256(b"graph-critic-test"),
            source: "authored-fixture".into(),
            license: "CC0".into(),
            seed: 48128,
            max_epochs: 2,
            max_updates: 64,
            max_trainable_parameters: NOESIS_GRAPH_CRITIC_PARAMETER_COUNT,
            max_wall_seconds: 3600,
            max_cuda_vram_bytes: 0,
        }
    }

    fn noesis_waypoint_planner_spec() -> TrainingJobSpec {
        TrainingJobSpec {
            format_version: 2,
            capability: "waypoint.plan".into(),
            role: "planner".into(),
            architecture_id: NOESIS_ROLE_ARCHITECTURE_ID.into(),
            architecture_revision: "2".into(),
            trainer_id: NOESIS_WAYPOINT_PLANNER_TRAINER_ID.into(),
            trainer_revision: NOESIS_WAYPOINT_PLANNER_TRAINER_REVISION.into(),
            trainer_config: Some(TrainingJobConfig::NoesisWaypointPlan {
                train_mazes: 16,
                validation_mazes: 8,
                test_mazes: 8,
                learning_rate_micros: 1_000,
                task_schema_id: NOESIS_WAYPOINT_PLANNER_SCHEMA_ID.into(),
            }),
            dataset_sha256: sha256(b"waypoint-planner-dataset"),
            train_split_sha256: sha256(b"waypoint-planner-train"),
            validation_split_sha256: sha256(b"waypoint-planner-validation"),
            test_split_sha256: sha256(b"waypoint-planner-test"),
            source: "authored-fixture".into(),
            license: "CC0".into(),
            seed: 17,
            max_epochs: 1,
            max_updates: 16,
            max_trainable_parameters: NOESIS_WAYPOINT_PLANNER_PARAMETER_COUNT,
            max_wall_seconds: 3600,
            max_cuda_vram_bytes: 0,
        }
    }

    fn noesis_waypoint_reflector_spec() -> TrainingJobSpec {
        TrainingJobSpec {
            format_version: 2,
            capability: "waypoint.reflect".into(),
            role: "reflector".into(),
            architecture_id: NOESIS_ROLE_ARCHITECTURE_ID.into(),
            architecture_revision: "2".into(),
            trainer_id: NOESIS_WAYPOINT_REFLECTOR_TRAINER_ID.into(),
            trainer_revision: NOESIS_WAYPOINT_REFLECTOR_TRAINER_REVISION.into(),
            trainer_config: Some(TrainingJobConfig::NoesisWaypointReflect {
                train_mazes: 16,
                validation_mazes: 8,
                test_mazes: 8,
                learning_rate_micros: 1_000,
                task_schema_id: NOESIS_WAYPOINT_REFLECTOR_SCHEMA_ID.into(),
            }),
            dataset_sha256: sha256(b"waypoint-reflector-dataset"),
            train_split_sha256: sha256(b"waypoint-reflector-train"),
            validation_split_sha256: sha256(b"waypoint-reflector-validation"),
            test_split_sha256: sha256(b"waypoint-reflector-test"),
            source: "authored-fixture".into(),
            license: "CC0".into(),
            seed: 17,
            max_epochs: 1,
            max_updates: 64,
            max_trainable_parameters: NOESIS_WAYPOINT_REFLECTOR_PARAMETER_COUNT,
            max_wall_seconds: 3600,
            max_cuda_vram_bytes: 0,
        }
    }

    #[test]
    fn paired_noesis_job_pins_lineage_and_requires_combined_cpu_budgets() {
        let pair = noesis_pair_spec();
        pair.validate().unwrap();
        let mut bad = pair.clone();
        bad.max_updates = 47;
        assert!(bad.validate().is_err());
        let mut bad = pair.clone();
        bad.max_trainable_parameters = NOESIS_ROLE_PARAMETER_COUNT;
        assert!(bad.validate().is_err());
        let mut bad = pair.clone();
        if let Some(TrainingJobConfig::NoesisSolverCriticPair {
            pair_run_sha256, ..
        }) = bad.trainer_config.as_mut()
        {
            pair_run_sha256.pop();
        }
        assert!(bad.validate().is_err());
        let mut bad = pair;
        bad.max_cuda_vram_bytes = 1;
        assert!(bad.validate().is_err());
    }

    #[test]
    fn graph_path_job_pins_capability_schema_dimensions_and_update_budget() {
        let graph = noesis_graph_path_spec();
        graph.validate().unwrap();
        validate_runner_identity(
            NOESIS_GRAPH_PATH_TRAINER_ID,
            NOESIS_GRAPH_PATH_TRAINER_REVISION,
        )
        .unwrap();
        assert!(validate_runner_identity(NOESIS_GRAPH_PATH_TRAINER_ID, "0.1.1").is_err());
        let mut bad = graph.clone();
        bad.capability = "maze.solve".into();
        assert!(bad.validate().is_err());
        let mut bad = graph.clone();
        if let Some(TrainingJobConfig::NoesisGraphPath { task_schema_id, .. }) =
            bad.trainer_config.as_mut()
        {
            task_schema_id.push_str("-other");
        }
        assert!(bad.validate().is_err());
        let mut bad = graph.clone();
        bad.max_updates = 15;
        assert!(bad.validate().is_err());
        let mut bad = graph;
        bad.max_cuda_vram_bytes = 1;
        assert!(bad.validate().is_err());
    }

    #[test]
    fn graph_explorer_job_pins_its_distinct_capability_schema_and_budget() {
        let mut explorer = noesis_graph_path_spec();
        explorer.capability = "path.explore".into();
        explorer.role = "explorer".into();
        explorer.trainer_id = NOESIS_GRAPH_EXPLORER_TRAINER_ID.into();
        explorer.trainer_revision = NOESIS_GRAPH_EXPLORER_TRAINER_REVISION.into();
        explorer.max_trainable_parameters = NOESIS_GRAPH_EXPLORER_PARAMETER_COUNT;
        if let Some(TrainingJobConfig::NoesisGraphPath { task_schema_id, .. }) =
            explorer.trainer_config.as_mut()
        {
            *task_schema_id = NOESIS_GRAPH_EXPLORER_SCHEMA_ID.into();
        }
        explorer.validate().unwrap();
        validate_runner_identity(
            NOESIS_GRAPH_EXPLORER_TRAINER_ID,
            NOESIS_GRAPH_EXPLORER_TRAINER_REVISION,
        )
        .unwrap();

        let mut bad = explorer.clone();
        bad.capability = "path.solve".into();
        assert!(bad.validate().is_err());
        let mut bad = explorer;
        bad.max_updates = 15;
        assert!(bad.validate().is_err());
    }

    #[test]
    fn graph_verifier_job_pins_advisory_schema_role_and_budget() {
        let mut verifier = noesis_graph_path_spec();
        verifier.capability = "path.assess".into();
        verifier.role = "verifier".into();
        verifier.trainer_id = NOESIS_GRAPH_VERIFIER_TRAINER_ID.into();
        verifier.trainer_revision = NOESIS_GRAPH_VERIFIER_TRAINER_REVISION.into();
        verifier.max_trainable_parameters = NOESIS_GRAPH_VERIFIER_PARAMETER_COUNT;
        if let Some(TrainingJobConfig::NoesisGraphPath { task_schema_id, .. }) =
            verifier.trainer_config.as_mut()
        {
            *task_schema_id = NOESIS_GRAPH_VERIFIER_SCHEMA_ID.into();
        }
        verifier.validate().unwrap();
        validate_runner_identity(
            NOESIS_GRAPH_VERIFIER_TRAINER_ID,
            NOESIS_GRAPH_VERIFIER_TRAINER_REVISION,
        )
        .unwrap();

        let mut wrong_role = verifier.clone();
        wrong_role.role = "explorer".into();
        assert!(wrong_role.validate().is_err());
        let mut wrong_schema = verifier.clone();
        if let Some(TrainingJobConfig::NoesisGraphPath { task_schema_id, .. }) =
            wrong_schema.trainer_config.as_mut()
        {
            *task_schema_id = NOESIS_GRAPH_EXPLORER_SCHEMA_ID.into();
        }
        assert!(wrong_schema.validate().is_err());
        let mut wrong_capability = verifier;
        wrong_capability.capability = "path.solve".into();
        assert!(wrong_capability.validate().is_err());
    }

    #[test]
    fn graph_critic_job_pins_role_schema_four_examples_per_graph_and_cpu_budget() {
        let critic = noesis_graph_critic_spec();
        critic.validate().unwrap();
        validate_runner_identity(
            NOESIS_GRAPH_CRITIC_TRAINER_ID,
            NOESIS_GRAPH_CRITIC_TRAINER_REVISION,
        )
        .unwrap();
        assert!(validate_runner_identity(NOESIS_GRAPH_CRITIC_TRAINER_ID, "0.1.0").is_err());

        let mut bad = critic.clone();
        bad.capability = "path.solve".into();
        assert!(bad.validate().is_err());
        let mut bad = critic.clone();
        if let Some(TrainingJobConfig::NoesisGraphCritic { task_schema_id, .. }) =
            bad.trainer_config.as_mut()
        {
            task_schema_id.push_str("-other");
        }
        assert!(bad.validate().is_err());
        let mut bad = critic.clone();
        bad.max_updates = 63;
        assert!(bad.validate().is_err());
        let mut bad = critic.clone();
        bad.max_trainable_parameters -= 1;
        assert!(bad.validate().is_err());
        let mut bad = critic;
        bad.max_cuda_vram_bytes = 1;
        assert!(bad.validate().is_err());
    }

    #[test]
    fn waypoint_planner_job_pins_schema_dataset_sizes_and_cpu_budget() {
        let planner = noesis_waypoint_planner_spec();
        planner.validate().unwrap();
        validate_runner_identity(
            NOESIS_WAYPOINT_PLANNER_TRAINER_ID,
            NOESIS_WAYPOINT_PLANNER_TRAINER_REVISION,
        )
        .unwrap();
        let mut bad = planner.clone();
        bad.capability = "path.solve".into();
        assert!(bad.validate().is_err());
        let mut bad = planner.clone();
        if let Some(TrainingJobConfig::NoesisWaypointPlan { task_schema_id, .. }) =
            bad.trainer_config.as_mut()
        {
            task_schema_id.push_str("-other");
        }
        assert!(bad.validate().is_err());
        let mut bad = planner.clone();
        bad.max_updates = 15;
        assert!(bad.validate().is_err());
        let mut bad = planner.clone();
        bad.max_trainable_parameters -= 1;
        assert!(bad.validate().is_err());
        let mut bad = planner;
        bad.max_cuda_vram_bytes = 1;
        assert!(bad.validate().is_err());
    }

    #[test]
    fn waypoint_reflector_job_pins_four_candidate_updates_schema_and_cpu_budget() {
        let reflector = noesis_waypoint_reflector_spec();
        reflector.validate().unwrap();
        validate_runner_identity(
            NOESIS_WAYPOINT_REFLECTOR_TRAINER_ID,
            NOESIS_WAYPOINT_REFLECTOR_TRAINER_REVISION,
        )
        .unwrap();
        let mut bad = reflector.clone();
        bad.max_updates = 63;
        assert!(bad.validate().is_err());
        let mut bad = reflector.clone();
        bad.capability = "waypoint.plan".into();
        assert!(bad.validate().is_err());
        let mut bad = reflector.clone();
        if let Some(TrainingJobConfig::NoesisWaypointReflect { task_schema_id, .. }) =
            bad.trainer_config.as_mut()
        {
            task_schema_id.push_str("-other");
        }
        assert!(bad.validate().is_err());
        let mut bad = reflector.clone();
        bad.max_trainable_parameters -= 1;
        assert!(bad.validate().is_err());
        let mut bad = reflector;
        bad.max_cuda_vram_bytes = 1;
        assert!(bad.validate().is_err());
    }

    #[test]
    fn legacy_noesis_format_two_single_role_jobs_remain_valid_but_pairs_require_current_revision() {
        let mut legacy_single = noesis_pair_spec();
        legacy_single.role = "critic".into();
        legacy_single.trainer_revision = NOESIS_LEGACY_TRAINER_REVISION.into();
        legacy_single.trainer_config = Some(TrainingJobConfig::NoesisRoles {
            train_instances: 8,
            validation_instances: 4,
            test_instances: 4,
            learning_rate_micros: 1_000,
        });
        legacy_single.max_updates = 32;
        legacy_single.max_trainable_parameters = NOESIS_ROLE_PARAMETER_COUNT;
        legacy_single.validate().unwrap();

        let mut legacy_pair = noesis_pair_spec();
        legacy_pair.trainer_revision = NOESIS_LEGACY_TRAINER_REVISION.into();
        assert!(legacy_pair.validate().is_err());
        assert!(supports_noesis_single_role_revision(
            NOESIS_LEGACY_TRAINER_REVISION
        ));
        assert!(supports_noesis_single_role_revision(
            NOESIS_ROLE_TRAINER_REVISION
        ));
    }

    #[test]
    fn lifecycle_persists_checkpoints_and_requires_explicit_verified_resume() {
        let store = Store::in_memory().unwrap();
        let root = std::env::temp_dir().join(format!("training-jobs-{}", uuid::Uuid::new_v4()));
        let job = store.create_training_job(spec()).unwrap();
        assert_eq!(job.state, TrainingJobState::Queued);
        let running = store
            .start_training_job(&job.id, job.revision, &root)
            .unwrap();
        let checkpoint = b"deterministic native checkpoint";
        let saved = store
            .checkpoint_training_job(&job.id, running.revision, 5, checkpoint, &root)
            .unwrap();
        assert_eq!(saved.state, TrainingJobState::Checkpointed);
        assert_eq!(
            store.read_training_checkpoint(&saved, &root).unwrap(),
            checkpoint
        );
        let resumed = store
            .start_training_job(&saved.id, saved.revision, &root)
            .unwrap();
        assert_eq!(resumed.state, TrainingJobState::Running);
        let artifact = b"trained model checkpoint artifact";
        let evaluation = serde_json::to_vec(&serde_json::json!({"evaluator_id":"heldout.fixed.v1","held_out_examples":12,"metric_name":"success_rate","metric_value":0.5})).unwrap();
        let result = TrainingResult {
            artifact_sha256: sha256(artifact),
            artifact_bytes: artifact.len() as u64,
            evaluation_sha256: sha256(&evaluation),
            evaluation_bytes: evaluation.len() as u64,
            evaluator_id: "heldout.fixed.v1".into(),
            held_out_examples: 12,
            metric_name: "success_rate".into(),
            metric_value: 0.5,
        };
        let completed = store
            .finish_training_job(
                &resumed.id,
                resumed.revision,
                result,
                artifact,
                &evaluation,
                &root,
            )
            .unwrap();
        assert_eq!(completed.state, TrainingJobState::Completed);
        assert_eq!(
            store
                .read_training_job_blob(&completed, "artifact", &root)
                .unwrap(),
            artifact
        );
        assert_eq!(
            store
                .read_training_job_blob(&completed, "evaluation", &root)
                .unwrap(),
            evaluation
        );
        assert_eq!(store.training_job_events(&completed.id).unwrap().len(), 5);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn transitions_are_revision_checked_bounded_and_operator_only() {
        let store = Store::in_memory().unwrap();
        let job = store.create_training_job(spec()).unwrap();
        assert!(store
            .start_training_job(&job.id, 4, Path::new("/tmp/no-checkpoint"))
            .is_err());
        assert!(TrainingJobSpec {
            max_cuda_vram_bytes: MAX_CUDA_VRAM_BYTES + 1,
            ..spec()
        }
        .validate()
        .is_err());
        assert!(TrainingJobSpec {
            train_split_sha256: spec().validation_split_sha256,
            ..spec()
        }
        .validate()
        .is_err());
        assert!(!allowed_transition(
            &TrainingJobState::Completed,
            &TrainingJobState::Running
        ));
        let cancelled = store.cancel_training_job(&job.id, job.revision).unwrap();
        assert_eq!(cancelled.state, TrainingJobState::Cancelled);
        assert!(store
            .cancel_training_job(&job.id, cancelled.revision)
            .is_err());
    }

    #[test]
    fn noesis_job_format_pins_runner_configuration_and_optimizer_budget() {
        let valid = TrainingJobSpec {
            format_version: 2,
            role: "solver".into(),
            architecture_id: NOESIS_ROLE_ARCHITECTURE_ID.into(),
            architecture_revision: "2".into(),
            trainer_config: Some(TrainingJobConfig::NoesisRoles {
                train_instances: 8,
                validation_instances: 4,
                test_instances: 4,
                learning_rate_micros: 1_000,
            }),
            max_epochs: 2,
            max_updates: 32,
            max_trainable_parameters: NOESIS_ROLE_PARAMETER_COUNT,
            max_cuda_vram_bytes: 0,
            ..spec()
        };
        valid.validate().unwrap();
        assert!(TrainingJobSpec {
            max_updates: 15,
            ..valid.clone()
        }
        .validate()
        .is_err());
        assert!(TrainingJobSpec {
            max_cuda_vram_bytes: 1,
            ..valid.clone()
        }
        .validate()
        .is_err());
        for role in ["critic", "explorer", "planner", "reflector"] {
            let role_job = TrainingJobSpec {
                role: role.into(),
                ..valid.clone()
            };
            role_job.validate().unwrap();
            assert!(TrainingJobSpec {
                max_updates: 31,
                ..role_job
            }
            .validate()
            .is_err());
        }
        assert!(TrainingJobSpec {
            role: "verifier".into(),
            ..valid.clone()
        }
        .validate()
        .is_err());

        let mut unknown: serde_json::Value = serde_json::to_value(valid).unwrap();
        unknown["trainer_config"]["unexpected"] = serde_json::json!(true);
        assert!(serde_json::from_value::<TrainingJobSpec>(unknown).is_err());
    }

    #[test]
    fn praxis_job_format_pins_the_procedural_split_and_cpu_budget() {
        let valid = TrainingJobSpec {
            format_version: 2,
            capability: "praxis.orchestration".into(),
            role: "praxis".into(),
            architecture_id: PRAXIS_ORCHESTRATION_ARCHITECTURE_ID.into(),
            architecture_revision: "2".into(),
            trainer_id: PRAXIS_ORCHESTRATION_TRAINER_ID.into(),
            trainer_revision: PRAXIS_ORCHESTRATION_TRAINER_REVISION.into(),
            trainer_config: Some(TrainingJobConfig::PraxisOrchestration {
                train_episodes: 16,
                validation_episodes: 8,
                test_episodes: 8,
                learning_rate_micros: 1_000,
            }),
            dataset_sha256: sha256(b"procedural-dataset"),
            train_split_sha256: sha256(b"procedural-train"),
            validation_split_sha256: sha256(b"procedural-validation"),
            test_split_sha256: sha256(b"procedural-test"),
            max_epochs: 2,
            max_updates: 32,
            max_trainable_parameters: PRAXIS_ORCHESTRATION_PARAMETER_COUNT,
            max_cuda_vram_bytes: 0,
            ..spec()
        };
        valid.validate().unwrap();
        assert!(TrainingJobSpec {
            max_updates: 31,
            ..valid.clone()
        }
        .validate()
        .is_err());
        assert!(TrainingJobSpec {
            max_cuda_vram_bytes: 1,
            ..valid.clone()
        }
        .validate()
        .is_err());
        assert!(TrainingJobSpec {
            trainer_id: NOESIS_ROLE_TRAINER_ID.into(),
            ..valid.clone()
        }
        .validate()
        .is_err());
        assert!(TrainingJobSpec {
            trainer_config: Some(TrainingJobConfig::PraxisOrchestration {
                train_episodes: 16,
                validation_episodes: 7,
                test_episodes: 9,
                learning_rate_micros: 1_000,
            }),
            ..valid
        }
        .validate()
        .is_err());
    }

    #[test]
    fn praxis_maze_dispatch_job_pins_schema_data_and_resource_budget() {
        let valid = TrainingJobSpec {
            format_version: 2,
            capability: "maze.executor.dispatch.v1".into(),
            role: "praxis".into(),
            architecture_id: PRAXIS_ORCHESTRATION_ARCHITECTURE_ID.into(),
            architecture_revision: "2".into(),
            trainer_id: PRAXIS_MAZE_DISPATCH_TRAINER_ID.into(),
            trainer_revision: PRAXIS_MAZE_DISPATCH_TRAINER_REVISION.into(),
            trainer_config: Some(TrainingJobConfig::PraxisMazeDispatch {
                train_examples: 8,
                validation_examples: 4,
                test_examples: 4,
                learning_rate_micros: 1_000,
            }),
            dataset_sha256: sha256(b"maze-dispatch-dataset"),
            train_split_sha256: sha256(b"maze-dispatch-train"),
            validation_split_sha256: sha256(b"maze-dispatch-validation"),
            test_split_sha256: sha256(b"maze-dispatch-test"),
            max_epochs: 2,
            max_updates: 16,
            max_trainable_parameters: PRAXIS_MAZE_DISPATCH_PARAMETER_COUNT,
            max_cuda_vram_bytes: 0,
            ..spec()
        };
        valid.validate().unwrap();
        assert!(TrainingJobSpec {
            capability: "praxis.orchestration".into(),
            ..valid.clone()
        }
        .validate()
        .is_err());
        assert!(TrainingJobSpec {
            max_updates: 15,
            ..valid.clone()
        }
        .validate()
        .is_err());
        assert!(TrainingJobSpec {
            max_trainable_parameters: PRAXIS_MAZE_DISPATCH_PARAMETER_COUNT - 1,
            ..valid.clone()
        }
        .validate()
        .is_err());
        assert!(TrainingJobSpec {
            max_cuda_vram_bytes: 1,
            ..valid
        }
        .validate()
        .is_err());
    }

    #[test]
    fn praxis_graph_dispatch_job_pins_task_schema_model_and_budget() {
        let valid = TrainingJobSpec {
            format_version: 2,
            capability: "path.executor.dispatch.v1".into(),
            role: "praxis".into(),
            architecture_id: PRAXIS_ORCHESTRATION_ARCHITECTURE_ID.into(),
            architecture_revision: "2".into(),
            trainer_id: PRAXIS_GRAPH_DISPATCH_TRAINER_ID.into(),
            trainer_revision: PRAXIS_GRAPH_DISPATCH_TRAINER_REVISION.into(),
            trainer_config: Some(TrainingJobConfig::PraxisGraphDispatch {
                train_examples: 32,
                validation_examples: 8,
                test_examples: 8,
                learning_rate_micros: 1_000,
            }),
            dataset_sha256: sha256(b"graph-dispatch-dataset"),
            train_split_sha256: sha256(b"graph-dispatch-train"),
            validation_split_sha256: sha256(b"graph-dispatch-validation"),
            test_split_sha256: sha256(b"graph-dispatch-test"),
            max_epochs: 2,
            max_updates: 64,
            max_trainable_parameters: PRAXIS_GRAPH_DISPATCH_PARAMETER_COUNT,
            max_cuda_vram_bytes: 0,
            ..spec()
        };
        valid.validate().unwrap();
        let previous_revision = TrainingJobSpec {
            trainer_revision: PRAXIS_GRAPH_DISPATCH_PREVIOUS_TRAINER_REVISION.into(),
            ..valid.clone()
        };
        previous_revision.validate().unwrap();
        assert!(!supports_praxis_graph_dispatch_revision("0.1.2"));
        assert!(TrainingJobSpec {
            max_updates: 63,
            ..valid.clone()
        }
        .validate()
        .is_err());
        assert!(TrainingJobSpec {
            max_trainable_parameters: PRAXIS_GRAPH_DISPATCH_PARAMETER_COUNT - 1,
            ..valid.clone()
        }
        .validate()
        .is_err());
        assert!(TrainingJobSpec {
            capability: "maze.executor.dispatch.v1".into(),
            ..valid.clone()
        }
        .validate()
        .is_err());
        assert!(TrainingJobSpec {
            trainer_revision: "0.1.2".into(),
            ..valid.clone()
        }
        .validate()
        .is_err());
        assert!(TrainingJobSpec {
            max_cuda_vram_bytes: 1,
            ..valid
        }
        .validate()
        .is_err());
    }

    #[test]
    fn executed_completion_requires_a_pinned_runner_and_does_not_fake_resume_state() {
        let store = Store::in_memory().unwrap();
        let runner_root =
            std::env::temp_dir().join(format!("training-finish-runner-{}", uuid::Uuid::new_v4()));
        let artifact_root = std::env::temp_dir().join(format!(
            "training-finish-artifacts-{}",
            uuid::Uuid::new_v4()
        ));
        let runner = store
            .register_training_runner(
                NOESIS_ROLE_TRAINER_ID,
                NOESIS_ROLE_TRAINER_REVISION,
                b"\x7fELF-reviewed-fixture",
                &runner_root,
            )
            .unwrap();
        let job_spec = TrainingJobSpec {
            format_version: 2,
            architecture_id: NOESIS_ROLE_ARCHITECTURE_ID.into(),
            architecture_revision: "2".into(),
            trainer_config: Some(TrainingJobConfig::NoesisRoles {
                train_instances: 8,
                validation_instances: 4,
                test_instances: 4,
                learning_rate_micros: 1_000,
            }),
            max_epochs: 1,
            max_updates: 8,
            max_trainable_parameters: NOESIS_ROLE_PARAMETER_COUNT,
            max_cuda_vram_bytes: 0,
            ..spec()
        };
        let queued = store.create_training_job(job_spec).unwrap();
        let running = store
            .start_training_job_with_runner(&queued.id, queued.revision, &runner.sha256)
            .unwrap();
        let artifact = b"validated noesis artifact bundle";
        let evaluation = serde_json::to_vec(&serde_json::json!({
            "evaluator_id":"noesis_roles.same_runner_test_split.v1",
            "held_out_examples":4,
            "metric_name":"test_candidate_success_rate",
            "metric_value":0.5,
            "evaluator_independent":false,
            "trainer_sha256":runner.sha256,
            "optimizer_updates":8,
            "dataset_identity":{
                "role":queued.spec.role,
                "seed":queued.spec.seed,
                "dataset_sha256":queued.spec.dataset_sha256,
                "train_split_sha256":queued.spec.train_split_sha256,
                "validation_split_sha256":queued.spec.validation_split_sha256,
                "test_split_sha256":queued.spec.test_split_sha256
            }
        }))
        .unwrap();
        let result = TrainingResult {
            artifact_sha256: sha256(artifact),
            artifact_bytes: artifact.len() as u64,
            evaluation_sha256: sha256(&evaluation),
            evaluation_bytes: evaluation.len() as u64,
            evaluator_id: "noesis_roles.same_runner_test_split.v1".into(),
            held_out_examples: 4,
            metric_name: "test_candidate_success_rate".into(),
            metric_value: 0.5,
        };
        let completed = store
            .finish_executed_training_job(
                &running.id,
                running.revision,
                result,
                artifact,
                &evaluation,
                &artifact_root,
            )
            .unwrap();
        assert_eq!(completed.state, TrainingJobState::Completed);
        assert_eq!(
            completed.trainer_sha256.as_deref(),
            Some(runner.sha256.as_str())
        );
        assert_eq!(completed.checkpoint_sha256, None);
        assert_eq!(
            store
                .read_training_job_blob(&completed, "artifact", &artifact_root)
                .unwrap(),
            artifact
        );
        fs::remove_dir_all(runner_root).unwrap();
        fs::remove_dir_all(artifact_root).unwrap();
    }

    #[test]
    fn registered_runner_is_content_pinned_and_bound_to_a_job_before_launch() {
        let store = Store::in_memory().unwrap();
        let runner_root =
            std::env::temp_dir().join(format!("training-runners-{}", uuid::Uuid::new_v4()));
        let runner_bytes = b"\x7fELF-native-runner-fixture";
        assert!(store
            .register_training_runner(
                "unreviewed.trainer",
                NOESIS_ROLE_TRAINER_REVISION,
                runner_bytes,
                &runner_root,
            )
            .is_err());
        let runner = store
            .register_training_runner(
                NOESIS_ROLE_TRAINER_ID,
                NOESIS_ROLE_TRAINER_REVISION,
                runner_bytes,
                &runner_root,
            )
            .unwrap();
        assert_eq!(runner.sha256, sha256(runner_bytes));
        assert_eq!(
            store
                .training_runner(
                    NOESIS_ROLE_TRAINER_ID,
                    NOESIS_ROLE_TRAINER_REVISION,
                    &runner_root
                )
                .unwrap()
                .executable,
            runner.executable
        );
        assert!(store
            .register_training_runner(
                NOESIS_ROLE_TRAINER_ID,
                NOESIS_ROLE_TRAINER_REVISION,
                b"\x7fELF-replacement",
                &runner_root,
            )
            .is_err());

        let job_spec = TrainingJobSpec {
            format_version: 2,
            role: "solver".into(),
            architecture_id: NOESIS_ROLE_ARCHITECTURE_ID.into(),
            architecture_revision: "2".into(),
            trainer_config: Some(TrainingJobConfig::NoesisRoles {
                train_instances: 8,
                validation_instances: 4,
                test_instances: 4,
                learning_rate_micros: 1_000,
            }),
            max_epochs: 2,
            max_updates: 16,
            max_trainable_parameters: NOESIS_ROLE_PARAMETER_COUNT,
            max_cuda_vram_bytes: 0,
            ..spec()
        };
        let job = store.create_training_job(job_spec).unwrap();
        let running = store
            .start_training_job_with_runner(&job.id, job.revision, &runner.sha256)
            .unwrap();
        assert_eq!(running.state, TrainingJobState::Running);
        assert_eq!(
            running.trainer_sha256.as_deref(),
            Some(runner.sha256.as_str())
        );
        assert!(store
            .start_training_job_with_runner(&job.id, running.revision, &runner.sha256)
            .is_err());
        let checkpoint_root =
            std::env::temp_dir().join(format!("training-runner-resume-{}", uuid::Uuid::new_v4()));
        let checkpointed = store
            .checkpoint_training_job(
                &running.id,
                running.revision,
                1,
                b"pinned runner state",
                &checkpoint_root,
            )
            .unwrap();
        let resumed = store
            .resume_training_job_with_runner(
                &checkpointed.id,
                checkpointed.revision,
                &runner.sha256,
                &checkpoint_root,
            )
            .unwrap();
        assert_eq!(resumed.state, TrainingJobState::Running);
        assert_eq!(
            resumed.trainer_sha256.as_deref(),
            Some(runner.sha256.as_str())
        );
        let recovered = store
            .recover_orphaned_training_job(&resumed.id, resumed.revision)
            .unwrap();
        assert_eq!(recovered.state, TrainingJobState::Interrupted);
        assert_eq!(recovered.checkpoint_step, Some(1));
        fs::remove_dir_all(checkpoint_root).unwrap();
        assert!(crate::security::authorize("noesis", "training.job.manage").is_err());
        fs::remove_dir_all(runner_root).unwrap();
    }

    #[test]
    fn corrupted_checkpoint_cannot_be_resumed() {
        let store = Store::in_memory().unwrap();
        let root =
            std::env::temp_dir().join(format!("training-job-corrupt-{}", uuid::Uuid::new_v4()));
        let job = store.create_training_job(spec()).unwrap();
        let running = store
            .start_training_job(&job.id, job.revision, &root)
            .unwrap();
        let checkpoint = store
            .checkpoint_training_job(&job.id, running.revision, 1, b"checkpoint", &root)
            .unwrap();
        let path = root.join(&job.id).join(format!(
            "{}.ckpt",
            checkpoint.checkpoint_sha256.as_ref().unwrap()
        ));
        fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
        fs::write(&path, b"tampered checkpoint").unwrap();
        assert!(store
            .start_training_job(&checkpoint.id, checkpoint.revision, &root)
            .is_err());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn file_backed_job_and_checkpoint_survive_reopen_and_schema_eleven_migrates() {
        let root =
            std::env::temp_dir().join(format!("training-job-recovery-{}", uuid::Uuid::new_v4()));
        fs::create_dir(&root).unwrap();
        let database = root.join("runtime.db");
        let checkpoints = root.join("checkpoints");
        let store = Store::open(&database).unwrap();
        let job = store.create_training_job(spec()).unwrap();
        let running = store
            .start_training_job(&job.id, job.revision, &checkpoints)
            .unwrap();
        let saved = store
            .checkpoint_training_job(
                &job.id,
                running.revision,
                4,
                b"persisted model and optimizer state",
                &checkpoints,
            )
            .unwrap();
        drop(store);

        let reopened = Store::open(&database).unwrap();
        let recovered = reopened.training_job(&job.id).unwrap();
        assert_eq!(recovered.state, TrainingJobState::Checkpointed);
        assert_eq!(recovered.checkpoint_sha256, saved.checkpoint_sha256);
        assert_eq!(
            reopened
                .read_training_checkpoint(&recovered, &checkpoints)
                .unwrap(),
            b"persisted model and optimizer state"
        );
        assert_eq!(reopened.training_job_events(&job.id).unwrap().len(), 3);
        drop(reopened);

        let migration = Store::open(&database).unwrap();
        crate::store::drop_pair_candidate_schema_for_migration_fixture(&migration.lock().unwrap())
            .unwrap();
        migration
            .lock()
            .unwrap()
            .execute_batch("DROP TRIGGER episodic_memory_audit_no_delete; DROP TRIGGER episodic_memory_audit_no_update; DROP INDEX episodic_memory_audit_record; DROP TABLE episodic_memory_audit; DROP TRIGGER episodic_memory_revocations_no_delete; DROP TRIGGER episodic_memory_revocations_no_update; DROP TABLE episodic_memory_revocations; DROP INDEX episodic_memory_tags_lookup; DROP TRIGGER episodic_memory_tags_no_delete; DROP TRIGGER episodic_memory_tags_no_update; DROP TRIGGER episodic_memory_tags_quota; DROP TABLE episodic_memory_tags; DROP TRIGGER episodic_memory_records_no_delete; DROP TRIGGER episodic_memory_records_no_update; DROP TRIGGER episodic_memory_records_quota; DROP TABLE episodic_memory_records; DROP TRIGGER native_model_candidate_evaluation_events_no_delete; DROP TRIGGER native_model_candidate_evaluation_events_no_update; DROP INDEX native_model_candidate_evaluation_events_record; DROP TRIGGER native_model_selections_no_delete; DROP TRIGGER native_model_selections_no_update; DROP TRIGGER native_model_selections_quota; DROP INDEX native_model_selections_candidate; DROP INDEX native_model_selections_current; DROP TABLE native_model_selections; DROP TABLE native_model_candidate_evaluation_events; DROP TRIGGER native_model_candidate_evaluations_no_delete; DROP TRIGGER native_model_candidate_evaluations_no_update; DROP TRIGGER native_model_candidate_evaluations_quota; DROP INDEX native_model_candidate_evaluations_candidate; DROP TABLE native_model_candidate_evaluations; DROP TABLE native_model_candidate_events; DROP TABLE native_model_candidates; DROP TABLE training_runners; DROP TABLE training_job_events; DROP TABLE training_job_blobs; DROP TABLE training_jobs; DROP TABLE noesis_sessions; DROP TABLE praxis_sessions; PRAGMA user_version=11;")
            .unwrap();
        drop(migration);
        let migrated = Store::open(&database).unwrap();
        assert_eq!(
            migrated
                .lock()
                .unwrap()
                .pragma_query_value(None, "user_version", |row| row.get::<_, i64>(0))
                .unwrap(),
            crate::store::CURRENT_SCHEMA_VERSION
        );
        assert!(migrated.training_job(&job.id).is_err());
        drop(migrated);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn job_audit_is_append_only_and_training_authority_stays_operator_only() {
        let store = Store::in_memory().unwrap();
        let job = store.create_training_job(spec()).unwrap();
        assert!(crate::security::authorize("noesis", "training.job.manage").is_err());
        let db = store.lock().unwrap();
        assert!(db
            .execute(
                "UPDATE training_job_events SET kind='failed' WHERE job_id=?1",
                [&job.id]
            )
            .is_err());
        assert!(db
            .execute("DELETE FROM training_jobs WHERE id=?1", [&job.id])
            .is_err());
        assert!(db
            .execute(
                "UPDATE training_jobs SET state='completed' WHERE id=?1",
                [&job.id]
            )
            .is_err());
        db.execute(
            "INSERT INTO training_job_blobs(job_id,kind,sha256,bytes,created) VALUES(?1,'checkpoint',?2,1,0)",
            params![job.id, sha256(b"fixture")],
        )
        .unwrap();
        assert!(db
            .execute("DELETE FROM training_job_blobs WHERE job_id=?1", [&job.id])
            .is_err());
    }

    #[test]
    fn failed_checkpoint_audit_rolls_back_state_and_blob_reference() {
        let store = Store::in_memory().unwrap();
        let root = std::env::temp_dir().join(format!(
            "training-job-audit-failure-{}",
            uuid::Uuid::new_v4()
        ));
        let job = store.create_training_job(spec()).unwrap();
        let running = store
            .start_training_job(&job.id, job.revision, &root)
            .unwrap();
        store.lock().unwrap().execute_batch("CREATE TRIGGER deny_checkpoint_event BEFORE INSERT ON training_job_events WHEN NEW.kind='checkpointed' BEGIN SELECT RAISE(ABORT,'injected audit failure'); END;").unwrap();
        assert!(store
            .checkpoint_training_job(
                &job.id,
                running.revision,
                1,
                b"orphaned but immutable",
                &root
            )
            .is_err());
        let unchanged = store.training_job(&job.id).unwrap();
        assert_eq!(unchanged.revision, running.revision);
        assert_eq!(unchanged.state, TrainingJobState::Running);
        let references: u64 = store
            .lock()
            .unwrap()
            .query_row(
                "SELECT count(*) FROM training_job_blobs WHERE job_id=?1",
                [&job.id],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(references, 0);
        store
            .lock()
            .unwrap()
            .execute_batch("DROP TRIGGER deny_checkpoint_event")
            .unwrap();
        let saved = store
            .checkpoint_training_job(
                &job.id,
                running.revision,
                1,
                b"orphaned but immutable",
                &root,
            )
            .unwrap();
        assert_eq!(saved.state, TrainingJobState::Checkpointed);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn process_death_after_checkpoint_blob_publication_is_retryable() {
        const CHILD_DB: &str = "CGF_TEST_CHECKPOINT_CHILD_DB";
        const CHILD_JOB: &str = "CGF_TEST_CHECKPOINT_CHILD_JOB";
        const CHILD_ROOT: &str = "CGF_TEST_CHECKPOINT_CHILD_ROOT";
        const BARRIER: &str = "CGF_TEST_TRAINING_PUBLICATION_BARRIER";

        if let Some(database) = std::env::var_os(CHILD_DB) {
            let id = std::env::var(CHILD_JOB).unwrap();
            let checkpoint_root = PathBuf::from(std::env::var_os(CHILD_ROOT).unwrap());
            let store = Store::open(&PathBuf::from(database)).unwrap();
            let job = store.training_job(&id).unwrap();
            store
                .checkpoint_training_job(
                    &id,
                    job.revision,
                    1,
                    b"checkpoint publication crash window",
                    &checkpoint_root,
                )
                .unwrap();
            panic!("checkpoint publication barrier did not stop the child");
        }

        let root = std::env::temp_dir().join(format!(
            "training-checkpoint-crash-{}",
            uuid::Uuid::new_v4()
        ));
        fs::create_dir(&root).unwrap();
        let database = root.join("fabric.sqlite3");
        let checkpoint_root = root.join("training-checkpoints");
        let store = Store::open(&database).unwrap();
        let job = store.create_training_job(spec()).unwrap();
        let running = store
            .start_training_job(&job.id, job.revision, &checkpoint_root)
            .unwrap();
        drop(store);

        let marker = root.join("checkpoint-published");
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args([
                "process_death_after_checkpoint_blob_publication_is_retryable",
                "--nocapture",
            ])
            .env(CHILD_DB, &database)
            .env(CHILD_JOB, &job.id)
            .env(CHILD_ROOT, &checkpoint_root)
            .env(BARRIER, &marker)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        loop {
            match child.try_wait() {
                Ok(None) if marker.exists() => break,
                Ok(None) if std::time::Instant::now() < deadline => {
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                Ok(None) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    panic!("timed out waiting for the published checkpoint barrier");
                }
                Ok(Some(status)) => {
                    panic!("checkpoint child exited before reaching publication barrier: {status}")
                }
                Err(error) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    panic!("failed to inspect checkpoint child: {error}");
                }
            }
        }

        let bytes = b"checkpoint publication crash window";
        let digest = sha256(bytes);
        let blob = checkpoint_root.join(&job.id).join(format!("{digest}.ckpt"));
        assert_eq!(fs::read(&blob).unwrap(), bytes);
        child.kill().unwrap();
        assert!(!child.wait().unwrap().success());

        let store = Store::open(&database).unwrap();
        let unchanged = store.training_job(&job.id).unwrap();
        assert_eq!(unchanged.revision, running.revision);
        assert_eq!(unchanged.state, TrainingJobState::Running);
        assert_eq!(unchanged.checkpoint_sha256, None);
        assert_eq!(
            store
                .training_job_events(&job.id)
                .unwrap()
                .iter()
                .filter(|event| event.kind == "checkpointed")
                .count(),
            0
        );
        assert_eq!(fs::read(&blob).unwrap(), bytes);

        let recovered = store
            .checkpoint_training_job(&job.id, running.revision, 1, bytes, &checkpoint_root)
            .unwrap();
        assert_eq!(recovered.state, TrainingJobState::Checkpointed);
        assert_eq!(
            recovered.checkpoint_sha256.as_deref(),
            Some(digest.as_str())
        );
        let events = store
            .training_job_events(&job.id)
            .unwrap()
            .into_iter()
            .filter(|event| event.kind == "checkpointed")
            .collect::<Vec<_>>();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].payload["step"], 1);
        drop(store);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn process_death_after_training_result_publication_is_retryable() {
        const CHILD_DB: &str = "CGF_TEST_RESULT_CHILD_DB";
        const CHILD_JOB: &str = "CGF_TEST_RESULT_CHILD_JOB";
        const CHILD_ROOT: &str = "CGF_TEST_RESULT_CHILD_ROOT";
        const BARRIER: &str = "CGF_TEST_TRAINING_PUBLICATION_BARRIER";

        if let Some(database) = std::env::var_os(CHILD_DB) {
            let id = std::env::var(CHILD_JOB).unwrap();
            let artifact_root = PathBuf::from(std::env::var_os(CHILD_ROOT).unwrap());
            let store = Store::open(&PathBuf::from(database)).unwrap();
            let job = store.training_job(&id).unwrap();
            let (result, artifact, evaluation) = result_fixture();
            store
                .finish_training_job(
                    &id,
                    job.revision,
                    result,
                    &artifact,
                    &evaluation,
                    &artifact_root,
                )
                .unwrap();
            panic!("training result publication barrier did not stop the child");
        }

        let root =
            std::env::temp_dir().join(format!("training-result-crash-{}", uuid::Uuid::new_v4()));
        fs::create_dir(&root).unwrap();
        let database = root.join("fabric.sqlite3");
        let artifact_root = root.join("training-checkpoints");
        let store = Store::open(&database).unwrap();
        let job = store.create_training_job(spec()).unwrap();
        let running = store
            .start_training_job(&job.id, job.revision, &artifact_root)
            .unwrap();
        let checkpointed = store
            .checkpoint_training_job(
                &job.id,
                running.revision,
                5,
                b"durable pre-completion checkpoint",
                &artifact_root,
            )
            .unwrap();
        drop(store);

        let (result, artifact, evaluation) = result_fixture();
        let marker = root.join("training-result-published");
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args([
                "process_death_after_training_result_publication_is_retryable",
                "--nocapture",
            ])
            .env(CHILD_DB, &database)
            .env(CHILD_JOB, &job.id)
            .env(CHILD_ROOT, &artifact_root)
            .env(BARRIER, &marker)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        loop {
            match child.try_wait() {
                Ok(None) if marker.exists() => break,
                Ok(None) if std::time::Instant::now() < deadline => {
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                Ok(None) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    panic!("timed out waiting for the published result barrier");
                }
                Ok(Some(status)) => {
                    panic!("result child exited before publication barrier: {status}")
                }
                Err(error) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    panic!("failed to inspect result child: {error}");
                }
            }
        }

        let artifact_path = artifact_root
            .join(&job.id)
            .join(format!("{}.artifact", result.artifact_sha256));
        let evaluation_path = artifact_root
            .join(&job.id)
            .join(format!("{}.evaluation", result.evaluation_sha256));
        assert_eq!(fs::read(&artifact_path).unwrap(), artifact);
        assert_eq!(fs::read(&evaluation_path).unwrap(), evaluation);
        child.kill().unwrap();
        assert!(!child.wait().unwrap().success());

        let store = Store::open(&database).unwrap();
        let unchanged = store.training_job(&job.id).unwrap();
        assert_eq!(unchanged.revision, checkpointed.revision);
        assert_eq!(unchanged.state, TrainingJobState::Checkpointed);
        assert_eq!(unchanged.result_json, None);
        let events = store.training_job_events(&job.id).unwrap();
        assert_eq!(
            events
                .iter()
                .filter(|event| event.kind == "completed")
                .count(),
            0
        );

        let completed = store
            .finish_training_job(
                &job.id,
                checkpointed.revision,
                result,
                &artifact,
                &evaluation,
                &artifact_root,
            )
            .unwrap();
        assert_eq!(completed.state, TrainingJobState::Completed);
        assert_eq!(
            store
                .read_training_job_blob(&completed, "artifact", &artifact_root)
                .unwrap(),
            artifact
        );
        assert_eq!(
            store
                .read_training_job_blob(&completed, "evaluation", &artifact_root)
                .unwrap(),
            evaluation
        );
        let events = store.training_job_events(&job.id).unwrap();
        assert_eq!(
            events
                .iter()
                .filter(|event| event.kind == "completed")
                .count(),
            1
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn schema_twelve_migration_preserves_existing_jobs_without_runner_pins() {
        let root = std::env::temp_dir().join(format!("training-v12-{}", uuid::Uuid::new_v4()));
        fs::create_dir(&root).unwrap();
        let database = root.join("fabric.sqlite3");
        let store = Store::open(&database).unwrap();
        let job = store.create_training_job(spec()).unwrap();
        drop(store);

        let connection = rusqlite::Connection::open(&database).unwrap();
        crate::store::drop_pair_candidate_schema_for_migration_fixture(&connection).unwrap();
        connection
            .execute_batch(
                "DROP TRIGGER training_jobs_runner_pin;
                 DROP TRIGGER episodic_memory_audit_no_delete; DROP TRIGGER episodic_memory_audit_no_update; DROP INDEX episodic_memory_audit_record; DROP TABLE episodic_memory_audit; DROP TRIGGER episodic_memory_revocations_no_delete; DROP TRIGGER episodic_memory_revocations_no_update; DROP TABLE episodic_memory_revocations; DROP INDEX episodic_memory_tags_lookup; DROP TRIGGER episodic_memory_tags_no_delete; DROP TRIGGER episodic_memory_tags_no_update; DROP TRIGGER episodic_memory_tags_quota; DROP TABLE episodic_memory_tags; DROP TRIGGER episodic_memory_records_no_delete; DROP TRIGGER episodic_memory_records_no_update; DROP TRIGGER episodic_memory_records_quota; DROP TABLE episodic_memory_records; DROP TRIGGER native_model_candidate_evaluation_events_no_delete; DROP TRIGGER native_model_candidate_evaluation_events_no_update; DROP INDEX native_model_candidate_evaluation_events_record; DROP TRIGGER native_model_selections_no_delete; DROP TRIGGER native_model_selections_no_update; DROP TRIGGER native_model_selections_quota; DROP INDEX native_model_selections_candidate; DROP INDEX native_model_selections_current; DROP TABLE native_model_selections; DROP TABLE native_model_candidate_evaluation_events; DROP TRIGGER native_model_candidate_evaluations_no_delete; DROP TRIGGER native_model_candidate_evaluations_no_update; DROP TRIGGER native_model_candidate_evaluations_quota; DROP INDEX native_model_candidate_evaluations_candidate; DROP TABLE native_model_candidate_evaluations; DROP TABLE native_model_candidate_events; DROP TABLE native_model_candidates; DROP TABLE training_runners;
                 ALTER TABLE training_jobs DROP COLUMN trainer_sha256; DROP TABLE noesis_sessions; DROP TABLE praxis_sessions;
                 PRAGMA user_version=12;",
            )
            .unwrap();
        drop(connection);

        let migrated = Store::open(&database).unwrap();
        let existing = migrated.training_job(&job.id).unwrap();
        assert_eq!(existing.spec.format_version, 1);
        assert_eq!(existing.state, TrainingJobState::Queued);
        assert_eq!(existing.trainer_sha256, None);
        assert!(migrated
            .training_runners(&root.join("training-runners"))
            .unwrap()
            .is_empty());
        assert_eq!(
            migrated
                .lock()
                .unwrap()
                .pragma_query_value(None, "user_version", |row| row.get::<_, i64>(0))
                .unwrap(),
            crate::store::CURRENT_SCHEMA_VERSION
        );
        drop(migrated);
        fs::remove_dir_all(root).unwrap();
    }

    fn tiny_joint_dimensions() -> cogfabric_jev_model::joint_developer::JointDeveloperDimensions {
        cogfabric_jev_model::joint_developer::JointDeveloperDimensions {
            encoder_width: 4,
            encoder_embedding_width: 2,
            encoder_hidden_width: 4,
            encoder_window: 16,
            praxis_hidden_width: 4,
            praxis_message_width: 1,
            praxis_actions: 2,
            noesis_candidate_width: 1,
            noesis_hidden_width: 4,
            noesis_message_width: 1,
            noesis_candidates: 2,
            decoder_conditioning_width: 4,
            decoder_hidden_width: 4,
            decoder_embedding_width: 2,
        }
    }

    fn source_continuation_spec(
        dimensions: cogfabric_jev_model::joint_developer::JointDeveloperDimensions,
        execution: JointDeveloperExecutionSettings,
        max_cuda_vram_bytes: u64,
    ) -> TrainingJobSpec {
        TrainingJobSpec {
            format_version: 2,
            capability: SOURCE_CONTINUATION_CAPABILITY.into(),
            role: "pretraining".into(),
            architecture_id: JOINT_DEVELOPER_ARCHITECTURE_ID.into(),
            architecture_revision: JOINT_DEVELOPER_ARCHITECTURE_REVISION.into(),
            trainer_id: JOINT_DEVELOPER_TRAINER_ID.into(),
            trainer_revision: JOINT_DEVELOPER_TRAINER_REVISION.into(),
            trainer_config: Some(TrainingJobConfig::SourceContinuation {
                train_examples: 2,
                validation_examples: 1,
                test_examples: 1,
                learning_rate_micros: 1_000,
                dimensions: dimensions.clone(),
                execution,
            }),
            max_epochs: 1,
            max_updates: 1,
            max_cuda_vram_bytes,
            max_trainable_parameters: joint_developer_parameter_count(&dimensions).unwrap() as u32,
            ..spec()
        }
    }

    #[test]
    fn legacy_source_continuation_without_execution_keeps_its_immutable_digest() {
        let dimensions = tiny_joint_dimensions();
        let legacy =
            source_continuation_spec(dimensions, JointDeveloperExecutionSettings::default(), 0);
        let store = Store::in_memory().unwrap();
        let created = store.create_training_job(legacy).unwrap();
        let old_json = serde_json::to_string(&created.spec).unwrap();
        assert!(!old_json.contains("\"execution\""));
        let old_digest = sha256(old_json.as_bytes());
        assert_eq!(created.spec_sha256, old_digest);
        let reparsed: TrainingJobSpec = serde_json::from_str(&old_json).unwrap();
        assert_eq!(reparsed, created.spec);
    }

    #[test]
    fn cuda_8gib_and_dynamic_loss_scale_bounds_are_validated_strictly() {
        assert_eq!(MAX_CUDA_VRAM_BYTES, 8 * 1024 * 1024 * 1024);
        let dimensions = tiny_joint_dimensions();
        let valid_cuda = JointDeveloperExecutionSettings {
            device: JointDeveloperDevice::Cuda,
            precision: JointDeveloperPrecision::F16Mixed,
            activation_checkpointing: true,
            gpu_index: 0,
            max_vram_mib: 8192,
            startup_reserve_mib: 2048,
            monitor_interval_seconds: 1,
            loss_scale_millis: 128_000,
            dynamic_loss_scale: true,
            min_loss_scale_millis: 1_000,
            max_loss_scale_millis: 65_536_000,
            loss_scale_growth_interval: 100,
        };
        assert_eq!(valid_cuda.min_loss_scale(), 1.0);
        assert_eq!(valid_cuda.max_loss_scale(), 65_536.0);
        let cuda_source =
            source_continuation_spec(dimensions.clone(), valid_cuda.clone(), MAX_CUDA_VRAM_BYTES);
        cuda_source.validate().unwrap();

        // Dynamic loss scaling requires CUDA + F16Mixed.
        let cpu_dynamic = JointDeveloperExecutionSettings {
            dynamic_loss_scale: true,
            ..Default::default()
        };
        assert!(cpu_dynamic.validate(0).is_err());

        let mut cuda_f32_dynamic = valid_cuda.clone();
        cuda_f32_dynamic.precision = JointDeveloperPrecision::F32;
        assert!(cuda_f32_dynamic.validate(MAX_CUDA_VRAM_BYTES).is_err());

        // Out-of-bounds min/max/growth interval are rejected.
        for bad in [
            JointDeveloperExecutionSettings {
                min_loss_scale_millis: 999,
                ..valid_cuda.clone()
            },
            JointDeveloperExecutionSettings {
                min_loss_scale_millis: 256_000,
                ..valid_cuda.clone()
            },
            JointDeveloperExecutionSettings {
                max_loss_scale_millis: 64_000,
                ..valid_cuda.clone()
            },
            JointDeveloperExecutionSettings {
                max_loss_scale_millis: 65_536_001,
                ..valid_cuda.clone()
            },
            JointDeveloperExecutionSettings {
                loss_scale_growth_interval: 0,
                ..valid_cuda.clone()
            },
            JointDeveloperExecutionSettings {
                loss_scale_growth_interval: 10_001,
                ..valid_cuda.clone()
            },
        ] {
            assert!(bad.validate(MAX_CUDA_VRAM_BYTES).is_err());
        }

        // 8 GiB + 1 byte is rejected.
        assert!(
            source_continuation_spec(dimensions, valid_cuda, MAX_CUDA_VRAM_BYTES + 1)
                .validate()
                .is_err()
        );
    }

    #[test]
    fn pretraining_parent_pin_requires_completed_matching_source_job_and_verified_artifact() {
        let root = std::env::temp_dir().join(format!("cgf-pretrain-pin-{}", uuid::Uuid::new_v4()));
        fs::create_dir(&root).unwrap();
        let artifact_root = root.join("training-artifacts");
        let store = Store::open(&root.join("fabric.sqlite3")).unwrap();
        let dimensions = tiny_joint_dimensions();

        let source_job = store
            .create_training_job(source_continuation_spec(
                dimensions.clone(),
                JointDeveloperExecutionSettings::default(),
                0,
            ))
            .unwrap();
        let child_spec = |pin: Option<PretrainingJobPin>| TrainingJobSpec {
            format_version: 2,
            capability: "developer.agent".into(),
            role: "expert".into(),
            architecture_id: JOINT_DEVELOPER_ARCHITECTURE_ID.into(),
            architecture_revision: JOINT_DEVELOPER_ARCHITECTURE_REVISION.into(),
            trainer_id: JOINT_DEVELOPER_TRAINER_ID.into(),
            trainer_revision: JOINT_DEVELOPER_TRAINER_REVISION.into(),
            trainer_config: Some(TrainingJobConfig::JointDeveloperEpisodes {
                train_episodes: 1,
                validation_episodes: 1,
                test_episodes: 1,
                learning_rate_micros: 1_000,
                max_episode_context_bytes: 1024,
                max_episode_target_bytes: 256,
                gradient_accumulation: 1,
                micro_batch_size: 1,
                dimensions: dimensions.clone(),
                execution: JointDeveloperExecutionSettings::default(),
                parent_candidates: Vec::new(),
                pretraining_parent: pin,
            }),
            max_epochs: 1,
            max_updates: 1,
            max_cuda_vram_bytes: 0,
            max_trainable_parameters: joint_developer_parameter_count(&dimensions).unwrap() as u32,
            ..spec()
        };

        let (result, artifact, evaluation) = result_fixture();
        let uncompleted_pin = PretrainingJobPin {
            job_id: source_job.id.clone(),
            artifact_sha256: result.artifact_sha256.clone(),
        };
        assert!(store
            .create_training_job(child_spec(Some(uncompleted_pin.clone())))
            .is_err());

        let running = store
            .start_training_job(&source_job.id, source_job.revision, &root.join("ckpt"))
            .unwrap();
        let checkpoint = b"checkpoint bytes";
        let checkpointed = store
            .checkpoint_training_job(
                &source_job.id,
                running.revision,
                1,
                checkpoint,
                &root.join("ckpt"),
            )
            .unwrap();
        let resumed = store
            .start_training_job(&source_job.id, checkpointed.revision, &root.join("ckpt"))
            .unwrap();
        let completed = store
            .finish_training_job(
                &source_job.id,
                resumed.revision,
                result.clone(),
                &artifact,
                &evaluation,
                &artifact_root,
            )
            .unwrap();

        let valid_pin = PretrainingJobPin {
            job_id: completed.id.clone(),
            artifact_sha256: result.artifact_sha256.clone(),
        };
        let created_child = store
            .create_training_job(child_spec(Some(valid_pin.clone())))
            .unwrap();
        assert!(serde_json::to_string(&created_child.spec)
            .unwrap()
            .contains("pretraining_parent"));
        assert_eq!(
            store
                .read_completed_pretraining_artifact(&valid_pin, &artifact_root)
                .unwrap(),
            artifact
        );

        // Wrong artifact hash, wrong dimensions, and mutual exclusion with parent_candidates fail.
        assert!(store
            .create_training_job(child_spec(Some(PretrainingJobPin {
                job_id: completed.id.clone(),
                artifact_sha256: "0".repeat(64),
            })))
            .is_err());
        let mut wrong_dims_spec = child_spec(Some(valid_pin.clone()));
        let mut other_dims = dimensions.clone();
        other_dims.encoder_width = 8;
        wrong_dims_spec.max_trainable_parameters =
            joint_developer_parameter_count(&other_dims).unwrap() as u32;
        if let Some(TrainingJobConfig::JointDeveloperEpisodes { dimensions, .. }) =
            wrong_dims_spec.trainer_config.as_mut()
        {
            *dimensions = other_dims;
        }
        assert!(store.create_training_job(wrong_dims_spec).is_err());

        let mut both_parents = child_spec(Some(valid_pin.clone()));
        if let Some(TrainingJobConfig::JointDeveloperEpisodes {
            parent_candidates, ..
        }) = both_parents.trainer_config.as_mut()
        {
            parent_candidates.push(crate::store::native_candidates::NativeModelParentPin {
                id: uuid::Uuid::new_v4().to_string(),
                version: 1,
                artifact_sha256: "a".repeat(64),
            });
        }
        assert!(both_parents.validate().is_err());

        // Non-SourceContinuation completed job is rejected as pretraining_parent.
        let legacy_job = store
            .create_training_job(TrainingJobSpec {
                max_cuda_vram_bytes: 0,
                ..spec()
            })
            .unwrap();
        let legacy_running = store
            .start_training_job(&legacy_job.id, legacy_job.revision, &root.join("ckpt"))
            .unwrap();
        let legacy_ckpt = store
            .checkpoint_training_job(
                &legacy_job.id,
                legacy_running.revision,
                1,
                b"legacy ckpt",
                &root.join("ckpt"),
            )
            .unwrap();
        let legacy_resumed = store
            .start_training_job(&legacy_job.id, legacy_ckpt.revision, &root.join("ckpt"))
            .unwrap();
        let legacy_completed = store
            .finish_training_job(
                &legacy_job.id,
                legacy_resumed.revision,
                result.clone(),
                &artifact,
                &evaluation,
                &artifact_root,
            )
            .unwrap();
        assert!(store
            .create_training_job(child_spec(Some(PretrainingJobPin {
                job_id: legacy_completed.id.clone(),
                artifact_sha256: result.artifact_sha256.clone(),
            })))
            .is_err());
        assert!(store
            .read_completed_pretraining_artifact(
                &PretrainingJobPin {
                    job_id: legacy_completed.id,
                    artifact_sha256: result.artifact_sha256.clone(),
                },
                &artifact_root,
            )
            .is_err());

        // Corrupted artifact on disk fails read_completed_pretraining_artifact.
        let blob_path = artifact_root
            .join(&completed.id)
            .join(format!("{}.artifact", result.artifact_sha256));
        fs::set_permissions(&blob_path, fs::Permissions::from_mode(0o600)).unwrap();
        fs::write(&blob_path, b"corrupted bytes").unwrap();
        assert!(store
            .read_completed_pretraining_artifact(&valid_pin, &artifact_root)
            .is_err());

        drop(store);
        fs::remove_dir_all(root).unwrap();
    }
}
