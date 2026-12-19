//! Unified resumable training runner for repository-attributed developer episodes.
use anyhow::{ensure, Context, Result};
#[cfg(test)]
use burn::nn::LinearConfig;
use burn::{
    module::{Module, ModuleMapper, ModuleVisitor, Param},
    optim::{
        join_path, Adam, AdamConfig, AdamState, AdaptiveMomentumState, GradientsParams,
        LearningRate, ModuleOptimizer, Optimizer, RecordState, StateSink, StateSource,
    },
    tensor::{Bool, Bytes, DType, Device, FloatDType, Tensor},
};
use clap::{Parser, ValueEnum};
#[cfg(feature = "cuda")]
use cogfabric_jev_lab::training_resources::CudaAdmission;
#[cfg(feature = "cuda")]
use cogfabric_jev_lab::training_resources::CudaVramMonitor;
use cogfabric_jev_lab::{
    developer_episode::load_training_episodes_bytes,
    joint_developer_artifact::encode_artifact,
    joint_developer_training::{
        prepare_developer_episode, prepare_source_continuation, DeveloperEpisode,
        FrozenEncoderRepresentationCache, JointDeveloperModel, JointModelConfig,
        ModuleTrainability, PreparedDeveloperEpisode, PreparedSourceContinuation,
    },
    source_pretraining::{load_bytes as load_source_examples_bytes, SourceContinuationExample},
    ProcessRssSampler,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeSet,
    fs,
    io::{Read, Write},
    os::unix::fs::OpenOptionsExt,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver},
        Arc,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

const MAGIC: &[u8; 8] = b"CGFJNT01";
const MAX_DATASET_BYTES: usize = 256 * 1024 * 1024;
const MAX_CHECKPOINT_BYTES: usize = 256 * 1024 * 1024;
/// Keep training within an 8 GiB observed-use budget on 12 GiB devices;
/// admission also checks the selected device's physical total and free memory.
const MAX_GPU_MEMORY_MIB: u64 = 8192;
const TRAINER_REVISION: &str = "0.4.0";
const DEFAULT_EPISODE_CONTEXT_BYTES: usize = 262_144;
const DEFAULT_EPISODE_TARGET_BYTES: usize = 65_536;
/// Bound speculative CPU-side copies to two in-flight rows; a row is already
/// preflighted against the configured episode/context/target byte limits.
const CPU_PREFETCH_SAMPLES: usize = 2;
/// A prepared sample is bounded by the 16 MiB context, 4 MiB target, and
/// 1 MiB maximum cognitive-feature payload; account for one consumer sample,
/// two queued samples, and one producer sample under construction.
const MAX_PREFETCH_SAMPLE_BYTES: usize = 28 * 1024 * 1024;
const MAX_PREFETCH_WORKING_BYTES: usize = (CPU_PREFETCH_SAMPLES + 2) * MAX_PREFETCH_SAMPLE_BYTES;
/// Bound CPU-resident frozen-encoder representations during one trainer run.
const FROZEN_ENCODER_CACHE_BYTES: usize = 64 * 1024 * 1024;
const MAX_DYNAMIC_LOSS_SCALE_RETRIES: usize = 20;

fn default_episode_context_bytes() -> usize {
    DEFAULT_EPISODE_CONTEXT_BYTES
}

fn default_episode_target_bytes() -> usize {
    DEFAULT_EPISODE_TARGET_BYTES
}

#[derive(Debug, Parser)]
#[command(
    about = "Jointly train native encoders, Praxis, Noesis, and decoder on repository episodes"
)]
struct Args {
    #[arg(long)]
    train: PathBuf,
    #[arg(long)]
    validation: PathBuf,
    #[arg(long)]
    test: PathBuf,
    /// Optional repository-disjoint prior episodes mixed into training.
    #[arg(long)]
    replay_train: Option<PathBuf>,
    /// Replay one episode after this many primary examples; requires --replay-train.
    #[arg(long)]
    replay_interval: Option<usize>,
    #[arg(long)]
    output: PathBuf,
    #[arg(long, value_enum, default_value_t = Stage::Joint)]
    stage: Stage,
    /// Train only these modules during joint fine-tuning. Omit to train all modules.
    #[arg(long, value_enum, value_delimiter = ',')]
    trainable_modules: Vec<TrainableModule>,
    #[arg(long, value_enum, default_value_t = Compute::Cpu)]
    device: Compute,
    #[arg(long, default_value_t = 0)]
    gpu_index: u32,
    /// Total physical GPU memory use ceiling including other processes.
    #[arg(long, default_value_t = MAX_GPU_MEMORY_MIB)]
    max_vram_mib: u64,
    #[arg(long, default_value_t = 2048)]
    startup_reserve_mib: u64,
    #[arg(long, default_value_t = 1)]
    monitor_interval_seconds: u64,
    #[arg(long, value_enum, default_value_t = Precision::F32)]
    precision: Precision,
    #[arg(long, default_value_t = false)]
    activation_checkpointing: bool,
    #[arg(long, default_value_t = 1)]
    gradient_accumulation: usize,
    #[arg(long, default_value_t = 1)]
    micro_batch_size: usize,
    /// Maximum aggregate source/objective/tool-result bytes in one episode.
    #[arg(long, default_value_t = DEFAULT_EPISODE_CONTEXT_BYTES)]
    max_episode_context_bytes: usize,
    /// Maximum teacher-forced output bytes in one episode.
    #[arg(long, default_value_t = DEFAULT_EPISODE_TARGET_BYTES)]
    max_episode_target_bytes: usize,
    #[arg(long, default_value_t = 1)]
    steps: usize,
    #[arg(long, default_value_t = 0.0003)]
    learning_rate: f64,
    /// Initial F16 loss scale (fixed unless --dynamic-loss-scale is enabled).
    #[arg(long, default_value_t = 128.0)]
    loss_scale: f32,
    /// Enable bounded dynamic loss scaling for --precision f16-mixed.
    #[arg(long, default_value_t = false)]
    dynamic_loss_scale: bool,
    /// Minimum loss scale when dynamic loss scaling backs off.
    #[arg(long, default_value_t = 1.0)]
    min_loss_scale: f32,
    /// Maximum loss scale when dynamic loss scaling grows.
    #[arg(long, default_value_t = 65536.0)]
    max_loss_scale: f32,
    /// Finite optimizer updates between dynamic loss scale doubling attempts.
    #[arg(long, default_value_t = 100)]
    loss_scale_growth_interval: usize,
    #[arg(long, default_value_t = 20261215)]
    seed: u64,
    #[arg(long, default_value_t = 16)]
    encoder_width: usize,
    #[arg(long, default_value_t = 16)]
    encoder_embedding_width: usize,
    #[arg(long, default_value_t = 32)]
    encoder_hidden_width: usize,
    #[arg(long, default_value_t = 64)]
    encoder_window: usize,
    #[arg(long, default_value_t = 32)]
    praxis_hidden_width: usize,
    #[arg(long, default_value_t = 16)]
    praxis_message_width: usize,
    #[arg(long, default_value_t = 8)]
    praxis_actions: usize,
    #[arg(long, default_value_t = 2)]
    noesis_candidate_width: usize,
    #[arg(long, default_value_t = 32)]
    noesis_hidden_width: usize,
    #[arg(long, default_value_t = 16)]
    noesis_message_width: usize,
    #[arg(long, default_value_t = 8)]
    noesis_candidates: usize,
    #[arg(long, default_value_t = 64)]
    decoder_conditioning_width: usize,
    #[arg(long, default_value_t = 32)]
    decoder_hidden_width: usize,
    #[arg(long, default_value_t = 16)]
    decoder_embedding_width: usize,
    #[arg(long)]
    resume: bool,
    /// Initialize model weights from a prior stage checkpoint; optimizer is reset.
    #[arg(long)]
    init_from: Option<PathBuf>,
    /// Initialize weights from an exact, registered joint developer candidate artifact.
    #[arg(long)]
    init_candidate_artifact: Option<PathBuf>,
    #[arg(long)]
    parent_candidate_id: Option<String>,
    #[arg(long)]
    parent_candidate_version: Option<u32>,
    #[arg(long)]
    parent_artifact_sha256: Option<String>,
    /// Initialize weights from an exact source-pretrain artifact for fresh joint training.
    #[arg(long)]
    init_pretraining_artifact: Option<PathBuf>,
    #[arg(long)]
    pretraining_job_id: Option<String>,
    #[arg(long)]
    pretraining_artifact_sha256: Option<String>,
    /// Pause at optimizer checkpoint boundaries while shared native inference is active.
    #[arg(long)]
    inference_demand_directory: Option<PathBuf>,
    /// Durable job pins supplied by the Rust worker; omitted for manual runs.
    #[arg(long)]
    job_dataset_sha256: Option<String>,
    #[arg(long)]
    job_trainer_sha256: Option<String>,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Stage {
    SourcePretrain,
    EncoderDecoder,
    Cognitive,
    #[default]
    Joint,
}
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Compute {
    #[default]
    Cpu,
    Cuda,
}
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Precision {
    #[default]
    F32,
    F16Mixed,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum TrainableModule {
    Encoder,
    Praxis,
    Noesis,
    Decoder,
}

impl TrainableModule {
    fn all() -> [Self; 4] {
        [Self::Encoder, Self::Praxis, Self::Noesis, Self::Decoder]
    }
}

fn trainability_for(
    stage: Stage,
    requested: &[TrainableModule],
) -> Result<(ModuleTrainability, Vec<TrainableModule>)> {
    let defaults: Vec<_> = match stage {
        Stage::SourcePretrain | Stage::EncoderDecoder => {
            vec![TrainableModule::Encoder, TrainableModule::Decoder]
        }
        Stage::Cognitive => vec![TrainableModule::Praxis, TrainableModule::Noesis],
        Stage::Joint => TrainableModule::all().into(),
    };
    if requested.is_empty() {
        return Ok((trainability_mask(&defaults), defaults));
    }
    ensure!(
        stage == Stage::Joint,
        "--trainable-modules is supported only with --stage joint"
    );
    let selected = requested.iter().copied().collect::<BTreeSet<_>>();
    ensure!(
        selected.len() == requested.len(),
        "--trainable-modules contains a duplicate module"
    );
    ensure!(
        !selected.is_empty(),
        "at least one trainable module must be selected"
    );
    let selected = selected.into_iter().collect::<Vec<_>>();
    Ok((trainability_mask(&selected), selected))
}

fn trainability_mask(modules: &[TrainableModule]) -> ModuleTrainability {
    let contains = |module| modules.contains(&module);
    ModuleTrainability {
        encoder: contains(TrainableModule::Encoder),
        praxis: contains(TrainableModule::Praxis),
        noesis: contains(TrainableModule::Noesis),
        decoder: contains(TrainableModule::Decoder),
    }
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
struct CheckpointHeader {
    format_version: u16,
    trainer_revision: String,
    trainer_executable_sha256: String,
    train_sha256: String,
    validation_sha256: String,
    test_sha256: String,
    config: JointModelConfigWire,
    stage: Stage,
    #[serde(default)]
    trainable_modules: Vec<TrainableModule>,
    device: Compute,
    precision: Precision,
    activation_checkpointing: bool,
    gpu_index: u32,
    max_vram_mib: u64,
    startup_reserve_mib: u64,
    monitor_interval_seconds: u64,
    seed: u64,
    learning_rate_bits: u64,
    loss_scale_bits: u32,
    #[serde(default)]
    dynamic_loss_scale: bool,
    #[serde(default)]
    min_loss_scale_bits: Option<u32>,
    #[serde(default)]
    max_loss_scale_bits: Option<u32>,
    #[serde(default)]
    loss_scale_growth_interval: Option<usize>,
    #[serde(default)]
    current_loss_scale_bits: Option<u32>,
    #[serde(default)]
    loss_scale_good_steps: usize,
    gradient_accumulation: usize,
    micro_batch_size: usize,
    #[serde(default = "default_episode_context_bytes")]
    max_episode_context_bytes: usize,
    #[serde(default = "default_episode_target_bytes")]
    max_episode_target_bytes: usize,
    /// Optional durable-worker identity; absent fields remain compatible with
    /// earlier manual checkpoints that did not have Store job pins.
    #[serde(default)]
    job_dataset_sha256: Option<String>,
    #[serde(default)]
    job_trainer_sha256: Option<String>,
    /// Exact parent artifact identity used to initialize durable fine-tuning.
    #[serde(default)]
    parent_candidate_pin: Option<ParentCandidatePin>,
    /// Exact source-pretrain parent identity used to warm-start joint training.
    #[serde(default)]
    pretraining_parent_pin: Option<PretrainingParentPin>,
    /// Exact optional replay dataset bytes used for this run.
    #[serde(default)]
    replay_sha256: Option<String>,
    /// Number of primary examples between replay examples; zero means disabled.
    #[serde(default)]
    replay_interval: usize,
    completed_updates: usize,
    model_sha256: String,
    optimizer_sha256: String,
    inference_demand_directory: Option<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct ParentCandidatePin {
    id: String,
    version: u32,
    artifact_sha256: String,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct PretrainingParentPin {
    job_id: String,
    artifact_sha256: String,
}

fn expected_joint_dimensions(
    config: &JointModelConfig,
) -> cogfabric_jev_model::joint_developer::JointDeveloperDimensions {
    cogfabric_jev_model::joint_developer::JointDeveloperDimensions {
        encoder_width: config.encoder_width,
        encoder_embedding_width: config.encoder_embedding_width,
        encoder_hidden_width: config.encoder_hidden_width,
        encoder_window: config.encoder_window,
        praxis_hidden_width: config.praxis_hidden_width,
        praxis_message_width: config.praxis_message_width,
        praxis_actions: config.praxis_actions,
        noesis_candidate_width: config.noesis_candidate_width,
        noesis_hidden_width: config.noesis_hidden_width,
        noesis_message_width: config.noesis_message_width,
        noesis_candidates: config.noesis_candidates,
        decoder_conditioning_width: config.decoder_conditioning_width,
        decoder_hidden_width: config.decoder_hidden_width,
        decoder_embedding_width: config.decoder_embedding_width,
    }
}

fn ensure_compatible_artifact_dimensions(
    manifest: &cogfabric_jev_model::joint_developer::JointDeveloperArtifactManifest,
    expected_config: &JointModelConfig,
    message: &str,
) -> Result<()> {
    let expected_dimensions = expected_joint_dimensions(expected_config);
    ensure!(
        manifest.architecture_id == cogfabric_jev_model::joint_developer::ARCHITECTURE_ID
            && manifest.architecture_revision
                == cogfabric_jev_model::joint_developer::ARCHITECTURE_REVISION
            && manifest.dimensions == expected_dimensions,
        "{message}"
    );
    Ok(())
}

fn load_pinned_parent_checkpoint(
    bytes: &[u8],
    pin: &ParentCandidatePin,
    expected_config: &JointModelConfig,
    device: &Device,
) -> Result<Vec<u8>> {
    ensure!(
        sha256(bytes) == pin.artifact_sha256,
        "parent candidate artifact hash differs from the durable job pin"
    );
    let source = cogfabric_jev_model::joint_developer::load_artifact(bytes, device)?;
    source.validate_executable_candidate()?;
    ensure_compatible_artifact_dimensions(
        &source.manifest,
        expected_config,
        "parent candidate artifact architecture or dimensions do not match the child job",
    )?;
    source.model.checkpoint_bytes()
}

fn load_pinned_pretraining_checkpoint(
    bytes: &[u8],
    pin: &PretrainingParentPin,
    expected_config: &JointModelConfig,
    device: &Device,
) -> Result<Vec<u8>> {
    ensure!(
        sha256(bytes) == pin.artifact_sha256,
        "pretraining artifact hash differs from the durable job pin"
    );
    let source = cogfabric_jev_model::joint_developer::load_artifact(bytes, device)?;
    ensure!(
        source.manifest.training_stage == "source_pretrain"
            && source.manifest.training_objective
                == cogfabric_jev_model::joint_developer::SOURCE_TRAINING_OBJECTIVE,
        "pretraining warm-start requires a source_pretrain artifact with source-continuation/v1 objective"
    );
    ensure_compatible_artifact_dimensions(
        &source.manifest,
        expected_config,
        "pretraining artifact architecture or dimensions do not match the child job",
    )?;
    source.model.checkpoint_bytes()
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq)]
struct JointModelConfigWire {
    encoder_width: usize,
    encoder_embedding_width: usize,
    encoder_hidden_width: usize,
    encoder_window: usize,
    praxis_hidden_width: usize,
    praxis_message_width: usize,
    praxis_actions: usize,
    noesis_candidate_width: usize,
    noesis_hidden_width: usize,
    noesis_message_width: usize,
    noesis_candidates: usize,
    decoder_conditioning_width: usize,
    decoder_hidden_width: usize,
    decoder_embedding_width: usize,
}
impl From<&Args> for JointModelConfigWire {
    fn from(a: &Args) -> Self {
        Self {
            encoder_width: a.encoder_width,
            encoder_embedding_width: a.encoder_embedding_width,
            encoder_hidden_width: a.encoder_hidden_width,
            encoder_window: a.encoder_window,
            praxis_hidden_width: a.praxis_hidden_width,
            praxis_message_width: a.praxis_message_width,
            praxis_actions: a.praxis_actions,
            noesis_candidate_width: a.noesis_candidate_width,
            noesis_hidden_width: a.noesis_hidden_width,
            noesis_message_width: a.noesis_message_width,
            noesis_candidates: a.noesis_candidates,
            decoder_conditioning_width: a.decoder_conditioning_width,
            decoder_hidden_width: a.decoder_hidden_width,
            decoder_embedding_width: a.decoder_embedding_width,
        }
    }
}
impl From<JointModelConfigWire> for JointModelConfig {
    fn from(c: JointModelConfigWire) -> Self {
        Self {
            encoder_width: c.encoder_width,
            encoder_embedding_width: c.encoder_embedding_width,
            encoder_hidden_width: c.encoder_hidden_width,
            encoder_window: c.encoder_window,
            praxis_hidden_width: c.praxis_hidden_width,
            praxis_message_width: c.praxis_message_width,
            praxis_actions: c.praxis_actions,
            noesis_candidate_width: c.noesis_candidate_width,
            noesis_hidden_width: c.noesis_hidden_width,
            noesis_message_width: c.noesis_message_width,
            noesis_candidates: c.noesis_candidates,
            decoder_conditioning_width: c.decoder_conditioning_width,
            decoder_hidden_width: c.decoder_hidden_width,
            decoder_embedding_width: c.decoder_embedding_width,
        }
    }
}

#[derive(Serialize)]
struct Report {
    trainer_revision: &'static str,
    trainer_executable_sha256: String,
    completed_updates: usize,
    stage: Stage,
    trainable_modules: Vec<TrainableModule>,
    device: Compute,
    precision: Precision,
    loss_scale: Option<f32>,
    dynamic_loss_scale: bool,
    final_loss_scale: Option<f32>,
    loss_scale_backoffs: usize,
    loss_scale_growths: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pretraining_parent_pin: Option<PretrainingParentPin>,
    activation_checkpointing: bool,
    gradient_accumulation: usize,
    micro_batch_size: usize,
    max_episode_context_bytes: usize,
    max_episode_target_bytes: usize,
    learning_rate: f64,
    seed: u64,
    cpu_prefetch_capacity_samples: usize,
    cpu_prefetch_max_working_bytes: usize,
    cpu_prefetch_wait_millis: u64,
    dataset_objective: &'static str,
    verified_agent_labels_present: Option<bool>,
    train_source_examples: usize,
    validation_source_examples: usize,
    test_source_examples: usize,
    train_episodes: usize,
    validation_episodes: usize,
    test_episodes: usize,
    train_dataset_sha256: String,
    replay_dataset_sha256: Option<String>,
    replay_episodes: usize,
    replay_interval: usize,
    validation_dataset_sha256: String,
    test_dataset_sha256: String,
    model_artifact: String,
    model_artifact_sha256: String,
    model_artifact_bytes: usize,
    initial_validation_loss: f64,
    initial_test_loss: f64,
    validation_loss: f64,
    test_loss: f64,
    /// Full loop wall time includes cooperative inference waits.
    update_wall_millis: u64,
    updates_per_second: f64,
    /// Per-update elapsed time includes CPU prefetch wait and excludes explicit inference-yield waits.
    training_update_latency: Option<DurationSummary>,
    gpu_memory: Option<GpuMemoryReport>,
    /// Sampled absolute process RSS peak for this trainer invocation (KiB).
    /// This includes loaded datasets and the process baseline; it is not GPU
    /// memory or a model-only allocation measurement.
    host_process_peak_rss_kib: Option<u64>,
    inference_yield_count: u64,
    inference_yield_elapsed_millis: u64,
    inference_yield_latency: Option<DurationSummary>,
    learned_competence_claimed: bool,
    evaluator_id: &'static str,
    evaluator_independent: bool,
    held_out_examples: usize,
    metric_name: &'static str,
    metric_value: f64,
    optimizer_updates: usize,
    trainer_sha256: Option<String>,
    dataset_identity: serde_json::Value,
}

enum TrainingSplit {
    DeveloperEpisodes(Vec<DeveloperEpisode>),
    SourceContinuation(Vec<SourceContinuationExample>),
}

impl TrainingSplit {
    fn len(&self) -> usize {
        match self {
            Self::DeveloperEpisodes(rows) => rows.len(),
            Self::SourceContinuation(rows) => rows.len(),
        }
    }

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn source_count(&self) -> usize {
        match self {
            Self::DeveloperEpisodes(_) => 0,
            Self::SourceContinuation(rows) => rows.len(),
        }
    }

    fn episode_count(&self) -> usize {
        match self {
            Self::DeveloperEpisodes(rows) => rows.len(),
            Self::SourceContinuation(_) => 0,
        }
    }

    fn validate_example_limits(&self, context_limit: usize, target_limit: usize) -> Result<()> {
        match self {
            Self::DeveloperEpisodes(rows) => {
                for (index, episode) in rows.iter().enumerate() {
                    let mut context_bytes = 0usize;
                    let mut target_bytes = 0usize;
                    for turn in &episode.turns {
                        context_bytes = context_bytes
                            .checked_add(turn.source_context.len())
                            .and_then(|bytes| bytes.checked_add(turn.objective.len()))
                            .and_then(|bytes| bytes.checked_add(turn.tool_result_context.len()))
                            .context("episode context byte count overflow")?;
                        target_bytes = target_bytes
                            .checked_add(turn.output_target.len())
                            .context("episode target byte count overflow")?;
                    }
                    ensure!(
                        context_bytes <= context_limit,
                        "episode {index} aggregate context is {context_bytes} bytes, above configured limit {context_limit}"
                    );
                    ensure!(
                        target_bytes <= target_limit,
                        "episode {index} aggregate target is {target_bytes} bytes, above configured limit {target_limit}"
                    );
                }
            }
            Self::SourceContinuation(rows) => {
                for (index, example) in rows.iter().enumerate() {
                    ensure!(
                        example.prefix_utf8.len() <= context_limit,
                        "source example {index} prefix exceeds configured context limit"
                    );
                    ensure!(
                        example.target_utf8.len() <= target_limit,
                        "source example {index} target exceeds configured target limit"
                    );
                }
            }
        }
        Ok(())
    }

    fn repository_families(&self) -> BTreeSet<String> {
        match self {
            Self::DeveloperEpisodes(rows) => {
                rows.iter().map(|row| row.repository_id.clone()).collect()
            }
            Self::SourceContinuation(rows) => rows
                .iter()
                .map(|row| row.repository_family_id.clone())
                .collect(),
        }
    }

    fn loss(
        &self,
        model: &JointDeveloperModel,
        index: usize,
        device: &Device,
    ) -> Result<Tensor<1>> {
        match self {
            Self::DeveloperEpisodes(rows) => Ok(model.forward_episode(&rows[index], device)?.total),
            Self::SourceContinuation(rows) => {
                let example = &rows[index];
                Ok(model
                    .forward_source_continuation(
                        example.prefix_utf8.as_bytes(),
                        example.target_utf8.as_bytes(),
                        device,
                    )?
                    .total)
            }
        }
    }

    fn prepare_sample(
        &self,
        index: usize,
        config: &JointModelConfig,
    ) -> Result<PreparedTrainingSample> {
        match self {
            Self::DeveloperEpisodes(rows) => Ok(PreparedTrainingSample::DeveloperEpisode(
                prepare_developer_episode(&rows[index], config)?,
            )),
            Self::SourceContinuation(rows) => {
                let example = &rows[index];
                Ok(PreparedTrainingSample::SourceContinuation(
                    prepare_source_continuation(
                        example.prefix_utf8.as_bytes(),
                        example.target_utf8.as_bytes(),
                    )?,
                ))
            }
        }
    }
}

enum PreparedTrainingSample {
    DeveloperEpisode(PreparedDeveloperEpisode),
    SourceContinuation(PreparedSourceContinuation),
}

impl PreparedTrainingSample {
    fn storage_bytes(&self) -> Result<usize> {
        match self {
            Self::DeveloperEpisode(episode) => episode.storage_bytes(),
            Self::SourceContinuation(example) => example.storage_bytes(),
        }
    }

    fn loss(
        &self,
        model: &JointDeveloperModel,
        device: &Device,
        frozen_encoder_cache: Option<(&str, &mut FrozenEncoderRepresentationCache)>,
    ) -> Result<Tensor<1>> {
        match self {
            Self::DeveloperEpisode(episode) => match frozen_encoder_cache {
                Some((encoder_sha256, cache)) => Ok(model
                    .forward_prepared_episode_cached(episode, device, encoder_sha256, cache)?
                    .total),
                None => Ok(model.forward_prepared_episode(episode, device)?.total),
            },
            Self::SourceContinuation(example) => Ok(model
                .forward_prepared_source_continuation(example, device)?
                .total),
        }
    }
}

/// A deterministic, bounded producer for parameter-independent CPU work.
/// Prefetched rows are derived from the exact global sample slot, not mutable
/// RNG state; a resumed process rebuilds the same queue from the checkpointed
/// optimizer-update count and pinned data hashes.
struct TrainingSamplePrefetcher {
    receiver: Option<Receiver<Result<PreparedTrainingSample>>>,
    worker: Option<JoinHandle<()>>,
    cancelled: Arc<AtomicBool>,
    paused: Arc<AtomicBool>,
}

impl TrainingSamplePrefetcher {
    fn start(
        train: Arc<TrainingSplit>,
        replay: Option<Arc<TrainingSplit>>,
        replay_interval: usize,
        config: JointModelConfig,
        first_sample_slot: usize,
        end_sample_slot: usize,
    ) -> Result<Self> {
        let (sender, receiver) = mpsc::sync_channel(CPU_PREFETCH_SAMPLES);
        let cancelled = Arc::new(AtomicBool::new(false));
        let paused = Arc::new(AtomicBool::new(false));
        let worker_cancelled = Arc::clone(&cancelled);
        let worker_paused = Arc::clone(&paused);
        let worker = thread::Builder::new()
            .name("cgf-training-cpu-prefetch".into())
            .spawn(move || {
                for sample_slot in first_sample_slot..end_sample_slot {
                    while worker_paused.load(Ordering::Acquire)
                        && !worker_cancelled.load(Ordering::Acquire)
                    {
                        thread::sleep(Duration::from_millis(10));
                    }
                    if worker_cancelled.load(Ordering::Acquire) {
                        return;
                    }
                    let (split, index) = select_training_example(
                        &train,
                        replay.as_deref(),
                        sample_slot,
                        replay_interval,
                    );
                    let prepared = prepare_slot_sample(split, index, &config);
                    let failed = prepared.is_err();
                    if sender.send(prepared).is_err() || failed {
                        return;
                    }
                }
            })
            .context("Start bounded CPU-side training data prefetcher")?;
        Ok(Self {
            receiver: Some(receiver),
            worker: Some(worker),
            cancelled,
            paused,
        })
    }

    fn next(&self) -> Result<(PreparedTrainingSample, Duration)> {
        let started = Instant::now();
        let sample = self
            .receiver
            .as_ref()
            .context("training prefetch receiver is closed")?
            .recv()
            .context("training prefetch ended before the requested update")??;
        Ok((sample, started.elapsed()))
    }

    fn set_paused(&self, paused: bool) {
        self.paused.store(paused, Ordering::Release);
    }
}

impl Drop for TrainingSamplePrefetcher {
    fn drop(&mut self) {
        self.cancelled.store(true, Ordering::Release);
        // Close before joining so a producer blocked on a full bounded channel
        // can observe receiver loss and exit promptly.
        self.receiver.take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

fn load_training_split(
    bytes: &[u8],
    stage: Stage,
    split_name: &str,
) -> Result<(TrainingSplit, String)> {
    let digest = sha256(bytes);
    let split = if stage == Stage::SourcePretrain {
        TrainingSplit::SourceContinuation(load_source_examples_bytes(bytes, split_name)?)
    } else {
        TrainingSplit::DeveloperEpisodes(load_training_episodes_bytes(bytes)?)
    };
    Ok((split, digest))
}

#[derive(Serialize)]
struct GpuMemoryReport {
    gpu_index: u32,
    max_used_mib: u64,
    initial_used_mib: u64,
    peak_used_mib: u64,
    final_used_mib: u64,
    total_mib: u64,
}

#[derive(Serialize)]
struct DurationSummary {
    count: usize,
    total_millis: u64,
    min_millis: u64,
    mean_millis: f64,
    p50_millis: u64,
    p95_millis: u64,
    max_millis: u64,
}

fn summarize_millis(samples: &[u64]) -> Option<DurationSummary> {
    let mut sorted = samples.to_vec();
    if sorted.is_empty() {
        return None;
    }
    sorted.sort_unstable();
    let total = sorted
        .iter()
        .fold(0u64, |sum, value| sum.saturating_add(*value));
    let percentile = |numerator: usize| {
        let rank = sorted.len().saturating_mul(numerator).div_ceil(100);
        sorted[rank.saturating_sub(1).min(sorted.len() - 1)]
    };
    Some(DurationSummary {
        count: sorted.len(),
        total_millis: total,
        min_millis: sorted[0],
        mean_millis: total as f64 / sorted.len() as f64,
        p50_millis: percentile(50),
        p95_millis: percentile(95),
        max_millis: *sorted.last().expect("nonempty latency samples"),
    })
}

fn main() -> Result<()> {
    let mut raw_args = std::env::args_os();
    let _program = raw_args.next();
    if raw_args.next().as_deref() == Some(std::ffi::OsStr::new("--describe")) {
        ensure!(
            raw_args.next().is_none(),
            "--describe does not accept additional arguments"
        );
        println!(
            "{}",
            serde_json::to_string(&serde_json::json!({
                "format_version": 1,
                "trainer_id": "jev_lab.developer_agent_train",
                "trainer_revision": TRAINER_REVISION,
                "architecture_id": cogfabric_jev_model::joint_developer::ARCHITECTURE_ID,
                "architecture_revision": cogfabric_jev_model::joint_developer::ARCHITECTURE_REVISION,
                "role": "expert",
                "capability": "developer.agent",
                "device": if cfg!(feature = "cuda") { "cpu+cuda" } else { "cpu" },
                "max_parameter_count": cogfabric_jev_model::joint_developer::MAX_DURABLE_TRAINING_PARAMETERS,
                "max_optimizer_updates": 20_000,
                "max_episodes_per_split": 10_000,
                "max_episode_context_bytes": 16 * 1024 * 1024,
                "max_episode_target_bytes": 4 * 1024 * 1024,
                "checkpoint_format": "CGFJNT01-v3-full-model-adam-trainer-pinned",
                "supports_checkpoint_resume": true,
                "supports_update_boundary_checkpointing": true,
                "supports_inference_demand_yield": true,
                "supported_training_stages": ["source_pretrain", "encoder_decoder", "cognitive", "joint"],
                "supported_episode_schema_versions": [1, 2, 3],
                "supports_prepare_only": false
            }))?
        );
        return Ok(());
    }
    let args = Args::parse();
    let process_rss = ProcessRssSampler::start();
    let trainer_executable_sha256 = effective_executable_sha256()?;
    let (trainability, trainable_modules) = trainability_for(args.stage, &args.trainable_modules)?;
    let validated = validate_args(&args)?;
    let replay_interval = validated.replay_interval;
    let parent_candidate_pin = validated.parent_candidate_pin;
    let pretraining_parent_pin = validated.pretraining_parent_pin;

    let inference_demand_directory = args
        .inference_demand_directory
        .as_deref()
        .map(canonical_inference_demand_directory)
        .transpose()?;
    let inference_demand_identity = inference_demand_directory
        .as_ref()
        .map(|directory| directory.to_string_lossy().into_owned());

    let train_raw = read_bounded(&args.train, MAX_DATASET_BYTES)?;
    let validation_raw = read_bounded(&args.validation, MAX_DATASET_BYTES)?;
    let test_raw = read_bounded(&args.test, MAX_DATASET_BYTES)?;
    // Hash and parse the exact same bounded buffers. Reopening paths here
    // would allow a concurrent file replacement to make checkpoint hashes
    // describe different data from the episodes consumed by the trainer.
    let (train, train_sha256) = load_training_split(&train_raw, args.stage, "train")?;
    let (validation, validation_sha256) =
        load_training_split(&validation_raw, args.stage, "validation")?;
    let (test, test_sha256) = load_training_split(&test_raw, args.stage, "test")?;
    ensure!(
        !train.is_empty() && !validation.is_empty() && !test.is_empty(),
        "train, validation and test splits must all be nonempty"
    );
    for split in [&train, &validation, &test] {
        split.validate_example_limits(
            args.max_episode_context_bytes,
            args.max_episode_target_bytes,
        )?;
    }
    validate_training_splits_disjoint(&train, &validation, &test)?;
    let (replay, replay_sha256) = if let Some(path) = &args.replay_train {
        let bytes = read_bounded(path, MAX_DATASET_BYTES)?;
        let (replay, digest) = load_training_split(&bytes, args.stage, "replay train")?;
        ensure!(
            !replay.is_empty(),
            "replay training dataset must be nonempty"
        );
        replay.validate_example_limits(
            args.max_episode_context_bytes,
            args.max_episode_target_bytes,
        )?;
        ensure!(
            digest != validation_sha256 && digest != test_sha256,
            "replay dataset bytes must not match validation or test split bytes"
        );
        validate_replay_disjoint_from_held_out(&replay, &validation, &test)?;
        (Some(replay), Some(digest))
    } else {
        (None, None)
    };
    let hashes = (train_sha256, validation_sha256, test_sha256);
    let train = Arc::new(train);
    let replay = replay.map(Arc::new);
    let config = JointModelConfigWire::from(&args);

    #[cfg(feature = "cuda")]
    let monitor = if args.device == Compute::Cuda {
        Some(CudaVramMonitor::start(
            CudaAdmission {
                gpu_index: args.gpu_index,
                max_used_mib: args.max_vram_mib,
                startup_reserve_mib: args.startup_reserve_mib,
            },
            Duration::from_secs(args.monitor_interval_seconds),
        )?)
    } else {
        None
    };
    let mut device = match args.device {
        Compute::Cpu => Device::flex(),
        Compute::Cuda => {
            #[cfg(feature = "cuda")]
            {
                Device::cuda(args.gpu_index as usize)
            }
            #[cfg(not(feature = "cuda"))]
            {
                anyhow::bail!("CUDA requested but this binary was built without --features cuda")
            }
        }
    };
    if args.precision == Precision::F16Mixed {
        device
            .configure(FloatDType::F16)
            .context("Configure F16 CUDA tensors")?;
    }
    device = device.autodiff();
    if args.activation_checkpointing {
        device = device.gradient_checkpointing();
    }
    device.seed(args.seed);

    let model_config = JointModelConfig::from(config);
    let mut compute_model = JointDeveloperModel::new(model_config, &device)?;
    compute_model = compute_model.set_trainability(trainability);
    // Keep an FP32 master copy for updates/checkpoints. The compute copy uses
    // explicit tensor casts; the physical device is configured only once.
    // Initial parameters are created in the compute dtype, then retained in F32
    // after this synchronization boundary and every optimizer update.
    let mut master_model = cast_model(compute_model, FloatDType::F32);
    if let Some(path) = &args.init_from {
        let source = read_checkpoint(path)?;
        ensure!(
            source.header.trainer_revision == TRAINER_REVISION,
            "stage initialization checkpoint trainer revision is incompatible"
        );
        ensure!(
            source.header.config == config,
            "stage initialization checkpoint model dimensions do not match"
        );
        master_model.restore_checkpoint(source.model)?;
    }
    if let Some(path) = &args.init_candidate_artifact {
        let parent_bytes = read_bounded(
            path,
            cogfabric_jev_model::joint_developer::MAX_ARTIFACT_BYTES,
        )?;
        let pin = parent_candidate_pin
            .as_ref()
            .context("candidate artifact has no exact parent pin")?;
        master_model.restore_checkpoint(load_pinned_parent_checkpoint(
            &parent_bytes,
            pin,
            &model_config,
            &device,
        )?)?;
    }
    if let Some(path) = &args.init_pretraining_artifact {
        let pretraining_bytes = read_bounded(
            path,
            cogfabric_jev_model::joint_developer::MAX_ARTIFACT_BYTES,
        )?;
        let pin = pretraining_parent_pin
            .as_ref()
            .context("pretraining artifact has no exact parent pin")?;
        master_model.restore_checkpoint(load_pinned_pretraining_checkpoint(
            &pretraining_bytes,
            pin,
            &model_config,
            &device,
        )?)?;
    }
    let compute_dtype = if args.precision == Precision::F16Mixed {
        FloatDType::F16
    } else {
        FloatDType::F32
    };
    let mut model = cast_model(master_model.clone(), compute_dtype);
    let mut optimizer = init_fp32_master_adam();
    let mut dynamic_scaler = if args.dynamic_loss_scale {
        Some(DynamicLossScaler::new(
            args.loss_scale,
            args.min_loss_scale,
            args.max_loss_scale,
            args.loss_scale_growth_interval,
        )?)
    } else {
        None
    };
    let mut completed = 0usize;
    let checkpoint_path = args.output.join("joint-training.checkpoint");
    if args.resume {
        let checkpoint = read_checkpoint(&checkpoint_path)?;
        let expected = CheckpointHeader {
            format_version: 3,
            trainer_revision: TRAINER_REVISION.into(),
            trainer_executable_sha256: trainer_executable_sha256.clone(),
            train_sha256: hashes.0.clone(),
            validation_sha256: hashes.1.clone(),
            test_sha256: hashes.2.clone(),
            config,
            stage: args.stage,
            trainable_modules: trainable_modules.clone(),
            device: args.device,
            precision: args.precision,
            activation_checkpointing: args.activation_checkpointing,
            gpu_index: args.gpu_index,
            max_vram_mib: args.max_vram_mib,
            startup_reserve_mib: args.startup_reserve_mib,
            monitor_interval_seconds: args.monitor_interval_seconds,
            seed: args.seed,
            learning_rate_bits: args.learning_rate.to_bits(),
            loss_scale_bits: args.loss_scale.to_bits(),
            dynamic_loss_scale: args.dynamic_loss_scale,
            min_loss_scale_bits: args
                .dynamic_loss_scale
                .then(|| args.min_loss_scale.to_bits()),
            max_loss_scale_bits: args
                .dynamic_loss_scale
                .then(|| args.max_loss_scale.to_bits()),
            loss_scale_growth_interval: args
                .dynamic_loss_scale
                .then_some(args.loss_scale_growth_interval),
            current_loss_scale_bits: if args.dynamic_loss_scale {
                checkpoint.header.current_loss_scale_bits
            } else {
                None
            },
            loss_scale_good_steps: if args.dynamic_loss_scale {
                checkpoint.header.loss_scale_good_steps
            } else {
                0
            },
            gradient_accumulation: args.gradient_accumulation,
            micro_batch_size: args.micro_batch_size,
            max_episode_context_bytes: args.max_episode_context_bytes,
            max_episode_target_bytes: args.max_episode_target_bytes,
            job_dataset_sha256: args.job_dataset_sha256.clone(),
            job_trainer_sha256: args.job_trainer_sha256.clone(),
            parent_candidate_pin: parent_candidate_pin.clone(),
            pretraining_parent_pin: pretraining_parent_pin.clone(),
            replay_sha256: replay_sha256.clone(),
            replay_interval,
            completed_updates: checkpoint.header.completed_updates,
            model_sha256: checkpoint.header.model_sha256.clone(),
            optimizer_sha256: checkpoint.header.optimizer_sha256.clone(),
            inference_demand_directory: inference_demand_identity.clone(),
        };
        ensure!(
            checkpoint.header == expected,
            "joint checkpoint identity does not match the dataset/model/training settings"
        );
        ensure!(
            checkpoint.header.completed_updates <= args.steps,
            "resume checkpoint is beyond requested total steps"
        );
        if args.dynamic_loss_scale {
            let restored_scale_bits = checkpoint.header.current_loss_scale_bits.context(
                "dynamic loss-scale resume checkpoint is missing current_loss_scale_bits",
            )?;
            dynamic_scaler = Some(DynamicLossScaler::from_checkpoint(
                f32::from_bits(restored_scale_bits),
                args.min_loss_scale,
                args.max_loss_scale,
                args.loss_scale_growth_interval,
                checkpoint.header.loss_scale_good_steps,
            )?);
        }
        master_model.restore_checkpoint(checkpoint.model)?;
        model = cast_model(master_model.clone(), compute_dtype);
        optimizer = optimizer.from_bytes(Bytes::from_bytes_vec(checkpoint.optimizer))?;
        completed = checkpoint.header.completed_updates;
    }
    fs::create_dir_all(&args.output)?;

    let mut check_device_memory = || {
        #[cfg(feature = "cuda")]
        if let Some(monitor) = &monitor {
            monitor.check()?;
        }
        Ok(())
    };
    let initial_validation_loss = evaluate(&model, &validation, &device, &mut check_device_memory)?;
    let initial_test_loss = evaluate(&model, &test, &device, &mut check_device_memory)?;

    let (frozen_encoder_identity, mut frozen_encoder_cache) = if trainability.encoder {
        (None, None)
    } else {
        (
            Some(master_model.encoder_artifact_sha256()?),
            Some(FrozenEncoderRepresentationCache::new(
                FROZEN_ENCODER_CACHE_BYTES,
            )),
        )
    };

    let mut inference_yield_count = 0u64;
    let mut inference_yield_elapsed = Duration::ZERO;
    let mut training_update_millis = Vec::with_capacity(args.steps.saturating_sub(completed));
    let mut inference_yield_millis = Vec::new();
    let mut cpu_prefetch_wait = Duration::ZERO;
    let update_count_this_invocation = args.steps.saturating_sub(completed);
    let updates_started = Instant::now();
    let batch_size = args.gradient_accumulation * args.micro_batch_size;
    let prefetcher = TrainingSamplePrefetcher::start(
        Arc::clone(&train),
        replay.as_ref().map(Arc::clone),
        replay_interval,
        model_config,
        completed.saturating_mul(batch_size),
        args.steps.saturating_mul(batch_size),
    )?;
    for update in completed..args.steps {
        let optimizer_update_started = Instant::now();
        let update_first_slot = update.saturating_mul(batch_size);
        let mut retries = 0usize;
        let mut retry_yield_elapsed = Duration::ZERO;
        let (gradients, mean_loss) = loop {
            let active_loss_scale = match (&dynamic_scaler, args.precision) {
                (Some(scaler), Precision::F16Mixed) => scaler.scale(),
                (None, Precision::F16Mixed) => args.loss_scale,
                (_, Precision::F32) => 1.0,
            };
            let attempt = attempt_update(
                &model,
                &device,
                args.precision,
                active_loss_scale,
                args.gradient_accumulation,
                args.micro_batch_size,
                dynamic_scaler.is_some(),
                &train,
                replay.as_deref(),
                replay_interval,
                &model_config,
                update_first_slot,
                retries == 0,
                &prefetcher,
                &mut cpu_prefetch_wait,
                frozen_encoder_identity
                    .as_deref()
                    .zip(frozen_encoder_cache.as_mut()),
                &mut check_device_memory,
            )?;
            match attempt {
                UpdateAttemptOutcome::Finite {
                    gradients,
                    mean_loss,
                } => break (gradients, mean_loss),
                UpdateAttemptOutcome::NonFinite {
                    consumed_from_prefetcher,
                } => {
                    for _ in consumed_from_prefetcher..batch_size {
                        let (discarded, wait) = prefetcher.next()?;
                        drop(discarded);
                        cpu_prefetch_wait = cpu_prefetch_wait.saturating_add(wait);
                    }
                    retries = retries.saturating_add(1);
                    ensure!(
                        retries <= MAX_DYNAMIC_LOSS_SCALE_RETRIES,
                        "exceeded {MAX_DYNAMIC_LOSS_SCALE_RETRIES} dynamic loss-scale retries on update {update}"
                    );
                    let scaler = dynamic_scaler
                        .as_mut()
                        .context("dynamic loss scaler missing during non-finite retry")?;
                    let next_scale = scaler.on_non_finite()?;
                    eprintln!(
                        "update {}/{} non-finite at retry {}; backed off loss_scale to {}",
                        update + 1,
                        args.steps,
                        retries,
                        next_scale
                    );
                    check_device_memory()?;
                    if let Some(directory) = &inference_demand_directory {
                        prefetcher.set_paused(true);
                        let yield_result = yield_for_inference_demand(directory);
                        prefetcher.set_paused(false);
                        if let Some(elapsed) = yield_result? {
                            inference_yield_count = inference_yield_count.saturating_add(1);
                            inference_yield_elapsed =
                                inference_yield_elapsed.saturating_add(elapsed);
                            retry_yield_elapsed = retry_yield_elapsed.saturating_add(elapsed);
                            inference_yield_millis
                                .push(u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX));
                        }
                    }
                }
            }
        };
        master_model = optimizer.step(args.learning_rate, master_model, gradients);
        model = cast_model(master_model.clone(), compute_dtype);
        if let Some(scaler) = &mut dynamic_scaler {
            scaler.on_finite_step();
        }
        save_checkpoint(
            &checkpoint_path,
            &master_model,
            &optimizer,
            CheckpointHeader {
                format_version: 3,
                trainer_revision: TRAINER_REVISION.into(),
                trainer_executable_sha256: trainer_executable_sha256.clone(),
                train_sha256: hashes.0.clone(),
                validation_sha256: hashes.1.clone(),
                test_sha256: hashes.2.clone(),
                config,
                stage: args.stage,
                trainable_modules: trainable_modules.clone(),
                device: args.device,
                precision: args.precision,
                activation_checkpointing: args.activation_checkpointing,
                gpu_index: args.gpu_index,
                max_vram_mib: args.max_vram_mib,
                startup_reserve_mib: args.startup_reserve_mib,
                monitor_interval_seconds: args.monitor_interval_seconds,
                seed: args.seed,
                learning_rate_bits: args.learning_rate.to_bits(),
                loss_scale_bits: args.loss_scale.to_bits(),
                dynamic_loss_scale: args.dynamic_loss_scale,
                min_loss_scale_bits: args
                    .dynamic_loss_scale
                    .then(|| args.min_loss_scale.to_bits()),
                max_loss_scale_bits: args
                    .dynamic_loss_scale
                    .then(|| args.max_loss_scale.to_bits()),
                loss_scale_growth_interval: args
                    .dynamic_loss_scale
                    .then_some(args.loss_scale_growth_interval),
                current_loss_scale_bits: dynamic_scaler
                    .as_ref()
                    .map(|scaler| scaler.scale().to_bits()),
                loss_scale_good_steps: dynamic_scaler
                    .as_ref()
                    .map_or(0, DynamicLossScaler::good_steps),
                gradient_accumulation: args.gradient_accumulation,
                micro_batch_size: args.micro_batch_size,
                max_episode_context_bytes: args.max_episode_context_bytes,
                max_episode_target_bytes: args.max_episode_target_bytes,
                job_dataset_sha256: args.job_dataset_sha256.clone(),
                job_trainer_sha256: args.job_trainer_sha256.clone(),
                parent_candidate_pin: parent_candidate_pin.clone(),
                pretraining_parent_pin: pretraining_parent_pin.clone(),
                replay_sha256: replay_sha256.clone(),
                replay_interval,
                completed_updates: update + 1,
                model_sha256: String::new(),
                optimizer_sha256: String::new(),
                inference_demand_directory: inference_demand_identity.clone(),
            },
        )?;
        training_update_millis.push(
            u64::try_from(
                optimizer_update_started
                    .elapsed()
                    .saturating_sub(retry_yield_elapsed)
                    .as_millis(),
            )
            .unwrap_or(u64::MAX),
        );
        if let Some(directory) = &inference_demand_directory {
            prefetcher.set_paused(true);
            let yield_result = yield_for_inference_demand(directory);
            prefetcher.set_paused(false);
            if let Some(elapsed) = yield_result? {
                inference_yield_count = inference_yield_count.saturating_add(1);
                inference_yield_elapsed = inference_yield_elapsed.saturating_add(elapsed);
                inference_yield_millis.push(u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX));
            }
        }
        check_device_memory()?;
        if update == completed || (update + 1) % 10 == 0 {
            eprintln!(
                "update {}/{} mean_loss={:.6}",
                update + 1,
                args.steps,
                mean_loss
            );
        }
    }
    drop(prefetcher);
    let update_wall = updates_started.elapsed();
    let update_wall_millis = u64::try_from(update_wall.as_millis()).unwrap_or(u64::MAX);
    let updates_per_second = if update_wall.as_secs_f64() > 0.0 {
        update_count_this_invocation as f64 / update_wall.as_secs_f64()
    } else {
        0.0
    };

    let validation_loss = evaluate(&model, &validation, &device, &mut check_device_memory)?;
    let test_loss = evaluate(&model, &test, &device, &mut check_device_memory)?;
    #[cfg(feature = "cuda")]
    let gpu_memory = if let Some(monitor) = &monitor {
        let final_snapshot = monitor.check()?.unwrap_or(monitor.initial_snapshot());
        let initial_snapshot = monitor.initial_snapshot();
        let peak_snapshot = monitor.peak_snapshot();
        Some(GpuMemoryReport {
            gpu_index: args.gpu_index,
            max_used_mib: args.max_vram_mib,
            initial_used_mib: initial_snapshot.used_mib,
            peak_used_mib: peak_snapshot.used_mib,
            final_used_mib: final_snapshot.used_mib,
            total_mib: final_snapshot.total_mib,
        })
    } else {
        None
    };
    #[cfg(not(feature = "cuda"))]
    let gpu_memory = None;
    let stage_name = match args.stage {
        Stage::SourcePretrain => "source_pretrain",
        Stage::EncoderDecoder => "encoder_decoder",
        Stage::Cognitive => "cognitive",
        Stage::Joint => "joint",
    };
    let checkpoint = master_model.checkpoint_bytes()?;
    let model_id = format!("native.developer-agent.{}", &sha256(&checkpoint)[..16]);
    let model_artifact_bytes = encode_artifact(
        &master_model,
        JointModelConfig::from(config),
        &model_id,
        stage_name,
        u64::try_from(args.steps)?,
        "jev_lab.developer_agent_train",
        TRAINER_REVISION,
        args.seed,
        &hashes.0,
        &hashes.1,
        &hashes.2,
    )?;
    let model_artifact_sha256 = sha256(&model_artifact_bytes);
    write_atomic(
        &args.output.join("joint-developer-model.cgf"),
        &model_artifact_bytes,
    )?;
    let training_update_latency = summarize_millis(&training_update_millis);
    let inference_yield_latency = summarize_millis(&inference_yield_millis);
    let host_process_peak_rss_kib = process_rss.finish();
    let final_loss_scale = (args.precision == Precision::F16Mixed).then(|| {
        dynamic_scaler
            .as_ref()
            .map_or(args.loss_scale, DynamicLossScaler::scale)
    });
    let report = Report {
        trainer_revision: TRAINER_REVISION,
        trainer_executable_sha256,
        completed_updates: args.steps,
        stage: args.stage,
        trainable_modules: trainable_modules.clone(),
        device: args.device,
        precision: args.precision,
        loss_scale: (args.precision == Precision::F16Mixed).then_some(args.loss_scale),
        dynamic_loss_scale: args.dynamic_loss_scale,
        final_loss_scale,
        loss_scale_backoffs: dynamic_scaler
            .as_ref()
            .map_or(0, DynamicLossScaler::backoff_count),
        loss_scale_growths: dynamic_scaler
            .as_ref()
            .map_or(0, DynamicLossScaler::growth_count),
        pretraining_parent_pin,
        activation_checkpointing: args.activation_checkpointing,
        gradient_accumulation: args.gradient_accumulation,
        micro_batch_size: args.micro_batch_size,
        max_episode_context_bytes: args.max_episode_context_bytes,
        max_episode_target_bytes: args.max_episode_target_bytes,
        learning_rate: args.learning_rate,
        seed: args.seed,
        cpu_prefetch_capacity_samples: CPU_PREFETCH_SAMPLES,
        cpu_prefetch_max_working_bytes: MAX_PREFETCH_WORKING_BYTES,
        cpu_prefetch_wait_millis: u64::try_from(cpu_prefetch_wait.as_millis()).unwrap_or(u64::MAX),
        dataset_objective: if args.stage == Stage::SourcePretrain {
            "source-continuation/v1"
        } else {
            "developer-agent-episode/v1"
        },
        verified_agent_labels_present: (args.stage == Stage::SourcePretrain).then_some(false),
        train_source_examples: train.source_count(),
        validation_source_examples: validation.source_count(),
        test_source_examples: test.source_count(),
        train_episodes: train.episode_count(),
        validation_episodes: validation.episode_count(),
        test_episodes: test.episode_count(),
        train_dataset_sha256: hashes.0.clone(),
        replay_dataset_sha256: replay_sha256.clone(),
        replay_episodes: replay.as_ref().map_or(0, |split| split.episode_count()),
        replay_interval,
        validation_dataset_sha256: hashes.1.clone(),
        test_dataset_sha256: hashes.2.clone(),
        model_artifact: "joint-developer-model.cgf".into(),
        model_artifact_sha256,
        model_artifact_bytes: model_artifact_bytes.len(),
        initial_validation_loss,
        initial_test_loss,
        validation_loss,
        test_loss,
        update_wall_millis,
        updates_per_second,
        training_update_latency,
        gpu_memory,
        host_process_peak_rss_kib,
        inference_yield_count,
        inference_yield_elapsed_millis: u64::try_from(inference_yield_elapsed.as_millis())
            .unwrap_or(u64::MAX),
        inference_yield_latency,
        learned_competence_claimed: false,
        evaluator_id: "joint_developer.same_runner_held_out.v1",
        evaluator_independent: false,
        held_out_examples: if args.stage == Stage::SourcePretrain {
            test.source_count()
        } else {
            test.episode_count()
        },
        metric_name: "test_loss",
        metric_value: test_loss,
        optimizer_updates: args.steps,
        trainer_sha256: args.job_trainer_sha256.clone(),
        dataset_identity: serde_json::json!({
            "role": if args.stage == Stage::SourcePretrain { "pretraining" } else { "expert" },
            "seed": args.seed,
            "dataset_sha256": args.job_dataset_sha256,
            "train_split_sha256": hashes.0,
            "replay_split_sha256": replay_sha256,
            "replay_interval": replay_interval,
            "validation_split_sha256": hashes.1,
            "test_split_sha256": hashes.2,
        }),
    };
    write_atomic(
        &args.output.join("evaluation-report.json"),
        &serde_json::to_vec_pretty(&report)?,
    )?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

fn evaluate(
    model: &JointDeveloperModel,
    examples: &TrainingSplit,
    device: &Device,
    check_device_memory: &mut dyn FnMut() -> Result<()>,
) -> Result<f64> {
    let model = model.clone().valid();
    let mut sum = 0.0;
    for index in 0..examples.len() {
        check_device_memory()?;
        let loss = examples.loss(&model, index, device)?.into_scalar::<f32>();
        ensure!(loss.is_finite(), "non-finite evaluation loss");
        sum += f64::from(loss);
        check_device_memory()?;
    }
    Ok(sum / examples.len() as f64)
}

fn validate_training_splits_disjoint(
    train: &TrainingSplit,
    validation: &TrainingSplit,
    test: &TrainingSplit,
) -> Result<()> {
    ensure!(
        matches!(
            (train, validation, test),
            (
                TrainingSplit::DeveloperEpisodes(_),
                TrainingSplit::DeveloperEpisodes(_),
                TrainingSplit::DeveloperEpisodes(_)
            ) | (
                TrainingSplit::SourceContinuation(_),
                TrainingSplit::SourceContinuation(_),
                TrainingSplit::SourceContinuation(_)
            )
        ),
        "training, validation and test datasets must use one objective"
    );
    let train_repos = train.repository_families();
    let validation_repos = validation.repository_families();
    let test_repos = test.repository_families();
    ensure!(
        train_repos.is_disjoint(&validation_repos),
        "repository identities overlap between train and validation"
    );
    ensure!(
        train_repos.is_disjoint(&test_repos),
        "repository identities overlap between train and test"
    );
    ensure!(
        validation_repos.is_disjoint(&test_repos),
        "repository identities overlap between validation and test"
    );
    Ok(())
}

fn validate_replay_disjoint_from_held_out(
    replay: &TrainingSplit,
    validation: &TrainingSplit,
    test: &TrainingSplit,
) -> Result<()> {
    ensure!(
        matches!(
            (replay, validation, test),
            (
                TrainingSplit::DeveloperEpisodes(_),
                TrainingSplit::DeveloperEpisodes(_),
                TrainingSplit::DeveloperEpisodes(_)
            )
        ),
        "experience replay requires developer episode datasets"
    );
    let replay_repos = replay.repository_families();
    ensure!(
        replay_repos.is_disjoint(&validation.repository_families()),
        "replay repository identities overlap validation"
    );
    ensure!(
        replay_repos.is_disjoint(&test.repository_families()),
        "replay repository identities overlap test"
    );
    Ok(())
}

/// Deterministically interleave one replay row after every `replay_interval`
/// primary rows. The global sample slot makes resumed runs use the same order.
fn select_training_example<'a>(
    train: &'a TrainingSplit,
    replay: Option<&'a TrainingSplit>,
    sample_slot: usize,
    replay_interval: usize,
) -> (&'a TrainingSplit, usize) {
    if let Some(replay) = replay {
        let period = replay_interval + 1;
        if sample_slot % period == replay_interval {
            return (replay, (sample_slot / period) % replay.len());
        }
        let replay_rows_before = sample_slot / period;
        return (train, (sample_slot - replay_rows_before) % train.len());
    }
    (train, sample_slot % train.len())
}

fn canonical_inference_demand_directory(path: &Path) -> Result<PathBuf> {
    ensure!(
        !path.as_os_str().is_empty() && path.as_os_str().len() <= 4096,
        "inference-demand-directory must be a non-empty path no longer than 4096 bytes"
    );
    // This uses the shared helper's symlink, permission, marker-count, and stale
    // marker checks before pinning the canonical directory identity.
    cogfabric_jev_model::training_control::inference_is_active(path)?;
    let canonical = fs::canonicalize(path).context("Resolve inference-demand-directory")?;
    ensure!(
        canonical.as_os_str().len() <= 4096,
        "canonical inference-demand-directory exceeds 4096 bytes"
    );
    Ok(canonical)
}

fn yield_for_inference_demand(directory: &Path) -> Result<Option<Duration>> {
    if !cogfabric_jev_model::training_control::inference_is_active(directory)? {
        return Ok(None);
    }
    let start = Instant::now();
    cogfabric_jev_model::training_control::wait_until_inference_idle(directory)?;
    Ok(Some(start.elapsed()))
}

struct Checkpoint {
    header: CheckpointHeader,
    model: Vec<u8>,
    optimizer: Vec<u8>,
}
fn save_checkpoint(
    path: &Path,
    model: &JointDeveloperModel,
    optimizer: &ModuleOptimizer,
    mut header: CheckpointHeader,
) -> Result<()> {
    let model_bytes = model.checkpoint_bytes()?;
    let optimizer_bytes = optimizer.clone().into_bytes()?.to_vec();
    header.model_sha256 = sha256(&model_bytes);
    header.optimizer_sha256 = sha256(&optimizer_bytes);
    let header_bytes = serde_json::to_vec(&header)?;
    let mut bytes = Vec::new();
    bytes.extend_from_slice(MAGIC);
    bytes.extend_from_slice(&u32::try_from(header_bytes.len())?.to_be_bytes());
    bytes.extend_from_slice(&header_bytes);
    bytes.extend_from_slice(&u64::try_from(model_bytes.len())?.to_be_bytes());
    bytes.extend_from_slice(&model_bytes);
    bytes.extend_from_slice(&u64::try_from(optimizer_bytes.len())?.to_be_bytes());
    bytes.extend_from_slice(&optimizer_bytes);
    ensure!(
        bytes.len() <= MAX_CHECKPOINT_BYTES,
        "joint checkpoint exceeds 256 MiB"
    );
    let temp = path.with_extension(format!("checkpoint.{}.tmp", uuid::Uuid::new_v4()));
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&temp)?;
    file.write_all(&bytes)?;
    file.sync_all()?;
    fs::rename(&temp, path)?;
    if let Some(parent) = path.parent() {
        fs::File::open(parent)?.sync_all()?;
    }
    Ok(())
}
fn read_checkpoint(path: &Path) -> Result<Checkpoint> {
    let bytes = read_bounded(path, MAX_CHECKPOINT_BYTES)?;
    ensure!(bytes.starts_with(MAGIC), "invalid joint checkpoint magic");
    let mut cursor = 8usize;
    let header_len = take_u32(&bytes, &mut cursor)?;
    ensure!(
        header_len <= 32 * 1024,
        "joint checkpoint header exceeds limit"
    );
    let header_end = cursor
        .checked_add(header_len)
        .context("checkpoint header overflow")?;
    ensure!(header_end <= bytes.len(), "truncated checkpoint header");
    let header: CheckpointHeader = serde_json::from_slice(&bytes[cursor..header_end])?;
    ensure!(
        header.format_version == 3 && header.trainer_revision == TRAINER_REVISION,
        "joint checkpoint format is incompatible with trainer-pinned FP32-master training"
    );
    cursor = header_end;
    let model_len = take_u64(&bytes, &mut cursor)?;
    let model_end = cursor
        .checked_add(model_len)
        .context("checkpoint model overflow")?;
    ensure!(model_end <= bytes.len(), "truncated checkpoint model");
    let model = bytes[cursor..model_end].to_vec();
    cursor = model_end;
    let optimizer_len = take_u64(&bytes, &mut cursor)?;
    let optimizer_end = cursor
        .checked_add(optimizer_len)
        .context("checkpoint optimizer overflow")?;
    ensure!(
        optimizer_end == bytes.len(),
        "truncated or trailing checkpoint data"
    );
    let optimizer = bytes[cursor..optimizer_end].to_vec();
    ensure!(
        sha256(&model) == header.model_sha256 && sha256(&optimizer) == header.optimizer_sha256,
        "joint checkpoint component hash mismatch"
    );
    Ok(Checkpoint {
        header,
        model,
        optimizer,
    })
}
fn take_u32(bytes: &[u8], cursor: &mut usize) -> Result<usize> {
    let end = cursor
        .checked_add(4)
        .context("checkpoint offset overflow")?;
    ensure!(end <= bytes.len(), "truncated checkpoint length");
    let v = u32::from_be_bytes(bytes[*cursor..end].try_into()?);
    *cursor = end;
    Ok(v as usize)
}
fn take_u64(bytes: &[u8], cursor: &mut usize) -> Result<usize> {
    let end = cursor
        .checked_add(8)
        .context("checkpoint offset overflow")?;
    ensure!(end <= bytes.len(), "truncated checkpoint length");
    let v = u64::from_be_bytes(bytes[*cursor..end].try_into()?);
    *cursor = end;
    usize::try_from(v).context("checkpoint component exceeds address space")
}
fn read_bounded(path: &Path, max: usize) -> Result<Vec<u8>> {
    let mut b = Vec::new();
    fs::File::open(path)?
        .take(u64::try_from(max)?.saturating_add(1))
        .read_to_end(&mut b)?;
    ensure!(
        b.len() <= max,
        "{} exceeds configured byte limit",
        path.display()
    );
    Ok(b)
}
fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let temp = path.with_extension(format!("report.{}.tmp", uuid::Uuid::new_v4()));
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&temp)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    fs::rename(temp, path)?;
    if let Some(parent) = path.parent() {
        fs::File::open(parent)?.sync_all()?;
    }
    Ok(())
}
fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

/// Hash the running executable itself so replacing its path while this process
/// runs cannot make a resumed checkpoint appear compatible with new bytes.
fn effective_executable_sha256() -> Result<String> {
    #[cfg(target_os = "linux")]
    let mut executable =
        fs::File::open("/proc/self/exe").context("open effective running trainer executable")?;
    #[cfg(not(target_os = "linux"))]
    let mut executable =
        fs::File::open(std::env::current_exe()?).context("open trainer executable")?;

    let mut digest = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let count = executable.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        digest.update(&buffer[..count]);
    }
    Ok(format!("{:x}", digest.finalize()))
}

#[cfg(test)]
mod episode_limit_tests {
    use super::*;
    use cogfabric_jev_lab::joint_developer_training::{DeveloperEpisode, DeveloperTurn};

    fn episode_split(repository_id: &str) -> Vec<u8> {
        let source = "fn value() { 1 }";
        let output = "fn value() { 2 }";
        serde_json::to_vec(&serde_json::json!({
            "schema_version": 2,
            "episodes": [{
                "episode_id": format!("episode-{repository_id}"),
                "repository": {
                    "repository_id": repository_id,
                    "url": format!("https://example.test/{repository_id}"),
                    "commit": "deadbeef",
                    "license": "MIT",
                    "source_sha256": "a".repeat(64),
                    "dataset_id": "hash-race-fixture"
                },
                "objective": "Change the returned value",
                "source_context": [{
                    "path": "src/lib.rs",
                    "language": "rust",
                    "content": source,
                    "sha256": sha256(source.as_bytes())
                }],
                "steps": [{
                    "step_id": "step-1",
                    "input_text": "Change the returned value",
                    "agent_request_messages": [],
                    "agent_trace_provenance": null,
                    "tool_results": [],
                    "target_text": null,
                    "target_code": output,
                    "target_patch": null,
                    "target_tool_call": null,
                    "target_tool_calls": [],
                    "praxis_action": 0,
                    "noesis_candidate_features": [0.25, 0.75],
                    "noesis_candidate_label": 0,
                    "noesis_control_label": 0,
                    "verification_succeeded": true
                }],
                "verification_outcomes": [],
                "compiled_verification": {
                    "final_step_id": "step-1",
                    "final_target_kind": "code",
                    "checker": "fixture.checker",
                    "criterion": null,
                    "result_sha256": sha256(output.as_bytes()),
                    "verification_event_sha256": "b".repeat(64)
                },
                "outcome": "success"
            }]
        }))
        .unwrap()
    }

    #[test]
    fn training_split_hash_and_examples_use_the_same_captured_bytes() {
        let path =
            std::env::temp_dir().join(format!("cgf-pinned-split-{}.json", uuid::Uuid::new_v4()));
        let captured = episode_split("captured-repository");
        let replacement = episode_split("replacement-repository");
        fs::write(&path, &captured).unwrap();
        let bounded = read_bounded(&path, MAX_DATASET_BYTES).unwrap();
        fs::write(&path, &replacement).unwrap();

        let (split, digest) = load_training_split(&bounded, Stage::Joint, "train").unwrap();
        assert_eq!(digest, sha256(&captured));
        let TrainingSplit::DeveloperEpisodes(episodes) = split else {
            panic!("joint stage must load developer episodes")
        };
        assert_eq!(episodes[0].repository_id, "captured-repository");
        assert_ne!(digest, sha256(&replacement));
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn episode_caps_bound_aggregate_unroll_before_training() {
        let split = TrainingSplit::DeveloperEpisodes(vec![DeveloperEpisode {
            repository_id: "fixture/repo".into(),
            outcome_label: 0,
            turns: vec![
                DeveloperTurn {
                    source_context: b"source".to_vec(),
                    objective: "goal".into(),
                    tool_result_context: b"result".to_vec(),
                    output_target: b"target".to_vec(),
                    praxis_action: Some(0),
                    noesis_candidate_features: Some(vec![0.5]),
                    noesis_candidate_label: Some(0),
                    noesis_control_label: Some(0),
                    verification_succeeded: Some(true),
                },
                DeveloperTurn {
                    source_context: b"source".to_vec(),
                    objective: "goal".into(),
                    tool_result_context: b"result".to_vec(),
                    output_target: b"target".to_vec(),
                    praxis_action: Some(0),
                    noesis_candidate_features: Some(vec![0.5]),
                    noesis_candidate_label: Some(0),
                    noesis_control_label: Some(0),
                    verification_succeeded: Some(true),
                },
            ],
        }]);

        // Per-turn records fit, but the episode's aggregate unroll is rejected.
        assert!(split.validate_example_limits(32, 12).is_ok());
        assert!(split.validate_example_limits(31, 12).is_err());
        assert!(split.validate_example_limits(32, 11).is_err());
    }
}

fn cast_model<M: Module>(model: M, dtype: FloatDType) -> M {
    struct FloatDtypeMapper(FloatDType);
    impl ModuleMapper for FloatDtypeMapper {
        fn map_float<const D: usize>(&mut self, parameter: Param<Tensor<D>>) -> Param<Tensor<D>> {
            let dtype = self.0;
            let trainable = parameter.is_require_grad();
            parameter.map(|tensor| {
                // Parameter casts are synchronization boundaries: create fresh
                // leaves so the compute copy records gradients for itself.
                let tensor = tensor.cast(dtype).detach();
                if trainable {
                    tensor.require_grad()
                } else {
                    tensor
                }
            })
        }
    }

    model.map(&mut FloatDtypeMapper(dtype))
}

fn accumulate_fp32_gradients<M: Module>(
    model: &M,
    accumulated: &mut GradientsParams,
    mut incoming: GradientsParams,
) {
    struct Accumulator<'a> {
        accumulated: &'a mut GradientsParams,
        incoming: &'a mut GradientsParams,
    }
    impl ModuleVisitor for Accumulator<'_> {
        fn visit_float<const D: usize>(&mut self, parameter: &Param<Tensor<D>>) {
            let Some(incoming) = self.incoming.remove::<D>(parameter.id) else {
                return;
            };
            let incoming = incoming.cast(FloatDType::F32);
            let combined = match self.accumulated.remove::<D>(parameter.id) {
                Some(previous) => previous.cast(FloatDType::F32).add(incoming),
                None => incoming,
            };
            self.accumulated.register(parameter.id, combined);
        }
    }

    model.visit(&mut Accumulator {
        accumulated,
        incoming: &mut incoming,
    });
}

fn try_unscale_gradients<M: Module>(
    model: &M,
    mut gradients: GradientsParams,
    loss_scale: f32,
) -> Result<Option<GradientsParams>> {
    ensure!(
        loss_scale.is_finite() && loss_scale >= 1.0,
        "gradient loss scale must be finite and at least one"
    );
    let mut visitor = GradientUnscaler {
        gradients: &mut gradients,
        loss_scale,
        all_finite: None,
    };
    model.visit(&mut visitor);
    let all_finite = visitor
        .all_finite
        .take()
        .map(|finite| finite.into_scalar::<bool>())
        .unwrap_or(true);
    Ok(all_finite.then_some(gradients))
}

#[cfg(test)]
fn unscale_gradients<M: Module>(
    model: &M,
    gradients: GradientsParams,
    loss_scale: f32,
) -> Result<GradientsParams> {
    try_unscale_gradients(model, gradients, loss_scale)?
        .context("non-finite unscaled gradient; abort before optimizer update")
}

struct ValidatedArgsPins {
    replay_interval: usize,
    parent_candidate_pin: Option<ParentCandidatePin>,
    pretraining_parent_pin: Option<PretrainingParentPin>,
}

fn is_lowercase_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
}

fn validate_args(args: &Args) -> Result<ValidatedArgsPins> {
    ensure!(
        (1..=64).contains(&args.gradient_accumulation) && (1..=16).contains(&args.micro_batch_size),
        "gradient-accumulation must be 1..=64 and micro-batch-size 1..=16"
    );
    ensure!(
        args.steps > 0 && args.steps <= 1_000_000,
        "steps must be in 1..=1000000"
    );
    ensure!(
        args.replay_train.is_some() == args.replay_interval.is_some(),
        "--replay-train and --replay-interval must be supplied together"
    );
    let replay_interval = args.replay_interval.unwrap_or(0);
    if args.replay_train.is_some() {
        ensure!(
            args.stage != Stage::SourcePretrain,
            "experience replay is supported only for developer episode stages"
        );
        ensure!(
            (1..=64).contains(&replay_interval),
            "replay-interval must be 1..=64"
        );
    }
    ensure!(
        (1..=16 * 1024 * 1024).contains(&args.max_episode_context_bytes)
            && (1..=4 * 1024 * 1024).contains(&args.max_episode_target_bytes),
        "episode context cap must be 1..=16777216 bytes and target cap 1..=4194304 bytes"
    );
    ensure!(
        args.learning_rate.is_finite() && args.learning_rate > 0.0,
        "learning-rate must be positive and finite"
    );
    ensure!(
        args.job_dataset_sha256.as_ref().is_some() == args.job_trainer_sha256.as_ref().is_some(),
        "durable dataset and trainer pins must be supplied together"
    );
    let parent_identity_fields = [
        args.parent_candidate_id.is_some(),
        args.parent_candidate_version.is_some(),
        args.parent_artifact_sha256.is_some(),
    ];
    ensure!(
        parent_identity_fields.iter().all(|present| *present)
            || parent_identity_fields.iter().all(|present| !*present),
        "parent candidate identity must be complete"
    );
    ensure!(
        args.init_candidate_artifact.is_none()
            || (parent_identity_fields.iter().all(|present| *present)
                && args.stage == Stage::Joint
                && !args.resume
                && args.init_from.is_none()
                && args.init_pretraining_artifact.is_none()),
        "candidate initialization requires a pinned fresh joint stage and cannot combine with resume or --init-from"
    );
    ensure!(
        args.parent_candidate_id.is_none()
            || args.stage == Stage::Joint
                && (args.resume || args.init_candidate_artifact.is_some()),
        "a fresh parent-pinned joint stage must initialize from its parent artifact"
    );
    ensure!(
        args.pretraining_job_id.is_some() == args.pretraining_artifact_sha256.is_some(),
        "pretraining parent identity must be complete"
    );
    ensure!(
        args.init_pretraining_artifact.is_none()
            || (args.stage == Stage::Joint
                && args.pretraining_job_id.is_some()
                && !args.resume
                && args.init_from.is_none()
                && args.init_candidate_artifact.is_none()),
        "pretraining artifact initialization requires a pinned fresh joint stage and cannot combine with --resume, --init-from, or --init-candidate-artifact"
    );
    ensure!(
        args.pretraining_job_id.is_none()
            || args.stage == Stage::Joint
                && (args.resume || args.init_pretraining_artifact.is_some()),
        "a pretraining-pinned joint stage must initialize from --init-pretraining-artifact or resume from its checkpoint"
    );
    ensure!(
        args.parent_candidate_id.is_none() || args.pretraining_job_id.is_none(),
        "parent candidate pin and pretraining parent pin cannot both be set"
    );
    let parent_candidate_pin = match (
        args.parent_candidate_id.as_ref(),
        args.parent_candidate_version,
        args.parent_artifact_sha256.as_ref(),
    ) {
        (Some(id), Some(version), Some(artifact_sha256)) => {
            ensure!(
                uuid::Uuid::parse_str(id).is_ok_and(|parsed| parsed.to_string() == *id)
                    && (1..=1_000_000).contains(&version)
                    && is_lowercase_sha256(artifact_sha256),
                "parent candidate identity is malformed"
            );
            Some(ParentCandidatePin {
                id: id.clone(),
                version,
                artifact_sha256: artifact_sha256.clone(),
            })
        }
        (None, None, None) => None,
        _ => anyhow::bail!("parent candidate identity must be complete"),
    };
    let pretraining_parent_pin = match (
        args.pretraining_job_id.as_ref(),
        args.pretraining_artifact_sha256.as_ref(),
    ) {
        (Some(job_id), Some(artifact_sha256)) => {
            ensure!(
                uuid::Uuid::parse_str(job_id).is_ok_and(|parsed| parsed.to_string() == *job_id)
                    && is_lowercase_sha256(artifact_sha256),
                "pretraining parent identity is malformed"
            );
            Some(PretrainingParentPin {
                job_id: job_id.clone(),
                artifact_sha256: artifact_sha256.clone(),
            })
        }
        (None, None) => None,
        _ => anyhow::bail!("pretraining parent identity must be complete"),
    };
    for hash in [
        args.job_dataset_sha256.as_deref(),
        args.job_trainer_sha256.as_deref(),
    ]
    .into_iter()
    .flatten()
    {
        ensure!(
            is_lowercase_sha256(hash),
            "durable training pin must be a lowercase SHA-256 value"
        );
    }
    ensure!(
        args.loss_scale.is_finite() && (1.0..=65536.0).contains(&args.loss_scale),
        "loss-scale must be finite and in 1..=65536"
    );
    ensure!(
        !args.dynamic_loss_scale || args.precision == Precision::F16Mixed,
        "--dynamic-loss-scale requires --precision f16-mixed"
    );
    ensure!(
        args.min_loss_scale.is_finite()
            && (1.0..=65536.0).contains(&args.min_loss_scale)
            && args.min_loss_scale <= args.loss_scale,
        "min-loss-scale must be finite, in 1..=65536, and <= --loss-scale"
    );
    ensure!(
        args.max_loss_scale.is_finite()
            && (1.0..=65536.0).contains(&args.max_loss_scale)
            && args.max_loss_scale >= args.loss_scale,
        "max-loss-scale must be finite, in 1..=65536, and >= --loss-scale"
    );
    ensure!(
        (1..=10_000).contains(&args.loss_scale_growth_interval),
        "loss-scale-growth-interval must be in 1..=10000"
    );
    ensure!(
        args.monitor_interval_seconds > 0 && args.monitor_interval_seconds <= 60,
        "monitor interval must be 1..=60 seconds"
    );
    ensure!(
        args.max_vram_mib > 0 && args.max_vram_mib <= MAX_GPU_MEMORY_MIB,
        "max-vram-mib must be in 1..=8192 and no greater than the selected GPU's physical memory"
    );
    ensure!(
        !(args.device == Compute::Cpu && args.precision == Precision::F16Mixed),
        "f16-mixed requires CUDA; no silent precision fallback is permitted"
    );
    ensure!(
        !(args.resume && args.init_from.is_some()),
        "--resume and --init-from are mutually exclusive"
    );
    Ok(ValidatedArgsPins {
        replay_interval,
        parent_candidate_pin,
        pretraining_parent_pin,
    })
}

fn prepare_slot_sample(
    split: &TrainingSplit,
    index: usize,
    config: &JointModelConfig,
) -> Result<PreparedTrainingSample> {
    let sample = split.prepare_sample(index, config)?;
    let bytes = sample.storage_bytes()?;
    ensure!(
        bytes <= MAX_PREFETCH_SAMPLE_BYTES,
        "prepared sample is {bytes} bytes, above the CPU prefetch bound {MAX_PREFETCH_SAMPLE_BYTES}"
    );
    Ok(sample)
}

enum UpdateAttemptOutcome {
    Finite {
        gradients: GradientsParams,
        mean_loss: f64,
    },
    NonFinite {
        consumed_from_prefetcher: usize,
    },
}

#[allow(clippy::too_many_arguments)]
fn attempt_update(
    model: &JointDeveloperModel,
    device: &Device,
    precision: Precision,
    active_loss_scale: f32,
    gradient_accumulation: usize,
    micro_batch_size: usize,
    allow_non_finite_retry: bool,
    train: &TrainingSplit,
    replay: Option<&TrainingSplit>,
    replay_interval: usize,
    model_config: &JointModelConfig,
    update_first_slot: usize,
    use_prefetcher: bool,
    prefetcher: &TrainingSamplePrefetcher,
    cpu_prefetch_wait: &mut Duration,
    mut frozen_encoder_cache: Option<(&str, &mut FrozenEncoderRepresentationCache)>,
    check_device_memory: &mut dyn FnMut() -> Result<()>,
) -> Result<UpdateAttemptOutcome> {
    let batch_size = gradient_accumulation * micro_batch_size;
    let mut accumulated_gradients = GradientsParams::new();
    let mut loss_total = 0.0f64;
    let mut consumed_from_prefetcher = if use_prefetcher { 0 } else { batch_size };
    let mut slot_offset = 0usize;

    for _micro in 0..gradient_accumulation {
        let mut micro_loss = None;
        for _row in 0..micro_batch_size {
            check_device_memory()?;
            let sample = if use_prefetcher {
                let (sample, wait) = prefetcher.next()?;
                consumed_from_prefetcher = consumed_from_prefetcher.saturating_add(1);
                *cpu_prefetch_wait = cpu_prefetch_wait.saturating_add(wait);
                sample
            } else {
                let sample_slot = update_first_slot.saturating_add(slot_offset);
                let (split, index) =
                    select_training_example(train, replay, sample_slot, replay_interval);
                prepare_slot_sample(split, index, model_config)?
            };
            slot_offset = slot_offset.saturating_add(1);
            let loss = match frozen_encoder_cache.as_mut() {
                Some((encoder_sha256, cache)) => {
                    sample.loss(model, device, Some((encoder_sha256, *cache)))?
                }
                None => sample.loss(model, device, None)?,
            };
            let raw_loss = loss.clone().into_scalar::<f32>();
            if !raw_loss.is_finite() {
                if allow_non_finite_retry {
                    return Ok(UpdateAttemptOutcome::NonFinite {
                        consumed_from_prefetcher,
                    });
                }
                anyhow::bail!("non-finite training loss; stop before optimizer update");
            }
            loss_total += f64::from(raw_loss);
            let normalized = loss / batch_size as f32;
            let scaled = if precision == Precision::F16Mixed {
                normalized * active_loss_scale
            } else {
                normalized
            };
            if !scaled.clone().into_scalar::<f32>().is_finite() {
                if allow_non_finite_retry {
                    return Ok(UpdateAttemptOutcome::NonFinite {
                        consumed_from_prefetcher,
                    });
                }
                anyhow::bail!(
                    "loss scaling produced a non-finite value; stop before optimizer update"
                );
            }
            micro_loss = Some(match micro_loss {
                Some(sum) => sum + scaled,
                None => scaled,
            });
        }
        let loss = micro_loss.expect("micro-batch size is validated");
        let raw_gradients = loss.backward();
        check_device_memory()?;
        let gradients = GradientsParams::from_grads(raw_gradients, model);
        accumulate_fp32_gradients(model, &mut accumulated_gradients, gradients);
    }

    match try_unscale_gradients(model, accumulated_gradients, active_loss_scale)? {
        Some(gradients) => Ok(UpdateAttemptOutcome::Finite {
            gradients,
            mean_loss: loss_total / batch_size as f64,
        }),
        None if allow_non_finite_retry => Ok(UpdateAttemptOutcome::NonFinite {
            consumed_from_prefetcher,
        }),
        None => anyhow::bail!("non-finite unscaled gradient; abort before optimizer update"),
    }
}

#[derive(Clone, Debug, PartialEq)]
struct DynamicLossScaler {
    current_scale: f32,
    min_scale: f32,
    max_scale: f32,
    growth_interval: usize,
    good_steps: usize,
    backoff_count: usize,
    growth_count: usize,
}

impl DynamicLossScaler {
    fn new(
        initial_scale: f32,
        min_scale: f32,
        max_scale: f32,
        growth_interval: usize,
    ) -> Result<Self> {
        Self::from_checkpoint(initial_scale, min_scale, max_scale, growth_interval, 0)
    }

    fn from_checkpoint(
        current_scale: f32,
        min_scale: f32,
        max_scale: f32,
        growth_interval: usize,
        good_steps: usize,
    ) -> Result<Self> {
        ensure!(
            min_scale.is_finite()
                && max_scale.is_finite()
                && current_scale.is_finite()
                && (1.0..=65536.0).contains(&min_scale)
                && (1.0..=65536.0).contains(&max_scale)
                && min_scale <= current_scale
                && current_scale <= max_scale,
            "dynamic loss scale bounds or current scale are invalid"
        );
        ensure!(
            (1..=10_000).contains(&growth_interval),
            "dynamic loss scale growth interval must be in 1..=10000"
        );
        ensure!(
            good_steps < growth_interval,
            "dynamic loss scale good-step counter exceeds growth interval"
        );
        Ok(Self {
            current_scale,
            min_scale,
            max_scale,
            growth_interval,
            good_steps,
            backoff_count: 0,
            growth_count: 0,
        })
    }

    fn scale(&self) -> f32 {
        self.current_scale
    }

    fn good_steps(&self) -> usize {
        self.good_steps
    }

    fn backoff_count(&self) -> usize {
        self.backoff_count
    }

    fn growth_count(&self) -> usize {
        self.growth_count
    }

    fn on_non_finite(&mut self) -> Result<f32> {
        self.good_steps = 0;
        ensure!(
            self.current_scale > self.min_scale,
            "non-finite F16 loss or gradients at minimum loss scale {}; aborting before optimizer update",
            self.min_scale
        );
        self.current_scale = (self.current_scale * 0.5).max(self.min_scale);
        self.backoff_count = self.backoff_count.saturating_add(1);
        Ok(self.current_scale)
    }

    fn on_finite_step(&mut self) {
        self.good_steps = self.good_steps.saturating_add(1);
        if self.good_steps >= self.growth_interval {
            self.good_steps = 0;
            if self.current_scale < self.max_scale {
                self.current_scale = (self.current_scale * 2.0).min(self.max_scale);
                self.growth_count = self.growth_count.saturating_add(1);
            }
        }
    }
}

/// Adam optimizer wrapper preserving FP32 moment state across burnpack
/// save/load even when `Device::default()` (e.g. `Cuda(0)`) is configured to
/// `FloatDType::F16`.
#[derive(Clone)]
struct Fp32MasterAdam {
    inner: Adam,
}

impl Fp32MasterAdam {
    fn new() -> Self {
        Self {
            inner: AdamConfig::new().build(),
        }
    }
}

fn init_fp32_master_adam() -> ModuleOptimizer {
    ModuleOptimizer::from(Fp32MasterAdam::new())
}

#[derive(Clone)]
struct Fp32MasterAdamState<const D: usize> {
    inner: AdamState<D>,
}

impl<const D: usize> Fp32MasterAdamState<D> {
    fn into_f32_inner(self) -> AdamState<D> {
        force_adam_state_f32(self.inner)
    }
}

fn force_adam_state_f32<const D: usize>(state: AdamState<D>) -> AdamState<D> {
    AdamState::new(AdaptiveMomentumState {
        time: state.momentum.time,
        moment_1: state.momentum.moment_1.cast(FloatDType::F32),
        moment_2: state.momentum.moment_2.cast(FloatDType::F32),
        max_moment_2: state
            .momentum
            .max_moment_2
            .map(|tensor| tensor.cast(FloatDType::F32)),
    })
}

fn unflatten_f32_tensor<const D: usize>(
    src: &mut StateSource,
    prefix: &str,
    leaf: &str,
    device: &Device,
) -> Option<Tensor<D>> {
    src.take_tensor(prefix, leaf)
        .map(|data| Tensor::<D>::from_data(data, (device, DType::F32)).cast(FloatDType::F32))
}

impl<const D: usize> RecordState for Fp32MasterAdamState<D> {
    fn state_flatten(&self, prefix: &str, out: &mut StateSink) {
        RecordState::state_flatten(&self.inner, prefix, out);
    }

    fn state_unflatten(prefix: &str, src: &mut StateSource, device: &Device) -> Option<Self> {
        let momentum_prefix = join_path(prefix, "momentum");
        let time = src
            .take_scalar(&momentum_prefix, "time")
            .and_then(|scalar| usize::try_from(scalar).ok())?;
        let moment_1 = unflatten_f32_tensor(src, &momentum_prefix, "moment_1", device)?;
        let moment_2 = unflatten_f32_tensor(src, &momentum_prefix, "moment_2", device)?;
        let max_moment_2 = unflatten_f32_tensor(src, &momentum_prefix, "max_moment_2", device);
        Some(Self {
            inner: AdamState::new(AdaptiveMomentumState {
                time,
                moment_1,
                moment_2,
                max_moment_2,
            }),
        })
    }
}

impl Optimizer for Fp32MasterAdam {
    type State<const D: usize> = Fp32MasterAdamState<D>;

    fn step<const D: usize>(
        &self,
        lr: LearningRate,
        tensor: Tensor<D>,
        grad: Tensor<D>,
        state: Option<Self::State<D>>,
    ) -> (Tensor<D>, Option<Self::State<D>>) {
        let (updated, state) = self.inner.step(
            lr,
            tensor.cast(FloatDType::F32),
            grad.cast(FloatDType::F32),
            state.map(Fp32MasterAdamState::into_f32_inner),
        );
        (
            updated.cast(FloatDType::F32),
            state.map(|inner| Fp32MasterAdamState {
                inner: force_adam_state_f32(inner),
            }),
        )
    }

    fn to_device<const D: usize>(state: Self::State<D>, device: &Device) -> Self::State<D> {
        let inner = <Adam as Optimizer>::to_device(state.inner, device);
        Fp32MasterAdamState {
            inner: force_adam_state_f32(inner),
        }
    }
}

struct GradientUnscaler<'a> {
    gradients: &'a mut GradientsParams,
    loss_scale: f32,
    all_finite: Option<Tensor<1, Bool>>,
}

impl ModuleVisitor for GradientUnscaler<'_> {
    fn visit_float<const D: usize>(&mut self, parameter: &Param<Tensor<D>>) {
        if let Some(gradient) = self.gradients.remove::<D>(parameter.id) {
            let unscaled = gradient.div_scalar(self.loss_scale);
            let finite = unscaled.clone().is_finite().all();
            self.all_finite = Some(match self.all_finite.take() {
                Some(previous) => previous.bool_and(finite),
                None => finite,
            });
            self.gradients.register(parameter.id, unscaled);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::TensorData;
    use cogfabric_jev_lab::joint_developer_training::DeveloperEpisode;
    use cogfabric_jev_model::training_control::InferenceDemandLease;
    use std::{os::unix::fs::PermissionsExt, sync::mpsc, thread, time::Duration};

    #[test]
    fn parent_artifact_hash_mismatch_is_rejected_before_decode() {
        let pin = ParentCandidatePin {
            id: uuid::Uuid::new_v4().to_string(),
            version: 1,
            artifact_sha256: "0".repeat(64),
        };
        let config = JointModelConfig {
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
        assert!(
            load_pinned_parent_checkpoint(b"not an artifact", &pin, &config, &Device::flex(),)
                .is_err()
        );
    }

    #[test]
    fn parent_artifact_loads_exact_joint_model_weights() {
        let config = JointModelConfig {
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
        let device = Device::flex();
        let model = JointDeveloperModel::new(config, &device).unwrap();
        let artifact = encode_artifact(
            &model,
            config,
            "parent-fixture",
            "joint",
            1,
            "jev_lab.developer_agent_train",
            TRAINER_REVISION,
            7,
            &"a".repeat(64),
            &"b".repeat(64),
            &"c".repeat(64),
        )
        .unwrap();
        let pin = ParentCandidatePin {
            id: uuid::Uuid::new_v4().to_string(),
            version: 1,
            artifact_sha256: sha256(&artifact),
        };
        let loaded = load_pinned_parent_checkpoint(&artifact, &pin, &config, &device).unwrap();
        assert_eq!(loaded, model.checkpoint_bytes().unwrap());
    }

    #[test]
    fn latency_summaries_expose_per_update_and_inference_yield_distribution() {
        let summary = summarize_millis(&[0, 5, 10, 20, 30]).unwrap();
        assert_eq!(summary.count, 5);
        assert_eq!(summary.total_millis, 65);
        assert_eq!(summary.min_millis, 0);
        assert_eq!(summary.p50_millis, 10);
        assert_eq!(summary.p95_millis, 30);
        assert_eq!(summary.max_millis, 30);
        assert!((summary.mean_millis - 13.0).abs() < f64::EPSILON);
        assert!(summarize_millis(&[]).is_none());
    }

    #[test]
    fn joint_module_selection_is_explicit_sorted_and_checkpointable() {
        let parsed = Args::try_parse_from([
            "developer_agent_train",
            "--train",
            "train.json",
            "--validation",
            "validation.json",
            "--test",
            "test.json",
            "--output",
            "out",
            "--stage",
            "joint",
            "--trainable-modules",
            "noesis,encoder",
        ])
        .unwrap();
        let (mask, selected) = trainability_for(parsed.stage, &parsed.trainable_modules).unwrap();
        assert_eq!(
            selected,
            [TrainableModule::Encoder, TrainableModule::Noesis]
        );
        assert_eq!(
            mask,
            ModuleTrainability {
                encoder: true,
                praxis: false,
                noesis: true,
                decoder: false,
            }
        );
        assert!(trainability_for(
            Stage::Joint,
            &[TrainableModule::Praxis, TrainableModule::Praxis]
        )
        .is_err());
        assert!(trainability_for(Stage::Cognitive, &[TrainableModule::Encoder]).is_err());
        assert_eq!(
            trainability_for(Stage::Joint, &[]).unwrap().1,
            TrainableModule::all()
        );
    }

    #[test]
    fn cli_module_selection_freezes_unselected_parameters() {
        let device = Device::flex().autodiff();
        let (mask, _) = trainability_for(Stage::Joint, &[TrainableModule::Noesis]).unwrap();
        let model = JointDeveloperModel::new(
            JointModelConfig {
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
            },
            &device,
        )
        .unwrap()
        .set_trainability(mask);
        let episode = DeveloperEpisode {
            repository_id: "selective-fixture".into(),
            outcome_label: 0,
            turns: vec![cogfabric_jev_lab::joint_developer_training::DeveloperTurn {
                source_context: b"fn fixture() {}".to_vec(),
                objective: "inspect source".into(),
                tool_result_context: vec![],
                output_target: b"answer".to_vec(),
                praxis_action: None,
                noesis_candidate_features: Some(vec![0.5]),
                noesis_candidate_label: Some(1),
                noesis_control_label: None,
                verification_succeeded: None,
            }],
        };
        let loss = model
            .forward_episode(&episode, &device)
            .unwrap()
            .noesis_candidate;
        let mut gradients = loss.backward();
        assert!(
            !GradientsParams::from_module(&mut gradients, &model.noesis).is_empty(),
            "selected Noesis parameters must receive gradients"
        );
        assert!(GradientsParams::from_module(&mut gradients, &model.encoder).is_empty());
        assert!(GradientsParams::from_module(&mut gradients, &model.praxis).is_empty());
        assert!(GradientsParams::from_module(&mut gradients, &model.decoder).is_empty());
    }

    #[test]
    fn replay_schedule_is_deterministic_bounded_and_interleaved() {
        let train = TrainingSplit::DeveloperEpisodes(vec![
            DeveloperEpisode {
                repository_id: "primary-a".into(),
                outcome_label: 0,
                turns: vec![],
            },
            DeveloperEpisode {
                repository_id: "primary-b".into(),
                outcome_label: 0,
                turns: vec![],
            },
        ]);
        let replay = TrainingSplit::DeveloperEpisodes(vec![
            DeveloperEpisode {
                repository_id: "replay-a".into(),
                outcome_label: 0,
                turns: vec![],
            },
            DeveloperEpisode {
                repository_id: "replay-b".into(),
                outcome_label: 0,
                turns: vec![],
            },
        ]);
        let schedule = (0..10)
            .map(|slot| {
                let (split, index) = select_training_example(&train, Some(&replay), slot, 2);
                (matches!(split, TrainingSplit::DeveloperEpisodes(rows) if rows[0].repository_id.starts_with("replay")), index)
            })
            .collect::<Vec<_>>();
        assert_eq!(
            schedule,
            vec![
                (false, 0),
                (false, 1),
                (true, 0),
                (false, 0),
                (false, 1),
                (true, 1),
                (false, 0),
                (false, 1),
                (true, 0),
                (false, 0)
            ]
        );
        assert_eq!(
            select_training_example(&train, None, 7, 0).1,
            1,
            "disabling replay preserves deterministic primary-only cycling"
        );
    }

    #[test]
    fn bounded_prefetch_preserves_order_and_reconstructs_resume_slot() {
        let source = |repository: &str, prefix: &str| SourceContinuationExample {
            repository_family_id: repository.into(),
            source_id: format!("{repository}/{prefix}"),
            license: "MIT".into(),
            normalized_source_sha256: "00".repeat(32),
            prefix_utf8: prefix.into(),
            target_utf8: "target".into(),
        };
        let train = Arc::new(TrainingSplit::SourceContinuation(vec![
            source("train", "train-0"),
            source("train", "train-1"),
        ]));
        let replay = Arc::new(TrainingSplit::SourceContinuation(vec![
            source("replay", "replay-0"),
            source("replay", "replay-1"),
        ]));
        let config = JointModelConfig {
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
        assert_eq!(CPU_PREFETCH_SAMPLES, 2);
        assert_eq!(
            MAX_PREFETCH_WORKING_BYTES,
            (CPU_PREFETCH_SAMPLES + 2) * MAX_PREFETCH_SAMPLE_BYTES
        );

        let collect_prefixes = |first_slot, end_slot| {
            let prefetcher = TrainingSamplePrefetcher::start(
                Arc::clone(&train),
                Some(Arc::clone(&replay)),
                2,
                config,
                first_slot,
                end_slot,
            )
            .unwrap();
            (first_slot..end_slot)
                .map(|_| {
                    let (sample, _) = prefetcher.next().unwrap();
                    let PreparedTrainingSample::SourceContinuation(example) = sample else {
                        panic!("source fixture returned an episode")
                    };
                    assert!(example.storage_bytes().unwrap() <= MAX_PREFETCH_SAMPLE_BYTES);
                    String::from_utf8(example.prefix_bytes().to_vec()).unwrap()
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(
            collect_prefixes(0, 6),
            vec!["train-0", "train-1", "replay-0", "train-0", "train-1", "replay-1"]
        );
        assert_eq!(
            collect_prefixes(3, 6),
            vec!["train-0", "train-1", "replay-1"],
            "resume begins at the deterministic global sample slot"
        );
    }

    #[test]
    fn replay_rejects_repository_families_present_in_held_out_splits() {
        let episode = |repository_id: &str| DeveloperEpisode {
            repository_id: repository_id.into(),
            outcome_label: 0,
            turns: vec![],
        };
        let replay = TrainingSplit::DeveloperEpisodes(vec![episode("held-out")]);
        let validation = TrainingSplit::DeveloperEpisodes(vec![episode("held-out")]);
        let test = TrainingSplit::DeveloperEpisodes(vec![episode("test-only")]);
        assert!(validate_replay_disjoint_from_held_out(&replay, &validation, &test).is_err());
    }

    #[test]
    fn fixed_loss_scale_is_removed_from_parameter_gradients() {
        let device = Device::flex().autodiff();
        let model = LinearConfig::new(2, 1).init(&device);
        let input = Tensor::<2>::from_data(TensorData::new(vec![0.25f32, -0.5], [1, 2]), &device);
        let target = Tensor::<2>::from_data(TensorData::new(vec![0.75f32], [1, 1]), &device);
        let loss = (model.forward(input.clone()) - target.clone())
            .powf_scalar(2.0)
            .mean();
        let expected = GradientsParams::from_grads(loss.backward(), &model);

        let loss_scale = 128.0;
        let scaled_loss = (model.forward(input) - target).powf_scalar(2.0).mean() * loss_scale;
        let scaled = GradientsParams::from_grads(scaled_loss.backward(), &model);
        let actual = unscale_gradients(&model, scaled, loss_scale).unwrap();
        let expected_weight = expected
            .get::<2>(model.weight.id)
            .unwrap()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let actual_weight = actual
            .get::<2>(model.weight.id)
            .unwrap()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert_eq!(expected_weight.len(), actual_weight.len());
        for (expected, actual) in expected_weight.iter().zip(actual_weight) {
            assert!((expected - actual).abs() <= 1e-5);
        }
    }

    #[test]
    fn accumulated_microbatch_gradients_match_one_full_batch_gradient() {
        let device = Device::flex().autodiff();
        let model = LinearConfig::new(2, 1).init(&device);
        let inputs = Tensor::<2>::from_data(
            TensorData::new(vec![0.25f32, -0.5, 0.75, 0.1], [2, 2]),
            &device,
        );
        let targets = Tensor::<2>::from_data(TensorData::new(vec![0.75f32, -0.2], [2, 1]), &device);

        let full_loss = (model.forward(inputs) - targets.clone())
            .powf_scalar(2.0)
            .mean();
        let full_gradients = GradientsParams::from_grads(full_loss.backward(), &model);

        let mut accumulated = GradientsParams::new();
        for row in 0..2 {
            let input = Tensor::<2>::from_data(
                TensorData::new(
                    vec![0.25f32, -0.5, 0.75, 0.1][row * 2..row * 2 + 2].to_vec(),
                    [1, 2],
                ),
                &device,
            );
            let target = Tensor::<2>::from_data(
                TensorData::new(vec![0.75f32, -0.2][row..row + 1].to_vec(), [1, 1]),
                &device,
            );
            let micro_loss = (model.forward(input) - target).powf_scalar(2.0).mean() / 2.0;
            let gradients = GradientsParams::from_grads(micro_loss.backward(), &model);
            accumulate_fp32_gradients(&model, &mut accumulated, gradients);
        }
        let accumulated = unscale_gradients(&model, accumulated, 1.0).unwrap();
        let full_weight = full_gradients
            .get::<2>(model.weight.id)
            .unwrap()
            .cast(FloatDType::F32)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let micro_weight = accumulated
            .get::<2>(model.weight.id)
            .unwrap()
            .cast(FloatDType::F32)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let full_bias = full_gradients
            .get::<1>(model.bias.as_ref().unwrap().id)
            .unwrap()
            .cast(FloatDType::F32)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let micro_bias = accumulated
            .get::<1>(model.bias.as_ref().unwrap().id)
            .unwrap()
            .cast(FloatDType::F32)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        for (full, micro) in full_weight.iter().zip(micro_weight) {
            assert!((full - micro).abs() <= 1e-6, "{full} != {micro}");
        }
        for (full, micro) in full_bias.iter().zip(micro_bias) {
            assert!((full - micro).abs() <= 1e-6, "{full} != {micro}");
        }
    }

    #[test]
    fn f16_compute_accumulates_and_updates_f32_master_parameters() {
        let device = Device::flex().autodiff();
        let master = LinearConfig::new(2, 1).init(&device);
        let compute = cast_model(master.clone(), FloatDType::F16);
        assert!(compute.weight.is_require_grad());
        assert_eq!(master.weight.val().dtype(), FloatDType::F32.into());
        assert_eq!(compute.weight.val().dtype(), FloatDType::F16.into());

        let input = Tensor::<2>::from_data(TensorData::new(vec![0.25f32, -0.5], [1, 2]), &device)
            .cast(FloatDType::F16);
        let target = Tensor::<2>::from_data(TensorData::new(vec![0.75f32], [1, 1]), &device);
        let scale = 128.0;
        let loss = (compute.forward(input).cast(FloatDType::F32) - target)
            .powf_scalar(2.0)
            .mean()
            * scale;
        let gradients = GradientsParams::from_grads(loss.backward(), &compute);
        assert!(
            !gradients.is_empty(),
            "compute graph did not produce parameter gradients"
        );
        let mut accumulated = GradientsParams::new();
        accumulate_fp32_gradients(&compute, &mut accumulated, gradients);
        let gradients = unscale_gradients(&compute, accumulated, scale).unwrap();
        assert_eq!(
            gradients.get::<2>(compute.weight.id).unwrap().dtype(),
            FloatDType::F32.into()
        );

        let before = master.weight.val().into_data().try_to_vec::<f32>().unwrap();
        let mut optimizer = AdamConfig::new().init();
        let updated = optimizer.step(0.01, master, gradients);
        assert_eq!(updated.weight.val().dtype(), FloatDType::F32.into());
        let after = updated
            .weight
            .val()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert!(before.iter().zip(after.iter()).any(|(a, b)| a != b));

        let master_bytes = updated.clone().into_record().into_bytes().unwrap().to_vec();
        let optimizer_bytes = optimizer.clone().into_bytes().unwrap().to_vec();
        let restored = LinearConfig::new(2, 1)
            .init(&device)
            .try_load_record(
                burn::store::ModuleRecord::from_bytes(Bytes::from_bytes_vec(master_bytes)).unwrap(),
            )
            .unwrap();
        let mut resumed_optimizer = AdamConfig::new()
            .init()
            .from_bytes(Bytes::from_bytes_vec(optimizer_bytes.clone()))
            .unwrap();
        assert_eq!(
            restored
                .weight
                .val()
                .into_data()
                .try_to_vec::<f32>()
                .unwrap(),
            after
        );
        let resumed = cast_model(restored.clone(), FloatDType::F16);
        assert_eq!(resumed.weight.val().dtype(), FloatDType::F16.into());
        assert!(resumed.weight.val().is_finite().all().into_scalar::<bool>());
        let resume_input =
            Tensor::<2>::from_data(TensorData::new(vec![-0.4f32, 0.2], [1, 2]), &device)
                .cast(FloatDType::F16);
        let resume_target = Tensor::<2>::from_data(TensorData::new(vec![0.1f32], [1, 1]), &device);
        let resume_loss = (resumed.forward(resume_input).cast(FloatDType::F32) - resume_target)
            .powf_scalar(2.0)
            .mean()
            * scale;
        let resume_gradients = GradientsParams::from_grads(resume_loss.backward(), &resumed);
        let mut resume_accumulated = GradientsParams::new();
        accumulate_fp32_gradients(&resumed, &mut resume_accumulated, resume_gradients);
        let resume_gradients = unscale_gradients(&resumed, resume_accumulated, scale).unwrap();
        let resumed_updated = resumed_optimizer.step(0.01, restored, resume_gradients);
        let resumed_after = resumed_updated
            .weight
            .val()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert!(after.iter().zip(resumed_after).any(|(a, b)| *a != b));
        assert_eq!(TRAINER_REVISION, "0.4.0");
    }

    #[test]
    fn non_finite_gradients_are_rejected_before_update_in_f32_and_mixed_precision() {
        let device = Device::flex().autodiff();
        let model = LinearConfig::new(2, 1).init(&device);
        let input = Tensor::<2>::from_data(TensorData::new(vec![0.25f32, -0.5], [1, 2]), &device);
        let target = Tensor::<2>::from_data(TensorData::new(vec![0.75f32], [1, 1]), &device);
        for loss_scale in [1.0, 128.0] {
            let loss = (model.forward(input.clone()) - target.clone())
                .powf_scalar(2.0)
                .mean();
            let mut gradients = GradientsParams::from_grads(loss.clone().backward(), &model);
            gradients.remove::<2>(model.weight.id);
            gradients.register(
                model.weight.id,
                Tensor::<2>::from_data(TensorData::new(vec![f32::NAN, 1.0], [1, 2]), &device),
            );

            let error = unscale_gradients(&model, gradients, loss_scale).unwrap_err();
            assert!(error.to_string().contains("non-finite unscaled gradient"));
        }
    }

    #[test]
    fn inference_demand_waits_only_after_checkpoint_publication() {
        let root = std::env::temp_dir().join(format!(
            "cgf-joint-training-yield-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));
        fs::create_dir(&root).unwrap();
        fs::set_permissions(&root, fs::Permissions::from_mode(0o700)).unwrap();
        let directory = root.join("inference-demand");
        let lease = InferenceDemandLease::acquire(&directory).unwrap();
        let checkpoint = root.join("checkpoint");
        let worker_directory = directory.clone();
        let worker_checkpoint = checkpoint.clone();
        let (published_tx, published_rx) = mpsc::channel();
        let (resumed_tx, resumed_rx) = mpsc::channel();
        let worker = thread::spawn(move || {
            fs::write(worker_checkpoint, b"complete optimizer checkpoint").unwrap();
            published_tx.send(()).unwrap();
            let elapsed = yield_for_inference_demand(&worker_directory).unwrap();
            resumed_tx.send(elapsed).unwrap();
        });

        published_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_eq!(
            fs::read(&checkpoint).unwrap(),
            b"complete optimizer checkpoint"
        );
        assert!(resumed_rx.recv_timeout(Duration::from_millis(100)).is_err());
        drop(lease);
        let elapsed = resumed_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(elapsed.is_some_and(|duration| duration >= Duration::from_millis(75)));
        worker.join().unwrap();
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn inference_demand_identity_requires_private_real_directory() {
        let root = std::env::temp_dir().join(format!(
            "cgf-joint-training-demand-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));
        fs::create_dir(&root).unwrap();
        fs::set_permissions(&root, fs::Permissions::from_mode(0o700)).unwrap();
        let directory = root.join("demand");
        let canonical = canonical_inference_demand_directory(&directory).unwrap();
        assert_eq!(canonical, fs::canonicalize(&directory).unwrap());
        fs::set_permissions(&directory, fs::Permissions::from_mode(0o755)).unwrap();
        assert!(canonical_inference_demand_directory(&directory).is_err());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn dynamic_loss_scaler_backs_off_grows_clamps_and_fails_closed() {
        let mut scaler = DynamicLossScaler::new(128.0, 1.0, 512.0, 2).unwrap();
        assert_eq!(scaler.scale(), 128.0);
        assert_eq!(scaler.good_steps(), 0);

        scaler.on_finite_step();
        assert_eq!(scaler.scale(), 128.0);
        assert_eq!(scaler.good_steps(), 1);
        assert_eq!(scaler.growth_count(), 0);

        scaler.on_finite_step();
        assert_eq!(scaler.scale(), 256.0);
        assert_eq!(scaler.good_steps(), 0);
        assert_eq!(scaler.growth_count(), 1);

        assert_eq!(scaler.on_non_finite().unwrap(), 128.0);
        assert_eq!(scaler.backoff_count(), 1);
        assert_eq!(scaler.good_steps(), 0);

        for _ in 0..4 {
            scaler.on_finite_step();
        }
        assert_eq!(scaler.scale(), 512.0);
        assert_eq!(scaler.growth_count(), 3);

        // At max_scale, growth_interval resets good_steps without growing or
        // counting a spurious growth.
        for _ in 0..2 {
            scaler.on_finite_step();
        }
        assert_eq!(scaler.scale(), 512.0);
        assert_eq!(scaler.good_steps(), 0);
        assert_eq!(scaler.growth_count(), 3);

        let mut clamped = DynamicLossScaler::new(1.5, 1.0, 65536.0, 1).unwrap();
        assert_eq!(clamped.on_non_finite().unwrap(), 1.0);
        assert_eq!(clamped.backoff_count(), 1);
        assert!(clamped
            .on_non_finite()
            .unwrap_err()
            .to_string()
            .contains("minimum loss scale"));

        assert!(DynamicLossScaler::new(128.0, 256.0, 65536.0, 100).is_err());
        assert!(DynamicLossScaler::new(128.0, 1.0, 64.0, 100).is_err());
        assert!(DynamicLossScaler::new(128.0, 1.0, 65536.0, 0).is_err());
        assert!(DynamicLossScaler::from_checkpoint(128.0, 1.0, 65536.0, 10, 10).is_err());
    }

    #[test]
    fn dynamic_loss_scale_cli_and_pretraining_pin_validation() {
        let base = [
            "developer_agent_train",
            "--train",
            "train.json",
            "--validation",
            "val.json",
            "--test",
            "test.json",
            "--output",
            "out",
        ];

        // Dynamic loss scale requires f16-mixed and CUDA.
        let mut f32_dynamic = base.to_vec();
        f32_dynamic.push("--dynamic-loss-scale");
        let parsed = Args::try_parse_from(f32_dynamic).unwrap();
        assert!(validate_args(&parsed).is_err());

        let mut cuda_dynamic = base.to_vec();
        cuda_dynamic.extend([
            "--device",
            "cuda",
            "--precision",
            "f16-mixed",
            "--dynamic-loss-scale",
            "--min-loss-scale",
            "2.0",
            "--max-loss-scale",
            "1024.0",
            "--loss-scale",
            "128.0",
            "--loss-scale-growth-interval",
            "50",
        ]);
        let parsed = Args::try_parse_from(cuda_dynamic).unwrap();
        assert!(validate_args(&parsed).is_ok());

        let mut bad_min = base.to_vec();
        bad_min.extend(["--min-loss-scale", "256.0", "--loss-scale", "128.0"]);
        assert!(validate_args(&Args::try_parse_from(bad_min).unwrap()).is_err());

        let mut bad_interval = base.to_vec();
        bad_interval.extend(["--loss-scale-growth-interval", "0"]);
        assert!(validate_args(&Args::try_parse_from(bad_interval).unwrap()).is_err());

        let job_id = uuid::Uuid::new_v4().to_string();
        let digest = "a".repeat(64);
        let mut valid_pretrain = base.to_vec();
        valid_pretrain.extend([
            "--stage",
            "joint",
            "--init-pretraining-artifact",
            "source.cgf",
            "--pretraining-job-id",
            &job_id,
            "--pretraining-artifact-sha256",
            &digest,
        ]);
        let validated = validate_args(&Args::try_parse_from(valid_pretrain).unwrap()).unwrap();
        assert_eq!(
            validated.pretraining_parent_pin,
            Some(PretrainingParentPin {
                job_id: job_id.clone(),
                artifact_sha256: digest.clone(),
            })
        );

        let mut wrong_stage = base.to_vec();
        wrong_stage.extend([
            "--stage",
            "cognitive",
            "--init-pretraining-artifact",
            "source.cgf",
            "--pretraining-job-id",
            &job_id,
            "--pretraining-artifact-sha256",
            &digest,
        ]);
        assert!(validate_args(&Args::try_parse_from(wrong_stage).unwrap()).is_err());

        let mut with_init_from = base.to_vec();
        with_init_from.extend([
            "--stage",
            "joint",
            "--init-from",
            "prior.ckpt",
            "--init-pretraining-artifact",
            "source.cgf",
            "--pretraining-job-id",
            &job_id,
            "--pretraining-artifact-sha256",
            &digest,
        ]);
        assert!(validate_args(&Args::try_parse_from(with_init_from).unwrap()).is_err());

        let uppercase_uuid = job_id.to_uppercase();
        let mut bad_uuid = base.to_vec();
        bad_uuid.extend([
            "--stage",
            "joint",
            "--init-pretraining-artifact",
            "source.cgf",
            "--pretraining-job-id",
            &uppercase_uuid,
            "--pretraining-artifact-sha256",
            &digest,
        ]);
        assert!(validate_args(&Args::try_parse_from(bad_uuid).unwrap()).is_err());

        let mut missing_sha = base.to_vec();
        missing_sha.extend([
            "--stage",
            "joint",
            "--init-pretraining-artifact",
            "source.cgf",
            "--pretraining-job-id",
            &job_id,
        ]);
        assert!(validate_args(&Args::try_parse_from(missing_sha).unwrap()).is_err());
    }

    #[test]
    fn load_pinned_pretraining_checkpoint_requires_source_pretrain_and_rejects_joint() {
        let config = JointModelConfig {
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
        let device = Device::flex();
        let model = JointDeveloperModel::new(config, &device).unwrap();
        let source_artifact = encode_artifact(
            &model,
            config,
            "source-pretrain-fixture",
            "source_pretrain",
            1,
            "jev_lab.developer_agent_train",
            TRAINER_REVISION,
            7,
            &"a".repeat(64),
            &"b".repeat(64),
            &"c".repeat(64),
        )
        .unwrap();
        let source_pin = PretrainingParentPin {
            job_id: uuid::Uuid::new_v4().to_string(),
            artifact_sha256: sha256(&source_artifact),
        };
        let loaded =
            load_pinned_pretraining_checkpoint(&source_artifact, &source_pin, &config, &device)
                .unwrap();
        assert_eq!(loaded, model.checkpoint_bytes().unwrap());

        let mut bad_hash = source_pin.clone();
        bad_hash.artifact_sha256 = "0".repeat(64);
        assert!(
            load_pinned_pretraining_checkpoint(&source_artifact, &bad_hash, &config, &device)
                .is_err()
        );

        let mut wrong_dims = config;
        wrong_dims.encoder_width = 8;
        assert!(load_pinned_pretraining_checkpoint(
            &source_artifact,
            &source_pin,
            &wrong_dims,
            &device
        )
        .is_err());

        let joint_artifact = encode_artifact(
            &model,
            config,
            "joint-fixture",
            "joint",
            1,
            "jev_lab.developer_agent_train",
            TRAINER_REVISION,
            7,
            &"a".repeat(64),
            &"b".repeat(64),
            &"c".repeat(64),
        )
        .unwrap();
        let joint_pin = PretrainingParentPin {
            job_id: uuid::Uuid::new_v4().to_string(),
            artifact_sha256: sha256(&joint_artifact),
        };
        assert!(
            load_pinned_pretraining_checkpoint(&joint_artifact, &joint_pin, &config, &device)
                .is_err()
        );
    }

    #[test]
    fn checkpoint_header_deserializes_legacy_v3_and_rejects_unknown_pin_fields() {
        let legacy = serde_json::json!({
            "format_version": 3,
            "trainer_revision": "0.4.0",
            "trainer_executable_sha256": "a".repeat(64),
            "train_sha256": "b".repeat(64),
            "validation_sha256": "c".repeat(64),
            "test_sha256": "d".repeat(64),
            "config": {
                "encoder_width": 4,
                "encoder_embedding_width": 2,
                "encoder_hidden_width": 4,
                "encoder_window": 16,
                "praxis_hidden_width": 4,
                "praxis_message_width": 1,
                "praxis_actions": 2,
                "noesis_candidate_width": 1,
                "noesis_hidden_width": 4,
                "noesis_message_width": 1,
                "noesis_candidates": 2,
                "decoder_conditioning_width": 4,
                "decoder_hidden_width": 4,
                "decoder_embedding_width": 2
            },
            "stage": "joint",
            "device": "cpu",
            "precision": "f32",
            "activation_checkpointing": false,
            "gpu_index": 0,
            "max_vram_mib": 8192,
            "startup_reserve_mib": 2048,
            "monitor_interval_seconds": 1,
            "seed": 7,
            "learning_rate_bits": 0.0003f64.to_bits(),
            "loss_scale_bits": 128.0f32.to_bits(),
            "gradient_accumulation": 1,
            "micro_batch_size": 1,
            "completed_updates": 1,
            "model_sha256": "e".repeat(64),
            "optimizer_sha256": "f".repeat(64),
            "inference_demand_directory": null
        });
        let parsed: CheckpointHeader = serde_json::from_value(legacy).unwrap();
        assert!(!parsed.dynamic_loss_scale);
        assert_eq!(parsed.min_loss_scale_bits, None);
        assert_eq!(parsed.max_loss_scale_bits, None);
        assert_eq!(parsed.loss_scale_growth_interval, None);
        assert_eq!(parsed.current_loss_scale_bits, None);
        assert_eq!(parsed.loss_scale_good_steps, 0);
        assert_eq!(parsed.pretraining_parent_pin, None);

        let bad_pin = serde_json::json!({
            "job_id": uuid::Uuid::new_v4().to_string(),
            "artifact_sha256": "a".repeat(64),
            "unexpected": true
        });
        assert!(serde_json::from_value::<PretrainingParentPin>(bad_pin).is_err());
    }

    #[test]
    fn fp32_master_adam_preserves_f32_moments_when_default_device_is_f16() {
        const CHILD_ENV: &str = "CGF_TRAIN_ISOLATED_F16_ADAM_TEST";
        if std::env::var_os(CHILD_ENV).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .env(CHILD_ENV, "1")
                .args([
                    "fp32_master_adam_preserves_f32_moments_when_default_device_is_f16",
                    "--nocapture",
                ])
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "isolated F16 Adam moment test failed:\nstdout: {}\nstderr: {}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            return;
        }

        let mut default_device = Device::default();
        default_device.configure(FloatDType::F16).unwrap();
        assert_eq!(default_device.settings().float_dtype, DType::F16.into());
        let autodiff_device = default_device.clone().autodiff();
        autodiff_device.seed(20261231);

        // Construct F32 master weights and tiny F32 gradients whose squared
        // second moment (~1e-10) would underflow to exact zero in F16.
        let mut master = LinearConfig::new(2, 1).init(&autodiff_device);
        master.weight = Param::from_tensor(
            Tensor::<2>::from_data(
                TensorData::new(vec![1.0002441f32, -0.5001221f32], [2, 1]),
                (&autodiff_device, DType::F32),
            )
            .require_grad(),
        );
        if master.bias.is_some() {
            master.bias = Some(Param::from_tensor(
                Tensor::<1>::from_data(
                    TensorData::new(vec![0.00012207f32], [1]),
                    (&autodiff_device, DType::F32),
                )
                .require_grad(),
            ));
        }

        let mut grads = GradientsParams::new();
        grads.register(
            master.weight.id,
            Tensor::<2>::from_data(
                TensorData::new(vec![1.0e-5f32, -2.0e-5f32], [2, 1]),
                (&autodiff_device, DType::F32),
            ),
        );
        if let Some(bias) = &master.bias {
            grads.register(
                bias.id,
                Tensor::<1>::from_data(
                    TensorData::new(vec![1.0e-5f32], [1]),
                    (&autodiff_device, DType::F32),
                ),
            );
        }

        let mut optimizer = init_fp32_master_adam();
        let stepped = optimizer.step(0.001, master.clone(), grads);
        assert_eq!(stepped.weight.val().dtype(), DType::F32);

        let bytes = optimizer.into_bytes().unwrap();
        let mut restored = init_fp32_master_adam().from_bytes(bytes.clone()).unwrap();

        // Directly verify `RecordState::state_unflatten` on the F16-configured
        // `Device::default()` restores moment_1 and moment_2 as DType::F32 with
        // sub-F16 precision intact.
        let mut sink = StateSink::default();
        let state = Fp32MasterAdamState {
            inner: AdamState::new(AdaptiveMomentumState {
                time: 3,
                moment_1: Tensor::<2>::from_data(
                    TensorData::new(vec![1.0002441f32, -1.0e-7f32], [2, 1]),
                    (&default_device, DType::F32),
                ),
                moment_2: Tensor::<2>::from_data(
                    TensorData::new(vec![1.0e-12f32, 2.0e-12f32], [2, 1]),
                    (&default_device, DType::F32),
                ),
                max_moment_2: None,
            }),
        };
        RecordState::state_flatten(&state, "p", &mut sink);
        let scalars = sink.scalars.into_iter().collect();
        let mut source = StateSource::new(scalars);
        for (name, data) in sink.tensors {
            source.insert_tensor(name, data);
        }
        let unflattened =
            Fp32MasterAdamState::<2>::state_unflatten("p", &mut source, &default_device).unwrap();
        assert_eq!(unflattened.inner.momentum.time, 3);
        assert_eq!(unflattened.inner.momentum.moment_1.dtype(), DType::F32);
        assert_eq!(unflattened.inner.momentum.moment_2.dtype(), DType::F32);
        let m1 = unflattened
            .inner
            .momentum
            .moment_1
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let m2 = unflattened
            .inner
            .momentum
            .moment_2
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert!((m1[0] - 1.0002441f32).abs() < 1e-7);
        assert!((m1[1] - -1.0e-7f32).abs() < 1e-12);
        assert!((m2[0] - 1.0e-12f32).abs() < 1e-16);
        assert!((m2[1] - 2.0e-12f32).abs() < 1e-16);

        let mut next_grads_a = GradientsParams::new();
        next_grads_a.register(
            stepped.weight.id,
            Tensor::<2>::from_data(
                TensorData::new(vec![-3.0e-5f32, 4.0e-5f32], [2, 1]),
                (&autodiff_device, DType::F32),
            ),
        );
        let mut next_grads_b = GradientsParams::new();
        next_grads_b.register(
            stepped.weight.id,
            Tensor::<2>::from_data(
                TensorData::new(vec![-3.0e-5f32, 4.0e-5f32], [2, 1]),
                (&autodiff_device, DType::F32),
            ),
        );
        let orig_next = optimizer.step(0.001, stepped.clone(), next_grads_a);
        let restored_next = restored.step(0.001, stepped, next_grads_b);
        assert_eq!(restored_next.weight.val().dtype(), DType::F32);
        let orig_weights = orig_next
            .weight
            .val()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let restored_weights = restored_next
            .weight
            .val()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        for (expected, actual) in orig_weights.iter().zip(restored_weights) {
            assert!((expected - actual).abs() <= 1e-7, "{expected} != {actual}");
        }
    }
}
