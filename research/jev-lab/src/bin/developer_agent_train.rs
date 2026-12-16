//! Unified resumable training runner for repository-attributed developer episodes.
use anyhow::{ensure, Context, Result};
#[cfg(test)]
use burn::nn::LinearConfig;
use burn::{
    module::{Module, ModuleMapper, ModuleVisitor, Param},
    optim::{AdamConfig, GradientsParams, ModuleOptimizer},
    tensor::{Bool, Bytes, Device, FloatDType, Tensor},
};
use clap::{Parser, ValueEnum};
#[cfg(feature = "cuda")]
use cogfabric_jev_lab::training_resources::CudaAdmission;
#[cfg(feature = "cuda")]
use cogfabric_jev_lab::training_resources::CudaVramMonitor;
use cogfabric_jev_lab::{
    developer_episode::load_training_episodes_bytes,
    joint_developer_artifact::encode_artifact,
    joint_developer_training::{JointDeveloperModel, JointModelConfig, ModuleTrainability},
    source_pretraining::{load_bytes as load_source_examples_bytes, SourceContinuationExample},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeSet,
    fs,
    io::{Read, Write},
    os::unix::fs::OpenOptionsExt,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

const MAGIC: &[u8; 8] = b"CGFJNT01";
const MAX_DATASET_BYTES: usize = 256 * 1024 * 1024;
const MAX_CHECKPOINT_BYTES: usize = 256 * 1024 * 1024;
const TRAINER_REVISION: &str = "0.4.0";
const DEFAULT_EPISODE_CONTEXT_BYTES: usize = 262_144;
const DEFAULT_EPISODE_TARGET_BYTES: usize = 65_536;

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
    #[arg(long)]
    output: PathBuf,
    #[arg(long, value_enum, default_value_t = Stage::Joint)]
    stage: Stage,
    #[arg(long, value_enum, default_value_t = Compute::Cpu)]
    device: Compute,
    #[arg(long, default_value_t = 0)]
    gpu_index: u32,
    /// Total physical GPU memory use ceiling including other processes.
    #[arg(long, default_value_t = 8192)]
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
    /// Fixed F16 loss scale. Non-finite loss/gradients abort before Adam; no dynamic scaler.
    #[arg(long, default_value_t = 128.0)]
    loss_scale: f32,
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
    /// Pause at optimizer checkpoint boundaries while shared native inference is active.
    #[arg(long)]
    inference_demand_directory: Option<PathBuf>,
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

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
struct CheckpointHeader {
    format_version: u16,
    trainer_revision: String,
    train_sha256: String,
    validation_sha256: String,
    test_sha256: String,
    config: JointModelConfigWire,
    stage: Stage,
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
    gradient_accumulation: usize,
    micro_batch_size: usize,
    #[serde(default = "default_episode_context_bytes")]
    max_episode_context_bytes: usize,
    #[serde(default = "default_episode_target_bytes")]
    max_episode_target_bytes: usize,
    completed_updates: usize,
    model_sha256: String,
    optimizer_sha256: String,
    inference_demand_directory: Option<String>,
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
    completed_updates: usize,
    stage: Stage,
    device: Compute,
    precision: Precision,
    loss_scale: Option<f32>,
    activation_checkpointing: bool,
    gradient_accumulation: usize,
    micro_batch_size: usize,
    max_episode_context_bytes: usize,
    max_episode_target_bytes: usize,
    learning_rate: f64,
    seed: u64,
    dataset_objective: &'static str,
    train_source_examples: usize,
    validation_source_examples: usize,
    test_source_examples: usize,
    train_episodes: usize,
    validation_episodes: usize,
    test_episodes: usize,
    train_dataset_sha256: String,
    validation_dataset_sha256: String,
    test_dataset_sha256: String,
    model_artifact: String,
    model_artifact_sha256: String,
    model_artifact_bytes: usize,
    validation_loss: f64,
    test_loss: f64,
    gpu_memory: Option<GpuMemoryReport>,
    inference_yield_count: u64,
    inference_yield_elapsed_millis: u64,
    learned_competence_claimed: bool,
}

enum TrainingSplit {
    DeveloperEpisodes(Vec<cogfabric_jev_lab::joint_developer_training::DeveloperEpisode>),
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

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        (1..=64).contains(&args.gradient_accumulation) && (1..=16).contains(&args.micro_batch_size),
        "gradient-accumulation must be 1..=64 and micro-batch-size 1..=16"
    );
    ensure!(
        args.steps > 0 && args.steps <= 1_000_000,
        "steps must be in 1..=1000000"
    );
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
        args.loss_scale.is_finite() && (1.0..=65536.0).contains(&args.loss_scale),
        "loss-scale must be finite and in 1..=65536"
    );
    ensure!(
        args.monitor_interval_seconds > 0 && args.monitor_interval_seconds <= 60,
        "monitor interval must be 1..=60 seconds"
    );
    ensure!(
        !(args.device == Compute::Cpu && args.precision == Precision::F16Mixed),
        "f16-mixed requires CUDA; no silent precision fallback is permitted"
    );
    ensure!(
        !(args.resume && args.init_from.is_some()),
        "--resume and --init-from are mutually exclusive"
    );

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
    let hashes = (train_sha256, validation_sha256, test_sha256);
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
    compute_model = match args.stage {
        Stage::SourcePretrain | Stage::EncoderDecoder => {
            compute_model.set_trainability(ModuleTrainability {
                encoder: true,
                praxis: false,
                noesis: false,
                decoder: true,
            })
        }
        Stage::Cognitive => compute_model.set_trainability(ModuleTrainability {
            encoder: false,
            praxis: true,
            noesis: true,
            decoder: false,
        }),
        Stage::Joint => compute_model.set_trainability(ModuleTrainability::ALL),
    };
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
    let mut model = cast_model(
        master_model.clone(),
        if args.precision == Precision::F16Mixed {
            FloatDType::F16
        } else {
            FloatDType::F32
        },
    );
    let mut optimizer = AdamConfig::new().init();
    let mut completed = 0usize;
    let checkpoint_path = args.output.join("joint-training.checkpoint");
    if args.resume {
        let checkpoint = read_checkpoint(&checkpoint_path)?;
        let expected = CheckpointHeader {
            format_version: 2,
            trainer_revision: TRAINER_REVISION.into(),
            train_sha256: hashes.0.clone(),
            validation_sha256: hashes.1.clone(),
            test_sha256: hashes.2.clone(),
            config,
            stage: args.stage,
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
            gradient_accumulation: args.gradient_accumulation,
            micro_batch_size: args.micro_batch_size,
            max_episode_context_bytes: args.max_episode_context_bytes,
            max_episode_target_bytes: args.max_episode_target_bytes,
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
        master_model.restore_checkpoint(checkpoint.model)?;
        model = cast_model(
            master_model.clone(),
            if args.precision == Precision::F16Mixed {
                FloatDType::F16
            } else {
                FloatDType::F32
            },
        );
        optimizer = optimizer.from_bytes(Bytes::from_bytes_vec(checkpoint.optimizer))?;
        completed = checkpoint.header.completed_updates;
    }
    fs::create_dir_all(&args.output)?;

    let mut inference_yield_count = 0u64;
    let mut inference_yield_elapsed = Duration::ZERO;
    for update in completed..args.steps {
        let mut accumulated_gradients = GradientsParams::new();
        let batch_size = args.gradient_accumulation * args.micro_batch_size;
        let start = update.saturating_mul(batch_size) % train.len();
        let mut loss_total = 0.0f64;
        for micro in 0..args.gradient_accumulation {
            let mut micro_loss = None;
            for row in 0..args.micro_batch_size {
                #[cfg(feature = "cuda")]
                if let Some(monitor) = &monitor {
                    monitor.check()?;
                }
                let loss = train.loss(
                    &model,
                    (start + micro * args.micro_batch_size + row) % train.len(),
                    &device,
                )?;
                let raw_loss = loss.clone().into_scalar::<f32>();
                ensure!(
                    raw_loss.is_finite(),
                    "non-finite training loss; stop before optimizer update"
                );
                loss_total += f64::from(raw_loss);
                let normalized = loss / batch_size as f32;
                let scaled = if args.precision == Precision::F16Mixed {
                    normalized * args.loss_scale
                } else {
                    normalized
                };
                ensure!(
                    scaled.clone().into_scalar::<f32>().is_finite(),
                    "loss scaling produced a non-finite value; stop before optimizer update"
                );
                micro_loss = Some(match micro_loss {
                    Some(sum) => sum + scaled,
                    None => scaled,
                });
            }
            let loss = micro_loss.expect("micro-batch size is validated");
            let raw_gradients = loss.backward();
            #[cfg(feature = "cuda")]
            if let Some(monitor) = &monitor {
                monitor.check()?;
            }
            let gradients = GradientsParams::from_grads(raw_gradients, &model);
            accumulate_fp32_gradients(&model, &mut accumulated_gradients, gradients);
        }
        // Validate every optimizer update before Adam can mutate parameters or
        // the recoverable checkpoint. F32 does not need scaling, but it still
        // needs the same finite-gradient guard as mixed precision.
        let gradients = unscale_gradients(
            &model,
            accumulated_gradients,
            if args.precision == Precision::F16Mixed {
                args.loss_scale
            } else {
                1.0
            },
        )?;
        master_model = optimizer.step(args.learning_rate, master_model, gradients);
        model = cast_model(
            master_model.clone(),
            if args.precision == Precision::F16Mixed {
                FloatDType::F16
            } else {
                FloatDType::F32
            },
        );
        save_checkpoint(
            &checkpoint_path,
            &master_model,
            &optimizer,
            CheckpointHeader {
                format_version: 2,
                trainer_revision: TRAINER_REVISION.into(),
                train_sha256: hashes.0.clone(),
                validation_sha256: hashes.1.clone(),
                test_sha256: hashes.2.clone(),
                config,
                stage: args.stage,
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
                gradient_accumulation: args.gradient_accumulation,
                micro_batch_size: args.micro_batch_size,
                max_episode_context_bytes: args.max_episode_context_bytes,
                max_episode_target_bytes: args.max_episode_target_bytes,
                completed_updates: update + 1,
                model_sha256: String::new(),
                optimizer_sha256: String::new(),
                inference_demand_directory: inference_demand_identity.clone(),
            },
        )?;
        if let Some(directory) = &inference_demand_directory {
            if let Some(elapsed) = yield_for_inference_demand(directory)? {
                inference_yield_count = inference_yield_count.saturating_add(1);
                inference_yield_elapsed = inference_yield_elapsed.saturating_add(elapsed);
            }
        }
        #[cfg(feature = "cuda")]
        if let Some(monitor) = &monitor {
            monitor.check()?;
        }
        if update == completed || (update + 1) % 10 == 0 {
            eprintln!(
                "update {}/{} mean_loss={:.6}",
                update + 1,
                args.steps,
                loss_total / batch_size as f64
            );
        }
    }

    let mut check_device_memory = || {
        #[cfg(feature = "cuda")]
        if let Some(monitor) = &monitor {
            monitor.check()?;
        }
        Ok(())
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
    let report = Report {
        trainer_revision: TRAINER_REVISION,
        completed_updates: args.steps,
        stage: args.stage,
        device: args.device,
        precision: args.precision,
        loss_scale: (args.precision == Precision::F16Mixed).then_some(args.loss_scale),
        activation_checkpointing: args.activation_checkpointing,
        gradient_accumulation: args.gradient_accumulation,
        micro_batch_size: args.micro_batch_size,
        max_episode_context_bytes: args.max_episode_context_bytes,
        max_episode_target_bytes: args.max_episode_target_bytes,
        learning_rate: args.learning_rate,
        seed: args.seed,
        dataset_objective: if args.stage == Stage::SourcePretrain {
            "source-continuation/v1"
        } else {
            "developer-agent-episode/v1"
        },
        train_source_examples: train.source_count(),
        validation_source_examples: validation.source_count(),
        test_source_examples: test.source_count(),
        train_episodes: train.episode_count(),
        validation_episodes: validation.episode_count(),
        test_episodes: test.episode_count(),
        train_dataset_sha256: hashes.0,
        validation_dataset_sha256: hashes.1,
        test_dataset_sha256: hashes.2,
        model_artifact: "joint-developer-model.cgf".into(),
        model_artifact_sha256,
        model_artifact_bytes: model_artifact_bytes.len(),
        validation_loss,
        test_loss,
        gpu_memory,
        inference_yield_count,
        inference_yield_elapsed_millis: u64::try_from(inference_yield_elapsed.as_millis())
            .unwrap_or(u64::MAX),
        learned_competence_claimed: false,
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
        header.format_version == 2 && header.trainer_revision == TRAINER_REVISION,
        "joint checkpoint format is incompatible with FP32-master training"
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
                    praxis_action: 0,
                    noesis_candidate_features: vec![0.5],
                    noesis_candidate_label: 0,
                    noesis_control_label: 0,
                    verification_succeeded: true,
                },
                DeveloperTurn {
                    source_context: b"source".to_vec(),
                    objective: "goal".into(),
                    tool_result_context: b"result".to_vec(),
                    output_target: b"target".to_vec(),
                    praxis_action: 0,
                    noesis_candidate_features: vec![0.5],
                    noesis_candidate_label: 0,
                    noesis_control_label: 0,
                    verification_succeeded: true,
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

fn unscale_gradients<M: Module>(
    model: &M,
    mut gradients: GradientsParams,
    loss_scale: f32,
) -> Result<GradientsParams> {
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
    ensure!(
        all_finite,
        "non-finite unscaled gradient; abort before optimizer update"
    );
    Ok(gradients)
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
    use cogfabric_jev_model::training_control::InferenceDemandLease;
    use std::{os::unix::fs::PermissionsExt, sync::mpsc, thread, time::Duration};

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
}
