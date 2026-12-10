//! Shared, reproducible training/evaluation/artifact contract for Jev models.

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc,
    },
    thread,
    time::{Duration, Instant},
};

pub const CUDA_VRAM_CAP_BYTES: u64 = 4 * 1024 * 1024 * 1024;
pub const CHECKPOINT_FORMAT_VERSION: u32 = 1;

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    Praxis,
    Noesis,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Objective {
    IntermediateStateClassification,
    FinalOutputClassification,
    ShortestPathRegressionAndReachability,
    PointerSelection,
    ReachabilityClassification,
    ErrorDetection,
    PolicyImitation,
    VerifiablePolicyGradient,
    LatentPrediction,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct DatasetProvenance {
    pub dataset_id: String,
    pub license: String,
    pub train_sha256: String,
    pub validation_sha256: String,
    pub test_sha256: String,
    pub source_revision: Option<String>,
}

impl DatasetProvenance {
    pub fn validate(&self) -> Result<()> {
        if self.dataset_id.is_empty() || self.license.is_empty() {
            bail!("dataset identity and license are required");
        }
        for hash in [
            &self.train_sha256,
            &self.validation_sha256,
            &self.test_sha256,
        ] {
            if hash.len() != 64 || !hash.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                bail!("dataset split hashes must be 64 hexadecimal characters");
            }
        }
        if self.train_sha256 == self.validation_sha256
            || self.train_sha256 == self.test_sha256
            || self.validation_sha256 == self.test_sha256
        {
            bail!("training, validation and test splits must have distinct hashes");
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct TrainingLimits {
    pub epochs: usize,
    pub batch_size: usize,
    pub learning_rate: f64,
    pub max_updates: usize,
    pub max_recurrent_steps: usize,
    pub max_trainable_parameters: usize,
    pub max_cuda_vram_bytes: u64,
    pub seed: u64,
}

impl TrainingLimits {
    pub fn validate(&self) -> Result<()> {
        if self.epochs == 0
            || self.batch_size == 0
            || !self.learning_rate.is_finite()
            || self.learning_rate <= 0.0
            || self.max_updates == 0
            || self.max_recurrent_steps == 0
            || self.max_trainable_parameters == 0
        {
            bail!("training dimensions and limits must be positive and finite");
        }
        if self.max_cuda_vram_bytes > CUDA_VRAM_CAP_BYTES {
            bail!("requested CUDA VRAM cap exceeds the explicit 4 GiB project ceiling");
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ExperimentSpec {
    pub format_version: u32,
    pub role: Role,
    pub architecture_id: String,
    pub architecture_revision: String,
    pub objective: Objective,
    pub dataset: DatasetProvenance,
    pub limits: TrainingLimits,
}

impl ExperimentSpec {
    pub fn validate(&self, trainable_parameters: usize) -> Result<()> {
        if self.format_version != CHECKPOINT_FORMAT_VERSION
            || self.architecture_id.is_empty()
            || self.architecture_revision.is_empty()
        {
            bail!("experiment identity or format version is invalid");
        }
        self.dataset.validate()?;
        self.limits.validate()?;
        if trainable_parameters == 0 || trainable_parameters > self.limits.max_trainable_parameters
        {
            bail!("model parameter count exceeds the experiment budget");
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
pub struct MemoryEstimate {
    pub parameters: usize,
    /// FP32 weights, gradients, and two Adam moments, plus a conservative
    /// activation allowance. This is a preflight estimate, not device telemetry.
    pub training_bytes: u64,
}

pub fn estimate_training_memory(
    parameters: usize,
    batch_size: usize,
    hidden_width: usize,
    recurrent_steps: usize,
) -> Result<MemoryEstimate> {
    let parameter_bytes = u64::try_from(parameters)
        .context("parameter count does not fit memory estimator")?
        .checked_mul(16)
        .context("parameter memory estimate overflow")?;
    let activation_values = batch_size
        .checked_mul(hidden_width)
        .and_then(|value| value.checked_mul(recurrent_steps))
        .and_then(|value| value.checked_mul(8))
        .context("activation memory estimate overflow")?;
    let activation_bytes = u64::try_from(activation_values)
        .context("activation memory estimate does not fit u64")?
        .checked_mul(4)
        .context("activation memory estimate overflow")?;
    Ok(MemoryEstimate {
        parameters,
        training_bytes: parameter_bytes
            .checked_add(activation_bytes)
            .context("total training memory estimate overflow")?,
    })
}

/// Nearest hidden width for a role-specific model under a parameter budget.
/// The shared core uses an input projection, a gated (2H+M) -> 2H recurrent update,
/// and a latent communication projection; role heads are counted separately.
pub fn hidden_width_for_budget(
    target_parameters: usize,
    observation_width: usize,
    message_width: usize,
    role_head_parameters_per_hidden: usize,
    role_head_bias: usize,
) -> Result<usize> {
    if target_parameters == 0 || observation_width == 0 || message_width == 0 {
        bail!("parameter budget and model widths must be positive");
    }
    let count = |hidden: usize| -> Option<usize> {
        let input = observation_width.checked_add(1)?.checked_mul(hidden)?;
        let transition = hidden
            .checked_mul(2)?
            .checked_add(message_width)?
            .checked_add(1)?
            .checked_mul(hidden.checked_mul(2)?)?;
        let communication = hidden.checked_add(1)?.checked_mul(message_width)?;
        let heads = hidden
            .checked_mul(role_head_parameters_per_hidden)?
            .checked_add(role_head_bias)?;
        input
            .checked_add(transition)?
            .checked_add(communication)?
            .checked_add(heads)
    };
    (1..=16_384)
        .min_by_key(|width| {
            count(*width)
                .unwrap_or(usize::MAX)
                .abs_diff(target_parameters)
        })
        .ok_or_else(|| anyhow::anyhow!("no hidden width candidate"))
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct DeviceReport {
    pub device: String,
    pub gpu_name: Option<String>,
    pub gpu_total_bytes: Option<u64>,
    pub gpu_free_bytes_before: Option<u64>,
    pub process_vram_peak_bytes: Option<u64>,
    pub configured_vram_cap_bytes: Option<u64>,
    pub estimate: MemoryEstimate,
    pub cap_monitor: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ExperimentReport {
    pub spec: ExperimentSpec,
    pub trainable_parameters: usize,
    pub train_micros: u128,
    pub evaluation_micros: u128,
    pub initial_loss: f64,
    pub final_train_loss: f64,
    pub validation_metric: f64,
    pub held_out_metric: f64,
    pub optimal_or_exact_baseline_metric: f64,
    pub device: DeviceReport,
    pub artifact_sha256: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct CheckpointManifest {
    pub format_version: u32,
    pub role: Role,
    pub architecture_id: String,
    pub architecture_revision: String,
    pub parameter_count: usize,
    pub objective: Objective,
    pub dataset: DatasetProvenance,
    pub training_limits: TrainingLimits,
    pub sha256: String,
}

pub fn sha256_file(path: &Path) -> Result<String> {
    let bytes = fs::read(path).with_context(|| format!("reading artifact {}", path.display()))?;
    Ok(format!("{:x}", Sha256::digest(bytes)))
}

/// Publishes a checksum-bound manifest beside an immutable model artifact.
pub fn publish_manifest(path: &Path, manifest: &CheckpointManifest) -> Result<PathBuf> {
    if manifest.format_version != CHECKPOINT_FORMAT_VERSION {
        bail!("unsupported checkpoint manifest version");
    }
    manifest.dataset.validate()?;
    if sha256_file(path)? != manifest.sha256 {
        bail!("checkpoint digest does not match manifest");
    }
    let manifest_path = path.with_extension("manifest.json");
    let temporary_path = manifest_path.with_extension(format!("{}.tmp", std::process::id()));
    let bytes = serde_json::to_vec_pretty(manifest)?;
    fs::write(&temporary_path, bytes)?;
    fs::hard_link(&temporary_path, &manifest_path)
        .with_context(|| format!("publishing immutable manifest {}", manifest_path.display()))?;
    fs::remove_file(temporary_path)?;
    Ok(manifest_path)
}

#[derive(Clone, Debug)]
struct GpuSnapshot {
    name: String,
    total_bytes: u64,
    free_bytes: u64,
}

fn gpu_snapshot(index: usize) -> Result<GpuSnapshot> {
    let output = Command::new("nvidia-smi")
        .args([
            "--query-gpu=index,name,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .context("running fixed-argument nvidia-smi resource query")?;
    if !output.status.success() {
        bail!("nvidia-smi resource query failed");
    }
    let stdout =
        std::str::from_utf8(&output.stdout).context("nvidia-smi returned invalid UTF-8")?;
    let row = stdout
        .lines()
        .nth(index)
        .ok_or_else(|| anyhow::anyhow!("requested CUDA device was not reported"))?;
    let fields = row.split(',').map(str::trim).collect::<Vec<_>>();
    if fields.len() != 4 {
        bail!("nvidia-smi returned malformed GPU resource data");
    }
    let actual_index = fields[0].parse::<usize>()?;
    if actual_index != index {
        bail!("nvidia-smi GPU row did not match requested index");
    }
    let mib = |value: &str| -> Result<u64> {
        value
            .parse::<u64>()?
            .checked_mul(1024 * 1024)
            .ok_or_else(|| anyhow::anyhow!("nvidia-smi memory field overflow"))
    };
    Ok(GpuSnapshot {
        name: fields[1].to_owned(),
        total_bytes: mib(fields[2])?,
        free_bytes: mib(fields[3])?,
    })
}

fn process_vram_bytes(pid: u32) -> Result<Option<u64>> {
    let output = Command::new("nvidia-smi")
        .args([
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .context("running fixed-argument nvidia-smi process-memory query")?;
    if !output.status.success() {
        bail!("nvidia-smi process-memory query failed");
    }
    let stdout =
        std::str::from_utf8(&output.stdout).context("nvidia-smi returned invalid UTF-8")?;
    let mut total_mib = 0u64;
    let mut found = false;
    for row in stdout.lines() {
        let fields = row.split(',').map(str::trim).collect::<Vec<_>>();
        if fields.len() == 2 && fields[0].parse::<u32>().ok() == Some(pid) {
            total_mib = total_mib
                .checked_add(fields[1].parse::<u64>()?)
                .context("process VRAM memory sum overflow")?;
            found = true;
        }
    }
    Ok(found.then(|| total_mib.saturating_mul(1024 * 1024)))
}

/// Soft monitor sampled at 25 ms and checked at training batch boundaries.
/// Burn cannot enforce a driver-level hard allocation quota; preflight estimates
/// plus early-stop checks are the available guard for these research runs.
pub struct CudaBudgetMonitor {
    cap_bytes: u64,
    snapshot: GpuSnapshot,
    baseline_bytes: u64,
    peak_bytes: Arc<AtomicU64>,
    exceeded: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    sampler: Option<thread::JoinHandle<()>>,
    started: Instant,
}

impl CudaBudgetMonitor {
    pub fn start(cap_bytes: u64, estimate: MemoryEstimate, gpu_index: usize) -> Result<Self> {
        if cap_bytes == 0 || cap_bytes > CUDA_VRAM_CAP_BYTES {
            bail!("CUDA memory cap must be in 1 byte..=4 GiB");
        }
        if estimate.training_bytes > cap_bytes {
            bail!(
                "estimated training memory {} exceeds CUDA cap {}",
                estimate.training_bytes,
                cap_bytes
            );
        }
        let snapshot = gpu_snapshot(gpu_index)?;
        let reserve = 256 * 1024 * 1024u64;
        if snapshot.free_bytes < estimate.training_bytes.saturating_add(reserve) {
            bail!("insufficient free VRAM for estimate plus 256 MiB safety reserve");
        }
        let pid = std::process::id();
        let baseline_bytes = process_vram_bytes(pid)?.unwrap_or(0);
        let peak_bytes = Arc::new(AtomicU64::new(baseline_bytes));
        let exceeded = Arc::new(AtomicBool::new(false));
        let stop = Arc::new(AtomicBool::new(false));
        let thread_peak = Arc::clone(&peak_bytes);
        let thread_exceeded = Arc::clone(&exceeded);
        let thread_stop = Arc::clone(&stop);
        let sampler = thread::spawn(move || {
            while !thread_stop.load(Ordering::Acquire) {
                if let Ok(Some(bytes)) = process_vram_bytes(pid) {
                    thread_peak.fetch_max(bytes, Ordering::AcqRel);
                    if bytes > cap_bytes {
                        thread_exceeded.store(true, Ordering::Release);
                    }
                }
                thread::sleep(Duration::from_millis(25));
            }
        });
        Ok(Self {
            cap_bytes,
            snapshot,
            baseline_bytes,
            peak_bytes,
            exceeded,
            stop,
            sampler: Some(sampler),
            started: Instant::now(),
        })
    }

    pub fn check_batch_boundary(&self) -> Result<()> {
        if self.exceeded.load(Ordering::Acquire) {
            bail!(
                "CUDA process memory exceeded the configured cap at a batch boundary (sampled peak {} bytes, cap {} bytes)",
                self.peak_bytes(),
                self.cap_bytes
            );
        }
        if self.started.elapsed() > Duration::from_secs(60 * 60 * 24) {
            bail!("CUDA monitor exceeded its 24-hour hard runtime bound");
        }
        Ok(())
    }

    pub fn peak_bytes(&self) -> u64 {
        self.peak_bytes.load(Ordering::Acquire)
    }

    /// Process VRAM sampled after device/model allocation and before training.
    /// This includes the CUDA context and resident parameters.
    pub fn baseline_bytes(&self) -> u64 {
        self.baseline_bytes
    }

    pub fn cap_bytes(&self) -> u64 {
        self.cap_bytes
    }

    pub fn gpu_name(&self) -> &str {
        &self.snapshot.name
    }

    pub fn gpu_total_bytes(&self) -> u64 {
        self.snapshot.total_bytes
    }

    pub fn gpu_free_bytes_before(&self) -> u64 {
        self.snapshot.free_bytes
    }
}

impl Drop for CudaBudgetMonitor {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(sampler) = self.sampler.take() {
            let _ = sampler.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn provenance() -> DatasetProvenance {
        DatasetProvenance {
            dataset_id: "unit-fixture/v1".into(),
            license: "CC0-1.0".into(),
            train_sha256: "1".repeat(64),
            validation_sha256: "2".repeat(64),
            test_sha256: "3".repeat(64),
            source_revision: None,
        }
    }

    #[test]
    fn parameter_budget_search_scales_across_required_orders() {
        let counts = [10_000, 100_000, 1_000_000, 5_000_000]
            .map(|target| hidden_width_for_budget(target, 32, 32, 4, 4).unwrap());
        assert!(counts.windows(2).all(|pair| pair[0] < pair[1]));
    }

    #[test]
    fn training_memory_estimate_accounts_for_adam_and_unrolled_activations() {
        let small = estimate_training_memory(10_000, 8, 64, 16).unwrap();
        let large = estimate_training_memory(5_000_000, 8, 1024, 64).unwrap();
        assert!(small.training_bytes < large.training_bytes);
        assert!(large.training_bytes < CUDA_VRAM_CAP_BYTES);
    }

    #[test]
    fn spec_rejects_split_reuse_and_vram_budget_above_four_gib() {
        let mut spec = ExperimentSpec {
            format_version: CHECKPOINT_FORMAT_VERSION,
            role: Role::Praxis,
            architecture_id: "shared_gated_recurrent_v1".into(),
            architecture_revision: "0.1.0".into(),
            objective: Objective::PolicyImitation,
            dataset: provenance(),
            limits: TrainingLimits {
                epochs: 1,
                batch_size: 1,
                learning_rate: 0.001,
                max_updates: 1,
                max_recurrent_steps: 1,
                max_trainable_parameters: 100,
                max_cuda_vram_bytes: CUDA_VRAM_CAP_BYTES + 1,
                seed: 1,
            },
        };
        assert!(spec.validate(50).is_err());
        spec.limits.max_cuda_vram_bytes = CUDA_VRAM_CAP_BYTES;
        assert!(spec.validate(50).is_ok());
        spec.dataset.test_sha256 = spec.dataset.train_sha256.clone();
        assert!(spec.validate(50).is_err());
    }
}
