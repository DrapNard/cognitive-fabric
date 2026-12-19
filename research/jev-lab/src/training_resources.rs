//! Physical CUDA memory admission and monitoring for training runners.
//!
//! Burn's CUDA backend does not expose a per-process VRAM allocator limit in
//! this version. This module therefore performs conservative admission against
//! physical device usage and continuously observes the device with `nvidia-smi`.
//! Call [`CudaVramMonitor::check`] between optimizer updates and abort the run
//! when it reports a limit breach. This is a monitored ceiling, not an allocator
//! guarantee for a single in-flight CUDA operation.

use anyhow::{bail, ensure, Context, Result};
use serde::Serialize;
use std::{
    env,
    io::{self, Read},
    path::Path,
    process::{Child, Command, Stdio},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

const MAX_GPU_INDEX: u32 = 31;
/// An 8 GiB observed-use ceiling leaves headroom on the project's 12 GiB
/// target card. Callers must still compare the configured value with actual
/// physical memory; this is not a per-process allocator cap.
const MAX_TRAINING_GPU_MEMORY_MIB: u64 = 8192;
const MIN_POLL_INTERVAL: Duration = Duration::from_millis(100);
const COMMAND_TIMEOUT: Duration = Duration::from_secs(5);
const MAX_COMMAND_OUTPUT_BYTES: usize = 4096;
const PROCESS_POLL_INTERVAL: Duration = Duration::from_millis(10);

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub struct CudaMemorySnapshot {
    pub total_mib: u64,
    pub used_mib: u64,
    pub free_mib: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CudaAdmission {
    pub gpu_index: u32,
    /// Maximum total device memory usage allowed by this training run.
    pub max_used_mib: u64,
    /// Additional currently-free memory required before starting model setup.
    pub startup_reserve_mib: u64,
}

impl CudaAdmission {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.gpu_index <= MAX_GPU_INDEX,
            "CUDA GPU index is out of range"
        );
        ensure!(
            self.max_used_mib > 0
                && self.max_used_mib <= MAX_TRAINING_GPU_MEMORY_MIB
                && self.startup_reserve_mib > 0,
            "CUDA memory ceiling must be 1..=8192 MiB and startup reserve must be positive"
        );
        Ok(())
    }

    pub fn admit(&self) -> Result<CudaMemorySnapshot> {
        self.admit_with(query_cuda_memory)
    }

    fn admit_with(
        &self,
        query: impl FnOnce(u32) -> Result<CudaMemorySnapshot>,
    ) -> Result<CudaMemorySnapshot> {
        self.validate()?;
        let snapshot = query(self.gpu_index)?;
        ensure!(
            self.max_used_mib <= snapshot.total_mib,
            "configured CUDA memory ceiling {} MiB exceeds GPU {} total memory {} MiB",
            self.max_used_mib,
            self.gpu_index,
            snapshot.total_mib
        );
        ensure!(
            snapshot.used_mib < self.max_used_mib,
            "GPU {} already uses {} MiB, at or above training ceiling {} MiB",
            self.gpu_index,
            snapshot.used_mib,
            self.max_used_mib
        );
        let usage_with_startup_reserve = snapshot
            .used_mib
            .checked_add(self.startup_reserve_mib)
            .context("CUDA startup reserve usage overflowed")?;
        ensure!(
            usage_with_startup_reserve <= self.max_used_mib,
            "GPU {} has only {} MiB of training-ceiling headroom, below required startup reserve {} MiB",
            self.gpu_index,
            self.max_used_mib.saturating_sub(snapshot.used_mib),
            self.startup_reserve_mib
        );
        ensure!(
            snapshot.free_mib >= self.startup_reserve_mib,
            "GPU {} has {} MiB free, below required startup reserve {} MiB",
            self.gpu_index,
            snapshot.free_mib,
            self.startup_reserve_mib
        );
        Ok(snapshot)
    }
}

/// Polls physical GPU use and records an over-budget/error condition.
///
/// The training loop must call `check()` at bounded intervals; this module
/// cannot interrupt arbitrary Burn kernels safely. Dropping the guard stops its
/// poller and joins it. Each physical query has a fixed subprocess deadline,
/// so teardown waits at most one query deadline plus normal process cleanup.
pub struct CudaVramMonitor {
    admission: CudaAdmission,
    initial_snapshot: CudaMemorySnapshot,
    stop: Arc<AtomicBool>,
    exceeded: Arc<AtomicBool>,
    last_snapshot: Arc<Mutex<Option<CudaMemorySnapshot>>>,
    peak_snapshot: Arc<Mutex<CudaMemorySnapshot>>,
    failure: Arc<Mutex<Option<String>>>,
    /// Also records sampler failures when the diagnostic mutex itself is
    /// poisoned, so a failed observation can never be mistaken for success.
    failed: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

impl CudaVramMonitor {
    pub fn start(admission: CudaAdmission, interval: Duration) -> Result<Self> {
        Self::start_with_sampler(admission, interval, query_cuda_memory)
    }

    fn start_with_sampler<F>(
        admission: CudaAdmission,
        interval: Duration,
        mut query: F,
    ) -> Result<Self>
    where
        F: FnMut(u32) -> Result<CudaMemorySnapshot> + Send + 'static,
    {
        let initial_snapshot = admission.admit_with(&mut query)?;
        let interval = interval.max(MIN_POLL_INTERVAL);
        let stop = Arc::new(AtomicBool::new(false));
        let exceeded = Arc::new(AtomicBool::new(false));
        let last_snapshot = Arc::new(Mutex::new(Some(initial_snapshot)));
        let peak_snapshot = Arc::new(Mutex::new(initial_snapshot));
        let failure = Arc::new(Mutex::new(None));
        let failed = Arc::new(AtomicBool::new(false));
        let thread_stop = Arc::clone(&stop);
        let thread_exceeded = Arc::clone(&exceeded);
        let thread_snapshot = Arc::clone(&last_snapshot);
        let thread_peak = Arc::clone(&peak_snapshot);
        let thread_failure = Arc::clone(&failure);
        let thread_failed = Arc::clone(&failed);
        let gpu_index = admission.gpu_index;
        let max_used_mib = admission.max_used_mib;
        let worker = thread::Builder::new()
            .name("cgf-cuda-vram-monitor".into())
            .spawn(move || {
                while !thread_stop.load(Ordering::Acquire) {
                    match query(gpu_index) {
                        Ok(snapshot) => {
                            if let Ok(mut last) = thread_snapshot.lock() {
                                *last = Some(snapshot);
                            }
                            if let Ok(mut peak) = thread_peak.lock() {
                                *peak = max_memory_snapshot(*peak, snapshot);
                            }
                            if snapshot.used_mib > max_used_mib {
                                thread_exceeded.store(true, Ordering::Release);
                            }
                        }
                        Err(error) => {
                            thread_failed.store(true, Ordering::Release);
                            if let Ok(mut failure) = thread_failure.lock() {
                                *failure = Some(format!("CUDA memory monitor failed: {error:#}"));
                            }
                        }
                    }
                    let start = Instant::now();
                    while start.elapsed() < interval && !thread_stop.load(Ordering::Acquire) {
                        thread::sleep(Duration::from_millis(25).min(interval));
                    }
                }
            })
            .context("Start CUDA VRAM monitor thread")?;
        Ok(Self {
            admission,
            initial_snapshot,
            stop,
            exceeded,
            last_snapshot,
            peak_snapshot,
            failure,
            failed,
            worker: Some(worker),
        })
    }

    /// Stop the stage with an error once usage crossed the configured ceiling
    /// or physical monitoring became unavailable.
    pub fn check(&self) -> Result<Option<CudaMemorySnapshot>> {
        ensure!(
            !self.worker.as_ref().is_some_and(JoinHandle::is_finished),
            "CUDA memory monitor worker exited unexpectedly"
        );
        if self.failed.load(Ordering::Acquire) {
            let failure = self
                .failure
                .lock()
                .map_err(|_| anyhow::anyhow!("CUDA memory monitor failure state was poisoned"))?
                .clone()
                .unwrap_or_else(|| "CUDA memory monitor failed without a diagnostic".into());
            bail!("{failure}");
        }
        if self.exceeded.load(Ordering::Acquire) {
            let snapshot = self.last_snapshot.lock().ok().and_then(|value| *value);
            bail!(
                "GPU {} exceeded training memory ceiling {} MiB (observed {:?}); abort the training stage",
                self.admission.gpu_index,
                self.admission.max_used_mib,
                snapshot
            );
        }
        let snapshot = self
            .last_snapshot
            .lock()
            .map_err(|_| anyhow::anyhow!("CUDA memory monitor snapshot state was poisoned"))?;
        let _peak_snapshot = self
            .peak_snapshot
            .lock()
            .map_err(|_| anyhow::anyhow!("CUDA memory monitor peak state was poisoned"))?;
        Ok(*snapshot)
    }

    pub fn initial_snapshot(&self) -> CudaMemorySnapshot {
        self.initial_snapshot
    }

    pub fn peak_snapshot(&self) -> CudaMemorySnapshot {
        self.peak_snapshot
            .lock()
            .map(|snapshot| *snapshot)
            .unwrap_or(self.initial_snapshot)
    }
}

impl Drop for CudaVramMonitor {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

pub fn query_cuda_memory(gpu_index: u32) -> Result<CudaMemorySnapshot> {
    ensure!(gpu_index <= MAX_GPU_INDEX, "CUDA GPU index is out of range");
    let visible_devices = env::var_os("CUDA_VISIBLE_DEVICES");
    let visible_devices = visible_devices
        .as_deref()
        .map(|value| {
            value
                .to_str()
                .context("CUDA_VISIBLE_DEVICES is not valid UTF-8")
        })
        .transpose()?;
    let selector = physical_cuda_selector(gpu_index, visible_devices)?;
    let args = [
        "--id",
        &selector,
        "--query-gpu=memory.total,memory.used,memory.free",
        "--format=csv,noheader,nounits",
    ];
    let (status, stdout, stderr) = run_bounded_command(
        Command::new(nvidia_smi_executable()).args(args),
        COMMAND_TIMEOUT,
    )
    .context("Run nvidia-smi; physical CUDA admission requires NVIDIA driver tools")?;
    ensure!(
        status.success(),
        "nvidia-smi exited with status {}: {}",
        status,
        String::from_utf8_lossy(&stderr).trim()
    );
    let stdout = String::from_utf8(stdout).context("nvidia-smi output is not UTF-8")?;
    parse_nvidia_smi_memory(&stdout)
}

fn nvidia_smi_executable() -> &'static str {
    const SYSTEM_PATH: &str = "/usr/bin/nvidia-smi";
    if Path::new(SYSTEM_PATH).is_file() {
        SYSTEM_PATH
    } else {
        "nvidia-smi"
    }
}

/// Run a short metadata command without `Command::output`, which has no
/// deadline. Both pipes are drained concurrently and bounded in retained
/// memory. If the command times out, kill and reap it before returning so a
/// monitoring thread cannot keep `CudaVramMonitor::drop` blocked forever.
fn run_bounded_command(
    command: &mut Command,
    timeout: Duration,
) -> Result<(std::process::ExitStatus, Vec<u8>, Vec<u8>)> {
    command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = command.spawn().context("spawn bounded metadata command")?;
    let stdout = child
        .stdout
        .take()
        .context("metadata command stdout unavailable")?;
    let stderr = child
        .stderr
        .take()
        .context("metadata command stderr unavailable")?;
    let stdout_reader = spawn_bounded_reader(stdout);
    let stderr_reader = spawn_bounded_reader(stderr);
    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Err(error) => {
                let cleanup = terminate_and_reap(&mut child);
                let _ = join_bounded_reader(stdout_reader);
                let _ = join_bounded_reader(stderr_reader);
                cleanup?;
                return Err(error).context("poll metadata command");
            }
            Ok(Some(status)) => break status,
            Ok(None) if Instant::now() >= deadline => {
                terminate_and_reap(&mut child)?;
                let _ = join_bounded_reader(stdout_reader);
                let _ = join_bounded_reader(stderr_reader);
                bail!("metadata command exceeded its {timeout:?} deadline");
            }
            Ok(None) => thread::sleep(PROCESS_POLL_INTERVAL),
        }
    };
    let (stdout, stdout_overflow) = join_bounded_reader(stdout_reader)?;
    let (stderr, stderr_overflow) = join_bounded_reader(stderr_reader)?;
    ensure!(
        !stdout_overflow && !stderr_overflow,
        "metadata command output exceeded {MAX_COMMAND_OUTPUT_BYTES} bytes"
    );
    Ok((status, stdout, stderr))
}

fn spawn_bounded_reader<R: Read + Send + 'static>(
    mut reader: R,
) -> JoinHandle<io::Result<(Vec<u8>, bool)>> {
    thread::spawn(move || {
        let mut retained = Vec::with_capacity(MAX_COMMAND_OUTPUT_BYTES.min(1024));
        let mut overflow = false;
        let mut chunk = [0u8; 1024];
        loop {
            let read = reader.read(&mut chunk)?;
            if read == 0 {
                break;
            }
            let remaining = MAX_COMMAND_OUTPUT_BYTES.saturating_sub(retained.len());
            let kept = remaining.min(read);
            retained.extend_from_slice(&chunk[..kept]);
            overflow |= kept < read;
        }
        Ok((retained, overflow))
    })
}

fn join_bounded_reader(reader: JoinHandle<io::Result<(Vec<u8>, bool)>>) -> Result<(Vec<u8>, bool)> {
    reader
        .join()
        .map_err(|_| anyhow::anyhow!("metadata command output reader panicked"))?
        .context("read metadata command output")
}

fn terminate_and_reap(child: &mut Child) -> Result<()> {
    match child.kill() {
        Ok(()) => {}
        Err(error) if error.kind() == io::ErrorKind::InvalidInput => {}
        Err(error) => return Err(error).context("kill timed-out metadata command"),
    }
    child.wait().context("reap timed-out metadata command")?;
    Ok(())
}

/// Resolve Burn's logical CUDA ordinal to the physical selector used by
/// `nvidia-smi`. CUDA_VISIBLE_DEVICES preserves the caller's ordering while
/// hiding and reindexing devices, so logical index N refers to entry N there.
fn physical_cuda_selector(logical_index: u32, visible_devices: Option<&str>) -> Result<String> {
    ensure!(
        logical_index <= MAX_GPU_INDEX,
        "CUDA GPU index is out of range"
    );
    let Some(visible_devices) = visible_devices else {
        return Ok(logical_index.to_string());
    };
    ensure!(
        !visible_devices.trim().is_empty(),
        "CUDA_VISIBLE_DEVICES hides all CUDA devices"
    );

    let selector = visible_devices
        .split(',')
        .map(str::trim)
        .nth(logical_index as usize)
        .context("logical CUDA GPU index is absent from CUDA_VISIBLE_DEVICES")?;
    ensure!(
        !selector.is_empty(),
        "CUDA_VISIBLE_DEVICES contains an empty device selector"
    );

    if let Ok(index) = selector.parse::<u32>() {
        return Ok(index.to_string());
    }

    let uuid_body = selector
        .strip_prefix("GPU-")
        .or_else(|| selector.strip_prefix("MIG-"));
    ensure!(
        uuid_body.is_some_and(|body| {
            !body.is_empty()
                && body
                    .chars()
                    .all(|ch| ch.is_ascii_alphanumeric() || ch == '-')
        }),
        "CUDA_VISIBLE_DEVICES contains an unsupported device selector"
    );
    Ok(selector.to_owned())
}

fn parse_nvidia_smi_memory(output: &str) -> Result<CudaMemorySnapshot> {
    let row = output
        .lines()
        .next()
        .context("nvidia-smi returned no GPU memory row")?;
    let mut fields = row.split(',').map(str::trim);
    let total_mib = parse_field(fields.next(), "total")?;
    let used_mib = parse_field(fields.next(), "used")?;
    let free_mib = parse_field(fields.next(), "free")?;
    ensure!(
        fields.next().is_none(),
        "nvidia-smi returned unexpected columns"
    );
    ensure!(
        total_mib > 0 && used_mib <= total_mib && free_mib <= total_mib,
        "nvidia-smi returned inconsistent memory values"
    );
    Ok(CudaMemorySnapshot {
        total_mib,
        used_mib,
        free_mib,
    })
}

fn parse_field(value: Option<&str>, name: &str) -> Result<u64> {
    value
        .with_context(|| format!("nvidia-smi omitted {name} memory"))?
        .parse::<u64>()
        .with_context(|| format!("nvidia-smi returned invalid {name} memory"))
}

fn max_memory_snapshot(
    current: CudaMemorySnapshot,
    next: CudaMemorySnapshot,
) -> CudaMemorySnapshot {
    if next.used_mib > current.used_mib {
        next
    } else {
        current
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn snapshot(used_mib: u64) -> CudaMemorySnapshot {
        CudaMemorySnapshot {
            total_mib: 12_288,
            used_mib,
            free_mib: 12_288 - used_mib,
        }
    }

    fn admission(max_used_mib: u64) -> CudaAdmission {
        CudaAdmission {
            gpu_index: 0,
            max_used_mib,
            startup_reserve_mib: 512,
        }
    }

    fn monitor_admission() -> CudaAdmission {
        CudaAdmission {
            gpu_index: 0,
            max_used_mib: 1024,
            startup_reserve_mib: 64,
        }
    }

    #[test]
    fn parses_physical_device_memory_row() {
        assert_eq!(
            parse_nvidia_smi_memory("12288, 1400, 10888\n").unwrap(),
            CudaMemorySnapshot {
                total_mib: 12_288,
                used_mib: 1_400,
                free_mib: 10_888,
            }
        );
    }

    #[test]
    fn rejects_invalid_or_inconsistent_device_memory_rows() {
        assert!(parse_nvidia_smi_memory("not-a-number, 3, 4").is_err());
        assert!(parse_nvidia_smi_memory("100, 101, 0").is_err());
        assert!(parse_nvidia_smi_memory("100, 50").is_err());
    }

    #[test]
    fn admission_validates_hardware_bounds_before_start() {
        assert!(CudaAdmission {
            gpu_index: MAX_GPU_INDEX + 1,
            max_used_mib: 1,
            startup_reserve_mib: 1,
        }
        .validate()
        .is_err());
        assert!(CudaAdmission {
            gpu_index: 0,
            max_used_mib: 0,
            startup_reserve_mib: 1,
        }
        .validate()
        .is_err());
        assert!(CudaAdmission {
            gpu_index: 0,
            max_used_mib: MAX_TRAINING_GPU_MEMORY_MIB + 1,
            startup_reserve_mib: 1,
        }
        .validate()
        .is_err());
        assert!(admission(MAX_TRAINING_GPU_MEMORY_MIB).validate().is_ok());
        assert!(admission(8192).admit_with(|_| Ok(snapshot(1024))).is_ok());
        assert!(admission(8192)
            .admit_with(|_| {
                Ok(CudaMemorySnapshot {
                    total_mib: 8_000,
                    used_mib: 1_024,
                    free_mib: 6_976,
                })
            })
            .is_err());
        assert!(admission(MAX_TRAINING_GPU_MEMORY_MIB)
            .admit_with(|_| {
                Ok(CudaMemorySnapshot {
                    total_mib: 2_048,
                    used_mib: 1_024,
                    free_mib: 1_024,
                })
            })
            .is_err());
        assert!(admission(4096)
            .admit_with(|_| {
                Ok(CudaMemorySnapshot {
                    total_mib: 2_048,
                    used_mib: 1_024,
                    free_mib: 1_024,
                })
            })
            .is_err());
    }

    #[test]
    fn admission_refuses_startup_usage_at_ceiling_or_below_reserve() {
        assert!(admission(1024).admit_with(|_| Ok(snapshot(1024))).is_err());
        assert!(admission(1024)
            .admit_with(|_| {
                Ok(CudaMemorySnapshot {
                    total_mib: 12_288,
                    used_mib: 700,
                    free_mib: 388,
                })
            })
            .is_err());
        // Physical device free memory can be ample while the configured
        // training ceiling leaves too little room for model initialization.
        assert!(CudaAdmission {
            gpu_index: 0,
            max_used_mib: 1024,
            startup_reserve_mib: 512,
        }
        .admit_with(|_| Ok(snapshot(700)))
        .unwrap_err()
        .to_string()
        .contains("training-ceiling headroom"));
        assert!(CudaAdmission {
            gpu_index: 0,
            max_used_mib: 1024,
            startup_reserve_mib: 512,
        }
        .admit_with(|_| Ok(snapshot(512)))
        .is_ok());
    }

    #[test]
    fn monitor_captures_peak_and_reports_physical_overage_at_safe_point() {
        let calls = Arc::new(AtomicUsize::new(0));
        let sampler_calls = Arc::clone(&calls);
        let monitor = CudaVramMonitor::start_with_sampler(
            monitor_admission(),
            Duration::from_millis(100),
            move |_| {
                let call = sampler_calls.fetch_add(1, Ordering::SeqCst);
                Ok(snapshot(if call == 0 { 900 } else { 1200 }))
            },
        )
        .unwrap();
        let deadline = Instant::now() + Duration::from_secs(2);
        while calls.load(Ordering::SeqCst) < 2 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(10));
        }
        assert!(calls.load(Ordering::SeqCst) >= 2);
        assert!(monitor
            .check()
            .unwrap_err()
            .to_string()
            .contains("exceeded"));
        assert_eq!(monitor.peak_snapshot().used_mib, 1200);
    }

    #[test]
    fn monitor_reports_sampler_failure_at_safe_point() {
        let calls = Arc::new(AtomicUsize::new(0));
        let sampler_calls = Arc::clone(&calls);
        let monitor = CudaVramMonitor::start_with_sampler(
            monitor_admission(),
            Duration::from_millis(100),
            move |_| {
                if sampler_calls.fetch_add(1, Ordering::SeqCst) == 0 {
                    Ok(snapshot(900))
                } else {
                    anyhow::bail!("fixture sampler failure")
                }
            },
        )
        .unwrap();
        let deadline = Instant::now() + Duration::from_secs(2);
        let mut failure = None;
        while Instant::now() < deadline {
            if let Err(error) = monitor.check() {
                failure = Some(error.to_string());
                break;
            }
            thread::sleep(Duration::from_millis(10));
        }
        assert!(failure.is_some_and(|error| error.contains("fixture sampler failure")));
    }

    #[test]
    fn monitor_fails_closed_when_failure_diagnostic_is_poisoned() {
        let monitor = CudaVramMonitor::start_with_sampler(
            monitor_admission(),
            Duration::from_secs(60),
            |_| Ok(snapshot(900)),
        )
        .unwrap();
        let failure = Arc::clone(&monitor.failure);
        let _ = thread::spawn(move || {
            let _guard = failure.lock().unwrap();
            panic!("poison the monitor diagnostic lock");
        })
        .join();

        monitor.failed.store(true, Ordering::Release);
        assert!(monitor
            .check()
            .unwrap_err()
            .to_string()
            .contains("failure state was poisoned"));
    }

    #[test]
    fn monitor_fails_closed_if_sampler_worker_panics() {
        let calls = Arc::new(AtomicUsize::new(0));
        let sampler_calls = Arc::clone(&calls);
        let monitor = CudaVramMonitor::start_with_sampler(
            monitor_admission(),
            Duration::from_millis(100),
            move |_| {
                if sampler_calls.fetch_add(1, Ordering::SeqCst) == 0 {
                    Ok(snapshot(900))
                } else {
                    panic!("fixture sampler panic");
                }
            },
        )
        .unwrap();
        let deadline = Instant::now() + Duration::from_secs(2);
        while !monitor.worker.as_ref().is_some_and(JoinHandle::is_finished)
            && Instant::now() < deadline
        {
            thread::sleep(Duration::from_millis(10));
        }
        assert!(monitor
            .check()
            .unwrap_err()
            .to_string()
            .contains("worker exited unexpectedly"));
    }

    #[test]
    fn maps_logical_cuda_ordinals_through_visible_device_list() {
        assert_eq!(physical_cuda_selector(0, Some("2,0")).unwrap(), "2");
        assert_eq!(physical_cuda_selector(1, Some("2,0")).unwrap(), "0");
        assert_eq!(
            physical_cuda_selector(0, Some("GPU-a1b2c3d4,MIG-0abc1234")).unwrap(),
            "GPU-a1b2c3d4"
        );
        assert_eq!(
            physical_cuda_selector(1, Some("GPU-a1b2c3d4,MIG-0abc1234")).unwrap(),
            "MIG-0abc1234"
        );
        assert_eq!(physical_cuda_selector(3, None).unwrap(), "3");
    }

    #[test]
    fn rejects_invalid_or_missing_visible_cuda_selectors() {
        assert!(physical_cuda_selector(0, Some("")).is_err());
        assert!(physical_cuda_selector(1, Some("0,,1")).is_err());
        assert!(physical_cuda_selector(2, Some("1,0")).is_err());
        assert!(physical_cuda_selector(0, Some("-1")).is_err());
        assert!(physical_cuda_selector(0, Some("GPU-")).is_err());
        assert!(physical_cuda_selector(0, Some("cuda:0")).is_err());
    }

    #[test]
    fn peak_snapshot_tracks_highest_observed_device_use() {
        let start = CudaMemorySnapshot {
            total_mib: 12_288,
            used_mib: 1_000,
            free_mib: 11_288,
        };
        let peak = CudaMemorySnapshot {
            total_mib: 12_288,
            used_mib: 2_500,
            free_mib: 9_788,
        };
        let lower = CudaMemorySnapshot {
            total_mib: 12_288,
            used_mib: 1_500,
            free_mib: 10_788,
        };
        assert_eq!(max_memory_snapshot(start, peak), peak);
        assert_eq!(max_memory_snapshot(peak, lower), peak);
    }

    #[cfg(unix)]
    #[test]
    fn bounded_command_kills_and_reaps_a_timed_out_process() {
        let start = Instant::now();
        let result = run_bounded_command(
            Command::new("sh").args(["-c", "exec sleep 2"]),
            Duration::from_millis(50),
        );
        assert!(result.unwrap_err().to_string().contains("deadline"));
        assert!(start.elapsed() < Duration::from_secs(1));
    }

    #[cfg(unix)]
    #[test]
    fn bounded_command_rejects_excessive_output_without_retaining_it() {
        let result = run_bounded_command(
            Command::new("sh").args(["-c", "head -c 8192 /dev/zero"]),
            Duration::from_secs(1),
        );
        assert!(result.unwrap_err().to_string().contains("output exceeded"));
    }

    #[test]
    fn nvidia_smi_selector_prefers_system_binary_when_present() {
        let selected = nvidia_smi_executable();
        if Path::new("/usr/bin/nvidia-smi").is_file() {
            assert_eq!(selected, "/usr/bin/nvidia-smi");
        } else {
            assert_eq!(selected, "nvidia-smi");
        }
    }
}
