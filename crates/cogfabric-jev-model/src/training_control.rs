//! Cross-process cooperative admission between inference and checkpointed training.
//!
//! Inference owns one advisory-locked marker for the duration of a resource
//! lease. Trainers inspect the directory only after an optimizer checkpoint
//! boundary and wait while any live inference marker exists.

use anyhow::{ensure, Context, Result};
use std::{
    fs,
    io::Write,
    os::{
        fd::AsRawFd,
        unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt},
    },
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

const MARKER_PREFIX: &str = "inference-";
const MARKER_SUFFIX: &str = ".active";
const MAX_MARKERS: usize = 4096;
const POLL_INTERVAL: Duration = Duration::from_millis(25);
static NEXT_MARKER: AtomicU64 = AtomicU64::new(1);

/// Derive a private process-shared demand directory from the Store's runtime lock.
pub fn demand_directory(runtime_lock: &Path) -> PathBuf {
    let mut name = runtime_lock.as_os_str().to_os_string();
    name.push(".training-demand");
    PathBuf::from(name)
}

/// A live marker held by an inference reservation. OS lock release handles
/// process death; a trainer removes an unlocked stale marker when scanning.
pub struct InferenceDemandLease {
    path: PathBuf,
    file: fs::File,
}

impl InferenceDemandLease {
    pub fn acquire(directory: &Path) -> Result<Self> {
        ensure_private_directory(directory)?;
        let id = NEXT_MARKER.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let stem = format!("{}{}-{nanos}-{id}", MARKER_PREFIX, std::process::id());
        let pending = directory.join(format!("{stem}.pending"));
        let active = directory.join(format!("{stem}{MARKER_SUFFIX}"));
        let mut file = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open(&pending)
            .context("Create inference demand marker")?;
        if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
            let error = std::io::Error::last_os_error();
            let _ = fs::remove_file(&pending);
            return Err(error).context("Lock inference demand marker");
        }
        file.write_all(b"CGF inference demand v1\n")?;
        fs::rename(&pending, &active).context("Publish inference demand marker")?;
        Ok(Self { path: active, file })
    }
}

impl Drop for InferenceDemandLease {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
        let _ = unsafe { libc::flock(self.file.as_raw_fd(), libc::LOCK_UN) };
    }
}

/// Return true when a live inference lease is present. Unlocked markers are
/// stale (for example after a process crash) and are removed fail-closed.
pub fn inference_is_active(directory: &Path) -> Result<bool> {
    ensure_private_directory(directory)?;
    let mut count = 0usize;
    for entry in fs::read_dir(directory)? {
        let entry = entry?;
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if !name.starts_with(MARKER_PREFIX) || !name.ends_with(MARKER_SUFFIX) {
            continue;
        }
        count += 1;
        ensure!(
            count <= MAX_MARKERS,
            "Inference demand marker capacity exhausted"
        );
        let path = entry.path();
        let metadata = fs::symlink_metadata(&path)?;
        ensure!(
            metadata.is_file() && !metadata.file_type().is_symlink(),
            "Invalid inference demand marker"
        );
        let file = fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open(&path)?;
        if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
            let error = std::io::Error::last_os_error();
            if error.raw_os_error() == Some(libc::EWOULDBLOCK) {
                return Ok(true);
            }
            return Err(error).context("Inspect inference demand marker lock");
        }
        // The lock succeeded, so no inference owner retains this marker.
        fs::remove_file(path)?;
    }
    Ok(false)
}

/// Pause at a caller-established checkpoint boundary until inference demand
/// clears. The trainer process and optimizer remain alive and resume in place.
pub fn wait_until_inference_idle(directory: &Path) -> Result<()> {
    while inference_is_active(directory)? {
        std::thread::sleep(POLL_INTERVAL);
    }
    Ok(())
}

fn ensure_private_directory(directory: &Path) -> Result<()> {
    match fs::symlink_metadata(directory) {
        Ok(metadata) => ensure!(
            metadata.is_dir() && !metadata.file_type().is_symlink(),
            "Inference demand path must be a real directory"
        ),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            fs::DirBuilder::new().mode(0o700).create(directory)?;
        }
        Err(error) => return Err(error.into()),
    }
    let metadata = fs::symlink_metadata(directory)?;
    ensure!(
        metadata.is_dir() && !metadata.file_type().is_symlink(),
        "Invalid inference demand directory"
    );
    ensure!(
        metadata.permissions().mode() & 0o077 == 0,
        "Inference demand directory permissions are too broad"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inference_marker_blocks_then_resumes_checkpointed_training() {
        let root = std::env::temp_dir().join(format!(
            "jev-training-control-{}",
            NEXT_MARKER.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&root).unwrap();
        let directory = root.join("demand");
        let lease = InferenceDemandLease::acquire(&directory).unwrap();
        assert!(inference_is_active(&directory).unwrap());

        let worker_directory = directory.clone();
        let (sender, receiver) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            wait_until_inference_idle(&worker_directory).unwrap();
            sender.send(()).unwrap();
        });
        assert!(receiver.recv_timeout(Duration::from_millis(100)).is_err());
        drop(lease);
        receiver.recv_timeout(Duration::from_secs(2)).unwrap();
        worker.join().unwrap();
        assert!(!inference_is_active(&directory).unwrap());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn demand_directory_is_derived_from_store_runtime_lock() {
        assert_eq!(
            demand_directory(Path::new("/tmp/home.db.runtime.lock")),
            PathBuf::from("/tmp/home.db.runtime.lock.training-demand")
        );
    }
}
