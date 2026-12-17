//! Owns the child lifecycle for an operator-approved native training run.
//!
//! The supervisor observes the durable job revision and reaps its child when
//! another operator process changes that state. It never signals a PID from
//! SQLite or from model output.

use crate::store::{training_jobs::TrainingJobState, Store};
use anyhow::{anyhow, ensure, Context, Result};
use std::{
    fs,
    os::fd::AsRawFd,
    os::unix::{fs::OpenOptionsExt, process::CommandExt},
    path::Path,
    process::ExitStatus,
};
use tokio::{process::Child, time::Duration};

const STATE_POLL_INTERVAL: Duration = Duration::from_millis(100);

/// A per-job OS lock held by both the supervisor and its runner child. If the
/// supervisor exits unexpectedly, the child keeps the lease until it exits.
pub struct TrainingRunLease {
    file: fs::File,
}

impl TrainingRunLease {
    pub fn acquire(path: &Path, create: bool) -> Result<Self> {
        let mut options = fs::OpenOptions::new();
        options
            .read(true)
            .write(true)
            .custom_flags(libc::O_NOFOLLOW);
        if create {
            options.create(true).mode(0o600);
        } else {
            let metadata = fs::symlink_metadata(path)?;
            ensure!(
                metadata.is_file() && !metadata.file_type().is_symlink(),
                "Training run lease must be a regular file"
            );
        }
        let file = options.open(path)?;
        ensure!(
            unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } == 0,
            "Training run lease is held by an active supervisor or runner"
        );
        Ok(Self { file })
    }

    /// Keep the lock descriptor open in the exec'd runner, so a supervisor
    /// crash cannot make a live child look orphaned and safe to restart.
    pub fn inherit_by(&self, command: &mut tokio::process::Command) {
        let descriptor = self.file.as_raw_fd();
        unsafe {
            command.as_std_mut().pre_exec(move || {
                let flags = libc::fcntl(descriptor, libc::F_GETFD);
                if flags < 0 {
                    return Err(std::io::Error::last_os_error());
                }
                if libc::fcntl(descriptor, libc::F_SETFD, flags & !libc::FD_CLOEXEC) < 0 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
    }
}

#[derive(Debug)]
pub enum SupervisedRunnerOutcome {
    Completed(ExitStatus),
    JobStateChanged {
        state: TrainingJobState,
        runner_status: ExitStatus,
    },
    Interrupted(ExitStatus),
    TimedOut(ExitStatus),
}

async fn wait_for_job_state_change(
    store: &Store,
    job_id: &str,
    expected_revision: u32,
) -> Result<TrainingJobState> {
    loop {
        tokio::time::sleep(STATE_POLL_INTERVAL).await;
        let current = store.training_job(job_id)?;
        if current.revision != expected_revision || current.state != TrainingJobState::Running {
            return Ok(current.state);
        }
    }
}

fn owned_process_group(child: &Child) -> Result<libc::pid_t> {
    let child_id = child
        .id()
        .context("Training runner child has no live process identifier")?;
    let child_pid = libc::pid_t::try_from(child_id)?;
    // Both training launch paths set process_group(0), so this id can only
    // signal the isolated process group owned by the Child handle.
    let process_group = unsafe { libc::getpgid(child_pid) };
    ensure!(
        process_group == child_pid,
        "Training runner is not isolated in its own process group"
    );
    Ok(process_group)
}

async fn kill_and_reap(child: &mut Child, process_group: libc::pid_t) -> Result<ExitStatus> {
    // The group leader remains an unreaped child until wait() below, so its
    // numeric id cannot be reused while the group signal is being delivered.
    let result = unsafe { libc::kill(-process_group, libc::SIGKILL) };
    if result != 0 {
        let error = std::io::Error::last_os_error();
        if error.raw_os_error() != Some(libc::ESRCH) {
            // Still terminate and reap the directly owned child before
            // returning the group-signal error.
            let _ = child.start_kill();
            let _ = child.wait().await;
            return Err(error.into());
        }
    }
    Ok(child.wait().await?)
}

/// Wait for a trainer process, its hard wall deadline, an external durable job
/// state change, or Ctrl-C. Every non-completion outcome kills and reaps the
/// exact child handle owned by this supervisor.
pub async fn supervise_training_runner(
    store: &Store,
    job_id: &str,
    running_revision: u32,
    wall_budget: Duration,
    mut child: Child,
) -> Result<SupervisedRunnerOutcome> {
    let process_group = match owned_process_group(&child) {
        Ok(process_group) => process_group,
        Err(error) => {
            let _ = child.start_kill();
            let _ = child.wait().await;
            return Err(error);
        }
    };
    tokio::select! {
        status = tokio::time::timeout(wall_budget, child.wait()) => {
            match status {
                Ok(status) => Ok(SupervisedRunnerOutcome::Completed(status?)),
                Err(_) => Ok(SupervisedRunnerOutcome::TimedOut(kill_and_reap(&mut child, process_group).await?)),
            }
        }
        state = wait_for_job_state_change(store, job_id, running_revision) => {
            let runner_status = kill_and_reap(&mut child, process_group).await?;
            Ok(SupervisedRunnerOutcome::JobStateChanged {
                state: state?,
                runner_status,
            })
        }
        signal = tokio::signal::ctrl_c() => {
            let runner_status = kill_and_reap(&mut child, process_group).await?;
            signal?;
            Ok(SupervisedRunnerOutcome::Interrupted(runner_status))
        }
    }
}

/// Supervise a trainer while durably publishing complete checkpoints as its
/// atomically-written checkpoint file advances. The callback returns the new
/// Running job revision after each persisted checkpoint; it must only report a
/// checkpoint after Store has accepted the exact bytes.
pub async fn supervise_training_runner_with_checkpoints<F>(
    store: &Store,
    job_id: &str,
    running_revision: u32,
    wall_budget: Duration,
    checkpoint_interval: Duration,
    mut child: Child,
    mut checkpoint: F,
) -> Result<SupervisedRunnerOutcome>
where
    F: FnMut(&Store, u32) -> Result<Option<u32>>,
{
    ensure!(
        checkpoint_interval >= Duration::from_millis(100)
            && checkpoint_interval <= Duration::from_secs(30),
        "Training checkpoint polling interval is outside the safe range"
    );
    let process_group = match owned_process_group(&child) {
        Ok(process_group) => process_group,
        Err(error) => {
            let _ = child.start_kill();
            let _ = child.wait().await;
            return Err(error);
        }
    };
    let mut revision = running_revision;
    let mut interval = tokio::time::interval(checkpoint_interval);
    interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    interval.tick().await;
    let deadline = tokio::time::sleep(wall_budget);
    tokio::pin!(deadline);
    loop {
        tokio::select! {
            status = child.wait() => return Ok(SupervisedRunnerOutcome::Completed(status?)),
            state = wait_for_job_state_change(store, job_id, revision) => {
                let runner_status = kill_and_reap(&mut child, process_group).await?;
                return Ok(SupervisedRunnerOutcome::JobStateChanged { state: state?, runner_status });
            }
            _ = interval.tick() => {
                match checkpoint(store, revision) {
                    Ok(Some(next_revision)) => revision = next_revision,
                    Ok(None) => {},
                    Err(error) => {
                        let _ = kill_and_reap(&mut child, process_group).await?;
                        return Err(error.context("Persist trainer update-boundary checkpoint"));
                    }
                }
            }
            _ = &mut deadline => return Ok(SupervisedRunnerOutcome::TimedOut(kill_and_reap(&mut child, process_group).await?)),
            signal = tokio::signal::ctrl_c() => {
                let runner_status = kill_and_reap(&mut child, process_group).await?;
                signal?;
                return Ok(SupervisedRunnerOutcome::Interrupted(runner_status));
            }
        }
    }
}

/// Produce a stable error for a child termination that cannot be mistaken for
/// successful training completion.
pub fn state_change_error(state: &TrainingJobState) -> anyhow::Error {
    anyhow!("Training runner stopped and reaped after job state changed to {state:?}")
}

#[cfg(test)]
mod tests {
    use super::TrainingRunLease;
    use std::{fs, path::PathBuf};
    use tokio::process::Command;

    fn lease_path() -> PathBuf {
        std::env::temp_dir().join(format!("training-run-lease-{}.lock", uuid::Uuid::new_v4()))
    }

    #[tokio::test]
    async fn runner_inherits_lease_until_it_exits() {
        let path = lease_path();
        let lease = TrainingRunLease::acquire(&path, true).unwrap();
        let mut command = Command::new("sleep");
        command.arg("0.25");
        lease.inherit_by(&mut command);
        let mut child = command.spawn().unwrap();
        drop(lease);

        assert!(TrainingRunLease::acquire(&path, false).is_err());
        assert!(child.wait().await.unwrap().success());
        let recovered = TrainingRunLease::acquire(&path, false).unwrap();
        drop(recovered);
        fs::remove_file(path).unwrap();
    }
}
