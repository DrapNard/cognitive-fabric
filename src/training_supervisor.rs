//! Owns the child lifecycle for an operator-approved native training run.
//!
//! The supervisor observes the durable job revision and reaps its child when
//! another operator process changes that state. It never signals a PID from
//! SQLite or from model output.

use crate::store::{training_jobs::TrainingJobState, Store};
use anyhow::{anyhow, ensure, Context, Result};
use std::process::ExitStatus;
use tokio::{process::Child, time::Duration};

const STATE_POLL_INTERVAL: Duration = Duration::from_millis(100);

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

/// Produce a stable error for a child termination that cannot be mistaken for
/// successful training completion.
pub fn state_change_error(state: &TrainingJobState) -> anyhow::Error {
    anyhow!("Training runner stopped and reaped after job state changed to {state:?}")
}
