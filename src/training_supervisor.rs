//! Owns the child lifecycle for an operator-approved native training run.
//!
//! The supervisor observes the durable job revision and reaps its child when
//! another operator process changes that state. It never signals a PID from
//! SQLite or from model output.

use crate::store::{training_jobs::TrainingJobState, Store};
use anyhow::{anyhow, Result};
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

async fn kill_and_reap(child: &mut Child) -> Result<ExitStatus> {
    if let Err(kill_error) = child.start_kill() {
        if child.try_wait()?.is_none() {
            return Err(kill_error.into());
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
    tokio::select! {
        status = tokio::time::timeout(wall_budget, child.wait()) => {
            match status {
                Ok(status) => Ok(SupervisedRunnerOutcome::Completed(status?)),
                Err(_) => Ok(SupervisedRunnerOutcome::TimedOut(kill_and_reap(&mut child).await?)),
            }
        }
        state = wait_for_job_state_change(store, job_id, running_revision) => {
            let runner_status = kill_and_reap(&mut child).await?;
            Ok(SupervisedRunnerOutcome::JobStateChanged {
                state: state?,
                runner_status,
            })
        }
        signal = tokio::signal::ctrl_c() => {
            let runner_status = kill_and_reap(&mut child).await?;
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
