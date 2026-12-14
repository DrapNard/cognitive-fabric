#![cfg(target_os = "linux")]

use cogfabric::{
    store::{training_jobs::MAX_CHECKPOINT_BYTES, Store},
    training_supervisor::TrainingRunLease,
};
use cogfabric_jev_model::praxis_training_checkpoint::decode_praxis_training_checkpoint;
use serde_json::Value;
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Child, Command, ExitStatus, Stdio},
    thread,
    time::{Duration, Instant},
};
use uuid::Uuid;

fn run(home: &Path, args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_cogfabric"))
        .arg("--home")
        .arg(home)
        .arg("--json")
        .args(args)
        .output()
        .unwrap()
}

fn require_success(output: std::process::Output) -> Value {
    assert!(
        output.status.success(),
        "command failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

fn run_with_timeout(home: &Path, args: &[&str], timeout: Duration) -> ExitStatus {
    let mut child = Command::new(env!("CARGO_BIN_EXE_cogfabric"))
        .arg("--home")
        .arg(home)
        .arg("--json")
        .args(args)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let deadline = Instant::now() + timeout;
    loop {
        if let Some(status) = child.try_wait().unwrap() {
            return status;
        }
        if Instant::now() >= deadline {
            let supervisor = child.id() as i32;
            let children_path = format!("/proc/{supervisor}/task/{supervisor}/children");
            if let Some(pid) = runner_child_now(&children_path) {
                let _ = unsafe { libc::kill(-pid, libc::SIGKILL) };
            }
            let _ = unsafe { libc::kill(supervisor, libc::SIGKILL) };
            let _ = child.wait();
            panic!("command exceeded {timeout:?}; the live training lease did not deny CLI recovery promptly");
        }
        thread::sleep(Duration::from_millis(20));
    }
}

fn build_praxis_runner(repository: &Path) -> PathBuf {
    let manifest = repository.join("research/jev-lab/Cargo.toml");
    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let built = Command::new(&cargo)
        .args(["build", "--manifest-path"])
        .arg(&manifest)
        .args(["--bin", "praxis_orchestration"])
        .current_dir(repository)
        .output()
        .unwrap();
    assert!(
        built.status.success(),
        "Praxis runner build failed:\n{}\n{}",
        String::from_utf8_lossy(&built.stdout),
        String::from_utf8_lossy(&built.stderr)
    );

    let metadata = Command::new(cargo)
        .args([
            "metadata",
            "--no-deps",
            "--format-version",
            "1",
            "--manifest-path",
        ])
        .arg(&manifest)
        .current_dir(repository)
        .output()
        .unwrap();
    assert!(metadata.status.success());
    let metadata: Value = serde_json::from_slice(&metadata.stdout).unwrap();
    metadata["target_directory"]
        .as_str()
        .map(PathBuf::from)
        .unwrap()
        .join("debug/praxis_orchestration")
}

fn wait_for<T>(description: &str, timeout: Duration, mut check: impl FnMut() -> Option<T>) -> T {
    let deadline = Instant::now() + timeout;
    loop {
        if let Some(value) = check() {
            return value;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for {description}"
        );
        thread::sleep(Duration::from_millis(20));
    }
}

fn runner_child(supervisor: u32) -> i32 {
    let path = format!("/proc/{supervisor}/task/{supervisor}/children");
    wait_for(
        "Praxis training runner child",
        Duration::from_secs(30),
        || runner_child_now(&path),
    )
}

fn runner_child_now(children_path: &str) -> Option<i32> {
    let children = fs::read_to_string(children_path).ok()?;
    children.split_whitespace().find_map(|child| {
        let pid = child.parse::<i32>().ok()?;
        let command = fs::read(format!("/proc/{pid}/cmdline")).ok()?;
        let command = String::from_utf8_lossy(&command);
        command.contains("--checkpoint-state").then_some(pid)
    })
}

fn lock_owner(path: &Path) -> Option<i32> {
    use std::os::unix::fs::MetadataExt;
    let inode = fs::metadata(path).ok()?.ino().to_string();
    fs::read_to_string("/proc/locks")
        .ok()?
        .lines()
        .find_map(|line| {
            let fields = line.split_whitespace().collect::<Vec<_>>();
            (fields.len() > 5 && fields[5].ends_with(&format!(":{inode}")))
                .then(|| fields[4].parse().ok())
                .flatten()
        })
}

fn checkpoint(path: &Path) -> Option<(Vec<u8>, u32)> {
    let bytes = cogfabric::security::read_regular_bytes(path, MAX_CHECKPOINT_BYTES).ok()?;
    let decoded = decode_praxis_training_checkpoint(&bytes).ok()?;
    Some((bytes, decoded.metadata.completed_updates))
}

struct SupervisedCli {
    child: Child,
    runner_group: Option<i32>,
}

struct TemporaryHome(PathBuf);

impl Drop for TemporaryHome {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

impl SupervisedCli {
    fn spawn(home: &Path, id: &str, revision: u32) -> Self {
        let child = Command::new(env!("CARGO_BIN_EXE_cogfabric"))
            .arg("--home")
            .arg(home)
            .arg("--json")
            .args([
                "training-job",
                "execute",
                id,
                &revision.to_string(),
                "--approve",
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        Self {
            child,
            runner_group: None,
        }
    }

    fn pid(&self) -> u32 {
        self.child.id()
    }

    fn runner_pid(&mut self) -> i32 {
        let pid = runner_child(self.pid());
        self.runner_group = Some(pid);
        pid
    }

    fn signal(&self, signal: i32) {
        let result = unsafe { libc::kill(self.pid() as i32, signal) };
        assert_eq!(result, 0, "failed to signal supervised CLI");
    }

    fn wait(&mut self) -> ExitStatus {
        self.child.wait().unwrap()
    }

    fn kill_runner_group(&mut self) {
        if let Some(group) = self.runner_group.take() {
            let result = unsafe { libc::kill(-group, libc::SIGKILL) };
            assert!(
                result == 0 || std::io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH),
                "failed to kill owned test runner process group"
            );
        }
    }
}

impl Drop for SupervisedCli {
    fn drop(&mut self) {
        if self.runner_group.is_none() {
            let children_path = format!(
                "/proc/{}/task/{}/children",
                self.child.id(),
                self.child.id()
            );
            self.runner_group = runner_child_now(&children_path);
        }
        if self.child.try_wait().ok().flatten().is_none() {
            let _ = unsafe { libc::kill(self.child.id() as i32, libc::SIGKILL) };
            let _ = self.child.wait();
        }
        self.kill_runner_group();
    }
}

#[test]
fn cli_recovers_orphaned_praxis_actor_critic_from_its_exact_checkpoint() {
    let home = std::env::temp_dir().join(format!("cgf-praxis-orphan-{}", Uuid::new_v4()));
    fs::create_dir(&home).unwrap();
    let _temporary_home = TemporaryHome(home.clone());
    let repository = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let runner = build_praxis_runner(&repository);

    let registered = require_success(run(
        &home,
        &[
            "training-job",
            "register-runner",
            "jev_lab.praxis_orchestration",
            "0.1.4",
            runner.to_str().unwrap(),
            "--approve",
        ],
    ));
    assert_eq!(registered["trainer_id"], "jev_lab.praxis_orchestration");

    let prepared = Command::new(&runner)
        .args([
            "--prepare-only",
            "--training-mode",
            "outcome",
            "--objective",
            "actor-critic",
            "--episodes",
            "16",
            "--epochs",
            "100",
            "--seed",
            "73",
        ])
        .output()
        .unwrap();
    assert!(
        prepared.status.success(),
        "Praxis preparation failed: {}",
        String::from_utf8_lossy(&prepared.stderr)
    );
    let preparation = home.join("praxis-preparation.json");
    fs::write(&preparation, &prepared.stdout).unwrap();
    let created = require_success(run(
        &home,
        &[
            "training-job",
            "create-prepared",
            preparation.to_str().unwrap(),
            "--capability",
            "praxis.orchestration.checkpoint_recovery_test",
            "--source",
            "authored-fixture",
            "--license",
            "CC0",
            "--max-wall-seconds",
            "3600",
        ],
    ));
    let id = created["id"].as_str().unwrap().to_owned();
    let initial_revision = created["revision"].as_u64().unwrap() as u32;
    let run_directory = home.join("training-runs").join(&id);
    let checkpoint_path = run_directory.join("training-state.ckpt");

    let mut first = SupervisedCli::spawn(&home, &id, initial_revision);
    let runner_pid = first.runner_pid();
    let (_, first_step) = wait_for(
        "first valid Praxis optimizer checkpoint",
        Duration::from_secs(120),
        || checkpoint(&checkpoint_path).filter(|(_, step)| *step >= 2),
    );
    assert!(first_step >= 2);
    assert_eq!(unsafe { libc::getpgid(runner_pid) }, runner_pid);
    first.signal(libc::SIGKILL);
    assert!(!first.wait().success());
    assert_eq!(unsafe { libc::kill(runner_pid, 0) }, 0);

    let lease_path = run_directory.join("runner.lock");
    let lease_error = match TrainingRunLease::acquire(&lease_path, false) {
        Ok(lease) => {
            drop(lease);
            panic!("Praxis runner process {runner_pid} did not retain the inherited run lease")
        }
        Err(error) => error,
    };
    assert!(lease_error
        .to_string()
        .contains("active supervisor or runner"));
    assert_eq!(lock_owner(&lease_path), Some(first.pid() as i32));

    let still_running = require_success(run(&home, &["training-job", "show", &id]));
    assert_eq!(still_running["state"], "running");
    let refused = run_with_timeout(
        &home,
        &[
            "training-job",
            "execute",
            &id,
            &still_running["revision"].as_u64().unwrap().to_string(),
            "--approve",
        ],
        Duration::from_secs(10),
    );
    assert!(!refused.success());
    assert_eq!(
        require_success(run(&home, &["training-job", "show", &id]))["state"],
        "running"
    );

    first.kill_runner_group();
    let released_lease = wait_for(
        "orphan Praxis runner lease release",
        Duration::from_secs(30),
        || TrainingRunLease::acquire(&lease_path, false).ok(),
    );
    drop(released_lease);
    let (orphan_checkpoint, orphan_step) = checkpoint(&checkpoint_path).unwrap();
    assert!(orphan_step >= first_step);

    let recoverable = require_success(run(&home, &["training-job", "show", &id]));
    let mut resumed =
        SupervisedCli::spawn(&home, &id, recoverable["revision"].as_u64().unwrap() as u32);
    let resumed_pid = resumed.runner_pid();
    let retained_resume = wait_for(
        "exact adopted Praxis resume file",
        Duration::from_secs(30),
        || {
            fs::read_dir(&run_directory)
                .ok()?
                .filter_map(Result::ok)
                .find(|entry| entry.file_name().to_string_lossy().starts_with("resume-"))
                .and_then(|entry| fs::read(entry.path()).ok())
        },
    );
    assert_eq!(retained_resume, orphan_checkpoint);

    let (resumed_checkpoint, resumed_step) = wait_for(
        "resumed Praxis training to advance its checkpoint",
        Duration::from_secs(120),
        || checkpoint(&checkpoint_path).filter(|(_, step)| *step > orphan_step),
    );
    assert!(resumed_step > orphan_step);
    assert_ne!(resumed_checkpoint, orphan_checkpoint);
    assert_eq!(unsafe { libc::kill(-resumed_pid, 0) }, 0);
    resumed.signal(libc::SIGINT);
    assert!(!resumed.wait().success());

    let (final_checkpoint, final_step) = checkpoint(&checkpoint_path).unwrap();
    assert!(final_step >= resumed_step);
    let saved = require_success(run(&home, &["training-job", "show", &id]));
    assert_eq!(saved["state"], "checkpointed");
    assert_eq!(saved["checkpoint_step"], final_step);
    let store = Store::open(&home.join("fabric.sqlite3")).unwrap();
    let job = store.training_job(&id).unwrap();
    assert_eq!(
        job.state,
        cogfabric::store::training_jobs::TrainingJobState::Checkpointed
    );
    let saved_bytes = store
        .read_training_checkpoint(&job, &home.join("training-checkpoints"))
        .unwrap();
    let decoded = decode_praxis_training_checkpoint(&saved_bytes).unwrap();
    assert_eq!(decoded.metadata.completed_updates, final_step);
    assert_eq!(saved_bytes, final_checkpoint);
    assert_eq!(decoded.metadata.job_id, id);
    assert_eq!(decoded.metadata.trainer_id, "jev_lab.praxis_orchestration");
    assert_eq!(decoded.metadata.trainer_revision, "0.1.4");
    let checkpoint_events = store
        .training_job_events(&id)
        .unwrap()
        .into_iter()
        .filter(|event| event.kind == "checkpointed")
        .filter_map(|event| event.payload["step"].as_u64())
        .collect::<Vec<_>>();
    assert!(checkpoint_events.contains(&(orphan_step as u64)));
    assert!(checkpoint_events.contains(&(final_step as u64)));
    for step in [orphan_step, final_step] {
        assert_eq!(
            checkpoint_events
                .iter()
                .filter(|event_step| **event_step == u64::from(step))
                .count(),
            1,
            "checkpoint step {step} must have exactly one durable event"
        );
    }
}
