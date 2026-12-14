#![cfg(target_os = "linux")]

use serde_json::Value;
use std::{
    fs,
    os::unix::fs::{DirBuilderExt, OpenOptionsExt},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    thread,
    time::{Duration, Instant},
};
use uuid::Uuid;

struct TemporaryHome(PathBuf);

impl TemporaryHome {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!("graph-critic-job-cli-{}", Uuid::new_v4()));
        fs::DirBuilder::new().mode(0o700).create(&path).unwrap();
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TemporaryHome {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn build_runner(repository: &Path) -> PathBuf {
    let manifest = repository.join("research/jev-lab/Cargo.toml");
    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let build = Command::new(&cargo)
        .args(["build", "--manifest-path"])
        .arg(&manifest)
        .args(["--bin", "noesis_graph_critic"])
        .current_dir(repository)
        .output()
        .unwrap();
    assert!(
        build.status.success(),
        "Graph Critic runner build failed:\n{}\n{}",
        String::from_utf8_lossy(&build.stdout),
        String::from_utf8_lossy(&build.stderr)
    );

    let metadata = Command::new(cargo)
        .args([
            "metadata",
            "--no-deps",
            "--format-version",
            "1",
            "--manifest-path",
        ])
        .arg(manifest)
        .current_dir(repository)
        .output()
        .unwrap();
    assert!(metadata.status.success());
    let metadata: Value = serde_json::from_slice(&metadata.stdout).unwrap();
    PathBuf::from(metadata["target_directory"].as_str().unwrap()).join("debug/noesis_graph_critic")
}

fn run(home: &Path, args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_cogfabric"))
        .arg("--home")
        .arg(home)
        .arg("--json")
        .args(args)
        .env_clear()
        .stdin(Stdio::null())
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

fn write_private(path: &Path, bytes: &[u8]) {
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)
        .unwrap();
    use std::io::Write;
    file.write_all(bytes).unwrap();
    file.sync_all().unwrap();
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
        thread::sleep(Duration::from_millis(10));
    }
}

fn supervised_runner_pid(supervisor: u32) -> Option<i32> {
    let children =
        fs::read_to_string(format!("/proc/{supervisor}/task/{supervisor}/children")).ok()?;
    children.split_whitespace().find_map(|child| {
        let pid = child.parse::<i32>().ok()?;
        let command = fs::read(format!("/proc/{pid}/cmdline")).ok()?;
        String::from_utf8_lossy(&command)
            .contains("--checkpoint-state")
            .then_some(pid)
    })
}

struct InterruptedCli {
    child: Child,
    runner_group: Option<i32>,
}

impl InterruptedCli {
    fn spawn(home: &Path, id: &str, revision: u64) -> Self {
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

    fn runner_pid(&mut self) -> i32 {
        let pid = wait_for("graph Critic runner child", Duration::from_secs(30), || {
            supervised_runner_pid(self.child.id())
        });
        self.runner_group = Some(pid);
        pid
    }

    fn kill_runner_group(&mut self) {
        if let Some(group) = self.runner_group.take() {
            let result = unsafe { libc::kill(-group, libc::SIGKILL) };
            assert!(
                result == 0 || std::io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH),
                "failed to kill owned graph Critic runner process group"
            );
        }
    }
}

impl Drop for InterruptedCli {
    fn drop(&mut self) {
        if self.child.try_wait().ok().flatten().is_none() {
            let _ = unsafe { libc::kill(self.child.id() as i32, libc::SIGKILL) };
            let _ = self.child.wait();
        }
        self.kill_runner_group();
    }
}

#[test]
fn durable_graph_critic_job_trains_and_registers_an_inactive_candidate() {
    let home = TemporaryHome::new();
    let repository = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let runner = build_runner(&repository);
    let preparation = Command::new(&runner)
        .args([
            "--seed",
            "77124",
            "--train-graphs",
            "8",
            "--validation-graphs",
            "4",
            "--test-graphs",
            "4",
            "--epochs",
            "1",
            "--learning-rate",
            "0.001",
            "--prepare-only",
        ])
        .env_clear()
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert!(
        preparation.status.success(),
        "Graph Critic preparation failed: {}",
        String::from_utf8_lossy(&preparation.stderr)
    );
    let preparation_path = home.path().join("critic-preparation.json");
    write_private(&preparation_path, &preparation.stdout);

    require_success(run(
        home.path(),
        &[
            "training-job",
            "register-runner",
            "jev_lab.noesis_graph_critic",
            "0.1.1",
            runner.to_str().unwrap(),
            "--approve",
        ],
    ));
    let created = require_success(run(
        home.path(),
        &[
            "training-job",
            "create-prepared",
            preparation_path.to_str().unwrap(),
            "--capability",
            "path.critic",
            "--source",
            "authored-fixture",
            "--license",
            "CC0",
        ],
    ));
    let job_id = created["id"].as_str().unwrap();
    let revision = created["revision"].as_u64().unwrap().to_string();
    let execution = require_success(run(
        home.path(),
        &["training-job", "execute", job_id, &revision, "--approve"],
    ));
    assert_eq!(execution["state"], "completed");
    let result: Value = serde_json::from_str(execution["result_json"].as_str().unwrap()).unwrap();
    assert_eq!(
        result["evaluator_id"],
        "noesis_graph_critic.same_runner_critic.v1"
    );
    assert_eq!(result["held_out_examples"], 16);
    assert_eq!(result["metric_name"], "same_runner_accuracy");

    let candidate = require_success(run(home.path(), &["native-candidate", "register", job_id]));
    assert_eq!(candidate["capability"], "path.critic");
    assert_eq!(candidate["role"], "critic");
    assert_eq!(candidate["state"], "inactive");
    assert_eq!(candidate["version"], 1);
}

#[test]
fn durable_graph_critic_job_adopts_and_resumes_its_exact_orphan_checkpoint() {
    let home = TemporaryHome::new();
    let repository = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let runner = build_runner(&repository);
    let preparation = Command::new(&runner)
        .args([
            "--seed",
            "77125",
            "--train-graphs",
            "8",
            "--validation-graphs",
            "4",
            "--test-graphs",
            "4",
            "--epochs",
            "100",
            "--learning-rate",
            "0.001",
            "--prepare-only",
        ])
        .env_clear()
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert!(preparation.status.success());
    let preparation_path = home.path().join("critic-recovery-preparation.json");
    write_private(&preparation_path, &preparation.stdout);
    require_success(run(
        home.path(),
        &[
            "training-job",
            "register-runner",
            "jev_lab.noesis_graph_critic",
            "0.1.1",
            runner.to_str().unwrap(),
            "--approve",
        ],
    ));
    let created = require_success(run(
        home.path(),
        &[
            "training-job",
            "create-prepared",
            preparation_path.to_str().unwrap(),
            "--capability",
            "path.critic",
            "--source",
            "authored-fixture",
            "--license",
            "CC0",
            "--max-wall-seconds",
            "3600",
        ],
    ));
    let id = created["id"].as_str().unwrap().to_owned();
    let revision = created["revision"].as_u64().unwrap();
    let checkpoint_path = home
        .path()
        .join("training-runs")
        .join(&id)
        .join("training-state.ckpt");
    let mut first = InterruptedCli::spawn(home.path(), &id, revision);
    let runner_pid = first.runner_pid();
    let checkpoint_step = wait_for(
        "first valid graph Critic optimizer checkpoint",
        Duration::from_secs(60),
        || {
            let bytes = cogfabric::security::read_regular_bytes(
                &checkpoint_path,
                cogfabric::store::training_jobs::MAX_CHECKPOINT_BYTES,
            )
            .ok()?;
            let checkpoint =
                cogfabric_jev_model::training_checkpoint::decode_noesis_training_checkpoint(&bytes)
                    .ok()?;
            (checkpoint.metadata.completed_updates >= 8)
                .then_some(checkpoint.metadata.completed_updates)
        },
    );
    assert_eq!(checkpoint_step, 8);

    assert_eq!(
        unsafe { libc::kill(first.child.id() as i32, libc::SIGKILL) },
        0
    );
    assert!(!first.child.wait().unwrap().success());
    assert_eq!(unsafe { libc::kill(runner_pid, 0) }, 0);
    assert!(!run(
        home.path(),
        &[
            "training-job",
            "execute",
            &id,
            &revision.to_string(),
            "--approve",
        ],
    )
    .status
    .success());
    first.kill_runner_group();

    wait_for(
        "orphan graph Critic runner exit",
        Duration::from_secs(30),
        || match fs::read_to_string(format!("/proc/{runner_pid}/stat")) {
            Ok(status) => status
                .split_whitespace()
                .nth(2)
                .is_some_and(|state| state == "Z")
                .then_some(()),
            Err(_) => Some(()),
        },
    );
    let orphan_checkpoint = cogfabric::security::read_regular_bytes(
        &checkpoint_path,
        cogfabric::store::training_jobs::MAX_CHECKPOINT_BYTES,
    )
    .unwrap();
    let orphan_metadata =
        cogfabric_jev_model::training_checkpoint::decode_noesis_training_checkpoint(
            &orphan_checkpoint,
        )
        .unwrap();
    assert!(orphan_metadata.metadata.completed_updates >= checkpoint_step);
    let interrupted = require_success(run(home.path(), &["training-job", "show", &id]));
    let mut resumed =
        InterruptedCli::spawn(home.path(), &id, interrupted["revision"].as_u64().unwrap());
    let run_directory = home.path().join("training-runs").join(&id);
    let retained_resume = wait_for(
        "exact adopted graph Critic checkpoint",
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
    assert!(resumed.child.wait().unwrap().success());
    let resumed = require_success(run(home.path(), &["training-job", "show", &id]));
    assert_eq!(resumed["state"], "completed");
    let result: Value = serde_json::from_str(resumed["result_json"].as_str().unwrap()).unwrap();
    assert_eq!(
        result["evaluator_id"],
        "noesis_graph_critic.same_runner_critic.v1"
    );
    assert_eq!(result["held_out_examples"], 16);
    assert_eq!(result["metric_name"], "same_runner_accuracy");
}
