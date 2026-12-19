#![cfg(target_os = "linux")]

use cogfabric::{
    config::Config,
    store::{
        joint_developer_datasets::JointDeveloperEpisodeSplits,
        training_jobs::{joint_developer_parameter_count, TrainingJobConfig, TrainingJobSpec},
        Store,
    },
    training_supervisor::TrainingRunLease,
};
use cogfabric_jev_model::{
    joint_developer::JointDeveloperDimensions, training_control::InferenceDemandLease,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    os::unix::fs::{DirBuilderExt, PermissionsExt},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    thread,
    time::{Duration, Instant},
};
use uuid::Uuid;

struct TemporaryHome(PathBuf);

impl TemporaryHome {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!("joint-developer-worker-{}", Uuid::new_v4()));
        fs::DirBuilder::new().mode(0o700).create(&path).unwrap();
        Self(path)
    }
}

impl Drop for TemporaryHome {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn run_cli(home: &Path, args: &[&str]) -> std::process::Output {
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

fn require_success(output: std::process::Output, args: &[&str]) -> Value {
    assert!(
        output.status.success(),
        "command {args:?} failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    if !output.stderr.is_empty() {
        eprintln!(
            "command {args:?} diagnostics: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
    serde_json::from_slice(&output.stdout).unwrap()
}

fn developer_trainer(repository: &Path) -> PathBuf {
    let manifest = repository.join("research/jev-lab/Cargo.toml");
    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let build = Command::new(&cargo)
        .args(["build", "--manifest-path"])
        .arg(&manifest)
        .args(["--bin", "developer_agent_train"])
        .current_dir(repository)
        .output()
        .unwrap();
    assert!(
        build.status.success(),
        "developer trainer build failed:\n{}\n{}",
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
    PathBuf::from(metadata["target_directory"].as_str().unwrap())
        .join("debug/developer_agent_train")
}

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn episode(repository_id: &str) -> Value {
    let source = "fn main() { println!(\"hello\"); }";
    let call_id = format!("call-{}", repository_id);
    json!({
        "episode_id": format!("episode-{repository_id}"),
        "repository": {
            "repository_id": repository_id,
            "url": format!("https://example.test/{repository_id}"),
            "commit": "0123456789abcdef",
            "license": "CC0",
            "source_sha256": sha256(source.as_bytes()),
            "dataset_id": "worker-e2e-v1"
        },
        "objective": "Add a greeting and verify the code",
        "source_context": [{
            "path": "src/main.rs",
            "language": "rust",
            "content": source,
            "sha256": sha256(source.as_bytes())
        }],
        "steps": [
            {
                "step_id": "step-1",
                "input_text": "Inspect the entry point",
                "agent_request_messages": [],
                "tool_results": [],
                "target_text": null,
                "target_code": null,
                "target_patch": null,
                "target_tool_call": {"call_id":call_id,"name":"read_file","arguments":{"path":"src/main.rs"}},
                "target_tool_calls": [],
                "praxis_action": null,
                "noesis_candidate_features": null,
                "noesis_candidate_label": null,
                "noesis_control_label": null,
                "verification_succeeded": null
            },
            {
                "step_id": "step-2",
                "input_text": "Continue after tool feedback",
                "agent_request_messages": [],
                "tool_results": [{"call_id":call_id,"content":{"text":source},"is_error":false,"provenance":"client_reported_tool_result"}],
                "target_text": null,
                "target_code": "fn main() { println!(\"hello from CGF\"); }",
                "target_patch": null,
                "target_tool_call": null,
                "target_tool_calls": [],
                "praxis_action": null,
                "noesis_candidate_features": null,
                "noesis_candidate_label": null,
                "noesis_control_label": null,
                "verification_succeeded": true
            }
        ],
        "verification_outcomes": [],
        "compiled_verification": {
            "final_step_id":"step-2",
            "final_target_kind":"code",
            "checker":"fixture-hash-attestation",
            "criterion":"complete_source",
            "result_sha256":sha256(b"fn main() { println!(\"hello from CGF\"); }"),
            "verification_event_sha256":sha256(b"verification-event")
        },
        "outcome":"success"
    })
}

fn dataset(repository_id: &str) -> Vec<u8> {
    serde_json::to_vec(&json!({"schema_version":3,"episodes":[episode(repository_id)]})).unwrap()
}

fn runner_child_pid(supervisor: u32) -> Option<i32> {
    let path = format!("/proc/{supervisor}/task/{supervisor}/children");
    let children = fs::read_to_string(path).ok()?;
    children.split_whitespace().find_map(|value| {
        let pid = value.parse::<i32>().ok()?;
        let command = fs::read(format!("/proc/{pid}/cmdline")).ok()?;
        let command = String::from_utf8_lossy(&command);
        command.contains("--train").then_some(pid)
    })
}

fn wait_for_checkpoint(home: &Path, job_id: &str, mut worker: Child) -> (u32, i32, Child) {
    let store = Store::open(&home.join("fabric.sqlite3")).unwrap();
    let deadline = Instant::now() + Duration::from_secs(120);
    loop {
        if let Some(status) = worker.try_wait().unwrap() {
            let job = store.training_job(job_id).unwrap();
            let output = worker.wait_with_output().unwrap();
            panic!(
                "training worker exited before checkpointing: {status}; stdout={}; stderr={}; job={job:?}; events={:?}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr),
                store.training_job_events(job_id).unwrap()
            );
        }
        let job = store.training_job(job_id).unwrap();
        if let (Some(step), Some(pid)) = (job.checkpoint_step, runner_child_pid(worker.id())) {
            return (step, pid, worker);
        }
        assert!(
            Instant::now() < deadline,
            "trainer failed to publish a checkpoint"
        );
        thread::sleep(Duration::from_millis(50));
    }
}

#[test]
fn durable_joint_worker_recovers_real_trainer_checkpoint_and_registers_inactive_candidate() {
    let home = TemporaryHome::new();
    Config {
        home: home.0.clone(),
        ..Config::default()
    }
    .save()
    .unwrap();
    let repository = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let runner = developer_trainer(&repository);
    let runner_json = runner.to_str().unwrap().to_string();
    let registered = require_success(
        run_cli(
            &home.0,
            &[
                "training-job",
                "register-runner",
                "jev_lab.developer_agent_train",
                "0.4.0",
                &runner_json,
                "--approve",
            ],
        ),
        &["training-job", "register-runner"],
    );
    assert_eq!(registered["trainer_id"], "jev_lab.developer_agent_train");

    let dimensions = JointDeveloperDimensions {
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
    let train = dataset("repository-train");
    let validation = dataset("repository-validation");
    let test = dataset("repository-test");
    let manifest = serde_json::to_vec(&json!({
        "format_version":1,
        "seed":7,
        "train_sha256":sha256(&train),
        "validation_sha256":sha256(&validation),
        "test_sha256":sha256(&test),
        "episode_counts":{"train":1,"validation":1,"test":1},
        "repository_counts":{"train":1,"validation":1,"test":1},
        "repository_assignments":{
            "repository-train":"train",
            "repository-validation":"validation",
            "repository-test":"test"
        }
    }))
    .unwrap();
    let spec = TrainingJobSpec {
        format_version: 2,
        capability: "developer.agent".into(),
        role: "expert".into(),
        architecture_id: cogfabric_jev_model::joint_developer::ARCHITECTURE_ID.into(),
        architecture_revision: cogfabric_jev_model::joint_developer::ARCHITECTURE_REVISION.into(),
        trainer_id: "jev_lab.developer_agent_train".into(),
        trainer_revision: "0.4.0".into(),
        trainer_config: Some(TrainingJobConfig::JointDeveloperEpisodes {
            train_episodes: 1,
            validation_episodes: 1,
            test_episodes: 1,
            learning_rate_micros: 300,
            max_episode_context_bytes: 16 * 1024,
            max_episode_target_bytes: 1024,
            gradient_accumulation: 1,
            micro_batch_size: 1,
            dimensions: dimensions.clone(),
            execution: Default::default(),
            parent_candidates: Vec::new(),
            pretraining_parent: None,
        }),
        dataset_sha256: sha256(&manifest),
        train_split_sha256: sha256(&train),
        validation_split_sha256: sha256(&validation),
        test_split_sha256: sha256(&test),
        source: "authored-fixture".into(),
        license: "CC0".into(),
        seed: 7,
        max_epochs: 1,
        max_updates: 2,
        max_trainable_parameters: joint_developer_parameter_count(&dimensions).unwrap() as u32,
        max_wall_seconds: 300,
        max_cuda_vram_bytes: 0,
    };
    spec.validate().unwrap();

    let store = Store::open(&home.0.join("fabric.sqlite3")).unwrap();
    let task = store
        .create_task("Train a native developer expert", "standard")
        .unwrap();
    store
        .event(
            &task,
            "capability_gap",
            "praxis",
            json!({
                "format_version":1,
                "missing":["developer.agent"],
                "task_schema_id":cogfabric_jev_model::joint_developer::INPUT_SCHEMA_ID
            }),
        )
        .unwrap();
    let gap = cogfabric::gaps::prepare(&store, &task, "developer.agent").unwrap();
    let requirement = store
        .create_expert_requirement_from_gap_exact(&task, spec, gap.gap_event_id, &gap.gap_checksum)
        .unwrap();
    let job = store
        .create_training_job_from_expert_requirement(&requirement.id)
        .unwrap();
    store
        .attach_joint_developer_episode_splits(
            &job.id,
            job.revision,
            JointDeveloperEpisodeSplits {
                train,
                validation,
                test,
                manifest,
            },
        )
        .unwrap();
    let demand_directory = store.training_demand_directory().unwrap();
    fs::create_dir_all(&demand_directory).unwrap();
    fs::set_permissions(&demand_directory, fs::Permissions::from_mode(0o700)).unwrap();
    drop(store);

    let inference_demand = InferenceDemandLease::acquire(&demand_directory).unwrap();
    let first_worker = Command::new(env!("CARGO_BIN_EXE_cogfabric"))
        .arg("--home")
        .arg(&home.0)
        .arg("--json")
        .args([
            "training-job",
            "work",
            "--approve",
            "--once",
            "--max-jobs",
            "1",
            "--poll-interval-ms",
            "250",
        ])
        .env_clear()
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let (checkpoint_step, runner_pid, mut first_worker) =
        wait_for_checkpoint(&home.0, &job.id, first_worker);
    assert_eq!(checkpoint_step, 1);
    // The durable runner must stop after publishing the recoverable update
    // boundary while inference owns the demand lease. Verify it does not
    // continue to the second optimizer update before simulating the crash.
    thread::sleep(Duration::from_millis(300));
    let paused = Store::open(&home.0.join("fabric.sqlite3"))
        .unwrap()
        .training_job(&job.id)
        .unwrap();
    assert_eq!(paused.checkpoint_step, Some(1));
    assert!(first_worker.try_wait().unwrap().is_none());

    // Leave the worker orphaned while its real trainer is paused after a full
    // update checkpoint, then terminate only the runner process group. The
    // next worker invocation must adopt the Store snapshot and resume Adam.
    assert_eq!(
        unsafe { libc::kill(first_worker.id() as i32, libc::SIGKILL) },
        0
    );
    let _ = first_worker.wait();
    assert_eq!(unsafe { libc::kill(-runner_pid, libc::SIGKILL) }, 0);
    drop(inference_demand);
    let lock_path = home
        .0
        .join("training-runs")
        .join(&job.id)
        .join("runner.lock");
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        if TrainingRunLease::acquire(&lock_path, false).is_ok() {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "orphan runner did not release its run lease"
        );
        thread::sleep(Duration::from_millis(25));
    }

    let resumed = require_success(
        run_cli(
            &home.0,
            &[
                "training-job",
                "work",
                "--approve",
                "--once",
                "--max-jobs",
                "1",
                "--poll-interval-ms",
                "250",
            ],
        ),
        &["training-job", "work", "--resume"],
    );
    assert_eq!(
        resumed["completed"],
        1,
        "resumed worker did not complete the tiny job: response={resumed}, job={:?}, events={:?}",
        Store::open(&home.0.join("fabric.sqlite3"))
            .unwrap()
            .training_job(&job.id)
            .unwrap(),
        Store::open(&home.0.join("fabric.sqlite3"))
            .unwrap()
            .training_job_events(&job.id)
            .unwrap()
    );
    let completed = Store::open(&home.0.join("fabric.sqlite3"))
        .unwrap()
        .training_job(&job.id)
        .unwrap();
    assert_eq!(format!("{:?}", completed.state), "Completed");
    let store = Store::open(&home.0.join("fabric.sqlite3")).unwrap();
    let candidates = store.native_model_candidates().unwrap();
    let candidate = candidates
        .iter()
        .find(|value| value.job_id == job.id)
        .unwrap();
    assert_eq!(candidate.capability, "developer.agent");
    assert_eq!(candidate.role, "expert");
    assert_eq!(candidate.state, "inactive");
    let evaluation = store
        .read_training_job_blob(&completed, "evaluation", &home.0.join("training-artifacts"))
        .unwrap();
    let evaluation: Value = serde_json::from_slice(&evaluation).unwrap();
    assert_eq!(evaluation["optimizer_updates"], 2);
    assert_eq!(evaluation["evaluator_independent"], false);
    assert_eq!(evaluation["learned_competence_claimed"], false);
}
