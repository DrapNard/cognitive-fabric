#![cfg(target_os = "linux")]

use cogfabric::{config::Config, store::Store};
use serde_json::Value;
use std::{
    fs,
    os::unix::fs::DirBuilderExt,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};
use uuid::Uuid;

struct TemporaryHome(PathBuf);

impl TemporaryHome {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!("graph-explorer-worker-{}", Uuid::new_v4()));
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

fn success(output: std::process::Output, args: &[&str]) -> Value {
    assert!(
        output.status.success(),
        "command {args:?} failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

fn explorer_runner(repository: &Path) -> PathBuf {
    let manifest = repository.join("research/jev-lab/Cargo.toml");
    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let build = Command::new(&cargo)
        .args(["build", "--manifest-path"])
        .arg(&manifest)
        .args(["--bin", "noesis_graph_path"])
        .current_dir(repository)
        .output()
        .unwrap();
    assert!(
        build.status.success(),
        "Explorer runner build failed:\n{}\n{}",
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
    PathBuf::from(metadata["target_directory"].as_str().unwrap()).join("debug/noesis_graph_path")
}

#[test]
fn approved_graph_explorer_job_runs_and_registers_inactive_candidate() {
    let home = TemporaryHome::new();
    Config {
        home: home.path().to_path_buf(),
        ..Config::default()
    }
    .save()
    .unwrap();

    let repository = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let runner = explorer_runner(&repository);
    let preparation = Command::new(&runner)
        .args([
            "--role",
            "explorer",
            "--seed",
            "4151",
            "--train-graphs",
            "16",
            "--validation-graphs",
            "8",
            "--test-graphs",
            "8",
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
        "Explorer preparation failed: {}",
        String::from_utf8_lossy(&preparation.stderr)
    );
    let preparation_path = home.path().join("explorer-preparation.json");
    fs::write(&preparation_path, &preparation.stdout).unwrap();

    let registered_runner = success(
        run_cli(
            home.path(),
            &[
                "training-job",
                "register-runner",
                "jev_lab.noesis_graph_explorer",
                "0.1.0",
                runner.to_str().unwrap(),
                "--approve",
            ],
        ),
        &["training-job", "register-runner"],
    );
    assert_eq!(
        registered_runner["trainer_id"],
        "jev_lab.noesis_graph_explorer"
    );

    let store = Store::open(&home.path().join("fabric.sqlite3")).unwrap();
    let gap_task = store
        .create_task("Find a graph path Explorer", "standard")
        .unwrap();
    store
        .event(
            &gap_task,
            "capability_gap",
            "praxis",
            serde_json::json!({
                "format_version":1,
                "missing":["path.explore"],
                "task_schema_id":cogfabric_jev_model::graph_path_schema::GRAPH_PATH_EXPLORER_SCHEMA_ID
            }),
        )
        .unwrap();
    drop(store);

    let proposed = success(
        run_cli(
            home.path(),
            &[
                "training-job",
                "create-requirement-from-gap",
                &gap_task,
                preparation_path.to_str().unwrap(),
                "--capability",
                "path.explore",
                "--source",
                "project-generated",
                "--license",
                "CC0",
            ],
        ),
        &["training-job", "create-requirement-from-gap"],
    );
    let requirement = success(
        run_cli(
            home.path(),
            &[
                "training-job",
                "create-requirement-from-gap",
                &gap_task,
                preparation_path.to_str().unwrap(),
                "--capability",
                "path.explore",
                "--source",
                "project-generated",
                "--license",
                "CC0",
                "--approve",
                "--expected-gap-event-id",
                &proposed["gap_event_id"].as_i64().unwrap().to_string(),
                "--expected-gap-checksum",
                proposed["gap_checksum"].as_str().unwrap(),
                "--expected-prepared-report-sha256",
                proposed["prepared_report_sha256"].as_str().unwrap(),
            ],
        ),
        &["training-job", "create-requirement-from-gap", "--approve"],
    );
    assert_eq!(requirement["spec"]["role"], "explorer");
    let job = success(
        run_cli(
            home.path(),
            &[
                "training-job",
                "create-from-gap",
                requirement["id"].as_str().unwrap(),
            ],
        ),
        &["training-job", "create-from-gap"],
    );
    let job_id = job["id"].as_str().unwrap();
    let store = Store::open(&home.path().join("fabric.sqlite3")).unwrap();
    let demand_directory = store.training_demand_directory().unwrap();
    drop(
        cogfabric_jev_model::training_control::InferenceDemandLease::acquire(&demand_directory)
            .unwrap(),
    );

    let worker = success(
        run_cli(
            home.path(),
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
        &["training-job", "work", "--approve"],
    );
    assert_eq!(worker["attempted"], 1);
    assert_eq!(worker["completed"], 1);
    assert_eq!(worker["completed_job_ids"][0], job_id);
    assert_eq!(
        worker["registered_candidate_ids"].as_array().unwrap().len(),
        1
    );

    let completed = success(
        run_cli(home.path(), &["training-job", "show", job_id]),
        &["training-job", "show"],
    );
    assert_eq!(completed["state"], "completed");
    let candidate = success(
        run_cli(home.path(), &["native-candidate", "register", job_id]),
        &["native-candidate", "register"],
    );
    assert_eq!(candidate["state"], "inactive");
    assert_eq!(candidate["id"], worker["registered_candidate_ids"][0]);
    assert_eq!(candidate["role"], "explorer");
}
