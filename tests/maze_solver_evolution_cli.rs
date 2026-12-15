#![cfg(target_os = "linux")]

use cogfabric::{config::Config, engine::Engine, store::Store};
use cogfabric_jev_model::modular_noesis::NoesisMechanism;
use serde_json::Value;
use std::{
    collections::BTreeMap,
    fs,
    os::unix::fs::DirBuilderExt,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::Arc,
};
use uuid::Uuid;

struct TemporaryHome(PathBuf);

impl TemporaryHome {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!("maze-solver-evolution-{}", Uuid::new_v4()));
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
        .args(["--bin", "noesis_roles"])
        .current_dir(repository)
        .output()
        .unwrap();
    assert!(
        build.status.success(),
        "Noesis runner build failed:\n{}\n{}",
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
    PathBuf::from(metadata["target_directory"].as_str().unwrap()).join("debug/noesis_roles")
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
        "command failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

fn run_runner(runner: &Path, args: &[&str]) -> std::process::Output {
    Command::new(runner)
        .args(args)
        .env_clear()
        .stdin(Stdio::null())
        .output()
        .unwrap()
}

fn require_runner_success(output: std::process::Output) {
    assert!(
        output.status.success(),
        "runner failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[tokio::test]
async fn maze_solver_trains_from_exact_gap_and_executes_with_selected_pins() {
    let home = TemporaryHome::new();
    Config {
        home: home.path().to_path_buf(),
        interpret_goals: false,
        max_calls: 32,
        max_cycles: 16,
        ..Config::default()
    }
    .save()
    .unwrap();

    let repository = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let runner = build_runner(&repository);
    let store = Store::open(&home.path().join("fabric.sqlite3")).unwrap();
    let gap_task = store
        .create_task("Find a Maze4x4 Solver for this capability gap", "standard")
        .unwrap();
    store
        .event(
            &gap_task,
            "capability_gap",
            "praxis",
            serde_json::json!({"missing":["maze.solve"]}),
        )
        .unwrap();
    drop(store);

    require_runner_success(run_runner(&runner, &["--describe"]));
    let report_path = home.path().join("maze-solver-preparation.json");
    require_runner_success(run_runner(
        &runner,
        &[
            "--role",
            "solver",
            "--prepare-only",
            "--seeds",
            "24680",
            "--train-instances",
            "8",
            "--validation-instances",
            "4",
            "--test-instances",
            "4",
            "--epochs",
            "1",
            "--learning-rate",
            "0.001",
            "--report",
            report_path.to_str().unwrap(),
        ],
    ));

    let requirement = require_success(run(
        home.path(),
        &[
            "training-job",
            "create-requirement-from-gap",
            &gap_task,
            report_path.to_str().unwrap(),
            "--capability",
            "maze.solve",
            "--source",
            "project-generated",
            "--license",
            "CC0",
        ],
    ));
    assert_eq!(
        requirement["spec"]["trainer_config"]["kind"],
        "noesis_roles"
    );
    assert_eq!(requirement["spec"]["max_updates"], 8);

    require_success(run(
        home.path(),
        &[
            "training-job",
            "register-runner",
            "jev_lab.noesis_roles",
            "0.1.6",
            runner.to_str().unwrap(),
            "--approve",
        ],
    ));
    let job_id = requirement["id"].as_str().unwrap();
    let job = require_success(run(
        home.path(),
        &["training-job", "create-from-gap", job_id],
    ));
    let job_id = job["id"].as_str().unwrap();
    let revision = job["revision"].as_u64().unwrap().to_string();
    let completed = require_success(run(
        home.path(),
        &["training-job", "execute", job_id, &revision, "--approve"],
    ));
    assert_eq!(completed["state"], "completed");
    let training_result: Value =
        serde_json::from_str(completed["result_json"].as_str().unwrap()).unwrap();
    assert_eq!(
        training_result["evaluator_id"],
        "noesis_roles.same_runner_test_split.v1"
    );
    assert_eq!(training_result["held_out_examples"], 4);

    let candidate = require_success(run(home.path(), &["native-candidate", "register", job_id]));
    assert_eq!(candidate["state"], "inactive");
    let selection = require_success(run(
        home.path(),
        &[
            "native-candidate",
            "select-from-gap",
            &gap_task,
            "maze.solve",
            candidate["id"].as_str().unwrap(),
            "--expected-current-revision",
            "0",
            "--approve",
        ],
    ));
    assert_eq!(selection["verified"], false);
    assert_eq!(selection["permissions_granted"], false);

    let store = Arc::new(Store::open(&home.path().join("fabric.sqlite3")).unwrap());
    let pin = store
        .native_candidate_selection_current("maze.solve", "solver")
        .unwrap()
        .unwrap();
    assert_eq!(pin.id, selection["selection"]["id"]);
    let artifact_root = home.path().join("training-artifacts");
    let (native_candidate, artifact) = store
        .native_candidate_bundle(candidate["id"].as_str().unwrap(), &artifact_root)
        .unwrap();
    let candidates = BTreeMap::from([(
        NoesisMechanism::Solver,
        (native_candidate, artifact, Some(pin.clone())),
    )]);
    let engine = Engine::new(
        Config {
            interpret_goals: false,
            max_calls: 32,
            max_cycles: 16,
            ..Config::default()
        },
        store.clone(),
    )
    .with_registered_modular_noesis_candidates_with_selections(candidates, true)
    .unwrap();
    let outcome = engine
        .run(r#"maze4x4:{"walls":[],"start":0,"goal":1}"#, "deep")
        .await
        .unwrap();
    assert!(outcome.calls <= 32);
    assert!(outcome.cycles <= 16);
    let trace = store.task(&outcome.task_id).unwrap();
    let events = trace["events"].as_array().unwrap();
    let task_pin = events
        .iter()
        .find(|event| event["kind"] == "native_solver_task_pin")
        .expect("Engine must run the selected Maze4x4 Solver");
    assert_eq!(task_pin["payload"]["native_candidate_id"], candidate["id"]);
    assert_eq!(task_pin["payload"]["native_selection_id"], pin.id);
    let verification = events
        .iter()
        .find(|event| event["kind"] == "verification")
        .expect("Maze4x4 completion must be independently checked");
    assert_eq!(verification["payload"]["checker"], "maze4x4/v1");
    assert_eq!(
        verification["payload"]["verified"].as_bool().unwrap(),
        outcome.status == "completed"
    );
}
