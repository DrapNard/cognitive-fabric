#![cfg(target_os = "linux")]

use cogfabric::{config::Config, engine::Engine, store::Store};
use cogfabric_jev_model::modular_noesis::{
    encode_artifact_bundle, ModularNoesisManifest, ModularNoesisModel, NoesisMechanism,
};
use serde_json::Value;
use std::{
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
        let path =
            std::env::temp_dir().join(format!("graph-verifier-lifecycle-{}", Uuid::new_v4()));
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

fn success(output: std::process::Output) -> Value {
    assert!(
        output.status.success(),
        "command failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

fn verifier_runner(repository: &Path) -> PathBuf {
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
        "Verifier runner build failed:\n{}\n{}",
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

fn verifier_evaluator(repository: &Path) -> PathBuf {
    let manifest = repository.join("research/jev-lab/Cargo.toml");
    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let build = Command::new(&cargo)
        .args(["build", "--manifest-path"])
        .arg(&manifest)
        .args(["--bin", "noesis_graph_verifier_evaluator"])
        .current_dir(repository)
        .output()
        .unwrap();
    assert!(
        build.status.success(),
        "Verifier evaluator build failed:\n{}\n{}",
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
        .join("debug/noesis_graph_verifier_evaluator")
}

fn run_runner(runner: &Path, args: &[&str]) -> std::process::Output {
    Command::new(runner)
        .args(args)
        .env_clear()
        .stdin(Stdio::null())
        .output()
        .unwrap()
}

fn graph_solver_fixture() -> (
    cogfabric::store::native_candidates::NativeModelCandidate,
    Vec<u8>,
) {
    let device = cogfabric_jev_model::cpu_device();
    let model = ModularNoesisModel::new(
        NoesisMechanism::Solver,
        cogfabric_jev_model::graph_path_schema::GRAPH_PATH_OBSERVATION_WIDTH,
        cogfabric_jev_model::graph_path_schema::GRAPH_PATH_CANDIDATE_WIDTH,
        cogfabric_jev_model::graph_path_schema::GRAPH_PATH_HIDDEN_WIDTH,
        cogfabric_jev_model::graph_path_schema::GRAPH_PATH_MESSAGE_WIDTH,
        cogfabric_jev_model::graph_path_schema::GRAPH_PATH_OUTPUT_WIDTH,
        &device,
    )
    .unwrap();
    let checkpoint = cogfabric_jev_model::checkpoint_bytes(&model).unwrap();
    let mut manifest = ModularNoesisManifest::for_model(
        "graph-verifier-e2e-solver-fixture",
        NoesisMechanism::Solver,
        &model,
        1,
        &checkpoint,
    );
    manifest.task_schema_id =
        Some(cogfabric_jev_model::graph_path_schema::GRAPH_PATH_SCHEMA_ID.into());
    let bundle = encode_artifact_bundle(&manifest.to_json_bytes().unwrap(), &checkpoint).unwrap();
    let candidate = cogfabric::store::native_candidates::NativeModelCandidate {
        id: Uuid::new_v4().to_string(),
        capability: "path.solve".into(),
        role: "solver".into(),
        version: 1,
        job_id: Uuid::new_v4().to_string(),
        spec_sha256: "a".repeat(64),
        trainer_sha256: "b".repeat(64),
        architecture_id: cogfabric_jev_model::modular_noesis::MODULAR_NOESIS_ARCHITECTURE_ID.into(),
        architecture_revision: "2".into(),
        artifact_sha256: cogfabric::store::sha256(&bundle),
        artifact_bytes: bundle.len() as u64,
        evaluation_sha256: "c".repeat(64),
        state: "inactive".into(),
        created: 1.0,
    };
    (candidate, bundle)
}

#[tokio::test]
async fn graph_verifier_trains_registers_selects_and_runs_as_advice() {
    let home = TemporaryHome::new();
    Config {
        home: home.path().to_path_buf(),
        interpret_goals: false,
        max_calls: 8,
        max_cycles: 8,
        ..Config::default()
    }
    .save()
    .unwrap();

    let repository = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let runner = verifier_runner(&repository);
    let gap_store = Store::open(&home.path().join("fabric.sqlite3")).unwrap();
    let gap_task = gap_store
        .create_task("Find a graph route Verifier", "standard")
        .unwrap();
    gap_store
        .event(
            &gap_task,
            "capability_gap",
            "praxis",
            serde_json::json!({
                "format_version":1,
                "missing":["path.assess"],
                "task_schema_id":cogfabric_jev_model::graph_path_schema::GRAPH_PATH_VERIFIER_SCHEMA_ID
            }),
        )
        .unwrap();
    drop(gap_store);

    let prepared = run_runner(
        &runner,
        &[
            "--role",
            "verifier",
            "--seed",
            "24680",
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
        ],
    );
    assert!(
        prepared.status.success(),
        "preparation failed: {}",
        String::from_utf8_lossy(&prepared.stderr)
    );
    let preparation_path = home.path().join("verifier-preparation.json");
    fs::write(&preparation_path, &prepared.stdout).unwrap();
    success(run_cli(
        home.path(),
        &[
            "training-job",
            "register-runner",
            "jev_lab.noesis_graph_verifier",
            "0.1.0",
            runner.to_str().unwrap(),
            "--approve",
        ],
    ));
    let requirement = success(run_cli(
        home.path(),
        &[
            "training-job",
            "create-requirement-from-gap",
            &gap_task,
            preparation_path.to_str().unwrap(),
            "--capability",
            "path.assess",
            "--source",
            "project-generated",
            "--license",
            "CC0",
        ],
    ));
    assert_eq!(requirement["spec"]["role"], "verifier");
    assert_eq!(requirement["spec"]["max_updates"], 8);
    let job = success(run_cli(
        home.path(),
        &[
            "training-job",
            "create-from-gap",
            requirement["id"].as_str().unwrap(),
        ],
    ));
    let job_id = job["id"].as_str().unwrap();
    let revision = job["revision"].as_u64().unwrap().to_string();
    let completed = success(run_cli(
        home.path(),
        &["training-job", "execute", job_id, &revision, "--approve"],
    ));
    assert_eq!(completed["state"], "completed");
    let result: Value = serde_json::from_str(completed["result_json"].as_str().unwrap()).unwrap();
    assert_eq!(
        result["evaluator_id"],
        "noesis_graph_verifier.same_runner_route_assessment.v1"
    );
    assert_eq!(result["held_out_examples"], 16);
    assert_eq!(result["metric_name"], "same_runner_verifier_accuracy");

    let candidate = success(run_cli(
        home.path(),
        &["native-candidate", "register", job_id],
    ));
    assert_eq!(candidate["state"], "inactive");
    let evaluator = verifier_evaluator(&repository);
    let snapshot_path = home.path().join("verifier-held-out-snapshot.json");
    let snapshot = run_runner(
        &evaluator,
        &[
            "create-snapshot",
            "--seed",
            "71235",
            "--cases",
            "30",
            "--output",
            snapshot_path.to_str().unwrap(),
        ],
    );
    assert!(
        snapshot.status.success(),
        "snapshot generation failed: {}",
        String::from_utf8_lossy(&snapshot.stderr)
    );
    let independent_evaluation = success(run_cli(
        home.path(),
        &[
            "native-candidate",
            "run-verifier-evaluation",
            candidate["id"].as_str().unwrap(),
            snapshot_path.to_str().unwrap(),
            "--evaluator-binary",
            evaluator.to_str().unwrap(),
            "--approve",
        ],
    ));
    assert_eq!(
        independent_evaluation["evaluator_id"],
        "jev_lab.noesis_graph_verifier_evaluator"
    );
    assert_eq!(
        independent_evaluation["metric_name"],
        "verifier_route_assessment_accuracy"
    );
    assert_eq!(independent_evaluation["cases"], 30);
    assert_eq!(independent_evaluation["independent_evaluation"], false);
    assert!(independent_evaluation["execution_receipt"].is_object());
    let selected = success(run_cli(
        home.path(),
        &[
            "native-candidate",
            "select-from-gap",
            &gap_task,
            "path.assess",
            candidate["id"].as_str().unwrap(),
            "--expected-current-revision",
            "0",
            "--approve",
        ],
    ));
    assert_eq!(selected["permissions_granted"], false);
    assert_eq!(selected["verified"], false);

    let store = Arc::new(Store::open(&home.path().join("fabric.sqlite3")).unwrap());
    let pin = store
        .native_candidate_selection_current("path.assess", "verifier")
        .unwrap()
        .unwrap();
    let (selected_candidate, selected_bundle) = store
        .native_candidate_bundle(&pin.candidate_id, &home.path().join("training-artifacts"))
        .unwrap();
    let (solver_candidate, solver_bundle) = graph_solver_fixture();
    let engine = Engine::new(
        Config {
            home: home.path().to_path_buf(),
            interpret_goals: false,
            max_calls: 8,
            max_cycles: 8,
            ..Config::default()
        },
        store.clone(),
    )
    .with_registered_modular_noesis_candidates_with_selections(
        [
            (
                NoesisMechanism::Solver,
                (solver_candidate, solver_bundle, None),
            ),
            (
                NoesisMechanism::Verifier,
                (selected_candidate, selected_bundle, Some(pin)),
            ),
        ]
        .into(),
        true,
    )
    .unwrap();
    let outcome = engine
        .run(
            r#"path:{"nodes":["s","g"],"edges":[["s","g"]],"start":"s","goal":"g"}"#,
            "research",
        )
        .await
        .unwrap();
    let events = store.task(&outcome.task_id).unwrap()["events"]
        .as_array()
        .unwrap()
        .clone();
    assert!(events.iter().any(|event| {
        event["kind"] == "native_graph_path_verifier_advice"
            && event["payload"]["candidate_id"] == candidate["id"]
            && event["payload"]["trusted"] == false
            && event["payload"]["changes_route"] == false
    }));
    assert!(events.iter().any(|event| {
        event["kind"] == "verification" && event["payload"]["checker"] == "compiled_criterion/v1"
    }));
    assert!(outcome.calls <= 8 && outcome.cycles <= 8);
}
