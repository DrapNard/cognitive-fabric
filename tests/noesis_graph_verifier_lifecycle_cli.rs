#![cfg(target_os = "linux")]

use cogfabric::{
    config::Config,
    engine::Engine,
    resource_scheduler::{Allocation, Configuration, Settings},
    store::Store,
};
use cogfabric_jev_model::modular_noesis::{
    encode_artifact_bundle, ModularNoesisInput, ModularNoesisManifest, ModularNoesisModel,
    NoesisMechanism, StructuredValue, TypedHypothesis,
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
    let output = Command::new(env!("CARGO_BIN_EXE_cogfabric"))
        .arg("--home")
        .arg(home)
        .arg("--json")
        .args(args)
        .env_clear()
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "CLI command {args:?} failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    output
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
    let proposal = success(run_cli(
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
            "--approve",
            "--expected-gap-event-id",
            &proposal["gap_event_id"].as_i64().unwrap().to_string(),
            "--expected-gap-checksum",
            proposal["gap_checksum"].as_str().unwrap(),
            "--expected-prepared-report-sha256",
            proposal["prepared_report_sha256"].as_str().unwrap(),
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
    let store = Arc::new(Store::open(&home.path().join("fabric.sqlite3")).unwrap());
    let demand_directory = store.training_demand_directory().unwrap();
    let inference_demand =
        cogfabric_jev_model::training_control::InferenceDemandLease::acquire(&demand_directory)
            .unwrap();
    let worker_binary = env!("CARGO_BIN_EXE_cogfabric");
    let mut worker = Command::new(worker_binary)
        .arg("--home")
        .arg(home.path())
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
    let checkpoint_path = home
        .path()
        .join("training-runs")
        .join(job_id)
        .join("training-state.ckpt");
    let checkpoint_deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    loop {
        if checkpoint_path
            .metadata()
            .is_ok_and(|metadata| metadata.is_file() && metadata.len() > 0)
        {
            let checkpoint = fs::read(&checkpoint_path).unwrap();
            let decoded =
                cogfabric_jev_model::training_checkpoint::decode_noesis_training_checkpoint(
                    &checkpoint,
                )
                .unwrap();
            assert!(decoded.metadata.completed_updates > 0);
            std::thread::sleep(std::time::Duration::from_millis(100));
            if worker.try_wait().unwrap().is_some() {
                let output = worker.wait_with_output().unwrap();
                panic!(
                    "training worker exited instead of yielding at its checkpoint: stdout={} stderr={}",
                    String::from_utf8_lossy(&output.stdout),
                    String::from_utf8_lossy(&output.stderr)
                );
            }
            break;
        }
        assert!(
            std::time::Instant::now() < checkpoint_deadline,
            "training runner did not reach a checkpoint while inference demand was active"
        );
        if worker.try_wait().unwrap().is_some() {
            let output = worker.wait_with_output().unwrap();
            panic!(
                "training worker exited before publishing its checkpoint: stdout={} stderr={}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        }
        tokio::time::sleep(std::time::Duration::from_millis(25)).await;
    }

    let (_, solver_bundle) = graph_solver_fixture();
    let allocation = Allocation {
        compute_slots: 1,
        host_memory_bytes: 128 * 1024 * 1024,
        device_memory_bytes: 0,
    };
    let inference_engine = Engine::new(
        Config {
            home: home.path().to_path_buf(),
            interpret_goals: false,
            max_calls: 2,
            max_cycles: 4,
            resource_admission: Some(Configuration {
                settings: Settings {
                    label: "test.graph_worker_inference".into(),
                    capacity: allocation,
                    max_pending: 4,
                    max_wait_ms: 10_000,
                    max_execution_ms: 10_000,
                    scheduling: None,
                },
                allocation,
                residents: Vec::new(),
                working_profiles: Vec::new(),
                gpu_observation: None,
            }),
            ..Config::default()
        },
        store.clone(),
    )
    .with_modular_noesis_bundles([(NoesisMechanism::Solver, solver_bundle)].into(), true)
    .unwrap();
    let entity_ids = vec!["source".to_owned(), "goal".to_owned()];
    let state = inference_engine
        .initialize_modular_noesis_state(NoesisMechanism::Solver, entity_ids.clone())
        .unwrap();
    let inference = inference_engine
        .infer_modular_noesis(
            NoesisMechanism::Solver,
            ModularNoesisInput::new(
                vec![
                    0.0;
                    entity_ids.len()
                        * cogfabric_jev_model::graph_path_schema::GRAPH_PATH_OBSERVATION_WIDTH
                ],
                vec![
                    0.0;
                    entity_ids.len()
                        * cogfabric_jev_model::graph_path_schema::GRAPH_PATH_CANDIDATE_WIDTH
                ],
            )
            .with_candidate(TypedHypothesis {
                id: "route.inference-priority-fixture".into(),
                values: vec![StructuredValue::IntegerVector(vec![0, 1])],
                confidence: 0.5,
                origin: NoesisMechanism::Solver,
            }),
            vec![1; entity_ids.len() * entity_ids.len()],
            vec![0.0; cogfabric_jev_model::graph_path_schema::GRAPH_PATH_MESSAGE_WIDTH],
            state,
            1,
            1.0,
            std::future::pending::<()>(),
        )
        .await
        .unwrap();
    assert_eq!(inference.mechanism, NoesisMechanism::Solver);
    assert_eq!(inference.status, "unverified");
    assert!(
        worker.try_wait().unwrap().is_none(),
        "training must remain yielded while inference holds demand"
    );
    drop(inference_demand);
    let worker_output = worker.wait_with_output().unwrap();
    let worker = success(worker_output);
    assert_eq!(worker["attempted"], 1);
    assert_eq!(worker["completed"], 1);
    assert_eq!(worker["completed_job_ids"][0], job_id);
    assert_eq!(
        worker["registered_candidate_ids"].as_array().unwrap().len(),
        1
    );
    let completed = success(run_cli(home.path(), &["training-job", "show", job_id]));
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
    assert_eq!(
        candidate["id"], worker["registered_candidate_ids"][0],
        "the explicit register command must idempotently return the worker-created candidate"
    );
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
