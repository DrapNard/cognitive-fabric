#![cfg(target_os = "linux")]

use cogfabric::{
    config::Config,
    engine::{Engine, ExecutionProfile},
    store::Store,
};
use cogfabric_jev_model::modular_noesis::NoesisMechanism;
use serde_json::Value;
use std::{
    collections::BTreeMap,
    fs,
    net::TcpListener,
    os::unix::fs::DirBuilderExt,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::Arc,
    time::Duration,
};
use uuid::Uuid;

const SERVER_API_KEY: &str = "waypoint-reflector-server-test-key-123456";

struct ServerChild(Child);

impl Drop for ServerChild {
    fn drop(&mut self) {
        if self.0.try_wait().ok().flatten().is_none() {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
}

struct TemporaryHome(PathBuf);

impl TemporaryHome {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "waypoint-reflector-evolution-cli-{}",
            Uuid::new_v4()
        ));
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
        .args(["--bin", "noesis_role_objectives"])
        .current_dir(repository)
        .output()
        .unwrap();
    assert!(
        build.status.success(),
        "waypoint role runner build failed:\n{}\n{}",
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
        .join("debug/noesis_role_objectives")
}

fn build_planner_evaluator(repository: &Path) -> PathBuf {
    let manifest = repository.join("research/jev-lab/Cargo.toml");
    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let build = Command::new(&cargo)
        .args(["build", "--manifest-path"])
        .arg(&manifest)
        .args(["--bin", "noesis_waypoint_planner_evaluator"])
        .current_dir(repository)
        .output()
        .unwrap();
    assert!(
        build.status.success(),
        "Planner evaluator build failed:\n{}\n{}",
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
        .join("debug/noesis_waypoint_planner_evaluator")
}

fn build_server(repository: &Path) -> PathBuf {
    let manifest = repository.join("Cargo.toml");
    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let build = Command::new(&cargo)
        .args(["build", "--manifest-path"])
        .arg(&manifest)
        .args(["-p", "cogfabric-server", "--bin", "cogfabric-server"])
        .current_dir(repository)
        .output()
        .unwrap();
    assert!(
        build.status.success(),
        "server build failed:\n{}\n{}",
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
    PathBuf::from(metadata["target_directory"].as_str().unwrap()).join("debug/cogfabric-server")
}

async fn server_ready(server: &mut ServerChild, base: &str) -> bool {
    let client = reqwest::Client::new();
    for _ in 0..120 {
        if server.0.try_wait().unwrap().is_some() {
            return false;
        }
        if client
            .get(format!("{base}/v1/models"))
            .bearer_auth(SERVER_API_KEY)
            .send()
            .await
            .is_ok_and(|response| response.status().is_success())
        {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    false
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
        "runner command failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

fn prepare_report(runner: &Path, home: &Path, profile: &str) -> PathBuf {
    let report = home.join(format!("{profile}-preparation.json"));
    let role_flag = match profile {
        "planner" => "--planner-only",
        "reflector" => "--reflector-only",
        _ => panic!("unsupported waypoint role fixture"),
    };
    let output = run_runner(
        runner,
        &[
            role_flag,
            "--prepare-only",
            "--seeds",
            "17",
            "--train-mazes",
            "16",
            "--validation-mazes",
            "8",
            "--test-mazes",
            "8",
            "--epochs",
            "1",
            "--learning-rate",
            "0.001",
            "--report",
            report.to_str().unwrap(),
        ],
    );
    require_runner_success(output);
    assert!(report.is_file());
    report
}

fn create_and_run_job(home: &Path, requirement_id: &str) -> Value {
    let created = require_success(run(
        home,
        &["training-job", "create-from-gap", requirement_id],
    ));
    let id = created["id"].as_str().unwrap();
    let revision = created["revision"].as_u64().unwrap().to_string();
    let executed = require_success(run(
        home,
        &["training-job", "execute", id, &revision, "--approve"],
    ));
    assert_eq!(executed["state"], "completed");
    executed
}

#[tokio::test]
async fn real_waypoint_roles_train_from_gap_requirements_and_execute_with_exact_pins() {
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
    let planner_evaluator = build_planner_evaluator(&repository);
    let store = Store::open(&home.path().join("fabric.sqlite3")).unwrap();
    let planner_gap_task = store
        .create_task("Find a Planner for an ordered-waypoint task", "standard")
        .unwrap();
    store
        .event(
            &planner_gap_task,
            "capability_gap",
            "praxis",
            serde_json::json!({
                "missing":["waypoint.plan"],
                "task_schema_id":cogfabric_jev_model::waypoint6x6_schema::WAYPOINT6X6_PLANNER_SCHEMA_ID
            }),
        )
        .unwrap();
    let reflector_gap_task = store
        .create_task("Find a Reflector for an ordered-waypoint task", "standard")
        .unwrap();
    store
        .event(
            &reflector_gap_task,
            "capability_gap",
            "praxis",
            serde_json::json!({
                "missing":["waypoint.reflect"],
                "task_schema_id":cogfabric_jev_model::waypoint6x6_schema::WAYPOINT6X6_REFLECTOR_SCHEMA_ID
            }),
        )
        .unwrap();
    drop(store);

    let planner_descriptor = run_runner(&runner, &["--describe"]);
    require_runner_success(planner_descriptor);
    let reflector_descriptor = run_runner(&runner, &["--describe-reflector"]);
    require_runner_success(reflector_descriptor);
    let planner_report = prepare_report(&runner, home.path(), "planner");
    let reflector_report = prepare_report(&runner, home.path(), "reflector");
    let planner_requirement = require_success(run(
        home.path(),
        &[
            "training-job",
            "create-requirement-from-gap",
            &planner_gap_task,
            planner_report.to_str().unwrap(),
            "--capability",
            "waypoint.plan",
            "--source",
            "authored-fixture",
            "--license",
            "CC0",
        ],
    ));
    let reflector_requirement = require_success(run(
        home.path(),
        &[
            "training-job",
            "create-requirement-from-gap",
            &reflector_gap_task,
            reflector_report.to_str().unwrap(),
            "--capability",
            "waypoint.reflect",
            "--source",
            "authored-fixture",
            "--license",
            "CC0",
        ],
    ));
    assert_eq!(planner_requirement["spec"]["max_updates"], 16);
    assert_eq!(reflector_requirement["spec"]["max_updates"], 64);

    for (trainer_id, revision) in [
        ("jev_lab.noesis_waypoint_planner", "0.1.0"),
        ("jev_lab.noesis_waypoint_reflector", "0.1.0"),
    ] {
        require_success(run(
            home.path(),
            &[
                "training-job",
                "register-runner",
                trainer_id,
                revision,
                runner.to_str().unwrap(),
                "--approve",
            ],
        ));
    }

    let planner_execution =
        create_and_run_job(home.path(), planner_requirement["id"].as_str().unwrap());
    let reflector_execution =
        create_and_run_job(home.path(), reflector_requirement["id"].as_str().unwrap());
    let planner_job_id = planner_execution["id"].as_str().unwrap();
    let reflector_job_id = reflector_execution["id"].as_str().unwrap();
    let planner_result: Value =
        serde_json::from_str(planner_execution["result_json"].as_str().unwrap()).unwrap();
    let reflector_result: Value =
        serde_json::from_str(reflector_execution["result_json"].as_str().unwrap()).unwrap();
    assert_eq!(
        planner_result["evaluator_id"],
        "noesis_waypoint_planner.same_runner_route_success.v1"
    );
    assert_eq!(planner_result["held_out_examples"], 8);
    assert_eq!(
        reflector_result["evaluator_id"],
        "noesis_waypoint_reflector.same_runner_candidate_pool.v1"
    );
    assert_eq!(reflector_result["held_out_examples"], 32);
    let planner_candidate = require_success(run(
        home.path(),
        &["native-candidate", "register", planner_job_id],
    ));
    let reflector_candidate = require_success(run(
        home.path(),
        &["native-candidate", "register", reflector_job_id],
    ));
    assert_eq!(planner_candidate["state"], "inactive");
    assert_eq!(reflector_candidate["state"], "inactive");

    let planner_snapshot = home.path().join("planner-held-out-snapshot.json");
    let snapshot_output = run_runner(
        &planner_evaluator,
        &[
            "create-snapshot",
            "--seed",
            "7431",
            "--cases",
            "12",
            "--output",
            planner_snapshot.to_str().unwrap(),
        ],
    );
    require_runner_success(snapshot_output);
    let planner_evaluation = require_success(run(
        home.path(),
        &[
            "native-candidate",
            "run-waypoint-planner-evaluation",
            planner_candidate["id"].as_str().unwrap(),
            planner_snapshot.to_str().unwrap(),
            "--evaluator-binary",
            planner_evaluator.to_str().unwrap(),
            "--approve",
        ],
    ));
    assert_eq!(
        planner_evaluation["evaluator_id"],
        "jev_lab.noesis_waypoint_planner_evaluator"
    );
    assert_eq!(
        planner_evaluation["metric_name"],
        "planner_complete_ordered_route_rate"
    );
    assert_eq!(planner_evaluation["cases"], 12);
    assert_eq!(planner_evaluation["independent_evaluation"], false);
    assert!(planner_evaluation["execution_receipt"].is_object());
    let stored_evaluations = require_success(run(
        home.path(),
        &[
            "native-candidate",
            "evaluations",
            planner_candidate["id"].as_str().unwrap(),
        ],
    ));
    assert_eq!(stored_evaluations.as_array().unwrap().len(), 1);
    assert_eq!(stored_evaluations[0]["id"], planner_evaluation["id"]);
    let stored_report = require_success(run(
        home.path(),
        &[
            "native-candidate",
            "evaluation-report",
            planner_evaluation["id"].as_str().unwrap(),
        ],
    ));
    assert_eq!(
        stored_report["artifact_sha256"],
        planner_evaluation["artifact_sha256"]
    );
    assert_eq!(stored_report["case_scores"].as_array().unwrap().len(), 12);

    let planner_selection = require_success(run(
        home.path(),
        &[
            "native-candidate",
            "select-from-gap",
            &planner_gap_task,
            "waypoint.plan",
            planner_candidate["id"].as_str().unwrap(),
            "--expected-current-revision",
            "0",
            "--approve",
        ],
    ));
    let reflector_selection = require_success(run(
        home.path(),
        &[
            "native-candidate",
            "select-from-gap",
            &reflector_gap_task,
            "waypoint.reflect",
            reflector_candidate["id"].as_str().unwrap(),
            "--expected-current-revision",
            "0",
            "--approve",
        ],
    ));
    assert_eq!(planner_selection["verified"], false);
    assert_eq!(reflector_selection["verified"], false);
    assert_eq!(planner_selection["permissions_granted"], false);
    assert_eq!(reflector_selection["permissions_granted"], false);

    let store = Arc::new(Store::open(&home.path().join("fabric.sqlite3")).unwrap());
    let artifact_root = home.path().join("training-artifacts");
    let (planner, planner_bundle) = store
        .native_candidate_bundle(planner_candidate["id"].as_str().unwrap(), &artifact_root)
        .unwrap();
    let (reflector, reflector_bundle) = store
        .native_candidate_bundle(reflector_candidate["id"].as_str().unwrap(), &artifact_root)
        .unwrap();
    let planner_pin = store
        .native_candidate_selection_current("waypoint.plan", "planner")
        .unwrap()
        .unwrap();
    let reflector_pin = store
        .native_candidate_selection_current("waypoint.reflect", "reflector")
        .unwrap()
        .unwrap();
    let candidates = BTreeMap::from([
        (
            NoesisMechanism::Planner,
            (planner, planner_bundle, Some(planner_pin.clone())),
        ),
        (
            NoesisMechanism::Reflector,
            (reflector, reflector_bundle, Some(reflector_pin.clone())),
        ),
    ]);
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
    let task = cogfabric_jev_model::waypoint6x6_schema::Waypoint6x6Task {
        walls: vec![false; 36],
        start: 0,
        waypoint_a: 1,
        waypoint_b: 2,
        goal: 3,
    };
    let outcome = engine
        .run_profile(
            &format!("waypoint6x6:{}", serde_json::to_string(&task).unwrap()),
            "deep",
            ExecutionProfile::Full,
        )
        .await
        .unwrap();
    assert!(outcome.calls <= 32);
    assert!(outcome.cycles <= 16);
    let trace = store.task(&outcome.task_id).unwrap();
    let events = trace["events"].as_array().unwrap();
    let advice = events
        .iter()
        .find(|event| event["kind"] == "native_waypoint_reflector_advice")
        .expect("the trained Reflector must run after the Planner proposal");
    assert_eq!(
        advice["payload"]["advice"]["candidate_id"],
        reflector_candidate["id"]
    );
    assert_eq!(
        advice["payload"]["advice"]["selection_id"],
        reflector_pin.id
    );
    assert_eq!(advice["payload"]["advice"]["trusted"], false);
    assert_eq!(advice["payload"]["advice"]["changes_route"], false);
    let verification = events
        .iter()
        .find(|event| event["kind"] == "verification")
        .expect("the compiled route checker remains the acceptance authority");
    assert_eq!(
        verification["payload"]["verified"].as_bool().unwrap(),
        outcome.status == "completed"
    );
    assert_eq!(
        planner_selection["selection"]["candidate_id"],
        planner_candidate["id"]
    );
    assert_eq!(
        reflector_selection["selection"]["candidate_id"],
        reflector_candidate["id"]
    );

    let query = format!("waypoint6x6:{}", serde_json::to_string(&task).unwrap());
    let ask_output = run(home.path(), &["ask", &query, "--mode", "deep"]);
    let ask_result: Value = serde_json::from_slice(&ask_output.stdout).unwrap();
    assert!(matches!(
        ask_result["status"].as_str(),
        Some("completed" | "rejected" | "exhausted")
    ));
    assert!(ask_result["calls"].as_u64().unwrap() <= 32);
    assert!(ask_result["cycles"].as_u64().unwrap() <= 16);
    let ask_trace = store.task(ask_result["task_id"].as_str().unwrap()).unwrap();
    let ask_events = ask_trace["events"].as_array().unwrap();
    let ask_planner_pin = ask_events
        .iter()
        .find(|event| event["kind"] == "native_waypoint_task_pin")
        .expect("Ask must pin the selected trained Planner");
    assert_eq!(
        ask_planner_pin["payload"]["candidate_id"],
        planner_candidate["id"]
    );
    assert_eq!(ask_planner_pin["payload"]["selection_id"], planner_pin.id);
    let ask_advice = ask_events
        .iter()
        .find(|event| event["kind"] == "native_waypoint_reflector_advice")
        .expect("Ask must reload and execute the selected trained Reflector");
    assert_eq!(
        ask_advice["payload"]["advice"]["candidate_id"],
        reflector_candidate["id"]
    );
    assert_eq!(
        ask_advice["payload"]["advice"]["selection_id"],
        reflector_pin.id
    );
    let ask_verification = ask_events
        .iter()
        .find(|event| event["kind"] == "verification")
        .expect("Ask result must be checked by the compiled route verifier");
    assert_eq!(
        ask_verification["payload"]["verified"].as_bool().unwrap(),
        ask_result["status"] == "completed"
    );

    let server_binary = build_server(&repository);
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    drop(listener);
    let mut server = ServerChild(
        Command::new(server_binary)
            .env_clear()
            .env("COGFABRIC_SERVER_API_KEY", SERVER_API_KEY)
            .arg("--home")
            .arg(home.path())
            .arg("--bind")
            .arg(address.to_string())
            .arg("--native-noesis-current-selection")
            .arg("waypoint.plan@planner")
            .arg("--native-noesis-current-selection")
            .arg("waypoint.reflect@reflector")
            .arg("--approve-native-noesis-candidates")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap(),
    );
    let base = format!("http://{address}");
    assert!(server_ready(&mut server, &base).await);
    assert!(server.0.try_wait().unwrap().is_none());

    let response = reqwest::Client::new()
        .post(format!("{base}/v1/tasks"))
        .bearer_auth(SERVER_API_KEY)
        .json(&serde_json::json!({
            "schema_version": 1,
            "goal": query,
            "mode": "deep"
        }))
        .send()
        .await
        .unwrap();
    let response_status = response.status();
    let response_body = response.text().await.unwrap();
    assert_eq!(response_status, reqwest::StatusCode::OK, "{response_body}");
    let served_result: Value = serde_json::from_str(&response_body).unwrap();
    assert!(matches!(
        served_result["status"].as_str(),
        Some("completed" | "rejected" | "exhausted")
    ));
    assert!(served_result["calls"].as_u64().unwrap() <= 32);
    assert!(served_result["cycles"].as_u64().unwrap() <= 16);
    let served_trace = store
        .task(served_result["task_id"].as_str().unwrap())
        .unwrap();
    let served_events = served_trace["events"].as_array().unwrap();
    let served_planner_pin = served_events
        .iter()
        .find(|event| event["kind"] == "native_waypoint_task_pin")
        .expect("Serve must pin the selected trained Planner");
    assert_eq!(
        served_planner_pin["payload"]["candidate_id"],
        planner_candidate["id"]
    );
    assert_eq!(
        served_planner_pin["payload"]["selection_id"],
        planner_pin.id
    );
    let served_advice = served_events
        .iter()
        .find(|event| event["kind"] == "native_waypoint_reflector_advice")
        .expect("Serve must load and execute the selected trained Reflector");
    assert_eq!(
        served_advice["payload"]["advice"]["candidate_id"],
        reflector_candidate["id"]
    );
    assert_eq!(
        served_advice["payload"]["advice"]["selection_id"],
        reflector_pin.id
    );
    let served_verification = served_events
        .iter()
        .find(|event| event["kind"] == "verification")
        .expect("Serve outcome must be checked by the compiled route verifier");
    assert_eq!(
        served_verification["payload"]["verified"]
            .as_bool()
            .unwrap(),
        served_result["status"] == "completed"
    );
}
