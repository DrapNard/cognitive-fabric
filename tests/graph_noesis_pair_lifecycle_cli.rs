#![cfg(target_os = "linux")]

use cogfabric::{config::Config, engine::Engine, store::Store};
use serde_json::Value;
use std::{
    fs,
    net::TcpListener,
    os::unix::fs::{DirBuilderExt, OpenOptionsExt},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::Arc,
    time::Duration,
};
use uuid::Uuid;

struct TemporaryHome(PathBuf);

impl TemporaryHome {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!("graph-pair-lifecycle-{}", Uuid::new_v4()));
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

fn build_runner(repository: &Path, binary: &str) -> PathBuf {
    let manifest = repository.join("research/jev-lab/Cargo.toml");
    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let build = Command::new(&cargo)
        .args(["build", "--manifest-path"])
        .arg(&manifest)
        .args(["--bin", binary])
        .current_dir(repository)
        .output()
        .unwrap();
    assert!(
        build.status.success(),
        "{binary} build failed:\n{}\n{}",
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
        .join("debug")
        .join(binary)
}

fn build_server(repository: &Path) -> PathBuf {
    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let build = Command::new(&cargo)
        .args(["build", "-p", "cogfabric-server"])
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
        .args(["metadata", "--no-deps", "--format-version", "1"])
        .current_dir(repository)
        .output()
        .unwrap();
    assert!(metadata.status.success());
    let metadata: Value = serde_json::from_slice(&metadata.stdout).unwrap();
    PathBuf::from(metadata["target_directory"].as_str().unwrap())
        .join("debug")
        .join("cogfabric-server")
}

struct ServerChild(std::process::Child);

impl Drop for ServerChild {
    fn drop(&mut self) {
        if self.0.try_wait().ok().flatten().is_none() {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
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

fn prepare_solver(runner: &Path, home: &Path, seed: u64) -> PathBuf {
    let output = Command::new(runner)
        .args([
            "--seed",
            &seed.to_string(),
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
        output.status.success(),
        "graph Solver preparation failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let path = home.join(format!("solver-preparation-{seed}.json"));
    write_private(&path, &output.stdout);
    path
}

fn prepare_critic(runner: &Path, home: &Path, seed: u64) -> PathBuf {
    let output = Command::new(runner)
        .args([
            "--seed",
            &seed.to_string(),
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
        output.status.success(),
        "graph Critic preparation failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let path = home.join(format!("critic-preparation-{seed}.json"));
    write_private(&path, &output.stdout);
    path
}

fn register_runner(home: &Path, trainer_id: &str, runner: &Path) {
    let revision = if trainer_id == "jev_lab.noesis_graph_path" {
        "0.1.2"
    } else {
        "0.1.1"
    };
    require_success(run(
        home,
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

fn train_and_register_candidate(home: &Path, preparation: &Path, capability: &str) -> String {
    let created = require_success(run(
        home,
        &[
            "training-job",
            "create-prepared",
            preparation.to_str().unwrap(),
            "--capability",
            capability,
            "--source",
            "authored-fixture",
            "--license",
            "CC0",
        ],
    ));
    let job_id = created["id"].as_str().unwrap().to_owned();
    let revision = created["revision"].as_u64().unwrap().to_string();
    let completed = require_success(run(
        home,
        &["training-job", "execute", &job_id, &revision, "--approve"],
    ));
    assert_eq!(completed["state"], "completed");
    let candidate = require_success(run(home, &["native-candidate", "register", &job_id]));
    assert_eq!(candidate["capability"], capability);
    assert_eq!(candidate["state"], "inactive");
    candidate["id"].as_str().unwrap().to_owned()
}

fn train_and_register_candidate_from_gap(
    home: &Path,
    preparation: &Path,
    gap_task: &str,
) -> String {
    let requirement = require_success(run(
        home,
        &[
            "training-job",
            "create-requirement-from-gap",
            gap_task,
            preparation.to_str().unwrap(),
            "--capability",
            "path.solve",
            "--source",
            "authored-fixture",
            "--license",
            "CC0",
        ],
    ));
    assert_eq!(requirement["gap_task_id"], gap_task);
    assert_eq!(requirement["capability"], "path.solve");

    let job = require_success(run(
        home,
        &[
            "training-job",
            "create-from-gap",
            requirement["id"].as_str().unwrap(),
        ],
    ));
    assert_eq!(
        job["expert_requirement"]["requirement_id"],
        requirement["id"]
    );
    let job_id = job["id"].as_str().unwrap().to_owned();
    let revision = job["revision"].as_u64().unwrap().to_string();
    let completed = require_success(run(
        home,
        &["training-job", "execute", &job_id, &revision, "--approve"],
    ));
    assert_eq!(completed["state"], "completed");
    let candidate = require_success(run(home, &["native-candidate", "register", &job_id]));
    assert_eq!(candidate["capability"], "path.solve");
    assert_eq!(candidate["state"], "inactive");
    candidate["id"].as_str().unwrap().to_owned()
}

#[tokio::test]
async fn graph_pair_binding_selects_rolls_back_and_executes_exact_trained_artifacts() {
    let home = TemporaryHome::new();
    let repository = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let server_binary = build_server(&repository);
    let solver_runner = build_runner(&repository, "noesis_graph_path");
    let critic_runner = build_runner(&repository, "noesis_graph_critic");
    register_runner(home.path(), "jev_lab.noesis_graph_path", &solver_runner);
    register_runner(home.path(), "jev_lab.noesis_graph_critic", &critic_runner);

    let gap_store = Store::open(&home.path().join("fabric.sqlite3")).unwrap();
    let gap_task = gap_store
        .create_task("Train a Solver for a recorded graph-path gap", "standard")
        .unwrap();
    gap_store
        .event(
            &gap_task,
            "capability_gap",
            "praxis",
            serde_json::json!({"missing":["path.solve"]}),
        )
        .unwrap();
    drop(gap_store);

    let solver_one = train_and_register_candidate_from_gap(
        home.path(),
        &prepare_solver(&solver_runner, home.path(), 77201),
        &gap_task,
    );
    let solver_two = train_and_register_candidate(
        home.path(),
        &prepare_solver(&solver_runner, home.path(), 77202),
        "path.solve",
    );
    let critic = train_and_register_candidate(
        home.path(),
        &prepare_critic(&critic_runner, home.path(), 77203),
        "path.critic",
    );

    let first_binding = require_success(run(
        home.path(),
        &[
            "native-candidate",
            "register-graph-pair",
            &solver_one,
            &critic,
        ],
    ));
    let replacement_binding = require_success(run(
        home.path(),
        &[
            "native-candidate",
            "register-graph-pair",
            &solver_two,
            &critic,
        ],
    ));
    assert_eq!(first_binding["state"], "inactive");
    assert_eq!(replacement_binding["state"], "inactive");
    assert_eq!(first_binding["solver_candidate_id"], solver_one);
    assert_eq!(replacement_binding["solver_candidate_id"], solver_two);
    assert_eq!(first_binding["critic_candidate_id"], critic);
    assert_eq!(replacement_binding["critic_candidate_id"], critic);
    assert_ne!(first_binding["id"], replacement_binding["id"]);
    assert_ne!(
        first_binding["pair_run_sha256"],
        replacement_binding["pair_run_sha256"]
    );

    let first_selection = require_success(run(
        home.path(),
        &[
            "native-candidate",
            "select-graph-pair",
            first_binding["id"].as_str().unwrap(),
            "--expected-current-revision",
            "0",
            "--approve",
        ],
    ));
    assert_eq!(first_selection["revision"], 1);
    assert_eq!(first_selection["action"], "select");
    assert_eq!(first_selection["binding_id"], first_binding["id"]);
    assert_eq!(first_selection["previous_selection_id"], Value::Null);

    let replacement_selection = require_success(run(
        home.path(),
        &[
            "native-candidate",
            "select-graph-pair",
            replacement_binding["id"].as_str().unwrap(),
            "--expected-current-revision",
            "1",
            "--approve",
        ],
    ));
    assert_eq!(replacement_selection["revision"], 2);
    assert_eq!(replacement_selection["action"], "select");
    assert_eq!(
        replacement_selection["binding_id"],
        replacement_binding["id"]
    );
    assert_eq!(
        replacement_selection["previous_selection_id"],
        first_selection["id"]
    );

    let rollback = require_success(run(
        home.path(),
        &[
            "native-candidate",
            "rollback-graph-pair",
            first_selection["id"].as_str().unwrap(),
            "--expected-current-revision",
            "2",
            "--approve",
        ],
    ));
    assert_eq!(rollback["revision"], 3);
    assert_eq!(rollback["action"], "rollback");
    assert_eq!(rollback["binding_id"], first_selection["binding_id"]);
    assert_eq!(
        rollback["binding_version"],
        first_selection["binding_version"]
    );
    assert_eq!(
        rollback["pair_run_sha256"],
        first_selection["pair_run_sha256"]
    );
    assert_eq!(
        rollback["pair_contract_sha256"],
        first_selection["pair_contract_sha256"]
    );
    assert_eq!(
        rollback["rollback_target_selection_id"],
        first_selection["id"]
    );
    assert_eq!(
        rollback["previous_selection_id"],
        replacement_selection["id"]
    );

    let current = require_success(run(
        home.path(),
        &["native-candidate", "current-graph-pair-selection"],
    ));
    assert_eq!(current, rollback);
    let history = require_success(run(
        home.path(),
        &["native-candidate", "graph-pair-selection-history"],
    ));
    assert_eq!(history.as_array().unwrap().len(), 3);
    assert_eq!(history[0], first_selection);
    assert_eq!(history[1], replacement_selection);
    assert_eq!(history[2], rollback);

    let store = Arc::new(Store::open(&home.path().join("fabric.sqlite3")).unwrap());
    let selection = store
        .current_graph_noesis_pair_binding_selection()
        .unwrap()
        .unwrap();
    assert_eq!(selection.binding_id, first_binding["id"]);
    let pair_artifacts = store
        .graph_noesis_pair_binding_artifacts(
            &selection.binding_id,
            &home.path().join("training-artifacts"),
        )
        .unwrap();
    let engine = Engine::new(Config::default(), store.clone())
        .with_registered_graph_noesis_pair_binding_and_selection(
            pair_artifacts.clone(),
            selection,
            true,
        )
        .unwrap();
    let outcome = engine
        .run(
            r#"path:{"nodes":["a","b"],"edges":[["a","b"]],"start":"a","goal":"b"}"#,
            "research",
        )
        .await
        .unwrap();
    assert_eq!(outcome.status, "completed");
    assert!((2..=3).contains(&outcome.calls));
    let trace = store.task(&outcome.task_id).unwrap();
    let events = trace["events"].as_array().unwrap();
    let pair_pin = events
        .iter()
        .find(|event| event["kind"] == "native_graph_path_task_pin")
        .unwrap();
    assert_eq!(pair_pin["payload"]["candidate_id"], solver_one);
    assert_eq!(pair_pin["payload"]["critic_candidate_id"], critic);
    assert_eq!(
        pair_pin["payload"]["pair_run_sha256"],
        first_binding["pair_run_sha256"]
    );
    assert_eq!(
        pair_pin["payload"]["pair_contract_sha256"],
        first_binding["pair_contract_sha256"]
    );
    let solver_step = events
        .iter()
        .find(|event| {
            event["kind"] == "native_graph_path_step" && event["payload"]["revision"] == 0
        })
        .unwrap();
    let critic_step = events
        .iter()
        .find(|event| event["kind"] == "native_graph_path_critic")
        .unwrap();
    assert_eq!(
        solver_step["payload"]["next_peer_message_sha256"],
        critic_step["payload"]["solver_message_sha256"]
    );
    assert!(events.iter().any(|event| {
        event["kind"] == "verification"
            && event["payload"]["criterion"] == "shortest_path/v1"
            && event["payload"]["verified"] == true
    }));
    if let Some(revision) = events
        .iter()
        .find(|event| event["kind"] == "native_graph_path_revision_requested")
    {
        let feedback_step = events
            .iter()
            .find(|event| {
                event["kind"] == "native_graph_path_step" && event["payload"]["revision"] == 1
            })
            .unwrap();
        assert_eq!(
            feedback_step["payload"]["solver_peer_message_sha256"],
            revision["payload"]["peer_message_sha256"]
        );
    }

    let replacement_selection = store
        .select_graph_noesis_pair_binding(
            replacement_binding["id"].as_str().unwrap(),
            3,
            true,
            &home.path().join("training-artifacts"),
        )
        .unwrap();
    assert_eq!(replacement_selection.revision, 4);
    let replacement_identity = engine
        .reload_current_graph_noesis_pair_binding(
            replacement_selection.revision,
            &home.path().join("training-artifacts"),
            true,
        )
        .unwrap();
    assert_eq!(replacement_identity.candidate_id, replacement_binding["id"]);
    assert_eq!(
        replacement_identity.pair_contract_sha256,
        replacement_binding["pair_contract_sha256"]
    );
    let replacement_outcome = engine
        .run(
            r#"path:{"nodes":["a","b"],"edges":[["a","b"]],"start":"a","goal":"b"}"#,
            "research",
        )
        .await
        .unwrap();
    assert_eq!(replacement_outcome.status, "completed");
    let replacement_trace = store.task(&replacement_outcome.task_id).unwrap();
    let replacement_pin = replacement_trace["events"]
        .as_array()
        .unwrap()
        .iter()
        .find(|event| event["kind"] == "native_graph_path_task_pin")
        .unwrap();
    assert_eq!(
        replacement_pin["payload"]["candidate_id"],
        replacement_binding["solver_candidate_id"]
    );
    assert_eq!(replacement_pin["payload"]["critic_candidate_id"], critic);
    assert_eq!(
        replacement_pin["payload"]["selection_id"],
        replacement_selection.id
    );

    let pair_rollback = store
        .rollback_graph_noesis_pair_binding_selection(
            first_selection["id"].as_str().unwrap(),
            4,
            true,
            &home.path().join("training-artifacts"),
        )
        .unwrap();
    assert_eq!(pair_rollback.revision, 5);
    let rollback_identity = engine
        .reload_current_graph_noesis_pair_binding(
            pair_rollback.revision,
            &home.path().join("training-artifacts"),
            true,
        )
        .unwrap();
    assert_eq!(rollback_identity.candidate_id, first_binding["id"]);

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    drop(listener);
    const API_KEY: &str = "0123456789abcdef0123456789abcdef";
    let mut server = ServerChild(
        Command::new(server_binary)
            .env("COGFABRIC_SERVER_API_KEY", API_KEY)
            .arg("--home")
            .arg(home.path())
            .arg("--bind")
            .arg(address.to_string())
            .arg("--native-graph-noesis-pair-current-selection")
            .arg("--approve-native-noesis-candidates")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap(),
    );
    let base = format!("http://{address}");
    let client = reqwest::Client::new();
    let mut ready = false;
    for _ in 0..120 {
        if server.0.try_wait().unwrap().is_some() {
            break;
        }
        if client
            .get(format!("{base}/v1/models"))
            .bearer_auth(API_KEY)
            .send()
            .await
            .is_ok_and(|response| response.status().is_success())
        {
            ready = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    assert!(ready, "server did not start with the selected trained pair");

    let response = client
        .post(format!("{base}/v1/tasks"))
        .bearer_auth(API_KEY)
        .json(&serde_json::json!({
            "schema_version":1,
            "goal":"path:{\"nodes\":[\"a\",\"b\"],\"edges\":[[\"a\",\"b\"]],\"start\":\"a\",\"goal\":\"b\"}",
            "mode":"research"
        }))
        .send()
        .await
        .unwrap();
    let status = response.status();
    let body = response.text().await.unwrap();
    assert_eq!(status, reqwest::StatusCode::OK, "{body}");
    let http_outcome: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(http_outcome["status"], "completed");
    let http_trace = Store::open(&home.path().join("fabric.sqlite3"))
        .unwrap()
        .task(http_outcome["task_id"].as_str().unwrap())
        .unwrap();
    let http_events = http_trace["events"].as_array().unwrap();
    let http_pin = http_events
        .iter()
        .find(|event| event["kind"] == "native_graph_path_task_pin")
        .unwrap();
    assert_eq!(http_pin["payload"]["candidate_id"], solver_one);
    assert_eq!(http_pin["payload"]["critic_candidate_id"], critic);
    assert_eq!(
        http_pin["payload"]["pair_run_sha256"],
        first_binding["pair_run_sha256"]
    );
    assert_eq!(
        http_pin["payload"]["pair_contract_sha256"],
        first_binding["pair_contract_sha256"]
    );
    assert!(http_events
        .iter()
        .any(|event| event["kind"] == "native_graph_path_critic"));
    assert!(http_events.iter().any(|event| {
        event["kind"] == "verification"
            && event["payload"]["criterion"] == "shortest_path/v1"
            && event["payload"]["verified"] == true
    }));
}
