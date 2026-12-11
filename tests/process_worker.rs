//! Worker availability never grants conventional LLM cognitive execution.
use cogfabric::{config::Config, store::Store};
use std::{path::Path, process::Command};

fn command(home: &Path, args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_cogfabric"))
        .arg("--home")
        .arg(home)
        .arg("--backend")
        .arg("demo")
        .arg("--json")
        .args(args)
        .env_clear()
        .output()
        .unwrap()
}

#[test]
fn managed_worker_configuration_does_not_authorize_provider_cognition() {
    let home = std::env::temp_dir().join(format!("fabric-process-policy-{}", uuid::Uuid::new_v4()));
    let config = Config {
        home: home.clone(),
        ..Config::default()
    };
    config.save().unwrap();
    let configured = command(&home, &["configure-worker", "--enabled", "true"]);
    assert!(
        configured.status.success(),
        "{}",
        String::from_utf8_lossy(&configured.stderr)
    );

    let output = command(
        &home,
        &["ask", "Explain bounded reasoning", "--mode", "standard"],
    );
    assert!(!output.status.success());
    let outcome: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(outcome["status"], "failed");
    assert_eq!(outcome["calls"], 0);
    assert!(outcome["answer"].as_str().unwrap().contains("Denied"));
    let store = Store::open(&config.db()).unwrap();
    let trace = store.task(outcome["task_id"].as_str().unwrap()).unwrap();
    assert!(!trace["events"].as_array().unwrap().iter().any(|event| {
        event["kind"] == "worker_process" || event["kind"] == "worker_process_launch"
    }));
    assert!(store.recover_workers().unwrap().is_empty());
    drop(store);
    std::fs::remove_dir_all(home).unwrap();
}

#[test]
fn deterministic_tools_do_not_launch_a_worker() {
    let home = std::env::temp_dir().join(format!("fabric-process-tool-{}", uuid::Uuid::new_v4()));
    let config = Config {
        home: home.clone(),
        ..Config::default()
    };
    config.save().unwrap();
    assert!(command(&home, &["configure-worker", "--enabled", "true"])
        .status
        .success());
    let output = command(&home, &["ask", "calc: 6*7", "--mode", "fast"]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let outcome: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(outcome["answer"], "42");
    let store = Store::open(&config.db()).unwrap();
    let trace = store.task(outcome["task_id"].as_str().unwrap()).unwrap();
    assert!(!trace["events"]
        .as_array()
        .unwrap()
        .iter()
        .any(|event| event["kind"] == "worker_process"));
    drop(store);
    std::fs::remove_dir_all(home).unwrap();
}
