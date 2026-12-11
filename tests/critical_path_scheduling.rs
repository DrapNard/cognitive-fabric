//! A scheduling policy cannot grant legacy LLM-backed cognitive execution.
use cogfabric::{config::Config, scheduling::Policy, store::Store};
use serde_json::Value;
use std::{path::Path, process::Output, time::Duration};

fn cli(home: &Path, args: &[&str]) -> Output {
    std::process::Command::new(env!("CARGO_BIN_EXE_cogfabric"))
        .arg("--home")
        .arg(home)
        .arg("--json")
        .args(args)
        .env_clear()
        .output()
        .unwrap()
}

#[tokio::test]
async fn configured_scheduler_does_not_authorize_legacy_provider_cognition() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mut config = Config {
        home: std::env::temp_dir().join(format!("fabric-critical-path-{}", uuid::Uuid::new_v4())),
        backend: "openai-local".into(),
        api_base: format!("http://{}/v1", listener.local_addr().unwrap()),
        interpret_goals: false,
        subtask_scheduling: Some(Policy::CriticalPath),
        max_tokens: 2400,
        ..Config::default()
    };
    config.save().unwrap();

    let output = cli(
        &config.home,
        &["ask", r#"sort:{"values":[3,2,1]}"#, "--mode", "deep"],
    );
    assert!(!output.status.success());
    let result: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(result["status"], "failed");
    assert_eq!(result["calls"], 0);
    assert!(result["answer"].as_str().unwrap().contains("Denied"));

    assert!(
        tokio::time::timeout(Duration::from_millis(100), listener.accept())
            .await
            .is_err(),
        "provider must not receive a planning or solver request"
    );

    let store = Store::open(&config.db()).unwrap();
    let task = result["task_id"].as_str().unwrap();
    let trace = store.task(task).unwrap();
    assert!(!trace["events"].as_array().unwrap().iter().any(|event| {
        event["kind"] == "subtask_schedule"
            || (event["kind"] == "model_dispatch" && event["payload"]["role"] != "interface")
    }));
    assert!(
        !cli(&config.home, &["resume-task", task, "--human-approve"])
            .status
            .success()
    );

    config.subtask_scheduling = Some(Policy::Stable);
    config.save().unwrap();
    assert_eq!(
        Config::load(Some(config.home.clone()), None)
            .unwrap()
            .subtask_scheduling,
        Some(Policy::Stable)
    );
    drop(store);
    drop(listener);
    std::fs::remove_dir_all(config.home).unwrap();
}
