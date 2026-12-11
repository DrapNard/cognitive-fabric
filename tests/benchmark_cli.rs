//! The CLI benchmark records denied cognitive-provider work without dispatching it.
use cogfabric::{config::Config, store::Store};
use serde_json::{json, Value};
use std::{process::Stdio, time::Duration};

#[tokio::test]
async fn benchmark_cli_records_policy_denials_without_provider_requests() {
    let root = std::env::temp_dir().join(format!("fabric-benchmark-cli-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir(&root).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let cfg = Config {
        home: root.join("state"),
        backend: "openai-local".into(),
        api_base: format!("http://{}/v1", listener.local_addr().unwrap()),
        max_calls: 1,
        max_cycles: 1,
        max_tokens: 512,
        max_tool_calls: 0,
        timeout_seconds: 30,
        max_wall_seconds: 60,
        interpret_goals: false,
        synthesize_results: false,
        ..Default::default()
    };
    cfg.save().unwrap();
    let dataset = root.join("cases.jsonl");
    std::fs::write(
        &dataset,
        format!(
            "{}\n{}\n",
            json!({"input":"Explain ownership briefly","expected":"answer"}),
            json!({"input":"Another question","expected":"answer"})
        ),
    )
    .unwrap();
    let mut child = tokio::process::Command::new(env!("CARGO_BIN_EXE_cogfabric"))
        .env_clear()
        .arg("--home")
        .arg(&cfg.home)
        .args(["--json", "bench"])
        .arg(&dataset)
        .args(["--mode", "fast", "--max-run-seconds", "10"])
        .stdin(Stdio::null())
        .stdout(std::fs::File::create(root.join("report.json")).unwrap())
        .stderr(std::fs::File::create(root.join("stderr.log")).unwrap())
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    let status = tokio::time::timeout(Duration::from_secs(10), child.wait())
        .await
        .expect("benchmark CLI should finish denied tasks promptly")
        .unwrap();
    assert!(status.success());

    let report: Value =
        serde_json::from_slice(&std::fs::read(root.join("report.json")).unwrap()).unwrap();
    assert_eq!(report["complete"], true);
    assert_eq!(report["stop_reason"], "completed");
    assert_eq!(report["total"], 2);
    assert_eq!(report["executed"], 2);
    assert_eq!(report["unexecuted"], 0);
    assert_eq!(report["model_calls"], 0);
    assert_eq!(report["runtime_status_counts"]["failed"], 2);
    for detail in report["details"].as_array().unwrap() {
        assert_eq!(detail["model_calls"], 0);
        assert_eq!(detail["runtime_status"], "failed");
        assert!(detail["answer"].as_str().unwrap().contains("Denied"));
    }

    assert!(
        tokio::time::timeout(Duration::from_millis(100), listener.accept())
            .await
            .is_err(),
        "cognitive denial must happen before connecting to the provider"
    );

    let store = Store::open(&cfg.db()).unwrap();
    for detail in report["details"].as_array().unwrap() {
        let task = detail["task_id"].as_str().unwrap();
        assert_eq!(store.task(task).unwrap()["task"]["status"], "failed");
    }
    let db = rusqlite::Connection::open(cfg.db()).unwrap();
    let count: u64 = db
        .query_row("SELECT count(*) FROM tasks", [], |row| row.get(0))
        .unwrap();
    assert_eq!(count, 2);
    drop(db);
    drop(store);
    drop(listener);
    std::fs::remove_dir_all(root).unwrap();
}
