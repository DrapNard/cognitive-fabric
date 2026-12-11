use cogfabric::{config::Config, store::Store};
use std::process::Command;
#[test]
fn cli_pages_full_audit_history_with_stable_cursors() {
    let home = std::env::temp_dir().join(format!("fabric-cli-audit-{}", uuid::Uuid::new_v4()));
    let cfg = Config {
        home: home.clone(),
        ..Config::default()
    };
    cfg.save().unwrap();
    let store = Store::open(&cfg.db()).unwrap();
    let task = store.create_task("page fixture", "fast").unwrap();
    for index in 0..35 {
        store
            .event(
                &task,
                "audit",
                "runtime",
                serde_json::json!({"index":index}),
            )
            .unwrap();
    }
    let first = Command::new(env!("CARGO_BIN_EXE_cogfabric"))
        .arg("--home")
        .arg(&home)
        .args(["--json", "task-events", &task])
        .output()
        .unwrap();
    assert!(first.status.success());
    let first: serde_json::Value = serde_json::from_slice(&first.stdout).unwrap();
    assert_eq!(first["events"].as_array().unwrap().len(), 32);
    assert_eq!(first["more"], true);
    let second = Command::new(env!("CARGO_BIN_EXE_cogfabric"))
        .arg("--home")
        .arg(&home)
        .args([
            "--json",
            "task-events",
            &task,
            "--after",
            &first["cursor"].to_string(),
        ])
        .output()
        .unwrap();
    assert!(second.status.success());
    let second: serde_json::Value = serde_json::from_slice(&second.stdout).unwrap();
    assert_eq!(second["events"].as_array().unwrap().len(), 3);
    assert_eq!(second["events"][0]["payload"]["index"], 32);
    assert_eq!(second["more"], false);
    let outcome = Command::new(env!("CARGO_BIN_EXE_cogfabric"))
        .arg("--home")
        .arg(&home)
        .args([
            "--backend",
            "demo",
            "--json",
            "ask",
            "Explain ownership",
            "--mode",
            "fast",
        ])
        .output()
        .unwrap();
    // The local demo route cannot satisfy the production actor policy. The
    // non-zero CLI status is expected; the JSON result remains auditable.
    let outcome: serde_json::Value = serde_json::from_slice(&outcome.stdout).unwrap();
    assert_eq!(outcome["status"], "failed");
    assert_eq!(outcome["calls"], 0);
    let audit = Command::new(env!("CARGO_BIN_EXE_cogfabric"))
        .arg("--home")
        .arg(&home)
        .args([
            "--json",
            "inference-audit",
            outcome["task_id"].as_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(audit.status.success());
    let audit: serde_json::Value = serde_json::from_slice(&audit.stdout).unwrap();
    assert_eq!(audit["reserved_calls"], outcome["calls"]);
    assert_eq!(audit["recorded_results"], outcome["calls"]);
    assert_eq!(audit["resume_authorized"], false);
    assert!(audit["input_tokens"].is_null());
    assert_eq!(audit["remaining_inference_admission"]["calls"], 1);
    assert_eq!(
        audit["remaining_inference_admission"]["resume_authorized"],
        false
    );
    let graph = Command::new(env!("CARGO_BIN_EXE_cogfabric"))
        .arg("--home")
        .arg(&home)
        .args([
            "--json",
            "graph-audit",
            outcome["task_id"].as_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(graph.status.success());
    let graph: serde_json::Value = serde_json::from_slice(&graph.stdout).unwrap();
    assert_eq!(graph["graph_recorded"], false);
    assert_eq!(graph["resume_authorized"], false);
    let structured = "calc: 4 + 2";
    let source = store.create_task(structured, "fast").unwrap();
    store.finish_task(&source, "completed", "6").unwrap();
    store
        .publish_memory(
            &source,
            "verified_arithmetic",
            "Independently recomputed arithmetic result",
        )
        .unwrap();
    let reused = Command::new(env!("CARGO_BIN_EXE_cogfabric"))
        .arg("--home")
        .arg(&home)
        .args([
            "--backend",
            "demo",
            "--json",
            "ask",
            structured,
            "--mode",
            "fast",
        ])
        .output()
        .unwrap();
    assert!(reused.status.success());
    let reused: serde_json::Value = serde_json::from_slice(&reused.stdout).unwrap();
    assert_eq!(reused["status"], "completed");
    assert_eq!(reused["answer"], "6");
    assert_eq!(reused["calls"], 0);
    assert_eq!(reused["stop_reason"], "verified");
    drop(store);
    std::fs::remove_dir_all(home).unwrap();
}
