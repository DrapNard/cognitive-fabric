use cogfabric::{config::Config, store::Store};
use serde_json::Value;
use std::{fs, path::Path, process::Command};
use uuid::Uuid;

fn run(home: &Path, args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_cogfabric"))
        .arg("--home")
        .arg(home)
        .arg("--json")
        .args(args)
        .output()
        .unwrap()
}

fn success(output: std::process::Output) -> Value {
    assert!(
        output.status.success(),
        "command failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

#[test]
fn cli_publishes_searches_inspects_and_revokes_hash_only_episodes() {
    let home = std::env::temp_dir().join(format!("cgf-episode-cli-{}", Uuid::new_v4()));
    fs::create_dir(&home).unwrap();
    let cfg = Config {
        home: home.clone(),
        ..Config::default()
    };
    cfg.save().unwrap();
    let store = Store::open(&cfg.db()).unwrap();
    let task = store
        .create_task("sensitive objective body", "fast")
        .unwrap();
    store
        .event(
            &task,
            "checked_evidence",
            "fixture",
            serde_json::json!({"private":"evidence body"}),
        )
        .unwrap();
    store
        .finish_task(&task, "unverified", "sensitive result body")
        .unwrap();
    drop(store);

    let task_arg = task.as_str();
    let published = success(run(
        &home,
        &[
            "episodic-memory-publish",
            task_arg,
            "--tag",
            "navigation",
            "--tag",
            "failure-mode",
        ],
    ));
    assert_eq!(published["task_status"], "unverified");
    assert_eq!(published["task_mode"], "fast");
    assert_eq!(published["revoked"], false);
    assert!(published["objective_sha256"].as_str().unwrap().len() == 64);
    let encoded = published.to_string();
    assert!(!encoded.contains("sensitive objective body"));
    assert!(!encoded.contains("sensitive result body"));
    assert!(!encoded.contains("evidence body"));
    let id = published["id"].as_str().unwrap().to_owned();

    let found = success(run(
        &home,
        &[
            "episodic-memory-search",
            "--tag",
            "navigation",
            "--status",
            "unverified",
        ],
    ));
    assert_eq!(found.as_array().unwrap().len(), 1);
    assert_eq!(found[0]["id"], id);
    let shown = success(run(&home, &["episodic-memory-show", &id]));
    assert_eq!(shown["revoked"], false);

    success(run(
        &home,
        &["episodic-memory-revoke", &id, "--note", "operator review"],
    ));
    assert!(success(run(
        &home,
        &["episodic-memory-search", "--tag", "navigation"],
    ))
    .as_array()
    .unwrap()
    .is_empty());
    assert_eq!(
        success(run(&home, &["episodic-memory-show", &id]))["revoked"],
        true
    );
    fs::remove_dir_all(home).unwrap();
}
