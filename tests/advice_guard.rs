#![cfg(target_os = "linux")]
use cogfabric::{config::Config, reasoning::advice_guard::Settings, store::Store};
use serde_json::Value;

#[tokio::test]
async fn advice_guard_cannot_authorize_provider_cognition_across_cli_tasks() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let cfg = Config {
        home: std::env::temp_dir().join(format!("fabric-advice-cli-{}", uuid::Uuid::new_v4())),
        backend: "openai-local".into(),
        api_base: format!("http://{}/v1", listener.local_addr().unwrap()),
        interpret_goals: false,
        timeout_seconds: 1,
        advice_guard: Some(Settings {
            min_observations: 2,
            sample_size: 4,
            window_seconds: 60,
            trip_failure_basis_points: 10_000,
        }),
        ..Config::default()
    };
    cfg.save().unwrap();

    for _ in 0..3 {
        let output = tokio::time::timeout(
            std::time::Duration::from_secs(10),
            tokio::process::Command::new(env!("CARGO_BIN_EXE_cogfabric"))
                .arg("--home")
                .arg(&cfg.home)
                .args([
                    "--json",
                    "ask",
                    r#"sort:{"values":[3,2,1]}"#,
                    "--mode",
                    "deep",
                ])
                .env_clear()
                .output(),
        )
        .await
        .unwrap()
        .unwrap();
        let result: Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(result["status"], "failed");
        assert_eq!(result["calls"], 0);
        assert_eq!(result["cycles"], 0);

        let store = Store::open(&cfg.db()).unwrap();
        let trace = store.task(result["task_id"].as_str().unwrap()).unwrap();
        let events = trace["events"].as_array().unwrap();
        assert!(events
            .iter()
            .any(|event| { event["kind"] == "policy" && event["payload"]["allowed"] == false }));
        assert!(!events.iter().any(|event| event["kind"] == "model_dispatch"));
    }

    assert!(
        tokio::time::timeout(std::time::Duration::from_millis(100), listener.accept())
            .await
            .is_err()
    );
    drop(listener);
    std::fs::remove_dir_all(cfg.home).unwrap();
}
