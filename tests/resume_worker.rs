//! Worker-backed task recovery cannot grant legacy provider cognition.
use cogfabric::{config::Config, engine::Engine, store::Store};
use std::sync::Arc;

#[tokio::test]
async fn worker_configuration_and_recovery_settings_do_not_authorize_llm_solver_calls() {
    let config = Config {
        home: std::env::temp_dir().join(format!(
            "fabric-resume-worker-policy-{}",
            uuid::Uuid::new_v4()
        )),
        backend: "openai-local".into(),
        interpret_goals: false,
        inference_process: true,
        max_calls: 8,
        max_cycles: 2,
        ..Config::default()
    };
    let store = Arc::new(Store::open(&config.db()).unwrap());
    let result = Engine::new(config.clone(), store.clone())
        .run("Explain bounded recovery", "deep")
        .await
        .unwrap();
    assert_eq!(result.status, "failed");
    assert_eq!(result.calls, 0);
    assert!(result.answer.contains("Denied"));
    let trace = store.task(&result.task_id).unwrap();
    assert!(!trace["events"].as_array().unwrap().iter().any(|event| {
        event["kind"] == "worker_process" || event["kind"] == "worker_process_launch"
    }));
    drop(store);
    let _ = std::fs::remove_dir_all(config.home);
}
