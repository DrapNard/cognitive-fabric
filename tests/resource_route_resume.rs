//! Resource route masks cannot grant conventional LLM cognitive execution.
use cogfabric::{
    config::Config,
    engine::{Engine, ExecutionProfile},
    resource_scheduler::{Allocation, Configuration, Settings, WorkingProfile},
    store::Store,
};
use std::sync::Arc;

#[tokio::test]
async fn configured_planner_and_solver_routes_are_denied_before_provider_work() {
    let target = cogfabric::backend::ModelTarget {
        api_base: "http://127.0.0.1:9/v1".into(),
        model: "fixture".into(),
    };
    let allocation = Allocation {
        compute_slots: 1,
        host_memory_bytes: 4096,
        device_memory_bytes: 0,
    };
    let config = Config {
        home: std::env::temp_dir().join(format!(
            "fabric-resource-route-policy-{}",
            uuid::Uuid::new_v4()
        )),
        backend: "openai-local".into(),
        interpret_goals: false,
        resource_admission: Some(Configuration {
            settings: Settings {
                label: "route_pool".into(),
                capacity: allocation,
                max_pending: 2,
                max_wait_ms: 1000,
                max_execution_ms: 1000,
                scheduling: None,
            },
            allocation,
            residents: vec![],
            gpu_observation: None,
            working_profiles: vec![
                WorkingProfile {
                    id: "planner".into(),
                    target: target.clone(),
                    roles: vec!["planner".into()],
                    allocation,
                },
                WorkingProfile {
                    id: "solver".into(),
                    target,
                    roles: vec!["solver".into()],
                    allocation,
                },
            ],
        }),
        ..Config::default()
    };
    let store = Arc::new(Store::open(&config.db()).unwrap());
    let result = Engine::new(config.clone(), store.clone())
        .run_profile("Explain task routing", "deep", ExecutionProfile::Collective)
        .await
        .unwrap();
    assert_eq!(result.status, "failed");
    assert_eq!(result.calls, 0);
    assert!(result.answer.contains("Denied"));
    let trace = store.task(&result.task_id).unwrap();
    assert!(!trace["events"].as_array().unwrap().iter().any(|event| {
        event["kind"] == "resource_dispatch" || event["kind"] == "model_dispatch"
    }));
    drop(store);
    let _ = std::fs::remove_dir_all(config.home);
}
