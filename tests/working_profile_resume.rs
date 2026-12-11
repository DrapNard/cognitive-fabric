//! Resource profiles never dispatch legacy LLM-backed cognitive roles.
use anyhow::Result;
use cogfabric::{
    backend::{Generation, InferenceBackend},
    config::Config,
    engine::{Engine, ExecutionProfile},
    resource_scheduler::{Allocation, Configuration, Settings, WorkingProfile},
    store::Store,
};
use serde_json::Value;
use std::{
    future::Future,
    pin::Pin,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
};

const QUERY: &str = r#"csp:{"variables":[{"id":"a","domain":[0,1]}],"constraints":[{"kind":"linear","terms":[{"variable":"a","coefficient":1}],"relation":"eq","rhs":1}]}"#;

struct CountCalls(AtomicUsize);
impl InferenceBackend for CountCalls {
    fn generate<'a>(
        &'a self,
        _: &'a str,
        _: &'a str,
        _: usize,
    ) -> Pin<Box<dyn Future<Output = Result<Generation>> + Send + 'a>> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Box::pin(async { anyhow::bail!("legacy cognitive LLM role was dispatched") })
    }
}

fn configuration() -> Configuration {
    let target = cogfabric::backend::ModelTarget {
        api_base: "http://127.0.0.1:1234/v1".into(),
        model: "language-fixture/v1".into(),
    };
    Configuration {
        settings: Settings {
            label: "profiled_pool".into(),
            capacity: Allocation {
                compute_slots: 2,
                host_memory_bytes: 256,
                device_memory_bytes: 256,
            },
            max_pending: 4,
            max_wait_ms: 5_000,
            max_execution_ms: 5_000,
            scheduling: None,
        },
        allocation: Allocation {
            compute_slots: 1,
            host_memory_bytes: 8,
            device_memory_bytes: 8,
        },
        residents: Vec::new(),
        working_profiles: vec![WorkingProfile {
            id: "solver_pool".into(),
            target,
            roles: vec!["solver".into()],
            allocation: Allocation {
                compute_slots: 1,
                host_memory_bytes: 32,
                device_memory_bytes: 16,
            },
        }],
        gpu_observation: None,
    }
}

#[tokio::test]
async fn collective_execution_denies_legacy_solver_before_resource_dispatch() {
    let cfg = Config {
        backend: "openai-local".into(),
        interpret_goals: false,
        resource_admission: Some(configuration()),
        ..Config::default()
    };
    let store = Arc::new(Store::in_memory().unwrap());
    let backend = Arc::new(CountCalls(AtomicUsize::new(0)));
    let outcome = Engine::with_backend(cfg, store.clone(), backend.clone())
        .run_profile(QUERY, "deep", ExecutionProfile::Collective)
        .await
        .unwrap();
    assert_eq!(outcome.status, "failed");
    assert_eq!(backend.0.load(Ordering::SeqCst), 0);
    let trace: Value = store.task(&outcome.task_id).unwrap();
    let events = trace["events"].as_array().unwrap();
    assert!(events.iter().any(|event| {
        event["kind"] == "policy"
            && event["payload"]["actor"] == "noesis"
            && event["payload"]["capability"] == "llm.generate"
            && event["payload"]["allowed"] == false
    }));
    assert!(!events.iter().any(|event| {
        matches!(
            event["kind"].as_str(),
            Some("model_dispatch" | "resource_profile_intent")
        )
    }));
}
