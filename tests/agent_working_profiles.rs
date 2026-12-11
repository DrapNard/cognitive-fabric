//! Agent cognitive roles must be denied before provider routing or inference.
use anyhow::Result;
use cogfabric::{
    agent::{AgentRuntime, ChatBackend, Completion, Turn},
    backend::{InferenceTarget, ModelTarget},
    config::Config,
    resource_scheduler::{Allocation, Configuration, Settings, WorkingProfile},
    store::Store,
};
use serde_json::json;
use std::{
    future::Future,
    pin::Pin,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
};

fn target(model: &str) -> ModelTarget {
    ModelTarget {
        api_base: "http://127.0.0.1:1/v1".into(),
        model: model.into(),
    }
}

fn configuration() -> Config {
    let allocation = Allocation {
        compute_slots: 1,
        host_memory_bytes: 20,
        device_memory_bytes: 30,
    };
    Config {
        resource_admission: Some(Configuration {
            settings: Settings {
                label: "agent.profile.fixture".into(),
                capacity: allocation,
                max_pending: 4,
                max_wait_ms: 3000,
                max_execution_ms: 3000,
                scheduling: None,
            },
            allocation,
            residents: vec![],
            gpu_observation: None,
            working_profiles: ["old", "new"]
                .into_iter()
                .map(|model| WorkingProfile {
                    id: format!("agent.{model}"),
                    target: target(model),
                    roles: vec!["solver".into()],
                    allocation,
                })
                .collect(),
        }),
        max_wall_seconds: 10,
        ..Config::default()
    }
}

fn turn() -> Turn {
    serde_json::from_value(
        json!({"messages":[{"role":"user","content":"Answer briefly"}],"max_tokens":32}),
    )
    .unwrap()
}

struct CountingBackend(AtomicUsize);

impl ChatBackend for CountingBackend {
    fn inference_target(&self) -> Result<Option<InferenceTarget>> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Ok(Some(InferenceTarget::LocalHttp(target("old"))))
    }

    fn complete<'a>(
        &'a self,
        _: &'a Turn,
        _: usize,
    ) -> Pin<Box<dyn Future<Output = Result<Completion>> + Send + 'a>> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Box::pin(async { anyhow::bail!("Cognitive provider inference must remain disabled") })
    }
}

#[tokio::test]
async fn cognitive_role_is_denied_before_backend_metadata_or_generation() {
    let store = Arc::new(Store::in_memory().unwrap());
    let backend = Arc::new(CountingBackend(AtomicUsize::new(0)));
    let runtime = AgentRuntime::with_backend(configuration(), store, backend.clone()).unwrap();
    let error = runtime
        .run_until(turn(), std::future::pending())
        .await
        .err()
        .expect("cognitive provider route must be denied");

    assert!(error.to_string().contains("Denied"));
    assert_eq!(backend.0.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn local_http_cognitive_route_is_denied_before_network_access() {
    let mut config = configuration();
    config.backend = "openai-local".into();
    config.api_base = "http://127.0.0.1:1/v1".into();
    config.model = "old".into();
    let runtime = AgentRuntime::local(config, Arc::new(Store::in_memory().unwrap())).unwrap();
    let error = runtime
        .run_until(turn(), std::future::pending())
        .await
        .err()
        .expect("cognitive provider route must be denied");

    assert!(error.to_string().contains("Denied"));
}
