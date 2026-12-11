//! Legacy cognitive roles must not reach the conventional LLM backend.
use anyhow::Result;
use cogfabric::{
    backend::{Generation, InferenceBackend},
    config::Config,
    engine::Engine,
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

struct CountCalls(AtomicUsize);

impl InferenceBackend for CountCalls {
    fn generate<'a>(
        &'a self,
        _: &'a str,
        _: &'a str,
        _: usize,
    ) -> Pin<Box<dyn Future<Output = Result<Generation>> + Send + 'a>> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Box::pin(async { anyhow::bail!("legacy cognitive LLM role reached the provider") })
    }
}

#[tokio::test]
async fn structured_solver_is_denied_before_provider_call() {
    assert_legacy_cognition_is_blocked(r#"sort:{"values":[3,2,1]}"#).await;
}

#[tokio::test]
async fn prose_solver_is_denied_before_provider_call() {
    assert_legacy_cognition_is_blocked("Explain the original objective").await;
}

async fn assert_legacy_cognition_is_blocked(query: &str) {
    let cfg = Config {
        home: std::env::temp_dir().join(format!(
            "fabric-strategy-portfolio-{}",
            uuid::Uuid::new_v4()
        )),
        backend: "openai-local".into(),
        api_base: "http://127.0.0.1:1/v1".into(),
        interpret_goals: false,
        ..Config::default()
    };
    cfg.save().unwrap();
    let store = Arc::new(Store::open(&cfg.db()).unwrap());
    let backend = Arc::new(CountCalls(AtomicUsize::new(0)));
    let engine = Engine::with_backend(cfg, store.clone(), backend.clone());

    let result = engine.run(query, "research").await.unwrap();
    assert_eq!(result.status, "failed");
    assert_eq!(backend.0.load(Ordering::SeqCst), 0);

    let trace: Value = store.task(&result.task_id).unwrap();
    let denials = trace["events"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|event| event["kind"] == "policy" && event["payload"]["allowed"] == false)
        .collect::<Vec<_>>();
    assert!(!denials.is_empty(), "the blocked route must be auditable");
    assert!(denials.iter().any(|event| {
        event["payload"]["actor"] == "noesis" && event["payload"]["capability"] == "llm.generate"
    }));
}
