//! Finite-search and recovery settings do not grant LLM-backed cognition.
use anyhow::Result;
use cogfabric::{
    backend::{Generation, InferenceBackend},
    config::Config,
    engine::{Engine, ExecutionProfile},
    reasoning::finite_search::Settings,
    store::Store,
};
use std::{
    future::Future,
    pin::Pin,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
};

const QUERY: &str = r#"csp:{"variables":[{"id":"a","domain":[0,1]}],"constraints":[{"kind":"linear","terms":[{"variable":"a","coefficient":1}],"relation":"eq","rhs":1}]}"#;

struct Provider(AtomicUsize);

impl InferenceBackend for Provider {
    fn generate<'a>(
        &'a self,
        _: &'a str,
        _: &'a str,
        _: usize,
    ) -> Pin<Box<dyn Future<Output = Result<Generation>> + Send + 'a>> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Box::pin(async {
            Ok(Generation {
                text: r#"{"a":1}"#.into(),
                model: "fixture-provider".into(),
                input_tokens: Some(1),
                output_tokens: Some(1),
                elapsed_ms: 0.0,
                queue_wait_ms: Some(0.0),
                provider_metrics: None,
            })
        })
    }
}

fn config() -> Config {
    Config {
        home: std::env::temp_dir().join(format!(
            "fabric-finite-search-resume-policy-{}",
            uuid::Uuid::new_v4()
        )),
        backend: "openai-local".into(),
        interpret_goals: false,
        finite_search: Some(Settings { max_nodes: 1 }),
        max_calls: 8,
        max_cycles: 4,
        ..Config::default()
    }
}

#[tokio::test]
async fn finite_search_cannot_start_or_resume_provider_based_cognition() {
    let config = config();
    let provider = Arc::new(Provider(AtomicUsize::new(0)));
    let store = Arc::new(Store::open(&config.db()).unwrap());
    let result = Engine::with_backend(config.clone(), store.clone(), provider.clone())
        .run(QUERY, "fast")
        .await
        .unwrap();
    assert_eq!(result.status, "failed");
    assert_eq!(result.calls, 0);
    assert!(result.answer.contains("Denied"));
    assert_eq!(provider.0.load(Ordering::SeqCst), 0);

    let before = store.task(&result.task_id).unwrap();
    let _error = cogfabric::recovery::continuation::resume(
        store.clone(),
        &result.task_id,
        true,
        std::future::pending(),
    )
    .await
    .unwrap_err();
    assert_eq!(store.task(&result.task_id).unwrap(), before);
    assert_eq!(provider.0.load(Ordering::SeqCst), 0);
    let _ = std::fs::remove_dir_all(config.home);
}

#[tokio::test]
async fn changing_finite_search_configuration_does_not_authorize_collective_solver_calls() {
    let config = config();
    let provider = Arc::new(Provider(AtomicUsize::new(0)));
    let result = Engine::with_backend(
        config.clone(),
        Arc::new(Store::open(&config.db()).unwrap()),
        provider.clone(),
    )
    .run_profile(QUERY, "research", ExecutionProfile::Collective)
    .await
    .unwrap();
    assert_eq!(result.status, "failed");
    assert_eq!(result.calls, 0);
    assert!(result.answer.contains("Denied"));
    assert_eq!(provider.0.load(Ordering::SeqCst), 0);
    let _ = std::fs::remove_dir_all(config.home);
}
