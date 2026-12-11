//! Legacy finite-search integration cannot outsource Jev cognition to an LLM.
use anyhow::Result;
use cogfabric::{
    backend::{Generation, InferenceBackend},
    config::Config,
    engine::{Engine, ExecutionProfile},
    reasoning::finite_search::Settings,
};
use std::{
    future::Future,
    pin::Pin,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
};

const CSP: &str = r#"csp:{"variables":[{"id":"a","domain":[0,1]}],"constraints":[{"kind":"linear","terms":[{"variable":"a","coefficient":1}],"relation":"eq","rhs":1}]}"#;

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
            "fabric-finite-search-policy-{}",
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
async fn finite_search_cannot_grant_a_legacy_solver_provider_call() {
    let provider = Arc::new(Provider(AtomicUsize::new(0)));
    let config = config();
    let result = Engine::with_backend(
        config.clone(),
        Arc::new(cogfabric::store::Store::open(&config.db()).unwrap()),
        provider.clone(),
    )
    .run(CSP, "fast")
    .await
    .unwrap();

    assert_eq!(result.status, "failed");
    assert_eq!(result.calls, 0);
    assert!(result.answer.contains("Denied"));
    assert_eq!(provider.0.load(Ordering::SeqCst), 0);
    let _ = std::fs::remove_dir_all(config.home);
}

#[tokio::test]
async fn cooperative_search_cannot_grant_legacy_planner_solver_or_reflection_calls() {
    let provider = Arc::new(Provider(AtomicUsize::new(0)));
    let config = config();
    let result = Engine::with_backend(
        config.clone(),
        Arc::new(cogfabric::store::Store::open(&config.db()).unwrap()),
        provider.clone(),
    )
    .run_profile(CSP, "research", ExecutionProfile::Collective)
    .await
    .unwrap();

    assert_eq!(result.status, "failed");
    assert_eq!(result.calls, 0);
    assert!(result.answer.contains("Denied"));
    assert_eq!(provider.0.load(Ordering::SeqCst), 0);
    let _ = std::fs::remove_dir_all(config.home);
}
