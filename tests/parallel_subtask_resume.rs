//! Parallel subtask settings cannot authorize legacy provider-backed cognition.
use anyhow::Result;
use cogfabric::{
    backend::{Generation, InferenceBackend},
    config::Config,
    engine::{Engine, ExecutionProfile},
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
                model: "fixture".into(),
                input_tokens: Some(1),
                output_tokens: Some(1),
                elapsed_ms: 0.0,
                queue_wait_ms: Some(0.0),
                provider_metrics: None,
            })
        })
    }
}

#[tokio::test]
async fn parallel_subtask_resume_cannot_dispatch_legacy_reasoning_roles() {
    let config = Config {
        home: std::env::temp_dir().join(format!(
            "fabric-parallel-subtask-policy-{}",
            uuid::Uuid::new_v4()
        )),
        backend: "openai-local".into(),
        interpret_goals: false,
        max_calls: 10,
        max_cycles: 1,
        subtask_parallelism: Some(2),
        ..Config::default()
    };
    let provider = Arc::new(Provider(AtomicUsize::new(0)));
    let outcome = Engine::with_backend(
        config.clone(),
        Arc::new(cogfabric::store::Store::open(&config.db()).unwrap()),
        provider.clone(),
    )
    .run_profile(QUERY, "deep", ExecutionProfile::Collective)
    .await
    .unwrap();
    assert_eq!(outcome.status, "failed");
    assert_eq!(outcome.calls, 0);
    assert!(outcome.answer.contains("Denied"));
    assert_eq!(provider.0.load(Ordering::SeqCst), 0);
    let _ = std::fs::remove_dir_all(config.home);
}
