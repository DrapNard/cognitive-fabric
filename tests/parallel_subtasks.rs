//! Parallelism configuration cannot activate provider-backed cognitive roles.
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
                text: "provider output must not run".into(),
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
async fn parallel_collective_profile_is_denied_before_any_provider_dispatch() {
    for parallelism in [None, Some(1), Some(2)] {
        let config = Config {
            home: std::env::temp_dir()
                .join(format!("fabric-parallel-policy-{}", uuid::Uuid::new_v4())),
            backend: "openai-local".into(),
            interpret_goals: false,
            max_calls: 8,
            max_cycles: 1,
            subtask_parallelism: parallelism,
            ..Config::default()
        };
        let provider = Arc::new(Provider(AtomicUsize::new(0)));
        let result = Engine::with_backend(
            config.clone(),
            Arc::new(cogfabric::store::Store::open(&config.db()).unwrap()),
            provider.clone(),
        )
        .run_profile(
            "Explain how the independent subgoals fit together",
            "deep",
            ExecutionProfile::Collective,
        )
        .await
        .unwrap();
        assert_eq!(result.status, "failed");
        assert_eq!(result.calls, 0);
        assert!(result.answer.contains("Denied"));
        assert_eq!(provider.0.load(Ordering::SeqCst), 0);
        let _ = std::fs::remove_dir_all(config.home);
    }
}
