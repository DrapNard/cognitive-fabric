//! Legacy text-generation candidates cannot enter the native cognitive path.
use anyhow::Result;
use cogfabric::{
    backend::{Generation, InferenceBackend},
    config::Config,
    engine::Engine,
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
                text: "provider output must not be used".into(),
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
async fn client_task_cannot_restart_reasoning_through_a_legacy_provider_backend() {
    let provider = Arc::new(Provider(AtomicUsize::new(0)));
    let config = Config {
        home: std::env::temp_dir()
            .join(format!("fabric-candidate-policy-{}", uuid::Uuid::new_v4())),
        backend: "openai-local".into(),
        interpret_goals: false,
        max_calls: 16,
        max_cycles: 4,
        max_tokens: 5000,
        max_tool_calls: 8,
        ..Config::default()
    };
    let result = Engine::with_backend(
        config.clone(),
        Arc::new(cogfabric::store::Store::open(&config.db()).unwrap()),
        provider.clone(),
    )
    .run(r#"sort:{"values":[3,2,1]}"#, "deep")
    .await
    .unwrap();

    assert_eq!(result.status, "failed");
    assert!(result.answer.contains("Denied"));
    assert_eq!(result.calls, 0);
    assert_eq!(provider.0.load(Ordering::SeqCst), 0);
    let _ = std::fs::remove_dir_all(config.home);
}
