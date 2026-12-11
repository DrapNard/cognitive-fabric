//! Saved progress state does not grant a legacy provider solver route.
use anyhow::Result;
use cogfabric::{
    backend::{Generation, InferenceBackend},
    config::Config,
    engine::Engine,
    reasoning::progress::Settings,
};
use std::{
    future::Future,
    pin::Pin,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
};

const QUERY: &str = r#"path:{"nodes":["s","g"],"edges":[["s","g"]],"start":"s","goal":"g"}"#;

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
                text: r#"["s","g"]"#.into(),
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
async fn progress_enabled_path_tasks_are_denied_before_provider_dispatch() {
    let config = Config {
        home: std::env::temp_dir().join(format!(
            "fabric-path-progress-resume-policy-{}",
            uuid::Uuid::new_v4()
        )),
        backend: "openai-local".into(),
        interpret_goals: false,
        max_calls: 12,
        max_cycles: 4,
        progress_stopping: Some(Settings { plateau_cycles: 2 }),
        ..Config::default()
    };
    let provider = Arc::new(Provider(AtomicUsize::new(0)));
    let result = Engine::with_backend(
        config.clone(),
        Arc::new(cogfabric::store::Store::open(&config.db()).unwrap()),
        provider.clone(),
    )
    .run(QUERY, "research")
    .await
    .unwrap();
    assert_eq!(result.status, "failed");
    assert_eq!(result.calls, 0);
    assert!(result.answer.contains("Denied"));
    assert_eq!(provider.0.load(Ordering::SeqCst), 0);
    let _ = std::fs::remove_dir_all(config.home);
}
