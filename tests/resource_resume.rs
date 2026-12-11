//! Resource lifecycle state cannot grant provider-backed cognitive inference.
use anyhow::Result;
use cogfabric::{
    backend::{Generation, InferenceBackend},
    config::Config,
    engine::Engine,
    resource_scheduler::{Allocation, Configuration, Settings},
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
                text: "not dispatched".into(),
                model: "fixture".into(),
                input_tokens: Some(1),
                output_tokens: Some(1),
                elapsed_ms: 0.0,
                queue_wait_ms: None,
                provider_metrics: None,
            })
        })
    }
}

#[tokio::test]
async fn configured_resource_pool_does_not_authorize_legacy_solver_inference() {
    let allocation = Allocation {
        compute_slots: 1,
        host_memory_bytes: 4096,
        device_memory_bytes: 0,
    };
    let config = Config {
        home: std::env::temp_dir().join(format!(
            "fabric-resource-resume-policy-{}",
            uuid::Uuid::new_v4()
        )),
        backend: "openai-local".into(),
        interpret_goals: false,
        resource_admission: Some(Configuration {
            settings: Settings {
                label: "test.pool".into(),
                capacity: allocation,
                max_pending: 2,
                max_wait_ms: 1000,
                max_execution_ms: 1000,
                scheduling: None,
            },
            allocation,
            residents: vec![],
            working_profiles: vec![],
            gpu_observation: None,
        }),
        ..Config::default()
    };
    let provider = Arc::new(Provider(AtomicUsize::new(0)));
    let result = Engine::with_backend(
        config.clone(),
        Arc::new(cogfabric::store::Store::open(&config.db()).unwrap()),
        provider.clone(),
    )
    .run("Explain resource admission", "deep")
    .await
    .unwrap();
    assert_eq!(result.status, "failed");
    assert_eq!(result.calls, 0);
    assert!(result.answer.contains("Denied"));
    assert_eq!(provider.0.load(Ordering::SeqCst), 0);
    let _ = std::fs::remove_dir_all(config.home);
}
