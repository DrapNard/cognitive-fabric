use cogfabric::{
    agent::{AgentRuntime, ChatBackend, Completion, Turn},
    config::Config,
    engine::Engine,
    store::Store,
};
use cogfabric_server::{serve_until, Server};
use std::{future::Future, pin::Pin, sync::Arc};

const KEY: &str = "fixture-native-residency-token-1234567890";

struct UnusedBackend;

impl ChatBackend for UnusedBackend {
    fn complete<'a>(
        &'a self,
        _request: &'a Turn,
        _tokens: usize,
    ) -> Pin<Box<dyn Future<Output = anyhow::Result<Completion>> + Send + 'a>> {
        Box::pin(async { anyhow::bail!("chat backend is not part of this test") })
    }
}

#[tokio::test]
async fn native_residency_endpoint_is_authenticated_and_distinguishes_population_from_loaded_roles()
{
    let config = Config::default();
    let store = Arc::new(Store::in_memory().unwrap());
    let runtime =
        AgentRuntime::with_backend(config.clone(), store.clone(), Arc::new(UnusedBackend)).unwrap();
    let engine = Engine::new(config, store);
    let server = Server::new(runtime, engine, KEY).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let (stop, stopped) = tokio::sync::oneshot::channel();
    let task = tokio::spawn(serve_until(server, listener, async move {
        let _ = stopped.await;
    }));

    let unauthorized = reqwest::Client::new()
        .get(format!("{base}/v1/native-models/residency"))
        .send()
        .await
        .unwrap();
    assert_eq!(unauthorized.status(), reqwest::StatusCode::UNAUTHORIZED);

    let response = reqwest::Client::new()
        .get(format!("{base}/v1/native-models/residency"))
        .bearer_auth(KEY)
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), reqwest::StatusCode::OK);
    let snapshot: serde_json::Value = response.json().await.unwrap();
    assert_eq!(snapshot["format_version"], 1);
    assert_eq!(snapshot["registered_role_candidates"], 0);
    assert_eq!(snapshot["registered_noesis_pairs"], 0);
    assert_eq!(snapshot["resident_roles"], serde_json::json!([]));
    assert_eq!(snapshot["native_noesis_expert_cache_entries"], 0);
    assert_eq!(snapshot["native_noesis_expert_active_snapshots"], 0);
    assert_eq!(
        snapshot["native_noesis_expert_active_snapshot_weight_bytes"],
        0
    );
    assert_eq!(
        snapshot["native_noesis_expert_cache_estimated_weight_bytes"],
        0
    );
    assert_eq!(
        snapshot["native_noesis_expert_cache_weight_budget_bytes"],
        512 * 1024 * 1024_u64
    );
    assert_eq!(snapshot["physical_residency_measured"], false);
    assert_eq!(
        snapshot["host_process_memory_scope"],
        "whole_process_not_model_attributed"
    );
    let process_memory = &snapshot["host_process_memory"];
    for metric in ["rss_bytes", "lifetime_peak_rss_bytes"] {
        assert!(
            process_memory[metric].is_null()
                || process_memory[metric]
                    .as_u64()
                    .is_some_and(|value| value > 0),
            "{metric} must preserve unavailable samples or a positive byte count"
        );
    }
    assert!(snapshot["weight_size_estimator"].as_str().is_some());
    let gpu = &snapshot["whole_device_gpu_telemetry"];
    assert!(matches!(
        gpu["status"].as_str(),
        Some("sampled" | "unavailable")
    ));
    assert_eq!(gpu["scope"], "whole_device");
    assert!(!gpu["task_attributed"].as_bool().unwrap_or(true));
    if gpu["status"] == "sampled" {
        assert!(gpu["devices"]
            .as_array()
            .is_some_and(|devices| !devices.is_empty()));
    } else {
        assert!(gpu["devices"].is_null());
    }

    let _ = stop.send(());
    task.await.unwrap().unwrap();
}
