//! Native provider lifecycle is limited to the configured Language Interface model.
use cogfabric::{
    config::{Config, RoleProfile},
    engine::Engine,
    residency::lifecycle::NativeLifecyclePolicy,
    store::Store,
};
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    collections::BTreeSet,
    path::PathBuf,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

fn root() -> PathBuf {
    std::env::temp_dir().join(format!("cogfabric-native-policy-{}", uuid::Uuid::new_v4()))
}

fn config(home: PathBuf, api_base: String) -> Config {
    Config {
        home,
        backend: "openai-local".into(),
        api_base,
        model: "reasoner".into(),
        role_profiles: BTreeMap::from([(
            "language".into(),
            RoleProfile {
                model: "language-model".into(),
                temperature: 0.0,
            },
        )]),
        ..Config::default()
    }
}

fn policy(api_base: &str, models: Vec<&str>) -> serde_json::Value {
    json!({
        "format_version": 1,
        "api_base": api_base,
        "authenticate": false,
        "models": models.into_iter().map(|model| json!({"model":model,"context_length":2048})).collect::<Vec<_>>(),
        "release_after": true,
        "max_lifecycle_seconds": 20
    })
}

async fn provider_request(stream: &mut tokio::net::TcpStream) -> (String, Value) {
    let mut bytes = Vec::new();
    loop {
        if let Some(end) = bytes.windows(4).position(|part| part == b"\r\n\r\n") {
            let headers = String::from_utf8_lossy(&bytes[..end]).to_ascii_lowercase();
            let length = headers
                .lines()
                .find_map(|line| line.strip_prefix("content-length:"))
                .map(|value| value.trim().parse::<usize>().unwrap())
                .unwrap_or(0);
            if bytes.len() >= end + 4 + length {
                let head = String::from_utf8_lossy(&bytes[..end]).to_string();
                let body = if length == 0 {
                    Value::Null
                } else {
                    serde_json::from_slice(&bytes[end + 4..end + 4 + length]).unwrap()
                };
                return (head, body);
            }
        }
        let mut chunk = [0u8; 2048];
        let count = stream.read(&mut chunk).await.unwrap();
        assert!(count > 0, "provider closed before a complete HTTP request");
        bytes.extend_from_slice(&chunk[..count]);
        assert!(bytes.len() < 32768, "HTTP request exceeds fixture bounds");
    }
}

async fn respond(stream: &mut tokio::net::TcpStream, body: Value) {
    let body = body.to_string();
    let response = format!(
        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(response.as_bytes()).await.unwrap();
}

fn resident_config(
    native_base: &str,
    inference_base: &str,
    host_memory_bytes: u64,
) -> cogfabric::resource_scheduler::Configuration {
    use cogfabric::resource_scheduler::{
        Allocation, Configuration, ResidentAllocation, ResidentConsumer, Settings,
    };
    Configuration {
        settings: Settings {
            label: "native-lifecycle-test".into(),
            capacity: Allocation {
                compute_slots: 2,
                host_memory_bytes: 100,
                device_memory_bytes: 100,
            },
            max_pending: 4,
            max_wait_ms: 1000,
            max_execution_ms: 1000,
            scheduling: None,
        },
        allocation: Allocation {
            compute_slots: 1,
            host_memory_bytes: 10,
            device_memory_bytes: 10,
        },
        residents: vec![
            ResidentAllocation {
                id: "language-model-resident".into(),
                version: "1.0.0".into(),
                weights_sha256: "a".repeat(64),
                host_memory_bytes,
                device_memory_bytes: 20,
                consumers: [native_base, inference_base]
                    .into_iter()
                    .map(|api_base| ResidentConsumer {
                        api_base: api_base.into(),
                        model: "language-model".into(),
                    })
                    .collect(),
            },
            ResidentAllocation {
                id: "reasoner-resident".into(),
                version: "1.0.0".into(),
                weights_sha256: "b".repeat(64),
                host_memory_bytes: 20,
                device_memory_bytes: 20,
                consumers: vec![ResidentConsumer {
                    api_base: inference_base.into(),
                    model: "reasoner".into(),
                }],
            },
        ],
        working_profiles: Vec::new(),
        gpu_observation: None,
    }
}

#[tokio::test]
async fn ordinary_task_reuses_preloaded_receipt_and_catalog_drift_denies_before_inference() {
    let home = root();
    std::fs::create_dir_all(&home).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let native_base = format!("http://{address}/api/v1");
    let inference_base = format!("http://{address}/v1");
    let inference_calls = Arc::new(AtomicUsize::new(0));
    let load_calls = Arc::new(AtomicUsize::new(0));
    let unload_calls = Arc::new(AtomicUsize::new(0));
    let loaded_models = Arc::new(std::sync::Mutex::new(BTreeSet::new()));
    let loaded_models_server = loaded_models.clone();
    let load_models = Arc::new(std::sync::Mutex::new(BTreeSet::new()));
    let load_models_server = load_models.clone();
    let inference_seen = inference_calls.clone();
    let loads_seen = load_calls.clone();
    let unloads_seen = unload_calls.clone();
    let server = tokio::spawn(async move {
        loop {
            let (mut stream, _) = listener.accept().await.unwrap();
            let (head, body) = provider_request(&mut stream).await;
            let first = head.lines().next().unwrap_or_default();
            if first.starts_with("GET /api/v1/models ") {
                let entries = {
                    let loaded = loaded_models_server.lock().unwrap();
                    ["language-model", "reasoner"]
                        .into_iter()
                        .map(|model| {
                            let instances = if loaded.contains(model) {
                                serde_json::json!([{"id":format!("{model}-instance"),"config":{"context_length":2048}}])
                            } else {
                                serde_json::json!([])
                            };
                            serde_json::json!({"key":model,"type":"llm","loaded_instances":instances})
                        })
                        .collect::<Vec<_>>()
                };
                respond(&mut stream, serde_json::json!({"models":entries})).await;
                if unloads_seen.load(Ordering::SeqCst) > 0 {
                    break;
                }
            } else if first.starts_with("POST /api/v1/models/load ") {
                let model = body["model"].as_str().unwrap().to_owned();
                loads_seen.fetch_add(1, Ordering::SeqCst);
                load_models_server.lock().unwrap().insert(model.clone());
                loaded_models_server.lock().unwrap().insert(model.clone());
                respond(
                    &mut stream,
                    serde_json::json!({"status":"loaded","type":"llm","load_time_seconds":0.0,"instance_id":format!("{model}-instance")}),
                )
                .await;
            } else if first.starts_with("POST /api/v1/models/unload ") {
                unloads_seen.fetch_add(1, Ordering::SeqCst);
                let instance_id = body["instance_id"].as_str().unwrap().to_owned();
                let model = instance_id.strip_suffix("-instance").unwrap();
                loaded_models_server.lock().unwrap().remove(model);
                respond(&mut stream, serde_json::json!({"instance_id":instance_id})).await;
            } else if first.starts_with("POST /api/v1/chat ") {
                inference_seen.fetch_add(1, Ordering::SeqCst);
                assert!(
                    loaded_models_server
                        .lock()
                        .unwrap()
                        .contains("language-model"),
                    "inference must be backed by the preloaded instance"
                );
                respond(
                    &mut stream,
                    serde_json::json!({
                        "model_instance_id":"language-model-instance",
                        "output":[{"type":"message","content":"{\"objective\":\"Calculate the requested distance\",\"constraints\":[],\"required_capabilities\":[],\"clarification\":\"What start and end points should I use?\",\"compiled_solver_request\":null}"}]
                    }),
                )
                .await;
            } else {
                panic!("unexpected provider request: {first}");
            }
        }
    });

    let mut cfg = config(home.clone(), inference_base.clone());
    cfg.model = "cogfabric-noesis/deterministic".into();
    cfg.noesis_only = true;
    cfg.native_only_client = true;
    cfg.resource_admission = Some(resident_config(&native_base, &inference_base, 20));
    for (api_base, model) in [
        (native_base.as_str(), "language-model"),
        (inference_base.as_str(), "language-model"),
        (inference_base.as_str(), "reasoner"),
    ] {
        cfg.resource_admission
            .as_ref()
            .unwrap()
            .require_resident_target(cogfabric::backend::InferenceTarget::LocalHttp(
                cogfabric::backend::ModelTarget {
                    api_base: api_base.to_owned(),
                    model: model.to_owned(),
                },
            ))
            .unwrap_or_else(|error| panic!("missing fixture target {api_base} {model}: {error}"));
    }
    let store = Arc::new(Store::open(&cfg.db()).unwrap());
    let reservation = cfg
        .resource_admission
        .as_ref()
        .unwrap()
        .resident_reservation(cogfabric::backend::InferenceTarget::LocalHttp(
            cogfabric::backend::ModelTarget {
                api_base: native_base.clone(),
                model: "language-model".into(),
            },
        ))
        .unwrap()
        .unwrap();
    let load = cogfabric::residency::managed::load_with_gpu_and_reservation(
        &store,
        &native_base,
        false,
        "language-model",
        2048,
        None,
        true,
        Some(reservation.clone()),
    )
    .await
    .unwrap();
    assert_eq!(load["receipt"]["format_version"], 3);
    assert_eq!(
        load["receipt"]["resident_reservation"],
        serde_json::to_value(&reservation).unwrap()
    );

    let native_policy = cogfabric::residency::lifecycle::NativeLifecyclePolicy {
        format_version: 1,
        api_base: native_base.clone(),
        authenticate: false,
        models: vec![cogfabric::residency::planning::EnsureLoaded {
            model: "language-model".into(),
            context_length: 2048,
            offload_kv_cache_to_gpu: None,
        }],
        provider_parallel_slots: BTreeMap::new(),
        release_after: false,
        typed_module_worker: false,
        max_lifecycle_seconds: 30,
    };
    let engine = Engine::new(cfg.clone(), store.clone())
        .with_approved_native_lifecycle(native_policy.clone(), true)
        .unwrap();
    let outcome = engine.run("Calculate the distance", "fast").await.unwrap();
    assert_eq!(outcome.status, "needs_clarification");
    assert_eq!(load_calls.load(Ordering::SeqCst), 1);
    assert_eq!(
        *load_models.lock().unwrap(),
        BTreeSet::from(["language-model".to_owned()]),
        "task must reuse the preloaded language receipt"
    );
    assert_eq!(inference_calls.load(Ordering::SeqCst), 1);

    drop(engine);
    drop(store);
    let reopened = Arc::new(Store::open(&cfg.db()).unwrap());
    let mut drifted = cfg.clone();
    drifted.resource_admission = Some(resident_config(&native_base, &inference_base, 21));
    let drifted_engine = Engine::new(drifted, reopened.clone())
        .with_approved_native_lifecycle(native_policy, true)
        .unwrap();
    assert!(drifted_engine
        .run("Calculate the distance", "fast")
        .await
        .is_err());
    assert_eq!(
        inference_calls.load(Ordering::SeqCst),
        1,
        "catalog drift must be denied before a second inference dispatch"
    );

    drop(drifted_engine);
    drop(reopened);
    let release_store = Store::open(&cfg.db()).unwrap();
    let released = cogfabric::residency::managed::release(
        &release_store,
        &native_base,
        false,
        load["receipt"]["receipt_id"].as_str().unwrap(),
        true,
    )
    .await
    .unwrap();
    assert_eq!(released["server_confirmed"], true);
    assert_eq!(unload_calls.load(Ordering::SeqCst), 1);
    server.await.unwrap();
    drop(release_store);
    std::fs::remove_dir_all(home).unwrap();
}

#[test]
fn lifecycle_policy_accepts_only_the_explicit_language_model() {
    let root = root();
    std::fs::create_dir_all(&root).unwrap();
    let single = root.join("single.json");
    std::fs::write(
        &single,
        policy("http://127.0.0.1:1234/api/v1", vec!["language-model"]).to_string(),
    )
    .unwrap();
    let accepted = NativeLifecyclePolicy::load(&single).unwrap();
    assert_eq!(accepted.models.len(), 1);
    assert_eq!(accepted.models[0].model, "language-model");

    let multiple = root.join("multiple.json");
    std::fs::write(
        &multiple,
        policy(
            "http://127.0.0.1:1234/api/v1",
            vec!["language-model", "reasoner"],
        )
        .to_string(),
    )
    .unwrap();
    assert!(NativeLifecyclePolicy::load(&multiple).is_err());
    std::fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn pre_cancelled_native_task_creates_no_task_or_provider_lifecycle() {
    let root = root();
    let cfg = config(root.clone(), "http://127.0.0.1:1234/v1".into());
    let store = Arc::new(Store::open(&cfg.db()).unwrap());
    let policy = NativeLifecyclePolicy {
        format_version: 1,
        api_base: "http://127.0.0.1:1234/api/v1".into(),
        authenticate: false,
        models: vec![cogfabric::residency::planning::EnsureLoaded {
            model: "language-model".into(),
            context_length: 2048,
            offload_kv_cache_to_gpu: None,
        }],
        provider_parallel_slots: BTreeMap::new(),
        release_after: true,
        typed_module_worker: false,
        max_lifecycle_seconds: 20,
    };
    let engine = Engine::new(cfg.clone(), store.clone())
        .with_approved_native_lifecycle(policy, true)
        .unwrap();
    let result = engine
        .run_until("Say hello", "fast", std::future::ready(()))
        .await;
    assert!(result.is_err());
    let tasks: i64 = rusqlite::Connection::open(cfg.db())
        .unwrap()
        .query_row("SELECT count(*) FROM tasks", [], |row| row.get(0))
        .unwrap();
    assert_eq!(tasks, 0);
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn policy_configuration_drift_fails_before_task_admission() {
    let home = root();
    let cfg = config(home.clone(), "http://127.0.0.1:1234/v1".into());
    let store = Arc::new(Store::open(&cfg.db()).unwrap());
    let policy = NativeLifecyclePolicy {
        format_version: 1,
        api_base: "http://127.0.0.1:1234/api/v1".into(),
        authenticate: false,
        models: vec![cogfabric::residency::planning::EnsureLoaded {
            model: "language-model".into(),
            context_length: 2048,
            offload_kv_cache_to_gpu: None,
        }],
        provider_parallel_slots: BTreeMap::new(),
        release_after: false,
        typed_module_worker: false,
        max_lifecycle_seconds: 20,
    };
    let mut engine = Engine::new(cfg.clone(), store.clone())
        .with_approved_native_lifecycle(policy, true)
        .unwrap();
    engine.cfg.model = "changed-after-approval".into();
    assert!(engine.run("Say hello", "fast").await.is_err());
    let tasks: i64 = rusqlite::Connection::open(cfg.db())
        .unwrap()
        .query_row("SELECT count(*) FROM tasks", [], |row| row.get(0))
        .unwrap();
    assert_eq!(tasks, 0);
    let _ = std::fs::remove_dir_all(home);
}

#[test]
fn unsupported_language_route_is_rejected_by_configuration() {
    let mut cfg = config(root(), "http://127.0.0.1:1234/v1".into());
    cfg.role_profiles.remove("language");
    let policy = NativeLifecyclePolicy {
        format_version: 1,
        api_base: "http://127.0.0.1:1234/api/v1".into(),
        authenticate: false,
        models: vec![cogfabric::residency::planning::EnsureLoaded {
            model: "language-model".into(),
            context_length: 2048,
            offload_kv_cache_to_gpu: None,
        }],
        provider_parallel_slots: BTreeMap::new(),
        release_after: false,
        typed_module_worker: false,
        max_lifecycle_seconds: 20,
    };
    assert!(Engine::new(cfg, Arc::new(Store::in_memory().unwrap()))
        .with_approved_native_lifecycle(policy, true)
        .is_err());
}
