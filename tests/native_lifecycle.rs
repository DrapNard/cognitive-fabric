//! Native provider lifecycle is limited to the configured Language Interface model.
use cogfabric::{
    config::{Config, RoleProfile},
    engine::Engine,
    residency::lifecycle::NativeLifecyclePolicy,
    store::Store,
};
use serde_json::json;
use std::{collections::BTreeMap, path::PathBuf, sync::Arc};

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
