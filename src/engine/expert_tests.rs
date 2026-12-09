//! Registered model-backed workflow execution and lifecycle regressions.
use super::*;
use crate::{backend::Generation, models::Selection, registry};
use std::{future::Future, pin::Pin, sync::Mutex};

struct Main(Mutex<Vec<String>>);
impl InferenceBackend for Main {
    fn generate<'a>(
        &'a self,
        role: &'a str,
        prompt: &'a str,
        _: usize,
    ) -> Pin<Box<dyn Future<Output = Result<Generation>> + Send + 'a>> {
        self.0.lock().unwrap().push(prompt.into());
        Box::pin(async move {
            Ok(Generation {
                text: if role == "critic" {
                    r#"{"revise":false,"reason":"No useful revision"}"#.into()
                } else {
                    "Unverified baseline answer".into()
                },
                model: "baseline-fixture".into(),
                input_tokens: Some(10),
                output_tokens: Some(10),
                elapsed_ms: 1.0,
                queue_wait_ms: None,
                provider_metrics: None,
            })
        })
    }
}
pub(super) fn register_model(store: &Store, endpoint: &str) -> Selection {
    let path =
        std::env::temp_dir().join(format!("fabric-expert-model-{}.json", uuid::Uuid::new_v4()));
    let manifest = json!({"id":"domain.local","version":"1.0.0","model":"domain-model","api_base":endpoint,"source":"fixture","license":"CC0","context_tokens":4096,"max_output_tokens":512,"weights_sha256":null});
    std::fs::write(&path, manifest.to_string()).unwrap();
    store.register_model(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    Selection {
        id: "domain.local".into(),
        version: "1.0.0".into(),
    }
}
fn workflow(selection: &Selection) -> registry::Manifest {
    serde_json::from_value(json!({"id":"rust.model.s1","version":"1.0.0","kind":"workflow","description":"Reviewed domain advice","tags":["ownership"],"source":"fixture","license":"CC0","workflow":"Inspect ownership evidence without claiming verification","model":selection})).unwrap()
}
fn config() -> Config {
    Config {
        backend: "openai-local".into(),
        interpret_goals: false,
        max_calls: 4,
        max_cycles: 1,
        ..Config::default()
    }
}
#[test]
fn binding_activation_and_snapshots_obey_registered_model_lifecycle() {
    let store = Store::in_memory().unwrap();
    let selection = Selection {
        id: "domain.local".into(),
        version: "1.0.0".into(),
    };
    let manifest = workflow(&selection);
    registry::register(&store, &manifest).unwrap();
    assert!(registry::activate(&store, &manifest.id, &manifest.version).is_err());
    register_model(&store, "http://127.0.0.1:9/v1");
    registry::activate(&store, &manifest.id, &manifest.version).unwrap();
    let pinned = store.task_context("ownership").unwrap();
    assert_eq!(
        pinned.expert_models[&manifest.id].manifest.model,
        "domain-model"
    );
    store.set_model_enabled(&selection, false).unwrap();
    assert!(store
        .task_context("ownership")
        .unwrap()
        .expert_models
        .is_empty());
    assert!(pinned.expert_models[&manifest.id].enabled);
    assert_eq!(
        registry::health(&store).unwrap()["active"][0]["model_health"],
        "unavailable"
    );
    assert!(registry::activate(&store, &manifest.id, &manifest.version).is_err());
    let mut invalid = manifest;
    invalid.kind = "reference".into();
    invalid.workflow = None;
    assert!(invalid.validate().is_err());
}

#[test]
fn registered_llm_workflow_expert_is_not_dispatched_for_cognitive_advice() {
    let store = Arc::new(Store::in_memory().unwrap());
    let selection = register_model(&store, "http://127.0.0.1:1234/v1");
    let manifest = workflow(&selection);
    registry::register(&store, &manifest).unwrap();
    registry::activate(&store, &manifest.id, &manifest.version).unwrap();
    let cfg = config();
    assert!(cfg.model_settings("solver").is_err());
    assert!(cfg.require_role_model("solver", "domain-model").is_err());
    assert_eq!(
        crate::backend::LocalBackend(cfg)
            .inference_target("solver")
            .unwrap(),
        Some(crate::backend::InferenceTarget::Deterministic)
    );
}

#[tokio::test]
async fn unavailable_and_budget_refused_experts_do_not_consume_model_calls() {
    let store = Arc::new(Store::in_memory().unwrap());
    let selection = register_model(&store, "http://127.0.0.1:9/v1");
    let manifest = workflow(&selection);
    registry::register(&store, &manifest).unwrap();
    registry::activate(&store, &manifest.id, &manifest.version).unwrap();
    let main = Arc::new(Main(Mutex::new(Vec::new())));
    store.set_model_enabled(&selection, false).unwrap();
    let first = Engine::with_backend(config(), store.clone(), main.clone())
        .run("Explain ownership", "deep")
        .await
        .unwrap();
    assert_eq!(first.calls as usize, main.0.lock().unwrap().len());
    store.set_model_enabled(&selection, true).unwrap();
    main.0.lock().unwrap().clear();
    let mut cfg = config();
    cfg.max_calls = 2;
    let second = Engine::with_backend(cfg, store.clone(), main.clone())
        .run("Explain ownership", "deep")
        .await
        .unwrap();
    assert_eq!(second.calls as usize, main.0.lock().unwrap().len());
    assert!(store.task(&second.task_id).unwrap()["events"]
        .as_array()
        .unwrap()
        .iter()
        .any(|e| e["kind"] == "expert_dispatch" && e["payload"]["admitted"] == false));
}

#[tokio::test]
async fn frozen_corpus_cannot_restore_a_disabled_expert_model() {
    let store = Arc::new(Store::in_memory().unwrap());
    let selection = register_model(&store, "http://127.0.0.1:9/v1");
    let manifest = workflow(&selection);
    registry::register(&store, &manifest).unwrap();
    registry::activate(&store, &manifest.id, &manifest.version).unwrap();
    let frozen = Arc::new(store.freeze_corpus().unwrap());
    store.set_model_enabled(&selection, false).unwrap();
    let main = Arc::new(Main(Mutex::new(Vec::new())));
    let outcome = Engine::with_backend(config(), store.clone(), main.clone())
        .with_frozen_corpus(frozen)
        .run("Explain ownership", "deep")
        .await
        .unwrap();
    assert_eq!(outcome.calls as usize, main.0.lock().unwrap().len());
    assert!(store.task(&outcome.task_id).unwrap()["events"]
        .as_array()
        .unwrap()
        .iter()
        .any(|e| e["kind"] == "expert_dispatch" && e["payload"]["admitted"] == false));
}
#[test]
fn bound_provider_expert_is_rejected_before_cognitive_dispatch() {
    let store = Arc::new(Store::in_memory().unwrap());
    let selection = register_model(&store, "http://127.0.0.1:1234/v1");
    let manifest = workflow(&selection);
    registry::register(&store, &manifest).unwrap();
    registry::activate(&store, &manifest.id, &manifest.version).unwrap();
    let cfg = config();
    assert!(cfg.model_settings("solver").is_err());
    assert!(cfg.require_role_model("solver", "domain-model").is_err());
    assert_eq!(
        crate::backend::LocalBackend(cfg)
            .inference_target("solver")
            .unwrap(),
        Some(crate::backend::InferenceTarget::Deterministic)
    );
}

#[tokio::test]
async fn registered_workflow_prompts_are_not_used_as_cognitive_expert_models() {
    let store = Arc::new(Store::in_memory().unwrap());
    let selection = register_model(&store, "http://127.0.0.1:9/v1");
    let mut lower = workflow(&selection);
    lower.id = "aaa.workflow.s1".into();
    lower.model = None;
    lower.workflow = Some("LOWER RANK SENTINEL".into());
    let mut higher = lower.clone();
    higher.id = "zzz.workflow.s1".into();
    higher.tags.push("rust".into());
    higher.workflow = Some("HIGHER RANK SENTINEL".into());
    for manifest in [&lower, &higher] {
        registry::register(&store, manifest).unwrap();
        registry::activate(&store, &manifest.id, &manifest.version).unwrap();
    }
    let main = Arc::new(Main(Mutex::new(Vec::new())));
    let outcome = Engine::with_backend(config(), store.clone(), main.clone())
        .run("Explain Rust ownership", "deep")
        .await
        .unwrap();
    assert!(!main
        .0
        .lock()
        .unwrap()
        .iter()
        .any(|prompt| prompt.contains("LOWER RANK SENTINEL")
            || prompt.contains("HIGHER RANK SENTINEL")));
    assert_eq!(
        store.task(&outcome.task_id).unwrap()["task"]["id"],
        outcome.task_id
    );
}
