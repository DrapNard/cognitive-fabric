use super::*;
use crate::{backend::Generation, registry, store::Document};
use std::{collections::VecDeque, future::Future, pin::Pin, sync::Mutex};
const QUERY: &str = "Sort values 2 and 1";
struct Script {
    answers: Mutex<VecDeque<(&'static str, String)>>,
    mutation: Option<Arc<Store>>,
}
impl InferenceBackend for Script {
    fn generate<'a>(
        &'a self,
        role: &'a str,
        prompt: &'a str,
        _: usize,
    ) -> Pin<Box<dyn Future<Output = Result<Generation>> + Send + 'a>> {
        let (expected, text) = self
            .answers
            .lock()
            .unwrap()
            .pop_front()
            .expect("Unapproved inference");
        assert_eq!(role, expected);
        assert!(!prompt.contains("post_snapshot_sentinel"));
        if role == "interface" {
            assert!(!prompt.contains("pinned_reference_sentinel"));
            if let Some(store) = &self.mutation {
                registry::disable(store, "reference.atomic").unwrap();
                store
                    .add_document(&doc("late", "post_snapshot_sentinel"))
                    .unwrap();
            }
        }
        Box::pin(async move {
            Ok(Generation {
                text,
                model: "language-fixture/v1".into(),
                input_tokens: Some(1),
                output_tokens: Some(1),
                elapsed_ms: 0.0,
                queue_wait_ms: Some(0.0),
                provider_metrics: None,
            })
        })
    }
}
fn doc(id: &str, sentinel: &str) -> Document {
    Document {
        id: id.into(),
        skill_id: "reference.atomic".into(),
        title: "Atomic references".into(),
        body: format!("atomic {sentinel}"),
        source: "Synthetic fixture".into(),
        license: "CC0-1.0".into(),
    }
}
fn fixture() -> Arc<Store> {
    let store = Arc::new(Store::in_memory().unwrap());
    let manifest:registry::Manifest=serde_json::from_value(json!({"id":"reference.atomic","version":"1.0.0","kind":"reference","description":"Synthetic reference provider","tags":["fixture"],"capabilities":[{"id":"domain.atomic","version":"1.0.0"}],"source":"Synthetic fixture","license":"CC0-1.0"})).unwrap();
    registry::register(&store, &manifest).unwrap();
    registry::activate(&store, &manifest.id, &manifest.version).unwrap();
    store
        .add_document(&doc("original", "pinned_reference_sentinel"))
        .unwrap();
    store
}
fn cfg() -> Config {
    let mut cfg = Config::default()
        .language_network_noesis_only("language-fixture/v1".into(), 1, 1)
        .unwrap();
    cfg.max_calls = 8;
    cfg
}
fn script(mutation: Option<Arc<Store>>) -> Arc<Script> {
    Arc::new(Script {
        answers: Mutex::new(
            vec![
                (
                    "interface",
                    json!({"objective":QUERY,"constraints":[],"required_capabilities":["domain.atomic"],"clarification":null,
                        "compiled_solver_request":{"kind":"integer_sort","input":{"values":[2,1]}}}).to_string(),
                ),
                ("synthesizer", "Sorted values: 1, 2.".into()),
            ]
            .into(),
        ),
        mutation,
    })
}
#[tokio::test]
async fn capability_documents_use_the_original_snapshot_despite_live_disable_and_insert() {
    for profile in [ExecutionProfile::Full, ExecutionProfile::Experts] {
        let store = fixture();
        assert!(store.search(QUERY, None, 3).unwrap().is_empty());
        let backend = script(Some(store.clone()));
        let outcome = Engine::with_backend(cfg(), store.clone(), backend.clone())
            .run_profile(QUERY, "standard", profile)
            .await
            .unwrap();
        assert_eq!(outcome.status, "unverified");
        assert_eq!(outcome.calls, 2);
        assert_eq!(outcome.resources.tool_calls, 2);
        assert!(outcome.evidence.contains(&"document:original".into()));
        assert!(!outcome.evidence.contains(&"document:late".into()));
        assert!(backend.answers.lock().unwrap().is_empty());
        let trace = store.task(&outcome.task_id).unwrap();
        assert!(trace["events"]
            .as_array()
            .unwrap()
            .iter()
            .any(|e| e["kind"] == "capability_retrieval"
                && e["payload"]["admitted"] == true
                && e["payload"]["documents"][0]["id"] == "original"));
    }
}
#[tokio::test]
async fn preserves_the_verifier_tool_reserve_and_skips_oversized_snapshot() {
    for large in [false, true] {
        let store = fixture();
        if large {
            store.lock().unwrap().execute_batch("CREATE TABLE oversized_reference_fixture(body BLOB); INSERT INTO oversized_reference_fixture VALUES(zeroblob(64000000));").unwrap();
        }
        let query = QUERY;
        let mut cfg = cfg();
        cfg.max_tool_calls = 2;
        let backend = script(None);
        let outcome = Engine::with_backend(cfg, store.clone(), backend.clone())
            .run(query, "standard")
            .await
            .unwrap();
        assert_eq!(
            outcome.status,
            "unverified",
            "large={large}, trace={}",
            store.task(&outcome.task_id).unwrap()
        );
        assert_eq!(outcome.calls, 2);
        assert_eq!(outcome.resources.tool_calls, 1);
        assert!(!outcome.evidence.contains(&"document:original".into()));
        assert!(backend.answers.lock().unwrap().is_empty());
        let trace = store.task(&outcome.task_id).unwrap();
        let event = trace["events"]
            .as_array()
            .unwrap()
            .iter()
            .find(|e| e["kind"] == "capability_retrieval")
            .unwrap();
        assert_eq!(event["payload"]["admitted"], false);
        assert_eq!(
            event["payload"]["reason"],
            if large {
                "snapshot_unavailable"
            } else {
                "preserve_main_solver_and_verifier"
            }
        );
    }
}
#[tokio::test]
async fn retrieval_audit_failure_stops_before_solver_and_retains_search_charge() {
    for kind in ["capability_retrieval_intent", "capability_retrieval"] {
        let store = fixture();
        store.lock().unwrap().execute_batch(&format!("CREATE TRIGGER deny_reference BEFORE INSERT ON events WHEN NEW.kind='{kind}' BEGIN SELECT RAISE(ABORT,'audit unavailable'); END;")).unwrap();
        let backend = script(None);
        let outcome = Engine::with_backend(cfg(), store.clone(), backend.clone())
            .run(QUERY, "standard")
            .await
            .unwrap();
        assert_eq!(outcome.status, "failed");
        assert_eq!(outcome.calls, 1);
        assert_eq!(outcome.resources.tool_calls, 1);
        assert!(!outcome.evidence.contains(&"document:original".into()));
        assert_eq!(backend.answers.lock().unwrap().len(), 1);
    }
}

#[tokio::test]
async fn corrupt_provider_document_fails_integrity_before_entering_solver_context() {
    let store = fixture();
    store
        .lock()
        .unwrap()
        .execute(
            "UPDATE documents SET sha256=?1 WHERE id='original'",
            ["0".repeat(64)],
        )
        .unwrap();
    let backend = script(None);
    let outcome = Engine::with_backend(cfg(), store.clone(), backend.clone())
        .run(QUERY, "standard")
        .await
        .unwrap();
    assert_eq!(outcome.status, "failed");
    assert_eq!(outcome.calls, 1);
    assert_eq!(outcome.resources.tool_calls, 1);
    assert!(!outcome.evidence.contains(&"document:original".into()));
    assert_eq!(backend.answers.lock().unwrap().len(), 1);
}
