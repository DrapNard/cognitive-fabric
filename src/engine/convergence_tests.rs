use super::*;
use crate::backend::Generation;
use std::{collections::VecDeque, future::Future, pin::Pin, sync::Mutex};
const QUERY: &str = r#"sort:{"values":[3,2,1]}"#;
struct Script(Mutex<VecDeque<(&'static str, &'static str)>>);
impl InferenceBackend for Script {
    fn generate<'a>(
        &'a self,
        role: &'a str,
        _: &'a str,
        _: usize,
    ) -> Pin<Box<dyn Future<Output = Result<Generation>> + Send + 'a>> {
        let (expected, text) = self
            .0
            .lock()
            .unwrap()
            .pop_front()
            .expect("Unapproved extra inference");
        assert_eq!(role, expected);
        Box::pin(async move {
            Ok(Generation {
                text: text.into(),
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
fn cfg() -> Config {
    Config {
        backend: "openai-local".into(),
        interpret_goals: false,
        role_profiles: [(
            "language".into(),
            crate::config::RoleProfile {
                model: "language-fixture/v1".into(),
                temperature: 0.0,
            },
        )]
        .into(),
        max_calls: 12,
        max_cycles: 4,
        max_tokens: 3000,
        max_tool_calls: 8,
        ..Config::default()
    }
}
#[tokio::test]
async fn legacy_solver_is_denied_after_language_translation_without_accepting_candidates() {
    let store = Arc::new(Store::in_memory().unwrap());
    let backend = Arc::new(Script(Mutex::new(
        vec![(
            "interface",
            r#"{"objective":"Sort the supplied values","constraints":[],"required_capabilities":[],"clarification":null}"#,
        )]
        .into(),
    )));
    let outcome = Engine::with_backend(cfg(), store.clone(), backend.clone())
        .run_profile(QUERY, "research", ExecutionProfile::Collective)
        .await
        .unwrap();
    assert_eq!(outcome.status, "failed");
    assert_eq!(outcome.calls, 1, "the language translation remains charged");
    assert_eq!(outcome.cycles, 0);
    assert!(outcome.evidence.is_empty());
    assert_eq!(backend.0.lock().unwrap().len(), 0);
    let events = store.task(&outcome.task_id).unwrap()["events"]
        .as_array()
        .unwrap()
        .clone();
    assert!(events.iter().any(|event| event["kind"] == "policy"
        && event["payload"]["role"] == "planner"
        && event["payload"]["allowed"] == false));
    assert!(!events.iter().any(|event| matches!(
        event["kind"].as_str(),
        Some("candidate_progress" | "verification" | "escalation_intent")
    )));
    assert_eq!(
        store.task(&outcome.task_id).unwrap()["task"]["status"],
        "failed"
    );
}
#[tokio::test]
async fn recursive_profile_denies_legacy_solver_critique_and_reflection_routes() {
    let store = Arc::new(Store::in_memory().unwrap());
    let backend = Arc::new(Script(Mutex::new(
        vec![(
            "interface",
            r#"{"objective":"Explain the original objective","constraints":[],"required_capabilities":[],"clarification":null}"#,
        )]
        .into(),
    )));
    let outcome = Engine::with_backend(cfg(), store.clone(), backend.clone())
        .run_profile(
            "Explain the original objective",
            "research",
            ExecutionProfile::Recursive,
        )
        .await
        .unwrap();
    assert_eq!(outcome.status, "failed");
    assert_eq!(outcome.calls, 1);
    assert_eq!(outcome.cycles, 1);
    assert!(outcome.evidence.is_empty());
    assert!(backend.0.lock().unwrap().is_empty());
    let events = store.task(&outcome.task_id).unwrap()["events"]
        .as_array()
        .unwrap()
        .clone();
    let dispatches = events
        .iter()
        .filter(|event| event["kind"] == "model_dispatch")
        .collect::<Vec<_>>();
    assert_eq!(dispatches.len(), 1);
    assert_eq!(dispatches[0]["payload"]["role"], "interface");
    let snapshot = events
        .iter()
        .find(|event| event["kind"] == "policy_snapshot")
        .unwrap();
    assert!(!snapshot["payload"]["grants"]
        .as_array()
        .unwrap()
        .iter()
        .any(|grant| grant["capability"] == "llm.generate" && grant["actor"] != "interface"));
    assert!(!events.iter().any(|event| matches!(
        event["kind"].as_str(),
        Some("candidate_progress" | "verification" | "escalation_intent")
    )));
}
#[tokio::test]
async fn failed_language_dispatch_audit_never_contacts_provider_or_starts_cognition() {
    let store = Arc::new(Store::in_memory().unwrap());
    store.lock().unwrap().execute_batch("CREATE TRIGGER deny_model_dispatch BEFORE INSERT ON events WHEN NEW.kind='model_dispatch' BEGIN SELECT RAISE(ABORT,'audit unavailable'); END;").unwrap();
    let backend = Arc::new(Script(Mutex::new(
        vec![(
            "interface",
            r#"{"objective":"Sort the supplied values","constraints":[],"required_capabilities":[],"clarification":null}"#,
        )]
        .into(),
    )));
    let outcome = Engine::with_backend(cfg(), store.clone(), backend.clone())
        .run_profile(QUERY, "deep", ExecutionProfile::Collective)
        .await
        .unwrap();
    assert_eq!(outcome.status, "failed");
    assert_eq!(
        outcome.calls, 0,
        "an uncommitted dispatch reservation is not charged"
    );
    assert_eq!(outcome.cycles, 0);
    assert_eq!(
        backend.0.lock().unwrap().len(),
        1,
        "provider fixture remains untouched"
    );
    assert!(outcome.evidence.is_empty());
    assert!(!store.task(&outcome.task_id).unwrap()["events"]
        .as_array()
        .unwrap()
        .iter()
        .any(|e| e["kind"] == "model_dispatch"));
}
