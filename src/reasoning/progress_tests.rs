use super::*;
use std::{collections::VecDeque, future::Future, sync::Mutex};

const QUERY: &str = r#"csp:{"variables":[{"id":"a","domain":[0,1,2,3]},{"id":"b","domain":[0,1,2,3]},{"id":"c","domain":[0,1,2,3]}],"constraints":[{"kind":"linear","terms":[{"variable":"a","coefficient":1}],"relation":"eq","rhs":1},{"kind":"linear","terms":[{"variable":"b","coefficient":1}],"relation":"eq","rhs":1},{"kind":"linear","terms":[{"variable":"c","coefficient":1}],"relation":"eq","rhs":1}]}"#;
const FIRST: &str = r#"{"a":1,"b":0,"c":1}"#;
const SECOND: &str = r#"{"a":1,"b":2,"c":1}"#;
const THIRD: &str = r#"{"a":1,"b":3,"c":1}"#;
const GOOD: &str = r#"{"a":1,"b":1,"c":1}"#;
struct Script(Mutex<VecDeque<(&'static str, &'static str)>>);
impl InferenceBackend for Script {
    fn generate<'a>(
        &'a self,
        role: &'a str,
        _: &'a str,
        _: usize,
    ) -> std::pin::Pin<Box<dyn Future<Output = Result<Generation>> + Send + 'a>> {
        let (expected, text) = self
            .0
            .lock()
            .unwrap()
            .pop_front()
            .expect("Unexpected extra inference");
        assert_eq!(role, expected);
        Box::pin(async move {
            Ok(Generation {
                text: text.into(),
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
fn config(enabled: bool) -> Config {
    Config {
        backend: "openai-local".into(),
        interpret_goals: false,
        max_tokens: 4096,
        max_calls: 12,
        max_tool_calls: 8,
        progress_stopping: enabled.then_some(progress::Settings { plateau_cycles: 2 }),
        ..Config::default()
    }
}
fn script(answers: &[&'static str]) -> Arc<Script> {
    let mut calls = VecDeque::from([
        ("planner", "invalid graph"),
        ("explorer", "Consider constraints"),
    ]);
    calls.extend(answers.iter().map(|answer| ("solver", *answer)));
    Arc::new(Script(Mutex::new(calls)))
}
fn assessments(trace: &serde_json::Value) -> Vec<serde_json::Value> {
    trace["events"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|e| e["kind"] == "reasoning_progress")
        .map(|e| e["payload"].clone())
        .collect()
}
#[test]
fn progress_configuration_is_opt_in_strict_and_bounded() {
    let cfg = Config::default();
    let old = serde_json::to_value(&cfg).unwrap();
    assert!(old.get("progress_stopping").is_none());
    assert!(serde_json::from_value::<Config>(old)
        .unwrap()
        .progress_stopping
        .is_none());
    for value in [0, 1, 5, u32::MAX] {
        let mut cfg = config(true);
        cfg.progress_stopping.as_mut().unwrap().plateau_cycles = value;
        assert!(cfg.validate().is_err());
    }
    for value in 2..=4 {
        let mut cfg = config(true);
        cfg.progress_stopping.as_mut().unwrap().plateau_cycles = value;
        cfg.validate().unwrap();
        let restored: Config = serde_json::from_value(serde_json::to_value(&cfg).unwrap()).unwrap();
        assert_eq!(restored.progress_stopping.unwrap().plateau_cycles, value);
    }
    assert!(serde_json::from_value::<Config>(
        json!({"progress_stopping":{"plateau_cycles":2,"permissions":true}})
    )
    .is_err());
}
#[tokio::test]
async fn progress_configuration_never_grants_noesis_provider_access() {
    for enabled in [false, true] {
        let store = Arc::new(Store::in_memory().unwrap());
        let backend = script(&[FIRST, SECOND, THIRD, GOOD]);
        let outcome =
            crate::engine::Engine::with_backend(config(enabled), store.clone(), backend.clone())
                .run(QUERY, "research")
                .await
                .unwrap();
        crate::reasoning::assert_noesis_engine_denied(&store, &outcome);
        assert_eq!(backend.0.lock().unwrap().len(), 6);
        assert!(assessments(&store.task(&outcome.task_id).unwrap()).is_empty());
    }
}
#[tokio::test]
async fn progress_scoring_inputs_do_not_enable_provider_cognition() {
    for answers in [
        vec![r#"{"a":0,"b":0,"c":1}"#, FIRST, SECOND, THIRD],
        vec![FIRST, SECOND, GOOD],
        vec![FIRST, "invalid assignment", SECOND, GOOD],
    ] {
        let store = Arc::new(Store::in_memory().unwrap());
        let backend = script(&answers);
        let outcome =
            crate::engine::Engine::with_backend(config(true), store.clone(), backend.clone())
                .run(QUERY, "research")
                .await
                .unwrap();
        crate::reasoning::assert_noesis_engine_denied(&store, &outcome);
        assert_eq!(backend.0.lock().unwrap().len(), answers.len() + 2);
        assert!(assessments(&store.task(&outcome.task_id).unwrap()).is_empty());
    }
}
#[tokio::test]
async fn progress_audit_failure_does_not_bypass_provider_denial() {
    let store = Arc::new(Store::in_memory().unwrap());
    store.lock().unwrap().execute_batch("CREATE TRIGGER refuse_progress BEFORE INSERT ON events WHEN NEW.kind='reasoning_progress' BEGIN SELECT RAISE(ABORT,'audit unavailable'); END;").unwrap();
    let backend = script(&[FIRST]);
    let outcome = crate::engine::Engine::with_backend(config(true), store.clone(), backend.clone())
        .run(QUERY, "research")
        .await
        .unwrap();
    assert_eq!(outcome.status, "failed");
    assert_eq!(outcome.calls, 0);
    assert_eq!(
        store.inference_audit(&outcome.task_id).unwrap()["reserved_calls"],
        0
    );
    assert!(outcome.evidence.is_empty());
    assert_eq!(backend.0.lock().unwrap().len(), 3);
    assert!(assessments(&store.task(&outcome.task_id).unwrap()).is_empty());
}
