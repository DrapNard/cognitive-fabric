use super::*;
use crate::backend::Generation;
use std::{
    collections::VecDeque,
    future::Future,
    pin::Pin,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Mutex,
    },
};
const QUERY: &str = "Sort values 2 and 1";
fn intent() -> String {
    json!({"objective":QUERY,"constraints":[],"required_capabilities":[],"clarification":null,
        "compiled_solver_request":{"kind":"integer_sort","input":{"values":[2,1]}}})
    .to_string()
}
struct Script(Mutex<VecDeque<(&'static str, String)>>);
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
            .expect("Unexpected inference");
        assert_eq!(role, expected);
        Box::pin(async move { Ok(generation(text)) })
    }
}
fn generation(text: String) -> Generation {
    Generation {
        text,
        model: "language-fixture/v1".into(),
        input_tokens: Some(1),
        output_tokens: Some(1),
        elapsed_ms: 0.0,
        queue_wait_ms: Some(0.0),
        provider_metrics: None,
    }
}
fn cfg() -> Config {
    let mut cfg = Config::default()
        .language_network_noesis_only("language-fixture/v1".into(), 1, 1)
        .unwrap();
    cfg.max_calls = 8;
    cfg
}
#[tokio::test]
async fn language_boundary_admission_edges_preserve_compiled_noesis_solver() {
    for variant in 0..5 {
        let store = Arc::new(Store::in_memory().unwrap());
        let mut cfg = cfg();
        let admitted = matches!(variant, 2 | 4);
        match variant {
            0 => cfg.max_calls = 2,
            1 => cfg.max_tokens = 639,
            2 => cfg.max_tokens = 640,
            3 => cfg.max_input_bytes = 9215,
            _ => cfg.max_input_bytes = 9216,
        };
        let mut answers = VecDeque::new();
        if admitted {
            answers.push_back(("interface", intent()));
            answers.push_back(("synthesizer", "Sorted values: 1, 2.".into()));
        }
        let backend = Arc::new(Script(Mutex::new(answers)));
        let outcome = Engine::with_backend(cfg, store.clone(), backend.clone())
            .run(QUERY, "standard")
            .await
            .unwrap();
        assert_eq!(
            outcome.status,
            if admitted { "unverified" } else { "failed" },
            "variant {variant}: answer={}, trace={}",
            outcome.answer,
            store.task(&outcome.task_id).unwrap()
        );
        assert_eq!(outcome.calls, if admitted { 2 } else { 0 });
        assert_eq!(
            outcome.resources.reserved_output_tokens,
            if admitted { 256 } else { 0 }
        );
        assert!(backend.0.lock().unwrap().is_empty());
        let trace = store.task(&outcome.task_id).unwrap();
        let reservation = trace["events"]
            .as_array()
            .unwrap()
            .iter()
            .any(|e| e["kind"] == "language_boundary_reservation");
        assert_eq!(reservation, admitted, "variant {variant}");
        if admitted {
            assert!(outcome
                .evidence
                .contains(&"verified:integer_sort/v1".into()));
            assert!(outcome
                .evidence
                .contains(&"translation_semantics_not_independently_verified".into()));
        } else {
            assert!(backend.0.lock().unwrap().is_empty());
        }
    }
}
struct Pending {
    calls: AtomicUsize,
    fake_error: bool,
}
impl InferenceBackend for Pending {
    fn generate<'a>(
        &'a self,
        role: &'a str,
        _: &'a str,
        _: usize,
    ) -> Pin<Box<dyn Future<Output = Result<Generation>> + Send + 'a>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Box::pin(async move {
            if role == "interface" {
                if self.fake_error {
                    bail!("Inference timeout")
                }
                std::future::pending::<()>().await;
            }
            assert_eq!(role, "solver");
            Ok(generation("[1,2]".into()))
        })
    }
}
#[tokio::test(start_paused = true)]
async fn language_timeout_keeps_charges_and_never_falls_back_to_cognitive_llm() {
    for fake_error in [false, true] {
        let store = Arc::new(Store::in_memory().unwrap());
        let mut cfg = cfg();
        cfg.max_wall_seconds = 3;
        let backend = Arc::new(Pending {
            calls: AtomicUsize::new(0),
            fake_error,
        });
        let outcome = Engine::with_backend(cfg, store.clone(), backend.clone())
            .run(QUERY, "standard")
            .await
            .unwrap();
        assert_eq!(outcome.status, "failed");
        assert_eq!(outcome.calls, 1);
        assert_eq!(backend.calls.load(Ordering::SeqCst), 1);
        let trace = store.task(&outcome.task_id).unwrap();
        let events = trace["events"].as_array().unwrap();
        assert!(!events
            .iter()
            .any(|e| e["kind"] == "language_evidence_snapshot"));
        assert_eq!(outcome.resources.reserved_output_tokens, 128);
        assert!(outcome.resources.input_tokens.is_none());
        assert!(outcome.resources.output_tokens.is_none());
        assert!(outcome.resources.queue_wait_ms.is_none());
        assert!(!events.iter().any(|e| e["kind"] == "model_dispatch"
            && matches!(
                e["payload"]["role"].as_str(),
                Some("solver" | "planner" | "critic")
            )));
    }
}
#[tokio::test(start_paused = true)]
async fn language_boundary_audits_are_required_before_cognitive_dispatch() {
    for kind in [
        "language_boundary_reservation",
        "structured_goal",
        "language_evidence_snapshot",
    ] {
        let store = Arc::new(Store::in_memory().unwrap());
        store.lock().unwrap().execute_batch(&format!("CREATE TRIGGER deny_interpretation BEFORE INSERT ON events WHEN NEW.kind='{kind}' BEGIN SELECT RAISE(ABORT,'audit unavailable'); END;")).unwrap();
        let backend = Arc::new(Script(Mutex::new(vec![("interface", intent())].into())));
        let outcome = Engine::with_backend(cfg(), store.clone(), backend.clone())
            .run(QUERY, "standard")
            .await
            .unwrap();
        assert_eq!(outcome.status, "failed");
        assert_eq!(
            outcome.calls,
            if kind == "language_boundary_reservation" {
                0
            } else {
                1
            }
        );
        assert_eq!(
            backend.0.lock().unwrap().len(),
            if kind == "language_boundary_reservation" {
                1
            } else {
                0
            }
        );
        let trace = store.task(&outcome.task_id).unwrap();
        assert!(!trace["events"].as_array().unwrap().iter().any(|event| {
            event["kind"] == "model_dispatch"
                && matches!(
                    event["payload"]["role"].as_str(),
                    Some("solver" | "planner" | "critic" | "reflector")
                )
        }));
    }
}

#[tokio::test]
async fn advisory_context_audit_failure_prevents_solver_after_interpretation() {
    let store = Arc::new(Store::in_memory().unwrap());
    store.lock().unwrap().execute_batch("CREATE TRIGGER deny_context BEFORE INSERT ON events WHEN NEW.kind='language_evidence_snapshot' BEGIN SELECT RAISE(ABORT,'audit unavailable'); END;").unwrap();
    let backend = Arc::new(Script(Mutex::new(vec![("interface", intent())].into())));
    let outcome = Engine::with_backend(cfg(), store, backend.clone())
        .run(QUERY, "standard")
        .await
        .unwrap();
    assert_eq!(outcome.status, "failed");
    assert_eq!(outcome.calls, 1);
    assert!(backend.0.lock().unwrap().is_empty());
}
#[tokio::test]
async fn cancellation_during_interpretation_does_not_start_a_fallback_solver() {
    let store = Arc::new(Store::in_memory().unwrap());
    let backend = Arc::new(Pending {
        calls: AtomicUsize::new(0),
        fake_error: false,
    });
    let engine = Engine::with_backend(cfg(), store.clone(), backend.clone());
    let observed = backend.clone();
    let outcome = engine
        .run_until(QUERY, "standard", async move {
            while observed.calls.load(Ordering::SeqCst) == 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
    assert_eq!(outcome.status, "cancelled");
    assert_eq!(outcome.calls, 1);
    assert_eq!(backend.calls.load(Ordering::SeqCst), 1);
    assert!(!store.task(&outcome.task_id).unwrap()["events"]
        .as_array()
        .unwrap()
        .iter()
        .any(|e| e["kind"] == "model_dispatch"
            && matches!(
                e["payload"]["role"].as_str(),
                Some("solver" | "planner" | "critic")
            )));
}
