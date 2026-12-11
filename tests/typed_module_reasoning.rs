use anyhow::{bail, Result};
use cogfabric::{
    backend::{Generation, InferenceBackend},
    config::Config,
    engine::Engine,
    fabric::modules::{Capability, Descriptor, Limits, Module, ModuleFuture, Request, Response},
    store::Store,
};
use serde_json::Value;
use std::{
    collections::BTreeMap,
    future::Future,
    path::PathBuf,
    pin::Pin,
    sync::{Arc, Mutex},
    time::Instant,
};

struct Script(&'static str);
impl InferenceBackend for Script {
    fn generate<'a>(
        &'a self,
        _: &'a str,
        _: &'a str,
        _: usize,
    ) -> Pin<Box<dyn Future<Output = Result<Generation>> + Send + 'a>> {
        Box::pin(async move {
            Ok(Generation {
                text: self.0.into(),
                model: "typed-reasoning-fixture".into(),
                input_tokens: Some(1),
                output_tokens: Some(1),
                elapsed_ms: 0.0,
                queue_wait_ms: Some(0.0),
                provider_metrics: None,
            })
        })
    }
}

struct Diagnostic {
    calls: Arc<Mutex<Vec<Capability>>>,
    claim: bool,
}
impl Module for Diagnostic {
    fn descriptor(&self) -> Descriptor {
        Descriptor {
            id: "fixture.reasoning".into(),
            version: "1.0.0".into(),
            capabilities: [
                Capability::SortingVerify,
                Capability::OrderingVerify,
                Capability::PathVerify,
                Capability::ConstraintsSolve,
            ]
            .into(),
        }
    }
    fn execute<'a>(&'a self, _: &'a str, _: Instant, request: Request) -> ModuleFuture<'a> {
        self.calls.lock().unwrap().push(request.capability());
        Box::pin(async move {
            Ok(match request {
                Request::Sort { .. } => Response::SortDiagnostic {
                    claimed_valid: self.claim,
                },
                Request::DependencyOrder { .. } => Response::OrderingDiagnostic {
                    claimed_valid: self.claim,
                },
                Request::ShortestPath { .. } => Response::PathDiagnostic {
                    claimed_valid: self.claim,
                },
                Request::FiniteDomain { .. } => Response::FiniteAssignment {
                    values: BTreeMap::from([("x".into(), 2)]),
                },
                _ => bail!("Unexpected diagnostic request"),
            })
        })
    }
}

struct Fixture {
    engine: Engine,
    store: Arc<Store>,
    calls: Arc<Mutex<Vec<Capability>>>,
    home: PathBuf,
}
impl Fixture {
    fn new(answer: &'static str, typed: bool, finite: bool, claim: bool) -> Self {
        let home = std::env::temp_dir().join(format!(
            "cogfabric-typed-reasoning-{}",
            uuid::Uuid::new_v4()
        ));
        let mut cfg = Config {
            home: home.clone(),
            backend: "openai-local".into(),
            interpret_goals: false,
            max_calls: 4,
            max_cycles: 1,
            max_tokens: 1024,
            max_tool_calls: 8,
            ..Config::default()
        };
        if finite {
            cfg.finite_search =
                Some(cogfabric::reasoning::finite_search::Settings { max_nodes: 64 });
        }
        let store = Arc::new(Store::open(&cfg.db()).unwrap());
        let engine = Engine::with_backend(cfg, store.clone(), Arc::new(Script(answer)));
        let calls = Arc::new(Mutex::new(Vec::new()));
        if typed {
            engine
                .modules
                .register(
                    Arc::new(Diagnostic {
                        calls: calls.clone(),
                        claim,
                    }),
                    Limits::default(),
                )
                .unwrap();
        }
        Self {
            engine,
            store,
            calls,
            home,
        }
    }
    fn reservations(&self, task: &str, capability: &str) -> usize {
        self.store.task(task).unwrap()["events"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|event| {
                event["kind"] == "tool_reservation" && event["payload"]["capability"] == capability
            })
            .count()
    }
    fn events(&self, task: &str) -> Vec<Value> {
        self.store.task(task).unwrap()["events"]
            .as_array()
            .unwrap()
            .clone()
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.home);
    }
}

#[tokio::test]
async fn typed_verifiers_are_not_reached_without_a_native_noesis_candidate() {
    for (query, answer, capability) in [
        (
            r#"sort:{"values":[3,1,2]}"#,
            "[1,2,3]",
            Capability::SortingVerify,
        ),
        (
            r#"order:{"nodes":["a","b"],"before":[["a","b"]]}"#,
            r#"["a","b"]"#,
            Capability::OrderingVerify,
        ),
        (
            r#"path:{"nodes":["a","b"],"edges":[["a","b"]],"start":"a","goal":"b"}"#,
            r#"["a","b"]"#,
            Capability::PathVerify,
        ),
    ] {
        let fixture = Fixture::new(answer, true, false, false);
        let outcome = fixture.engine.run(query, "fast").await.unwrap();
        assert_eq!(outcome.status, "failed");
        assert!(fixture.calls.lock().unwrap().is_empty());
        assert_eq!(
            fixture.reservations(&outcome.task_id, capability.as_str()),
            0
        );
        assert_language_only_denial(&fixture, &outcome.task_id);
    }
}

#[tokio::test]
async fn a_legacy_solver_cannot_route_a_candidate_to_a_typed_diagnostic() {
    let fixture = Fixture::new("[3,1,2]", true, false, true);
    let outcome = fixture
        .engine
        .run(r#"sort:{"values":[3,1,2]}"#, "fast")
        .await
        .unwrap();
    assert_eq!(outcome.status, "failed");
    assert!(fixture.calls.lock().unwrap().is_empty());
    assert_language_only_denial(&fixture, &outcome.task_id);
}

#[tokio::test]
async fn structured_solving_does_not_request_llm_json_in_either_mode() {
    for typed in [false, true] {
        let fixture = Fixture::new("not JSON", typed, false, true);
        let outcome = fixture
            .engine
            .run(r#"sort:{"values":[3,1,2]}"#, "fast")
            .await
            .unwrap();
        assert_eq!(outcome.status, "failed");
        assert!(fixture.calls.lock().unwrap().is_empty());
        assert_eq!(fixture.reservations(&outcome.task_id, "sorting.verify"), 0);
        assert_language_only_denial(&fixture, &outcome.task_id);
    }
}

#[tokio::test]
async fn structured_finite_search_does_not_bypass_the_language_only_boundary() {
    let query = r#"csp:{"variables":[{"id":"x","domain":[1,2]}],"constraints":[{"kind":"linear","terms":[{"variable":"x","coefficient":1}],"relation":"eq","rhs":2}]}"#;
    for finite in [false, true] {
        let fixture = Fixture::new(r#"{"x":2}"#, true, finite, true);
        let outcome = fixture.engine.run(query, "fast").await.unwrap();
        if finite {
            assert_eq!(outcome.status, "completed");
            assert_eq!(
                *fixture.calls.lock().unwrap(),
                vec![Capability::ConstraintsSolve]
            );
            assert_eq!(
                fixture.reservations(&outcome.task_id, "constraints.solve"),
                1
            );
            assert_eq!(outcome.calls, 0);
        } else {
            assert_eq!(outcome.status, "failed");
            assert!(fixture.calls.lock().unwrap().is_empty());
            assert_eq!(
                fixture.reservations(&outcome.task_id, "constraints.solve"),
                0
            );
            assert_language_only_denial(&fixture, &outcome.task_id);
        }
    }
}

fn assert_language_only_denial(fixture: &Fixture, task: &str) {
    assert!(fixture.events(task).iter().any(|event| {
        event["kind"] == "policy"
            && event["payload"]["actor"] == "noesis"
            && event["payload"]["capability"] == "llm.generate"
            && event["payload"]["allowed"] == false
    }));
}

struct ArithmeticProvider {
    id: &'static str,
    calls: Arc<std::sync::atomic::AtomicUsize>,
}
impl Module for ArithmeticProvider {
    fn descriptor(&self) -> Descriptor {
        Descriptor {
            id: self.id.into(),
            version: "1.0.0".into(),
            capabilities: [Capability::MathEvaluate].into(),
        }
    }
    fn execute<'a>(&'a self, _: &'a str, _: Instant, request: Request) -> ModuleFuture<'a> {
        self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Box::pin(async move {
            assert!(matches!(request, Request::Arithmetic { .. }));
            Ok(Response::Arithmetic { value: "42".into() })
        })
    }
}

#[tokio::test]
async fn engine_uses_an_original_alternate_provider_when_first_queue_is_full() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let fixture = Fixture::new("unused", false, false, false);
    let first_calls = Arc::new(AtomicUsize::new(0));
    let second_calls = Arc::new(AtomicUsize::new(0));
    for (id, calls) in [
        ("fixture.alpha", first_calls.clone()),
        ("fixture.beta", second_calls.clone()),
    ] {
        fixture
            .engine
            .modules
            .register(
                Arc::new(ArithmeticProvider { id, calls }),
                Limits {
                    queue_capacity: 1,
                    concurrency: 1,
                },
            )
            .unwrap();
    }
    let hold_task = fixture
        .store
        .create_task("Hold queue capacity", "fast")
        .unwrap();
    let first = fixture
        .engine
        .modules
        .pin(&hold_task, "fixture.alpha", "1.0.0")
        .unwrap();
    let held = fixture
        .engine
        .modules
        .reserve_exact(&first, Instant::now() + std::time::Duration::from_secs(10))
        .await
        .unwrap();
    let result = fixture.engine.run("calc:6*7", "fast").await.unwrap();
    drop(held);
    assert_eq!(result.status, "completed");
    assert_eq!(result.answer, "42");
    assert_eq!(result.resources.calls, 0);
    assert_eq!(first_calls.load(Ordering::SeqCst), 0);
    assert_eq!(second_calls.load(Ordering::SeqCst), 1);
    let events = fixture.events(&result.task_id);
    let snapshot = &events
        .iter()
        .find(|event| event["kind"] == "typed_module_snapshot")
        .unwrap()["payload"];
    assert_eq!(snapshot["format_version"], 5);
    assert_eq!(snapshot["modules"].as_array().unwrap().len(), 2);
    let intents = events
        .iter()
        .filter(|event| event["kind"] == "module_dispatch_intent")
        .collect::<Vec<_>>();
    assert_eq!(intents.len(), 1);
    assert_eq!(intents[0]["payload"]["module_id"], "fixture.beta");
    assert_eq!(fixture.reservations(&result.task_id, "math.evaluate"), 1);
}
