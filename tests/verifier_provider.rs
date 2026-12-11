//! External verifier callbacks cannot revive the legacy LLM-backed solver path.
use anyhow::Result;
use cogfabric::{
    backend::{Generation, InferenceBackend},
    config::Config,
    engine::Engine,
    store::Store,
    VerificationClaim, VerificationFuture, VerificationRequest, VerifierDescriptor,
    VerifierProvider,
};
use serde_json::{json, Value};
use std::{
    future::Future,
    pin::Pin,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
};

const SORT: &str = r#"sort:{"values":[3,1,3]}"#;

struct CountCalls(AtomicUsize);

impl InferenceBackend for CountCalls {
    fn generate<'a>(
        &'a self,
        _: &'a str,
        _: &'a str,
        _: usize,
    ) -> Pin<Box<dyn Future<Output = Result<Generation>> + Send + 'a>> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Box::pin(async { anyhow::bail!("legacy reasoning LLM route was invoked") })
    }
}

struct AcceptingVerifier(AtomicUsize);

impl VerifierProvider for AcceptingVerifier {
    fn descriptor(&self) -> VerifierDescriptor {
        VerifierDescriptor {
            id: "fixture.independent_sort".into(),
            version: "1.0.0".into(),
            implementation_sha256: "a".repeat(64),
        }
    }

    fn verify(&self, _: VerificationRequest) -> VerificationFuture<'_> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Box::pin(async { Ok(VerificationClaim::accepted()) })
    }
}

fn config() -> Config {
    Config {
        home: std::env::temp_dir()
            .join(format!("fabric-verifier-boundary-{}", uuid::Uuid::new_v4())),
        backend: "openai-local".into(),
        interpret_goals: false,
        ..Config::default()
    }
}

#[test]
fn malformed_provider_descriptors_are_rejected_before_installation() {
    let cfg = config();
    let store = Arc::new(Store::open(&cfg.db()).unwrap());
    let engine = Engine::with_backend(
        cfg.clone(),
        store,
        Arc::new(CountCalls(AtomicUsize::new(0))),
    );
    let provider = AcceptingVerifier(AtomicUsize::new(0));
    let mut invalid = provider.descriptor();
    invalid.implementation_sha256 = "short".into();
    struct Invalid(AcceptingVerifier, VerifierDescriptor);
    impl VerifierProvider for Invalid {
        fn descriptor(&self) -> VerifierDescriptor {
            self.1.clone()
        }
        fn verify(&self, request: VerificationRequest) -> VerificationFuture<'_> {
            self.0.verify(request)
        }
    }
    assert!(engine
        .with_verifier_provider(Arc::new(Invalid(provider, invalid)))
        .is_err());
    let _ = std::fs::remove_dir_all(cfg.home);
}

#[tokio::test]
async fn configured_verifier_cannot_enable_legacy_structured_solver_calls() {
    assert_no_legacy_reasoning_provider_call(SORT).await;
}

#[tokio::test]
async fn configured_verifier_cannot_enable_legacy_prose_solver_calls() {
    assert_no_legacy_reasoning_provider_call("Explain the original objective").await;
}

async fn assert_no_legacy_reasoning_provider_call(query: &str) {
    let cfg = config();
    cfg.save().unwrap();
    let store = Arc::new(Store::open(&cfg.db()).unwrap());
    let inference = Arc::new(CountCalls(AtomicUsize::new(0)));
    let verifier = Arc::new(AcceptingVerifier(AtomicUsize::new(0)));
    let engine = Engine::with_backend(cfg.clone(), store.clone(), inference.clone())
        .with_verifier_provider(verifier.clone())
        .unwrap();

    let result = engine.run(query, "research").await.unwrap();
    assert_eq!(result.status, "failed");
    assert_eq!(inference.0.load(Ordering::SeqCst), 0);
    assert_eq!(verifier.0.load(Ordering::SeqCst), 0);

    let trace: Value = store.task(&result.task_id).unwrap();
    assert!(trace["events"].as_array().unwrap().iter().any(|event| {
        event["kind"] == "policy"
            && event["payload"]["actor"] == "noesis"
            && event["payload"]["capability"] == "llm.generate"
            && event["payload"]["allowed"] == false
    }));
    let _ = std::fs::remove_dir_all(cfg.home);
}

#[tokio::test]
async fn verifier_snapshots_and_results_never_authorize_task_recovery() {
    for (kind, payload) in [
        (
            "verification_provider_snapshot",
            json!({"provider":"fixture"}),
        ),
        (
            "verification_provider_intent",
            json!({"provider":"fixture"}),
        ),
        (
            "verification_provider_result",
            json!({"provider":"fixture"}),
        ),
        (
            "verification",
            json!({"provider":"fixture","verified":true}),
        ),
    ] {
        let cfg = config();
        let store = Arc::new(Store::open(&cfg.db()).unwrap());
        let task = store.create_task(SORT, "deep").unwrap();
        store.finish_task(&task, "interrupted", "").unwrap();
        let db = rusqlite::Connection::open(cfg.db()).unwrap();
        db.execute(
            "INSERT INTO events(task_id,kind,source,payload,created) VALUES(?1,?2,'security-kernel',?3,unixepoch())",
            rusqlite::params![task, kind, payload.to_string()],
        ).unwrap();
        drop(db);
        let before = store.task(&task).unwrap();
        assert!(store.recover_verified_result(&task).is_err(), "{kind}");
        assert!(
            cogfabric::recovery::continuation::preview(&store, &task).is_err(),
            "{kind}"
        );
        assert!(
            store.recover_advisory_result(&task, true).is_err(),
            "{kind}"
        );
        assert!(
            store.recover_revision_result(&task, true).is_err(),
            "{kind}"
        );
        assert_eq!(store.task(&task).unwrap(), before, "{kind}");
        let _ = std::fs::remove_dir_all(cfg.home);
    }
}

#[test]
fn malformed_or_oversized_verifier_records_fail_closed_without_mutation() {
    for payload in [
        "{\"provider\":".to_owned(),
        format!(
            "{{\"ordinary\":true,\"padding\":\"{}\"}}",
            "x".repeat(300_000)
        ),
    ] {
        let cfg = config();
        let store = Store::open(&cfg.db()).unwrap();
        let task = store.create_task(SORT, "deep").unwrap();
        store.finish_task(&task, "interrupted", "").unwrap();
        let db = rusqlite::Connection::open(cfg.db()).unwrap();
        db.execute(
            "INSERT INTO events(task_id,kind,source,payload,created) VALUES(?1,'verification','verifier-r',?2,unixepoch())",
            rusqlite::params![task, payload],
        ).unwrap();
        drop(db);
        let before = recovery_state(&cfg, &task);
        assert!(store.recover_verified_result(&task).is_err());
        assert_eq!(recovery_state(&cfg, &task), before);
        let _ = std::fs::remove_dir_all(cfg.home);
    }
}

fn recovery_state(cfg: &Config, task: &str) -> (String, i64) {
    let db = rusqlite::Connection::open(cfg.db()).unwrap();
    db.query_row(
        "SELECT status,(SELECT count(*) FROM events WHERE task_id=?1) FROM tasks WHERE id=?1",
        [task],
        |row| Ok((row.get(0)?, row.get(1)?)),
    )
    .unwrap()
}
