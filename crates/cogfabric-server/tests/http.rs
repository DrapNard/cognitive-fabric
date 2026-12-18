use cogfabric::{
    agent::{AgentRuntime, ChatBackend, Completion, FunctionCall, ToolCall, Turn},
    backend::{Generation, InferenceBackend},
    config::Config,
    engine::Engine,
    store::Store,
};
use cogfabric_server::{serve_until, Server, MODEL};
use serde_json::{json, Value};
use std::{
    future::Future,
    pin::Pin,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::Duration,
};
const KEY: &str = "fixture-server-token-12345678901234567890";
struct Fixture {
    calls: AtomicUsize,
    efforts: std::sync::Mutex<Vec<Option<String>>>,
    pending: bool,
    entered: tokio::sync::Notify,
    exited: AtomicUsize,
}
struct Active<'a>(&'a AtomicUsize);
impl Drop for Active<'_> {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}
impl ChatBackend for Fixture {
    fn complete<'a>(
        &'a self,
        r: &'a Turn,
        _: usize,
    ) -> Pin<Box<dyn Future<Output = anyhow::Result<Completion>> + Send + 'a>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.efforts
            .lock()
            .unwrap()
            .push(r.reasoning_effort.clone());
        self.entered.notify_one();
        Box::pin(async move {
            let _active = Active(&self.exited);
            if self.pending {
                std::future::pending::<()>().await;
            }
            let tools = !r.tools.is_empty() && r.messages.last().unwrap().role != "tool";
            Ok(Completion {
                content: if tools {
                    None
                } else {
                    Some("File content received".into())
                },
                tool_calls: if tools {
                    vec![ToolCall {
                        id: "read_1".into(),
                        kind: "function".into(),
                        function: FunctionCall {
                            name: "read".into(),
                            arguments: "{\"path\":\"fixture.txt\"}".into(),
                        },
                    }]
                } else {
                    vec![]
                },
                model: "fixture/v1".into(),
                finish_reason: if tools { "tool_calls" } else { "stop" }.into(),
                input_tokens: Some(30),
                output_tokens: Some(10),
            })
        })
    }
}
impl InferenceBackend for Fixture {
    fn generate<'a>(
        &'a self,
        _role: &'a str,
        _prompt: &'a str,
        _max_tokens: usize,
    ) -> Pin<Box<dyn Future<Output = anyhow::Result<Generation>> + Send + 'a>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.entered.notify_one();
        Box::pin(async move {
            let _active = Active(&self.exited);
            if self.pending {
                std::future::pending::<()>().await;
            }
            Ok(Generation {
                text: "Fixture answer".into(),
                model: "fixture/v1".into(),
                input_tokens: Some(1),
                output_tokens: Some(1),
                elapsed_ms: 0.0,
                queue_wait_ms: None,
                provider_metrics: None,
            })
        })
    }
}
async fn setup(
    pending: bool,
) -> (
    String,
    Arc<Store>,
    Arc<Fixture>,
    tokio::sync::oneshot::Sender<()>,
    tokio::task::JoinHandle<anyhow::Result<()>>,
) {
    let cfg = Config::default();
    let store = Arc::new(Store::in_memory().unwrap());
    let fixture = Arc::new(Fixture {
        calls: AtomicUsize::new(0),
        efforts: std::sync::Mutex::new(Vec::new()),
        pending,
        entered: tokio::sync::Notify::new(),
        exited: AtomicUsize::new(0),
    });
    let runtime = AgentRuntime::with_backend(cfg.clone(), store.clone(), fixture.clone()).unwrap();
    let server = Server::new(runtime, Engine::new(cfg, store.clone()), KEY).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let (tx, rx) = tokio::sync::oneshot::channel();
    let handle = tokio::spawn(serve_until(server, listener, async {
        let _ = rx.await;
    }));
    (base, store, fixture, tx, handle)
}

#[tokio::test]
async fn joint_developer_live_lifecycle_routes_require_authentication_and_startup_opt_in() {
    let (base, _store, _fixture, stop, handle) = setup(false).await;
    let client = reqwest::Client::new();
    let request = json!({
        "schema_version": 1,
        "expected_selection_revision": 1
    });

    let unauthorized = client
        .post(format!("{base}/v1/jev/developer/reload"))
        .json(&request)
        .send()
        .await
        .unwrap();
    assert_eq!(unauthorized.status(), reqwest::StatusCode::UNAUTHORIZED);

    let disabled = client
        .post(format!("{base}/v1/jev/developer/reload"))
        .bearer_auth(KEY)
        .json(&request)
        .send()
        .await
        .unwrap();
    assert_eq!(disabled.status(), reqwest::StatusCode::FORBIDDEN);

    let disabled_unload = client
        .post(format!("{base}/v1/jev/developer/unload"))
        .bearer_auth(KEY)
        .json(&request)
        .send()
        .await
        .unwrap();
    assert_eq!(disabled_unload.status(), reqwest::StatusCode::FORBIDDEN);

    let _ = stop.send(());
    handle.await.unwrap().unwrap();
}

async fn setup_jev() -> (
    String,
    Value,
    tokio::sync::oneshot::Sender<()>,
    tokio::task::JoinHandle<anyhow::Result<()>>,
) {
    use cogfabric::jev_model::{
        checkpoint_bytes, cpu_device, ArtifactManifest, CognitiveRole, LoadedJevArtifact,
        NoesisModel, PersistentCognitiveState, PraxisModel,
    };
    let cfg = Config::default();
    let store = Arc::new(Store::in_memory().unwrap());
    let fixture = Arc::new(Fixture {
        calls: AtomicUsize::new(0),
        efforts: std::sync::Mutex::new(Vec::new()),
        pending: false,
        entered: tokio::sync::Notify::new(),
        exited: AtomicUsize::new(0),
    });
    let runtime = AgentRuntime::with_backend(cfg.clone(), store.clone(), fixture).unwrap();

    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let root = std::env::temp_dir().join(format!("fabric-http-jev-{}-{nonce}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let device = cpu_device();
    let praxis = PraxisModel::new(3, 8, 4, 3, &device).unwrap();
    let noesis = NoesisModel::new(2, 8, 4, &device).unwrap();
    let praxis_bytes = checkpoint_bytes(&praxis).unwrap();
    let noesis_bytes = checkpoint_bytes(&noesis).unwrap();
    let praxis_manifest =
        ArtifactManifest::for_praxis("praxis.http-fixture.v1", &praxis, 1, &praxis_bytes);
    let noesis_manifest =
        ArtifactManifest::for_noesis("noesis.http-fixture.v1", &noesis, 1, &noesis_bytes);
    let praxis_path = root.join("praxis.manifest.json");
    let noesis_path = root.join("noesis.manifest.json");
    std::fs::write(&praxis_path, praxis_manifest.to_json_bytes().unwrap()).unwrap();
    std::fs::write(&noesis_path, noesis_manifest.to_json_bytes().unwrap()).unwrap();
    std::fs::write(praxis_path.with_extension("bpk"), &praxis_bytes).unwrap();
    std::fs::write(noesis_path.with_extension("bpk"), &noesis_bytes).unwrap();
    let praxis_loaded = LoadedJevArtifact::load_bytes(
        &praxis_manifest.to_json_bytes().unwrap(),
        &praxis_bytes,
        CognitiveRole::Praxis,
        device.clone(),
    )
    .unwrap();
    let noesis_loaded = LoadedJevArtifact::load_bytes(
        &noesis_manifest.to_json_bytes().unwrap(),
        &noesis_bytes,
        CognitiveRole::Noesis,
        device,
    )
    .unwrap();
    let state = PersistentCognitiveState::initialize_graph(
        &praxis_loaded,
        &noesis_loaded,
        vec!["task-a".into(), "task-b".into()],
    )
    .unwrap();
    let mut paths = std::collections::BTreeMap::new();
    paths.insert(cogfabric::jev::Role::Praxis, praxis_path);
    paths.insert(cogfabric::jev::Role::Noesis, noesis_path);
    let engine = Engine::new(cfg.clone(), store.clone())
        .with_jev_artifacts(paths, true)
        .unwrap();
    std::fs::remove_dir_all(root).unwrap();
    let server = Server::new(runtime, engine, KEY).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let (tx, rx) = tokio::sync::oneshot::channel();
    let handle = tokio::spawn(serve_until(server, listener, async {
        let _ = rx.await;
    }));
    (base, serde_json::to_value(state).unwrap(), tx, handle)
}

async fn setup_modular_jev() -> (
    String,
    Arc<Fixture>,
    Arc<Store>,
    tokio::sync::oneshot::Sender<()>,
    tokio::task::JoinHandle<anyhow::Result<()>>,
) {
    setup_modular_jev_with_store(Arc::new(Store::in_memory().unwrap())).await
}

async fn setup_modular_jev_with_store(
    store: Arc<Store>,
) -> (
    String,
    Arc<Fixture>,
    Arc<Store>,
    tokio::sync::oneshot::Sender<()>,
    tokio::task::JoinHandle<anyhow::Result<()>>,
) {
    use cogfabric::jev_model::modular_noesis::{
        ModularNoesisManifest, ModularNoesisModel, NoesisMechanism,
    };
    let cfg = Config {
        max_cycles: 16,
        ..Config::default()
    };
    let fixture = Arc::new(Fixture {
        calls: AtomicUsize::new(0),
        efforts: std::sync::Mutex::new(Vec::new()),
        pending: false,
        entered: tokio::sync::Notify::new(),
        exited: AtomicUsize::new(0),
    });
    let runtime = AgentRuntime::with_backend(cfg.clone(), store.clone(), fixture.clone()).unwrap();
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let root = std::env::temp_dir().join(format!(
        "fabric-http-modular-jev-{}-{nonce}",
        std::process::id()
    ));
    std::fs::create_dir_all(&root).unwrap();
    let device = cogfabric::jev_model::cpu_device();
    let model = ModularNoesisModel::new(NoesisMechanism::Critic, 3, 2, 12, 4, 5, &device).unwrap();
    let checkpoint = cogfabric::jev_model::checkpoint_bytes(&model).unwrap();
    let manifest = ModularNoesisManifest::for_model(
        "noesis.http-critic-fixture.v1",
        NoesisMechanism::Critic,
        &model,
        1,
        &checkpoint,
    );
    let path = root.join("critic.manifest.json");
    std::fs::write(&path, manifest.to_json_bytes().unwrap()).unwrap();
    std::fs::write(path.with_extension("bpk"), checkpoint).unwrap();
    let mut artifacts = std::collections::BTreeMap::new();
    artifacts.insert(NoesisMechanism::Critic, path);
    let engine = Engine::new(cfg, store.clone())
        .with_modular_noesis_artifacts(artifacts, true)
        .unwrap();
    std::fs::remove_dir_all(root).unwrap();
    let server = Server::new(runtime, engine, KEY).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let (tx, rx) = tokio::sync::oneshot::channel();
    let handle = tokio::spawn(serve_until(server, listener, async {
        let _ = rx.await;
    }));
    (base, fixture, store, tx, handle)
}

async fn setup_modular_jev_pair() -> (
    String,
    Value,
    Arc<Store>,
    tokio::sync::oneshot::Sender<()>,
    tokio::task::JoinHandle<anyhow::Result<()>>,
) {
    setup_modular_jev_pair_with_store(Arc::new(Store::in_memory().unwrap())).await
}

async fn setup_modular_jev_pair_with_store(
    store: Arc<Store>,
) -> (
    String,
    Value,
    Arc<Store>,
    tokio::sync::oneshot::Sender<()>,
    tokio::task::JoinHandle<anyhow::Result<()>>,
) {
    use cogfabric::jev_model::modular_noesis::{
        ModularNoesisManifest, ModularNoesisModel, ModularNoesisPairContract, NoesisMechanism,
    };
    static NEXT_FIXTURE_ID: AtomicUsize = AtomicUsize::new(0);
    let cfg = Config {
        max_cycles: 16,
        ..Config::default()
    };
    let fixture = Arc::new(Fixture {
        calls: AtomicUsize::new(0),
        efforts: std::sync::Mutex::new(Vec::new()),
        pending: false,
        entered: tokio::sync::Notify::new(),
        exited: AtomicUsize::new(0),
    });
    let runtime = AgentRuntime::with_backend(cfg.clone(), store.clone(), fixture).unwrap();
    let nonce = NEXT_FIXTURE_ID.fetch_add(1, Ordering::SeqCst);
    let root = std::env::temp_dir().join(format!(
        "fabric-http-modular-jev-pair-{}-{nonce}",
        std::process::id()
    ));
    std::fs::create_dir_all(&root).unwrap();
    let device = cogfabric::jev_model::cpu_device();
    let mut artifacts = std::collections::BTreeMap::new();
    let mut manifests = std::collections::BTreeMap::new();
    for (mechanism, model_id) in [
        (NoesisMechanism::Solver, "noesis.http-pair-solver.v1"),
        (NoesisMechanism::Critic, "noesis.http-pair-critic.v1"),
    ] {
        let model = ModularNoesisModel::new(mechanism, 3, 2, 12, 4, 5, &device).unwrap();
        let checkpoint = cogfabric::jev_model::checkpoint_bytes(&model).unwrap();
        let manifest =
            ModularNoesisManifest::for_model(model_id, mechanism, &model, 1, &checkpoint);
        let path = root.join(format!("{}.manifest.json", mechanism.canonical_name()));
        std::fs::write(&path, manifest.to_json_bytes().unwrap()).unwrap();
        std::fs::write(path.with_extension("bpk"), checkpoint).unwrap();
        artifacts.insert(mechanism, path);
        manifests.insert(mechanism, manifest);
    }
    let contract = ModularNoesisPairContract::solver_to_critic(
        manifests.get(&NoesisMechanism::Solver).unwrap(),
        manifests.get(&NoesisMechanism::Critic).unwrap(),
        &"a".repeat(64),
    )
    .unwrap();
    let engine = Engine::new(cfg, store.clone())
        .with_modular_noesis_artifacts(artifacts, true)
        .unwrap();
    std::fs::remove_dir_all(root).unwrap();
    let server = Server::new(runtime, engine, KEY).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let (tx, rx) = tokio::sync::oneshot::channel();
    let handle = tokio::spawn(serve_until(server, listener, async {
        let _ = rx.await;
    }));
    (
        base,
        serde_json::to_value(contract).unwrap(),
        store,
        tx,
        handle,
    )
}

fn modular_noesis_body(state: Option<Value>) -> Value {
    let mut body = json!({
        "schema_version": 1,
        "mechanism": "critic",
        "input": {
            "schema_version": 2,
            "observation_features": [0.1, 0.2, 0.3, -0.1, -0.2, -0.3],
            "candidate_hypothesis": {
                "id": "candidate.http.1",
                "values": [{"type":"integer_vector","value":[0,1]}],
                "confidence": 0.5,
                "origin": "solver"
            },
            "candidate_features": [0.0, 1.0, 1.0, 0.0]
        },
        "entity_ids": ["entity-a", "entity-b"],
        "attention_mask": [1,1,1,1],
        "peer_message": [0.0,0.0,0.0,0.0],
        "max_steps": 2,
        "halt_threshold": 1.0,
        "stream": false
    });
    if let Some(state) = state {
        body["state"] = state;
    }
    body
}

#[tokio::test]
async fn modular_noesis_http_loads_critic_and_resumes_hash_bound_state() {
    let (base, fixture, _store, stop, handle) = setup_modular_jev().await;
    let client = reqwest::Client::new();
    let url = format!("{base}/v1/jev/noesis-step");
    let unauthorized = client
        .post(&url)
        .json(&modular_noesis_body(None))
        .send()
        .await
        .unwrap();
    assert_eq!(unauthorized.status(), reqwest::StatusCode::UNAUTHORIZED);
    let mut missing_candidate = modular_noesis_body(None);
    missing_candidate["input"]
        .as_object_mut()
        .unwrap()
        .remove("candidate_hypothesis");
    let rejected = client
        .post(&url)
        .bearer_auth(KEY)
        .json(&missing_candidate)
        .send()
        .await
        .unwrap();
    assert_eq!(rejected.status(), reqwest::StatusCode::UNPROCESSABLE_ENTITY);
    let first = client
        .post(&url)
        .bearer_auth(KEY)
        .json(&modular_noesis_body(None))
        .send()
        .await
        .unwrap();
    assert!(first.status().is_success());
    let first: Value = first.json().await.unwrap();
    assert_eq!(first["schema_version"], 1);
    assert_eq!(first["mechanism"], "critic");
    assert_eq!(first["status"], "unverified");
    assert_eq!(first["verified"], false);
    assert_eq!(first["state"]["cycle"], 2);
    assert_eq!(first["diagnosis_logits"].as_array().unwrap().len(), 2);

    let second = client
        .post(&url)
        .bearer_auth(KEY)
        .json(&modular_noesis_body(Some(first["state"].clone())))
        .send()
        .await
        .unwrap();
    assert!(second.status().is_success());
    let second: Value = second.json().await.unwrap();
    assert_eq!(second["state"]["cycle"], 4);

    let created = client
        .post(format!("{base}/v1/jev/noesis-sessions"))
        .bearer_auth(KEY)
        .json(
            &json!({"schema_version":1,"mechanism":"critic","entity_ids":["entity-a","entity-b"]}),
        )
        .send()
        .await
        .unwrap();
    assert_eq!(created.status(), reqwest::StatusCode::CREATED);
    let created: Value = created.json().await.unwrap();
    let session_id = created["session"]["id"].as_str().unwrap();
    let step_body = json!({
        "schema_version":1,
        "mechanism":"critic",
        "input":modular_noesis_body(None)["input"],
        "attention_mask":[1,1,1,1],
        "peer_message":[0.0,0.0,0.0,0.0],
        "max_steps":2,
        "halt_threshold":1.0
    });
    let session_url = format!("{base}/v1/jev/noesis-sessions/{session_id}/step");
    let session_step = client
        .post(&session_url)
        .bearer_auth(KEY)
        .json(&step_body)
        .send()
        .await
        .unwrap();
    assert_eq!(session_step.status(), reqwest::StatusCode::OK);
    let session_step: Value = session_step.json().await.unwrap();
    assert_eq!(session_step["session"]["steps"], 1);
    assert_eq!(session_step["session"]["cycle"], 2);
    let resumed = client
        .post(&session_url)
        .bearer_auth(KEY)
        .json(&step_body)
        .send()
        .await
        .unwrap();
    assert_eq!(resumed.status(), reqwest::StatusCode::OK);
    let resumed: Value = resumed.json().await.unwrap();
    assert_eq!(resumed["session"]["steps"], 2);
    assert_eq!(resumed["session"]["cycle"], 4);
    let closed = client
        .post(format!("{base}/v1/jev/noesis-sessions/{session_id}/close"))
        .bearer_auth(KEY)
        .send()
        .await
        .unwrap();
    assert_eq!(closed.status(), reqwest::StatusCode::OK);
    let after_close = client
        .post(&session_url)
        .bearer_auth(KEY)
        .json(&step_body)
        .send()
        .await
        .unwrap();
    assert_eq!(after_close.status(), reqwest::StatusCode::CONFLICT);
    let disabled_reload = client
        .post(format!("{base}/v1/jev/noesis/reload"))
        .bearer_auth(KEY)
        .json(&json!({"schema_version":1,"capability":"research.critic.s1","mechanism":"critic","expected_selection_revision":1}))
        .send()
        .await
        .unwrap();
    assert_eq!(disabled_reload.status(), reqwest::StatusCode::FORBIDDEN);
    let disabled_unload = client
        .post(format!("{base}/v1/jev/praxis/unload"))
        .bearer_auth(KEY)
        .json(&json!({"schema_version":1,"capability":"research.praxis.s1","expected_selection_revision":1}))
        .send()
        .await
        .unwrap();
    assert_eq!(disabled_unload.status(), reqwest::StatusCode::FORBIDDEN);
    let disabled_unload = client
        .post(format!("{base}/v1/jev/noesis/unload"))
        .bearer_auth(KEY)
        .json(&json!({"schema_version":1,"capability":"research.critic.s1","mechanism":"critic","expected_selection_revision":1}))
        .send()
        .await
        .unwrap();
    assert_eq!(disabled_unload.status(), reqwest::StatusCode::FORBIDDEN);
    assert_eq!(fixture.calls.load(Ordering::SeqCst), 0);
    let _ = stop.send(());
    handle.await.unwrap().unwrap();
}

#[tokio::test]
async fn noesis_session_client_disconnect_interrupts_the_claimed_session() {
    use cogfabric::store::noesis_sessions::NoesisSession;

    let root = std::env::temp_dir().join(format!(
        "noesis-disconnect-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir(&root).unwrap();
    let database = root.join("fabric.sqlite3");
    let store = Arc::new(Store::open(&database).unwrap());
    let (base, _fixture, store, stop, handle) = setup_modular_jev_with_store(store).await;
    let client = reqwest::Client::builder()
        .pool_max_idle_per_host(0)
        .build()
        .unwrap();
    let entity_ids: Vec<String> = (0..64).map(|index| format!("entity-{index}")).collect();
    let created = client
        .post(format!("{base}/v1/jev/noesis-sessions"))
        .bearer_auth(KEY)
        .json(&json!({"schema_version":1,"mechanism":"critic","entity_ids":entity_ids}))
        .send()
        .await
        .unwrap();
    assert_eq!(created.status(), reqwest::StatusCode::CREATED);
    let created: Value = created.json().await.unwrap();
    let session: NoesisSession = serde_json::from_value(created["session"].clone()).unwrap();
    let step_url = format!("{base}/v1/jev/noesis-sessions/{}/step", session.id);
    let step_body = json!({
        "schema_version":1,
        "mechanism":"critic",
        "input":{
            "schema_version":2,
            "observation_features":vec![0.1f32;64 * 3],
            "candidate_features":vec![0.5f32;64 * 2],
            "candidate_hypothesis":{
                "id":"candidate.http.noesis.disconnect",
                "values":[{"type":"integer_vector","value":[0,1]}],
                "confidence":0.5,
                "origin":"solver"
            }
        },
        "attention_mask":vec![1u8;64 * 64],
        "peer_message":vec![0.0f32;4],
        "max_steps":16,
        "halt_threshold":1.0
    });
    let pending = tokio::spawn(async move {
        client
            .post(step_url)
            .bearer_auth(KEY)
            .json(&step_body)
            .send()
            .await
    });
    let status_connection = rusqlite::Connection::open_with_flags(
        &database,
        rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY,
    )
    .unwrap();
    let claimed_status = tokio::time::timeout(Duration::from_secs(3), async {
        loop {
            let status: String = status_connection
                .query_row(
                    "SELECT status FROM noesis_sessions WHERE id=?1",
                    [&session.id],
                    |row| row.get(0),
                )
                .unwrap();
            if status != "active" {
                break status;
            }
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("HTTP request must claim the Noesis session before disconnect");
    assert_eq!(claimed_status, "running");
    assert!(!pending.is_finished());
    pending.abort();
    let _ = pending.await;

    tokio::time::timeout(Duration::from_secs(3), async {
        loop {
            let status: String = status_connection
                .query_row(
                    "SELECT status FROM noesis_sessions WHERE id=?1",
                    [&session.id],
                    |row| row.get(0),
                )
                .unwrap();
            if status == "interrupted" {
                break;
            }
            assert_eq!(
                status, "running",
                "disconnected session was not interrupted"
            );
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("dropped handler must interrupt the Noesis session");

    let mut stale_state = session.state.clone();
    stale_state.cycle = 1;
    assert!(store
        .finish_noesis_session_step(&session, stale_state)
        .is_err());
    let _ = stop.send(());
    handle.await.unwrap().unwrap();
    std::fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn modular_noesis_pair_http_requires_auth_and_returns_unverified_composed_step() {
    let (base, contract, _store, stop, handle) = setup_modular_jev_pair().await;
    let contract_hash =
        cogfabric::jev_model::modular_noesis::ModularNoesisPairContract::from_json_bytes(
            &serde_json::to_vec(&contract).unwrap(),
        )
        .unwrap()
        .contract_sha256()
        .unwrap();
    let client = reqwest::Client::new();
    let url = format!("{base}/v1/jev/noesis-pair-step");
    let body = json!({
        "schema_version": 1,
        "contract": contract,
        "solver_input": {
            "schema_version": 2,
            "observation_features": [0.1,0.2,0.3,-0.1,-0.2,-0.3],
            "candidate_features": [0.0,0.0,0.0,0.0],
            "candidate_hypothesis": null
        },
        "critic_input": {
            "schema_version": 2,
            "observation_features": [0.1,0.2,0.3,-0.1,-0.2,-0.3],
            "candidate_features": [0.0,1.0,1.0,0.0],
            "candidate_hypothesis": {
                "id": "candidate.http.pair",
                "values": [{"type":"integer_vector","value":[0,1]}],
                "confidence": 0.5,
                "origin": "solver"
            }
        },
        "entity_ids": ["entity-a", "entity-b"],
        "attention_mask": [1,1,1,1],
        "max_steps": 2,
        "halt_threshold": 1.0,
        "stream": false
    });
    let unauthorized = client.post(&url).json(&body).send().await.unwrap();
    assert_eq!(unauthorized.status(), reqwest::StatusCode::UNAUTHORIZED);
    let mut leaked_candidate = body.clone();
    leaked_candidate["solver_input"]["candidate_features"] = json!([1.0, 0.0, 0.0, 1.0]);
    leaked_candidate["solver_input"]["candidate_hypothesis"] =
        body["critic_input"]["candidate_hypothesis"].clone();
    let rejected = client
        .post(&url)
        .bearer_auth(KEY)
        .json(&leaked_candidate)
        .send()
        .await
        .unwrap();
    assert_eq!(rejected.status(), reqwest::StatusCode::UNPROCESSABLE_ENTITY);
    let response = client
        .post(&url)
        .bearer_auth(KEY)
        .json(&body)
        .send()
        .await
        .unwrap();
    assert!(response.status().is_success());
    let response: Value = response.json().await.unwrap();
    assert_eq!(response["schema_version"], 1);
    assert_eq!(response["pair_contract_sha256"], contract_hash);
    assert_eq!(response["status"], "unverified");
    assert_eq!(response["verified"], false);
    assert_eq!(response["solver"]["mechanism"], "solver");
    assert_eq!(response["critic"]["mechanism"], "critic");
    assert_eq!(response["solver"]["status"], "unverified");
    assert_eq!(response["critic"]["status"], "unverified");
    assert_eq!(
        response["solver"]["next_peer_message"]
            .as_array()
            .unwrap()
            .len(),
        4
    );
    let mut streamed_body = body;
    streamed_body["stream"] = json!(true);
    let streamed = client
        .post(&url)
        .bearer_auth(KEY)
        .json(&streamed_body)
        .send()
        .await
        .unwrap();
    assert!(streamed.status().is_success());
    let streamed_text = streamed.text().await.unwrap();
    assert!(streamed_text.contains("data: [DONE]"));
    assert!(streamed_text.contains("\"status\":\"unverified\""));
    let _ = stop.send(());
    handle.await.unwrap().unwrap();
}

#[tokio::test]
async fn modular_noesis_pair_http_persists_both_role_states_and_closes_session() {
    let (base, contract, _store, stop, handle) = setup_modular_jev_pair().await;
    let client = reqwest::Client::new();
    let create_url = format!("{base}/v1/jev/noesis-pair-sessions");
    let create_body = json!({
        "schema_version": 1,
        "contract": contract,
        "entity_ids": ["entity-a", "entity-b"]
    });
    let unauthorized = client
        .post(&create_url)
        .json(&create_body)
        .send()
        .await
        .unwrap();
    assert_eq!(unauthorized.status(), reqwest::StatusCode::UNAUTHORIZED);
    let created = client
        .post(&create_url)
        .bearer_auth(KEY)
        .json(&create_body)
        .send()
        .await
        .unwrap();
    assert_eq!(created.status(), reqwest::StatusCode::CREATED);
    let created: Value = created.json().await.unwrap();
    let session_id = created["session"]["id"].as_str().unwrap().to_string();
    assert_eq!(created["session"]["status"], "active");
    assert_eq!(created["session"]["solver_state"]["mechanism"], "solver");
    assert_eq!(created["session"]["critic_state"]["mechanism"], "critic");

    let step_url = format!("{base}/v1/jev/noesis-pair-sessions/{session_id}/step");
    let step_body = json!({
        "schema_version": 1,
        "contract": create_body["contract"],
        "solver_input": {
            "schema_version": 2,
            "observation_features": [0.1,0.2,0.3,-0.1,-0.2,-0.3],
            "candidate_features": [0.0,0.0,0.0,0.0],
            "candidate_hypothesis": null
        },
        "critic_input": {
            "schema_version": 2,
            "observation_features": [0.1,0.2,0.3,-0.1,-0.2,-0.3],
            "candidate_features": [0.0,1.0,1.0,0.0],
            "candidate_hypothesis": {
                "id": "candidate.http.pair.session",
                "values": [{"type":"integer_vector","value":[0,1]}],
                "confidence": 0.5,
                "origin": "solver"
            }
        },
        "attention_mask": [1,1,1,1],
        "max_steps": 2,
        "halt_threshold": 1.0
    });
    let stepped = client
        .post(&step_url)
        .bearer_auth(KEY)
        .json(&step_body)
        .send()
        .await
        .unwrap();
    assert!(stepped.status().is_success());
    let stepped: Value = stepped.json().await.unwrap();
    assert_eq!(stepped["result"]["verified"], false);
    assert_eq!(stepped["session"]["steps"], 1);
    assert_eq!(
        stepped["session"]["solver_state"]["cycle"],
        stepped["session"]["critic_state"]["cycle"]
    );
    let close_url = format!("{base}/v1/jev/noesis-pair-sessions/{session_id}/close");
    let closed = client
        .post(&close_url)
        .bearer_auth(KEY)
        .send()
        .await
        .unwrap();
    assert!(closed.status().is_success());
    let after_close = client
        .post(&step_url)
        .bearer_auth(KEY)
        .json(&step_body)
        .send()
        .await
        .unwrap();
    assert_eq!(after_close.status(), reqwest::StatusCode::CONFLICT);

    let failed_session = client
        .post(&create_url)
        .bearer_auth(KEY)
        .json(&create_body)
        .send()
        .await
        .unwrap();
    assert_eq!(failed_session.status(), reqwest::StatusCode::CREATED);
    let failed_session: Value = failed_session.json().await.unwrap();
    let failed_id = failed_session["session"]["id"].as_str().unwrap();
    let failed_step_url = format!("{base}/v1/jev/noesis-pair-sessions/{failed_id}/step");
    let mut invalid_step = step_body;
    invalid_step["max_steps"] = json!(0);
    let failure = client
        .post(&failed_step_url)
        .bearer_auth(KEY)
        .json(&invalid_step)
        .send()
        .await
        .unwrap();
    assert_eq!(failure.status(), reqwest::StatusCode::UNPROCESSABLE_ENTITY);
    let retry = client
        .post(&failed_step_url)
        .bearer_auth(KEY)
        .json(&invalid_step)
        .send()
        .await
        .unwrap();
    assert_eq!(retry.status(), reqwest::StatusCode::CONFLICT);
    let _ = stop.send(());
    handle.await.unwrap().unwrap();
}

#[tokio::test]
async fn pair_session_client_disconnect_interrupts_the_claimed_session() {
    use cogfabric::store::noesis_pair_sessions::NoesisPairSession;

    let root = std::env::temp_dir().join(format!(
        "noesis-pair-disconnect-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir(&root).unwrap();
    let database = root.join("fabric.sqlite3");
    let store = Arc::new(Store::open(&database).unwrap());
    let (base, contract, store, stop, handle) = setup_modular_jev_pair_with_store(store).await;
    let client = reqwest::Client::builder()
        .pool_max_idle_per_host(0)
        .build()
        .unwrap();
    let entity_ids: Vec<String> = (0..64).map(|index| format!("entity-{index}")).collect();
    let create = client
        .post(format!("{base}/v1/jev/noesis-pair-sessions"))
        .bearer_auth(KEY)
        .json(&json!({"schema_version":1,"contract":contract,"entity_ids":entity_ids}))
        .send()
        .await
        .unwrap();
    assert_eq!(create.status(), reqwest::StatusCode::CREATED);
    let created: Value = create.json().await.unwrap();
    let session: NoesisPairSession = serde_json::from_value(created["session"].clone()).unwrap();
    let step_url = format!("{base}/v1/jev/noesis-pair-sessions/{}/step", session.id);
    let step_body = json!({
        "schema_version":1,
        "contract":contract,
        "solver_input": {
            "schema_version":2,
            "observation_features":vec![0.1f32;64 * 3],
            "candidate_features":vec![0.0f32;64 * 2],
            "candidate_hypothesis":null
        },
        "critic_input": {
            "schema_version":2,
            "observation_features":vec![0.1f32;64 * 3],
            "candidate_features":vec![0.5f32;64 * 2],
            "candidate_hypothesis":{
                "id":"candidate.http.pair.disconnect",
                "values":[{"type":"integer_vector","value":[0,1]}],
                "confidence":0.5,
                "origin":"solver"
            }
        },
        "attention_mask":vec![1u8;64 * 64],
        "max_steps":16,
        "halt_threshold":1.0
    });
    let pending = tokio::spawn(async move {
        client
            .post(step_url)
            .bearer_auth(KEY)
            .json(&step_body)
            .send()
            .await
    });
    let status_connection = rusqlite::Connection::open_with_flags(
        &database,
        rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY,
    )
    .unwrap();
    let claimed_status = tokio::time::timeout(Duration::from_secs(3), async {
        loop {
            let status: String = status_connection
                .query_row(
                    "SELECT status FROM noesis_pair_sessions WHERE id=?1",
                    [&session.id],
                    |row| row.get(0),
                )
                .unwrap();
            if status != "active" {
                break status;
            }
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("HTTP request must claim the pair session before disconnect");
    if claimed_status != "running" {
        tokio::time::sleep(Duration::from_millis(50)).await;
        let response = pending.await.unwrap().unwrap();
        let code = response.status();
        let body = response.text().await.unwrap();
        panic!("pair inference failed before cancellation: {code} {body}");
    }
    if pending.is_finished() {
        let response = pending.await.unwrap().unwrap();
        let status = response.status();
        let body = response.text().await.unwrap();
        panic!("the pair request completed before disconnect: {status} {body}");
    }
    pending.abort();
    let _ = pending.await;

    tokio::time::timeout(Duration::from_secs(3), async {
        loop {
            let status: String = status_connection
                .query_row(
                    "SELECT status FROM noesis_pair_sessions WHERE id=?1",
                    [&session.id],
                    |row| row.get(0),
                )
                .unwrap();
            if status == "interrupted" {
                break;
            }
            assert_eq!(
                status, "running",
                "disconnected pair session was not interrupted"
            );
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("dropped handler must interrupt the pair session");

    let mut solver_next = session.solver_state.clone();
    let mut critic_next = session.critic_state.clone();
    solver_next.cycle = 1;
    critic_next.cycle = 1;
    assert!(
        store
            .finish_noesis_pair_session_step(&session, solver_next, critic_next)
            .is_err(),
        "a dropped HTTP claim must be interrupted before stale state can commit"
    );

    let _ = stop.send(());
    handle.await.unwrap().unwrap();
    std::fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn modular_noesis_http_runs_and_closes_durable_sessions_for_all_roles() {
    use cogfabric::jev_model::modular_noesis::{
        ModularNoesisManifest, ModularNoesisModel, NoesisMechanism,
    };

    let cfg = Config {
        max_cycles: 4,
        ..Config::default()
    };
    let store = Arc::new(Store::in_memory().unwrap());
    let fixture = Arc::new(Fixture {
        calls: AtomicUsize::new(0),
        efforts: std::sync::Mutex::new(Vec::new()),
        pending: false,
        entered: tokio::sync::Notify::new(),
        exited: AtomicUsize::new(0),
    });
    let runtime = AgentRuntime::with_backend(cfg.clone(), store.clone(), fixture.clone()).unwrap();
    let device = cogfabric::jev_model::cpu_device();
    let mut artifacts = std::collections::BTreeMap::new();
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    for mechanism in [
        NoesisMechanism::Solver,
        NoesisMechanism::Critic,
        NoesisMechanism::Explorer,
        NoesisMechanism::Planner,
        NoesisMechanism::Reflector,
    ] {
        let model = ModularNoesisModel::new(mechanism, 3, 2, 12, 4, 5, &device).unwrap();
        let checkpoint = cogfabric::jev_model::checkpoint_bytes(&model).unwrap();
        let manifest = ModularNoesisManifest::for_model(
            format!("noesis.http-{}-fixture.v1", mechanism.canonical_name()),
            mechanism,
            &model,
            1,
            &checkpoint,
        );
        let path = std::env::temp_dir().join(format!(
            "cogfabric-http-{}-{}.manifest.json",
            mechanism.canonical_name(),
            nonce
        ));
        std::fs::write(&path, manifest.to_json_bytes().unwrap()).unwrap();
        std::fs::write(path.with_extension("bpk"), checkpoint).unwrap();
        artifacts.insert(mechanism, path);
    }
    let engine = Engine::new(cfg, store.clone())
        .with_modular_noesis_artifacts(artifacts.clone(), true)
        .unwrap();
    for path in artifacts.values() {
        let _ = std::fs::remove_file(path);
        let _ = std::fs::remove_file(path.with_extension("bpk"));
    }
    let server = Server::new(runtime, engine, KEY).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let (stop, stopped) = tokio::sync::oneshot::channel();
    let handle = tokio::spawn(serve_until(server, listener, async {
        let _ = stopped.await;
    }));
    let client = reqwest::Client::new();
    for mechanism in ["solver", "critic", "explorer", "planner", "reflector"] {
        let created = client
            .post(format!("{base}/v1/jev/noesis-sessions"))
            .bearer_auth(KEY)
            .json(&json!({"schema_version":1,"mechanism":mechanism,"entity_ids":["entity-a","entity-b"]}))
            .send()
            .await
            .unwrap();
        assert_eq!(
            created.status(),
            reqwest::StatusCode::CREATED,
            "{mechanism}"
        );
        let created: Value = created.json().await.unwrap();
        let session_id = created["session"]["id"].as_str().unwrap();
        let step = client
            .post(format!("{base}/v1/jev/noesis-sessions/{session_id}/step"))
            .bearer_auth(KEY)
            .json(&json!({
                "schema_version":1,
                "mechanism":mechanism,
                "input":{
                    "schema_version":2,
                    "observation_features":[0.1,0.2,0.3,-0.1,-0.2,-0.3],
                    "candidate_features":[0.0,1.0,1.0,0.0],
                    "candidate_hypothesis":{
                        "id":"candidate.http.all-roles",
                        "values":[{"type":"integer_vector","value":[0,1]}],
                        "confidence":0.5,
                        "origin":"solver"
                    }
                },
                "attention_mask":[1,1,1,1],
                "peer_message":[0.0,0.0,0.0,0.0],
                "max_steps":2,
                "halt_threshold":1.0
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(step.status(), reqwest::StatusCode::OK, "{mechanism}");
        let step: Value = step.json().await.unwrap();
        assert_eq!(step["result"]["mechanism"], mechanism);
        assert_eq!(step["result"]["status"], "unverified");
        assert_eq!(step["result"]["verified"], false);
        assert_eq!(step["session"]["cycle"], 2);
        assert_eq!(step["session"]["steps"], 1);
        let closed = client
            .post(format!("{base}/v1/jev/noesis-sessions/{session_id}/close"))
            .bearer_auth(KEY)
            .send()
            .await
            .unwrap();
        assert_eq!(closed.status(), reqwest::StatusCode::OK, "{mechanism}");
    }
    assert_eq!(fixture.calls.load(Ordering::SeqCst), 0);
    let _ = stop.send(());
    handle.await.unwrap().unwrap();
}

#[tokio::test]
async fn registered_native_solver_candidate_runs_through_authenticated_http_route() {
    use cogfabric::{
        jev_model::{
            checkpoint_bytes, cpu_device,
            modular_noesis::{
                encode_artifact_bundle, ModularNoesisManifest, ModularNoesisModel, NoesisMechanism,
            },
        },
        store::training_jobs::{
            TrainingJobConfig, TrainingJobSpec, TrainingResult, NOESIS_ROLE_ARCHITECTURE_ID,
            NOESIS_ROLE_PARAMETER_COUNT, NOESIS_ROLE_TRAINER_ID, NOESIS_ROLE_TRAINER_REVISION,
        },
    };
    use serde_json::json;
    use std::os::unix::fs::DirBuilderExt;

    let store = Arc::new(Store::in_memory().unwrap());
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let root = std::env::temp_dir().join(format!(
        "http-native-candidate-{}-{nonce}",
        std::process::id()
    ));
    let runner_root = root.join("runners");
    let artifact_root = root.join("training-artifacts");
    std::fs::DirBuilder::new()
        .mode(0o700)
        .recursive(true)
        .create(&runner_root)
        .unwrap();
    let runner = store
        .register_training_runner(
            NOESIS_ROLE_TRAINER_ID,
            NOESIS_ROLE_TRAINER_REVISION,
            b"\x7fELF-reviewed-test-runner",
            &runner_root,
        )
        .unwrap();
    let spec = TrainingJobSpec {
        format_version: 2,
        capability: "maze.solve".into(),
        role: "solver".into(),
        architecture_id: NOESIS_ROLE_ARCHITECTURE_ID.into(),
        architecture_revision: "2".into(),
        trainer_id: NOESIS_ROLE_TRAINER_ID.into(),
        trainer_revision: NOESIS_ROLE_TRAINER_REVISION.into(),
        trainer_config: Some(TrainingJobConfig::NoesisRoles {
            train_instances: 8,
            validation_instances: 4,
            test_instances: 4,
            learning_rate_micros: 1_000,
        }),
        dataset_sha256: cogfabric::store::sha256(b"dataset"),
        train_split_sha256: cogfabric::store::sha256(b"train"),
        validation_split_sha256: cogfabric::store::sha256(b"validation"),
        test_split_sha256: cogfabric::store::sha256(b"test"),
        source: "http candidate fixture".into(),
        license: "CC0".into(),
        seed: 7,
        max_epochs: 1,
        max_updates: 8,
        max_trainable_parameters: NOESIS_ROLE_PARAMETER_COUNT,
        max_wall_seconds: 30,
        max_cuda_vram_bytes: 0,
    };
    let job = store.create_training_job(spec).unwrap();
    let running = store
        .start_training_job_with_runner(&job.id, job.revision, &runner.sha256)
        .unwrap();

    let model =
        ModularNoesisModel::new(NoesisMechanism::Solver, 6, 2, 16, 4, 5, &cpu_device()).unwrap();
    let checkpoint = checkpoint_bytes(&model).unwrap();
    let mut manifest = ModularNoesisManifest::for_model(
        "http-native-solver-fixture",
        NoesisMechanism::Solver,
        &model,
        8,
        &checkpoint,
    );
    manifest.task_schema_id =
        Some(cogfabric::jev_model::modular_noesis::MODULAR_NOESIS_MAZE4X4_SOLVER_SCHEMA_ID.into());
    let bundle = encode_artifact_bundle(&manifest.to_json_bytes().unwrap(), &checkpoint).unwrap();
    let evaluation = serde_json::to_vec(&json!({
        "evaluator_id":"noesis_roles.same_runner_test_split.v1",
        "evaluator_independent":false,
        "held_out_examples":4,
        "metric_name":"solver_trajectory_success_rate",
        "metric_value":0.5,
        "trainer_sha256":runner.sha256,
        "optimizer_updates":8,
        "dataset_identity":{
            "role":"solver","seed":7,"dataset_sha256":job.spec.dataset_sha256,
            "train_split_sha256":job.spec.train_split_sha256,
            "validation_split_sha256":job.spec.validation_split_sha256,
            "test_split_sha256":job.spec.test_split_sha256
        }
    }))
    .unwrap();
    let result = TrainingResult {
        artifact_sha256: cogfabric::store::sha256(&bundle),
        artifact_bytes: bundle.len() as u64,
        evaluation_sha256: cogfabric::store::sha256(&evaluation),
        evaluation_bytes: evaluation.len() as u64,
        evaluator_id: "noesis_roles.same_runner_test_split.v1".into(),
        held_out_examples: 4,
        metric_name: "solver_trajectory_success_rate".into(),
        metric_value: 0.5,
    };
    store
        .finish_executed_training_job(
            &job.id,
            running.revision,
            result,
            &bundle,
            &evaluation,
            &artifact_root,
        )
        .unwrap();
    let candidate = store
        .register_native_candidate(&job.id, &artifact_root)
        .unwrap();
    let selection = store
        .select_native_candidate(
            &candidate.id,
            &candidate.capability,
            &candidate.role,
            candidate.version,
            &candidate.artifact_sha256,
            0,
            true,
            &artifact_root,
        )
        .unwrap();
    let cfg = Config {
        home: root.clone(),
        max_cycles: 4,
        ..Config::default()
    };
    let fixture = Arc::new(Fixture {
        calls: AtomicUsize::new(0),
        efforts: std::sync::Mutex::new(Vec::new()),
        pending: false,
        entered: tokio::sync::Notify::new(),
        exited: AtomicUsize::new(0),
    });
    let runtime = AgentRuntime::with_backend(cfg.clone(), store.clone(), fixture).unwrap();
    let engine = Engine::new(cfg, store.clone());
    let server = Server::new(runtime, engine, KEY)
        .unwrap()
        .with_native_noesis_reload(true, true)
        .unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let (stop, stopped) = tokio::sync::oneshot::channel();
    let handle = tokio::spawn(serve_until(server, listener, async {
        let _ = stopped.await;
    }));
    let client = reqwest::Client::new();
    // The process starts with an empty registry and cold-loads only the
    // currently selected, hash-pinned candidate through the approved API.
    let cold_reload = client
        .post(format!("{base}/v1/jev/noesis/reload"))
        .bearer_auth(KEY)
        .json(&json!({
            "schema_version":1,
            "capability":candidate.capability.clone(),
            "mechanism":"solver",
            "expected_selection_revision":selection.revision
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(cold_reload.status(), reqwest::StatusCode::OK);

    let maze_url = format!("{base}/v1/tasks/maze4x4/solve");
    assert_eq!(
        client
            .post(&maze_url)
            .json(&json!({"schema_version":1,"walls":[],"start":0,"goal":1}))
            .send()
            .await
            .unwrap()
            .status(),
        reqwest::StatusCode::UNAUTHORIZED
    );
    assert_eq!(
        client
            .post(&maze_url)
            .bearer_auth(KEY)
            .json(&json!({"schema_version":1,"walls":[1,1],"start":0,"goal":3}))
            .send()
            .await
            .unwrap()
            .status(),
        reqwest::StatusCode::BAD_REQUEST
    );
    assert_eq!(
        client
            .post(&maze_url)
            .bearer_auth(KEY)
            .json(&json!({"schema_version":1,"walls":[],"start":0,"goal":1,"mode":"unbounded"}))
            .send()
            .await
            .unwrap()
            .status(),
        reqwest::StatusCode::BAD_REQUEST
    );
    let maze_response = client
        .post(&maze_url)
        .bearer_auth(KEY)
        .json(&json!({"schema_version":1,"walls":[],"start":0,"goal":1}))
        .send()
        .await
        .unwrap();
    assert_eq!(maze_response.status(), reqwest::StatusCode::OK);
    let maze_outcome: Value = maze_response.json().await.unwrap();
    assert!(matches!(
        maze_outcome["status"].as_str(),
        Some("completed" | "rejected")
    ));
    assert_eq!(maze_outcome["calls"], 1);
    assert_eq!(maze_outcome["cycles"], 1);
    assert_eq!(
        maze_outcome["verified"],
        maze_outcome["status"] == "completed"
    );
    let maze_task = store
        .task(maze_outcome["task_id"].as_str().unwrap())
        .unwrap();
    let maze_events = maze_task["events"].as_array().unwrap();
    assert!(maze_events.iter().any(|event| {
        event["kind"] == "native_solver_task_pin"
            && event["payload"]["native_candidate_id"] == candidate.id
            && event["payload"]["native_candidate_version"] == candidate.version
    }));
    assert!(maze_events.iter().any(|event| {
        event["kind"] == "verification" && event["payload"]["checker"] == "maze4x4/v1"
    }));

    let step_request = json!({
        "schema_version":1,
        "mechanism":"solver",
        "input":{
            "schema_version":2,
            "observation_features":[0.1,0.2,0.3,-0.1,-0.2,-0.3,0.4,0.5,0.6,-0.4,-0.5,-0.6],
            "candidate_features":[0.0,1.0,1.0,0.0]
        },
        "entity_ids":["entity-a","entity-b"],
        "attention_mask":[1,1,1,1],
        "peer_message":[0.0,0.0,0.0,0.0],
        "max_steps":2,
        "halt_threshold":1.0,
        "stream":false
    });
    let step_url = format!("{base}/v1/jev/noesis-step");
    let response = client
        .post(&step_url)
        .bearer_auth(KEY)
        .json(&step_request)
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), reqwest::StatusCode::OK);
    let body: Value = response.json().await.unwrap();
    assert_eq!(body["mechanism"], "solver");
    assert_eq!(body["status"], "unverified");
    assert_eq!(body["verified"], false);
    let task = store.task(body["task_id"].as_str().unwrap()).unwrap();
    let dispatch = task["events"]
        .as_array()
        .unwrap()
        .iter()
        .find(|event| event["kind"] == "jev_modular_dispatch")
        .unwrap();
    assert_eq!(dispatch["payload"]["native_candidate_id"], candidate.id);
    assert_eq!(
        dispatch["payload"]["native_candidate_version"],
        candidate.version
    );
    let measurement = task["events"]
        .as_array()
        .unwrap()
        .iter()
        .find(|event| event["kind"] == "jev_modular_result")
        .unwrap();
    assert_eq!(measurement["payload"]["native_candidate_id"], candidate.id);
    assert_eq!(measurement["payload"]["measurement"]["device"], "cpu");
    assert!(
        measurement["payload"]["measurement"]["backend_inference_ms"]
            .as_f64()
            .is_some_and(|elapsed| elapsed.is_finite() && elapsed >= 0.0)
    );
    assert_eq!(
        measurement["payload"]["measurement"]["memory_is_process_attributed"],
        false
    );
    assert_eq!(
        store.native_model_candidates().unwrap()[0].state,
        "inactive"
    );
    let unload = client
        .post(format!("{base}/v1/jev/noesis/unload"))
        .bearer_auth(KEY)
        .json(&json!({
            "schema_version":1,
            "capability":candidate.capability,
            "mechanism":"solver",
            "expected_selection_revision":selection.revision
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(unload.status(), reqwest::StatusCode::OK);
    let unload: Value = unload.json().await.unwrap();
    assert_eq!(unload["status"], "unloaded");
    assert_eq!(unload["new_inference_allowed"], false);
    assert_eq!(
        client
            .post(&step_url)
            .bearer_auth(KEY)
            .json(&step_request)
            .send()
            .await
            .unwrap()
            .status(),
        reqwest::StatusCode::UNPROCESSABLE_ENTITY
    );
    let reload = client
        .post(format!("{base}/v1/jev/noesis/reload"))
        .bearer_auth(KEY)
        .json(&json!({
            "schema_version":1,
            "capability":candidate.capability,
            "mechanism":"solver",
            "expected_selection_revision":selection.revision
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(reload.status(), reqwest::StatusCode::OK);
    let reloaded = client
        .post(&step_url)
        .bearer_auth(KEY)
        .json(&step_request)
        .send()
        .await
        .unwrap();
    assert_eq!(reloaded.status(), reqwest::StatusCode::OK);
    let _ = stop.send(());
    handle.await.unwrap().unwrap();
    std::fs::remove_dir_all(root).unwrap();
}

fn jev_body(state: Value, stream: bool) -> Value {
    json!({
        "schema_version": 1,
        "praxis_observation": [0.1, 0.2, 0.3],
        "noesis_observations": [0.2, 0.3, 0.4, -0.1],
        "entity_ids": ["task-a", "task-b"],
        "attention_mask": [1, 1, 1, 1],
        "state": state,
        "stream": stream
    })
}

#[tokio::test]
async fn native_jev_graph_step_is_authenticated_structured_and_persistent() {
    let (base, mut state, stop, handle) = setup_jev().await;
    let client = reqwest::Client::new();
    let url = format!("{base}/v1/jev/graph-step");

    assert_eq!(
        client
            .post(&url)
            .json(&jev_body(state.clone(), false))
            .send()
            .await
            .unwrap()
            .status(),
        reqwest::StatusCode::UNAUTHORIZED
    );
    let praxis_response = client
        .post(format!("{base}/v1/jev/praxis-step"))
        .bearer_auth(KEY)
        .json(&json!({"schema_version":1,"features":[0.1,0.2,0.3]}))
        .send()
        .await
        .unwrap();
    assert_eq!(praxis_response.status(), reqwest::StatusCode::OK);
    let praxis_output: Value = praxis_response.json().await.unwrap();
    assert_eq!(praxis_output["schema_version"], 1);
    assert_eq!(praxis_output["result"]["role"], "praxis");
    assert_eq!(praxis_output["result"]["status"], "unverified");
    assert_eq!(praxis_output["result"]["verified"], false);
    assert_eq!(praxis_output["result"]["native_candidate"], Value::Null);
    assert_eq!(praxis_output["state"]["cycle"], 1);
    assert_eq!(
        praxis_output["state"]["memory"].as_array().unwrap().len(),
        8
    );
    let praxis_continuation = client
        .post(format!("{base}/v1/jev/praxis-step"))
        .bearer_auth(KEY)
        .json(&json!({
            "schema_version":1,
            "features":[0.2,0.1,-0.1],
            "state":praxis_output["state"]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(praxis_continuation.status(), reqwest::StatusCode::OK);
    let continued: Value = praxis_continuation.json().await.unwrap();
    assert_eq!(continued["state"]["cycle"], 2);
    let session_response = client
        .post(format!("{base}/v1/jev/praxis-sessions"))
        .bearer_auth(KEY)
        .send()
        .await
        .unwrap();
    assert_eq!(session_response.status(), reqwest::StatusCode::CREATED);
    let session_body: Value = session_response.json().await.unwrap();
    let session_id = session_body["session"]["id"].as_str().unwrap();
    let session_step_url = format!("{base}/v1/jev/praxis-sessions/{session_id}/step");
    let session_step = client
        .post(&session_step_url)
        .bearer_auth(KEY)
        .json(&json!({"schema_version":1,"features":[0.2,0.1,-0.1]}))
        .send()
        .await
        .unwrap();
    assert_eq!(session_step.status(), reqwest::StatusCode::OK);
    let session_output: Value = session_step.json().await.unwrap();
    assert_eq!(session_output["session"]["cycle"], 1);
    assert_eq!(session_output["session"]["steps"], 1);
    let replay = client
        .post(&session_step_url)
        .bearer_auth(KEY)
        .json(&json!({"schema_version":1,"features":[0.2,0.1,-0.1]}))
        .send()
        .await
        .unwrap();
    assert_eq!(replay.status(), reqwest::StatusCode::OK);
    let session_output: Value = replay.json().await.unwrap();
    assert_eq!(session_output["session"]["cycle"], 2);
    let closed = client
        .post(format!("{base}/v1/jev/praxis-sessions/{session_id}/close"))
        .bearer_auth(KEY)
        .send()
        .await
        .unwrap();
    assert_eq!(closed.status(), reqwest::StatusCode::OK);
    let after_close = client
        .post(&session_step_url)
        .bearer_auth(KEY)
        .json(&json!({"schema_version":1,"features":[0.2,0.1,-0.1]}))
        .send()
        .await
        .unwrap();
    assert_eq!(after_close.status(), reqwest::StatusCode::CONFLICT);
    let disabled_reload = client
        .post(format!("{base}/v1/jev/praxis/reload"))
        .bearer_auth(KEY)
        .json(&json!({"schema_version":1,"capability":"research.praxis.s1","expected_selection_revision":1}))
        .send()
        .await
        .unwrap();
    assert_eq!(disabled_reload.status(), reqwest::StatusCode::FORBIDDEN);
    let mut stale_state = praxis_output["state"].clone();
    stale_state["artifact_sha256"] = json!("0".repeat(64));
    assert_eq!(
        client
            .post(format!("{base}/v1/jev/praxis-step"))
            .bearer_auth(KEY)
            .json(&json!({
                "schema_version":1,
                "features":[0.2,0.1,-0.1],
                "state":stale_state
            }))
            .send()
            .await
            .unwrap()
            .status(),
        reqwest::StatusCode::BAD_REQUEST
    );

    assert_eq!(
        client
            .post(format!("{base}/v1/jev/praxis-step"))
            .bearer_auth(KEY)
            .json(&json!({"schema_version":1,"features":[0.1]}))
            .send()
            .await
            .unwrap()
            .status(),
        reqwest::StatusCode::UNPROCESSABLE_ENTITY
    );
    let mut invalid = jev_body(state.clone(), false);
    invalid["unexpected"] = json!(true);
    assert_eq!(
        client
            .post(&url)
            .bearer_auth(KEY)
            .json(&invalid)
            .send()
            .await
            .unwrap()
            .status(),
        reqwest::StatusCode::BAD_REQUEST
    );

    for expected_cycle in [1, 2] {
        let response = client
            .post(&url)
            .bearer_auth(KEY)
            .json(&jev_body(state, false))
            .send()
            .await
            .unwrap();
        assert!(response.status().is_success());
        let output: Value = response.json().await.unwrap();
        assert_eq!(output["schema_version"], 1);
        assert_eq!(output["status"], "unverified");
        assert_eq!(output["verified"], false);
        assert_eq!(output["calls"], 2);
        assert_eq!(output["cycles"], 1);
        assert_eq!(output["state"]["cycle"], expected_cycle);
        assert_eq!(output["state"]["entity_ids"], json!(["task-a", "task-b"]));
        assert_eq!(output["noesis_entities"].as_array().unwrap().len(), 2);
        assert_eq!(output["praxis"]["role"], "praxis");
        state = output["state"].clone();
    }

    let mut wrong_schema = jev_body(state, false);
    wrong_schema["schema_version"] = json!(2);
    assert_eq!(
        client
            .post(&url)
            .bearer_auth(KEY)
            .json(&wrong_schema)
            .send()
            .await
            .unwrap()
            .status(),
        reqwest::StatusCode::BAD_REQUEST
    );
    stop.send(()).unwrap();
    handle.await.unwrap().unwrap();
}

#[tokio::test]
async fn praxis_unload_route_requires_an_exact_selected_candidate() {
    let cfg = Config::default();
    let store = Arc::new(Store::in_memory().unwrap());
    let fixture = Arc::new(Fixture {
        calls: AtomicUsize::new(0),
        efforts: std::sync::Mutex::new(Vec::new()),
        pending: false,
        entered: tokio::sync::Notify::new(),
        exited: AtomicUsize::new(0),
    });
    let runtime = AgentRuntime::with_backend(cfg.clone(), store.clone(), fixture).unwrap();
    let engine = Engine::new(cfg, store);
    let server = Server::new(runtime, engine, KEY)
        .unwrap()
        .with_native_praxis_reload(true, true)
        .unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let (stop, stopped) = tokio::sync::oneshot::channel();
    let handle = tokio::spawn(serve_until(server, listener, async {
        let _ = stopped.await;
    }));
    let client = reqwest::Client::new();
    let response = client
        .post(format!("{base}/v1/jev/praxis/unload"))
        .bearer_auth(KEY)
        .json(&json!({
            "schema_version":1,
            "capability":"research.praxis.s1",
            "expected_selection_revision":1
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), reqwest::StatusCode::CONFLICT);
    let _ = stop.send(());
    handle.await.unwrap().unwrap();
}

#[tokio::test]
async fn native_jev_stream_disconnect_releases_admission_for_next_request() {
    let (base, state, stop, handle) = setup_jev().await;
    let client = reqwest::Client::new();
    let url = format!("{base}/v1/jev/graph-step");
    let streamed = client
        .post(&url)
        .bearer_auth(KEY)
        .json(&jev_body(state.clone(), true))
        .send()
        .await
        .unwrap();
    assert_eq!(streamed.headers()["content-type"], "text/event-stream");
    let events = streamed.text().await.unwrap();
    assert!(events.contains("\"verified\":false"));
    assert!(events.contains("[DONE]"));

    let response = client
        .post(&url)
        .bearer_auth(KEY)
        .json(&jev_body(state.clone(), true))
        .send()
        .await
        .unwrap();
    assert_eq!(response.headers()["content-type"], "text/event-stream");
    drop(response);

    let followup = client
        .post(&url)
        .bearer_auth(KEY)
        .json(&jev_body(state, false))
        .send()
        .await
        .unwrap();
    assert!(followup.status().is_success());
    let output: Value = followup.json().await.unwrap();
    assert_eq!(output["verified"], false);
    stop.send(()).unwrap();
    handle.await.unwrap().unwrap();
}
fn body() -> Value {
    json!({"model":MODEL,"messages":[{"role":"user","content":[{"type":"text","text":"Read fixture.txt"}]}],"tools":[{"type":"function","function":{"name":"read","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}],"max_completion_tokens":128,"store":false})
}
fn language_body() -> Value {
    json!({"model":MODEL,"messages":[{"role":"user","content":"Explain the fixture result briefly."}],"max_completion_tokens":128,"store":false})
}
#[tokio::test]
async fn tool_selection_requires_native_artifacts_without_provider_fallback() {
    let (base, _store, fixture, stop, handle) = setup(false).await;
    let client = reqwest::Client::new();
    let url = format!("{base}/v1/chat/completions");
    let response = client
        .post(&url)
        .bearer_auth(KEY)
        .json(&body())
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), reqwest::StatusCode::SERVICE_UNAVAILABLE);
    assert!(response
        .text()
        .await
        .unwrap()
        .contains("external LLM fallback is disabled"));
    assert_eq!(fixture.calls.load(Ordering::SeqCst), 0);
    stop.send(()).unwrap();
    handle.await.unwrap().unwrap();
}
#[tokio::test]
async fn authenticated_task_endpoint_runs_the_bounded_engine_without_llm_cognition() {
    let (base, store, fixture, stop, handle) = setup(false).await;
    let client = reqwest::Client::new();
    let url = format!("{base}/v1/tasks");
    assert_eq!(
        client
            .post(&url)
            .json(&json!({"schema_version":1,"goal":"calc:6*7","mode":"fast"}))
            .send()
            .await
            .unwrap()
            .status(),
        reqwest::StatusCode::UNAUTHORIZED
    );
    assert_eq!(
        client
            .post(&url)
            .bearer_auth(KEY)
            .json(&json!({"schema_version":2,"goal":"calc:6*7","mode":"fast"}))
            .send()
            .await
            .unwrap()
            .status(),
        reqwest::StatusCode::BAD_REQUEST
    );
    let response = client
        .post(&url)
        .bearer_auth(KEY)
        .json(&json!({"schema_version":1,"goal":"calc:6*7","mode":"fast"}))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), reqwest::StatusCode::OK);
    let outcome: Value = response.json().await.unwrap();
    assert_eq!(outcome["status"], "completed");
    assert_eq!(outcome["answer"], "42");
    assert_eq!(fixture.calls.load(Ordering::SeqCst), 0);
    let task = store.task(outcome["task_id"].as_str().unwrap()).unwrap();
    assert!(task["events"]
        .as_array()
        .unwrap()
        .iter()
        .any(|event| event["kind"] == "verification"));
    let _ = stop.send(());
    handle.await.unwrap().unwrap();
}

#[tokio::test]
async fn task_endpoint_disconnect_cancels_pending_language_interface_work() {
    let cfg = Config::default()
        .language_network_noesis_only("language-fixture/v1".into(), 1, 1)
        .unwrap();
    let store = Arc::new(Store::in_memory().unwrap());
    let fixture = Arc::new(Fixture {
        calls: AtomicUsize::new(0),
        efforts: std::sync::Mutex::new(Vec::new()),
        pending: true,
        entered: tokio::sync::Notify::new(),
        exited: AtomicUsize::new(0),
    });
    let runtime = AgentRuntime::with_backend(cfg.clone(), store.clone(), fixture.clone()).unwrap();
    let engine = Engine::with_backend(cfg, store.clone(), fixture.clone());
    let server = Server::new(runtime, engine, KEY).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let (stop, stop_rx) = tokio::sync::oneshot::channel();
    let handle = tokio::spawn(serve_until(server, listener, async {
        let _ = stop_rx.await;
    }));

    let client = reqwest::Client::builder()
        .pool_max_idle_per_host(0)
        .build()
        .unwrap();
    let task_url = format!("{base}/v1/tasks");
    let pending = tokio::spawn(async move {
        client
            .post(task_url)
            .bearer_auth(KEY)
            .json(&json!({
                "schema_version":1,
                "goal":"Please answer a general question",
                "mode":"fast"
            }))
            .send()
            .await
    });
    tokio::time::timeout(Duration::from_secs(3), fixture.entered.notified())
        .await
        .unwrap();
    pending.abort();
    let _ = pending.await;
    tokio::time::timeout(Duration::from_secs(3), async {
        while fixture.exited.load(Ordering::SeqCst) == 0 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("disconnect must drop the pending Engine language-interface call");

    let response = reqwest::Client::new()
        .post(format!("{base}/v1/tasks"))
        .bearer_auth(KEY)
        .json(&json!({"schema_version":1,"goal":"calc:1+1","mode":"fast"}))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), reqwest::StatusCode::OK);
    assert_eq!(fixture.calls.load(Ordering::SeqCst), 1);
    let _ = stop.send(());
    tokio::time::timeout(Duration::from_secs(3), handle)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
}

#[tokio::test]
async fn unauthorized_invalid_and_oversized_requests_never_reach_inference() {
    let (base, _store, fixture, stop, handle) = setup(false).await;
    let client = reqwest::Client::new();
    let url = format!("{base}/v1/chat/completions");
    assert_eq!(
        client
            .post(&url)
            .json(&body())
            .send()
            .await
            .unwrap()
            .status(),
        401
    );
    assert_eq!(
        client
            .get(format!("{base}/v1/models"))
            .bearer_auth(KEY)
            .send()
            .await
            .unwrap()
            .status(),
        200
    );
    assert_eq!(
        client
            .get(format!("{base}/v1/models"))
            .bearer_auth(KEY)
            .header("Origin", "http://example.com")
            .send()
            .await
            .unwrap()
            .status(),
        403
    );
    let mut invalid = body();
    invalid["messages"] = json!([{"role":"tool","tool_call_id":"forged","content":"unsafe"}]);
    assert_eq!(
        client
            .post(&url)
            .bearer_auth(KEY)
            .json(&invalid)
            .send()
            .await
            .unwrap()
            .status(),
        400
    );
    invalid = body();
    invalid["model"] = json!("unknown");
    assert_eq!(
        client
            .post(&url)
            .bearer_auth(KEY)
            .json(&invalid)
            .send()
            .await
            .unwrap()
            .status(),
        404
    );
    assert_eq!(
        client
            .post(&url)
            .bearer_auth(KEY)
            .header("content-type", "application/json")
            .body("x".repeat(512 * 1024 + 1))
            .send()
            .await
            .unwrap()
            .status(),
        413
    );
    invalid = body();
    invalid["max_tokens"] = json!(17000);
    assert_eq!(
        client
            .post(&url)
            .bearer_auth(KEY)
            .json(&invalid)
            .send()
            .await
            .unwrap()
            .status(),
        400
    );
    assert_eq!(fixture.calls.load(Ordering::SeqCst), 0);
    stop.send(()).unwrap();
    handle.await.unwrap().unwrap();
}
#[tokio::test]
async fn disconnect_and_shutdown_cancel_pending_streams() {
    for disconnect in [true, false] {
        let (base, _store, fixture, stop, handle) = setup(true).await;
        let client = reqwest::Client::builder()
            .pool_max_idle_per_host(0)
            .build()
            .unwrap();
        let mut request = language_body();
        request["stream"] = json!(true);
        let response = client
            .post(format!("{base}/v1/chat/completions"))
            .bearer_auth(KEY)
            .json(&request)
            .send()
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(3), fixture.entered.notified())
            .await
            .unwrap();
        if disconnect {
            drop(response);
            drop(client);
            tokio::time::timeout(Duration::from_secs(3), async {
                while fixture.exited.load(Ordering::SeqCst) == 0 {
                    tokio::task::yield_now().await;
                }
            })
            .await
            .expect("Disconnect must cancel inference before server shutdown");
            stop.send(()).unwrap();
        } else {
            stop.send(()).unwrap();
            assert!(response.text().await.unwrap().contains("error"));
        }
        tokio::time::timeout(Duration::from_secs(3), handle)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
    }
}

#[tokio::test]
async fn bounded_admission_rejects_a_ninth_pending_turn() {
    let (base, _store, fixture, stop, handle) = setup(true).await;
    let client = reqwest::Client::new();
    let mut request = language_body();
    request["stream"] = json!(true);
    let mut responses = Vec::new();
    for _ in 0..8 {
        responses.push(
            client
                .post(format!("{base}/v1/chat/completions"))
                .bearer_auth(KEY)
                .json(&request)
                .send()
                .await
                .unwrap(),
        );
    }
    let rejected = client
        .post(format!("{base}/v1/chat/completions"))
        .bearer_auth(KEY)
        .json(&request)
        .send()
        .await
        .unwrap();
    assert_eq!(rejected.status(), 429);
    assert_eq!(fixture.calls.load(Ordering::SeqCst), 8);
    drop(responses);
    stop.send(()).unwrap();
    tokio::time::timeout(Duration::from_secs(3), handle)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(fixture.exited.load(Ordering::SeqCst), 8);
}

#[tokio::test]
async fn collective_alias_uses_existing_core_verification() {
    let (base, store, fixture, stop, handle) = setup(false).await;
    let response: Value = reqwest::Client::new()
        .post(format!("{base}/v1/chat/completions"))
        .bearer_auth(KEY)
        .json(&json!({"model":"cogfabric-fast","messages":[{"role":"user","content":"calc:6*7"}]}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(response["choices"][0]["message"]["content"], "42");
    let task = response["id"]
        .as_str()
        .unwrap()
        .strip_prefix("chatcmpl-")
        .unwrap();
    assert_eq!(store.task(task).unwrap()["task"]["status"], "completed");
    assert_eq!(fixture.calls.load(Ordering::SeqCst), 0);
    stop.send(()).unwrap();
    handle.await.unwrap().unwrap();
}

#[tokio::test]
async fn collective_alias_pins_explicit_project_profile_from_client_extension() {
    let (base, store, fixture, stop, handle) = setup(false).await;
    let profile = store
        .publish_project(cogfabric::projects::ProjectDraft {
            format_version: 1,
            id: "http.project".into(),
            name: "HTTP fixture".into(),
            goal: "Keep explanations concise for this project.".into(),
            preferences: cogfabric::projects::Preferences::default(),
        })
        .unwrap();
    let response = reqwest::Client::new()
        .post(format!("{base}/v1/chat/completions"))
        .bearer_auth(KEY)
        .json(&json!({
            "model":"cogfabric-fast",
            "cgf_project":format!("{}@{}", profile.id, profile.version),
            "messages":[{"role":"user","content":"calc:6*7"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let response: Value = response.json().await.unwrap();
    assert_eq!(response["choices"][0]["message"]["content"], "42");
    let task = response["id"]
        .as_str()
        .unwrap()
        .strip_prefix("chatcmpl-")
        .unwrap();
    let trace = store.task(task).unwrap();
    assert_eq!(trace["task"]["status"], "completed");
    let snapshot = trace["events"]
        .as_array()
        .unwrap()
        .iter()
        .find(|event| event["kind"] == "project_profile_snapshot")
        .expect("selected profile must be snapshotted on the Engine task");
    assert_eq!(snapshot["payload"]["reference"], "http.project@1");
    assert_eq!(snapshot["payload"]["profile"]["goal"], profile.goal);
    assert_eq!(snapshot["payload"]["permissions_granted"], false);
    assert_eq!(fixture.calls.load(Ordering::SeqCst), 0);
    stop.send(()).unwrap();
    handle.await.unwrap().unwrap();
}

#[tokio::test]
async fn project_profile_extension_is_scoped_and_invalid_profiles_are_rejected() {
    let (base, _store, fixture, stop, handle) = setup(false).await;
    let client = reqwest::Client::new();
    let url = format!("{base}/v1/chat/completions");
    let mut request = json!({
        "model":"cogfabric-fast",
        "messages":[{"role":"user","content":"calc:6*7"}]
    });
    request["cgf_project"] = json!("http.project@01");
    assert_eq!(
        client
            .post(&url)
            .bearer_auth(KEY)
            .json(&request)
            .send()
            .await
            .unwrap()
            .status(),
        400
    );

    request["cgf_project"] = json!("missing.project@1");
    assert_eq!(
        client
            .post(&url)
            .bearer_auth(KEY)
            .json(&request)
            .send()
            .await
            .unwrap()
            .status(),
        400
    );

    request["model"] = json!(MODEL);
    request["cgf_project"] = json!("valid.project@1");
    request["tools"] = json!([]);
    assert_eq!(
        client
            .post(&url)
            .bearer_auth(KEY)
            .json(&request)
            .send()
            .await
            .unwrap()
            .status(),
        400
    );

    request["model"] = json!("cogfabric-fast");
    request["messages"] = json!([
        {"role":"user","content":"calc:6*7"},
        {"role":"assistant","content":"42"}
    ]);
    request["cgf_project"] = json!("valid.project@1");
    assert_eq!(
        client
            .post(&url)
            .bearer_auth(KEY)
            .json(&request)
            .send()
            .await
            .unwrap()
            .status(),
        400
    );
    assert_eq!(fixture.calls.load(Ordering::SeqCst), 0);
    stop.send(()).unwrap();
    handle.await.unwrap().unwrap();
}

#[tokio::test]
async fn server_binary_relaunches_core_math_and_sql_workers() {
    use std::process::{Command, Stdio};
    let home = std::env::temp_dir().join(format!("fabric-http-workers-{}", std::process::id()));
    let cfg = Config {
        home: home.clone(),
        backend: "openai-local".into(),
        arithmetic_process: true,
        sql_process: true,
        ..Config::default()
    };
    cfg.save().unwrap();
    let reserve = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = reserve.local_addr().unwrap();
    drop(reserve);
    let mut child = ChildGuard(
        Command::new(env!("CARGO_BIN_EXE_cogfabric-server"))
            .arg("--home")
            .arg(&home)
            .arg("--bind")
            .arg(addr.to_string())
            .env("COGFABRIC_SERVER_API_KEY", KEY)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap(),
    );
    let client = reqwest::Client::new();
    let base = format!("http://{addr}");
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if client
                .get(format!("{base}/v1/models"))
                .bearer_auth(KEY)
                .send()
                .await
                .is_ok()
            {
                break;
            }
            assert!(child.0.try_wait().unwrap().is_none());
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
    let store = Store::open(&cfg.db()).unwrap();
    for (query, answer) in [
        ("calc:6*7", "42"),
        (
            r#"sql:{"tables":[],"query":"SELECT 42 AS answer"}"#,
            r#"{"columns":["answer"],"rows":[[42]]}"#,
        ),
    ] {
        let response: Value = client
            .post(format!("{base}/v1/chat/completions"))
            .bearer_auth(KEY)
            .json(&json!({"model":"cogfabric-fast","messages":[{"role":"user","content":query}]}))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(response["choices"][0]["message"]["content"], answer);
        let task = response["id"]
            .as_str()
            .unwrap()
            .strip_prefix("chatcmpl-")
            .unwrap();
        let trace = store.task(task).unwrap();
        assert_eq!(trace["task"]["status"], "completed");
        assert!(trace["events"]
            .as_array()
            .unwrap()
            .iter()
            .any(|e| e["kind"] == "tool_worker_process_stopped" && e["payload"]["reaped"] == true));
    }
    drop(child);
    drop(store);
    std::fs::remove_dir_all(home).unwrap();
}

struct ChildGuard(std::process::Child);
impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[tokio::test]
async fn disconnect_cancels_pending_nonstreaming_inference() {
    let (base, _store, fixture, stop, handle) = setup(true).await;
    let client = reqwest::Client::builder()
        .pool_max_idle_per_host(0)
        .build()
        .unwrap();
    let pending = tokio::spawn(async move {
        client
            .post(format!("{base}/v1/chat/completions"))
            .bearer_auth(KEY)
            .json(&language_body())
            .send()
            .await
    });
    tokio::time::timeout(Duration::from_secs(3), fixture.entered.notified())
        .await
        .unwrap();
    pending.abort();
    let _ = pending.await;
    let cancelled = tokio::time::timeout(Duration::from_secs(3), async {
        while fixture.exited.load(Ordering::SeqCst) == 0 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .is_ok();
    stop.send(()).unwrap();
    tokio::time::timeout(Duration::from_secs(3), handle)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert!(
        cancelled,
        "Non-streaming disconnect must drop pending inference"
    );
}

#[tokio::test]
async fn slow_authenticated_bodies_have_bounded_request_admission() {
    use tokio::io::AsyncWriteExt;
    let (base, _store, fixture, stop, handle) = setup(false).await;
    let addr = base.strip_prefix("http://").unwrap();
    let mut pending = Vec::new();
    for _ in 0..16 {
        let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
        stream.write_all(format!("POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer {KEY}\r\nContent-Type: application/json\r\nContent-Length: 1000\r\n\r\n{{").as_bytes()).await.unwrap();
        pending.push(stream);
    }
    let client = reqwest::Client::new();
    tokio::time::timeout(Duration::from_secs(3), async {
        loop {
            if client
                .get(format!("{base}/v1/models"))
                .bearer_auth(KEY)
                .send()
                .await
                .unwrap()
                .status()
                == 429
            {
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    assert_eq!(fixture.calls.load(Ordering::SeqCst), 0);
    drop(pending);
    stop.send(()).unwrap();
    tokio::time::timeout(Duration::from_secs(3), handle)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
}

#[tokio::test]
async fn duplicate_json_members_are_rejected_before_native_inference() {
    let (base, _store, fixture, stop, handle) = setup(false).await;
    let client = reqwest::Client::new();
    for raw in [
        r#"{"model":"cogfabric-agent","model":"cogfabric-fast","messages":[{"role":"user","content":"Read"}]}"#,
        r#"{"model":"cogfabric-agent","messages":[{"role":"user","content":"Read","\u0063ontent":"Different"}]}"#,
        r#"{"model":"cogfabric-agent","messages":[{"role":"user","content":"Read"}],"tools":[{"type":"function","function":{"name":"read","parameters":{"type":"object","properties":{"path":{"type":"string","type":"number"}}}}}]}"#,
        r#"{"model":"cogfabric-agent","messages":[{"role":"assistant","tool_calls":[{"id":"read_1","type":"function","function":{"name":"read","arguments":"{\"path\":\"a\",\"path\":\"b\"}"}}]},{"role":"tool","tool_call_id":"read_1","content":"Result"}]}"#,
    ] {
        let response = client
            .post(format!("{base}/v1/chat/completions"))
            .bearer_auth(KEY)
            .header("content-type", "application/json")
            .body(raw)
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), 400);
        assert_eq!(fixture.calls.load(Ordering::SeqCst), 0);
    }
    stop.send(()).unwrap();
    handle.await.unwrap().unwrap();
}

#[tokio::test]
async fn tool_metadata_and_tool_choice_are_rejected_before_inference() {
    let (base, _store, fixture, stop, handle) = setup(false).await;
    let client = reqwest::Client::new();
    for variant in 0..3 {
        let mut request = body();
        match variant {
            0 => {
                request["tool_choice"] =
                    json!({"type":"function","function":{"name":"read"},"permissions":["shell"]})
            }
            1 => {
                request["tool_choice"] =
                    json!({"type":"function","function":{"name":"read","strict":true}})
            }
            _ => {
                request["messages"][0]["content"][0]["image_url"] =
                    json!({"url":"https://example.invalid/image"})
            }
        }
        let response = client
            .post(format!("{base}/v1/chat/completions"))
            .bearer_auth(KEY)
            .json(&request)
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), 400);
        assert_eq!(fixture.calls.load(Ordering::SeqCst), 0);
    }
    let mut valid = body();
    valid["tool_choice"] = json!({"type":"function","function":{"name":"read"}});
    let response = client
        .post(format!("{base}/v1/chat/completions"))
        .bearer_auth(KEY)
        .json(&valid)
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 400);
    assert!(response.text().await.unwrap().contains("tool selection"));
    assert_eq!(fixture.calls.load(Ordering::SeqCst), 0);
    stop.send(()).unwrap();
    handle.await.unwrap().unwrap();
}

#[tokio::test]
async fn reasoning_effort_uses_same_agent_alias_and_rejects_invalid_values() {
    let (base, _store, fixture, stop, handle) = setup(false).await;
    let client = reqwest::Client::new();
    for effort in ["none", "low", "medium", "high"] {
        let mut request = language_body();
        request["reasoning_effort"] = json!(effort);
        let response = client
            .post(format!("{base}/v1/chat/completions"))
            .bearer_auth(KEY)
            .json(&request)
            .send()
            .await
            .unwrap();
        assert!(response.status().is_success());
        let response: Value = response.json().await.unwrap();
        assert_eq!(response["model"], MODEL);
    }
    assert_eq!(
        *fixture.efforts.lock().unwrap(),
        ["none", "low", "medium", "high"].map(|s| Some(s.to_string()))
    );
    for invalid in [
        json!("ultra"),
        json!("HIGH"),
        json!(true),
        json!({"effort":"high"}),
    ] {
        let mut request = body();
        request["reasoning_effort"] = invalid;
        let response = client
            .post(format!("{base}/v1/chat/completions"))
            .bearer_auth(KEY)
            .json(&request)
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), reqwest::StatusCode::BAD_REQUEST);
    }
    assert_eq!(fixture.calls.load(Ordering::SeqCst), 4);
    let _ = stop.send(());
    handle.await.unwrap().unwrap();
}
