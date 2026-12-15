//! HTTP transport only. Reasoning, policy and persistence live in `cogfabric`.
mod listener;
use axum::{
    body::Bytes,
    extract::{DefaultBodyLimit, Path, Request, State},
    http::{HeaderMap, StatusCode},
    middleware::{self, Next},
    response::{
        sse::{Event, KeepAlive},
        IntoResponse, Response, Sse,
    },
    routing::{get, post},
    Json, Router,
};
use cogfabric::{
    agent::{AgentRuntime, Message, Tool, Turn, TurnResult},
    engine::Engine,
};
use futures_util::stream;
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    convert::Infallible,
    net::SocketAddr,
    sync::Arc,
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use tokio::sync::{mpsc, watch, Semaphore};

pub const MODEL: &str = "cogfabric-agent";
#[derive(Clone)]
pub struct Server {
    agent: AgentRuntime,
    engine: Engine,
    token: [u8; 32],
    admission: Arc<Semaphore>,
    requests: Arc<Semaphore>,
    stop: Arc<watch::Sender<bool>>,
    native_model_lifecycle: Arc<tokio::sync::Mutex<()>>,
    allow_native_noesis_reload: bool,
    allow_native_praxis_reload: bool,
}

/// A durable pair-session claim must not remain `running` if its HTTP handler
/// is cancelled or dropped before both updated role states are committed.
struct NoesisPairSessionClaimGuard<'a> {
    store: &'a cogfabric::store::Store,
    id: String,
    revision: u32,
    armed: bool,
}

impl<'a> NoesisPairSessionClaimGuard<'a> {
    fn new(store: &'a cogfabric::store::Store, id: &str, revision: u32) -> Self {
        Self {
            store,
            id: id.to_owned(),
            revision,
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for NoesisPairSessionClaimGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            let _ = self
                .store
                .interrupt_noesis_pair_session(&self.id, self.revision);
        }
    }
}

struct NoesisSessionClaimGuard<'a> {
    store: &'a cogfabric::store::Store,
    id: String,
    revision: u32,
    armed: bool,
}

/// Keeps Engine work alive long enough to persist its terminal cancellation
/// state when an HTTP client drops the response future.
struct TaskDisconnectSignal(Option<tokio::sync::oneshot::Sender<()>>);

impl Drop for TaskDisconnectSignal {
    fn drop(&mut self) {
        if let Some(signal) = self.0.take() {
            let _ = signal.send(());
        }
    }
}

impl<'a> NoesisSessionClaimGuard<'a> {
    fn new(store: &'a cogfabric::store::Store, id: &str, revision: u32) -> Self {
        Self {
            store,
            id: id.to_owned(),
            revision,
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for NoesisSessionClaimGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            let _ = self.store.interrupt_noesis_session(&self.id, self.revision);
        }
    }
}

impl Server {
    pub fn new(agent: AgentRuntime, engine: Engine, token: &str) -> anyhow::Result<Self> {
        let agent = if engine.uses_native_lifecycle() {
            // An idle shared resource lease would exclude the native coordinator
            // from its required exclusive mutation lease for this workspace.
            agent.with_task_scoped_resources(
                "human-cli",
                &engine.store,
                engine.cfg.resource_admission.as_ref(),
            )?
        } else {
            agent.with_resource_pool("human-cli", engine.configured_resource_pool()?)?
        };
        if !(32..=256).contains(&token.len())
            || !token
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"-._~".contains(&b))
        {
            anyhow::bail!("Server API key must contain 32 to 256 bearer-safe characters")
        }
        Ok(Self {
            agent,
            engine,
            token: Sha256::digest(token.as_bytes()).into(),
            admission: Arc::new(Semaphore::new(8)),
            requests: Arc::new(Semaphore::new(16)),
            stop: Arc::new(watch::channel(false).0),
            native_model_lifecycle: Arc::new(tokio::sync::Mutex::new(())),
            allow_native_noesis_reload: false,
            allow_native_praxis_reload: false,
        })
    }

    pub fn with_native_noesis_reload(
        mut self,
        enabled: bool,
        human_approve: bool,
    ) -> anyhow::Result<Self> {
        if enabled {
            cogfabric::security::authorize("human-cli", "model.select")?;
            anyhow::ensure!(
                human_approve,
                "Native Noesis reload requires startup approval"
            );
        }
        self.allow_native_noesis_reload = enabled;
        Ok(self)
    }

    pub fn with_native_praxis_reload(
        mut self,
        enabled: bool,
        human_approve: bool,
    ) -> anyhow::Result<Self> {
        if enabled {
            cogfabric::security::authorize("human-cli", "model.select")?;
            anyhow::ensure!(
                human_approve,
                "Native Praxis reload requires startup approval"
            );
        }
        self.allow_native_praxis_reload = enabled;
        Ok(self)
    }
    pub fn router(self) -> Router {
        Router::new()
            .route("/v1/models", get(models))
            .route("/v1/chat/completions", post(chat))
            .route("/v1/tasks", post(run_task))
            .route("/v1/tasks/maze4x4/solve", post(solve_maze4x4_task))
            .route("/v1/jev/graph-step", post(jev_graph_step))
            .route("/v1/jev/noesis-step", post(jev_noesis_step))
            .route("/v1/jev/noesis-pair-step", post(jev_noesis_pair_step))
            .route(
                "/v1/jev/noesis-pair-sessions",
                post(create_noesis_pair_session),
            )
            .route(
                "/v1/jev/noesis-pair-sessions/{id}/step",
                post(step_noesis_pair_session),
            )
            .route(
                "/v1/jev/noesis-pair-sessions/{id}/close",
                post(close_noesis_pair_session),
            )
            .route(
                "/v1/jev/praxis-noesis-sessions",
                post(create_experimental_jev_pair_session),
            )
            .route(
                "/v1/jev/praxis-noesis-sessions/{id}",
                get(inspect_experimental_jev_pair_session),
            )
            .route(
                "/v1/jev/praxis-noesis-sessions/{id}/step",
                post(step_experimental_jev_pair_session),
            )
            .route(
                "/v1/jev/praxis-noesis-sessions/{id}/native-input",
                post(step_experimental_jev_pair_native_input_session),
            )
            .route(
                "/v1/jev/praxis-noesis-sessions/{id}/recover",
                post(recover_experimental_jev_pair_session),
            )
            .route(
                "/v1/jev/praxis-noesis-sessions/{id}/close",
                post(close_experimental_jev_pair_session),
            )
            .route("/v1/jev/noesis-sessions", post(create_noesis_session))
            .route(
                "/v1/jev/noesis-sessions/{id}/step",
                post(step_noesis_session),
            )
            .route(
                "/v1/jev/noesis-sessions/{id}/close",
                post(close_noesis_session),
            )
            .route("/v1/jev/noesis/reload", post(reload_noesis_candidate))
            .route(
                "/v1/jev/noesis-pair/reload",
                post(reload_noesis_pair_candidate),
            )
            .route("/v1/jev/noesis/unload", post(unload_noesis_candidate))
            .route("/v1/jev/praxis-step", post(jev_praxis_step))
            .route("/v1/jev/praxis/reload", post(reload_praxis_candidate))
            .route("/v1/jev/praxis/unload", post(unload_praxis_candidate))
            .route("/v1/jev/praxis-sessions", post(create_praxis_session))
            .route(
                "/v1/jev/praxis-sessions/{id}/step",
                post(step_praxis_session),
            )
            .route(
                "/v1/jev/praxis-sessions/{id}/close",
                post(close_praxis_session),
            )
            .fallback(|| async { error(StatusCode::NOT_FOUND, "Unknown API route") })
            .layer(DefaultBodyLimit::max(512 * 1024))
            .layer(middleware::from_fn_with_state(self.clone(), authorize))
            .with_state(self)
    }
}

/// A bounded structured-inference request for an operator-selected native Jev
/// Praxis/Noesis pair. State is caller-persisted and bound to artifact hashes.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct JevGraphStepRequest {
    schema_version: u16,
    praxis_observation: Vec<f32>,
    noesis_observations: Vec<f32>,
    entity_ids: Vec<String>,
    attention_mask: Vec<u8>,
    state: cogfabric::jev_model::PersistentCognitiveState,
    #[serde(default)]
    stream: bool,
}

/// A bounded modular Noesis call. Omit state for a fresh artifact-bound state;
/// otherwise return the state from the previous call to continue the episode.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ModularNoesisStepRequest {
    schema_version: u16,
    mechanism: cogfabric::jev_model::modular_noesis::NoesisMechanism,
    input: cogfabric::jev_model::modular_noesis::ModularNoesisInput,
    #[serde(default)]
    entity_ids: Vec<String>,
    attention_mask: Vec<u8>,
    peer_message: Vec<f32>,
    #[serde(default)]
    state: Option<cogfabric::jev_model::modular_noesis::ModularNoesisState>,
    max_steps: usize,
    halt_threshold: f32,
    #[serde(default)]
    stream: bool,
}

/// One fresh, bounded Solver→Critic turn. The server initializes both role
/// states and forwards the Solver's emitted message to the Critic.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ModularNoesisPairStepRequest {
    schema_version: u16,
    contract: cogfabric::jev_model::modular_noesis::ModularNoesisPairContract,
    solver_input: cogfabric::jev_model::modular_noesis::ModularNoesisInput,
    critic_input: cogfabric::jev_model::modular_noesis::ModularNoesisInput,
    entity_ids: Vec<String>,
    attention_mask: Vec<u8>,
    max_steps: usize,
    halt_threshold: f32,
    #[serde(default)]
    stream: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NoesisPairSessionCreateRequest {
    schema_version: u16,
    contract: cogfabric::jev_model::modular_noesis::ModularNoesisPairContract,
    entity_ids: Vec<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NoesisPairSessionStepRequest {
    schema_version: u16,
    contract: cogfabric::jev_model::modular_noesis::ModularNoesisPairContract,
    solver_input: cogfabric::jev_model::modular_noesis::ModularNoesisInput,
    critic_input: cogfabric::jev_model::modular_noesis::ModularNoesisInput,
    attention_mask: Vec<u8>,
    max_steps: usize,
    halt_threshold: f32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ExperimentalJevPairSessionCreateRequest {
    schema_version: u16,
    entity_ids: Vec<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ExperimentalJevPairSessionStepRequest {
    schema_version: u16,
    expected_revision: u32,
    praxis_observation: Vec<f32>,
    noesis_observations: Vec<f32>,
    attention_mask: Vec<u8>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NativeInputWire {
    input_id: String,
    modality: cogfabric::native_input::Modality,
    target: cogfabric::native_input::Target,
    provenance: cogfabric::native_input::Provenance,
    payload_base64: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ExperimentalJevPairNativeInputRequest {
    schema_version: u16,
    expected_revision: u32,
    inputs: Vec<NativeInputWire>,
    attention_mask: Vec<u8>,
    #[serde(default = "native_input_cpu")]
    execution_device: cogfabric::native_input::ExecutionDevice,
}

fn native_input_cpu() -> cogfabric::native_input::ExecutionDevice {
    cogfabric::native_input::ExecutionDevice::Cpu
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ExperimentalJevPairSessionRecoverRequest {
    schema_version: u16,
    expected_revision: u32,
    operator_confirm_no_external_effects: bool,
}

/// One bounded structured-input Praxis decision using the operator-pinned
/// native candidate. The request accepts no tools or external action payloads.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PraxisStepRequest {
    schema_version: u16,
    features: Vec<f32>,
    #[serde(default)]
    state: Option<PraxisStepState>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PraxisSessionStepRequest {
    schema_version: u16,
    features: Vec<f32>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NoesisSessionCreateRequest {
    schema_version: u16,
    mechanism: cogfabric::jev_model::modular_noesis::NoesisMechanism,
    entity_ids: Vec<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NoesisSessionStepRequest {
    schema_version: u16,
    mechanism: cogfabric::jev_model::modular_noesis::NoesisMechanism,
    input: cogfabric::jev_model::modular_noesis::ModularNoesisInput,
    attention_mask: Vec<u8>,
    peer_message: Vec<f32>,
    max_steps: usize,
    halt_threshold: f32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NoesisReloadRequest {
    schema_version: u16,
    capability: String,
    mechanism: cogfabric::jev_model::modular_noesis::NoesisMechanism,
    expected_selection_revision: u32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NoesisPairReloadRequest {
    schema_version: u16,
    expected_selection_revision: u32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PraxisReloadRequest {
    schema_version: u16,
    capability: String,
    expected_selection_revision: u32,
}

#[derive(Clone, Debug, Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
struct PraxisStepState {
    format_version: u16,
    cycle: u32,
    model_id: String,
    artifact_sha256: String,
    native_candidate: Option<(String, u32)>,
    memory: Vec<f32>,
}
pub fn validate_bind(addr: SocketAddr) -> anyhow::Result<()> {
    if !addr.ip().is_loopback() {
        anyhow::bail!("HTTP serving is restricted to numeric loopback addresses")
    }
    Ok(())
}
pub async fn serve_until(
    server: Server,
    listener: tokio::net::TcpListener,
    shutdown: impl std::future::Future<Output = ()> + Send + 'static,
) -> anyhow::Result<()> {
    validate_bind(listener.local_addr()?)?;
    let stop = server.stop.clone();
    let served = axum::serve(listener::BoundedListener::new(listener), server.router())
        .with_graceful_shutdown(async move {
            shutdown.await;
            stop.send_replace(true);
        })
        .await;
    let cleanup = cogfabric::agent::process::drain_workers().await;
    let collective_cleanup = cogfabric::fabric::worker_cleanup::drain_workers().await;
    served?;
    cleanup?;
    collective_cleanup?;
    Ok(())
}
fn error(status: StatusCode, message: &str) -> Response {
    (status,Json(json!({"error":{"message":message,"type":"invalid_request_error","code":status.as_u16()}}))).into_response()
}
async fn authorize(State(server): State<Server>, request: Request, next: Next) -> Response {
    if request.headers().contains_key("origin") {
        return error(StatusCode::FORBIDDEN, "Browser origins are not enabled");
    }
    let supplied = request
        .headers()
        .get("authorization")
        .and_then(|h| h.to_str().ok())
        .and_then(|h| h.strip_prefix("Bearer "))
        .filter(|s| s.len() <= 256);
    let digest: [u8; 32] = Sha256::digest(supplied.unwrap_or("").as_bytes()).into();
    // Fixed-size digest comparison avoids short-circuit secret comparisons.
    if supplied.is_none()
        || digest
            .iter()
            .zip(server.token)
            .fold(0u8, |n, (a, b)| n | (a ^ b))
            != 0
    {
        return error(
            StatusCode::UNAUTHORIZED,
            "A valid server bearer token is required",
        );
    }
    let _request = match server.requests.clone().try_acquire_owned() {
        Ok(p) => p,
        Err(_) => {
            return error(
                StatusCode::TOO_MANY_REQUESTS,
                "HTTP request capacity exhausted",
            )
        }
    };
    // Bound slow request bodies and pre-response processing. SSE bodies have their
    // own producer deadlines and disconnect cancellation after response headers.
    match tokio::time::timeout(Duration::from_secs(150), next.run(request)).await {
        Ok(r) => r,
        Err(_) => error(StatusCode::REQUEST_TIMEOUT, "Request deadline exhausted"),
    }
}
async fn models() -> Json<Value> {
    let models = [
        MODEL,
        "cogfabric-fast",
        "cogfabric-standard",
        "cogfabric-deep",
        "cogfabric-research",
    ]
    .iter()
    .map(|id| json!({"id":id,"object":"model","created":0,"owned_by":"cognitive-fabric"}))
    .collect::<Vec<_>>();
    Json(json!({"object":"list","data":models}))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TaskRequest {
    schema_version: u16,
    goal: String,
    mode: String,
}

async fn run_task(State(server): State<Server>, headers: HeaderMap, bytes: Bytes) -> Response {
    if !headers
        .get("content-type")
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.split(';').next() == Some("application/json"))
    {
        return error(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "Expected application/json",
        );
    }
    let request = match cogfabric::strict_json::value(&bytes, 16 * 1024)
        .and_then(|value| Ok(serde_json::from_value::<TaskRequest>(value)?))
    {
        Ok(request)
            if request.schema_version == 1
                && !request.goal.trim().is_empty()
                && request.goal.len() <= 8192
                && matches!(
                    request.mode.as_str(),
                    "fast" | "standard" | "deep" | "research"
                ) =>
        {
            request
        }
        _ => return error(StatusCode::BAD_REQUEST, "Invalid task request"),
    };
    let permit = match server.admission.clone().try_acquire_owned() {
        Ok(permit) => permit,
        Err(_) => {
            return error(
                StatusCode::TOO_MANY_REQUESTS,
                "Server request capacity exhausted",
            )
        }
    };
    let (disconnect_tx, disconnect_rx) = tokio::sync::oneshot::channel();
    let _disconnect_signal = TaskDisconnectSignal(Some(disconnect_tx));
    let engine = server.engine.clone();
    let stopped = stop_signal(&server);
    let goal = request.goal;
    let mode = request.mode;
    let execution = tokio::spawn(async move {
        let _permit = permit;
        engine
            .run_until(&goal, &mode, async move {
                tokio::select! {
                    _ = disconnect_rx => (),
                    _ = stopped => (),
                }
            })
            .await
    });
    match execution.await {
        Ok(Ok(outcome)) => Json(outcome).into_response(),
        Err(_) | Ok(Err(_)) => error(
            StatusCode::UNPROCESSABLE_ENTITY,
            "Cognitive task execution failed",
        ),
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MazeTaskRequest {
    schema_version: u16,
    walls: Vec<usize>,
    start: usize,
    goal: usize,
    #[serde(default)]
    mode: Option<String>,
}

async fn solve_maze4x4_task(
    State(server): State<Server>,
    headers: HeaderMap,
    bytes: Bytes,
) -> Response {
    if !headers
        .get("content-type")
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.split(';').next() == Some("application/json"))
    {
        return error(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "Expected application/json",
        );
    }
    let request = match cogfabric::strict_json::value(&bytes, 4096)
        .and_then(|value| Ok(serde_json::from_value::<MazeTaskRequest>(value)?))
    {
        Ok(request)
            if request.schema_version == 1
                && request.walls.len() <= 14
                && request.walls.iter().all(|wall| *wall < 16)
                && request
                    .walls
                    .iter()
                    .copied()
                    .collect::<std::collections::BTreeSet<_>>()
                    .len()
                    == request.walls.len()
                && request.start < 16
                && request.goal < 16
                && !request.walls.contains(&request.start)
                && !request.walls.contains(&request.goal)
                && request.mode.as_deref().is_none_or(|mode| {
                    matches!(mode, "fast" | "standard" | "deep" | "research")
                }) =>
        {
            request
        }
        _ => return error(StatusCode::BAD_REQUEST, "Invalid maze4x4 task request"),
    };
    let _permit = match server.admission.clone().try_acquire_owned() {
        Ok(permit) => permit,
        Err(_) => {
            return error(
                StatusCode::TOO_MANY_REQUESTS,
                "Server request capacity exhausted",
            )
        }
    };
    let mode = request.mode.as_deref().unwrap_or("fast").to_owned();
    let query = match serde_json::to_string(&json!({
        "walls": request.walls,
        "start": request.start,
        "goal": request.goal
    }))
    .map(|encoded| format!("maze4x4:{encoded}"))
    {
        Ok(query) => query,
        Err(_) => return error(StatusCode::BAD_REQUEST, "Invalid maze4x4 task request"),
    };
    match server
        .engine
        .run_until(&query, &mode, stop_signal(&server))
        .await
    {
        Ok(outcome) if matches!(outcome.status.as_str(), "failed" | "unsupported") => error(
            StatusCode::UNPROCESSABLE_ENTITY,
            "Maze task could not be executed",
        ),
        Ok(outcome) => Json(json!({
            "schema_version":1,
            "task_id":outcome.task_id,
            "status":outcome.status,
            "answer":outcome.answer,
            "calls":outcome.calls,
            "cycles":outcome.cycles,
            "verified":outcome.status == "completed",
            "stop_reason":outcome.stop_reason
        }))
        .into_response(),
        Err(_) => error(
            StatusCode::UNPROCESSABLE_ENTITY,
            "Native maze task execution failed",
        ),
    }
}

async fn jev_graph_step(
    State(server): State<Server>,
    headers: HeaderMap,
    bytes: Bytes,
) -> Response {
    if !headers
        .get("content-type")
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.split(';').next() == Some("application/json"))
    {
        return error(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "Expected application/json",
        );
    }
    let request = match cogfabric::strict_json::value(&bytes, 512 * 1024)
        .and_then(|value| Ok(serde_json::from_value::<JevGraphStepRequest>(value)?))
    {
        Ok(request) if request.schema_version == 1 => request,
        _ => return error(StatusCode::BAD_REQUEST, "Invalid Jev graph-step request"),
    };
    if request.entity_ids.is_empty() || request.entity_ids.len() > 512 {
        return error(StatusCode::BAD_REQUEST, "Jev graph entity limit exceeded");
    }
    let permit = match server.admission.clone().try_acquire_owned() {
        Ok(permit) => permit,
        Err(_) => {
            return error(
                StatusCode::TOO_MANY_REQUESTS,
                "Server request capacity exhausted",
            )
        }
    };

    if !request.stream {
        let _permit = permit;
        return match run_jev_graph_step(&server, request, stop_signal(&server)).await {
            Ok(result) => Json(jev_graph_response(result)).into_response(),
            Err(_) => error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "Native Jev graph inference failed",
            ),
        };
    }

    let (tx, rx) = mpsc::channel::<String>(1);
    tokio::spawn(async move {
        let _permit = permit;
        let cancelled = tx.closed();
        match run_jev_graph_step(&server, request, stop_or_disconnect(&server, cancelled)).await {
            Ok(result) => {
                if let Ok(data) = serde_json::to_string(&jev_graph_response(result)) {
                    let _ = tx.send(data).await;
                }
            }
            Err(_) => {
                let _ = tx
                    .send(r#"{"error":{"message":"Native Jev graph inference failed","type":"server_error"}}"#.into())
                    .await;
            }
        }
        let _ = tx.send("[DONE]".into()).await;
    });
    let events = stream::unfold(rx, |mut receiver| async move {
        receiver.recv().await.map(|data| {
            (
                Ok::<Event, Infallible>(Event::default().data(data)),
                receiver,
            )
        })
    });
    Sse::new(events)
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
        .into_response()
}

async fn run_jev_graph_step(
    server: &Server,
    request: JevGraphStepRequest,
    cancel: impl std::future::Future<Output = ()> + Send,
) -> anyhow::Result<cogfabric::engine::ExperimentalJevGraphPairOutcome> {
    anyhow::ensure!(
        request.schema_version == 1,
        "Unsupported Jev graph-step schema"
    );
    server
        .engine
        .infer_jev_graph_pair(
            request.praxis_observation,
            request.noesis_observations,
            request.entity_ids,
            request.attention_mask,
            request.state,
            cancel,
        )
        .await
}

fn jev_graph_response(result: cogfabric::engine::ExperimentalJevGraphPairOutcome) -> Value {
    json!({
        "schema_version": 1,
        "task_id": result.task_id,
        "status": result.status,
        "verified": result.verified,
        "calls": result.calls,
        "cycles": result.cycles,
        "elapsed_ms": result.elapsed_ms,
        "state": result.state,
        "praxis": result.praxis,
        "noesis_entities": result.noesis_entities,
    })
}

fn stop_signal(server: &Server) -> impl std::future::Future<Output = ()> + Send + 'static {
    let mut stopped = server.stop.subscribe();
    async move {
        if !*stopped.borrow() {
            let _ = stopped.changed().await;
        }
    }
}

fn stop_or_disconnect<'a>(
    server: &'a Server,
    disconnected: impl std::future::Future<Output = ()> + Send + 'a,
) -> impl std::future::Future<Output = ()> + Send + 'a {
    let mut stopped = server.stop.subscribe();
    async move {
        if *stopped.borrow() {
            return;
        }
        tokio::select! {
            _ = disconnected => (),
            _ = stopped.changed() => (),
        }
    }
}

async fn jev_noesis_step(
    State(server): State<Server>,
    headers: HeaderMap,
    bytes: Bytes,
) -> Response {
    if !headers
        .get("content-type")
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.split(';').next() == Some("application/json"))
    {
        return error(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "Expected application/json",
        );
    }
    let request = match cogfabric::strict_json::value(&bytes, 512 * 1024)
        .and_then(|value| Ok(serde_json::from_value::<ModularNoesisStepRequest>(value)?))
    {
        Ok(request) if request.schema_version == 1 => request,
        _ => return error(StatusCode::BAD_REQUEST, "Invalid modular Noesis request"),
    };
    if request.entity_ids.len() > cogfabric::jev_model::modular_noesis::MAX_REASONING_ENTITIES {
        return error(StatusCode::BAD_REQUEST, "Noesis entity limit exceeded");
    }
    let permit = match server.admission.clone().try_acquire_owned() {
        Ok(permit) => permit,
        Err(_) => {
            return error(
                StatusCode::TOO_MANY_REQUESTS,
                "Server request capacity exhausted",
            )
        }
    };
    if !request.stream {
        let _permit = permit;
        return match run_jev_noesis_step(&server, request, stop_signal(&server)).await {
            Ok(result) => Json(jev_noesis_response(result)).into_response(),
            Err(_) => error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "Native Noesis inference failed",
            ),
        };
    }
    let (tx, rx) = mpsc::channel::<String>(1);
    tokio::spawn(async move {
        let _permit = permit;
        let disconnected = tx.closed();
        match run_jev_noesis_step(&server, request, stop_or_disconnect(&server, disconnected)).await
        {
            Ok(result) => {
                if let Ok(data) = serde_json::to_string(&jev_noesis_response(result)) {
                    let _ = tx.send(data).await;
                }
            }
            Err(_) => {
                let _ = tx
                    .send(r#"{"error":{"message":"Native Noesis inference failed","type":"server_error"}}"#.into())
                    .await;
            }
        }
        let _ = tx.send("[DONE]".into()).await;
    });
    let events = stream::unfold(rx, |mut receiver| async move {
        receiver.recv().await.map(|data| {
            (
                Ok::<Event, Infallible>(Event::default().data(data)),
                receiver,
            )
        })
    });
    Sse::new(events)
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
        .into_response()
}

async fn jev_noesis_pair_step(
    State(server): State<Server>,
    headers: HeaderMap,
    bytes: Bytes,
) -> Response {
    if !headers
        .get("content-type")
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.split(';').next() == Some("application/json"))
    {
        return error(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "Expected application/json",
        );
    }
    let request = match cogfabric::strict_json::value(&bytes, 512 * 1024).and_then(|value| {
        Ok(serde_json::from_value::<ModularNoesisPairStepRequest>(
            value,
        )?)
    }) {
        Ok(request)
            if request.schema_version == 1
                && !request.entity_ids.is_empty()
                && request.entity_ids.len()
                    <= cogfabric::jev_model::modular_noesis::MAX_REASONING_ENTITIES =>
        {
            request
        }
        _ => {
            return error(
                StatusCode::BAD_REQUEST,
                "Invalid modular Noesis pair request",
            )
        }
    };
    let permit = match server.admission.clone().try_acquire_owned() {
        Ok(permit) => permit,
        Err(_) => {
            return error(
                StatusCode::TOO_MANY_REQUESTS,
                "Server request capacity exhausted",
            )
        }
    };
    if !request.stream {
        let _permit = permit;
        return match run_jev_noesis_pair_step(&server, request, stop_signal(&server)).await {
            Ok(result) => Json(jev_noesis_pair_response(result)).into_response(),
            Err(_) => error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "Native Noesis pair inference failed",
            ),
        };
    }
    let (tx, rx) = mpsc::channel::<String>(1);
    tokio::spawn(async move {
        let _permit = permit;
        let disconnected = tx.closed();
        match run_jev_noesis_pair_step(&server, request, stop_or_disconnect(&server, disconnected))
            .await
        {
            Ok(result) => {
                if let Ok(data) = serde_json::to_string(&jev_noesis_pair_response(result)) {
                    let _ = tx.send(data).await;
                }
            }
            Err(_) => {
                let _ = tx
                    .send(r#"{"error":{"message":"Native Noesis pair inference failed","type":"server_error"}}"#.into())
                    .await;
            }
        }
        let _ = tx.send("[DONE]".into()).await;
    });
    let events = stream::unfold(rx, |mut receiver| async move {
        receiver.recv().await.map(|data| {
            (
                Ok::<Event, Infallible>(Event::default().data(data)),
                receiver,
            )
        })
    });
    Sse::new(events)
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
        .into_response()
}

async fn jev_praxis_step(
    State(server): State<Server>,
    headers: HeaderMap,
    bytes: Bytes,
) -> Response {
    if !headers
        .get("content-type")
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.split(';').next() == Some("application/json"))
    {
        return error(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "Expected application/json",
        );
    }
    let request = match cogfabric::strict_json::value(&bytes, 64 * 1024)
        .and_then(|value| Ok(serde_json::from_value::<PraxisStepRequest>(value)?))
    {
        Ok(request) if request.schema_version == 1 => request,
        _ => return error(StatusCode::BAD_REQUEST, "Invalid Praxis step request"),
    };
    if request.features.is_empty()
        || request.features.len() > 512
        || request
            .features
            .iter()
            .any(|value| !value.is_finite() || value.abs() > 16.0)
    {
        return error(StatusCode::BAD_REQUEST, "Invalid Praxis feature vector");
    }
    let identity = match server
        .engine
        .experimental_jev_identity(cogfabric::jev::Role::Praxis)
    {
        Ok(identity) => identity,
        Err(_) => {
            return error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "No native Praxis artifact is enabled",
            )
        }
    };
    let (cycle, memory) = match request.state {
        None => (0, vec![0.0; identity.hidden_width]),
        Some(state)
            if state.format_version == 1
                && state.cycle < 4096
                && state.model_id == identity.model_id
                && state.artifact_sha256 == identity.artifact_sha256
                && state.native_candidate == identity.native_candidate
                && state.memory.len() == identity.hidden_width
                && state
                    .memory
                    .iter()
                    .all(|value| value.is_finite() && value.abs() <= 1.0) =>
        {
            (state.cycle, state.memory)
        }
        Some(_) => {
            return error(
                StatusCode::BAD_REQUEST,
                "Praxis recurrent state is incompatible with the loaded artifact",
            )
        }
    };
    let _permit = match server.admission.clone().try_acquire_owned() {
        Ok(permit) => permit,
        Err(_) => {
            return error(
                StatusCode::TOO_MANY_REQUESTS,
                "Server request capacity exhausted",
            )
        }
    };
    match server
        .engine
        .infer_experimental_jev_vector_for_identity(
            cogfabric::jev::Role::Praxis,
            &identity,
            request.features,
            memory,
        )
        .await
    {
        Ok(result) => {
            let next_state = PraxisStepState {
                format_version: 1,
                cycle: cycle + 1,
                model_id: result.model_id.clone(),
                artifact_sha256: result.artifact_sha256.clone(),
                native_candidate: result.native_candidate.clone(),
                memory: result.cognition.latent.clone(),
            };
            Json(json!({"schema_version":1,"result":result,"state":next_state})).into_response()
        }
        Err(_) => error(
            StatusCode::UNPROCESSABLE_ENTITY,
            "Native Praxis inference failed",
        ),
    }
}

async fn create_praxis_session(State(server): State<Server>) -> Response {
    let _lifecycle = server.native_model_lifecycle.lock().await;
    let identity = match server
        .engine
        .experimental_jev_identity(cogfabric::jev::Role::Praxis)
    {
        Ok(identity) => identity,
        Err(_) => {
            return error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "No native Praxis artifact is enabled",
            )
        }
    };
    match server.engine.store.create_praxis_session(
        &identity.model_id,
        &identity.artifact_sha256,
        identity.native_candidate,
        identity.hidden_width,
    ) {
        Ok(session) => (
            StatusCode::CREATED,
            Json(json!({"schema_version":1,"session":session})),
        )
            .into_response(),
        Err(_) => error(
            StatusCode::SERVICE_UNAVAILABLE,
            "Unable to create Praxis session",
        ),
    }
}

async fn step_praxis_session(
    State(server): State<Server>,
    Path(id): Path<String>,
    headers: HeaderMap,
    bytes: Bytes,
) -> Response {
    if !headers
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.split(';').next() == Some("application/json"))
    {
        return error(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "Expected application/json",
        );
    }
    let request = match cogfabric::strict_json::value(&bytes, 64 * 1024)
        .and_then(|value| Ok(serde_json::from_value::<PraxisSessionStepRequest>(value)?))
    {
        Ok(request) if request.schema_version == 1 => request,
        _ => {
            return error(
                StatusCode::BAD_REQUEST,
                "Invalid Praxis session step request",
            )
        }
    };
    if request.features.is_empty()
        || request.features.len() > 512
        || request
            .features
            .iter()
            .any(|v| !v.is_finite() || v.abs() > 16.0)
    {
        return error(StatusCode::BAD_REQUEST, "Invalid Praxis feature vector");
    }
    let _permit = match server.admission.clone().try_acquire_owned() {
        Ok(permit) => permit,
        Err(_) => {
            return error(
                StatusCode::TOO_MANY_REQUESTS,
                "Server request capacity exhausted",
            )
        }
    };
    let lifecycle = server.native_model_lifecycle.lock().await;
    let identity = match server
        .engine
        .experimental_jev_identity(cogfabric::jev::Role::Praxis)
    {
        Ok(identity) => identity,
        Err(_) => {
            return error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "No native Praxis artifact is enabled",
            )
        }
    };
    if request.features.len() != identity.observation_width {
        return error(
            StatusCode::BAD_REQUEST,
            "Praxis feature vector has the wrong width",
        );
    }
    let claimed = match server.engine.store.claim_praxis_session(
        &id,
        &identity.model_id,
        &identity.artifact_sha256,
        &identity.native_candidate,
    ) {
        Ok(session) => session,
        Err(_) => {
            return error(
                StatusCode::CONFLICT,
                "Praxis session is unavailable or pinned to another artifact",
            )
        }
    };
    drop(lifecycle);
    match server
        .engine
        .infer_experimental_jev_vector(
            cogfabric::jev::Role::Praxis,
            request.features,
            claimed.memory.clone(),
        )
        .await
    {
        Ok(result) => match server
            .engine
            .store
            .finish_praxis_session_step(&claimed, &result.cognition.latent)
        {
            Ok(session) => {
                Json(json!({"schema_version":1,"result":result,"session":session})).into_response()
            }
            Err(_) => error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "Praxis session persistence failed",
            ),
        },
        Err(_) => {
            let _ = server
                .engine
                .store
                .interrupt_praxis_session(&id, claimed.revision);
            error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "Native Praxis inference failed; session was interrupted",
            )
        }
    }
}

async fn close_praxis_session(State(server): State<Server>, Path(id): Path<String>) -> Response {
    let _lifecycle = server.native_model_lifecycle.lock().await;
    match server.engine.store.close_praxis_session(&id) {
        Ok(()) => Json(json!({"schema_version":1,"id":id,"status":"closed"})).into_response(),
        Err(_) => error(
            StatusCode::CONFLICT,
            "Praxis session cannot be closed in its current state",
        ),
    }
}

async fn reload_praxis_candidate(
    State(server): State<Server>,
    headers: HeaderMap,
    bytes: Bytes,
) -> Response {
    if !server.allow_native_praxis_reload {
        return error(
            StatusCode::FORBIDDEN,
            "Native Praxis reload is disabled for this server process",
        );
    }
    if !headers
        .get("content-type")
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.split(';').next() == Some("application/json"))
    {
        return error(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "Expected application/json",
        );
    }
    let request = match cogfabric::strict_json::value(&bytes, 16 * 1024)
        .and_then(|value| Ok(serde_json::from_value::<PraxisReloadRequest>(value)?))
    {
        Ok(request) if request.schema_version == 1 => request,
        _ => return error(StatusCode::BAD_REQUEST, "Invalid Praxis reload request"),
    };
    let _lifecycle = server.native_model_lifecycle.lock().await;
    let engine = server.engine.clone();
    let artifact_root = engine.cfg.home.join("training-artifacts");
    let capability = request.capability;
    let revision = request.expected_selection_revision;
    match tokio::task::spawn_blocking(move || {
        engine.reload_current_native_praxis_candidate(&capability, revision, &artifact_root, true)
    })
    .await
    {
        Ok(Ok(identity)) => Json(json!({
            "schema_version": 1,
            "selection_revision": revision,
            "identity": identity,
            "status": "loaded"
        }))
        .into_response(),
        _ => error(
            StatusCode::CONFLICT,
            "Praxis candidate could not be reloaded for the requested selection",
        ),
    }
}

async fn unload_praxis_candidate(
    State(server): State<Server>,
    headers: HeaderMap,
    bytes: Bytes,
) -> Response {
    if !server.allow_native_praxis_reload {
        return error(
            StatusCode::FORBIDDEN,
            "Native Praxis lifecycle changes are disabled for this server process",
        );
    }
    if !headers
        .get("content-type")
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.split(';').next() == Some("application/json"))
    {
        return error(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "Expected application/json",
        );
    }
    let request = match cogfabric::strict_json::value(&bytes, 16 * 1024)
        .and_then(|value| Ok(serde_json::from_value::<PraxisReloadRequest>(value)?))
    {
        Ok(request) if request.schema_version == 1 => request,
        _ => return error(StatusCode::BAD_REQUEST, "Invalid Praxis unload request"),
    };
    let _lifecycle = server.native_model_lifecycle.lock().await;
    let engine = server.engine.clone();
    let capability = request.capability;
    let revision = request.expected_selection_revision;
    match tokio::task::spawn_blocking(move || {
        engine.unload_current_native_praxis_candidate(&capability, revision, true)
    })
    .await
    {
        Ok(Ok(identity)) => Json(json!({
            "schema_version": 1,
            "selection_revision": revision,
            "identity": identity,
            "status": "unloaded"
        }))
        .into_response(),
        _ => error(
            StatusCode::CONFLICT,
            "Praxis candidate could not be unloaded for the requested selection",
        ),
    }
}

async fn create_noesis_session(
    State(server): State<Server>,
    headers: HeaderMap,
    bytes: Bytes,
) -> Response {
    if !headers
        .get("content-type")
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.split(';').next() == Some("application/json"))
    {
        return error(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "Expected application/json",
        );
    }
    let request = match cogfabric::strict_json::value(&bytes, 64 * 1024)
        .and_then(|value| Ok(serde_json::from_value::<NoesisSessionCreateRequest>(value)?))
    {
        Ok(request) if request.schema_version == 1 => request,
        _ => return error(StatusCode::BAD_REQUEST, "Invalid Noesis session request"),
    };
    let _lifecycle = server.native_model_lifecycle.lock().await;
    let state = match server
        .engine
        .initialize_modular_noesis_state(request.mechanism, request.entity_ids)
    {
        Ok(state) => state,
        Err(_) => {
            return error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "No approved Noesis mechanism is enabled",
            )
        }
    };
    let identity = match server.engine.modular_noesis_identity(request.mechanism) {
        Ok(identity) => identity,
        Err(_) => {
            return error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "No approved Noesis mechanism is enabled",
            )
        }
    };
    match server.engine.store.create_noesis_session(
        request.mechanism,
        &identity.model_id,
        &identity.artifact_sha256,
        identity.native_candidate,
        state,
    ) {
        Ok(session) => (
            StatusCode::CREATED,
            Json(json!({"schema_version":1,"session":session})),
        )
            .into_response(),
        Err(_) => error(
            StatusCode::SERVICE_UNAVAILABLE,
            "Unable to create Noesis session",
        ),
    }
}

async fn step_noesis_session(
    State(server): State<Server>,
    Path(id): Path<String>,
    headers: HeaderMap,
    bytes: Bytes,
) -> Response {
    if !headers
        .get("content-type")
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.split(';').next() == Some("application/json"))
    {
        return error(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "Expected application/json",
        );
    }
    let request = match cogfabric::strict_json::value(&bytes, 512 * 1024)
        .and_then(|value| Ok(serde_json::from_value::<NoesisSessionStepRequest>(value)?))
    {
        Ok(request) if request.schema_version == 1 => request,
        _ => {
            return error(
                StatusCode::BAD_REQUEST,
                "Invalid Noesis session step request",
            )
        }
    };
    let _permit = match server.admission.clone().try_acquire_owned() {
        Ok(permit) => permit,
        Err(_) => {
            return error(
                StatusCode::TOO_MANY_REQUESTS,
                "Server request capacity exhausted",
            )
        }
    };
    let lifecycle = server.native_model_lifecycle.lock().await;
    let identity = match server.engine.modular_noesis_identity(request.mechanism) {
        Ok(identity) => identity,
        Err(_) => {
            return error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "No approved Noesis mechanism is enabled",
            )
        }
    };
    let claimed = match server.engine.store.claim_noesis_session(
        &id,
        identity.mechanism,
        &identity.model_id,
        &identity.artifact_sha256,
        &identity.native_candidate,
    ) {
        Ok(session) => session,
        Err(_) => {
            return error(
                StatusCode::CONFLICT,
                "Noesis session is unavailable or pinned to another artifact",
            )
        }
    };
    let mut claim_guard =
        NoesisSessionClaimGuard::new(&server.engine.store, &claimed.id, claimed.revision);
    drop(lifecycle);
    match server
        .engine
        .infer_modular_noesis(
            claimed.mechanism,
            request.input,
            request.attention_mask,
            request.peer_message,
            claimed.state.clone(),
            request.max_steps,
            request.halt_threshold,
            stop_signal(&server),
        )
        .await
    {
        Ok(result) => match server
            .engine
            .store
            .finish_noesis_session_step(&claimed, result.state.clone())
        {
            Ok(session) => {
                claim_guard.disarm();
                Json(
                    json!({"schema_version":1,"result":jev_noesis_response(result),"session":session}),
                )
                .into_response()
            }
            Err(_) => error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "Noesis session persistence failed",
            ),
        },
        Err(_) => error(
            StatusCode::UNPROCESSABLE_ENTITY,
            "Native Noesis inference failed; session was interrupted",
        ),
    }
}

async fn create_noesis_pair_session(
    State(server): State<Server>,
    headers: HeaderMap,
    bytes: Bytes,
) -> Response {
    if !headers
        .get("content-type")
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.split(';').next() == Some("application/json"))
    {
        return error(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "Expected application/json",
        );
    }
    let request = match cogfabric::strict_json::value(&bytes, 64 * 1024).and_then(|value| {
        Ok(serde_json::from_value::<NoesisPairSessionCreateRequest>(
            value,
        )?)
    }) {
        Ok(request)
            if request.schema_version == 1
                && !request.entity_ids.is_empty()
                && request.entity_ids.len()
                    <= cogfabric::jev_model::modular_noesis::MAX_REASONING_ENTITIES =>
        {
            request
        }
        _ => {
            return error(
                StatusCode::BAD_REQUEST,
                "Invalid Noesis pair session request",
            )
        }
    };
    let _lifecycle = server.native_model_lifecycle.lock().await;
    let contract_sha256 = match server
        .engine
        .validate_modular_noesis_pair_contract(&request.contract)
    {
        Ok(hash) => hash,
        Err(_) => {
            return error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "Noesis pair contract is not loaded",
            )
        }
    };
    let solver_state = match server.engine.initialize_modular_noesis_state(
        cogfabric::jev_model::modular_noesis::NoesisMechanism::Solver,
        request.entity_ids.clone(),
    ) {
        Ok(state) => state,
        Err(_) => {
            return error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "No approved Solver is enabled",
            )
        }
    };
    let critic_state = match server.engine.initialize_modular_noesis_state(
        cogfabric::jev_model::modular_noesis::NoesisMechanism::Critic,
        request.entity_ids,
    ) {
        Ok(state) => state,
        Err(_) => {
            return error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "No approved Critic is enabled",
            )
        }
    };
    match server.engine.store.create_noesis_pair_session(
        &contract_sha256,
        solver_state,
        critic_state,
    ) {
        Ok(session) => (
            StatusCode::CREATED,
            Json(json!({"schema_version":1,"session":session})),
        )
            .into_response(),
        Err(_) => error(
            StatusCode::SERVICE_UNAVAILABLE,
            "Unable to create Noesis pair session",
        ),
    }
}

async fn step_noesis_pair_session(
    State(server): State<Server>,
    Path(id): Path<String>,
    headers: HeaderMap,
    bytes: Bytes,
) -> Response {
    if !headers
        .get("content-type")
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.split(';').next() == Some("application/json"))
    {
        return error(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "Expected application/json",
        );
    }
    let request = match cogfabric::strict_json::value(&bytes, 512 * 1024).and_then(|value| {
        Ok(serde_json::from_value::<NoesisPairSessionStepRequest>(
            value,
        )?)
    }) {
        Ok(request) if request.schema_version == 1 => request,
        _ => {
            return error(
                StatusCode::BAD_REQUEST,
                "Invalid Noesis pair session step request",
            )
        }
    };
    let _permit = match server.admission.clone().try_acquire_owned() {
        Ok(permit) => permit,
        Err(_) => {
            return error(
                StatusCode::TOO_MANY_REQUESTS,
                "Server request capacity exhausted",
            )
        }
    };
    let _lifecycle = server.native_model_lifecycle.lock().await;
    let contract_sha256 = match server
        .engine
        .validate_modular_noesis_pair_contract(&request.contract)
    {
        Ok(hash) => hash,
        Err(_) => return error(StatusCode::CONFLICT, "Noesis pair contract is not loaded"),
    };
    let claimed = match server
        .engine
        .store
        .claim_noesis_pair_session(&id, &contract_sha256)
    {
        Ok(session) => session,
        Err(_) => {
            return error(
                StatusCode::CONFLICT,
                "Noesis pair session is unavailable or pinned to another contract",
            )
        }
    };
    let mut claim_guard =
        NoesisPairSessionClaimGuard::new(&server.engine.store, &claimed.id, claimed.revision);
    match server
        .engine
        .infer_modular_noesis_solver_critic(
            &request.contract,
            request.solver_input,
            request.critic_input,
            request.attention_mask,
            claimed.solver_state.clone(),
            claimed.critic_state.clone(),
            request.max_steps,
            request.halt_threshold,
            stop_signal(&server),
        )
        .await
    {
        Ok(result) => {
            let solver_state = result
                .solver_feedback
                .as_ref()
                .map(|feedback| feedback.state.clone())
                .unwrap_or_else(|| result.solver.state.clone());
            match server.engine.store.finish_noesis_pair_session_step(
                &claimed,
                solver_state,
                result.critic.state.clone(),
            ) {
                Ok(session) => {
                    claim_guard.disarm();
                    Json(json!({"schema_version":1,"result":jev_noesis_pair_response(result),"session":session})).into_response()
                }
                Err(_) => error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "Noesis pair session persistence failed",
                ),
            }
        }
        Err(_) => error(
            StatusCode::UNPROCESSABLE_ENTITY,
            "Native Noesis pair inference failed; session was interrupted",
        ),
    }
}

async fn close_noesis_pair_session(
    State(server): State<Server>,
    Path(id): Path<String>,
) -> Response {
    let _lifecycle = server.native_model_lifecycle.lock().await;
    match server.engine.store.close_noesis_pair_session(&id) {
        Ok(()) => Json(json!({"schema_version":1,"id":id,"status":"closed"})).into_response(),
        Err(_) => error(
            StatusCode::CONFLICT,
            "Noesis pair session cannot be closed in its current state",
        ),
    }
}

async fn create_experimental_jev_pair_session(
    State(server): State<Server>,
    headers: HeaderMap,
    bytes: Bytes,
) -> Response {
    if !headers
        .get("content-type")
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.split(';').next() == Some("application/json"))
    {
        return error(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "Expected application/json",
        );
    }
    let request = match cogfabric::strict_json::value(&bytes, 16 * 1024).and_then(|value| {
        Ok(serde_json::from_value::<
            ExperimentalJevPairSessionCreateRequest,
        >(value)?)
    }) {
        Ok(request)
            if request.schema_version == 1
                && !request.entity_ids.is_empty()
                && request.entity_ids.len() <= 64
                && request.entity_ids.iter().all(|id| {
                    !id.is_empty() && id.len() <= 128 && !id.chars().any(char::is_control)
                }) =>
        {
            request
        }
        _ => {
            return error(
                StatusCode::BAD_REQUEST,
                "Invalid Praxis-Noesis session request",
            )
        }
    };
    let _lifecycle = server.native_model_lifecycle.lock().await;
    match server
        .engine
        .create_experimental_jev_pair_session(request.entity_ids)
    {
        Ok(session) => (
            StatusCode::CREATED,
            Json(json!({"schema_version":1,"session":session})),
        )
            .into_response(),
        Err(_) => error(
            StatusCode::SERVICE_UNAVAILABLE,
            "Unable to create a session for the loaded Praxis-Noesis pair",
        ),
    }
}

async fn inspect_experimental_jev_pair_session(
    State(server): State<Server>,
    Path(id): Path<String>,
) -> Response {
    match server.engine.store.inspect_jev_pair_session(&id) {
        Ok(session) => Json(json!({"schema_version":1,"session":session})).into_response(),
        Err(_) => error(
            StatusCode::NOT_FOUND,
            "Praxis-Noesis session is unavailable",
        ),
    }
}

async fn step_experimental_jev_pair_session(
    State(server): State<Server>,
    Path(id): Path<String>,
    headers: HeaderMap,
    bytes: Bytes,
) -> Response {
    if !headers
        .get("content-type")
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.split(';').next() == Some("application/json"))
    {
        return error(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "Expected application/json",
        );
    }
    let request = match cogfabric::strict_json::value(&bytes, 64 * 1024).and_then(|value| {
        Ok(serde_json::from_value::<
            ExperimentalJevPairSessionStepRequest,
        >(value)?)
    }) {
        Ok(request) if request.schema_version == 1 => request,
        _ => {
            return error(
                StatusCode::BAD_REQUEST,
                "Invalid Praxis-Noesis session step",
            )
        }
    };
    let permit = match server.admission.clone().try_acquire_owned() {
        Ok(permit) => permit,
        Err(_) => {
            return error(
                StatusCode::TOO_MANY_REQUESTS,
                "Server request capacity exhausted",
            )
        }
    };
    let (disconnect_tx, disconnect_rx) = tokio::sync::oneshot::channel();
    let _disconnect_signal = TaskDisconnectSignal(Some(disconnect_tx));
    let engine = server.engine.clone();
    let lifecycle = server.native_model_lifecycle.clone();
    let stopped = stop_signal(&server);
    let execution = tokio::spawn(async move {
        let _permit = permit;
        let _lifecycle = lifecycle.lock_owned().await;
        engine
            .step_experimental_jev_pair_session(
                &id,
                request.expected_revision,
                request.praxis_observation,
                request.noesis_observations,
                request.attention_mask,
                async move {
                    tokio::select! {
                        _ = disconnect_rx => (),
                        _ = stopped => (),
                    }
                },
            )
            .await
    });
    match execution.await {
        Ok(Ok(outcome)) => Json(json!({"schema_version":1,"result":outcome})).into_response(),
        Ok(Err(_)) => error(
            StatusCode::CONFLICT,
            "Praxis-Noesis session step failed, was cancelled, or became stale",
        ),
        Err(_) => error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Praxis-Noesis session worker failed",
        ),
    }
}

async fn step_experimental_jev_pair_native_input_session(
    State(server): State<Server>,
    Path(id): Path<String>,
    headers: HeaderMap,
    bytes: Bytes,
) -> Response {
    if !headers
        .get("content-type")
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.split(';').next() == Some("application/json"))
    {
        return error(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "Expected application/json",
        );
    }
    let request = match cogfabric::strict_json::value(&bytes, 512 * 1024).and_then(|value| {
        Ok(serde_json::from_value::<
            ExperimentalJevPairNativeInputRequest,
        >(value)?)
    }) {
        Ok(request)
            if request.schema_version == 1
                && !request.inputs.is_empty()
                && request.inputs.len() <= cogfabric::native_input::MAX_NATIVE_INPUTS_PER_BATCH =>
        {
            request
        }
        _ => {
            return error(
                StatusCode::BAD_REQUEST,
                "Invalid native input session request",
            )
        }
    };
    let mut inputs = Vec::with_capacity(request.inputs.len());
    for wire in request.inputs {
        let payload = match base64::Engine::decode(
            &base64::engine::general_purpose::STANDARD,
            wire.payload_base64.as_bytes(),
        ) {
            Ok(payload) => payload,
            Err(_) => {
                return error(
                    StatusCode::BAD_REQUEST,
                    "Native input payload is not valid base64",
                )
            }
        };
        match cogfabric::native_input::NativeInput::new(
            wire.input_id,
            wire.modality,
            wire.target,
            wire.provenance,
            payload,
        ) {
            Ok(input) => inputs.push(input),
            Err(_) => {
                return error(
                    StatusCode::BAD_REQUEST,
                    "Native input envelope is invalid or oversized",
                )
            }
        }
    }
    let permit = match server.admission.clone().try_acquire_owned() {
        Ok(permit) => permit,
        Err(_) => {
            return error(
                StatusCode::TOO_MANY_REQUESTS,
                "Server request capacity exhausted",
            )
        }
    };
    let (disconnect_tx, disconnect_rx) = tokio::sync::oneshot::channel();
    let _disconnect_signal = TaskDisconnectSignal(Some(disconnect_tx));
    let engine = server.engine.clone();
    let lifecycle = server.native_model_lifecycle.clone();
    let stopped = stop_signal(&server);
    let execution = tokio::spawn(async move {
        let _permit = permit;
        let _lifecycle = lifecycle.lock_owned().await;
        engine
            .step_experimental_jev_pair_native_inputs(
                &id,
                request.expected_revision,
                inputs,
                request.attention_mask,
                request.execution_device,
                async move {
                    tokio::select! {
                        _ = disconnect_rx => (),
                        _ = stopped => (),
                    }
                },
            )
            .await
    });
    match execution.await {
        Ok(Ok(outcome)) => Json(json!({"schema_version":1,"result":outcome})).into_response(),
        Ok(Err(_)) => error(
            StatusCode::CONFLICT,
            "Native modality session step failed, was cancelled, or became stale",
        ),
        Err(_) => error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Native modality session worker failed",
        ),
    }
}

async fn recover_experimental_jev_pair_session(
    State(server): State<Server>,
    Path(id): Path<String>,
    headers: HeaderMap,
    bytes: Bytes,
) -> Response {
    if !headers
        .get("content-type")
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.split(';').next() == Some("application/json"))
    {
        return error(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "Expected application/json",
        );
    }
    let request = match cogfabric::strict_json::value(&bytes, 4096).and_then(|value| {
        Ok(serde_json::from_value::<
            ExperimentalJevPairSessionRecoverRequest,
        >(value)?)
    }) {
        Ok(request)
            if request.schema_version == 1 && request.operator_confirm_no_external_effects =>
        {
            request
        }
        _ => {
            return error(
                StatusCode::BAD_REQUEST,
                "Recovery requires explicit confirmation that no external effects occurred",
            )
        }
    };
    let _lifecycle = server.native_model_lifecycle.lock().await;
    match server.engine.store.recover_jev_pair_session(
        &id,
        request.expected_revision,
        request.operator_confirm_no_external_effects,
    ) {
        Ok(()) => match server.engine.store.inspect_jev_pair_session(&id) {
            Ok(session) => Json(json!({"schema_version":1,"session":session})).into_response(),
            Err(_) => error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "Recovered session could not be inspected",
            ),
        },
        Err(_) => error(
            StatusCode::CONFLICT,
            "Praxis-Noesis session is not recoverable at that revision",
        ),
    }
}

async fn close_experimental_jev_pair_session(
    State(server): State<Server>,
    Path(id): Path<String>,
) -> Response {
    match server.engine.store.close_jev_pair_session(&id) {
        Ok(()) => Json(json!({"schema_version":1,"id":id,"status":"closed"})).into_response(),
        Err(_) => error(
            StatusCode::CONFLICT,
            "Praxis-Noesis session cannot be closed in its current state",
        ),
    }
}

async fn close_noesis_session(State(server): State<Server>, Path(id): Path<String>) -> Response {
    let _lifecycle = server.native_model_lifecycle.lock().await;
    match server.engine.store.close_noesis_session(&id) {
        Ok(()) => Json(json!({"schema_version":1,"id":id,"status":"closed"})).into_response(),
        Err(_) => error(
            StatusCode::CONFLICT,
            "Noesis session cannot be closed in its current state",
        ),
    }
}

async fn reload_noesis_candidate(
    State(server): State<Server>,
    headers: HeaderMap,
    bytes: Bytes,
) -> Response {
    if !server.allow_native_noesis_reload {
        return error(
            StatusCode::FORBIDDEN,
            "Native Noesis reload is disabled for this server process",
        );
    }
    if !headers
        .get("content-type")
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.split(';').next() == Some("application/json"))
    {
        return error(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "Expected application/json",
        );
    }
    let request = match cogfabric::strict_json::value(&bytes, 16 * 1024)
        .and_then(|value| Ok(serde_json::from_value::<NoesisReloadRequest>(value)?))
    {
        Ok(request) if request.schema_version == 1 => request,
        _ => return error(StatusCode::BAD_REQUEST, "Invalid Noesis reload request"),
    };
    let _lifecycle = server.native_model_lifecycle.lock().await;
    let engine = server.engine.clone();
    let artifact_root = engine.cfg.home.join("training-artifacts");
    let capability = request.capability;
    let mechanism = request.mechanism;
    let revision = request.expected_selection_revision;
    match tokio::task::spawn_blocking(move || {
        engine.reload_current_native_noesis_candidate(
            &capability,
            mechanism,
            revision,
            &artifact_root,
            true,
        )
    })
    .await
    {
        Ok(Ok(identity)) => Json(json!({
            "schema_version": 1,
            "selection_revision": revision,
            "identity": identity,
            "status": "loaded"
        }))
        .into_response(),
        _ => error(
            StatusCode::CONFLICT,
            "Noesis candidate could not be reloaded for the requested selection",
        ),
    }
}

async fn reload_noesis_pair_candidate(
    State(server): State<Server>,
    headers: HeaderMap,
    bytes: Bytes,
) -> Response {
    if !server.allow_native_noesis_reload {
        return error(
            StatusCode::FORBIDDEN,
            "Native Noesis reload is disabled for this server process",
        );
    }
    if !headers
        .get("content-type")
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.split(';').next() == Some("application/json"))
    {
        return error(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "Expected application/json",
        );
    }
    let request = match cogfabric::strict_json::value(&bytes, 16 * 1024)
        .and_then(|value| Ok(serde_json::from_value::<NoesisPairReloadRequest>(value)?))
    {
        Ok(request) if request.schema_version == 1 => request,
        _ => {
            return error(
                StatusCode::BAD_REQUEST,
                "Invalid Noesis pair reload request",
            )
        }
    };
    let _lifecycle = server.native_model_lifecycle.lock().await;
    let engine = server.engine.clone();
    let artifact_root = engine.cfg.home.join("training-artifacts");
    let revision = request.expected_selection_revision;
    match tokio::task::spawn_blocking(move || {
        engine.reload_current_native_noesis_pair_candidate(revision, &artifact_root, true)
    })
    .await
    {
        Ok(Ok(identity)) => Json(json!({
            "schema_version": 1,
            "selection_revision": revision,
            "identity": identity,
            "status": "loaded"
        }))
        .into_response(),
        _ => error(
            StatusCode::CONFLICT,
            "Noesis pair could not be reloaded for the requested selection",
        ),
    }
}

async fn unload_noesis_candidate(
    State(server): State<Server>,
    headers: HeaderMap,
    bytes: Bytes,
) -> Response {
    if !server.allow_native_noesis_reload {
        return error(
            StatusCode::FORBIDDEN,
            "Native Noesis lifecycle operations are disabled for this server process",
        );
    }
    if !headers
        .get("content-type")
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.split(';').next() == Some("application/json"))
    {
        return error(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "Expected application/json",
        );
    }
    let request = match cogfabric::strict_json::value(&bytes, 16 * 1024)
        .and_then(|value| Ok(serde_json::from_value::<NoesisReloadRequest>(value)?))
    {
        Ok(request) if request.schema_version == 1 => request,
        _ => return error(StatusCode::BAD_REQUEST, "Invalid Noesis unload request"),
    };
    let _lifecycle = server.native_model_lifecycle.lock().await;
    let engine = server.engine.clone();
    let capability = request.capability;
    let mechanism = request.mechanism;
    let revision = request.expected_selection_revision;
    match tokio::task::spawn_blocking(move || {
        engine.unload_current_native_noesis_candidate(&capability, mechanism, revision, true)
    })
    .await
    {
        Ok(Ok(identity)) => Json(json!({
            "schema_version": 1,
            "selection_revision": revision,
            "identity": identity,
            "status": "unloaded",
            "new_inference_allowed": false,
            "in_flight_calls_may_finish": true
        }))
        .into_response(),
        _ => error(
            StatusCode::CONFLICT,
            "Noesis candidate could not be unloaded for the requested selection",
        ),
    }
}

async fn run_jev_noesis_step(
    server: &Server,
    request: ModularNoesisStepRequest,
    cancel: impl std::future::Future<Output = ()> + Send,
) -> anyhow::Result<cogfabric::engine::ModularNoesisOutcome> {
    anyhow::ensure!(
        request.schema_version == 1,
        "Unsupported modular Noesis schema"
    );
    let state = match request.state {
        Some(state) => {
            if !request.entity_ids.is_empty() {
                anyhow::ensure!(
                    request.entity_ids == state.entity_ids,
                    "State/entity mismatch"
                );
            }
            state
        }
        None => server
            .engine
            .initialize_modular_noesis_state(request.mechanism, request.entity_ids)?,
    };
    server
        .engine
        .infer_modular_noesis(
            request.mechanism,
            request.input,
            request.attention_mask,
            request.peer_message,
            state,
            request.max_steps,
            request.halt_threshold,
            cancel,
        )
        .await
}

fn jev_noesis_response(result: cogfabric::engine::ModularNoesisOutcome) -> Value {
    json!({
        "schema_version": 1,
        "task_id": result.task_id,
        "mechanism": result.mechanism,
        "model_id": result.model_id,
        "artifact_sha256": result.artifact_sha256,
        "status": result.status,
        "verified": result.verified,
        "elapsed_ms": result.elapsed_ms,
        "state": result.state,
        "candidate_logits": result.candidate_logits,
        "diagnosis_logits": result.diagnosis_logits,
        "control_logits": result.control_logits,
        "halt_probability": result.halt_probability,
        "steps": result.steps,
        "next_peer_message": result.next_peer_message,
    })
}

async fn run_jev_noesis_pair_step(
    server: &Server,
    request: ModularNoesisPairStepRequest,
    cancel: impl std::future::Future<Output = ()> + Send,
) -> anyhow::Result<cogfabric::engine::ModularNoesisPairOutcome> {
    let _lifecycle = server.native_model_lifecycle.lock().await;
    anyhow::ensure!(
        request.schema_version == 1,
        "Unsupported modular Noesis pair schema"
    );
    let solver_state = server.engine.initialize_modular_noesis_state(
        cogfabric::jev_model::modular_noesis::NoesisMechanism::Solver,
        request.entity_ids.clone(),
    )?;
    let critic_state = server.engine.initialize_modular_noesis_state(
        cogfabric::jev_model::modular_noesis::NoesisMechanism::Critic,
        request.entity_ids,
    )?;
    server
        .engine
        .infer_modular_noesis_solver_critic(
            &request.contract,
            request.solver_input,
            request.critic_input,
            request.attention_mask,
            solver_state,
            critic_state,
            request.max_steps,
            request.halt_threshold,
            cancel,
        )
        .await
}

fn jev_noesis_pair_response(result: cogfabric::engine::ModularNoesisPairOutcome) -> Value {
    let mut response = json!({
        "schema_version": result.format_version,
        "pair_contract_sha256": result.pair_contract_sha256,
        "status": result.status,
        "verified": result.verified,
        "solver": jev_noesis_response(result.solver),
        "critic": jev_noesis_response(result.critic),
    });
    if let Some(feedback) = result.solver_feedback {
        response["solver_feedback"] = json!(jev_noesis_response(feedback));
    }
    response
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ChatRequest {
    model: String,
    /// Optional immutable project context for one-goal Engine aliases only.
    #[serde(default)]
    cgf_project: Option<String>,
    messages: Vec<Value>,
    #[serde(default)]
    tools: Vec<Tool>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    stream_options: Option<Value>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f64>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    n: Option<u32>,
    #[serde(default)]
    parallel_tool_calls: Option<bool>,
    #[serde(default)]
    store: Option<bool>,
}
fn normalize(raw: ChatRequest) -> anyhow::Result<(String, Turn, bool, bool, Option<String>)> {
    if raw.store == Some(true)
        || raw.n.is_some_and(|n| n != 1)
        || (raw.max_tokens.is_some() && raw.max_completion_tokens.is_some())
        || raw.messages.len() > 256
    {
        anyhow::bail!("Only one choice and one output-token limit are supported")
    }
    if raw.stream_options.as_ref().is_some_and(|v| {
        v.as_object().is_none_or(|o| {
            o.keys().any(|k| k != "include_usage")
                || o.get("include_usage").is_some_and(|n| !n.is_boolean())
        })
    }) {
        anyhow::bail!("Invalid stream options")
    }
    let usage = raw
        .stream_options
        .as_ref()
        .is_some_and(|v| v["include_usage"] == true);
    if let Some(reference) = &raw.cgf_project {
        cogfabric::projects::Selection::parse(reference)?;
    }
    let mut messages = Vec::new();
    for mut m in raw.messages {
        if m.get("tool_calls").is_some_and(Value::is_null) {
            m.as_object_mut()
                .ok_or_else(|| anyhow::anyhow!("Invalid message"))?
                .remove("tool_calls");
        }
        if let Some(parts) = m.get("content").and_then(Value::as_array) {
            let mut text = String::new();
            for part in parts {
                if !part.as_object().is_some_and(|object| object.len() == 2)
                    || part["type"] != "text"
                    || part["text"].as_str().is_none()
                {
                    anyhow::bail!("Only text conversation content is supported")
                }
                text.push_str(part["text"].as_str().unwrap());
            }
            m["content"] = json!(text);
        }
        messages.push(
            serde_json::from_value::<Message>(m)
                .map_err(|_| anyhow::anyhow!("Unsupported conversation message fields"))?,
        );
    }
    // This flag narrows how many proposals may be returned; it never enables execution.
    let request = Turn {
        messages,
        tools: raw.tools,
        tool_choice: raw.tool_choice,
        max_tokens: raw.max_tokens.or(raw.max_completion_tokens),
        temperature: raw.temperature,
        reasoning_effort: raw.reasoning_effort,
        parallel_tool_calls: raw.parallel_tool_calls,
    };
    request.validate()?;
    Ok((
        raw.model,
        request,
        raw.stream,
        usage && raw.stream,
        raw.cgf_project,
    ))
}
fn timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}
fn response(result: TurnResult, model: &str) -> Value {
    let c = result.completion;
    json!({"id":format!("chatcmpl-{}",result.task_id),"object":"chat.completion","created":timestamp(),"model":model,
        "choices":[{"index":0,"message":{"role":"assistant","content":c.content,"tool_calls":if c.tool_calls.is_empty(){Value::Null}else{json!(c.tool_calls)}},"finish_reason":c.finish_reason}],
        "usage":usage(c.input_tokens,c.output_tokens)})
}
fn usage(input: Option<u64>, output: Option<u64>) -> Value {
    match (input, output) {
        (Some(i), Some(o)) => {
            json!({"prompt_tokens":i,"completion_tokens":o,"total_tokens":i.saturating_add(o)})
        }
        _ => Value::Null,
    }
}
async fn execute(
    server: &Server,
    model: &str,
    request: Turn,
    project_ref: Option<String>,
    cancel: impl std::future::Future<Output = ()>,
) -> anyhow::Result<TurnResult> {
    let mut stopped = server.stop.subscribe();
    let cancel = async move {
        if *stopped.borrow() {
            return;
        }
        tokio::select! { _ = cancel => (), _ = stopped.changed() => () }
    };
    if model == MODEL {
        if project_ref.is_some() {
            anyhow::bail!("Project selection is supported only by collective Engine aliases")
        }
        return server
            .agent
            .run_language_interface_until(request, cancel)
            .await;
    }
    let mode = model
        .strip_prefix("cogfabric-")
        .filter(|m| matches!(*m, "fast" | "standard" | "deep" | "research"))
        .ok_or_else(|| anyhow::anyhow!("Unknown served model"))?;
    validate_collective_request(&request)?;
    let result = server
        .engine
        .run_with_options(
            request.messages[0].content.as_deref().unwrap_or(""),
            mode,
            cogfabric::language::TaskOptions {
                project_ref,
                explain: server.engine.cfg.synthesize_results,
                ..Default::default()
            },
            cancel,
        )
        .await?;
    if !matches!(
        result.status.as_str(),
        "completed" | "unverified" | "demo" | "needs_clarification"
    ) {
        anyhow::bail!("Collective task did not produce an answer")
    }
    Ok(TurnResult {
        task_id: result.task_id,
        completion: cogfabric::agent::Completion {
            content: Some(result.answer),
            tool_calls: Vec::new(),
            model: model.into(),
            finish_reason: "stop".into(),
            input_tokens: result.resources.input_tokens,
            output_tokens: result.resources.output_tokens,
        },
    })
}
fn validate_collective_request(request: &Turn) -> anyhow::Result<()> {
    if !request.tools.is_empty()
        || request.messages.len() != 1
        || request.messages[0].role != "user"
        || request.messages[0]
            .content
            .as_deref()
            .is_none_or(|s| s.trim().is_empty() || s.len() > 12000)
        || request.max_tokens.is_some()
        || request.temperature.is_some()
        || request.reasoning_effort.is_some()
        || request.tool_choice.as_ref().is_some_and(|v| v != "none")
    {
        anyhow::bail!("Collective models accept one user goal and operator-configured budgets; use cogfabric-agent for conversations and tools")
    }
    Ok(())
}

async fn chat(State(server): State<Server>, headers: HeaderMap, bytes: Bytes) -> Response {
    if !headers
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.split(';').next() == Some("application/json"))
    {
        return error(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "Expected application/json",
        );
    }
    let raw = match cogfabric::strict_json::value(&bytes, 512 * 1024)
        .and_then(|value| Ok(serde_json::from_value::<ChatRequest>(value)?))
    {
        Ok(v) => v,
        Err(_) => {
            return error(
                StatusCode::BAD_REQUEST,
                "Invalid or unsupported chat request",
            )
        }
    };
    let parallel = raw.parallel_tool_calls.unwrap_or(true);
    let (model, request, stream, include_usage, project_ref) = match normalize(raw) {
        Ok(v) => v,
        Err(_) => {
            return error(
                StatusCode::BAD_REQUEST,
                "Invalid conversation, tool definitions or request options",
            )
        }
    };
    if ![
        MODEL,
        "cogfabric-fast",
        "cogfabric-standard",
        "cogfabric-deep",
        "cogfabric-research",
    ]
    .contains(&model.as_str())
    {
        return error(StatusCode::NOT_FOUND, "Unknown served model");
    }
    if model == MODEL && server.agent.validate(&request).is_err() {
        return error(
            StatusCode::BAD_REQUEST,
            "Request exceeds core admission limits",
        );
    }
    if model == MODEL && request.validate_language_interface_only().is_err() {
        return error(
            StatusCode::BAD_REQUEST,
            "cogfabric-agent accepts plain-text conversations only; tool selection and cognitive continuations are disabled",
        );
    }
    if model == MODEL && project_ref.is_some() {
        return error(
            StatusCode::BAD_REQUEST,
            "cgf_project is supported only by one-goal collective Engine aliases",
        );
    }
    if model != MODEL && validate_collective_request(&request).is_err() {
        return error(StatusCode::BAD_REQUEST,"Collective models accept one user goal with operator-configured budgets; use cogfabric-agent for conversations and tools");
    }
    if let Some(reference) = project_ref.as_deref() {
        if server.engine.store.project_profile(reference).is_err() {
            return error(
                StatusCode::BAD_REQUEST,
                "Unknown or invalid cgf_project profile",
            );
        }
    }
    let permit = match server.admission.clone().try_acquire_owned() {
        Ok(p) => p,
        Err(_) => {
            return error(
                StatusCode::TOO_MANY_REQUESTS,
                "Server request capacity exhausted",
            )
        }
    };
    if !stream {
        let _permit = permit;
        return match execute(&server, &model, request, project_ref, std::future::pending()).await {
            Ok(r) if parallel || r.completion.tool_calls.len() <= 1 => {
                Json(response(r, &model)).into_response()
            }
            _ => error(
                StatusCode::BAD_GATEWAY,
                "Core inference did not produce a valid completion; check provider context length, model availability and operator limits",
            ),
        };
    }
    let (tx, rx) = mpsc::channel::<String>(4);
    tokio::spawn(async move {
        let _permit = permit;
        let result = execute(&server, &model, request, project_ref, tx.closed()).await;
        let produce = async {
            match result {
                Ok(r) if parallel || r.completion.tool_calls.len() <= 1 => {
                    let full = response(r, &model);
                    let id = full["id"].clone();
                    let created = full["created"].clone();
                    let chunk = |delta: Value, finish: Value| {
                        json!({"id":id,"object":"chat.completion.chunk","created":created,"model":model,"choices":[{"index":0,"delta":delta,"finish_reason":finish}]}).to_string()
                    };
                    if tx
                        .send(chunk(json!({"role":"assistant"}), Value::Null))
                        .await
                        .is_err()
                    {
                        return;
                    }
                    if let Some(text) = full["choices"][0]["message"]["content"].as_str() {
                        // Buffered provider completion, incrementally framed for client compatibility.
                        for part in text.chars().collect::<Vec<_>>().chunks(1024) {
                            if tx
                                .send(chunk(
                                    json!({"content":part.iter().collect::<String>()}),
                                    Value::Null,
                                ))
                                .await
                                .is_err()
                            {
                                return;
                            }
                        }
                    }
                    if let Some(calls) = full["choices"][0]["message"]["tool_calls"].as_array() {
                        for (index, call) in calls.iter().enumerate() {
                            let mut call = call.clone();
                            call["index"] = json!(index);
                            if tx
                                .send(chunk(json!({"tool_calls":[call]}), Value::Null))
                                .await
                                .is_err()
                            {
                                return;
                            }
                        }
                    }
                    if tx
                        .send(chunk(
                            json!({}),
                            full["choices"][0]["finish_reason"].clone(),
                        ))
                        .await
                        .is_err()
                    {
                        return;
                    }
                    if include_usage {
                        let _=tx.send(json!({"id":id,"object":"chat.completion.chunk","created":created,"model":model,"choices":[],"usage":full["usage"]}).to_string()).await;
                    }
                }
                _ => {
                    let _=tx.send(json!({"error":{"message":"Core inference did not produce a valid completion; check provider context length, model availability and operator limits","type":"server_error"}}).to_string()).await;
                }
            }
            let _ = tx.send("[DONE]".into()).await;
        };
        let _ = tokio::time::timeout(Duration::from_secs(30), produce).await;
    });
    let events = stream::unfold(rx, |mut rx| async {
        rx.recv()
            .await
            .map(|data| (Ok::<_, Infallible>(Event::default().data(data)), rx))
    });
    Sse::new(events)
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(5)))
        .into_response()
}

#[cfg(test)]
mod noesis_pair_claim_guard_tests {
    use super::NoesisPairSessionClaimGuard;
    use cogfabric::{
        jev_model::modular_noesis::{ModularNoesisState, NoesisMechanism},
        store::Store,
    };

    fn state(mechanism: NoesisMechanism, cycle: u64) -> ModularNoesisState {
        ModularNoesisState {
            format_version: cogfabric::jev_model::modular_noesis::MODULAR_NOESIS_STATE_VERSION,
            mechanism,
            model_id: format!("noesis.{}.guard-test", mechanism.canonical_name()),
            artifact_sha256: if mechanism == NoesisMechanism::Solver {
                "a".repeat(64)
            } else {
                "b".repeat(64)
            },
            cycle,
            entity_ids: vec!["guard-test".into()],
            latent: vec![0.0; 4],
            memory: vec![0.0; 4],
            hypotheses: vec![],
            actions: vec![],
        }
    }

    #[test]
    fn dropping_a_claim_guard_interrupts_the_uncommitted_pair_session() {
        let store = Store::in_memory().unwrap();
        let contract = "c".repeat(64);
        let session = store
            .create_noesis_pair_session(
                &contract,
                state(NoesisMechanism::Solver, 0),
                state(NoesisMechanism::Critic, 0),
            )
            .unwrap();
        let claimed = store
            .claim_noesis_pair_session(&session.id, &contract)
            .unwrap();
        let guard = NoesisPairSessionClaimGuard::new(&store, &session.id, claimed.revision);
        drop(guard);

        assert!(store
            .finish_noesis_pair_session_step(
                &claimed,
                state(NoesisMechanism::Solver, 2),
                state(NoesisMechanism::Critic, 2),
            )
            .is_err());
    }
}
