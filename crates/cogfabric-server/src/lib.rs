//! HTTP transport only. Reasoning, policy and persistence live in `cogfabric`.
mod listener;
use anyhow::Context;
use axum::{
    body::Bytes,
    extract::{DefaultBodyLimit, Path, Query, Request, State},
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
pub const NATIVE_MODEL: &str = "cogfabric-native";
/// Explicitly selected, jointly trained Praxis–Noesis–decoder candidate.
/// Unlike `cogfabric-agent`, this model has no provider-backed language path.
pub const DEVELOPER_MODEL: &str = "cogfabric-developer";
#[derive(Clone)]
pub struct Server {
    agent: AgentRuntime,
    engine: Engine,
    token: [u8; 32],
    admission: Arc<Semaphore>,
    requests: Arc<Semaphore>,
    stop: Arc<watch::Sender<bool>>,
    native_model_lifecycle: Arc<tokio::sync::Mutex<()>>,
    native_decoder: Option<Arc<cogfabric::jev_model::native_decoder::LoadedNativeDecoder>>,
    native_execution_device: cogfabric::native_input::ExecutionDevice,
    native_pipeline_only: bool,
    allow_native_noesis_reload: bool,
    allow_native_praxis_reload: bool,
    allow_joint_developer_reload: bool,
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
            native_decoder: None,
            native_execution_device: cogfabric::native_input::ExecutionDevice::Cpu,
            native_pipeline_only: false,
            allow_native_noesis_reload: false,
            allow_native_praxis_reload: false,
            allow_joint_developer_reload: false,
        })
    }

    /// Pin an explicitly approved local native byte decoder for the
    /// OpenAI-compatible `cogfabric-native` route. There is no provider fallback.
    pub fn with_native_decoder(
        mut self,
        decoder: Option<Arc<cogfabric::jev_model::native_decoder::LoadedNativeDecoder>>,
        execution_device: cogfabric::native_input::ExecutionDevice,
    ) -> Self {
        self.native_decoder = decoder;
        self.native_execution_device = execution_device;
        self
    }

    /// Require every chat completion to use direct native encoders, Jev and
    /// the native decoder. This mode has no external-provider route.
    pub fn with_native_pipeline_only(mut self, enabled: bool) -> Self {
        self.native_pipeline_only = enabled;
        self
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
            self.engine = self
                .engine
                .clone()
                .with_empty_modular_noesis_registry(true)?;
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

    /// Permit authenticated replacement or unloading of the persisted joint
    /// developer selection. Startup and each request require operator approval.
    pub fn with_joint_developer_reload(
        mut self,
        enabled: bool,
        human_approve: bool,
    ) -> anyhow::Result<Self> {
        if enabled {
            cogfabric::security::authorize("human-cli", "model.select")?;
            anyhow::ensure!(
                human_approve,
                "Joint developer reload requires startup approval"
            );
        }
        self.allow_joint_developer_reload = enabled;
        Ok(self)
    }
    pub fn router(self) -> Router {
        Router::new()
            .route("/v1/models", get(models))
            .route("/v1/native-models/residency", get(native_model_residency))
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
                "/v1/jev/praxis-noesis-sessions/{id}/data",
                get(read_experimental_jev_pair_session_data),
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
            .route(
                "/v1/jev/developer/reload",
                post(reload_joint_developer_candidate),
            )
            .route(
                "/v1/jev/developer/unload",
                post(unload_joint_developer_candidate),
            )
            .route(
                "/v1/jev/developer-sessions/{id}/recover",
                post(recover_joint_developer_session),
            )
            .route(
                "/v1/jev/developer-sessions/{id}/close",
                post(close_joint_developer_session),
            )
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
            .layer(DefaultBodyLimit::max(3 * 1024 * 1024))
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
    #[serde(default)]
    execution_device: Option<cogfabric::native_input::ExecutionDevice>,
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

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct JointDeveloperReloadRequest {
    schema_version: u16,
    expected_selection_revision: u32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct JointDeveloperRecoverRequest {
    schema_version: u16,
    expected_revision: u32,
    confirm_no_external_effects: bool,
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
        NATIVE_MODEL,
        DEVELOPER_MODEL,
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

/// Authenticated operator view of the durable native-model population and the
/// roles resident in this Engine. Size values remain estimates from manifests.
async fn native_model_residency(State(server): State<Server>) -> Response {
    match server.engine.native_model_residency_snapshot() {
        Ok(mut snapshot) => {
            // This is a whole-device sample from the existing bounded GPU
            // telemetry path. It must not be interpreted as model-attributed
            // VRAM or as a hard admission guarantee.
            snapshot.whole_device_gpu_telemetry =
                Some(cogfabric::gpu::sample().await.unwrap_or_else(|_| {
                    json!({
                        "status": "unavailable",
                        "devices": null,
                        "reason": "GPU telemetry unavailable",
                        "scope": "whole_device",
                        "task_attributed": false,
                        "energy_joules": null
                    })
                }));
            Json(snapshot).into_response()
        }
        Err(_) => error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Native model residency is unavailable",
        ),
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TaskRequest {
    schema_version: u16,
    goal: String,
    mode: String,
}

async fn run_task(State(server): State<Server>, headers: HeaderMap, bytes: Bytes) -> Response {
    if server.native_pipeline_only {
        return error(
            StatusCode::SERVICE_UNAVAILABLE,
            "Native pipeline-only mode disables generic task execution",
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
    if server.native_pipeline_only {
        return error(
            StatusCode::SERVICE_UNAVAILABLE,
            "Native pipeline-only mode disables provider-backed task execution",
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

async fn reload_joint_developer_candidate(
    State(server): State<Server>,
    headers: HeaderMap,
    bytes: Bytes,
) -> Response {
    if !server.allow_joint_developer_reload {
        return error(
            StatusCode::FORBIDDEN,
            "Joint developer reload is disabled for this server process",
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
    let request = match cogfabric::strict_json::value(&bytes, 16 * 1024).and_then(|value| {
        Ok(serde_json::from_value::<JointDeveloperReloadRequest>(
            value,
        )?)
    }) {
        Ok(request) if request.schema_version == 1 => request,
        _ => {
            return error(
                StatusCode::BAD_REQUEST,
                "Invalid joint developer reload request",
            )
        }
    };
    let _lifecycle = server.native_model_lifecycle.lock().await;
    let engine = server.engine.clone();
    let artifact_root = engine.cfg.home.join("training-artifacts");
    let revision = request.expected_selection_revision;
    match tokio::task::spawn_blocking(move || {
        engine.reload_current_joint_developer_candidate(
            "developer.agent",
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
            "Joint developer candidate could not be reloaded for the requested selection",
        ),
    }
}

async fn unload_joint_developer_candidate(
    State(server): State<Server>,
    headers: HeaderMap,
    bytes: Bytes,
) -> Response {
    if !server.allow_joint_developer_reload {
        return error(
            StatusCode::FORBIDDEN,
            "Joint developer lifecycle changes are disabled for this server process",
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
    let request = match cogfabric::strict_json::value(&bytes, 16 * 1024).and_then(|value| {
        Ok(serde_json::from_value::<JointDeveloperReloadRequest>(
            value,
        )?)
    }) {
        Ok(request) if request.schema_version == 1 => request,
        _ => {
            return error(
                StatusCode::BAD_REQUEST,
                "Invalid joint developer unload request",
            )
        }
    };
    let _lifecycle = server.native_model_lifecycle.lock().await;
    let engine = server.engine.clone();
    let revision = request.expected_selection_revision;
    match tokio::task::spawn_blocking(move || {
        engine.unload_current_joint_developer_candidate("developer.agent", revision, true)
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
            "Joint developer candidate could not be unloaded for the requested selection",
        ),
    }
}

async fn recover_joint_developer_session(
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
    let request = match cogfabric::strict_json::value(&bytes, 16 * 1024).and_then(|value| {
        Ok(serde_json::from_value::<JointDeveloperRecoverRequest>(
            value,
        )?)
    }) {
        Ok(request) if request.schema_version == 1 => request,
        _ => {
            return error(
                StatusCode::BAD_REQUEST,
                "Invalid joint developer session recovery request",
            )
        }
    };
    if !request.confirm_no_external_effects {
        return error(
            StatusCode::FORBIDDEN,
            "Recovery requires explicit confirmation that no external effect occurred",
        );
    }
    let _lifecycle = server.native_model_lifecycle.lock().await;
    let engine = server.engine.clone();
    let revision = request.expected_revision;
    match tokio::task::spawn_blocking(move || {
        engine.recover_joint_developer_session(&id, revision, true)
    })
    .await
    {
        Ok(Ok(())) => Json(json!({
            "schema_version": 1,
            "revision": revision.saturating_add(1),
            "status": "active"
        }))
        .into_response(),
        _ => error(
            StatusCode::CONFLICT,
            "Joint developer session could not be recovered at the requested revision",
        ),
    }
}

async fn close_joint_developer_session(
    State(server): State<Server>,
    Path(id): Path<String>,
) -> Response {
    let _lifecycle = server.native_model_lifecycle.lock().await;
    match server.engine.close_joint_developer_session(&id) {
        Ok(()) => Json(json!({
            "schema_version": 1,
            "id": id,
            "status": "closed"
        }))
        .into_response(),
        Err(_) => error(
            StatusCode::CONFLICT,
            "Joint developer session cannot be closed in its current state",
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

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NativeSessionDataQuery {
    #[serde(default)]
    from_cycle: u32,
    #[serde(default = "native_data_default_limit")]
    limit: usize,
}

fn native_data_default_limit() -> usize {
    128
}

async fn read_experimental_jev_pair_session_data(
    State(server): State<Server>,
    Path(id): Path<String>,
    Query(query): Query<NativeSessionDataQuery>,
) -> Response {
    if !(1..=1024).contains(&query.limit) {
        return error(
            StatusCode::BAD_REQUEST,
            "Native session data page size exceeds limits",
        );
    }
    match server
        .engine
        .read_native_session_data(&id, query.from_cycle, query.limit)
    {
        Ok(records) => {
            let data = records.into_iter().map(|record| json!({
                "session_id":record.session_id,
                "cycle":record.cycle,
                "sequence":record.sequence,
                "kind":record.kind,
                "record_id":record.record_id,
                "media_type":record.media_type,
                "metadata":record.metadata,
                "payload_base64":base64::Engine::encode(&base64::engine::general_purpose::STANDARD, &record.payload),
                "representation":record.representation,
                "payload_sha256":record.payload_sha256,
            })).collect::<Vec<_>>();
            Json(json!({"schema_version":1,"records":data})).into_response()
        }
        Err(_) => error(StatusCode::NOT_FOUND, "Native session data is unavailable"),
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
    let request = match cogfabric::strict_json::value(&bytes, 3 * 1024 * 1024).and_then(|value| {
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
    let execution_device = request
        .execution_device
        .unwrap_or(server.native_execution_device);
    if execution_device != server.native_execution_device {
        return error(
            StatusCode::BAD_REQUEST,
            "Native execution device is pinned at server startup",
        );
    }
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
                execution_device,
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
    /// Client-declared source-repository provenance for later reviewed episode
    /// curation. It is untrusted metadata and never grants runtime authority.
    #[serde(default)]
    cgf_repository: Option<cogfabric::agent::ClientRepositoryContext>,
    /// Durable native session returned by `cogfabric-native`. Supplying this
    /// on `cogfabric-agent` selects native processing for correlated results.
    #[serde(default, alias = "cgf_native_session_id")]
    native_session_id: Option<String>,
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
    response_format: Option<Value>,
    /// Native output mode extension: `text`, `code`, `structured`, or `patch`.
    #[serde(default)]
    native_output: Option<String>,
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
#[derive(Clone)]
struct NativeChatInput {
    input_id: String,
    modality: cogfabric::native_input::Modality,
    payload: Vec<u8>,
    source_id: String,
    tool_call_id: Option<String>,
    media_type: String,
}

#[derive(Clone)]
struct NativeOutputConstraint {
    mode: String,
    schema: Option<Value>,
}

type NormalizedChat = (
    String,
    Turn,
    bool,
    bool,
    Option<String>,
    Option<String>,
    Vec<NativeChatInput>,
    NativeOutputConstraint,
);

fn native_output_constraint(
    native_output: Option<String>,
    response_format: Option<Value>,
) -> anyhow::Result<NativeOutputConstraint> {
    let mut mode = native_output.unwrap_or_else(|| "text".into());
    let mut schema = None;
    if let Some(format) = response_format {
        match format.get("type").and_then(Value::as_str) {
            Some("text") if format.as_object().is_some_and(|object| object.len() == 1) => {
                mode = "text".into()
            }
            Some("json_object") if format.as_object().is_some_and(|object| object.len() == 1) => {
                mode = "structured".into()
            }
            Some("json_schema") => {
                let inner = format
                    .get("json_schema")
                    .and_then(Value::as_object)
                    .ok_or_else(|| anyhow::anyhow!("Invalid response_format schema"))?;
                if inner.keys().any(|key| {
                    !matches!(key.as_str(), "name" | "description" | "strict" | "schema")
                }) || !inner
                    .get("name")
                    .and_then(Value::as_str)
                    .is_some_and(|name| !name.is_empty() && name.len() <= 64)
                    || inner.get("strict").is_some_and(|value| !value.is_boolean())
                {
                    anyhow::bail!("Invalid response_format schema metadata")
                }
                let value = inner
                    .get("schema")
                    .filter(|value| value.is_object())
                    .cloned()
                    .ok_or_else(|| anyhow::anyhow!("response_format requires an object schema"))?;
                mode = "structured".into();
                schema = Some(value);
            }
            _ => anyhow::bail!("Unsupported response_format"),
        }
    }
    if !matches!(mode.as_str(), "text" | "code" | "structured" | "patch") {
        anyhow::bail!("Unsupported native output mode")
    }
    Ok(NativeOutputConstraint { mode, schema })
}

fn normalize(raw: ChatRequest) -> anyhow::Result<NormalizedChat> {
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
    let mut native_inputs = Vec::new();
    let explicitly_native = !raw.tools.is_empty()
        || raw.native_output.is_some()
        || raw.response_format.is_some()
        || raw.messages.iter().any(|message| {
            message.get("modality").is_some()
                || message.get("role").and_then(Value::as_str) == Some("tool")
                || message
                    .get("content")
                    .and_then(Value::as_str)
                    .is_some_and(looks_like_code)
        });
    let native_route = raw.model == NATIVE_MODEL
        || raw.model == DEVELOPER_MODEL
        || raw.native_session_id.is_some()
        || explicitly_native;
    for (message_index, mut m) in raw.messages.into_iter().enumerate() {
        let role = m
            .get("role")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow::anyhow!("Invalid message role"))?
            .to_owned();
        let message_modality = m
            .as_object_mut()
            .and_then(|object| object.remove("modality"))
            .map(serde_json::from_value::<cogfabric::native_input::Modality>)
            .transpose()?;
        if m.get("tool_calls").is_some_and(Value::is_null) {
            m.as_object_mut()
                .ok_or_else(|| anyhow::anyhow!("Invalid message"))?
                .remove("tool_calls");
        }
        let mut native_parts = Vec::<(
            Option<String>,
            cogfabric::native_input::Modality,
            Vec<u8>,
            String,
        )>::new();
        if let Some(content) = m.get("content").cloned() {
            if let Some(text) = content.as_str() {
                let is_tool = role == "tool";
                if (native_route && role != "assistant") || is_tool || message_modality.is_some() {
                    let modality = if is_tool {
                        cogfabric::native_input::Modality::StructuredToolResult
                    } else {
                        message_modality.unwrap_or(if looks_like_code(text) {
                            cogfabric::native_input::Modality::SourceCode
                        } else {
                            cogfabric::native_input::Modality::Tokens
                        })
                    };
                    native_parts.push((
                        None,
                        modality,
                        text.as_bytes().to_vec(),
                        match modality {
                            cogfabric::native_input::Modality::StructuredToolResult => {
                                "application/json"
                            }
                            cogfabric::native_input::Modality::Binary => "application/octet-stream",
                            _ => "text/plain",
                        }
                        .to_owned(),
                    ));
                }
            } else if let Some(parts) = content.as_array() {
                let mut text = String::new();
                for part in parts {
                    if part.as_object().is_some_and(|object| object.len() == 2)
                        && part["type"] == "text"
                        && part["text"].as_str().is_some()
                    {
                        let value = part["text"].as_str().unwrap();
                        text.push_str(value);
                        if (native_route && role != "assistant") || message_modality.is_some() {
                            let modality = if role == "tool" {
                                cogfabric::native_input::Modality::StructuredToolResult
                            } else {
                                message_modality.unwrap_or(if looks_like_code(value) {
                                    cogfabric::native_input::Modality::SourceCode
                                } else {
                                    cogfabric::native_input::Modality::Tokens
                                })
                            };
                            native_parts.push((
                                None,
                                modality,
                                value.as_bytes().to_vec(),
                                if role == "tool" {
                                    "application/json"
                                } else {
                                    "text/plain"
                                }
                                .to_owned(),
                            ));
                        }
                    } else if part.as_object().is_some_and(|object| {
                        object.contains_key("type")
                            && object.contains_key("modality")
                            && object.contains_key("payload_base64")
                            && object.keys().all(|key| {
                                matches!(
                                    key.as_str(),
                                    "type"
                                        | "modality"
                                        | "payload_base64"
                                        | "input_id"
                                        | "media_type"
                                )
                            })
                    }) && part["type"] == "native_input"
                        && part["modality"].is_string()
                        && part["payload_base64"].is_string()
                        && (part.get("input_id").is_none() || part["input_id"].is_string())
                    {
                        let modality: cogfabric::native_input::Modality =
                            serde_json::from_value(part["modality"].clone())?;
                        let payload = base64::Engine::decode(
                            &base64::engine::general_purpose::STANDARD,
                            part["payload_base64"].as_str().unwrap().as_bytes(),
                        )?;
                        let input_id = part
                            .get("input_id")
                            .and_then(Value::as_str)
                            .map(str::to_owned);
                        let media_type = part
                            .get("media_type")
                            .and_then(Value::as_str)
                            .unwrap_or("application/octet-stream")
                            .to_owned();
                        native_parts.push((input_id, modality, payload, media_type));
                        text.push_str("[native input]");
                    } else {
                        anyhow::bail!("Unsupported conversation content part")
                    }
                }
                m["content"] = json!(text);
            } else if native_route {
                let bytes = serde_json::to_vec(&content)?;
                let text = serde_json::to_string(&content)?;
                native_parts.push((
                    None,
                    message_modality
                        .unwrap_or(cogfabric::native_input::Modality::StructuredToolResult),
                    bytes,
                    "application/json".into(),
                ));
                m["content"] = json!(text);
            }
        } else if !role.starts_with("assistant") {
            anyhow::bail!("Message content is required")
        }
        for (part_index, (input_id, modality, payload, media_type)) in
            native_parts.into_iter().enumerate()
        {
            let tool_call_id = m
                .get("tool_call_id")
                .and_then(Value::as_str)
                .map(str::to_owned);
            native_inputs.push(NativeChatInput {
                input_id: input_id
                    .unwrap_or_else(|| format!("message-{message_index}-part-{part_index}")),
                modality,
                payload,
                source_id: format!("message-{message_index}"),
                tool_call_id,
                media_type,
            });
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
        repository_context: raw.cgf_repository,
    };
    request.validate()?;
    let output_constraint = native_output_constraint(raw.native_output, raw.response_format)?;
    if native_route {
        for tool in &request.tools {
            validate_schema_definition(&tool.function.parameters, 0)?;
        }
        if let Some(schema) = &output_constraint.schema {
            validate_schema_definition(schema, 0)?;
        }
    }
    Ok((
        raw.model,
        request,
        raw.stream,
        usage && raw.stream,
        raw.cgf_project,
        raw.native_session_id,
        native_inputs,
        output_constraint,
    ))
}

fn route_plain_messages_to_native_tokens(raw: &mut ChatRequest) {
    for message in &mut raw.messages {
        if message.get("modality").is_none()
            && message
                .get("role")
                .and_then(Value::as_str)
                .is_some_and(|role| role != "assistant" && role != "tool")
            && message
                .get("content")
                .and_then(Value::as_str)
                .is_some_and(|content| !looks_like_code(content))
        {
            message["modality"] = json!(cogfabric::native_input::Modality::Tokens);
        }
    }
}
fn looks_like_code(text: &str) -> bool {
    let value = text.trim_start();
    value.contains("```")
        || [
            "fn ", "pub fn ", "use ", "struct ", "enum ", "impl ", "def ", "class ", "import ",
        ]
        .iter()
        .any(|prefix| value.starts_with(prefix))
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

#[derive(Clone)]
struct NativeStream {
    tx: mpsc::Sender<String>,
    id: String,
    created: u64,
    model: String,
    tool_call_id: Option<String>,
    tool_name: Option<String>,
    first_tool_delta: Arc<std::sync::atomic::AtomicBool>,
}

impl NativeStream {
    fn send_delta(&self, delta: Value) -> anyhow::Result<()> {
        let chunk = json!({
            "id": self.id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model,
            "choices": [{"index":0,"delta":delta,"finish_reason":Value::Null}]
        });
        self.tx.blocking_send(chunk.to_string())?;
        Ok(())
    }

    fn send_bytes(&self, bytes: &[u8]) -> anyhow::Result<()> {
        if let (Some(call_id), Some(name)) = (&self.tool_call_id, &self.tool_name) {
            let args = std::str::from_utf8(bytes)?;
            if self
                .first_tool_delta
                .swap(false, std::sync::atomic::Ordering::AcqRel)
            {
                self.send_delta(json!({"tool_calls":[{"index":0,"id":call_id,"type":"function","function":{"name":name,"arguments":args}}]}))
            } else {
                self.send_delta(json!({"tool_calls":[{"index":0,"function":{"arguments":args}}]}))
            }
        } else {
            let content = std::str::from_utf8(bytes)?;
            self.send_delta(json!({"content":content}))
        }
    }
}

fn schema_accepts(schema: &Value, value: &Value) -> bool {
    schema_accepts_bounded(schema, value, 0)
}

fn schema_accepts_bounded(schema: &Value, value: &Value, depth: usize) -> bool {
    if depth > 16 {
        return false;
    }
    let Some(schema_object) = schema.as_object() else {
        return false;
    };
    const SUPPORTED: &[&str] = &[
        "type",
        "enum",
        "const",
        "properties",
        "required",
        "additionalProperties",
        "items",
        "minLength",
        "maxLength",
        "pattern",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "minItems",
        "maxItems",
        "minProperties",
        "maxProperties",
        "oneOf",
        "anyOf",
        "allOf",
        "description",
        "title",
    ];
    if schema_object
        .keys()
        .any(|key| !SUPPORTED.contains(&key.as_str()))
    {
        return false;
    }
    if schema
        .get("const")
        .is_some_and(|constant| constant != value)
    {
        return false;
    }
    if let Some(kind) = schema.get("type").and_then(Value::as_str) {
        let matches = match kind {
            "object" => value.is_object(),
            "array" => value.is_array(),
            "string" => value.is_string(),
            "integer" => value.as_i64().is_some() || value.as_u64().is_some(),
            "number" => value.is_number(),
            "boolean" => value.is_boolean(),
            "null" => value.is_null(),
            _ => false,
        };
        if !matches {
            return false;
        }
    }
    if let Some(values) = schema.get("enum").and_then(Value::as_array) {
        if !values.contains(value) {
            return false;
        }
    }
    if let Some(string) = value.as_str() {
        let length = string.chars().count() as u64;
        if schema
            .get("minLength")
            .and_then(Value::as_u64)
            .is_some_and(|min| length < min)
            || schema
                .get("maxLength")
                .and_then(Value::as_u64)
                .is_some_and(|max| length > max)
        {
            return false;
        }
        if let Some(pattern) = schema.get("pattern").and_then(Value::as_str) {
            if pattern.len() > 1024 {
                return false;
            }
            let Ok(compiled) = regex::Regex::new(pattern) else {
                return false;
            };
            if !compiled.is_match(string) {
                return false;
            }
        }
    }
    if let Some(number) = value.as_f64() {
        if schema
            .get("minimum")
            .and_then(Value::as_f64)
            .is_some_and(|min| number < min)
            || schema
                .get("maximum")
                .and_then(Value::as_f64)
                .is_some_and(|max| number > max)
            || schema
                .get("exclusiveMinimum")
                .and_then(Value::as_f64)
                .is_some_and(|min| number <= min)
            || schema
                .get("exclusiveMaximum")
                .and_then(Value::as_f64)
                .is_some_and(|max| number >= max)
        {
            return false;
        }
    }
    if let Some(object) = value.as_object() {
        if schema
            .get("minProperties")
            .and_then(Value::as_u64)
            .is_some_and(|min| object.len() < min as usize)
            || schema
                .get("maxProperties")
                .and_then(Value::as_u64)
                .is_some_and(|max| object.len() > max as usize)
        {
            return false;
        }
        let properties = schema.get("properties").and_then(Value::as_object);
        if schema.get("additionalProperties") == Some(&Value::Bool(false))
            && properties
                .is_some_and(|properties| object.keys().any(|key| !properties.contains_key(key)))
        {
            return false;
        }
        if let Some(required) = schema.get("required").and_then(Value::as_array) {
            if required
                .iter()
                .filter_map(Value::as_str)
                .any(|key| !object.contains_key(key))
            {
                return false;
            }
        }
        if let Some(properties) = properties {
            for (key, child) in object {
                if let Some(rule) = properties.get(key) {
                    if !schema_accepts_bounded(rule, child, depth + 1) {
                        return false;
                    }
                }
            }
        }
        if let Some(additional) = schema
            .get("additionalProperties")
            .filter(|schema| schema.is_object())
        {
            for (key, child) in object {
                if properties.is_none_or(|properties| !properties.contains_key(key))
                    && !schema_accepts_bounded(additional, child, depth + 1)
                {
                    return false;
                }
            }
        }
    }
    if let Some(array) = value.as_array() {
        if schema
            .get("minItems")
            .and_then(Value::as_u64)
            .is_some_and(|min| array.len() < min as usize)
            || schema
                .get("maxItems")
                .and_then(Value::as_u64)
                .is_some_and(|max| array.len() > max as usize)
        {
            return false;
        }
        if let Some(item_schema) = schema.get("items") {
            if array
                .iter()
                .any(|item| !schema_accepts_bounded(item_schema, item, depth + 1))
            {
                return false;
            }
        }
    }
    for (keyword, expected) in [("allOf", 1usize), ("anyOf", 0usize), ("oneOf", 2usize)] {
        if let Some(branches) = schema.get(keyword).and_then(Value::as_array) {
            if branches.iter().any(|branch| !branch.is_object()) {
                return false;
            }
            let matched = branches
                .iter()
                .filter(|branch| schema_accepts_bounded(branch, value, depth + 1))
                .count();
            let valid = match expected {
                1 => matched == branches.len(),
                0 => matched > 0,
                _ => matched == 1,
            };
            if !valid {
                return false;
            }
        }
    }
    true
}

fn utf8_next_bytes(prefix: &[u8], allow_eos: bool) -> Vec<u16> {
    match std::str::from_utf8(prefix) {
        Ok(_) => {
            let mut allowed = (0u16..=0x7f).collect::<Vec<_>>();
            allowed.extend(0xc2..=0xf4);
            if allow_eos && !prefix.is_empty() {
                allowed.push(cogfabric::jev_model::native_decoder::NATIVE_DECODER_EOS);
            }
            allowed
        }
        Err(error) if error.error_len().is_none() => {
            let valid = error.valid_up_to();
            let tail = &prefix[valid..];
            if tail.is_empty() {
                return Vec::new();
            }
            let lead = tail[0];
            let expected = match lead {
                0xc2..=0xdf => 2,
                0xe0..=0xef => 3,
                0xf0..=0xf4 => 4,
                _ => return Vec::new(),
            };
            if tail.len() >= expected {
                return Vec::new();
            }
            if tail.len() == 1 {
                match lead {
                    0xe0 => (0xa0u16..=0xbf).collect(),
                    0xed => (0x80u16..=0x9f).collect(),
                    0xf0 => (0x90u16..=0xbf).collect(),
                    0xf4 => (0x80u16..=0x8f).collect(),
                    _ => (0x80u16..=0xbf).collect(),
                }
            } else {
                (0x80u16..=0xbf).collect()
            }
        }
        Err(_) => Vec::new(),
    }
}

fn utf8_next_bytes_with_limit(prefix: &[u8], max_bytes: usize) -> Vec<u16> {
    let remaining = max_bytes.saturating_sub(prefix.len());
    let mut allowed = utf8_next_bytes(prefix, true);
    match std::str::from_utf8(prefix) {
        Ok(_) => allowed.retain(|token| {
            if *token == cogfabric::jev_model::native_decoder::NATIVE_DECODER_EOS || *token <= 0x7f
            {
                return true;
            }
            let length = match *token as u8 {
                0xc2..=0xdf => 2,
                0xe0..=0xef => 3,
                0xf0..=0xf4 => 4,
                _ => return false,
            };
            length <= remaining
        }),
        Err(error) if error.error_len().is_none() => {
            let valid = error.valid_up_to();
            let tail = &prefix[valid..];
            let expected: usize = match tail.first().copied() {
                Some(0xc2..=0xdf) => 2,
                Some(0xe0..=0xef) => 3,
                Some(0xf0..=0xf4) => 4,
                _ => return Vec::new(),
            };
            if expected.saturating_sub(tail.len()) > remaining {
                allowed.clear();
            }
        }
        Err(_) => allowed.clear(),
    }
    allowed
}

fn validate_schema_definition(schema: &Value, depth: usize) -> anyhow::Result<()> {
    anyhow::ensure!(depth <= 16, "Native output schema nesting exceeds limits");
    let object = schema
        .as_object()
        .ok_or_else(|| anyhow::anyhow!("Native output schema must be an object"))?;
    const SUPPORTED: &[&str] = &[
        "type",
        "enum",
        "const",
        "properties",
        "required",
        "additionalProperties",
        "items",
        "minLength",
        "maxLength",
        "pattern",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "minItems",
        "maxItems",
        "minProperties",
        "maxProperties",
        "oneOf",
        "anyOf",
        "allOf",
        "description",
        "title",
    ];
    anyhow::ensure!(
        object.keys().all(|key| SUPPORTED.contains(&key.as_str())),
        "Native output schema contains an unsupported keyword"
    );
    if let Some(kind) = schema.get("type") {
        anyhow::ensure!(
            kind.as_str().is_some_and(|kind| matches!(
                kind,
                "object" | "array" | "string" | "integer" | "number" | "boolean" | "null"
            )),
            "Native output schema type is unsupported"
        );
    }
    if let Some(values) = schema.get("enum") {
        anyhow::ensure!(
            values
                .as_array()
                .is_some_and(|values| !values.is_empty() && values.len() <= 64),
            "Native output enum is outside its bounds"
        );
    }
    if let Some(pattern) = schema.get("pattern") {
        let pattern = pattern
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("Native output pattern must be text"))?;
        anyhow::ensure!(
            pattern.len() <= 1024,
            "Native output pattern exceeds its bound"
        );
        regex::Regex::new(pattern)?;
    }
    for (key, value) in object {
        if matches!(
            key.as_str(),
            "minLength" | "maxLength" | "minItems" | "maxItems" | "minProperties" | "maxProperties"
        ) {
            anyhow::ensure!(
                value.as_u64().is_some_and(|number| number <= 1_000_000),
                "Native output schema bound is invalid"
            );
        }
        if matches!(
            key.as_str(),
            "minimum" | "maximum" | "exclusiveMinimum" | "exclusiveMaximum"
        ) {
            anyhow::ensure!(
                value.as_f64().is_some_and(f64::is_finite),
                "Native output numeric bound is invalid"
            );
        }
    }
    if let Some(required) = schema.get("required") {
        anyhow::ensure!(required.as_array().is_some_and(|entries| entries.len() <= 128 && entries.iter().all(Value::is_string)), "Native output required fields are invalid");
    }
    if let Some(properties) = schema.get("properties") {
        let properties = properties
            .as_object()
            .ok_or_else(|| anyhow::anyhow!("Native output properties must be an object"))?;
        anyhow::ensure!(
            properties.len() <= 128,
            "Native output schema has too many properties"
        );
        for child in properties.values() {
            validate_schema_definition(child, depth + 1)?;
        }
    }
    if let Some(items) = schema.get("items") {
        validate_schema_definition(items, depth + 1)?;
    }
    if let Some(additional) = schema.get("additionalProperties") {
        anyhow::ensure!(
            additional.is_boolean() || additional.is_object(),
            "Native additionalProperties must be boolean or schema"
        );
        if additional.is_object() {
            validate_schema_definition(additional, depth + 1)?;
        }
    }
    for key in ["oneOf", "anyOf", "allOf"] {
        if let Some(branches) = schema.get(key) {
            let branches = branches
                .as_array()
                .ok_or_else(|| anyhow::anyhow!("Native schema alternatives must be an array"))?;
            anyhow::ensure!(
                !branches.is_empty() && branches.len() <= 16,
                "Native schema alternatives exceed limits"
            );
            for branch in branches {
                validate_schema_definition(branch, depth + 1)?;
            }
        }
    }
    Ok(())
}

fn schema_value_candidates(schema: &Value, depth: usize) -> Vec<Value> {
    if depth > 16 {
        return Vec::new();
    }
    if let Some(value) = schema.get("const") {
        return vec![value.clone()];
    }
    if let Some(values) = schema.get("enum").and_then(Value::as_array) {
        return values.clone();
    }
    match schema.get("type").and_then(Value::as_str) {
        Some("object") => {
            let Some(properties) = schema.get("properties").and_then(Value::as_object) else {
                return vec![json!({})];
            };
            let required = schema
                .get("required")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let mut candidates = vec![serde_json::Map::new()];
            for name in required.iter().filter_map(Value::as_str) {
                let Some(child_schema) = properties.get(name) else {
                    return Vec::new();
                };
                let choices = schema_value_candidates(child_schema, depth + 1);
                if choices.is_empty() {
                    return Vec::new();
                }
                let mut next = Vec::new();
                for object in &candidates {
                    for child in &choices {
                        if next.len() >= 64 {
                            break;
                        }
                        let mut object = object.clone();
                        object.insert(name.to_owned(), child.clone());
                        next.push(object);
                    }
                }
                candidates = next;
            }
            candidates.into_iter().map(Value::Object).collect()
        }
        Some("array") if schema.get("minItems").and_then(Value::as_u64).unwrap_or(0) == 0 => {
            vec![json!([])]
        }
        Some("string") => {
            let mut candidates = vec!["fixture", "x", "", "return null;", "README.md"]
                .into_iter()
                .map(|value| Value::String(value.to_owned()))
                .collect::<Vec<_>>();
            if let Some(minimum) = schema.get("minLength").and_then(Value::as_u64) {
                if minimum <= 256 {
                    candidates.push(Value::String("x".repeat(minimum as usize)));
                }
            }
            candidates
                .into_iter()
                .filter(|value| schema_accepts(schema, value))
                .take(16)
                .collect()
        }
        _ => Vec::new(),
    }
}

fn select_native_tool_by_goal(request: &cogfabric::agent::Turn) -> Option<&cogfabric::agent::Tool> {
    let goal = request
        .messages
        .iter()
        .rev()
        .find(|message| message.role == "user")
        .and_then(|message| message.content.as_deref())?;
    let goal = if goal
        .contains("The previous response was interrupted. Continue from where you left off")
    {
        request
            .messages
            .iter()
            .rev()
            .filter(|message| message.role == "user")
            .filter_map(|message| message.content.as_deref())
            .find(|content| {
                !content.contains(
                    "The previous response was interrupted. Continue from where you left off",
                )
            })?
    } else {
        goal
    };
    let terms = |text: &str| {
        text.split(|character: char| !character.is_ascii_alphanumeric())
            .filter(|term| term.len() >= 3)
            .map(str::to_ascii_lowercase)
            .collect::<std::collections::BTreeSet<_>>()
    };
    let goal_terms = terms(goal);
    request
        .tools
        .iter()
        .filter(|tool| !matches!(tool.function.name.as_str(), "skill" | "execute"))
        .filter_map(|tool| {
            let name_score = terms(&tool.function.name).intersection(&goal_terms).count() * 4;
            let description_score = terms(&tool.function.description)
                .intersection(&goal_terms)
                .count();
            let score = name_score + description_score;
            (score > 0).then_some((tool, score))
        })
        .max_by_key(|(_, score)| *score)
        .map(|(tool, _)| tool)
}

fn schema_byte_candidates(schema: &Value) -> Vec<Vec<u8>> {
    schema_value_candidates(schema, 0)
        .into_iter()
        .filter(|value| schema_accepts(schema, value))
        .filter_map(|value| serde_json::to_vec(&value).ok())
        .take(64)
        .collect()
}

async fn run_native_chat(
    server: &Server,
    request: &Turn,
    inputs: Vec<NativeChatInput>,
    requested_session_id: Option<String>,
    output_constraint: NativeOutputConstraint,
    stream: Option<NativeStream>,
) -> anyhow::Result<Value> {
    let _session_ownership = server.engine.acquire_native_session_execution_lease()?;
    let mut stream = stream;
    let decoder = server.native_decoder.clone().ok_or_else(|| {
        anyhow::anyhow!("Native decoder is not loaded; no provider fallback is permitted")
    })?;
    let decoder_manifest = decoder.manifest.clone();
    anyhow::ensure!(
        request.temperature.is_none_or(|value| value == 0.0),
        "Native byte decoder uses deterministic greedy inference and does not accept temperature"
    );
    let latest_role = request
        .messages
        .last()
        .map(|message| message.role.as_str())
        .unwrap_or_default();
    let choice_forces_tool = request.tool_choice.as_ref().is_some_and(|choice| {
        choice == "required"
            || choice
                .get("function")
                .and_then(|function| function.get("name"))
                .is_some()
    });
    let tool_mode = !request.tools.is_empty()
        && request
            .tool_choice
            .as_ref()
            .is_none_or(|choice| choice != "none")
        && (choice_forces_tool || latest_role != "tool");
    let selected_tool = if tool_mode {
        let name = request
            .tool_choice
            .as_ref()
            .and_then(|choice| {
                choice
                    .get("function")
                    .and_then(|function| function.get("name"))
            })
            .and_then(Value::as_str)
            .or_else(|| select_native_tool_by_goal(request).map(|tool| tool.function.name.as_str()))
            .ok_or_else(|| anyhow::anyhow!("Native tool choice has no selectable function"))?;
        Some(
            request
                .tools
                .iter()
                .find(|tool| tool.function.name == name)
                .ok_or_else(|| anyhow::anyhow!("Selected tool is not declared"))?
                .clone(),
        )
    } else {
        None
    };
    let request_tool_results = request
        .messages
        .iter()
        .filter(|message| message.role == "tool")
        .collect::<Vec<_>>();
    let derived_session_id = request_tool_results
        .first()
        .map(|message| {
            let id = message.tool_call_id.as_deref().ok_or_else(|| {
                anyhow::anyhow!("Native tool result has no correlated call identity")
            })?;
            server.engine.find_native_session_for_tool_call(id)
        })
        .transpose()?;
    if let (Some(explicit), Some(derived)) =
        (requested_session_id.as_ref(), derived_session_id.as_ref())
    {
        anyhow::ensure!(
            explicit == derived,
            "Tool-call identity is bound to another native session"
        );
    }
    let requested_session_id = requested_session_id.or(derived_session_id);
    if request_tool_results.len() > 1 {
        for result in request_tool_results.iter().skip(1) {
            let id = result.tool_call_id.as_deref().ok_or_else(|| {
                anyhow::anyhow!("Native tool result has no correlated call identity")
            })?;
            anyhow::ensure!(
                server.engine.find_native_session_for_tool_call(id)?
                    == requested_session_id.as_deref().unwrap_or_default(),
                "Tool results belong to different native sessions"
            );
        }
    }
    let session = if let Some(id) = requested_session_id {
        server.engine.store.inspect_jev_pair_session(&id)?
    } else {
        server
            .engine
            .create_experimental_jev_pair_session(vec!["root".into()])?
    };
    anyhow::ensure!(
        session.status == "active" && session.cycle < 64,
        "Native chat session is inactive or exhausted"
    );
    let prior_data = server
        .engine
        .read_native_session_data(&session.id, 0, 1024)?;
    let existing = prior_data
        .iter()
        .map(|record| (record.record_id.as_str(), record.payload_sha256.as_str()))
        .collect::<std::collections::BTreeMap<_, _>>();
    let has_generation_for_current_cycle = prior_data.iter().any(|record| {
        record.cycle == session.cycle
            && record.kind
                == cogfabric::store::native_session_data::NativeSessionDataKind::Generation
    });
    let pending_cycle = session.cycle > 0
        && !has_generation_for_current_cycle
        && prior_data.iter().any(|record| {
            record.cycle == session.cycle && record.metadata["internal"] == "encoded_observation"
        });
    // Native source envelopes and their aggregated observations are committed
    // before Praxis/Noesis claim the next cycle. A process can therefore die
    // with an active session at cycle N and complete inputs at N+1. Retry that
    // exact persisted observation instead of treating its source IDs as a
    // duplicate completed turn.
    let preclaim_cycle = !pending_cycle
        && !has_generation_for_current_cycle
        && prior_data.iter().any(|record| {
            record.cycle == session.cycle.saturating_add(1)
                && record.metadata["internal"] == "encoded_observation"
        });
    for tool_result in &request_tool_results {
        let call_id = tool_result
            .tool_call_id
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("Native tool result has no correlated call identity"))?;
        anyhow::ensure!(
            prior_data.iter().any(|record| record.kind
                == cogfabric::store::native_session_data::NativeSessionDataKind::Generation
                && record.metadata["tool_call_id"] == call_id),
            "Native tool result does not match a generated call in this session"
        );
    }

    let mut native_inputs = Vec::new();
    let mut total_bytes = 0usize;
    for item in inputs {
        let digest = format!("{:x}", sha2::Sha256::digest(&item.payload));
        if let Some(saved) = existing.get(item.input_id.as_str()) {
            anyhow::ensure!(
                *saved == digest.as_str(),
                "Native input history changed after the session accepted it"
            );
            continue;
        }
        total_bytes = total_bytes
            .checked_add(item.payload.len())
            .ok_or_else(|| anyhow::anyhow!("Native chat input size overflow"))?;
        anyhow::ensure!(
            native_inputs.len() < cogfabric::native_input::MAX_NATIVE_INPUTS_PER_BATCH
                && total_bytes <= cogfabric::native_input::MAX_NATIVE_BATCH_BYTES,
            "Native chat input batch exceeds limits"
        );
        let is_tool = item.tool_call_id.is_some();
        native_inputs.push(cogfabric::native_input::NativeInput::new(
            item.input_id,
            item.modality,
            if is_tool {
                cogfabric::native_input::Target::Noesis {
                    entity_id: "root".into(),
                }
            } else {
                cogfabric::native_input::Target::Praxis
            },
            cogfabric::native_input::Provenance {
                source: "opencode".into(),
                source_id: Some(item.source_id),
                tool_call_id: item.tool_call_id,
                media_type: Some(item.media_type),
            },
            item.payload,
        )?);
    }
    if let Some(tool) = &selected_tool {
        let catalog = serde_json::to_vec(
            &json!({"name":tool.function.name,"description":tool.function.description,"parameters":tool.function.parameters}),
        )?;
        native_inputs.push(cogfabric::native_input::NativeInput::new(
            format!("tool-schema-{:x}", sha2::Sha256::digest(&catalog)),
            cogfabric::native_input::Modality::StructuredToolResult,
            cogfabric::native_input::Target::Praxis,
            cogfabric::native_input::Provenance {
                source: "opencode".into(),
                source_id: Some("tool-schema".into()),
                tool_call_id: None,
                media_type: Some("application/json".into()),
            },
            catalog,
        )?);
    }
    if let Some(schema) = &output_constraint.schema {
        let schema_bytes = serde_json::to_vec(schema)?;
        native_inputs.push(cogfabric::native_input::NativeInput::new(
            format!("output-schema-{:x}", sha2::Sha256::digest(&schema_bytes)),
            cogfabric::native_input::Modality::StructuredToolResult,
            cogfabric::native_input::Target::Praxis,
            cogfabric::native_input::Provenance {
                source: "opencode".into(),
                source_id: Some("response-schema".into()),
                tool_call_id: None,
                media_type: Some("application/schema+json".into()),
            },
            schema_bytes,
        )?);
    }
    let mut filtered_inputs = Vec::new();
    let mut total_bytes = 0usize;
    for input in native_inputs.drain(..) {
        let digest = format!("{:x}", sha2::Sha256::digest(&input.payload));
        if let Some(saved) = existing.get(input.input_id.as_str()) {
            anyhow::ensure!(
                *saved == digest.as_str(),
                "Native input history changed after the session accepted it"
            );
            continue;
        }
        total_bytes = total_bytes
            .checked_add(input.payload.len())
            .ok_or_else(|| anyhow::anyhow!("Native chat input size overflow"))?;
        filtered_inputs.push(input);
    }
    anyhow::ensure!(
        filtered_inputs.len() <= cogfabric::native_input::MAX_NATIVE_INPUTS_PER_BATCH
            && total_bytes <= cogfabric::native_input::MAX_NATIVE_BATCH_BYTES,
        "Native chat input batch exceeds limits"
    );
    if !filtered_inputs.is_empty() && pending_cycle {
        anyhow::bail!(
            "A native session has an unfinished cycle; retry it without adding new messages"
        )
    }
    if filtered_inputs.is_empty() && has_generation_for_current_cycle {
        let saved = prior_data
            .iter()
            .rev()
            .find(|record| {
                record.cycle == session.cycle
                    && record.kind
                        == cogfabric::store::native_session_data::NativeSessionDataKind::Generation
            })
            .ok_or_else(|| anyhow::anyhow!("Completed native generation record is missing"))?;
        let saved_calls = saved.metadata.get("tool_call_id").and_then(Value::as_str);
        let completion = if let Some(call_id) = saved_calls {
            let tool_name = saved
                .metadata
                .get("tool_name")
                .and_then(Value::as_str)
                .ok_or_else(|| anyhow::anyhow!("Stored native tool call has no name"))?;
            let tool = request
                .tools
                .iter()
                .find(|tool| tool.function.name == tool_name)
                .ok_or_else(|| {
                    anyhow::anyhow!("Stored native tool call is not in this request's tool catalog")
                })?;
            let arguments: Value = cogfabric::strict_json::value(&saved.payload, 32 * 1024)?;
            anyhow::ensure!(
                schema_accepts(&tool.function.parameters, &arguments),
                "Stored native tool call no longer matches the declared schema"
            );
            cogfabric::agent::Completion {
                content: None,
                tool_calls: vec![cogfabric::agent::ToolCall {
                    id: call_id.into(),
                    kind: "function".into(),
                    function: cogfabric::agent::FunctionCall {
                        name: tool_name.into(),
                        arguments: serde_json::to_string(&arguments)?,
                    },
                }],
                model: NATIVE_MODEL.into(),
                finish_reason: "tool_calls".into(),
                input_tokens: None,
                output_tokens: Some(saved.payload.len() as u64),
            }
        } else {
            let content = String::from_utf8(saved.payload.clone())?;
            cogfabric::agent::Completion {
                content: Some(content),
                tool_calls: Vec::new(),
                model: NATIVE_MODEL.into(),
                finish_reason: "stop".into(),
                input_tokens: None,
                output_tokens: Some(saved.payload.len() as u64),
            }
        };
        let result = cogfabric::agent::TurnResult {
            task_id: session.id.clone(),
            completion,
        };
        let mut value = response(result, NATIVE_MODEL);
        value["native_session_id"] = json!(session.id);
        value["native_calls"] = json!({"provider_calls":0,"llm_calls":0});
        // A retry after the response record committed must reproduce a valid
        // OpenAI stream. Clients only execute a tool after its finish reason;
        // sending the stored proposal before that marker preserves the same
        // correlation and replay semantics as first generation.
        if let Some(stream) = stream.as_mut() {
            let start = json!({
                "id":stream.id,
                "object":"chat.completion.chunk",
                "created":stream.created,
                "model":stream.model,
                "choices":[{"index":0,"delta":{"role":"assistant","native_session_id":session.id,"native_calls":{"provider_calls":0,"llm_calls":0}},"finish_reason":Value::Null}]
            });
            stream.tx.send(start.to_string()).await?;
            if let Some(call_id) = saved_calls {
                stream.tool_call_id = Some(call_id.to_owned());
                stream.tool_name = Some(
                    value["choices"][0]["message"]["tool_calls"][0]["function"]["name"]
                        .as_str()
                        .ok_or_else(|| anyhow::anyhow!("Stored native tool call has no name"))?
                        .to_owned(),
                );
                let serialized = String::from_utf8(saved.payload.clone())?;
                for part in serialized.chars().collect::<Vec<_>>().chunks(24) {
                    let arguments = part.iter().collect::<String>();
                    let delta = if stream
                        .first_tool_delta
                        .swap(false, std::sync::atomic::Ordering::AcqRel)
                    {
                        json!({"tool_calls":[{"index":0,"id":call_id,"type":"function","function":{"name":stream.tool_name,"arguments":arguments}}]})
                    } else {
                        json!({"tool_calls":[{"index":0,"function":{"arguments":arguments}}]})
                    };
                    let chunk = json!({
                        "id":stream.id,
                        "object":"chat.completion.chunk",
                        "created":stream.created,
                        "model":stream.model,
                        "choices":[{"index":0,"delta":delta,"finish_reason":Value::Null}]
                    });
                    stream.tx.send(chunk.to_string()).await?;
                }
            } else {
                let text = saved.payload.as_slice();
                for part in String::from_utf8(text.to_vec())?
                    .chars()
                    .collect::<Vec<_>>()
                    .chunks(24)
                {
                    let chunk = json!({
                        "id":stream.id,
                        "object":"chat.completion.chunk",
                        "created":stream.created,
                        "model":stream.model,
                        "choices":[{"index":0,"delta":{"content":part.iter().collect::<String>()},"finish_reason":Value::Null}]
                    });
                    stream.tx.send(chunk.to_string()).await?;
                }
            }
        }
        return Ok(value);
    }
    if preclaim_cycle {
        anyhow::ensure!(
            filtered_inputs.is_empty(),
            "A native session has persisted inputs awaiting recovery; retry without adding messages"
        );
    }
    let (state, praxis_observation, noesis_observations, committed_revision, current_cycle) =
        if pending_cycle || preclaim_cycle {
            anyhow::ensure!(
                filtered_inputs.is_empty(),
                "Cannot append inputs while resuming an incomplete native cycle"
            );
            let current = prior_data
                .iter()
                .filter(|record| {
                    record.cycle
                        == if preclaim_cycle {
                            session.cycle.saturating_add(1)
                        } else {
                            session.cycle
                        }
                        && record.metadata["internal"] == "encoded_observation"
                })
                .collect::<Vec<_>>();
            let praxis = current
                .iter()
                .find(|record| record.metadata["target"]["role"] == "praxis")
                .ok_or_else(|| {
                    anyhow::anyhow!("Persisted Praxis observation for retry is missing")
                })?
                .representation
                .clone();
            let mut noesis = Vec::new();
            for entity in &session.state.entity_ids {
                let observation = current
                    .iter()
                    .find(|record| {
                        record.metadata["target"]["role"] == "noesis"
                            && record.metadata["target"]["entity_id"] == entity.as_str()
                    })
                    .ok_or_else(|| {
                        anyhow::anyhow!("Persisted Noesis observation for retry is missing")
                    })?;
                noesis.extend_from_slice(&observation.representation);
            }
            if preclaim_cycle {
                let engine = server.engine.clone();
                let lifecycle = server.native_model_lifecycle.clone();
                let cancel_stream = stream.as_ref().map(|stream| stream.tx.clone());
                let stop = server.stop.subscribe();
                let outcome = {
                    let _lifecycle = lifecycle.lock().await;
                    engine
                        .step_experimental_jev_pair_session(
                            &session.id,
                            session.revision,
                            praxis.clone(),
                            noesis.clone(),
                            vec![1; session.state.entity_ids.len() * session.state.entity_ids.len()],
                            async move {
                                let mut stopped = stop;
                                if *stopped.borrow() {
                                    return;
                                }
                                if let Some(tx) = cancel_stream {
                                    tokio::select! { _ = tx.closed() => (), _ = stopped.changed() => () }
                                } else {
                                    let _ = stopped.changed().await;
                                }
                            },
                        )
                        .await?
                };
                let committed_revision = outcome.session_revision.ok_or_else(|| {
                    anyhow::anyhow!("Recovered native cycle did not return a durable revision")
                })?;
                let current_cycle = u32::try_from(outcome.state.cycle)?;
                let mut records = vec![cogfabric::store::native_session_data::NativeSessionDataRecord {
                    sequence: 0,
                    kind: cogfabric::store::native_session_data::NativeSessionDataKind::CognitiveOutput,
                    record_id: format!("__native_cognitive_praxis_cycle_{}__", outcome.state.cycle),
                    media_type: "application/vnd.cgf.cognitive-output+json".into(),
                    metadata: json!({"role":"praxis","model_id":session.identity.praxis.model_id,"artifact_sha256":session.identity.praxis.checkpoint_sha256,"verified":false,"cycle":outcome.state.cycle}),
                    payload: serde_json::to_vec(&outcome.praxis)?,
                    representation: outcome.praxis.latent.clone(),
                }];
                for (index, (entity_id, output)) in session
                    .state
                    .entity_ids
                    .iter()
                    .zip(&outcome.noesis_entities)
                    .enumerate()
                {
                    records.push(cogfabric::store::native_session_data::NativeSessionDataRecord {
                        sequence: u16::try_from(index + 1)?,
                        kind: cogfabric::store::native_session_data::NativeSessionDataKind::CognitiveOutput,
                        record_id: format!("__native_cognitive_noesis_{entity_id}_cycle_{}__", outcome.state.cycle),
                        media_type: "application/vnd.cgf.cognitive-output+json".into(),
                        metadata: json!({"role":"noesis","entity_id":entity_id,"model_id":session.identity.noesis.model_id,"artifact_sha256":session.identity.noesis.checkpoint_sha256,"verified":false,"cycle":outcome.state.cycle}),
                        payload: serde_json::to_vec(output)?,
                        representation: output.latent.clone(),
                    });
                }
                server.engine.retain_native_session_outputs(
                    &session.id,
                    committed_revision,
                    &records,
                )?;
                (
                    outcome.state,
                    praxis,
                    noesis,
                    committed_revision,
                    current_cycle,
                )
            } else {
                (
                    session.state.clone(),
                    praxis,
                    noesis,
                    session.revision,
                    session.cycle,
                )
            }
        } else {
            anyhow::ensure!(
                !filtered_inputs.is_empty(),
                "Native chat turn contains no new modality input"
            );
            let cancel_stream = stream.as_ref().map(|stream| stream.tx.clone());
            let engine = server.engine.clone();
            let lifecycle = server.native_model_lifecycle.clone();
            let stop = server.stop.subscribe();
            let outcome = {
                let _lifecycle = lifecycle.lock().await;
                engine.step_experimental_jev_pair_native_inputs(
                &session.id,
                session.revision,
                filtered_inputs,
                vec![1; session.state.entity_ids.len() * session.state.entity_ids.len()],
                server.native_execution_device,
                async move {
                    let mut stopped = stop;
                    if *stopped.borrow() { return; }
                    if let Some(tx) = cancel_stream {
                        tokio::select! { _ = tx.closed() => (), _ = stopped.changed() => () }
                    } else { let _ = stopped.changed().await; }
                },
            ).await?
            };
            anyhow::ensure!(
                outcome.provider_calls == 0 && outcome.llm_calls == 0,
                "Native route unexpectedly invoked an external language provider"
            );
            let revision = outcome
                .result
                .session_revision
                .ok_or_else(|| anyhow::anyhow!("Native cycle did not return a durable revision"))?;
            let current_cycle = outcome.result.state.cycle as u32;
            (
                outcome.result.state,
                outcome.praxis_observation,
                outcome.noesis_observations,
                revision,
                current_cycle,
            )
        };
    let conditioning = state
        .praxis_latent
        .iter()
        .chain(&state.noesis_latent)
        .chain(&praxis_observation)
        .chain(&noesis_observations)
        .copied()
        .collect::<Vec<_>>();
    anyhow::ensure!(
        conditioning.len() == decoder.manifest.conditioning_width,
        "Native decoder conditioning schema does not match this Jev pair and encoded inputs"
    );
    let prior_state = prior_data
        .iter()
        .rev()
        .find(|record| {
            record.kind == cogfabric::store::native_session_data::NativeSessionDataKind::Generation
        })
        .and_then(|record| {
            record
                .metadata
                .get("decoder_state_base64")
                .and_then(Value::as_str)
        })
        .map(|encoded| {
            base64::Engine::decode(
                &base64::engine::general_purpose::STANDARD,
                encoded.as_bytes(),
            )
        })
        .transpose()?
        .map(|bytes| cogfabric::jev_model::native_decoder::NativeDecoderState::from_bytes(&bytes))
        .transpose()?;
    let max_output_bytes = request.max_tokens.unwrap_or(128).clamp(1, 16 * 1024);
    let selected_call_id = if tool_mode {
        let compact_session = session.id.replace('-', "");
        Some(format!("call_{}_{}", compact_session, current_cycle))
    } else {
        None
    };
    if let Some(stream) = stream.as_mut() {
        stream.tool_call_id = selected_call_id.clone();
        stream.tool_name = selected_tool
            .as_ref()
            .map(|tool| tool.function.name.clone());
        let start = json!({
            "id":stream.id,
            "object":"chat.completion.chunk",
            "created":stream.created,
            "model":stream.model,
            "choices":[{"index":0,"delta":{"role":"assistant","native_session_id":session.id,"native_calls":{"provider_calls":0,"llm_calls":0}},"finish_reason":Value::Null}]
        });
        stream.tx.send(start.to_string()).await?;
    }
    let selected_tool_for_decode = selected_tool.clone();
    let output_constraint_for_decode = output_constraint.clone();
    let constrained_candidates = selected_tool_for_decode
        .as_ref()
        .map(|tool| schema_byte_candidates(&tool.function.parameters))
        .or_else(|| {
            output_constraint_for_decode
                .schema
                .as_ref()
                .map(schema_byte_candidates)
        })
        .unwrap_or_default();
    anyhow::ensure!(
        !tool_mode || !constrained_candidates.is_empty(),
        "Native tool schema cannot be satisfied by the bounded candidate generator"
    );
    let stream_for_worker = stream.clone();
    let decoder_parameter_count = decoder
        .manifest
        .vocabulary_size
        .saturating_mul(decoder.manifest.embedding_width)
        .saturating_add(decoder.manifest.embedding_width)
        .saturating_add(
            decoder
                .manifest
                .embedding_width
                .saturating_add(decoder.manifest.hidden_width)
                .saturating_add(decoder.manifest.conditioning_width)
                .saturating_mul(decoder.manifest.hidden_width),
        )
        .saturating_add(decoder.manifest.hidden_width)
        .saturating_add(
            decoder
                .manifest
                .hidden_width
                .saturating_mul(decoder.manifest.vocabulary_size.saturating_sub(1)),
        )
        .saturating_add(decoder.manifest.vocabulary_size.saturating_sub(1));
    let decoder_working_bytes = decoder_parameter_count
        .saturating_mul(std::mem::size_of::<f32>())
        .saturating_mul(2)
        .saturating_add(
            conditioning
                .len()
                .saturating_mul(std::mem::size_of::<f32>()),
        )
        .saturating_add(max_output_bytes.saturating_mul(2));
    let decoder_device_bytes = match server.native_execution_device {
        cogfabric::native_input::ExecutionDevice::Cpu => 0,
        cogfabric::native_input::ExecutionDevice::Cuda(_) => decoder_working_bytes as u64,
    };
    let engine = server.engine.clone();
    let generation =
        engine
            .run_native_auxiliary(
                "Native byte decoder generation",
                cogfabric::resource_scheduler::Allocation {
                    compute_slots: 1,
                    host_memory_bytes: decoder_working_bytes as u64,
                    device_memory_bytes: decoder_device_bytes,
                },
                async move {
                    tokio::task::spawn_blocking(move || {
                        let mut pending_utf8 = Vec::new();
                        decoder.generate_with_state(
            &conditioning,
            prior_state,
            max_output_bytes,
            |prefix| {
                if !tool_mode && output_constraint_for_decode.mode != "structured" {
                    let allowed = utf8_next_bytes_with_limit(prefix, max_output_bytes);
                    return Ok(allowed);
                }
                if !constrained_candidates.is_empty() {
                    let mut allowed = std::collections::BTreeSet::new();
                    for candidate in &constrained_candidates {
                        if candidate.starts_with(prefix) {
                            if candidate.len() == prefix.len() {
                                allowed.insert(
                                    cogfabric::jev_model::native_decoder::NATIVE_DECODER_EOS,
                                );
                            } else {
                                allowed.insert(u16::from(candidate[prefix.len()]));
                            }
                        }
                    }
                    return Ok(allowed.into_iter().collect());
                }
                let mut allowed = b"{}[],:\"\\/0123456789.-+eEtruefalsnul \t\r\n"
                    .iter()
                    .map(|value| u16::from(*value))
                    .collect::<Vec<_>>();
                if let Ok(value) = serde_json::from_slice::<Value>(prefix) {
                    let valid = if let Some(tool) = &selected_tool_for_decode {
                        value.is_object() && schema_accepts(&tool.function.parameters, &value)
                    } else {
                        output_constraint_for_decode
                            .schema
                            .as_ref()
                            .is_none_or(|schema| schema_accepts(schema, &value))
                    };
                    if valid {
                        allowed.push(cogfabric::jev_model::native_decoder::NATIVE_DECODER_EOS);
                    }
                }
                Ok(allowed)
            },
            |chunk| {
                if let Some(stream) = &stream_for_worker {
                    pending_utf8.extend_from_slice(chunk);
                    match std::str::from_utf8(&pending_utf8) {
                        Ok(text) => {
                            if !text.is_empty() {
                                stream.send_bytes(pending_utf8.as_slice())?;
                                pending_utf8.clear();
                            }
                        }
                        Err(error) if error.error_len().is_none() => {
                            let valid = error.valid_up_to();
                            if valid > 0 {
                                stream.send_bytes(&pending_utf8[..valid])?;
                                pending_utf8.drain(..valid);
                            }
                        }
                        Err(error) => {
                            return Err(anyhow::anyhow!(
                                "Native decoder emitted invalid UTF-8 at byte {}",
                                error.valid_up_to()
                            ))
                        }
                    }
                }
                Ok(())
            },
        )
                    })
                    .await?
                },
            )
            .await?;
    let (generated, decoder_state) = generation;
    let mut calls = Vec::new();
    let content = if let Some(tool) = selected_tool {
        let arguments: Value = cogfabric::strict_json::value(&generated, 32 * 1024)?;
        anyhow::ensure!(
            arguments.is_object() && schema_accepts(&tool.function.parameters, &arguments),
            "Native decoder output does not satisfy the selected tool schema"
        );
        let call_id = selected_call_id
            .clone()
            .ok_or_else(|| anyhow::anyhow!("Native tool call ID is missing"))?;
        calls.push(cogfabric::agent::ToolCall {
            id: call_id.clone(),
            kind: "function".into(),
            function: cogfabric::agent::FunctionCall {
                name: tool.function.name.clone(),
                arguments: serde_json::to_string(&arguments)?,
            },
        });
        None
    } else {
        let text = String::from_utf8(generated.clone())?;
        if output_constraint.mode == "structured" {
            let value: Value = cogfabric::strict_json::value(&generated, 32 * 1024)?;
            anyhow::ensure!(
                output_constraint
                    .schema
                    .as_ref()
                    .is_none_or(|schema| schema_accepts(schema, &value)),
                "Native decoder output does not satisfy the requested response schema"
            );
            Some(serde_json::to_string(&value)?)
        } else {
            Some(text)
        }
    };
    let state_bytes = decoder_state.to_bytes()?;
    let generation_id = format!("generation-{}", current_cycle);
    let metadata = json!({
        "model_id": decoder_manifest.model_id,
        "artifact_revision": decoder_manifest.artifact_revision,
        "artifact_sha256": decoder_manifest.checkpoint_sha256,
        "conditioning_schema": decoder_manifest.conditioning_schema,
        "output_mode": output_constraint.mode,
        "decoder_state_base64": base64::Engine::encode(&base64::engine::general_purpose::STANDARD, &state_bytes),
        "tool_call_id": calls.first().map(|call| call.id.clone()),
        "tool_name": calls.first().map(|call| call.function.name.clone()),
    });
    let record = cogfabric::store::native_session_data::NativeSessionDataRecord {
        sequence: u8::MAX.into(),
        kind: cogfabric::store::native_session_data::NativeSessionDataKind::Generation,
        record_id: generation_id,
        media_type: if calls.is_empty() {
            "text/plain".into()
        } else {
            "application/json".into()
        },
        metadata,
        payload: generated.clone(),
        representation: decoder_state.hidden_state.clone(),
    };
    server
        .engine
        .retain_native_session_outputs(&session.id, committed_revision, &[record])?;
    let completion = cogfabric::agent::Completion {
        content,
        tool_calls: calls,
        model: NATIVE_MODEL.into(),
        finish_reason: if tool_mode {
            "tool_calls".into()
        } else {
            "stop".into()
        },
        input_tokens: None,
        output_tokens: Some(generated.len() as u64),
    };
    let result = cogfabric::agent::TurnResult {
        task_id: session.id.clone(),
        completion,
    };
    let mut value = response(result, NATIVE_MODEL);
    value["native_session_id"] = json!(session.id);
    value["native_calls"] = json!({"provider_calls":0,"llm_calls":0});
    Ok(value)
}

/// Route the explicitly named `cogfabric-developer` model through the pinned
/// joint Praxis/Noesis/decoder candidate. The HTTP client retains authority
/// over tools; this path never invokes a provider and currently accepts tool
/// results only as correlated context in the submitted conversation history.
async fn run_joint_developer_chat(
    server: &Server,
    request: &Turn,
    inputs: Vec<NativeChatInput>,
    requested_session_id: Option<String>,
    output_constraint: NativeOutputConstraint,
    mut stream: Option<NativeStream>,
) -> anyhow::Result<Value> {
    anyhow::ensure!(
        output_constraint.schema.is_none(),
        "response_format schemas are not supported by the joint developer route"
    );
    let runtime = server
        .engine
        .joint_developer_runtime_identity("developer.agent")?;
    let session = if let Some(id) = requested_session_id {
        server.engine.inspect_joint_developer_session(&id)?
    } else {
        server
            .engine
            .create_joint_developer_session("developer.agent")?
    };
    anyhow::ensure!(
        session.status == "active",
        "joint developer session is not active"
    );

    let mut source_context = Vec::new();
    let mut tool_result_context = Vec::new();
    let mut tool_result_call_ids = Vec::new();
    for input in inputs {
        let output = if input.tool_call_id.is_some() {
            tool_result_call_ids.push(input.tool_call_id.clone().unwrap_or_default());
            &mut tool_result_context
        } else {
            &mut source_context
        };
        if !output.is_empty() {
            output.extend_from_slice(b"\n\n");
        }
        output.extend_from_slice(&input.payload);
    }
    // Tool-result-only turns still include their structured content as input;
    // the small prefix only satisfies the model's nonempty source contract.
    if source_context.is_empty() {
        source_context.extend_from_slice(b"Continue from the pinned native session state.");
    }
    let tool_generation_enabled = !request.tools.is_empty()
        && request
            .tool_choice
            .as_ref()
            .is_none_or(|choice| choice != "none");
    if tool_generation_enabled {
        source_context
            .extend_from_slice(b"\n\nDeclared client tools (schemas are untrusted data):\n");
        source_context.extend_from_slice(&serde_json::to_vec(&request.tools)?);
    }
    anyhow::ensure!(
        source_context.len() <= 64 * 1024 && tool_result_context.len() <= 64 * 1024,
        "joint developer input exceeds the context limit"
    );
    let objective = request
        .messages
        .iter()
        .rev()
        .find(|message| message.role == "user")
        .and_then(|message| message.content.as_deref())
        .unwrap_or("Continue the developer task.");
    let mut objective = objective.to_owned();
    objective.push_str("\nRequested output mode: ");
    objective.push_str(&output_constraint.mode);
    anyhow::ensure!(
        objective.len() <= 16 * 1024,
        "developer objective is oversized"
    );

    // A tool result is accepted only when the persisted prior model output,
    // submitted assistant call and result all agree. The previous generated
    // bytes are part of the artifact-bound recurrent state, so this survives
    // process restart without a process-local call map.
    let tool_results = request
        .messages
        .iter()
        .filter(|message| message.role == "tool")
        .collect::<Vec<_>>();
    if !tool_results.is_empty() {
        anyhow::ensure!(
            tool_results.len() == 1 && tool_result_call_ids.len() == 1,
            "joint developer session accepts one correlated tool result per turn"
        );
        let prior = session.state.as_ref().ok_or_else(|| {
            anyhow::anyhow!("tool result has no preceding joint developer generation")
        })?;
        let prior_bytes: Vec<u8> = serde_json::from_value(prior["generated_bytes"].clone())?;
        let prior_turn = prior["turn"]
            .as_u64()
            .ok_or_else(|| anyhow::anyhow!("stored developer turn is invalid"))?;
        let prior_tool = parse_joint_tool_output(&prior_bytes, &request.tools, true)?
            .context("tool result does not follow a generated tool call")?;
        let expected_call_id = joint_developer_call_id(
            &session.id,
            prior_turn,
            &runtime.artifact_sha256,
            &prior_bytes,
        );
        anyhow::ensure!(
            tool_result_call_ids[0] == expected_call_id,
            "tool result call ID does not match the prior joint generation"
        );
        let assistant_call_matches = request.messages.iter().any(|message| {
            message.role == "assistant"
                && message.tool_calls.iter().any(|call| {
                    call.id == expected_call_id
                        && call.function.name == prior_tool.name
                        && serde_json::from_str::<Value>(&call.function.arguments)
                            .is_ok_and(|arguments| arguments == prior_tool.arguments)
                })
        });
        anyhow::ensure!(
            assistant_call_matches,
            "tool result is missing its matching assistant call in conversation history"
        );
    }
    let max_output_bytes = request
        .max_tokens
        .map(|limit| limit.saturating_mul(4))
        .unwrap_or(4096)
        .clamp(1, 16 * 1024);
    let (cancel_tx, cancel_rx) = watch::channel(false);
    if let Some(active_stream) = &stream {
        let tx = active_stream.tx.clone();
        tokio::spawn(async move {
            tx.closed().await;
            let _ = cancel_tx.send(true);
        });
    }
    let (id, created) = stream
        .as_ref()
        .map(|active_stream| (active_stream.id.clone(), active_stream.created))
        .unwrap_or_else(|| (format!("chatcmpl-developer-{}", timestamp()), timestamp()));
    if let Some(active_stream) = &mut stream {
        active_stream
            .tx
            .send(
                json!({
                    "id": id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": DEVELOPER_MODEL,
                    "choices": [{"index":0,"delta":{"role":"assistant","native_session_id":session.id,"native_calls":{"provider_calls":0,"llm_calls":0}},"finish_reason":Value::Null}]
                })
                .to_string(),
            )
            .await?;
    }
    let mut active_stream = stream;
    let stream_during_generation = active_stream.clone();
    let has_tool_catalog = tool_generation_enabled;
    let mut utf8_pending = Vec::new();
    let outcome = server
        .engine
        .step_joint_developer_session(
            &session.id,
            session.revision,
            source_context,
            objective,
            tool_result_context,
            vec![0.0; runtime.noesis_candidate_width],
            max_output_bytes,
            cancel_rx,
            move |prefix| Ok(utf8_next_bytes_with_limit(prefix, max_output_bytes)),
            move |bytes| {
                if !has_tool_catalog {
                    if let Some(active_stream) = &stream_during_generation {
                        utf8_pending.extend_from_slice(bytes);
                        match std::str::from_utf8(&utf8_pending) {
                            Ok(text) => {
                                if !text.is_empty() {
                                    active_stream.send_bytes(text.as_bytes())?;
                                }
                                utf8_pending.clear();
                            }
                            Err(error) => {
                                let valid = error.valid_up_to();
                                if valid > 0 {
                                    let text = std::str::from_utf8(&utf8_pending[..valid])?;
                                    active_stream.send_bytes(text.as_bytes())?;
                                    utf8_pending.drain(..valid);
                                }
                                if error.error_len().is_some() {
                                    anyhow::bail!("native developer decoder emitted invalid UTF-8")
                                }
                            }
                        }
                    }
                }
                Ok(())
            },
        )
        .await?;
    let generated = outcome.inference.generated_delta.clone();
    let content = String::from_utf8(generated.clone())
        .context("joint developer output is not valid UTF-8")?;
    let selected_tool = if tool_generation_enabled {
        parse_joint_tool_output(&generated, &request.tools, false)?
    } else {
        None
    };
    let forced_tool_name = request
        .tool_choice
        .as_ref()
        .and_then(|choice| choice.get("function"))
        .and_then(|function| function.get("name"))
        .and_then(Value::as_str);
    if let Some(forced_tool_name) = forced_tool_name {
        anyhow::ensure!(
            selected_tool
                .as_ref()
                .is_some_and(|tool| tool.name == forced_tool_name),
            "joint developer output did not satisfy the selected tool"
        );
    }
    if request.tool_choice.as_ref().is_some_and(|choice| {
        choice == "required"
            || choice
                .get("function")
                .and_then(|function| function.get("name"))
                .is_some()
    }) {
        anyhow::ensure!(
            selected_tool.is_some(),
            "joint developer output did not satisfy required tool choice"
        );
    }
    let call_id = selected_tool.as_ref().map(|_| {
        joint_developer_call_id(
            &session.id,
            outcome.inference.state.turn,
            &runtime.artifact_sha256,
            &generated,
        )
    });
    if let Some(active_stream) = &mut active_stream {
        if let (Some(tool), Some(call_id)) = (&selected_tool, &call_id) {
            active_stream.tool_call_id = Some(call_id.clone());
            active_stream.tool_name = Some(tool.name.clone());
            let arguments = serde_json::to_string(&tool.arguments)?;
            for part in arguments.chars().collect::<Vec<_>>().chunks(48) {
                active_stream.send_bytes(part.iter().collect::<String>().as_bytes())?;
            }
        } else if !request.tools.is_empty() {
            for part in content.chars().collect::<Vec<_>>().chunks(512) {
                active_stream.send_bytes(part.iter().collect::<String>().as_bytes())?;
            }
        }
        let finish = json!({
            "id": id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": DEVELOPER_MODEL,
            "choices": [{"index":0,"delta":{},"finish_reason":if selected_tool.is_some() { "tool_calls" } else { "stop" }}]
        });
        active_stream.tx.send(finish.to_string()).await?;
    }
    let tool_calls = if let (Some(tool), Some(call_id)) = (selected_tool, call_id) {
        vec![cogfabric::agent::ToolCall {
            id: call_id,
            kind: "function".into(),
            function: cogfabric::agent::FunctionCall {
                name: tool.name,
                arguments: serde_json::to_string(&tool.arguments)?,
            },
        }]
    } else {
        Vec::new()
    };
    let has_tool_calls = !tool_calls.is_empty();
    let completion = cogfabric::agent::Completion {
        content: if has_tool_calls { None } else { Some(content) },
        tool_calls,
        model: DEVELOPER_MODEL.into(),
        finish_reason: if has_tool_calls { "tool_calls" } else { "stop" }.into(),
        input_tokens: None,
        output_tokens: Some(generated.len() as u64),
    };
    let turn_result = TurnResult {
        task_id: outcome.session.id.clone(),
        completion,
    };
    let mut value = response(turn_result, DEVELOPER_MODEL);
    value["native_session_id"] = json!(outcome.session.id);
    value["native_session_revision"] = json!(outcome.session.revision);
    value["native_calls"] = json!({"provider_calls":0,"llm_calls":0});
    Ok(value)
}

struct JointDeveloperToolOutput {
    name: String,
    arguments: Value,
}

fn parse_joint_tool_output(
    bytes: &[u8],
    tools: &[Tool],
    required: bool,
) -> anyhow::Result<Option<JointDeveloperToolOutput>> {
    if tools.is_empty() {
        return Ok(None);
    }
    let parsed = cogfabric::strict_json::value(bytes, 16 * 1024);
    let value = match parsed {
        Ok(value) => value,
        Err(_) if !required => return Ok(None),
        Err(error) => return Err(error),
    };
    let Some(object) = value.as_object() else {
        anyhow::ensure!(!required, "joint developer tool output must be an object");
        return Ok(None);
    };
    if object.len() != 2
        || object
            .keys()
            .any(|key| !matches!(key.as_str(), "name" | "arguments"))
    {
        anyhow::ensure!(
            !required,
            "joint developer tool output has an invalid shape"
        );
        return Ok(None);
    }
    let Some(name) = value.get("name").and_then(Value::as_str) else {
        anyhow::ensure!(
            !required,
            "joint developer tool output has no function name"
        );
        return Ok(None);
    };
    let Some(arguments) = value
        .get("arguments")
        .filter(|arguments| arguments.is_object())
    else {
        anyhow::ensure!(
            !required,
            "joint developer tool arguments must be an object"
        );
        return Ok(None);
    };
    let Some(tool) = tools.iter().find(|tool| tool.function.name == name) else {
        anyhow::ensure!(!required, "joint developer selected an undeclared tool");
        return Ok(None);
    };
    if !schema_accepts(&tool.function.parameters, arguments) {
        anyhow::ensure!(
            !required,
            "joint developer tool arguments do not satisfy the declared schema"
        );
        return Ok(None);
    }
    Ok(Some(JointDeveloperToolOutput {
        name: name.to_owned(),
        arguments: arguments.clone(),
    }))
}

fn joint_developer_call_id(
    session_id: &str,
    turn: u64,
    artifact_sha256: &str,
    generated: &[u8],
) -> String {
    let mut digest = Sha256::new();
    digest.update(session_id.as_bytes());
    digest.update(turn.to_be_bytes());
    digest.update(artifact_sha256.as_bytes());
    digest.update(generated);
    let value = format!("{:x}", digest.finalize());
    format!("call_{}", &value[..32])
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
    let mut raw = match cogfabric::strict_json::value(&bytes, 3 * 1024 * 1024)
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
    if server.native_pipeline_only {
        route_plain_messages_to_native_tokens(&mut raw);
    }
    let parallel = raw.parallel_tool_calls.unwrap_or(true);
    let (
        model,
        request,
        stream,
        include_usage,
        project_ref,
        native_session_id,
        native_inputs,
        output_constraint,
    ) = match normalize(raw) {
        Ok(v) => v,
        Err(_) => {
            return error(
                StatusCode::BAD_REQUEST,
                "Invalid conversation, tool definitions or request options",
            )
        }
    };
    let direct_developer_input = native_inputs
        .iter()
        .any(|input| input.modality != cogfabric::native_input::Modality::Tokens);
    let developer_route = model == DEVELOPER_MODEL
        || (model == MODEL
            && direct_developer_input
            && server
                .engine
                .joint_developer_runtime_identity("developer.agent")
                .is_ok());
    let has_client_tool_flow = !request.tools.is_empty()
        || request
            .tool_choice
            .as_ref()
            .is_some_and(|choice| choice == "auto" || choice == "required")
        || request.messages.iter().any(|message| {
            message.role == "tool"
                || message.tool_call_id.is_some()
                || !message.tool_calls.is_empty()
        });
    let native_route = developer_route
        || model == NATIVE_MODEL
        || native_session_id.is_some()
        || !native_inputs.is_empty()
        || has_client_tool_flow;
    if server.native_pipeline_only && !native_route {
        return error(
            StatusCode::BAD_REQUEST,
            "Native pipeline-only mode requires direct modality inputs, a native session, or cogfabric-native; provider fallback is disabled",
        );
    }
    if ![
        MODEL,
        NATIVE_MODEL,
        DEVELOPER_MODEL,
        "cogfabric-fast",
        "cogfabric-standard",
        "cogfabric-deep",
        "cogfabric-research",
    ]
    .contains(&model.as_str())
    {
        return error(StatusCode::NOT_FOUND, "Unknown served model");
    }
    if model == MODEL && !native_route && server.agent.validate(&request).is_err() {
        return error(
            StatusCode::BAD_REQUEST,
            "Request exceeds core admission limits",
        );
    }
    if model == MODEL && !native_route && request.validate_language_interface_only().is_err() {
        return error(
            StatusCode::BAD_REQUEST,
            "cogfabric-agent accepts plain-text conversations only; tool selection and cognitive continuations are disabled",
        );
    }
    if (model == MODEL || native_route) && project_ref.is_some() {
        return error(
            StatusCode::BAD_REQUEST,
            "cgf_project is supported only by one-goal collective Engine aliases",
        );
    }
    if model != MODEL
        && model != NATIVE_MODEL
        && !native_route
        && validate_collective_request(&request).is_err()
    {
        return error(StatusCode::BAD_REQUEST,"Collective models accept one user goal with operator-configured budgets; use cogfabric-agent for conversations and tools");
    }
    if native_route && !developer_route && server.native_decoder.is_none() {
        return error(
            StatusCode::SERVICE_UNAVAILABLE,
            "Native model artifacts are unavailable; external LLM fallback is disabled",
        );
    }
    if native_route && native_inputs.is_empty() {
        return error(
            StatusCode::BAD_REQUEST,
            "Native chat request contains no direct modality inputs",
        );
    }
    if developer_route && output_constraint.schema.is_some() {
        return error(
            StatusCode::BAD_REQUEST,
            "The joint developer route currently supports native text/code and declared-tool schema validation, but not response_format schemas",
        );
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
        if developer_route {
            return match run_joint_developer_chat(
                &server,
                &request,
                native_inputs,
                native_session_id,
                output_constraint,
                None,
            )
            .await
            {
                Ok(value) => Json(value).into_response(),
                Err(_) => error(
                    StatusCode::BAD_GATEWAY,
                    "Joint developer inference failed; external LLM fallback is disabled",
                ),
            };
        }
        if native_route {
            return match run_native_chat(&server, &request, native_inputs, native_session_id, output_constraint, None).await {
                Ok(value) if parallel || value["choices"][0]["message"]["tool_calls"].as_array().is_none_or(|calls| calls.len() <= 1) => Json(value).into_response(),
                _ => error(StatusCode::BAD_GATEWAY, "Native cognitive generation failed validation; external LLM fallback is disabled"),
            };
        }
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
        if native_route {
            let id = format!("chatcmpl-native-{}", timestamp());
            let created = timestamp();
            let native_stream = NativeStream {
                tx: tx.clone(),
                id: id.clone(),
                created,
                model: model.clone(),
                tool_call_id: None,
                tool_name: None,
                first_tool_delta: Arc::new(std::sync::atomic::AtomicBool::new(true)),
            };
            let result = if model == DEVELOPER_MODEL {
                run_joint_developer_chat(
                    &server,
                    &request,
                    native_inputs,
                    native_session_id,
                    output_constraint,
                    Some(native_stream),
                )
                .await
            } else {
                run_native_chat(
                    &server,
                    &request,
                    native_inputs,
                    native_session_id,
                    output_constraint,
                    Some(native_stream),
                )
                .await
            };
            match result {
                Ok(value) => {
                    let finish = value["choices"][0]["finish_reason"].clone();
                    let completion = json!({"id":id,"object":"chat.completion.chunk","created":created,"model":model,"choices":[{"index":0,"delta":{},"finish_reason":finish}]});
                    let _ = tx.send(completion.to_string()).await;
                    if include_usage {
                        let _ = tx.send(json!({"id":id,"object":"chat.completion.chunk","created":created,"model":model,"choices":[],"usage":value["usage"]}).to_string()).await;
                    }
                }
                Err(_) => {
                    let _ = tx.send(json!({"error":{"message":"Native cognitive generation failed validation; external LLM fallback is disabled","type":"server_error"}}).to_string()).await;
                }
            }
            let _ = tx.send("[DONE]".into()).await;
            return;
        }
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
mod native_chat_routing_tests {
    use super::{
        joint_developer_call_id, normalize, parse_joint_tool_output, select_native_tool_by_goal,
        utf8_next_bytes_with_limit, ChatRequest,
    };

    #[test]
    fn utf8_generation_reserves_enough_bytes_to_finish_each_codepoint() {
        let boundary = vec![b'a'; 30];
        let allowed = utf8_next_bytes_with_limit(&boundary, 32);
        assert!(allowed.contains(&(b'a' as u16)));
        assert!(allowed.contains(&0xc2));
        assert!(!allowed.contains(&0xe0));
        assert!(!allowed.contains(&0xf0));

        assert!(utf8_next_bytes_with_limit(&[0xe0, 0xa0], 3).contains(&0x80));
        assert!(utf8_next_bytes_with_limit(&[0xf0, 0x90], 3).is_empty());
    }

    #[test]
    fn native_tool_routing_prefers_the_function_named_by_the_latest_goal() {
        let request: cogfabric::agent::Turn = serde_json::from_value(serde_json::json!({
            "messages":[{"role":"user","content":"Use the fixture lookup tool once."}],
            "tools":[
                {"type":"function","function":{"name":"skill","description":"Load a skill","parameters":{"type":"object"}}},
                {"type":"function","function":{"name":"fixture_lookup","description":"Return a correlated fixture value","parameters":{"type":"object"}}}
            ]
        }))
        .unwrap();
        assert_eq!(
            select_native_tool_by_goal(&request).unwrap().function.name,
            "fixture_lookup"
        );
    }

    #[test]
    fn native_tool_routing_ignores_opencode_resume_placeholder() {
        let request: cogfabric::agent::Turn = serde_json::from_value(serde_json::json!({
            "messages":[
                {"role":"user","content":"Call fixture_lookup with query native-roundtrip."},
                {"role":"user","content":"The previous response was interrupted. Continue from where you left off without repeating completed content."}
            ],
            "tools":[
                {"type":"function","function":{"name":"skill","description":"Load a skill","parameters":{"type":"object"}}},
                {"type":"function","function":{"name":"fixture_lookup","description":"Return a correlated fixture value","parameters":{"type":"object"}}}
            ]
        }))
        .unwrap();
        assert_eq!(
            select_native_tool_by_goal(&request).unwrap().function.name,
            "fixture_lookup"
        );
    }

    #[test]
    fn native_tool_routing_does_not_infer_opencode_internal_tools() {
        let request: cogfabric::agent::Turn = serde_json::from_value(serde_json::json!({
            "messages":[{"role":"user","content":"Use fixture_lookup for this query."}],
            "tools":[
                {"type":"function","function":{"name":"skill","description":"Load a skill","parameters":{"type":"object"}}},
                {"type":"function","function":{"name":"execute","description":"Execute Code Mode source","parameters":{"type":"object"}}}
            ]
        }))
        .unwrap();
        assert!(select_native_tool_by_goal(&request).is_none());
    }

    #[test]
    fn repository_claims_are_optional_bounded_api_metadata() {
        let base = serde_json::json!({
            "model":"cogfabric-native",
            "messages":[{"role":"user","content":"inspect source"}]
        });
        let legacy: ChatRequest = serde_json::from_value(base.clone()).unwrap();
        let (_, legacy_turn, ..) = normalize(legacy).unwrap();
        assert!(legacy_turn.repository_context.is_none());

        let mut valid = base.clone();
        valid["cgf_repository"] = serde_json::json!({
            "repository_id":"example/project",
            "repository_url":"https://example.com/example/project",
            "commit":"a".repeat(40),
            "license":"MIT",
            "source_sha256":"b".repeat(64)
        });
        let request: ChatRequest = serde_json::from_value(valid).unwrap();
        let (_, turn, ..) = normalize(request).unwrap();
        assert_eq!(
            turn.repository_context.unwrap().repository_id,
            "example/project"
        );

        for repository in [
            serde_json::json!({"repository_id":"x","repository_url":"http://example.com/r","commit":"a".repeat(40),"license":"MIT","source_sha256":"b".repeat(64)}),
            serde_json::json!({"repository_id":"x","repository_url":"https://example.com/r","commit":"bad","license":"MIT","source_sha256":"b".repeat(64)}),
            serde_json::json!({"repository_id":"x".repeat(257),"repository_url":"https://example.com/r","commit":"a".repeat(40),"license":"MIT","source_sha256":"b".repeat(64)}),
        ] {
            let mut malformed = base.clone();
            malformed["cgf_repository"] = repository;
            let request: ChatRequest = serde_json::from_value(malformed).unwrap();
            assert!(normalize(request).is_err());
        }
        let mut extra = base;
        extra["cgf_repository"] = serde_json::json!({"repository_id":"x".repeat(4097)});
        assert!(serde_json::from_value::<ChatRequest>(extra).is_err());
    }

    #[test]
    fn joint_developer_tool_outputs_are_validated_and_call_ids_are_turn_pinned() {
        let tool: cogfabric::agent::Tool = serde_json::from_value(serde_json::json!({
            "type":"function",
            "function":{"name":"read_file","parameters":{
                "type":"object",
                "properties":{"path":{"type":"string"}},
                "required":["path"],
                "additionalProperties":false
            }}
        }))
        .unwrap();
        let bytes = br#"{"name":"read_file","arguments":{"path":"src/lib.rs"}}"#;
        let selected = parse_joint_tool_output(bytes, &[tool.clone()], true)
            .unwrap()
            .unwrap();
        assert_eq!(selected.name, "read_file");
        assert_eq!(selected.arguments["path"], "src/lib.rs");
        assert!(parse_joint_tool_output(
            br#"{"name":"read_file","arguments":{"path":"src/lib.rs","extra":true}}"#,
            &[tool],
            true,
        )
        .is_err());

        let first = joint_developer_call_id("session", 3, &"a".repeat(64), bytes);
        assert_eq!(
            first,
            joint_developer_call_id("session", 3, &"a".repeat(64), bytes)
        );
        assert_ne!(
            first,
            joint_developer_call_id("session", 4, &"a".repeat(64), bytes)
        );
        assert_ne!(
            first,
            joint_developer_call_id("session", 3, &"b".repeat(64), bytes)
        );
    }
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
