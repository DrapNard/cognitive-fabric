//! Transport-independent, bounded solver turns for external agent clients.
//! Tool calls are proposals; execution and approval belong to the client.
pub(crate) mod advisory_record;
mod collective;
mod core_batch;
mod core_memory_bindings;
mod core_reuse;
mod core_tools;
mod expert_advice;
mod expert_compute;
mod expert_workflow;
mod graph_schedule;
mod local;
mod native_chat;
pub mod native_scope;
mod network_slots;
pub mod process;
pub mod protocol;
mod reasoning_memory;
mod session_cleanup;
mod session_context;
mod sessions;
mod typed_evidence;
mod typed_experts;
mod typed_input;
mod typed_progress;
mod typed_snapshot_storage;
mod types;
pub mod unix;
use crate::{
    config::Config,
    recovery::ExecutionLease,
    security::TaskPolicy,
    store::{sha256, Store},
};
use anyhow::{bail, Result};
pub use local::LocalChat;
use serde_json::json;
use std::{
    future::Future,
    pin::Pin,
    sync::Arc,
    time::{Duration, Instant},
};
pub use types::*;

pub(crate) fn validate_client_binding_pointer(pointer: &str) -> Result<()> {
    typed_experts::validate_source_pointer(pointer)
}

pub trait ChatBackend: Send + Sync {
    /// Trusted adapter capability; false avoids admission work for no-op hooks.
    fn requires_preparation(&self) -> bool {
        false
    }
    /// Prepare this exact already-admitted task route without generating text.
    /// The default has no lifecycle work and does not attest model readiness.
    /// Managed adapters must retain their operator policy and original clock.
    fn prepare_for<'a>(
        &'a self,
        _task: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<()>> + Send + 'a>> {
        Box::pin(async { Ok(()) })
    }
    /// Return a task-independent, pinned adapter for one trusted host-assigned role.
    /// None means role-specific routing is unsupported, never permission to guess.
    fn for_role(&self, _role: &str) -> Result<Option<Arc<dyn ChatBackend>>> {
        Ok(None)
    }
    /// Select an exact, checksum-validated local model registration for this
    /// task. Backends must opt in; callers never substitute their default route.
    fn for_registered_model(
        &self,
        _selection: &crate::models::Selection,
        _registration: &crate::models::Registered,
        _cfg: &Config,
    ) -> Result<Option<Arc<dyn ChatBackend>>> {
        Ok(None)
    }
    /// Exact operator-configured input-token admission capability. Backends
    /// return None unless every task-scoped request is subject to that policy.
    fn input_token_admission(&self) -> Option<crate::token_admission::Settings> {
        None
    }
    /// Return a stable backend snapshot for profile selection and dispatch.
    /// Implementations that cannot pin their route must leave this unsupported.
    fn pin(self: Arc<Self>) -> Result<Option<Arc<dyn ChatBackend>>> {
        Ok(None)
    }
    /// Trusted local adapter metadata; unknown does not attest resident coverage.
    fn inference_target(&self) -> Result<Option<crate::backend::InferenceTarget>> {
        Ok(None)
    }
    fn complete_for<'a>(
        &'a self,
        _task: &'a str,
        request: &'a Turn,
        tokens: usize,
    ) -> Pin<Box<dyn Future<Output = Result<Completion>> + Send + 'a>> {
        self.complete(request, tokens)
    }

    fn complete<'a>(
        &'a self,
        request: &'a Turn,
        tokens: usize,
    ) -> Pin<Box<dyn Future<Output = Result<Completion>> + Send + 'a>>;
}

#[derive(Clone)]
pub struct AgentRuntime {
    cfg: Config,
    store: Arc<Store>,
    backend: Arc<dyn ChatBackend>,
    managed: bool,
    task_scoped_resources: bool,
    native_policy: Option<Arc<crate::residency::lifecycle::NativeLifecyclePolicy>>,
    native_owner: Option<Arc<crate::residency::lifecycle::Ownership>>,
    native_on_demand: bool,
    resource_pool: Option<Arc<crate::resource_scheduler::ResourcePool>>,
    typed_modules: Option<Arc<crate::fabric::modules::Broker>>,
    retained_typed_modules: Option<Arc<crate::fabric::modules::Broker>>,
}
impl AgentRuntime {
    pub fn local(cfg: Config, store: Arc<Store>) -> Result<Self> {
        // Native conversation RPC is deliberately separate from role-prompt RPC.
        // Never silently bypass an operator's managed worker requirement.
        if cfg.inference_process {
            let mut expected = cfg.db().into_os_string();
            expected.push(".runtime.lock");
            if store
                .runtime_lock
                .as_deref()
                .map(std::path::Path::as_os_str)
                != Some(expected.as_os_str())
            {
                bail!("Native managed inference requires the persistent workspace database")
            }
        }
        store.pin_model(&cfg)?;
        let managed = cfg.inference_process;
        let mut runtime = Self::with_backend(cfg.clone(), store, Arc::new(LocalChat(cfg)))?;
        runtime.managed = managed;
        Ok(runtime)
    }
    pub fn with_backend(
        cfg: Config,
        store: Arc<Store>,
        backend: Arc<dyn ChatBackend>,
    ) -> Result<Self> {
        cfg.validate()?;
        if let Some(settings) = cfg.input_token_admission {
            crate::token_admission::validate_config(&cfg)?;
            if backend.input_token_admission() != Some(settings) {
                bail!("Configured agent backend cannot enforce input-token admission")
            }
        } else if backend.input_token_admission().is_some() {
            bail!("Agent backend token-admission capability differs from configuration")
        }
        let resource_pool = cfg
            .resource_admission
            .as_ref()
            .map(|configuration| {
                crate::resource_scheduler::ResourcePool::configured(store.clone(), configuration)
            })
            .transpose()?;
        Ok(Self {
            cfg,
            store,
            backend,
            managed: false,
            task_scoped_resources: false,
            native_policy: None,
            native_owner: None,
            native_on_demand: false,
            resource_pool,
            typed_modules: None,
            retained_typed_modules: None,
        })
    }
    /// Share a trusted host registry with first-turn client expert execution.
    /// Metadata from the client or model cannot register code or enable this path.
    pub fn with_typed_modules(
        mut self,
        broker: Arc<crate::fabric::modules::Broker>,
    ) -> Result<Self> {
        broker.require_store(&self.store)?;
        if self.cfg.language_model().is_none() || !self.collective_enabled() {
            bail!("Typed client experts require explicit language-only collective routing")
        }
        self.typed_modules = Some(broker);
        Ok(self)
    }
    /// Bind existing managed model instances to each durable client session.
    /// OpenAI tool proposals identify a model key, not the generating instance;
    /// the operator must explicitly accept that weaker evidence. No model is
    /// loaded, released or retried by this opt-in path.
    pub fn with_existing_native_models(
        mut self,
        policy: crate::residency::lifecycle::NativeLifecyclePolicy,
        human_approve: bool,
        allow_model_key_evidence: bool,
    ) -> Result<Self> {
        crate::security::authorize("human-cli", "model.residency.inspect")?;
        crate::security::authorize("human-cli", "resources.configure")?;
        if !human_approve || !allow_model_key_evidence {
            bail!(
                "Client native routing requires explicit approval of model-key/inventory evidence"
            )
        }
        if !self.collective_enabled() || self.managed {
            bail!("Client native routing requires direct collective conversation inference")
        }
        native_scope::validate_configuration(&self.cfg, &policy)?;
        let mut expected_lock = self.cfg.db().into_os_string();
        expected_lock.push(".runtime.lock");
        if self
            .store
            .runtime_lock
            .as_deref()
            .map(std::path::Path::as_os_str)
            != Some(expected_lock.as_os_str())
        {
            bail!("Native client routing requires the configured persistent workspace database")
        }
        self.native_policy = Some(Arc::new(policy));
        self.native_on_demand = false;
        self.resource_pool = None;
        self.task_scoped_resources = true;
        Ok(self)
    }
    /// Activate only the operator-approved model selected by an admitted call.
    /// The same explicit OpenAI evidence approval and durable session ceilings
    /// apply; activation failures are never retried automatically.
    pub fn with_on_demand_native_models(
        self,
        policy: crate::residency::lifecycle::NativeLifecyclePolicy,
        human_approve: bool,
        allow_model_key_evidence: bool,
    ) -> Result<Self> {
        crate::security::authorize("human-cli", "model.residency.change")?;
        let mut selected =
            self.with_existing_native_models(policy, human_approve, allow_model_key_evidence)?;
        selected.native_on_demand = true;
        Ok(selected)
    }
    /// Return a task-local runtime for a model registration captured at the
    /// session root. It shares the original Store, resource pool, managed-worker
    /// policy and durable session ledger; it performs no registry reread.
    pub(crate) fn for_registered_model(
        &self,
        selection: &crate::models::Selection,
        registration: &crate::models::Registered,
    ) -> Result<Option<Self>> {
        registration.validate_snapshot(selection)?;
        if !registration.enabled || registration.manifest.max_output_tokens < 128 {
            return Ok(None);
        }
        // Check the language-only boundary against the original role map before
        // deriving the expert route, so profile pruning cannot bypass it.
        self.cfg
            .require_role_model("solver", &registration.manifest.model)?;
        let cfg = crate::models::configuration_from_snapshot(&self.cfg, selection, registration)?;
        if cfg.inference_auth_scope != self.cfg.inference_auth_scope
            || cfg.resource_admission != self.cfg.resource_admission
            || cfg.worker_process_limits != self.cfg.worker_process_limits
            || cfg.inference_process != self.cfg.inference_process
            || cfg.api_base != registration.manifest.api_base
            || cfg.model != registration.manifest.model
            || cfg.max_tokens > registration.manifest.max_output_tokens as usize
        {
            bail!("Registered expert route changed an operator security or resource setting")
        }
        let Some(backend) = self
            .backend
            .for_registered_model(selection, registration, &cfg)?
        else {
            return Ok(None);
        };
        if backend.input_token_admission() != cfg.input_token_admission {
            bail!("Registered expert backend cannot preserve input-token admission")
        }
        let routed = backend
            .for_role("solver")?
            .unwrap_or_else(|| backend.clone());
        let expected = crate::backend::ModelTarget {
            api_base: registration.manifest.api_base.clone(),
            model: registration.manifest.model.clone(),
        }
        .canonical()?;
        let target_matches = match routed.inference_target()? {
            Some(crate::backend::InferenceTarget::LocalHttp(target)) => target == expected,
            Some(crate::backend::InferenceTarget::ManagedNative(target)) => {
                let Some(policy) = &self.native_policy else {
                    bail!("Registered expert returned an unapproved managed native target")
                };
                let target = target.canonical()?;
                target.model == expected.model
                    && target.policy_sha256 == sha256(&serde_json::to_vec(policy.as_ref())?)
                    && url::Url::parse(&target.api_base)?.origin()
                        == url::Url::parse(&expected.api_base)?.origin()
                    && policy
                        .models
                        .iter()
                        .any(|model| model.model == target.model)
            }
            _ => false,
        };
        if !target_matches {
            bail!("Registered expert backend differs from its pinned local target and approved policy")
        }
        let mut selected = self.clone();
        selected.cfg = cfg;
        selected.backend = backend;
        Ok(Some(selected))
    }
    /// Bind native turns to the same configured budget as collective requests.
    /// Existing cloned runtimes keep their pool. Only trusted host setup calls this.
    pub fn with_resource_pool(
        mut self,
        actor: &str,
        pool: Option<Arc<crate::resource_scheduler::ResourcePool>>,
    ) -> Result<Self> {
        crate::security::authorize(actor, "resources.configure")?;
        if self.native_policy.is_some() {
            bail!("Native client model scope requires task-scoped resource ownership")
        }
        match (&self.cfg.resource_admission, &pool) {
            (None, None) => (),
            (Some(configuration), Some(pool)) if pool.matches(&self.store, configuration) => (),
            _ => bail!("Agent resource pool differs from its operator configuration"),
        }
        self.resource_pool = pool;
        self.task_scoped_resources = false;
        Ok(self)
    }
    /// Release idle client resource ownership so an approved lifecycle host can
    /// take exclusive model-mutation leases between requests. Active requests
    /// still construct the exact configured pool and validate unresolved history.
    pub fn with_task_scoped_resources(
        mut self,
        actor: &str,
        store: &Arc<Store>,
        configuration: Option<&crate::resource_scheduler::Configuration>,
    ) -> Result<Self> {
        crate::security::authorize(actor, "resources.configure")?;
        if !Arc::ptr_eq(&self.store, store) || self.cfg.resource_admission.as_ref() != configuration
        {
            bail!("Task-scoped agent resources differ from the host workspace or configuration")
        }
        self.resource_pool = None;
        self.task_scoped_resources = true;
        Ok(self)
    }
    fn collective_enabled(&self) -> bool {
        self.cfg.agent_collective || self.cfg.language_model().is_some()
    }
    fn worker_role_config(&self, role: &str) -> Result<Config> {
        let (model, temperature) = self.cfg.model_settings(role)?;
        let mut selected = self.cfg.clone();
        selected.model = model.to_owned();
        selected.temperature = temperature;
        // One-use worker delegation carries the already authorized exact target.
        // Root configuration/hash and role reservation retain the full network map.
        selected.reasoning_effort = self
            .cfg
            .role_reasoning_effort(role, None)
            .map(str::to_owned);
        selected.role_profiles.clear();
        selected.model_registration = None;
        selected.validate()?;
        Ok(selected)
    }
    pub fn validate(&self, request: &Turn) -> Result<usize> {
        if self.backend.input_token_admission() != self.cfg.input_token_admission {
            bail!("Configured agent backend cannot enforce input-token admission")
        }
        match (&self.cfg.resource_admission, &self.resource_pool) {
            (None, None) => (),
            (Some(_), None) if self.task_scoped_resources => (),
            (Some(configuration), Some(pool)) if pool.matches(&self.store, configuration) => (),
            _ => bail!("Configured agent resource pool is missing or changed"),
        }
        request.validate()?;
        if self.cfg.language_model().is_some() {
            for role in [
                "interface",
                "planner",
                "solver",
                "explorer",
                "critic",
                "reflector",
                "synthesizer",
            ] {
                if self.cfg.native_only_client && !matches!(role, "interface" | "synthesizer") {
                    continue;
                }
                if self.backend.for_role(role)?.is_none() {
                    bail!("Language-boundary conversations require explicit backend role routing")
                }
            }
        }

        if self.collective_enabled() && request.messages.len() > 254 {
            bail!("Collective conversations allow 254 messages plus two runtime role messages")
        }
        local::validate_token_request(&self.cfg, request)?;
        let bytes = serde_json::to_vec(request)?.len();
        if bytes > self.cfg.max_input_bytes || self.cfg.max_calls == 0 || self.cfg.max_cycles == 0 {
            bail!("Agent turn exceeds configured input or inference admission")
        }
        if self.cfg.max_tool_calls == 0
            && !request.tools.is_empty()
            && request.tool_choice.as_ref().is_none_or(|v| v != "none")
        {
            bail!("Tool proposals are disabled by the operator budget")
        }
        let tokens = request.max_tokens.unwrap_or(self.cfg.max_tokens.min(4096));
        if tokens == 0 || tokens > self.cfg.max_tokens || tokens > 16384 {
            bail!("Requested output tokens exceed configured admission")
        }
        if self.managed {
            // Reject an unrepresentable native frame before task/child admission.
            protocol::encode(&protocol::Packet {
                identity: protocol::Identity {
                    correlation: uuid::Uuid::nil().to_string(),
                    task: uuid::Uuid::nil().to_string(),
                    expires_at_ms: 1,
                },
                payload: protocol::Payload::Request {
                    turn: request.clone(),
                    allocation: tokens,
                },
            })?;
        }
        Ok(tokens)
    }
    /// Dispatch one already reserved call. Collective managed calls each retain
    /// their own one-use worker. Dispatch uses the original deadline; owned
    /// cleanup may outlive cancellation and remains subject to shutdown draining.
    async fn dispatch(
        &self,
        backend: Arc<dyn ChatBackend>,
        task: &str,
        request: &Turn,
        tokens: usize,
        deadline: Instant,
    ) -> Result<Completion> {
        self.dispatch_role(backend, task, "solver", request, tokens, deadline)
            .await
    }
    async fn dispatch_role(
        &self,
        backend: Arc<dyn ChatBackend>,
        task: &str,
        role: &str,
        request: &Turn,
        tokens: usize,
        deadline: Instant,
    ) -> Result<Completion> {
        let selected = backend.for_role(role)?;
        if selected.is_none() && self.cfg.language_model().is_some() {
            bail!("Selected backend cannot honor the pinned language/reasoning role map")
        }
        let backend = selected.unwrap_or(backend);
        self.dispatch_selected_role(backend, task, role, request, tokens, deadline)
            .await
    }

    /// Advisory capacity snapshot for a proposed wave, before durable admission.
    /// This does not reserve resources, activate models or prove provider slots.
    pub(crate) fn inference_wave_fits(
        &self,
        routes: &[(&str, Arc<dyn ChatBackend>)],
    ) -> Result<bool> {
        if routes.is_empty() || routes.len() > 4 {
            bail!("Client inference wave is outside its concurrency bound")
        }
        let targets = routes
            .iter()
            .map(|(role, backend)| {
                crate::fabric::protocol::actor(role)?;
                let selected = backend.for_role(role)?;
                if selected.is_none() && self.cfg.language_model().is_some() {
                    bail!("Selected backend cannot honor the pinned language/reasoning role map")
                }
                let selected = selected.unwrap_or_else(|| backend.clone());
                self.validate_selected_target(role, selected.as_ref())?;
                Ok((*role, selected.inference_target()?))
            })
            .collect::<Result<Vec<_>>>()?;
        match (&self.cfg.resource_admission, &self.resource_pool) {
            (Some(configuration), Some(pool)) if pool.matches(&self.store, configuration) => {
                pool.wave_fits(configuration, &targets)
            }
            (None, None) => Ok(true),
            _ => bail!("Configured client wave resource pool is missing or changed"),
        }
    }

    /// Select all wave routes before lifecycle preparation, then prepare them
    /// before polling any generation. Call only after full call/tool budget
    /// reservation; resource capacity is admitted separately per preparation.
    async fn prepare_role_wave(
        &self,
        backend: Arc<dyn ChatBackend>,
        task: &str,
        roles: &[&str],
        deadline: Instant,
    ) -> Result<Vec<Arc<dyn ChatBackend>>> {
        if roles.is_empty() || roles.len() > 4 {
            bail!("Client role wave is outside its concurrency bound")
        }
        let selected = roles
            .iter()
            .map(|role| {
                crate::fabric::protocol::actor(role)?;
                let route = backend.for_role(role)?;
                if route.is_none() && self.cfg.language_model().is_some() {
                    bail!("Selected backend cannot honor the pinned language/reasoning role map")
                }
                Ok(route.unwrap_or_else(|| backend.clone()))
            })
            .collect::<Result<Vec<_>>>()?;
        for (role, route) in roles.iter().zip(&selected) {
            self.validate_selected_target(role, route.as_ref())?;
        }
        let preparations = roles
            .iter()
            .zip(&selected)
            .map(|(role, route)| {
                Box::pin(self.prepare_selected_route(task, role, route, deadline))
                    as Pin<Box<dyn Future<Output = Result<()>> + Send + '_>>
            })
            .collect();
        // Settle every started preparation before propagating any failure. No
        // generation starts for a partially prepared wave and nothing is retried.
        let outcomes = crate::reasoning::parallel::join_all(preparations).await;
        for outcome in outcomes {
            outcome?;
        }
        Ok(selected)
    }

    /// Check a trusted adapter's declared destination before preparation or
    /// dispatch. Missing metadata remains explicitly unverified.
    fn validate_selected_target(&self, role: &str, route: &dyn ChatBackend) -> Result<()> {
        if self.cfg.native_only_client && !matches!(role, "interface" | "synthesizer") {
            bail!("Native-only client mode forbids reasoning-model inference")
        }
        if self.cfg.language_model().is_some() {
            let (expected_model, _) = self.cfg.model_settings(role)?;
            let configured = crate::backend::ModelTarget {
                api_base: self.cfg.api_base.clone(),
                model: expected_model.to_owned(),
            }
            .canonical()?;
            let declared = route.inference_target()?;
            let matches = match declared {
                Some(crate::backend::InferenceTarget::LocalHttp(target)) => {
                    target.canonical()? == configured
                }
                Some(crate::backend::InferenceTarget::Native(target)) => {
                    let target = target.canonical()?;
                    target.model == configured.model
                        && url::Url::parse(&target.api_base)?.origin()
                            == url::Url::parse(&configured.api_base)?.origin()
                }
                Some(crate::backend::InferenceTarget::ManagedNative(target)) => {
                    let target = target.canonical()?;
                    let Some(policy) = &self.native_policy else {
                        bail!("Managed client route lacks its approved native policy")
                    };
                    target.model == configured.model
                        && url::Url::parse(&target.api_base)?.origin()
                            == url::Url::parse(&configured.api_base)?.origin()
                        && target.policy_sha256 == sha256(&serde_json::to_vec(policy.as_ref())?)
                        && policy
                            .models
                            .iter()
                            .any(|model| model.model == target.model)
                }
                // Some offline or embedded adapters cannot declare a target.
                // Their response still passes the existing role-model check.
                Some(crate::backend::InferenceTarget::Deterministic) | None => true,
            };
            if !matches {
                bail!("Declared client inference target differs from its pinned role route")
            }
        }
        Ok(())
    }

    async fn prepare_selected_route(
        &self,
        task: &str,
        role: &str,
        route: &Arc<dyn ChatBackend>,
        deadline: Instant,
    ) -> Result<()> {
        self.validate_selected_target(role, route.as_ref())?;
        if !route.requires_preparation() {
            return Ok(());
        }
        let timeout = Duration::from_secs(self.cfg.timeout_seconds)
            .min(deadline.saturating_duration_since(Instant::now()));
        if timeout.is_zero() {
            bail!("Client role wave deadline exhausted before preparation")
        }
        let prepare = async {
            match (&self.cfg.resource_admission, &self.resource_pool) {
                (Some(configuration), Some(pool)) if pool.matches(&self.store, configuration) => {
                    pool.prepare_route(
                        task,
                        role,
                        configuration.allocation,
                        !configuration.working_profiles.is_empty(),
                        || route.inference_target(),
                        || route.prepare_for(task),
                    )
                    .await?;
                }
                (None, None) => route.prepare_for(task).await?,
                _ => bail!("Configured client preparation resource pool is missing or changed"),
            }
            Ok::<(), anyhow::Error>(())
        };
        tokio::time::timeout(timeout, prepare).await.map_err(|_| {
            anyhow::anyhow!(
                "Client role wave preparation timed out; lifecycle outcome may be unknown"
            )
        })?
    }

    async fn dispatch_selected_role(
        &self,
        backend: Arc<dyn ChatBackend>,
        task: &str,
        role: &str,
        request: &Turn,
        tokens: usize,
        deadline: Instant,
    ) -> Result<Completion> {
        match (&self.cfg.resource_admission, &self.resource_pool) {
            (Some(configuration), Some(pool)) if pool.matches(&self.store, configuration) => (),
            (None, None) => (),
            _ => bail!("Configured client inference resource pool is missing or changed"),
        }
        if Instant::now() >= deadline {
            bail!("Agent deadline exhausted before backend dispatch")
        }
        self.validate_selected_target(role, backend.as_ref())?;
        let process = if self.managed && self.collective_enabled() {
            let config = self.worker_role_config(role)?;
            let process = if role == "interface" {
                request.validate_language_interface_only()?;
                process::ProcessTask::new_language_interface(
                    config,
                    self.store.clone(),
                    task,
                    deadline,
                )?
            } else {
                process::ProcessTask::new(config, self.store.clone(), task, deadline)?
            };
            Some(Arc::new(process))
        } else {
            None
        };
        let backend: Arc<dyn ChatBackend> = process
            .as_ref()
            .map(|p| p.clone() as Arc<dyn ChatBackend>)
            .unwrap_or(backend);
        let result = if let (Some(configuration), Some(pool)) =
            (&self.cfg.resource_admission, &self.resource_pool)
        {
            // Admit the exact role target selected from the pinned operator map.
            let (completion, _) = if configuration.working_profiles.is_empty() {
                pool.execute(
                    task,
                    role,
                    configuration.allocation,
                    || backend.inference_target(),
                    || async {
                        if Instant::now() >= deadline {
                            bail!("Agent deadline exhausted after resource admission")
                        }
                        backend.complete_for(task, request, tokens).await
                    },
                )
                .await?
            } else {
                let pinned = backend.clone().pin()?.ok_or_else(|| {
                    anyhow::anyhow!("Configured working profiles require a pinnable agent backend")
                })?;
                pool.execute_profiled(
                    task,
                    role,
                    configuration.allocation,
                    || pinned.inference_target(),
                    || async {
                        if Instant::now() >= deadline {
                            bail!("Agent deadline exhausted after resource admission")
                        }
                        pinned.complete_for(task, request, tokens).await
                    },
                )
                .await?
            };
            Ok(completion)
        } else {
            if Instant::now() >= deadline {
                bail!("Agent deadline exhausted before inference")
            }
            backend.complete_for(task, request, tokens).await
        };
        if let Some(process) = process {
            process.shutdown().await?;
        }
        if let Ok(completion) = &result {
            if self.cfg.language_model().is_some() || self.cfg.model_registration.is_some() {
                let (expected, _) = self.cfg.model_settings(role)?;
                if completion.model != expected {
                    bail!("Completion differs from its pinned role or registered model target")
                }
            }
        }
        result
    }
    pub async fn run_until(
        &self,
        request: Turn,
        cancel: impl Future<Output = ()>,
    ) -> Result<TurnResult> {
        self.run_until_mode(request, cancel, false).await
    }

    /// Run one plain-text Language Interface turn without entering any
    /// cognitive collective or client-tool workflow.
    pub async fn run_language_interface_until(
        &self,
        request: Turn,
        cancel: impl Future<Output = ()>,
    ) -> Result<TurnResult> {
        request.validate_language_interface_only()?;
        self.run_until_mode(request, cancel, true).await
    }

    async fn run_until_mode(
        &self,
        request: Turn,
        cancel: impl Future<Output = ()>,
        language_interface_only: bool,
    ) -> Result<TurnResult> {
        let mut scoped;
        let runtime = if self.task_scoped_resources {
            scoped = self.clone();
            if self.native_policy.is_some() {
                scoped.native_owner = Some(crate::residency::lifecycle::Ownership::acquire(
                    self.store.clone(),
                )?);
            }
            if let Some(owner) = &scoped.native_owner {
                // Process-backed experts must share the existing exclusive
                // workspace owner rather than acquiring a conflicting lease.
                scoped.retained_typed_modules = self.typed_modules.clone();
                scoped.typed_modules = self
                    .typed_modules
                    .as_ref()
                    .map(|broker| broker.fork_owned(owner.clone()))
                    .transpose()?;
            }
            scoped.resource_pool = self
                .cfg
                .resource_admission
                .as_ref()
                .map(|configuration| {
                    crate::resource_scheduler::ResourcePool::configured_owned(
                        self.store.clone(),
                        configuration,
                        scoped.native_owner.clone(),
                    )
                })
                .transpose()?;
            scoped.task_scoped_resources = false;
            &scoped
        } else {
            self
        };
        runtime
            .run_with_resources(request, cancel, language_interface_only)
            .await
    }
    async fn run_with_resources(
        &self,
        request: Turn,
        cancel: impl Future<Output = ()>,
        language_interface_only: bool,
    ) -> Result<TurnResult> {
        let tokens = self.validate(&request)?;
        if !language_interface_only && self.collective_enabled() {
            return sessions::run(self, request, tokens, cancel).await;
        }
        if language_interface_only {
            request.validate_language_interface_only()?;
        }
        if request.messages.last().is_some_and(|m| {
            m.role == "tool"
                && m.tool_call_id
                    .as_deref()
                    .is_some_and(|id| id.starts_with("cgf_"))
        }) {
            bail!("Collective continuation is disabled; restore its original configuration")
        }
        let start = Instant::now();
        let model_registration = self.store.pin_model(&self.cfg)?;
        let _lease = self
            .store
            .runtime_lock
            .as_deref()
            .map(|p| ExecutionLease::acquire(p, false))
            .transpose()?;
        // Store only a digest here: client conversations may contain source code.
        let bytes = serde_json::to_vec(&request)?;
        let mode = if self.cfg.agent_collective && !language_interface_only {
            collective::mode(&self.cfg, &request)
        } else {
            "fast"
        };
        let task = self
            .store
            .create_task(&format!("Agent turn {}", sha256(&bytes)), mode)?;
        let mut guard = TurnGuard {
            store: self.store.clone(),
            task: task.clone(),
            finished: false,
        };
        let process = if self.managed
            && if language_interface_only {
                !self.collective_enabled()
            } else {
                !self.cfg.agent_collective
            } {
            let process_cfg = if language_interface_only {
                self.worker_role_config("interface")?
            } else {
                self.cfg.clone()
            };
            let deadline = start + Duration::from_secs(self.cfg.max_wall_seconds);
            Some(Arc::new(if language_interface_only {
                process::ProcessTask::new_language_interface(
                    process_cfg,
                    self.store.clone(),
                    &task,
                    deadline,
                )?
            } else {
                process::ProcessTask::new(process_cfg, self.store.clone(), &task, deadline)?
            }))
        } else {
            None
        };
        let backend: Arc<dyn ChatBackend> = process
            .as_ref()
            .map(|p| p.clone() as Arc<dyn ChatBackend>)
            .unwrap_or_else(|| self.backend.clone());
        let result = async {
            let admission_actor = if language_interface_only {
                "interface"
            } else {
                "praxis"
            };
            self.store.event(&task,"model_registration","runtime",json!({"registration":model_registration,"weight_identity_verified":false}))?;
            let actor = if language_interface_only {
                "interface"
            } else {
                "noesis"
            };
            let policy = if language_interface_only {
                TaskPolicy::language_interface(&task)?
            } else {
                TaskPolicy::agent(&task)?
            };
            policy.authorize(&task, actor, "llm.generate")?;
            self.store.event(&task,"agent_admission",admission_actor,json!({"format_version":1,"request_hash":sha256(&bytes),"prompt_bytes":bytes.len(),"reserved_output_tokens":tokens,"calls":if self.cfg.agent_collective && !language_interface_only { crate::reasoning::mode_limits(mode)?.0.min(self.cfg.max_calls) } else { 1 },"cycles":if self.cfg.agent_collective && !language_interface_only { crate::reasoning::mode_limits(mode)?.1.min(self.cfg.max_cycles) } else { 1 },"collective":self.cfg.agent_collective && !language_interface_only,"mode":mode,"session_budget_scope":"request","max_wall_seconds":self.cfg.max_wall_seconds,"model":self.cfg.model,"client_tools_executed":false,"verification":"unverified"}))?;
            self.store.event(
                &task,
                "agent_client_capabilities",
                "praxis",
                client_capability_audit(&request)?,
            )?;
            self.store.event(&task,"policy","security-kernel",json!({"actor":actor,"capability":"llm.generate","allowed":true}))?;
            if start.elapsed() >= Duration::from_secs(self.cfg.max_wall_seconds) {
                self.store.finish_task(&task,"exhausted","")?; guard.finished=true;
                bail!("Agent turn deadline exhausted before dispatch")
            }
            let completion = tokio::select! {
                biased;
                _ = cancel => { self.store.finish_task(&task,"cancelled","")?; guard.finished=true; bail!("Agent turn cancelled") },
                result = tokio::time::timeout_at(tokio::time::Instant::from_std(start + Duration::from_secs(self.cfg.max_wall_seconds)),async {
                    let deadline = start + Duration::from_secs(self.cfg.max_wall_seconds);
                    if language_interface_only {
                        self.dispatch_role(
                            backend.clone(),
                            &task,
                            "interface",
                            &request,
                            tokens,
                            deadline,
                        )
                        .await
                    } else {
                        self.dispatch(backend.clone(), &task, &request, tokens, deadline)
                            .await
                    }
                }) => match result {
                    Ok(result) => result?,
                    Err(_) => {self.store.finish_task(&task,"exhausted","")?; guard.finished=true; bail!("Agent turn deadline exhausted")},
                },
            };
            completion.validate(&request, self.cfg.max_tool_calls)?;
            if completion.output_tokens.is_some_and(|n|n > tokens as u64) { bail!("Provider exceeded reserved output tokens") }
            self.store.event(&task,"agent_result",actor,json!({"model":completion.model,"input_tokens":completion.input_tokens,"output_tokens":completion.output_tokens,"elapsed_ms":start.elapsed().as_secs_f64()*1000.0,"proposed_tools":completion.tool_calls.len(),"content_hash":sha256(completion.content.as_deref().unwrap_or("").as_bytes()),"verified":false,"tools_executed":0}))?;
            // Tool requests and client-reported results never establish verified success.
            self.store.finish_task(&task,"unverified","")?;
            guard.finished=true;
            Ok(TurnResult {task_id:task.clone(), completion})
        }.await;
        if let Some(process) = process {
            if let Err(error) = process.shutdown().await {
                self.store.finish_task(&task, "failed", "")?;
                guard.finished = true;
                return Err(error);
            }
        }
        if result.is_err() && !guard.finished {
            self.store.finish_task(&task, "failed", "")?;
            guard.finished = true;
        }
        result
    }
}

/// Record only hashes of client supplied descriptions and schemas. The catalog
/// is advisory model input: the client retains execution and the kernel grants
/// no tool rights based on these declarations.
fn client_capability_audit(request: &Turn) -> Result<serde_json::Value> {
    let functions = request
        .tools
        .iter()
        .map(|tool| {
            Ok(json!({
                "name": tool.function.name,
                "description_sha256": sha256(tool.function.description.as_bytes()),
                "schema_sha256": sha256(&serde_json::to_vec(&tool.function.parameters)?),
                "strict": tool.function.strict,
            }))
        })
        .collect::<Result<Vec<_>>>()?;
    let catalog_hash = sha256(&serde_json::to_vec(&functions)?);
    Ok(json!({
        "format_version": 1,
        "catalog_count": functions.len(),
        "catalog_sha256": catalog_hash,
        "functions": functions,
        "catalog_source": "client_supplied_untrusted_metadata",
        "client_owns_execution": true,
        "kernel_permissions_granted": false,
        "client_results_verified": false,
    }))
}

pub struct TurnResult {
    pub task_id: String,
    pub completion: Completion,
}
struct TurnGuard {
    store: Arc<Store>,
    task: String,
    finished: bool,
}
impl Drop for TurnGuard {
    fn drop(&mut self) {
        if !self.finished {
            let _ = self.store.finish_task(&self.task, "interrupted", "");
        }
    }
}

#[cfg(test)]
mod collective_tests;
#[cfg(test)]
mod session_context_tests;
#[cfg(test)]
mod sessions_tests;
#[cfg(test)]
mod tests;
