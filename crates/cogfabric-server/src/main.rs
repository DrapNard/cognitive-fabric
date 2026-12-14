use anyhow::Result;
use clap::{Parser, Subcommand};
use cogfabric::{agent::AgentRuntime, config::Config, engine::Engine, store::Store};
use std::{net::SocketAddr, path::PathBuf, sync::Arc};
#[derive(Parser)]
#[command(about = "Loopback OpenAI-compatible server built on the Cognitive Fabric core")]
struct Args {
    #[arg(long)]
    home: Option<PathBuf>,
    #[arg(long, default_value = "127.0.0.1:8234")]
    bind: SocketAddr,
    /// Execute supported typed tools through the compiled same-image module worker.
    #[arg(long, global = true)]
    typed_module_worker: bool,
    /// Pin reviewed workflow utility evidence for this HTTP service lifetime.
    #[arg(long, requires = "workflow_thresholds")]
    workflow_study: Option<PathBuf>,
    #[arg(long, requires = "workflow_study")]
    workflow_thresholds: Option<PathBuf>,
    /// Explicit operator policy for task-driven local model lifecycle.
    #[arg(long, global = true)]
    native_lifecycle_policy: Option<PathBuf>,
    #[arg(long, global = true, requires = "native_lifecycle_policy")]
    approve_native_lifecycle: bool,
    /// Bind Agent client turns to existing managed receipts under the same policy.
    #[arg(long, requires_all = ["native_lifecycle_policy", "approve_native_lifecycle", "allow_client_model_key_evidence"])]
    bind_client_existing_native_models: bool,
    /// Load an approved client model on first admitted use, within the original session scope.
    #[arg(long, requires_all = ["native_lifecycle_policy", "approve_native_lifecycle", "allow_client_model_key_evidence"], conflicts_with = "bind_client_existing_native_models")]
    activate_client_native_models: bool,
    /// Accept model-key/inventory evidence for OpenAI tool proposals; no response-instance attestation.
    #[arg(long)]
    allow_client_model_key_evidence: bool,
    /// Pin an immutable native Noesis candidate by ID@VERSION for this server process.
    #[arg(long = "native-noesis-candidate", action = clap::ArgAction::Append, requires = "approve_native_noesis_candidates", conflicts_with_all = ["native_noesis_current_selection", "native_noesis_pair_current_selection", "native_graph_noesis_pair_current_selection"])]
    native_noesis_candidate: Vec<String>,
    /// Load the persisted current candidate pin for CAPABILITY@ROLE into this server process.
    #[arg(long = "native-noesis-current-selection", action = clap::ArgAction::Append, requires = "approve_native_noesis_candidates", conflicts_with_all = ["native_noesis_candidate", "native_noesis_pair_current_selection", "native_graph_noesis_pair_current_selection"])]
    native_noesis_current_selection: Vec<String>,
    /// Load the persisted exact Solver→Critic pair selection for this process.
    #[arg(long, requires = "approve_native_noesis_candidates", conflicts_with_all = ["native_noesis_candidate", "native_noesis_current_selection", "native_graph_noesis_pair_current_selection"])]
    native_noesis_pair_current_selection: bool,
    /// Load the persisted graph-path Solver/Critic pair binding for this process.
    #[arg(long, requires = "approve_native_noesis_candidates", conflicts_with_all = ["native_noesis_candidate", "native_noesis_current_selection", "native_noesis_pair_current_selection"])]
    native_graph_noesis_pair_current_selection: bool,
    /// Explicitly approve loading pinned native Noesis candidates into this process.
    #[arg(long)]
    approve_native_noesis_candidates: bool,
    /// Permit authenticated live replacement from a newer current Noesis pin.
    #[arg(long, requires = "approve_native_noesis_candidates")]
    allow_native_noesis_reload: bool,
    /// Pin one immutable native Praxis candidate by ID@VERSION for this server process.
    #[arg(long, requires = "approve_native_praxis_candidates", conflicts_with_all = ["native_praxis_current_selection", "experimental_jev_artifact"])]
    native_praxis_candidate: Option<String>,
    /// Load the persisted current Praxis pin for CAPABILITY@praxis into this server process.
    #[arg(long, requires = "approve_native_praxis_candidates", conflicts_with_all = ["native_praxis_candidate", "experimental_jev_artifact"])]
    native_praxis_current_selection: Option<String>,
    /// Explicitly approve loading the pinned native Praxis candidate into this process.
    #[arg(long)]
    approve_native_praxis_candidates: bool,
    /// Permit authenticated live replacement or unload of the current Praxis pin.
    #[arg(long, requires_all = ["approve_native_praxis_candidates", "native_praxis_current_selection"])]
    allow_native_praxis_reload: bool,
    /// Load an experimental shared Jev artifact as ROLE=MANIFEST (Praxis or Noesis).
    #[arg(long = "experimental-jev-artifact", value_name = "ROLE=MANIFEST", action = clap::ArgAction::Append, requires = "approve_experimental_jev_artifacts", conflicts_with_all = ["native_praxis_candidate", "native_praxis_current_selection"])]
    experimental_jev_artifact: Vec<String>,
    /// Explicitly approve the experimental Praxis/Noesis artifact pair for this process.
    #[arg(long, requires = "experimental_jev_artifact")]
    approve_experimental_jev_artifacts: bool,
    #[command(subcommand)]
    worker: Option<Worker>,
}
// Managed collective tools relaunch the running image. Keep only their typed
// worker entry points here; all worker implementation remains in the core.
#[derive(Subcommand)]
enum Worker {
    #[command(hide = true, name = "module-worker")]
    Module {
        #[arg(long)]
        socket: PathBuf,
        #[arg(long)]
        host_pid: u32,
    },
    #[command(hide = true, name = "agent-worker")]
    Agent {
        #[arg(long)]
        socket: PathBuf,
        #[arg(long)]
        host_pid: u32,
    },
    #[command(hide = true, name = "inference-worker")]
    Inference {
        #[arg(long)]
        socket: PathBuf,
        #[arg(long)]
        host_pid: u32,
    },
    #[command(hide = true, name = "arithmetic-worker")]
    Arithmetic {
        #[arg(long)]
        socket: PathBuf,
        #[arg(long)]
        host_pid: u32,
    },
    #[command(hide = true, name = "sql-worker")]
    Sql {
        #[arg(long)]
        socket: PathBuf,
        #[arg(long)]
        host_pid: u32,
    },
    /// Internal one-shot read-only NVML sampler.
    #[command(hide = true, name = "gpu-nvml-worker")]
    GpuNvml,
}
#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    if let Some(worker) = args.worker {
        if args.workflow_study.is_some()
            || args.workflow_thresholds.is_some()
            || args.native_lifecycle_policy.is_some()
            || args.approve_native_lifecycle
            || args.bind_client_existing_native_models
            || args.activate_client_native_models
            || args.allow_client_model_key_evidence
            || !args.native_noesis_candidate.is_empty()
            || !args.native_noesis_current_selection.is_empty()
            || args.native_noesis_pair_current_selection
            || args.native_graph_noesis_pair_current_selection
            || args.approve_native_noesis_candidates
            || args.native_praxis_candidate.is_some()
            || args.native_praxis_current_selection.is_some()
            || args.approve_native_praxis_candidates
            || !args.experimental_jev_artifact.is_empty()
            || args.approve_experimental_jev_artifacts
            || args.typed_module_worker
        {
            anyhow::bail!("Policy options are not valid for worker commands")
        }
        if let Worker::Module { socket, host_pid } = &worker {
            return cogfabric::fabric::modules::worker_entrypoint(socket, *host_pid).await;
        }
        if matches!(&worker, Worker::GpuNvml) {
            return cogfabric::gpu::nvml::run_worker();
        }
        let home = args
            .home
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("Worker requires an explicit home"))?;
        return match worker {
            Worker::Module { .. } => unreachable!("Module worker returned above"),
            Worker::Agent { socket, host_pid } => {
                cogfabric::agent::process::run_worker(home, &socket, host_pid).await
            }
            Worker::Inference { socket, host_pid } => {
                cogfabric::fabric::unix::process::run_worker(home, &socket, host_pid).await
            }
            Worker::Arithmetic { socket, host_pid } => {
                cogfabric::fabric::tools::unix::process::run_worker(home, &socket, host_pid, false)
                    .await
            }
            Worker::Sql { socket, host_pid } => {
                cogfabric::fabric::tools::unix::process::run_worker(home, &socket, host_pid, true)
                    .await
            }
            Worker::GpuNvml => unreachable!("GPU worker returned above"),
        };
    }
    if args.allow_client_model_key_evidence
        && !args.bind_client_existing_native_models
        && !args.activate_client_native_models
    {
        anyhow::bail!(
            "Client model-key evidence approval requires an explicit client native model mode"
        )
    }
    if args.native_lifecycle_policy.is_some() && !args.approve_native_lifecycle {
        anyhow::bail!("Native lifecycle policy requires explicit operator approval")
    }
    if args.native_lifecycle_policy.is_some() && args.typed_module_worker {
        anyhow::bail!("Set typed_module_worker inside the approved native lifecycle policy")
    }
    let has_native_noesis_selection = !args.native_noesis_candidate.is_empty()
        || !args.native_noesis_current_selection.is_empty()
        || args.native_noesis_pair_current_selection
        || args.native_graph_noesis_pair_current_selection;
    if args.allow_native_noesis_reload
        && !args.native_noesis_pair_current_selection
        && args.native_noesis_current_selection.is_empty()
    {
        anyhow::bail!("Native Noesis reload requires a current single-role or pair selection")
    }
    if has_native_noesis_selection != args.approve_native_noesis_candidates {
        anyhow::bail!("Native Noesis loading requires a pinned candidate set and explicit approval")
    }
    let has_native_praxis_selection =
        args.native_praxis_candidate.is_some() || args.native_praxis_current_selection.is_some();
    if has_native_praxis_selection != args.approve_native_praxis_candidates {
        anyhow::bail!("Native Praxis loading requires a pinned candidate and explicit approval")
    }
    if args.experimental_jev_artifact.is_empty() == args.approve_experimental_jev_artifacts {
        anyhow::bail!("Experimental Jev artifact loading requires explicit operator approval")
    }
    // Read and validate reviewed policy before configuration or runtime state
    // is loaded. HTTP requests cannot replace this pinned policy.
    let native_lifecycle = args
        .native_lifecycle_policy
        .as_ref()
        .map(cogfabric::residency::lifecycle::NativeLifecyclePolicy::load)
        .transpose()?;
    // Validate and pin the optional policy before loading or preparing state and
    // before constructing either inference backend. Requests cannot replace it.
    let workflow_router: Option<Arc<dyn cogfabric::routing::ExpertRouter>> = match (
        args.workflow_study.as_deref(),
        args.workflow_thresholds.as_deref(),
    ) {
        (Some(study), Some(thresholds)) => Some(Arc::new(
            cogfabric::routing::empirical::load_files(study, thresholds)?,
        )),
        (None, None) => None,
        _ => anyhow::bail!("Workflow study and thresholds must be provided together"),
    };
    cogfabric_server::validate_bind(args.bind)?;
    let token = std::env::var("COGFABRIC_SERVER_API_KEY").map_err(|_| {
        anyhow::anyhow!("Set a dedicated COGFABRIC_SERVER_API_KEY (32+ characters)")
    })?;
    let cfg = Config::load(args.home, None)?;
    cfg.prepare()?;
    let store = Arc::new(Store::open_with_limit(&cfg.db(), cfg.max_database_bytes)?);
    cogfabric::store::bootstrap(&store)?;
    let agent = AgentRuntime::local(cfg.clone(), store.clone())?;
    let agent = if args.bind_client_existing_native_models || args.activate_client_native_models {
        let policy = native_lifecycle.as_ref().ok_or_else(|| {
            anyhow::anyhow!("Client model binding requires the approved native policy")
        })?;
        if args.activate_client_native_models {
            agent.with_on_demand_native_models(
                policy.clone(),
                args.approve_native_lifecycle,
                args.allow_client_model_key_evidence,
            )?
        } else {
            agent.with_existing_native_models(
                policy.clone(),
                args.approve_native_lifecycle,
                args.allow_client_model_key_evidence,
            )?
        }
    } else {
        agent
    };
    let client_typed_modules = args.typed_module_worker && cfg.language_model().is_some();
    // Native Engine tasks install their own owned worker from the policy and
    // require an empty template registry. Keep the client's host registry
    // separate; each native client turn binds it to its existing owner.
    let native_client_modules = if cfg.language_model().is_some()
        && native_lifecycle
            .as_ref()
            .is_some_and(|policy| policy.typed_module_worker)
    {
        let broker = Arc::new(cogfabric::fabric::modules::Broker::new(store.clone()));
        broker.register(
            Arc::new(
                cogfabric::fabric::modules::ProcessModule::builtin(store.clone())?
                    .with_process_limits(cfg.worker_process_limits)?,
            ),
            cogfabric::fabric::modules::Limits::default(),
        )?;
        Some(broker)
    } else {
        None
    };
    let native_candidate_root = cfg.home.join("training-artifacts");
    let engine = Engine::new(cfg, store.clone());
    let engine = if !has_native_noesis_selection {
        engine
    } else if args.native_graph_noesis_pair_current_selection {
        let selection = store
            .current_graph_noesis_pair_binding_selection()?
            .ok_or_else(|| {
                anyhow::anyhow!("No current graph Noesis pair binding selection exists")
            })?;
        let pair_artifacts = store
            .graph_noesis_pair_binding_artifacts(&selection.binding_id, &native_candidate_root)?;
        engine.with_registered_graph_noesis_pair_binding_and_selection(
            pair_artifacts,
            selection,
            args.approve_native_noesis_candidates,
        )?
    } else if args.native_noesis_pair_current_selection {
        let selection = store
            .current_noesis_pair_candidate_selection()?
            .ok_or_else(|| anyhow::anyhow!("No current Noesis pair candidate selection exists"))?;
        let pair_artifacts = store.noesis_pair_candidate_artifacts(
            &selection.candidate_id,
            selection.candidate_version,
            &selection.artifact_sha256,
            &native_candidate_root,
        )?;
        engine.with_registered_modular_noesis_pair_candidate_and_selection(
            &pair_artifacts.candidate,
            pair_artifacts.artifact_bundle,
            Some(selection),
            args.approve_native_noesis_candidates,
        )?
    } else {
        let candidates = if args.native_noesis_candidate.is_empty() {
            load_current_native_noesis_selections(
                &store,
                &args.native_noesis_current_selection,
                &native_candidate_root,
            )?
        } else {
            load_native_noesis_candidates(
                &store,
                &args.native_noesis_candidate,
                &native_candidate_root,
            )?
        };
        engine.with_registered_modular_noesis_candidates_with_selections(
            candidates,
            args.approve_native_noesis_candidates,
        )?
    };
    let engine = if !has_native_praxis_selection {
        engine
    } else {
        let candidate = if let Some(selection) = args.native_praxis_candidate.as_deref() {
            let (candidate, bundle) =
                load_native_praxis_candidate(&store, selection, &native_candidate_root)?;
            (candidate, bundle, None)
        } else {
            let (candidate, bundle, selection) = load_current_native_praxis_selection(
                &store,
                args.native_praxis_current_selection.as_deref().unwrap(),
                &native_candidate_root,
            )?;
            (candidate, bundle, Some(selection))
        };
        engine.with_registered_praxis_candidate_selection(
            candidate.0,
            candidate.1,
            candidate.2,
            args.approve_native_praxis_candidates,
        )?
    };
    let engine = if args.experimental_jev_artifact.is_empty() {
        engine
    } else {
        let artifacts = parse_experimental_jev_artifacts(&args.experimental_jev_artifact)?;
        engine.with_jev_artifacts(artifacts, args.approve_experimental_jev_artifacts)?
    };
    let engine = if args.typed_module_worker {
        engine.with_builtin_module_worker()?
    } else {
        engine
    };
    let engine = match workflow_router {
        Some(router) => engine.with_expert_router(router)?,
        None => engine,
    };
    let engine = match native_lifecycle {
        Some(policy) => {
            engine.with_approved_native_lifecycle(policy, args.approve_native_lifecycle)?
        }
        None => engine,
    };
    let agent = if client_typed_modules {
        agent.with_typed_modules(engine.modules.clone())?
    } else if let Some(broker) = native_client_modules {
        agent.with_typed_modules(broker)?
    } else {
        agent
    };
    let server = cogfabric_server::Server::new(agent, engine, &token)?
        .with_native_noesis_reload(
            args.allow_native_noesis_reload,
            args.approve_native_noesis_candidates,
        )?
        .with_native_praxis_reload(
            args.allow_native_praxis_reload,
            args.approve_native_praxis_candidates,
        )?;
    let listener = tokio::net::TcpListener::bind(args.bind).await?;
    eprintln!(
        "Cognitive Fabric HTTP API listening on {}",
        listener.local_addr()?
    );
    cogfabric_server::serve_until(server, listener, async {
        let _ = tokio::signal::ctrl_c().await;
    })
    .await
}

fn load_native_praxis_candidate(
    store: &Store,
    selection: &str,
    artifact_root: &std::path::Path,
) -> Result<(
    cogfabric::store::native_candidates::NativeModelCandidate,
    Vec<u8>,
)> {
    let (id, version) = selection
        .split_once('@')
        .ok_or_else(|| anyhow::anyhow!("Native Praxis candidate must use ID@VERSION"))?;
    let version: u32 = version.parse()?;
    anyhow::ensure!(
        !id.is_empty() && version > 0,
        "Invalid native Praxis candidate pin"
    );
    let (candidate, bundle) = store.native_candidate_bundle(id, artifact_root)?;
    anyhow::ensure!(
        candidate.role == "praxis" && candidate.version == version,
        "Native Praxis candidate version or role changed"
    );
    Ok((candidate, bundle))
}

fn load_current_native_praxis_selection(
    store: &Store,
    selection: &str,
    artifact_root: &std::path::Path,
) -> Result<(
    cogfabric::store::native_candidates::NativeModelCandidate,
    Vec<u8>,
    cogfabric::store::native_candidates::NativeModelSelection,
)> {
    let (capability, role) = selection
        .split_once('@')
        .ok_or_else(|| anyhow::anyhow!("Native Praxis selection must use CAPABILITY@ROLE"))?;
    anyhow::ensure!(
        role == "praxis",
        "Native Praxis selection role must be praxis"
    );
    let pin = store
        .native_candidate_selection_current(capability, role)?
        .ok_or_else(|| anyhow::anyhow!("No current native Praxis pin for {selection}"))?;
    let (candidate, bundle) = store.native_candidate_bundle(&pin.candidate_id, artifact_root)?;
    anyhow::ensure!(
        candidate.capability == pin.capability
            && candidate.role == pin.role
            && candidate.version == pin.candidate_version
            && candidate.artifact_sha256 == pin.artifact_sha256,
        "Current native Praxis selection no longer matches its candidate"
    );
    Ok((candidate, bundle, pin))
}

type NativeNoesisStartupModels = std::collections::BTreeMap<
    cogfabric::jev_model::modular_noesis::NoesisMechanism,
    (
        cogfabric::store::native_candidates::NativeModelCandidate,
        Vec<u8>,
        Option<cogfabric::store::native_candidates::NativeModelSelection>,
    ),
>;

fn load_native_noesis_candidates(
    store: &Store,
    selections: &[String],
    artifact_root: &std::path::Path,
) -> Result<NativeNoesisStartupModels> {
    use cogfabric::jev_model::modular_noesis::NoesisMechanism;
    use std::collections::{BTreeMap, BTreeSet};

    anyhow::ensure!(
        !selections.is_empty() && selections.len() <= 5,
        "Select one to five native Noesis candidates"
    );
    let mut ids = BTreeSet::new();
    let mut models = BTreeMap::new();
    for selection in selections {
        let (id, version) = selection
            .split_once('@')
            .ok_or_else(|| anyhow::anyhow!("Native Noesis candidate must use ID@VERSION"))?;
        let version: u32 = version.parse()?;
        anyhow::ensure!(
            version > 0 && ids.insert(id.to_owned()),
            "Duplicate candidate or invalid candidate version"
        );
        let (candidate, bundle) = store.native_candidate_bundle(id, artifact_root)?;
        anyhow::ensure!(
            candidate.version == version,
            "Native Noesis candidate version changed"
        );
        let mechanism = match candidate.role.as_str() {
            "solver" => NoesisMechanism::Solver,
            "critic" => NoesisMechanism::Critic,
            "explorer" => NoesisMechanism::Explorer,
            "planner" => NoesisMechanism::Planner,
            "reflector" => NoesisMechanism::Reflector,
            _ => anyhow::bail!("Unsupported native Noesis candidate role"),
        };
        anyhow::ensure!(
            models
                .insert(mechanism, (candidate, bundle, None))
                .is_none(),
            "Only one pinned candidate per Noesis mechanism may be loaded"
        );
    }
    Ok(models)
}

fn load_current_native_noesis_selections(
    store: &Store,
    selections: &[String],
    artifact_root: &std::path::Path,
) -> Result<NativeNoesisStartupModels> {
    use cogfabric::jev_model::modular_noesis::NoesisMechanism;
    use std::collections::{BTreeMap, BTreeSet};

    anyhow::ensure!(
        !selections.is_empty() && selections.len() <= 5,
        "Select one to five current native Noesis pins"
    );
    let mut keys = BTreeSet::new();
    let mut models = BTreeMap::new();
    for selector in selections {
        let (capability, role) = selector
            .split_once('@')
            .ok_or_else(|| anyhow::anyhow!("Native Noesis selection must use CAPABILITY@ROLE"))?;
        anyhow::ensure!(
            !capability.is_empty()
                && capability.len() <= 96
                && capability
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || b"._-".contains(&byte))
                && matches!(
                    role,
                    "solver" | "critic" | "explorer" | "planner" | "reflector"
                )
                && keys.insert((capability.to_owned(), role.to_owned())),
            "Invalid or duplicate native Noesis current-selection key"
        );
        let pin = store
            .native_candidate_selection_current(capability, role)?
            .ok_or_else(|| anyhow::anyhow!("No current native Noesis pin for {selector}"))?;
        anyhow::ensure!(
            pin.capability == capability && pin.role == role,
            "Stored native Noesis selection key does not match the request"
        );
        let (candidate, bundle) =
            store.native_candidate_bundle(&pin.candidate_id, artifact_root)?;
        anyhow::ensure!(
            candidate.capability == pin.capability
                && candidate.role == pin.role
                && candidate.version == pin.candidate_version
                && candidate.artifact_sha256 == pin.artifact_sha256,
            "Current native Noesis selection no longer matches its candidate"
        );
        let mechanism = match role {
            "solver" => NoesisMechanism::Solver,
            "critic" => NoesisMechanism::Critic,
            "explorer" => NoesisMechanism::Explorer,
            "planner" => NoesisMechanism::Planner,
            "reflector" => NoesisMechanism::Reflector,
            _ => unreachable!("selection role was validated"),
        };
        anyhow::ensure!(
            models
                .insert(mechanism, (candidate, bundle, Some(pin)))
                .is_none(),
            "Only one current candidate per Noesis mechanism may be loaded"
        );
    }
    Ok(models)
}

fn parse_experimental_jev_artifacts(
    selections: &[String],
) -> Result<std::collections::BTreeMap<cogfabric::jev::Role, PathBuf>> {
    anyhow::ensure!(
        selections.len() == 2,
        "The HTTP native Jev pair requires exactly one Praxis and one Noesis artifact"
    );
    let mut artifacts = std::collections::BTreeMap::new();
    for selection in selections {
        let (role, manifest) = selection
            .split_once('=')
            .ok_or_else(|| anyhow::anyhow!("Experimental Jev artifact must use ROLE=MANIFEST"))?;
        let role = match role {
            "praxis" => cogfabric::jev::Role::Praxis,
            "noesis" => cogfabric::jev::Role::Noesis,
            _ => anyhow::bail!("Experimental Jev role must be praxis or noesis"),
        };
        anyhow::ensure!(
            !manifest.is_empty() && artifacts.insert(role, PathBuf::from(manifest)).is_none(),
            "Experimental Jev artifact path is empty or role is duplicated"
        );
    }
    anyhow::ensure!(
        artifacts.contains_key(&cogfabric::jev::Role::Praxis)
            && artifacts.contains_key(&cogfabric::jev::Role::Noesis),
        "The HTTP native Jev pair requires one Praxis and one Noesis artifact"
    );
    Ok(artifacts)
}

#[cfg(test)]
mod experimental_jev_startup_tests {
    use super::parse_experimental_jev_artifacts;
    use cogfabric::jev::Role;

    #[test]
    fn experimental_jev_startup_requires_exact_role_pair() {
        let artifacts = parse_experimental_jev_artifacts(&[
            "praxis=/models/praxis.json".into(),
            "noesis=/models/noesis.json".into(),
        ])
        .unwrap();
        assert_eq!(
            artifacts[&Role::Praxis],
            std::path::Path::new("/models/praxis.json")
        );
        assert_eq!(
            artifacts[&Role::Noesis],
            std::path::Path::new("/models/noesis.json")
        );
        assert!(parse_experimental_jev_artifacts(&["praxis=/models/praxis.json".into()]).is_err());
        assert!(parse_experimental_jev_artifacts(&[
            "praxis=/models/praxis.json".into(),
            "praxis=/models/other.json".into(),
        ])
        .is_err());
        assert!(parse_experimental_jev_artifacts(&[
            "praxis=/models/praxis.json".into(),
            "planner=/models/noesis.json".into(),
        ])
        .is_err());
    }
}
