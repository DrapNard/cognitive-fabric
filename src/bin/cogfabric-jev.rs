//! Operator-invoked runner for shared Burn-based Jev artifacts.

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use cogfabric::{
    config::Config,
    engine::Engine,
    jev::Role,
    jev_model::{CognitiveRole, LoadedJevArtifact, PersistentCognitiveState},
    security,
    store::{self, Store},
};
use serde::Serialize;
use std::{
    fs::OpenOptions,
    io::Write,
    os::unix::fs::OpenOptionsExt,
    path::{Path, PathBuf},
    sync::Arc,
};

#[derive(Parser)]
#[command(
    name = "cogfabric-jev",
    version,
    about = "Run trained shared-architecture Jev models on structured inputs"
)]
struct Args {
    #[arg(long, global = true)]
    home: Option<PathBuf>,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Run Praxis and Noesis concurrently, carrying the supplied latent state.
    Run {
        #[arg(long)]
        praxis_manifest: PathBuf,
        #[arg(long)]
        noesis_manifest: PathBuf,
        #[arg(long)]
        praxis_observation: PathBuf,
        #[arg(long)]
        noesis_observation: PathBuf,
        /// Previous state JSON returned by an earlier call; omitted to start a new session.
        #[arg(long)]
        state: Option<PathBuf>,
        /// New state JSON path. Existing paths are refused; use versioned state snapshots.
        #[arg(long)]
        state_out: Option<PathBuf>,
    },
    /// Run Praxis against a variable-size Noesis graph with per-entity state.
    RunGraph {
        #[arg(long)]
        praxis_manifest: PathBuf,
        #[arg(long)]
        noesis_manifest: PathBuf,
        #[arg(long)]
        praxis_observation: PathBuf,
        #[arg(long)]
        noesis_observations: PathBuf,
        #[arg(long)]
        entity_ids: PathBuf,
        #[arg(long)]
        attention_mask: PathBuf,
        #[arg(long)]
        state: Option<PathBuf>,
        #[arg(long)]
        state_out: Option<PathBuf>,
    },
    /// Create a durable checkpoint for an explicitly approved local Praxis/Noesis pair.
    SessionCreate {
        #[arg(long)]
        praxis_manifest: PathBuf,
        #[arg(long)]
        noesis_manifest: PathBuf,
        #[arg(long = "entity-id", required = true)]
        entity_ids: Vec<String>,
        #[arg(long)]
        approve: bool,
    },
    /// Inspect one durable Praxis/Noesis session and its exact artifact pins.
    SessionInspect { id: String },
    /// Execute and persist one graph-shaped Praxis/Noesis cycle.
    SessionStep {
        id: String,
        #[arg(long)]
        expected_revision: u32,
        #[arg(long)]
        praxis_manifest: PathBuf,
        #[arg(long)]
        noesis_manifest: PathBuf,
        #[arg(long)]
        praxis_observation: PathBuf,
        #[arg(long)]
        noesis_observations: PathBuf,
        #[arg(long)]
        attention_mask: PathBuf,
        #[arg(long)]
        approve: bool,
    },
    /// Recover an interrupted session after explicitly confirming its cycle had no external effects.
    SessionRecover {
        id: String,
        #[arg(long)]
        expected_revision: u32,
        #[arg(long)]
        confirm_no_external_effects: bool,
    },
    /// Close an active durable Praxis/Noesis session.
    SessionClose { id: String },
}

#[derive(Serialize)]
struct CliOutput {
    result: cogfabric::engine::ExperimentalJevPairOutcome,
    state_out: Option<PathBuf>,
}

#[derive(Serialize)]
struct CliGraphOutput {
    result: cogfabric::engine::ExperimentalJevGraphPairOutcome,
    state_out: Option<PathBuf>,
}

#[tokio::main]
async fn main() {
    if let Err(error) = run().await {
        eprintln!("cogfabric-jev: {error:#}");
        std::process::exit(1);
    }
}

async fn run() -> Result<()> {
    let Args { home, command } = Args::parse();
    match command {
        Command::Run {
            praxis_manifest,
            noesis_manifest,
            praxis_observation,
            noesis_observation,
            state,
            state_out,
        } => {
            let praxis = load_artifact(&praxis_manifest, CognitiveRole::Praxis)?;
            let noesis = load_artifact(&noesis_manifest, CognitiveRole::Noesis)?;
            let praxis_observation =
                read_vector(&praxis_observation, praxis.manifest.observation_width)?;
            let noesis_observation =
                read_vector(&noesis_observation, noesis.manifest.observation_width)?;
            let state = match state {
                Some(path) => {
                    let bytes = security::read_regular_bytes(&path, 64 * 1024)?;
                    serde_json::from_slice::<PersistentCognitiveState>(&bytes)?
                }
                None => PersistentCognitiveState::initialize(&praxis, &noesis)?,
            };
            state.validate(&praxis, &noesis)?;

            let store = Arc::new(Store::in_memory()?);
            store::bootstrap(&store)?;
            let mut artifacts = std::collections::BTreeMap::new();
            artifacts.insert(Role::Praxis, praxis_manifest);
            artifacts.insert(Role::Noesis, noesis_manifest);
            let engine = Engine::new(Config::default(), store)
                .with_experimental_jev_artifacts(artifacts, true)?;
            let result = engine
                .infer_experimental_jev_pair(
                    praxis_observation,
                    noesis_observation,
                    state,
                    std::future::pending::<()>(),
                )
                .await?;
            if let Some(path) = state_out.as_ref() {
                write_new_private_file(path, &serde_json::to_vec_pretty(&result.state)?)?;
            }
            println!(
                "{}",
                serde_json::to_string_pretty(&CliOutput { result, state_out })?
            );
        }
        Command::RunGraph {
            praxis_manifest,
            noesis_manifest,
            praxis_observation,
            noesis_observations,
            entity_ids,
            attention_mask,
            state,
            state_out,
        } => {
            let praxis = load_artifact(&praxis_manifest, CognitiveRole::Praxis)?;
            let noesis = load_artifact(&noesis_manifest, CognitiveRole::Noesis)?;
            let praxis_observation =
                read_vector(&praxis_observation, praxis.manifest.observation_width)?;
            let entity_ids: Vec<String> = read_json_array(&entity_ids, 64 * 1024)?;
            anyhow::ensure!(
                !entity_ids.is_empty() && entity_ids.len() <= 512,
                "Invalid entity count"
            );
            let noesis_observations = read_float_values(
                &noesis_observations,
                entity_ids.len() * noesis.manifest.observation_width,
            )?;
            let attention_mask: Vec<u8> = read_json_array(&attention_mask, 1024 * 1024)?;
            anyhow::ensure!(
                attention_mask.len() == entity_ids.len() * entity_ids.len(),
                "Attention mask must contain one byte per entity pair"
            );
            let state = match state {
                Some(path) => {
                    let bytes = security::read_regular_bytes(&path, 256 * 1024)?;
                    serde_json::from_slice::<PersistentCognitiveState>(&bytes)?
                }
                None => PersistentCognitiveState::initialize_graph(
                    &praxis,
                    &noesis,
                    entity_ids.clone(),
                )?,
            };
            state.validate(&praxis, &noesis)?;
            anyhow::ensure!(
                state.entity_ids == entity_ids,
                "State entity IDs do not match this graph"
            );

            let store = Arc::new(Store::in_memory()?);
            store::bootstrap(&store)?;
            let mut artifacts = std::collections::BTreeMap::new();
            artifacts.insert(Role::Praxis, praxis_manifest);
            artifacts.insert(Role::Noesis, noesis_manifest);
            let engine = Engine::new(Config::default(), store)
                .with_experimental_jev_artifacts(artifacts, true)?;
            let result = engine
                .infer_experimental_jev_graph_pair(
                    praxis_observation,
                    noesis_observations,
                    entity_ids,
                    attention_mask,
                    state,
                    std::future::pending::<()>(),
                )
                .await?;
            if let Some(path) = state_out.as_ref() {
                write_new_private_file(path, &serde_json::to_vec_pretty(&result.state)?)?;
            }
            println!(
                "{}",
                serde_json::to_string_pretty(&CliGraphOutput { result, state_out })?
            );
        }
        Command::SessionCreate {
            praxis_manifest,
            noesis_manifest,
            entity_ids,
            approve,
        } => {
            require_artifact_approval(approve)?;
            let (cfg, store) = open_session_store(home)?;
            let mut artifacts = std::collections::BTreeMap::new();
            artifacts.insert(Role::Praxis, praxis_manifest);
            artifacts.insert(Role::Noesis, noesis_manifest);
            let engine =
                Engine::new(cfg, store).with_experimental_jev_artifacts(artifacts, true)?;
            let session = engine.create_experimental_jev_pair_session(entity_ids)?;
            println!("{}", serde_json::to_string_pretty(&session)?);
        }
        Command::SessionInspect { id } => {
            let (_, store) = open_session_store(home)?;
            let session = store.inspect_jev_pair_session(&id)?;
            println!("{}", serde_json::to_string_pretty(&session)?);
        }
        Command::SessionStep {
            id,
            expected_revision,
            praxis_manifest,
            noesis_manifest,
            praxis_observation,
            noesis_observations,
            attention_mask,
            approve,
        } => {
            require_artifact_approval(approve)?;
            let (cfg, store) = open_session_store(home)?;
            let session = store.inspect_jev_pair_session(&id)?;
            let praxis = load_artifact(&praxis_manifest, CognitiveRole::Praxis)?;
            let noesis = load_artifact(&noesis_manifest, CognitiveRole::Noesis)?;
            let praxis_observation =
                read_vector(&praxis_observation, praxis.manifest.observation_width)?;
            let entity_count = session.state.entity_ids.len();
            let noesis_observations = read_float_values(
                &noesis_observations,
                entity_count * noesis.manifest.observation_width,
            )?;
            anyhow::ensure!(
                noesis_observations.len() == entity_count * noesis.manifest.observation_width,
                "Noesis observation matrix has invalid dimensions"
            );
            let attention_mask: Vec<u8> = read_json_array(&attention_mask, 1024 * 1024)?;
            anyhow::ensure!(
                attention_mask.len() == entity_count * entity_count
                    && attention_mask.iter().all(|value| *value <= 1)
                    && (0..entity_count)
                        .all(|entity| attention_mask[entity * entity_count + entity] == 1),
                "Attention mask has invalid dimensions or diagonal"
            );
            let mut artifacts = std::collections::BTreeMap::new();
            artifacts.insert(Role::Praxis, praxis_manifest);
            artifacts.insert(Role::Noesis, noesis_manifest);
            let engine =
                Engine::new(cfg, store).with_experimental_jev_artifacts(artifacts, true)?;
            let cancel = async {
                let _ = tokio::signal::ctrl_c().await;
            };
            let result = engine
                .step_experimental_jev_pair_session(
                    &id,
                    expected_revision,
                    praxis_observation,
                    noesis_observations,
                    attention_mask,
                    cancel,
                )
                .await?;
            println!("{}", serde_json::to_string_pretty(&result)?);
        }
        Command::SessionRecover {
            id,
            expected_revision,
            confirm_no_external_effects,
        } => {
            anyhow::ensure!(
                confirm_no_external_effects,
                "Session recovery requires --confirm-no-external-effects"
            );
            let (_, store) = open_session_store(home)?;
            store.recover_jev_pair_session(&id, expected_revision, true)?;
            let session = store.inspect_jev_pair_session(&id)?;
            println!("{}", serde_json::to_string_pretty(&session)?);
        }
        Command::SessionClose { id } => {
            let (_, store) = open_session_store(home)?;
            store.close_jev_pair_session(&id)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({"id":id,"status":"closed"}))?
            );
        }
    }
    Ok(())
}

fn require_artifact_approval(approve: bool) -> Result<()> {
    anyhow::ensure!(
        approve,
        "Loading native Praxis/Noesis artifacts requires --approve"
    );
    Ok(())
}

fn open_session_store(home: Option<PathBuf>) -> Result<(Config, Arc<Store>)> {
    let cfg = Config::load(home, None)?;
    cfg.prepare()?;
    let store = Arc::new(Store::open_with_limit(&cfg.db(), cfg.max_database_bytes)?);
    store::bootstrap(&store)?;
    Ok((cfg, store))
}

fn load_artifact(path: &Path, role: CognitiveRole) -> Result<LoadedJevArtifact> {
    let manifest = security::read_regular_bytes(path, 16 * 1024)?;
    let checkpoint = security::read_regular_bytes(
        &path.with_extension("bpk"),
        cogfabric::jev_model::MAX_ARTIFACT_BYTES,
    )?;
    LoadedJevArtifact::load_bytes(
        &manifest,
        &checkpoint,
        role,
        cogfabric::jev_model::cpu_device(),
    )
}

fn read_vector(path: &Path, expected_width: usize) -> Result<Vec<f32>> {
    let vector = read_float_values(path, expected_width)?;
    if vector.len() != expected_width {
        bail!("Observation vector has invalid width")
    }
    Ok(vector)
}

fn read_float_values(path: &Path, maximum_width: usize) -> Result<Vec<f32>> {
    let bytes = security::read_regular_bytes(path, 64 * 1024)?;
    let vector: Vec<f32> = serde_json::from_slice(&bytes)?;
    if vector.is_empty()
        || vector.len() > maximum_width
        || vector
            .iter()
            .any(|value| !value.is_finite() || value.abs() > 32.0)
    {
        bail!("Observation vector has invalid width or values")
    }
    Ok(vector)
}

fn read_json_array<T: serde::de::DeserializeOwned>(path: &Path, maximum_bytes: usize) -> Result<T> {
    let bytes = security::read_regular_bytes(path, maximum_bytes)?;
    Ok(serde_json::from_slice(&bytes)?)
}

fn write_new_private_file(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)
        .with_context(|| format!("create new cognitive state snapshot {}", path.display()))?;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(())
}
