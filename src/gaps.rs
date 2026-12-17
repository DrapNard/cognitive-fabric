//! Bounded observation of recorded capability gaps; never grants capabilities.
use crate::{
    security,
    store::{sha256, Store},
};
use anyhow::{bail, ensure, Result};
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::BTreeSet;

#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub struct InactiveNativeCandidateOption {
    pub candidate_id: String,
    pub capability: String,
    pub role: String,
    pub version: u32,
    pub job_id: String,
    pub artifact_sha256: String,
    pub architecture_id: String,
    pub architecture_revision: String,
    pub task_schema_id: Option<String>,
    pub state: &'static str,
    pub verified: bool,
    pub requires_operator_load: bool,
}

fn inactive_native_candidate_options(
    candidates: impl IntoIterator<Item = crate::store::native_candidates::NativeModelCandidate>,
    capability: &str,
) -> Vec<InactiveNativeCandidateOption> {
    candidates
        .into_iter()
        .filter(|candidate| candidate.capability == capability && candidate.state == "inactive")
        .map(|candidate| InactiveNativeCandidateOption {
            task_schema_id: match candidate.capability.as_str() {
                "maze.solve" => Some(
                    cogfabric_jev_model::modular_noesis::MODULAR_NOESIS_MAZE4X4_SOLVER_SCHEMA_ID
                        .to_owned(),
                ),
                "path.solve" => {
                    Some(cogfabric_jev_model::graph_path_schema::GRAPH_PATH_SCHEMA_ID.to_owned())
                }
                "path.critic" => Some(
                    cogfabric_jev_model::graph_path_schema::GRAPH_PATH_CRITIC_SCHEMA_ID.to_owned(),
                ),
                "path.explore" => Some(
                    cogfabric_jev_model::graph_path_schema::GRAPH_PATH_EXPLORER_SCHEMA_ID
                        .to_owned(),
                ),
                "path.assess" => Some(
                    cogfabric_jev_model::graph_path_schema::GRAPH_PATH_VERIFIER_SCHEMA_ID
                        .to_owned(),
                ),
                "waypoint.plan" => Some(
                    cogfabric_jev_model::waypoint6x6_schema::WAYPOINT6X6_PLANNER_SCHEMA_ID
                        .to_owned(),
                ),
                "waypoint.reflect" => Some(
                    cogfabric_jev_model::waypoint6x6_schema::WAYPOINT6X6_REFLECTOR_SCHEMA_ID
                        .to_owned(),
                ),
                "praxis.orchestration" => {
                    Some(cogfabric_jev_model::praxis_schema::OBSERVATION_SCHEMA_ID.to_owned())
                }
                "maze.executor.dispatch.v1" => {
                    Some(cogfabric_jev_model::praxis_task_schema::OBSERVATION_SCHEMA_ID.to_owned())
                }
                "path.executor.dispatch.v1" => Some(
                    cogfabric_jev_model::praxis_graph_dispatch_schema::OBSERVATION_SCHEMA_ID
                        .to_owned(),
                ),
                _ => None,
            },
            candidate_id: candidate.id,
            capability: candidate.capability,
            role: candidate.role,
            version: candidate.version,
            job_id: candidate.job_id,
            artifact_sha256: candidate.artifact_sha256,
            architecture_id: candidate.architecture_id,
            architecture_revision: candidate.architecture_revision,
            state: "inactive",
            verified: false,
            requires_operator_load: true,
        })
        .collect()
}

#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub struct InactiveNoesisPairCandidateOption {
    pub candidate_id: String,
    pub capability: String,
    pub version: u32,
    pub job_id: String,
    pub artifact_sha256: String,
    pub pair_run_sha256: String,
    pub pair_contract_sha256: String,
    pub state: &'static str,
    pub verified: bool,
    pub requires_operator_load: bool,
}

fn inactive_noesis_pair_candidate_options(
    candidates: impl IntoIterator<Item = crate::store::noesis_pair_candidates::NoesisPairCandidate>,
    capability: &str,
) -> Vec<InactiveNoesisPairCandidateOption> {
    if capability != crate::store::noesis_pair_candidates::NOESIS_PAIR_CAPABILITY {
        return Vec::new();
    }
    candidates
        .into_iter()
        .filter(|candidate| candidate.state == "inactive")
        .map(|candidate| InactiveNoesisPairCandidateOption {
            candidate_id: candidate.id,
            capability: crate::store::noesis_pair_candidates::NOESIS_PAIR_CAPABILITY.into(),
            version: candidate.version,
            job_id: candidate.job_id,
            artifact_sha256: candidate.artifact_sha256,
            pair_run_sha256: candidate.pair_run_sha256,
            pair_contract_sha256: candidate.pair_contract_sha256,
            state: "inactive",
            verified: false,
            requires_operator_load: true,
        })
        .collect()
}

#[derive(Serialize)]
pub struct Preparation {
    pub task_id: String,
    pub capability: String,
    pub gap_event_id: i64,
    pub gap_checksum: String,
    pub available_now: bool,
    pub inactive_native_candidates: Vec<InactiveNativeCandidateOption>,
    pub inactive_noesis_pair_candidates: Vec<InactiveNoesisPairCandidateOption>,
    pub next_steps: Vec<&'static str>,
    pub candidate_created: bool,
    pub permissions_granted: bool,
}

/// A recent, exact capability-gap event suitable for a configured Evolution
/// acquisition catalog. These records are observations only; callers still
/// revalidate the pin with [`prepare_for_evolution`] before queueing work.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CapabilityGapPin {
    pub task_id: String,
    pub capability: String,
    pub gap_event_id: i64,
    pub gap_checksum: String,
}

/// Enumerate a bounded newest-first set of distinct task/capability gaps for a
/// background worker. This deliberately does not infer a source, grant a
/// capability, or enqueue an acquisition by itself.
pub fn recent_capability_gap_pins(store: &Store, limit: usize) -> Result<Vec<CapabilityGapPin>> {
    ensure!((1..=256).contains(&limit), "Gap scan limit must be 1..=256");
    let rows = {
        let db = store.lock()?;
        let mut statement = db.prepare(
            "SELECT e.id,e.task_id,CASE WHEN length(CAST(e.payload AS BLOB))<=16000 THEN e.payload END FROM events e JOIN tasks t ON t.id=e.task_id WHERE e.kind='capability_gap' AND e.source='praxis' ORDER BY e.id DESC LIMIT ?1",
        )?;
        let rows = statement
            .query_map([limit as i64], |row| {
                Ok((
                    row.get::<_, i64>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, Option<String>>(2)?,
                ))
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        rows
    };
    let mut seen = BTreeSet::new();
    let mut pins = Vec::new();
    for (event_id, task_id, raw) in rows {
        let Some(raw) = raw else {
            continue;
        };
        let payload = crate::strict_json::value(raw.as_bytes(), 16_000)?;
        let missing = payload
            .get("missing")
            .and_then(Value::as_array)
            .ok_or_else(|| anyhow::anyhow!("Invalid capability gap event"))?;
        ensure!(
            (1..=16).contains(&missing.len()),
            "Invalid capability gap count"
        );
        let mut unique = BTreeSet::new();
        for value in missing {
            let capability = value
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("Invalid capability gap identity"))?;
            ensure!(
                crate::registry::identifier(capability) && unique.insert(capability),
                "Invalid or duplicate capability gap identity"
            );
        }
        for capability in unique {
            if seen.insert((task_id.clone(), capability.to_owned())) {
                pins.push(CapabilityGapPin {
                    task_id: task_id.clone(),
                    capability: capability.to_owned(),
                    gap_event_id: event_id,
                    gap_checksum: sha256(raw.as_bytes()),
                });
            }
        }
    }
    Ok(pins)
}

#[derive(Serialize)]
pub struct NativeCandidateGapSelection {
    pub task_id: String,
    pub capability: String,
    pub gap_event_id: i64,
    pub gap_checksum: String,
    pub selection: crate::store::native_candidates::NativeModelSelection,
    pub verified: bool,
    pub permissions_granted: bool,
    pub requires_operator_load: bool,
}

fn inspect<T>(
    store: &Store,
    deadline: std::time::Instant,
    operation: impl FnOnce(&mut rusqlite::Connection) -> Result<T>,
) -> Result<T> {
    let mut db = store.lock()?;
    if std::time::Instant::now() >= deadline {
        bail!("Capability-gap inspection deadline exhausted")
    }
    db.progress_handler(1000, Some(move || std::time::Instant::now() >= deadline));
    let result = operation(&mut db);
    db.progress_handler(0, None::<fn() -> bool>);
    if result.is_ok() && std::time::Instant::now() >= deadline {
        bail!("Capability-gap inspection deadline exhausted")
    }
    result
}

pub fn prepare(store: &Store, task: &str, capability: &str) -> Result<Preparation> {
    prepare_before(
        store,
        task,
        capability,
        std::time::Instant::now() + std::time::Duration::from_secs(5),
    )
}

pub(crate) fn prepare_before(
    store: &Store,
    task: &str,
    capability: &str,
    deadline: std::time::Instant,
) -> Result<Preparation> {
    security::authorize("human-cli", "candidate.prepare")?;
    prepare_before_validated(store, task, capability, deadline)
}

/// Internal Evolution Engine inspection for a source acquisition request that
/// is already bound to an operator-reviewed, hash-pinned catalog. This grants
/// no general candidate preparation authority and returns the same exact gap
/// snapshot as the human inspection path.
pub fn prepare_for_evolution(store: &Store, task: &str, capability: &str) -> Result<Preparation> {
    prepare_before_validated(
        store,
        task,
        capability,
        std::time::Instant::now() + std::time::Duration::from_secs(5),
    )
}

fn prepare_before_validated(
    store: &Store,
    task: &str,
    capability: &str,
    deadline: std::time::Instant,
) -> Result<Preparation> {
    uuid::Uuid::parse_str(task)?;
    if !crate::registry::identifier(capability) {
        bail!("Invalid capability identity")
    }
    let inactive_native_candidates =
        inactive_native_candidate_options(store.native_model_candidates()?, capability);
    let inactive_noesis_pair_candidates =
        inactive_noesis_pair_candidate_options(store.noesis_pair_candidates()?, capability);
    inspect(store, deadline, |connection| {
        let db = connection.transaction()?;
        let mut statement = db.prepare("SELECT id,substr(payload,1,16001) FROM events WHERE task_id=?1 AND EXISTS(SELECT 1 FROM tasks WHERE id=?1) AND kind='capability_gap' AND source='praxis' ORDER BY id DESC LIMIT 65")?;
        let rows = statement
            .query_map([task], |row| {
                Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?))
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        drop(statement);
        if rows.len() > 64 {
            bail!("Capability gap history exceeds inspection limit")
        }
        let mut selected = None;
        for (id, raw) in rows {
            if raw.len() > 16_000 {
                bail!("Capability gap event exceeds inspection limit")
            }
            let payload = crate::strict_json::value(raw.as_bytes(), 16_000)?;
            let missing = payload["missing"]
                .as_array()
                .ok_or_else(|| anyhow::anyhow!("Invalid gap event"))?;
            if missing.is_empty() || missing.len() > 16 {
                bail!("Invalid gap capability count")
            }
            let mut unique = BTreeSet::new();
            for entry in missing {
                let entry = entry
                    .as_str()
                    .ok_or_else(|| anyhow::anyhow!("Invalid gap identity"))?;
                if !crate::registry::identifier(entry) || !unique.insert(entry) {
                    bail!("Invalid or duplicate gap identity")
                }
            }
            if selected.is_none() && unique.contains(capability) {
                selected = Some((id, sha256(raw.as_bytes())));
            }
        }
        let (id, checksum) = selected
            .ok_or_else(|| anyhow::anyhow!("No recorded gap for this task and capability"))?;
        let available = crate::registry::provider(
            &Store::skills_from(&db)?,
            &crate::registry::snapshot_from(&db)?,
            capability,
        )
        .is_some();
        db.commit()?;
        Ok(Preparation {task_id:task.into(), capability:capability.into(), gap_event_id:id, gap_checksum:checksum, inactive_native_candidates, inactive_noesis_pair_candidates,
        available_now:available, next_steps:vec!["Reuse an available reviewed skill before preparing new artifacts", "Review and register reference capability metadata if absent", "Select a reviewed source catalog and approve licensed source documents before preparing a quarantined RAG candidate", "Supply independent held-out retrieval cases and evaluate integrity, quality and historical regressions", "Review results before explicit human promotion"], candidate_created:false, permissions_granted:false})
    })
}

#[derive(Serialize)]
pub struct NoesisPairCandidateGapSelection {
    pub task_id: String,
    pub capability: String,
    pub gap_event_id: i64,
    pub gap_checksum: String,
    pub selection: crate::store::noesis_pair_candidates::NoesisPairCandidateSelection,
    pub verified: bool,
    pub permissions_granted: bool,
    pub requires_operator_load: bool,
}

/// Select one exact inactive Solver/Critic pair offered for a recorded gap.
/// The selection pins startup data but neither activates the pair nor grants tools.
pub fn select_noesis_pair_candidate_from_gap(
    store: &Store,
    task: &str,
    candidate_id: &str,
    expected_current_revision: u32,
    approve: bool,
    artifact_root: &std::path::Path,
) -> Result<NoesisPairCandidateGapSelection> {
    security::authorize("human-cli", "model.select")?;
    if !approve {
        bail!("Selecting a Noesis pair from a capability gap requires --approve")
    }
    let capability = crate::store::noesis_pair_candidates::NOESIS_PAIR_CAPABILITY;
    let preparation = prepare(store, task, capability)?;
    let option = preparation
        .inactive_noesis_pair_candidates
        .iter()
        .find(|option| option.candidate_id == candidate_id)
        .ok_or_else(|| {
            anyhow::anyhow!("Pair candidate is not an exact inactive option for this gap")
        })?;
    if option.capability != capability || option.verified {
        bail!("Pair candidate does not match the supported Solver/Critic gap dispatch contract")
    }
    let selection = store.select_noesis_pair_candidate_from_gap(
        &option.candidate_id,
        option.version,
        &option.artifact_sha256,
        expected_current_revision,
        approve,
        artifact_root,
        &preparation.task_id,
        preparation.gap_event_id,
        &preparation.gap_checksum,
    )?;
    Ok(NoesisPairCandidateGapSelection {
        task_id: task.into(),
        capability: capability.into(),
        gap_event_id: preparation.gap_event_id,
        gap_checksum: preparation.gap_checksum,
        selection,
        verified: false,
        permissions_granted: false,
        requires_operator_load: true,
    })
}

fn native_gap_profile(
    capability: &str,
) -> Option<(&'static str, &'static str, &'static str, &'static str)> {
    let noesis_architecture = cogfabric_jev_model::modular_noesis::MODULAR_NOESIS_ARCHITECTURE_ID;
    let praxis_architecture = crate::store::training_jobs::PRAXIS_ORCHESTRATION_ARCHITECTURE_ID;
    match capability {
        "maze.solve" => Some((
            "solver",
            cogfabric_jev_model::modular_noesis::MODULAR_NOESIS_MAZE4X4_SOLVER_SCHEMA_ID,
            noesis_architecture,
            "2",
        )),
        "path.solve" => Some((
            "solver",
            cogfabric_jev_model::graph_path_schema::GRAPH_PATH_SCHEMA_ID,
            noesis_architecture,
            "2",
        )),
        "path.explore" => Some((
            "explorer",
            cogfabric_jev_model::graph_path_schema::GRAPH_PATH_EXPLORER_SCHEMA_ID,
            noesis_architecture,
            "2",
        )),
        "path.assess" => Some((
            "verifier",
            cogfabric_jev_model::graph_path_schema::GRAPH_PATH_VERIFIER_SCHEMA_ID,
            noesis_architecture,
            "2",
        )),
        "path.critic" => Some((
            "critic",
            cogfabric_jev_model::graph_path_schema::GRAPH_PATH_CRITIC_SCHEMA_ID,
            noesis_architecture,
            "2",
        )),
        "waypoint.plan" => Some((
            "planner",
            cogfabric_jev_model::waypoint6x6_schema::WAYPOINT6X6_PLANNER_SCHEMA_ID,
            noesis_architecture,
            "2",
        )),
        "waypoint.reflect" => Some((
            "reflector",
            cogfabric_jev_model::waypoint6x6_schema::WAYPOINT6X6_REFLECTOR_SCHEMA_ID,
            noesis_architecture,
            "2",
        )),
        "praxis.orchestration" => Some((
            "praxis",
            cogfabric_jev_model::praxis_schema::OBSERVATION_SCHEMA_ID,
            praxis_architecture,
            "2",
        )),
        "maze.executor.dispatch.v1" => Some((
            "praxis",
            cogfabric_jev_model::praxis_task_schema::OBSERVATION_SCHEMA_ID,
            praxis_architecture,
            "2",
        )),
        "path.executor.dispatch.v1" => Some((
            "praxis",
            cogfabric_jev_model::praxis_graph_dispatch_schema::OBSERVATION_SCHEMA_ID,
            praxis_architecture,
            "2",
        )),
        _ => None,
    }
}

/// Select one exact inactive native candidate offered for a recorded task gap.
/// Selection remains an operator pin; this does not load a model or grant tools.
pub fn select_native_candidate_from_gap(
    store: &Store,
    task: &str,
    capability: &str,
    candidate_id: &str,
    expected_current_revision: u32,
    approve: bool,
    artifact_root: &std::path::Path,
) -> Result<NativeCandidateGapSelection> {
    security::authorize("human-cli", "model.select")?;
    if !approve {
        bail!("Selecting a native candidate from a capability gap requires --approve")
    }
    let (expected_role, expected_schema, expected_architecture, expected_architecture_revision) =
        native_gap_profile(capability).ok_or_else(|| {
            anyhow::anyhow!("No native gap-selection route supports this capability")
        })?;
    let preparation = prepare(store, task, capability)?;
    let option = preparation
        .inactive_native_candidates
        .iter()
        .find(|option| option.candidate_id == candidate_id)
        .ok_or_else(|| anyhow::anyhow!("Candidate is not an exact inactive option for this gap"))?;
    if option.role != expected_role
        || option.capability != capability
        || option.task_schema_id.as_deref() != Some(expected_schema)
        || option.architecture_id != expected_architecture
        || option.architecture_revision != expected_architecture_revision
        || option.verified
    {
        bail!("Gap candidate does not match the supported native task contract")
    }
    let selection = store.select_native_candidate_from_gap(
        &option.candidate_id,
        &option.capability,
        &option.role,
        option.version,
        &option.artifact_sha256,
        expected_current_revision,
        approve,
        artifact_root,
        &preparation.task_id,
        preparation.gap_event_id,
        &preparation.gap_checksum,
    )?;
    Ok(NativeCandidateGapSelection {
        task_id: task.into(),
        capability: capability.into(),
        gap_event_id: preparation.gap_event_id,
        gap_checksum: preparation.gap_checksum,
        selection,
        verified: false,
        permissions_granted: false,
        requires_operator_load: true,
    })
}

pub fn recorded(store: &Store, task: &str) -> Result<Value> {
    security::authorize("human-cli", "candidate.prepare")?;
    uuid::Uuid::parse_str(task)?;
    inspect(
        store,
        std::time::Instant::now() + std::time::Duration::from_secs(5),
        |db| {
            let mut statement = db.prepare("SELECT id,substr(payload,1,16001) FROM events WHERE task_id=?1 AND EXISTS(SELECT 1 FROM tasks WHERE id=?1) AND kind='capability_gap' AND source='praxis' ORDER BY id LIMIT 65")?;
            let rows = statement
                .query_map([task], |row| {
                    Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?))
                })?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            if rows.len() > 64 {
                bail!("Capability gap history exceeds inspection limit")
            }
            let mut result = Vec::new();
            for (id, raw) in rows {
                if raw.len() > 16_000 {
                    bail!("Capability gap event exceeds inspection limit")
                }
                let payload = crate::strict_json::value(raw.as_bytes(), 16_000)?;
                result.push(
                json!({"event_id":id,"checksum":sha256(raw.as_bytes()),"recorded_advice":payload}),
            );
            }
            Ok(json!({"task_id":task,"gaps":result,"trusted_permissions":false}))
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn background_gap_scan_returns_latest_exact_task_capability_pins() {
        let store = Store::in_memory().unwrap();
        let task = store
            .create_task("Find a missing compiler skill", "standard")
            .unwrap();
        store
            .event(
                &task,
                "capability_gap",
                "praxis",
                json!({"missing":["developer.agent","rust.compiler"]}),
            )
            .unwrap();
        store
            .event(
                &task,
                "capability_gap",
                "praxis",
                json!({"missing":["developer.agent"]}),
            )
            .unwrap();

        let pins = recent_capability_gap_pins(&store, 16).unwrap();
        let developer = pins
            .iter()
            .find(|pin| pin.task_id == task && pin.capability == "developer.agent")
            .unwrap();
        assert_eq!(pins.len(), 2);
        assert_eq!(
            developer.gap_event_id,
            pins.iter().map(|pin| pin.gap_event_id).max().unwrap()
        );
        assert!(pins.iter().all(|pin| pin.gap_checksum.len() == 64));
        assert!(recent_capability_gap_pins(&store, 0).is_err());
    }

    fn native_candidate(
        id: &str,
        capability: &str,
        state: &str,
    ) -> crate::store::native_candidates::NativeModelCandidate {
        crate::store::native_candidates::NativeModelCandidate {
            id: id.into(),
            capability: capability.into(),
            role: "solver".into(),
            version: 2,
            job_id: "00000000-0000-4000-8000-000000000001".into(),
            spec_sha256: "a".repeat(64),
            trainer_sha256: "b".repeat(64),
            architecture_id: "jev.arche.modular_noesis/v2".into(),
            architecture_revision: "2".into(),
            artifact_sha256: "c".repeat(64),
            artifact_bytes: 4096,
            evaluation_sha256: "d".repeat(64),
            state: state.into(),
            created: 1.0,
        }
    }

    #[test]
    fn only_exact_capability_inactive_native_candidates_are_operator_load_options() {
        let options = inactive_native_candidate_options(
            [
                native_candidate("matching", "rust.async.s1", "inactive"),
                native_candidate("other-capability", "rust.s1", "inactive"),
                native_candidate("active", "rust.async.s1", "active"),
            ],
            "rust.async.s1",
        );
        assert_eq!(options.len(), 1);
        assert_eq!(options[0].candidate_id, "matching");
        assert_eq!(options[0].role, "solver");
        assert_eq!(options[0].version, 2);
        assert_eq!(options[0].artifact_sha256, "c".repeat(64));
        assert_eq!(options[0].state, "inactive");
        assert!(!options[0].verified);
        assert!(options[0].requires_operator_load);

        let mut graph = native_candidate("graph-solver", "path.solve", "inactive");
        graph.role = "solver".into();
        let graph_options = inactive_native_candidate_options([graph], "path.solve");
        assert_eq!(graph_options.len(), 1);
        assert_eq!(
            graph_options[0].task_schema_id.as_deref(),
            Some(cogfabric_jev_model::graph_path_schema::GRAPH_PATH_SCHEMA_ID)
        );

        let mut graph_critic = native_candidate("graph-critic", "path.critic", "inactive");
        graph_critic.role = "critic".into();
        let critic_options = inactive_native_candidate_options([graph_critic], "path.critic");
        assert_eq!(critic_options.len(), 1);
        assert_eq!(critic_options[0].role, "critic");
        assert_eq!(
            critic_options[0].task_schema_id.as_deref(),
            Some(cogfabric_jev_model::graph_path_schema::GRAPH_PATH_CRITIC_SCHEMA_ID)
        );
        assert!(!critic_options[0].verified);
        assert!(critic_options[0].requires_operator_load);

        let mut graph_explorer = native_candidate("graph-explorer", "path.explore", "inactive");
        graph_explorer.role = "explorer".into();
        let explorer_options = inactive_native_candidate_options([graph_explorer], "path.explore");
        assert_eq!(explorer_options[0].role, "explorer");
        assert_eq!(
            explorer_options[0].task_schema_id.as_deref(),
            Some(cogfabric_jev_model::graph_path_schema::GRAPH_PATH_EXPLORER_SCHEMA_ID)
        );

        let mut graph_verifier = native_candidate("graph-verifier", "path.assess", "inactive");
        graph_verifier.role = "verifier".into();
        let verifier_options = inactive_native_candidate_options([graph_verifier], "path.assess");
        assert_eq!(verifier_options.len(), 1);
        assert_eq!(verifier_options[0].role, "verifier");
        assert_eq!(
            verifier_options[0].task_schema_id.as_deref(),
            Some(cogfabric_jev_model::graph_path_schema::GRAPH_PATH_VERIFIER_SCHEMA_ID)
        );

        let mut waypoint_planner =
            native_candidate("waypoint-planner", "waypoint.plan", "inactive");
        waypoint_planner.role = "planner".into();
        let planner_options =
            inactive_native_candidate_options([waypoint_planner], "waypoint.plan");
        assert_eq!(planner_options[0].role, "planner");
        assert_eq!(
            planner_options[0].task_schema_id.as_deref(),
            Some(cogfabric_jev_model::waypoint6x6_schema::WAYPOINT6X6_PLANNER_SCHEMA_ID)
        );

        let mut waypoint_reflector =
            native_candidate("waypoint-reflector", "waypoint.reflect", "inactive");
        waypoint_reflector.role = "reflector".into();
        let reflector_options =
            inactive_native_candidate_options([waypoint_reflector], "waypoint.reflect");
        assert_eq!(reflector_options[0].role, "reflector");
        assert_eq!(
            reflector_options[0].task_schema_id.as_deref(),
            Some(cogfabric_jev_model::waypoint6x6_schema::WAYPOINT6X6_REFLECTOR_SCHEMA_ID)
        );

        let mut praxis_orchestration =
            native_candidate("praxis-orchestration", "praxis.orchestration", "inactive");
        praxis_orchestration.role = "praxis".into();
        praxis_orchestration.architecture_id =
            crate::store::training_jobs::PRAXIS_ORCHESTRATION_ARCHITECTURE_ID.into();
        let orchestration_options =
            inactive_native_candidate_options([praxis_orchestration], "praxis.orchestration");
        assert_eq!(orchestration_options.len(), 1);
        assert_eq!(orchestration_options[0].role, "praxis");
        assert_eq!(
            orchestration_options[0].task_schema_id.as_deref(),
            Some(cogfabric_jev_model::praxis_schema::OBSERVATION_SCHEMA_ID)
        );

        let mut maze_dispatch = native_candidate(
            "maze-praxis-dispatch",
            "maze.executor.dispatch.v1",
            "inactive",
        );
        maze_dispatch.role = "praxis".into();
        maze_dispatch.architecture_id =
            crate::store::training_jobs::PRAXIS_ORCHESTRATION_ARCHITECTURE_ID.into();
        let maze_dispatch_options =
            inactive_native_candidate_options([maze_dispatch], "maze.executor.dispatch.v1");
        assert_eq!(maze_dispatch_options.len(), 1);
        assert_eq!(maze_dispatch_options[0].role, "praxis");
        assert_eq!(
            maze_dispatch_options[0].architecture_id,
            crate::store::training_jobs::PRAXIS_ORCHESTRATION_ARCHITECTURE_ID
        );
        assert_eq!(maze_dispatch_options[0].architecture_revision, "2");
        assert_eq!(
            maze_dispatch_options[0].task_schema_id.as_deref(),
            Some(cogfabric_jev_model::praxis_task_schema::OBSERVATION_SCHEMA_ID)
        );

        let mut graph_dispatch = native_candidate(
            "graph-praxis-dispatch",
            "path.executor.dispatch.v1",
            "inactive",
        );
        graph_dispatch.role = "praxis".into();
        graph_dispatch.architecture_id =
            crate::store::training_jobs::PRAXIS_ORCHESTRATION_ARCHITECTURE_ID.into();
        let graph_dispatch_options =
            inactive_native_candidate_options([graph_dispatch], "path.executor.dispatch.v1");
        assert_eq!(graph_dispatch_options.len(), 1);
        assert_eq!(graph_dispatch_options[0].role, "praxis");
        assert_eq!(
            graph_dispatch_options[0].architecture_id,
            crate::store::training_jobs::PRAXIS_ORCHESTRATION_ARCHITECTURE_ID
        );
        assert_eq!(graph_dispatch_options[0].architecture_revision, "2");
        assert_eq!(
            graph_dispatch_options[0].task_schema_id.as_deref(),
            Some(cogfabric_jev_model::praxis_graph_dispatch_schema::OBSERVATION_SCHEMA_ID)
        );

        assert_eq!(
            native_gap_profile("path.explore"),
            Some((
                "explorer",
                cogfabric_jev_model::graph_path_schema::GRAPH_PATH_EXPLORER_SCHEMA_ID,
                cogfabric_jev_model::modular_noesis::MODULAR_NOESIS_ARCHITECTURE_ID,
                "2"
            ))
        );
        assert_eq!(
            native_gap_profile("path.assess"),
            Some((
                "verifier",
                cogfabric_jev_model::graph_path_schema::GRAPH_PATH_VERIFIER_SCHEMA_ID,
                cogfabric_jev_model::modular_noesis::MODULAR_NOESIS_ARCHITECTURE_ID,
                "2"
            ))
        );
        assert_eq!(
            native_gap_profile("waypoint.plan"),
            Some((
                "planner",
                cogfabric_jev_model::waypoint6x6_schema::WAYPOINT6X6_PLANNER_SCHEMA_ID,
                cogfabric_jev_model::modular_noesis::MODULAR_NOESIS_ARCHITECTURE_ID,
                "2"
            ))
        );
        assert_eq!(
            native_gap_profile("waypoint.reflect"),
            Some((
                "reflector",
                cogfabric_jev_model::waypoint6x6_schema::WAYPOINT6X6_REFLECTOR_SCHEMA_ID,
                cogfabric_jev_model::modular_noesis::MODULAR_NOESIS_ARCHITECTURE_ID,
                "2"
            ))
        );
        assert_eq!(
            native_gap_profile("maze.executor.dispatch.v1"),
            Some((
                "praxis",
                cogfabric_jev_model::praxis_task_schema::OBSERVATION_SCHEMA_ID,
                crate::store::training_jobs::PRAXIS_ORCHESTRATION_ARCHITECTURE_ID,
                "2"
            ))
        );
        assert_eq!(
            native_gap_profile("path.executor.dispatch.v1"),
            Some((
                "praxis",
                cogfabric_jev_model::praxis_graph_dispatch_schema::OBSERVATION_SCHEMA_ID,
                crate::store::training_jobs::PRAXIS_ORCHESTRATION_ARCHITECTURE_ID,
                "2"
            ))
        );
        assert_eq!(
            native_gap_profile("praxis.orchestration"),
            Some((
                "praxis",
                cogfabric_jev_model::praxis_schema::OBSERVATION_SCHEMA_ID,
                crate::store::training_jobs::PRAXIS_ORCHESTRATION_ARCHITECTURE_ID,
                "2"
            ))
        );
    }

    #[test]
    fn gap_dispatch_requires_explicit_approval_and_exact_candidate_option() {
        let store = Store::in_memory().unwrap();
        let task = store
            .create_task("Recorded maze Solver gap", "standard")
            .unwrap();
        store
            .event(
                &task,
                "capability_gap",
                "praxis",
                json!({"missing":["maze.solve"]}),
            )
            .unwrap();
        let candidate_id = uuid::Uuid::new_v4().to_string();
        assert!(select_native_candidate_from_gap(
            &store,
            &task,
            "maze.solve",
            &candidate_id,
            0,
            false,
            std::path::Path::new("/unused")
        )
        .is_err());
        assert!(select_native_candidate_from_gap(
            &store,
            &task,
            "noesis.solver.navigation",
            &candidate_id,
            0,
            true,
            std::path::Path::new("/unused")
        )
        .is_err());
        assert!(select_native_candidate_from_gap(
            &store,
            &task,
            "maze.solve",
            "00000000-0000-4000-8000-000000000000",
            0,
            true,
            std::path::Path::new("/unused")
        )
        .is_err());
        assert!(store
            .native_candidate_selection_current("maze.solve", "solver")
            .unwrap()
            .is_none());
        assert!(!store.task(&task).unwrap()["events"]
            .as_array()
            .unwrap()
            .iter()
            .any(|event| event["kind"] == "native_candidate_selected_from_gap"));
    }

    #[test]
    fn duplicate_gap_keys_are_refused_and_inspection_hooks_are_cleared() {
        let store = Store::in_memory().unwrap();
        let task = store.create_task("Strict recorded gap", "fast").unwrap();
        store
            .event(
                &task,
                "capability_gap",
                "praxis",
                json!({"missing":["rust.s1"]}),
            )
            .unwrap();
        store
            .lock()
            .unwrap()
            .execute(
                "UPDATE events SET payload=?1 WHERE task_id=?2",
                [
                    "{\"missing\":[\"rust.s1\"],\"missing\":[\"sql.s1\"]}",
                    &task,
                ],
            )
            .unwrap();
        assert!(prepare(&store, &task, "rust.s1").is_err());
        assert!(recorded(&store, &task).is_err());
        let mut invoked = false;
        let expired: Result<()> = inspect(&store, std::time::Instant::now(), |_| {
            invoked = true;
            Ok(())
        });
        assert!(expired.is_err());
        assert!(!invoked);
        let interrupted: Result<u64> = inspect(
            &store,
            std::time::Instant::now() + std::time::Duration::from_millis(10),
            |db| {
                Ok(db.query_row("WITH RECURSIVE x(n) AS (VALUES(1) UNION ALL SELECT n+1 FROM x WHERE n<1000000000) SELECT sum(n) FROM x",[],|row|row.get(0))?)
            },
        );
        assert!(interrupted.is_err());
        let total:u64=store.lock().unwrap().query_row("WITH RECURSIVE x(n) AS (VALUES(1) UNION ALL SELECT n+1 FROM x WHERE n<10000) SELECT sum(n) FROM x",[],|row|row.get(0)).unwrap();
        assert_eq!(total, 50005000);
    }

    #[test]
    fn preparation_requires_recorded_gap_and_never_creates_candidates() {
        let store = Store::in_memory().unwrap();
        let task = store
            .create_task("Explain a missing capability", "standard")
            .unwrap();
        store
            .event(
                &task,
                "capability_gap",
                "praxis",
                json!({"missing":["rust.async.s1"],"action":"untrusted advice"}),
            )
            .unwrap();
        let prepared = prepare(&store, &task, "rust.async.s1").unwrap();
        assert!(!prepared.available_now);
        assert!(!prepared.permissions_granted);
        assert!(!prepared.candidate_created);
        assert_eq!(prepared.gap_checksum.len(), 64);
        assert!(store.candidates().unwrap().is_empty());
        assert!(prepare(&store, &task, "shell.execute").is_err());
        {
            let db = store.lock().unwrap();
            db.pragma_update(None, "foreign_keys", "OFF").unwrap();
            db.execute(
                "INSERT INTO native_model_candidates(id,capability,role,version,job_id,spec_sha256,trainer_sha256,architecture_id,architecture_revision,artifact_kind,artifact_sha256,artifact_bytes,evaluation_sha256,state,created) VALUES(?1,?2,'solver',1,?3,?4,?5,'jev.arche.modular_noesis/v2','2','artifact',?6,1024,?7,'inactive',1.0)",
                rusqlite::params![
                    "00000000-0000-4000-8000-000000000002",
                    "rust.async.s1",
                    "00000000-0000-4000-8000-000000000003",
                    "a".repeat(64),
                    "b".repeat(64),
                    "c".repeat(64),
                    "d".repeat(64),
                ],
            )
            .unwrap();
            db.pragma_update(None, "foreign_keys", "ON").unwrap();
        }
        let before = store.native_model_candidates().unwrap();
        assert_eq!(before.len(), 1);
        let prepared = prepare(&store, &task, "rust.async.s1").unwrap();
        assert!(!prepared.available_now);
        assert_eq!(prepared.inactive_native_candidates.len(), 1);
        assert_eq!(
            prepared.inactive_native_candidates[0].candidate_id,
            before[0].id
        );
        assert!(prepared.inactive_native_candidates[0].requires_operator_load);
        assert!(!prepared.inactive_native_candidates[0].verified);
        assert_eq!(store.native_model_candidates().unwrap(), before);
        assert!(store.candidates().unwrap().is_empty());
        store
            .ensure_skill("rust.async.s1", "Reviewed reference", &["rust".into()])
            .unwrap();
        assert!(
            prepare(&store, &task, "rust.async.s1")
                .unwrap()
                .available_now
        );
        assert!(security::authorize("noesis", "candidate.prepare").is_err());
        store
            .event(
                &task,
                "capability_gap",
                "praxis",
                json!({"missing":["../../escape"]}),
            )
            .unwrap();
        assert!(prepare(&store, &task, "rust.async.s1").is_err());
    }
}
