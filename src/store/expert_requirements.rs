//! Immutable native-expert requirements bound to exact capability-gap evidence.
use super::{sha256, Store};
use crate::store::training_jobs::{
    TrainingJobConfig, TrainingJobSpec, JOINT_DEVELOPER_ARCHITECTURE_ID,
    JOINT_DEVELOPER_ARCHITECTURE_REVISION, JOINT_DEVELOPER_TRAINER_ID,
    JOINT_DEVELOPER_TRAINER_REVISION, MAX_CUDA_VRAM_BYTES, NOESIS_GRAPH_CRITIC_PARAMETER_COUNT,
    NOESIS_GRAPH_CRITIC_SCHEMA_ID, NOESIS_GRAPH_CRITIC_TRAINER_ID,
    NOESIS_GRAPH_CRITIC_TRAINER_REVISION, NOESIS_GRAPH_EXPLORER_PARAMETER_COUNT,
    NOESIS_GRAPH_EXPLORER_SCHEMA_ID, NOESIS_GRAPH_EXPLORER_TRAINER_ID,
    NOESIS_GRAPH_EXPLORER_TRAINER_REVISION, NOESIS_GRAPH_PATH_PARAMETER_COUNT,
    NOESIS_GRAPH_PATH_SCHEMA_ID, NOESIS_GRAPH_PATH_TRAINER_ID, NOESIS_GRAPH_PATH_TRAINER_REVISION,
    NOESIS_GRAPH_VERIFIER_PARAMETER_COUNT, NOESIS_GRAPH_VERIFIER_SCHEMA_ID,
    NOESIS_GRAPH_VERIFIER_TRAINER_ID, NOESIS_GRAPH_VERIFIER_TRAINER_REVISION,
    NOESIS_PAIR_PARAMETER_COUNT, NOESIS_ROLE_ARCHITECTURE_ID, NOESIS_ROLE_PARAMETER_COUNT,
    NOESIS_ROLE_TRAINER_ID, NOESIS_WAYPOINT_PLANNER_PARAMETER_COUNT,
    NOESIS_WAYPOINT_PLANNER_SCHEMA_ID, NOESIS_WAYPOINT_PLANNER_TRAINER_ID,
    NOESIS_WAYPOINT_PLANNER_TRAINER_REVISION, NOESIS_WAYPOINT_REFLECTOR_PARAMETER_COUNT,
    NOESIS_WAYPOINT_REFLECTOR_SCHEMA_ID, NOESIS_WAYPOINT_REFLECTOR_TRAINER_ID,
    NOESIS_WAYPOINT_REFLECTOR_TRAINER_REVISION, PRAXIS_GRAPH_DISPATCH_PARAMETER_COUNT,
    PRAXIS_GRAPH_DISPATCH_TRAINER_ID, PRAXIS_MAZE_DISPATCH_PARAMETER_COUNT,
    PRAXIS_MAZE_DISPATCH_TRAINER_ID, PRAXIS_MAZE_DISPATCH_TRAINER_REVISION,
    PRAXIS_ORCHESTRATION_ARCHITECTURE_ID, PRAXIS_ORCHESTRATION_PARAMETER_COUNT,
    PRAXIS_ORCHESTRATION_TRAINER_ID, PRAXIS_ORCHESTRATION_TRAINER_REVISION,
};
use anyhow::{bail, ensure, Result};
use rusqlite::{params, OptionalExtension};
use serde::{Deserialize, Serialize};

const MAX_EXPERT_REQUIREMENTS: u32 = 256;
type ExpertRequirementRecord = (String, String, String, u32, String, i64, String, f64);

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ExpertRequirement {
    pub id: String,
    pub capability: String,
    pub version: u32,
    pub gap_task_id: String,
    pub gap_event_id: i64,
    pub gap_checksum: String,
    pub spec: TrainingJobSpec,
    pub requirement_sha256: String,
    pub created: f64,
}

pub(super) fn validate_spec(spec: &TrainingJobSpec) -> Result<()> {
    spec.validate()?;
    ensure!(
        spec.format_version == 2 && spec.max_cuda_vram_bytes <= MAX_CUDA_VRAM_BYTES,
        "Expert requirement is not bound to a supported Arche-based profile"
    );
    match (
        spec.capability.as_str(),
        spec.role.as_str(),
        spec.trainer_config.as_ref(),
    ) {
        (
            "maze.solve",
            "solver",
            Some(TrainingJobConfig::NoesisRoles {
                train_instances,
                validation_instances,
                test_instances,
                learning_rate_micros,
            }),
        ) => {
            let expected_updates = train_instances
                .checked_mul(spec.max_epochs)
                .ok_or_else(|| anyhow::anyhow!("Expert requirement update count overflow"))?;
            ensure!(
                spec.trainer_id == NOESIS_ROLE_TRAINER_ID
                    && crate::store::training_jobs::supports_noesis_single_role_revision(
                        &spec.trainer_revision,
                    )
                    && spec.architecture_id == NOESIS_ROLE_ARCHITECTURE_ID
                    && spec.architecture_revision == "2"
                    && (8..=10_000).contains(train_instances)
                    && (4..=10_000).contains(validation_instances)
                    && (4..=10_000).contains(test_instances)
                    && (1..=20_000).contains(learning_rate_micros)
                    && spec.max_updates == expected_updates
                    && spec.max_trainable_parameters == NOESIS_ROLE_PARAMETER_COUNT
                    && spec.max_cuda_vram_bytes == 0,
                "Maze Solver requirement does not match its reviewed Noesis training profile"
            );
        }
        (
            "waypoint.plan",
            "planner",
            Some(TrainingJobConfig::NoesisWaypointPlan {
                train_mazes,
                validation_mazes,
                test_mazes,
                task_schema_id,
                ..
            }),
        ) => {
            let expected_updates = train_mazes
                .checked_mul(spec.max_epochs)
                .ok_or_else(|| anyhow::anyhow!("Expert requirement update count overflow"))?;
            ensure!(
                spec.trainer_id == NOESIS_WAYPOINT_PLANNER_TRAINER_ID
                    && spec.trainer_revision == NOESIS_WAYPOINT_PLANNER_TRAINER_REVISION
                    && spec.architecture_id == NOESIS_ROLE_ARCHITECTURE_ID
                    && spec.architecture_revision == "2"
                    && task_schema_id == NOESIS_WAYPOINT_PLANNER_SCHEMA_ID
                    && (16..=512).contains(train_mazes)
                    && (8..=512).contains(validation_mazes)
                    && (8..=512).contains(test_mazes)
                    && (1..=1_000).contains(&spec.max_epochs)
                    && spec.max_updates == expected_updates
                    && spec.max_trainable_parameters == NOESIS_WAYPOINT_PLANNER_PARAMETER_COUNT
                    && spec.max_cuda_vram_bytes == 0,
                "Waypoint Planner requirement does not match its reviewed trainer and resource profile"
            );
        }
        (
            "waypoint.reflect",
            "reflector",
            Some(TrainingJobConfig::NoesisWaypointReflect {
                train_mazes,
                validation_mazes,
                test_mazes,
                task_schema_id,
                ..
            }),
        ) => {
            let expected_updates = train_mazes
                .checked_mul(spec.max_epochs)
                .and_then(|updates| updates.checked_mul(4))
                .ok_or_else(|| anyhow::anyhow!("Expert requirement update count overflow"))?;
            ensure!(
                spec.trainer_id == NOESIS_WAYPOINT_REFLECTOR_TRAINER_ID
                    && spec.trainer_revision == NOESIS_WAYPOINT_REFLECTOR_TRAINER_REVISION
                    && spec.architecture_id == NOESIS_ROLE_ARCHITECTURE_ID
                    && spec.architecture_revision == "2"
                    && task_schema_id == NOESIS_WAYPOINT_REFLECTOR_SCHEMA_ID
                    && (16..=512).contains(train_mazes)
                    && (8..=512).contains(validation_mazes)
                    && (8..=512).contains(test_mazes)
                    && (1..=1_000).contains(&spec.max_epochs)
                    && spec.max_updates == expected_updates
                    && spec.max_trainable_parameters == NOESIS_WAYPOINT_REFLECTOR_PARAMETER_COUNT
                    && spec.max_cuda_vram_bytes == 0,
                "Waypoint Reflector requirement does not match the reviewed training profile"
            );
        }
        (
            capability,
            "solver_critic_pair",
            Some(TrainingJobConfig::NoesisSolverCriticPair {
                train_instances,
                validation_instances,
                test_instances,
                ..
            }),
        ) if capability == crate::store::noesis_pair_candidates::NOESIS_PAIR_CAPABILITY => {
            let expected_updates = train_instances
                .checked_mul(spec.max_epochs)
                .and_then(|updates| updates.checked_mul(3))
                .ok_or_else(|| anyhow::anyhow!("Expert requirement update count overflow"))?;
            ensure!(
                spec.trainer_id == NOESIS_ROLE_TRAINER_ID
                    && crate::store::training_jobs::supports_noesis_pair_revision(
                        &spec.trainer_revision,
                    )
                    && spec.architecture_id == NOESIS_ROLE_ARCHITECTURE_ID
                    && spec.architecture_revision == "2"
                    && *train_instances >= 8
                    && *train_instances <= 10_000
                    && (4..=10_000).contains(validation_instances)
                    && (4..=10_000).contains(test_instances)
                    && (1..=1_000).contains(&spec.max_epochs)
                    && expected_updates <= 20_000
                    && spec.max_updates == expected_updates
                    && spec.max_trainable_parameters == NOESIS_PAIR_PARAMETER_COUNT
                    && spec.max_cuda_vram_bytes == 0,
                "Noesis Solver/Critic pair requirement does not match its reviewed trainer and resource profile"
            );
        }
        (
            "path.solve",
            "solver",
            Some(TrainingJobConfig::NoesisGraphPath {
                train_graphs,
                validation_graphs,
                test_graphs,
                task_schema_id,
                ..
            }),
        ) => {
            let expected_updates = train_graphs
                .checked_mul(spec.max_epochs)
                .ok_or_else(|| anyhow::anyhow!("Expert requirement update count overflow"))?;
            ensure!(
                spec.trainer_id == NOESIS_GRAPH_PATH_TRAINER_ID
                    && spec.trainer_revision == NOESIS_GRAPH_PATH_TRAINER_REVISION
                    && spec.architecture_id == NOESIS_ROLE_ARCHITECTURE_ID
                    && spec.architecture_revision == "2"
                    && task_schema_id == NOESIS_GRAPH_PATH_SCHEMA_ID
                    && (8..=1_000).contains(train_graphs)
                    && (4..=1_000).contains(validation_graphs)
                    && (4..=1_000).contains(test_graphs)
                    && spec.max_updates == expected_updates
                    && spec.max_trainable_parameters == NOESIS_GRAPH_PATH_PARAMETER_COUNT
                    && spec.max_cuda_vram_bytes == 0,
                "Graph Solver requirement does not match its reviewed trainer and resource profile"
            );
        }
        (
            "path.explore",
            "explorer",
            Some(TrainingJobConfig::NoesisGraphPath {
                train_graphs,
                validation_graphs,
                test_graphs,
                task_schema_id,
                ..
            }),
        ) => {
            let expected_updates = train_graphs
                .checked_mul(spec.max_epochs)
                .ok_or_else(|| anyhow::anyhow!("Expert requirement update count overflow"))?;
            ensure!(
                spec.trainer_id == NOESIS_GRAPH_EXPLORER_TRAINER_ID
                    && spec.trainer_revision == NOESIS_GRAPH_EXPLORER_TRAINER_REVISION
                    && spec.architecture_id == NOESIS_ROLE_ARCHITECTURE_ID
                    && spec.architecture_revision == "2"
                    && task_schema_id == NOESIS_GRAPH_EXPLORER_SCHEMA_ID
                    && (8..=2_000).contains(train_graphs)
                    && (4..=2_000).contains(validation_graphs)
                    && (4..=2_000).contains(test_graphs)
                    && spec.max_updates == expected_updates
                    && spec.max_trainable_parameters == NOESIS_GRAPH_EXPLORER_PARAMETER_COUNT
                    && spec.max_cuda_vram_bytes == 0,
                "Graph Explorer requirement does not match its reviewed trainer and resource profile"
            );
        }
        (
            "path.assess",
            "verifier",
            Some(TrainingJobConfig::NoesisGraphPath {
                train_graphs,
                validation_graphs,
                test_graphs,
                task_schema_id,
                ..
            }),
        ) => {
            let expected_updates = train_graphs
                .checked_mul(spec.max_epochs)
                .ok_or_else(|| anyhow::anyhow!("Expert requirement update count overflow"))?;
            ensure!(
                spec.trainer_id == NOESIS_GRAPH_VERIFIER_TRAINER_ID
                    && spec.trainer_revision == NOESIS_GRAPH_VERIFIER_TRAINER_REVISION
                    && spec.architecture_id == NOESIS_ROLE_ARCHITECTURE_ID
                    && spec.architecture_revision == "2"
                    && task_schema_id == NOESIS_GRAPH_VERIFIER_SCHEMA_ID
                    && (8..=2_000).contains(train_graphs)
                    && (4..=2_000).contains(validation_graphs)
                    && (4..=2_000).contains(test_graphs)
                    && spec.max_updates == expected_updates
                    && spec.max_trainable_parameters == NOESIS_GRAPH_VERIFIER_PARAMETER_COUNT
                    && spec.max_cuda_vram_bytes == 0,
                "Graph Verifier requirement does not match its reviewed trainer and resource profile"
            );
        }
        (
            "path.critic",
            "critic",
            Some(TrainingJobConfig::NoesisGraphCritic {
                train_graphs,
                validation_graphs,
                test_graphs,
                task_schema_id,
                ..
            }),
        ) => {
            let expected_updates = train_graphs
                .checked_mul(spec.max_epochs)
                .and_then(|updates| updates.checked_mul(4))
                .ok_or_else(|| anyhow::anyhow!("Expert requirement update count overflow"))?;
            ensure!(
                spec.trainer_id == NOESIS_GRAPH_CRITIC_TRAINER_ID
                    && spec.trainer_revision == NOESIS_GRAPH_CRITIC_TRAINER_REVISION
                    && spec.architecture_id == NOESIS_ROLE_ARCHITECTURE_ID
                    && spec.architecture_revision == "2"
                    && task_schema_id == NOESIS_GRAPH_CRITIC_SCHEMA_ID
                    && (8..=1_000).contains(train_graphs)
                    && (4..=1_000).contains(validation_graphs)
                    && (4..=1_000).contains(test_graphs)
                    && spec.max_updates == expected_updates
                    && spec.max_trainable_parameters == NOESIS_GRAPH_CRITIC_PARAMETER_COUNT
                    && spec.max_cuda_vram_bytes == 0,
                "Graph Critic requirement does not match its reviewed trainer and resource profile"
            );
        }
        (
            "maze.executor.dispatch.v1",
            "praxis",
            Some(TrainingJobConfig::PraxisMazeDispatch {
                train_examples,
                validation_examples,
                test_examples,
                learning_rate_micros,
            }),
        ) => {
            let expected_updates = train_examples
                .checked_mul(spec.max_epochs)
                .ok_or_else(|| anyhow::anyhow!("Expert requirement update count overflow"))?;
            ensure!(
                spec.trainer_id == PRAXIS_MAZE_DISPATCH_TRAINER_ID
                    && spec.trainer_revision == PRAXIS_MAZE_DISPATCH_TRAINER_REVISION
                    && spec.architecture_id == PRAXIS_ORCHESTRATION_ARCHITECTURE_ID
                    && spec.architecture_revision == "2"
                    && (8..=10_000).contains(train_examples)
                    && (4..=10_000).contains(validation_examples)
                    && (4..=10_000).contains(test_examples)
                    && (10..=50_000).contains(learning_rate_micros)
                    && (1..=100).contains(&spec.max_epochs)
                    && expected_updates <= 20_000
                    && spec.max_updates == expected_updates
                    && spec.max_trainable_parameters == PRAXIS_MAZE_DISPATCH_PARAMETER_COUNT
                    && spec.max_cuda_vram_bytes == 0,
                "Praxis maze-dispatch requirement does not match its reviewed trainer and resource profile"
            );
        }
        (
            "praxis.orchestration",
            "praxis",
            Some(TrainingJobConfig::PraxisOrchestration {
                train_episodes,
                validation_episodes,
                test_episodes,
                ..
            }),
        ) => {
            let expected_updates = train_episodes
                .checked_mul(spec.max_epochs)
                .ok_or_else(|| anyhow::anyhow!("Expert requirement update count overflow"))?;
            let expected_validation = (*train_episodes).min(256) / 2;
            let expected_test = (*train_episodes).min(256) - expected_validation;
            ensure!(
                spec.trainer_id == PRAXIS_ORCHESTRATION_TRAINER_ID
                    && spec.trainer_revision == PRAXIS_ORCHESTRATION_TRAINER_REVISION
                    && spec.architecture_id == PRAXIS_ORCHESTRATION_ARCHITECTURE_ID
                    && spec.architecture_revision == "2"
                    && (16..=4096).contains(train_episodes)
                    && *validation_episodes == expected_validation
                    && *test_episodes == expected_test
                    && (1..=100).contains(&spec.max_epochs)
                    && expected_updates <= 20_000
                    && spec.max_updates == expected_updates
                    && spec.max_trainable_parameters == PRAXIS_ORCHESTRATION_PARAMETER_COUNT
                    && spec.max_cuda_vram_bytes == 0,
                "Praxis orchestration requirement does not match its reviewed trainer and resource profile"
            );
        }
        (
            "path.executor.dispatch.v1",
            "praxis",
            Some(TrainingJobConfig::PraxisGraphDispatch {
                train_examples,
                validation_examples,
                test_examples,
                learning_rate_micros,
            }),
        ) => {
            let expected_updates = train_examples
                .checked_mul(spec.max_epochs)
                .ok_or_else(|| anyhow::anyhow!("Expert requirement update count overflow"))?;
            ensure!(
                spec.trainer_id == PRAXIS_GRAPH_DISPATCH_TRAINER_ID
                    && crate::store::training_jobs::supports_praxis_graph_dispatch_revision(
                        &spec.trainer_revision,
                    )
                    && spec.architecture_id == PRAXIS_ORCHESTRATION_ARCHITECTURE_ID
                    && spec.architecture_revision == "2"
                    && (8..=10_000).contains(train_examples)
                    && (4..=10_000).contains(validation_examples)
                    && (4..=10_000).contains(test_examples)
                    && (10..=50_000).contains(learning_rate_micros)
                    && (1..=100).contains(&spec.max_epochs)
                    && expected_updates <= 20_000
                    && spec.max_updates == expected_updates
                    && spec.max_trainable_parameters == PRAXIS_GRAPH_DISPATCH_PARAMETER_COUNT
                    && spec.max_cuda_vram_bytes == 0,
                "Praxis graph-dispatch requirement does not match its reviewed trainer and resource profile"
            );
        }
        (
            "developer.agent",
            "expert",
            Some(TrainingJobConfig::JointDeveloperEpisodes { dimensions, .. }),
        ) => {
            let expected_parameters =
                crate::store::training_jobs::joint_developer_parameter_count(dimensions)?;
            ensure!(
                spec.trainer_id == JOINT_DEVELOPER_TRAINER_ID
                    && spec.trainer_revision == JOINT_DEVELOPER_TRAINER_REVISION
                    && spec.architecture_id == JOINT_DEVELOPER_ARCHITECTURE_ID
                    && spec.architecture_revision == JOINT_DEVELOPER_ARCHITECTURE_REVISION
                    && spec.max_epochs == 1
                    && (1..=20_000).contains(&spec.max_updates)
                    && u64::from(spec.max_trainable_parameters) == expected_parameters,
                "Joint developer requirement does not match its reviewed trainer profile"
            );
        }
        _ => bail!("No reviewed expert-requirement profile matches this gap"),
    }
    Ok(())
}

pub(super) fn read_requirement(
    db: &rusqlite::Connection,
    id: &str,
) -> Result<Option<ExpertRequirement>> {
    let raw: Option<ExpertRequirementRecord> = db
        .query_row(
            "SELECT capability,requirement_json,requirement_sha256,version,gap_task_id,gap_event_id,gap_checksum,created FROM expert_requirements WHERE id=?1",
            [id],
            |row| Ok((row.get(0)?,row.get(1)?,row.get(2)?,row.get(3)?,row.get(4)?,row.get(5)?,row.get(6)?,row.get(7)?)),
        )
        .optional()?;
    raw.map(
        |(capability, json, digest, version, gap_task_id, gap_event_id, gap_checksum, created)| {
            ensure!(
                sha256(json.as_bytes()) == digest,
                "Expert requirement checksum mismatch"
            );
            let spec: TrainingJobSpec = serde_json::from_str(&json)?;
            validate_spec(&spec)?;
            ensure!(
                spec.capability == capability,
                "Expert requirement capability mismatch"
            );
            validate_gap_pin(db, &gap_task_id, gap_event_id, &gap_checksum, &capability)?;
            Ok(ExpertRequirement {
                id: id.into(),
                capability,
                version,
                gap_task_id,
                gap_event_id,
                gap_checksum,
                spec,
                requirement_sha256: digest,
                created,
            })
        },
    )
    .transpose()
}

/// Revalidate the exact source event before binding a requirement or creating its job.
pub(crate) fn validate_gap_pin(
    db: &rusqlite::Connection,
    task_id: &str,
    event_id: i64,
    expected_checksum: &str,
    capability: &str,
) -> Result<()> {
    let payload: String = db.query_row(
        "SELECT payload FROM events WHERE id=?1 AND task_id=?2 AND kind='capability_gap' AND source='praxis'",
        params![event_id,task_id],
        |row| row.get(0),
    )?;
    ensure!(
        sha256(payload.as_bytes()) == expected_checksum,
        "Capability-gap evidence changed after requirement preparation"
    );
    let value = crate::strict_json::value(payload.as_bytes(), 16_000)?;
    let missing = value["missing"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("Capability-gap event has an invalid missing list"))?;
    ensure!(
        !missing.is_empty()
            && missing.len() <= 16
            && missing
                .iter()
                .any(|entry| entry.as_str() == Some(capability)),
        "Exact capability-gap event does not request this expert"
    );
    let mut seen = std::collections::BTreeSet::new();
    for entry in missing {
        let value = entry
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("Capability-gap event has a non-string identity"))?;
        ensure!(
            crate::registry::identifier(value) && seen.insert(value),
            "Capability-gap event has an invalid or duplicate identity"
        );
    }
    Ok(())
}

pub(crate) fn validate_current_gap_pin(
    db: &rusqlite::Connection,
    task_id: &str,
    event_id: i64,
    expected_checksum: &str,
    capability: &str,
) -> Result<()> {
    let latest: Option<i64> = db
        .query_row(
            "SELECT id FROM events WHERE task_id=?1 AND kind='capability_gap' AND source='praxis' ORDER BY id DESC LIMIT 1",
            [task_id],
            |row| row.get(0),
        )
        .optional()?;
    ensure!(
        latest == Some(event_id),
        "Capability-gap proposal is no longer bound to the latest gap"
    );
    validate_gap_pin(db, task_id, event_id, expected_checksum, capability)
}

impl Store {
    /// Record one immutable supported-expert requirement from the latest exact matching gap.
    pub fn create_expert_requirement_from_gap(
        &self,
        task_id: &str,
        spec: TrainingJobSpec,
    ) -> Result<ExpertRequirement> {
        self.create_expert_requirement_from_gap_pinned(task_id, spec, None)
    }

    pub fn create_expert_requirement_from_gap_exact(
        &self,
        task_id: &str,
        spec: TrainingJobSpec,
        expected_event_id: i64,
        expected_checksum: &str,
    ) -> Result<ExpertRequirement> {
        self.create_expert_requirement_from_gap_pinned(
            task_id,
            spec,
            Some((expected_event_id, expected_checksum)),
        )
    }

    fn create_expert_requirement_from_gap_pinned(
        &self,
        task_id: &str,
        spec: TrainingJobSpec,
        expected_gap: Option<(i64, &str)>,
    ) -> Result<ExpertRequirement> {
        crate::security::authorize("human-cli", "training.job.manage")?;
        validate_spec(&spec)?;
        let gap = crate::gaps::prepare(self, task_id, &spec.capability)?;
        if let Some((expected_event_id, expected_checksum)) = expected_gap {
            ensure!(
                gap.gap_event_id == expected_event_id && gap.gap_checksum == expected_checksum,
                "Capability-gap proposal became stale before requirement creation"
            );
        }
        uuid::Uuid::parse_str(task_id)?;
        let requirement_json = serde_json::to_string(&spec)?;
        let requirement_sha256 = sha256(requirement_json.as_bytes());
        let mut connection = self.lock()?;
        let tx = connection.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        validate_current_gap_pin(
            &tx,
            task_id,
            gap.gap_event_id,
            &gap.gap_checksum,
            &spec.capability,
        )?;
        if let Some(id) = tx
            .query_row(
                "SELECT id FROM expert_requirements WHERE capability=?1 AND gap_task_id=?2 AND gap_event_id=?3 AND gap_checksum=?4 AND requirement_sha256=?5",
                params![spec.capability,task_id,gap.gap_event_id,gap.gap_checksum,requirement_sha256],
                |row| row.get::<_, String>(0),
            )
            .optional()?
        {
            tx.commit()?;
            drop(connection);
            return self.expert_requirement(&id);
        }
        let count: u32 = tx.query_row("SELECT count(*) FROM expert_requirements", [], |row| {
            row.get(0)
        })?;
        ensure!(
            count < MAX_EXPERT_REQUIREMENTS,
            "Expert requirement capacity exhausted"
        );
        let version: u32 = tx.query_row(
            "SELECT coalesce(max(version),0)+1 FROM expert_requirements WHERE capability=?1",
            [&spec.capability],
            |row| row.get(0),
        )?;
        ensure!(
            version <= 1_000_000,
            "Expert requirement revision exhausted"
        );
        let id = uuid::Uuid::new_v4().to_string();
        let created = super::now();
        let task_schema_id = spec
            .trainer_config
            .as_ref()
            .and_then(|config| match config {
                TrainingJobConfig::NoesisGraphPath { task_schema_id, .. }
                | TrainingJobConfig::NoesisGraphCritic { task_schema_id, .. }
                | TrainingJobConfig::NoesisWaypointPlan { task_schema_id, .. }
                | TrainingJobConfig::NoesisWaypointReflect { task_schema_id, .. } => {
                    Some(task_schema_id.as_str())
                }
                TrainingJobConfig::PraxisMazeDispatch { .. } => {
                    Some(cogfabric_jev_model::praxis_task_schema::OBSERVATION_SCHEMA_ID)
                }
                TrainingJobConfig::PraxisGraphDispatch { .. } => {
                    Some(cogfabric_jev_model::praxis_graph_dispatch_schema::OBSERVATION_SCHEMA_ID)
                }
                TrainingJobConfig::JointDeveloperEpisodes { .. } => {
                    Some(cogfabric_jev_model::joint_developer::INPUT_SCHEMA_ID)
                }
                _ => None,
            });
        tx.execute(
            "INSERT INTO expert_requirements(id,capability,version,gap_task_id,gap_event_id,gap_checksum,requirement_json,requirement_sha256,created) VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9)",
            params![id,spec.capability,version,task_id,gap.gap_event_id,gap.gap_checksum,requirement_json,requirement_sha256,created],
        )?;
        let payload = serde_json::json!({
            "capability":spec.capability,
            "version":version,
            "requirement_sha256":requirement_sha256,
            "gap_task_id":task_id,
            "gap_event_id":gap.gap_event_id,
            "gap_checksum":gap.gap_checksum,
            "task_schema_id":task_schema_id,
            "automatic_promotion":false,
            "permissions_granted":false
        });
        let payload_json = serde_json::to_string(&payload)?;
        ensure!(
            payload_json.len() <= 4096,
            "Expert requirement event exceeds bounds"
        );
        tx.execute(
            "INSERT INTO expert_requirement_events(requirement_id,kind,payload_json,created) VALUES(?1,'created',?2,?3)",
            params![id,payload_json,created],
        )?;
        tx.commit()?;
        drop(connection);
        self.expert_requirement(&id)
    }

    pub fn expert_requirement(&self, id: &str) -> Result<ExpertRequirement> {
        crate::security::authorize("human-cli", "training.job.manage")?;
        uuid::Uuid::parse_str(id)?;
        let db = self.lock()?;
        read_requirement(&db, id)?.ok_or_else(|| anyhow::anyhow!("Unknown expert requirement"))
    }

    pub fn expert_requirements(
        &self,
        capability: Option<&str>,
        limit: u32,
    ) -> Result<Vec<ExpertRequirement>> {
        crate::security::authorize("human-cli", "training.job.manage")?;
        ensure!(
            (1..=256).contains(&limit),
            "Expert requirement list limit must be from 1 to 256"
        );
        if let Some(capability) = capability {
            ensure!(
                crate::registry::identifier(capability),
                "Invalid capability identity"
            );
        }
        let db = self.lock()?;
        let mut statement = db.prepare(
            "SELECT id FROM expert_requirements WHERE (?1 IS NULL OR capability=?1) ORDER BY capability,version DESC LIMIT ?2",
        )?;
        let ids = statement
            .query_map(params![capability, limit], |row| row.get::<_, String>(0))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        ids.iter()
            .map(|id| {
                read_requirement(&db, id)?
                    .ok_or_else(|| anyhow::anyhow!("Expert requirement disappeared during listing"))
            })
            .collect()
    }

    /// Return whether an exact current capability gap already has queued or
    /// active training, or a completed job whose candidate has no disposition.
    /// This prevents duplicate generations while the existing result remains
    /// part of the active review and selection lifecycle.
    pub fn has_open_expert_evolution_for_gap(
        &self,
        task_id: &str,
        capability: &str,
        gap_event_id: i64,
        gap_checksum: &str,
    ) -> Result<bool> {
        crate::security::authorize("human-cli", "training.job.manage")?;
        uuid::Uuid::parse_str(task_id)?;
        ensure!(
            crate::registry::identifier(capability),
            "Invalid capability identity"
        );
        let db = self.lock()?;
        validate_current_gap_pin(&db, task_id, gap_event_id, gap_checksum, capability)?;
        let unresolved = db.query_row(
            "SELECT EXISTS(
                SELECT 1
                FROM expert_requirements r
                JOIN training_job_expert_requirements b ON b.requirement_id=r.id
                JOIN training_jobs j ON j.id=b.job_id
                LEFT JOIN native_model_candidates c ON c.job_id=j.id
                LEFT JOIN native_model_candidate_dispositions d ON d.candidate_id=c.id
                WHERE r.capability=?1 AND r.gap_task_id=?2 AND r.gap_event_id=?3 AND r.gap_checksum=?4
                  AND (j.state IN ('queued','running','checkpointed','interrupted')
                       OR (j.state='completed' AND (c.id IS NULL OR d.candidate_id IS NULL)))
            )",
            params![capability, task_id, gap_event_id, gap_checksum],
            |row| row.get(0),
        )?;
        Ok(unresolved)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::training_jobs::{
        TrainingJobConfig, NOESIS_GRAPH_PATH_PARAMETER_COUNT, NOESIS_GRAPH_PATH_SCHEMA_ID,
        NOESIS_GRAPH_PATH_TRAINER_ID, NOESIS_GRAPH_PATH_TRAINER_REVISION,
        NOESIS_PAIR_PARAMETER_COUNT, NOESIS_ROLE_ARCHITECTURE_ID, NOESIS_ROLE_PARAMETER_COUNT,
        NOESIS_ROLE_TRAINER_ID, NOESIS_ROLE_TRAINER_REVISION,
        NOESIS_WAYPOINT_PLANNER_PARAMETER_COUNT, NOESIS_WAYPOINT_PLANNER_SCHEMA_ID,
        NOESIS_WAYPOINT_PLANNER_TRAINER_ID, NOESIS_WAYPOINT_PLANNER_TRAINER_REVISION,
        PRAXIS_GRAPH_DISPATCH_PARAMETER_COUNT, PRAXIS_GRAPH_DISPATCH_TRAINER_ID,
        PRAXIS_GRAPH_DISPATCH_TRAINER_REVISION, PRAXIS_MAZE_DISPATCH_PARAMETER_COUNT,
        PRAXIS_MAZE_DISPATCH_TRAINER_ID, PRAXIS_MAZE_DISPATCH_TRAINER_REVISION,
        PRAXIS_ORCHESTRATION_ARCHITECTURE_ID,
    };
    use std::os::unix::fs::DirBuilderExt;

    fn graph_path_spec() -> TrainingJobSpec {
        TrainingJobSpec {
            format_version: 2,
            capability: "path.solve".into(),
            role: "solver".into(),
            architecture_id: NOESIS_ROLE_ARCHITECTURE_ID.into(),
            architecture_revision: "2".into(),
            trainer_id: NOESIS_GRAPH_PATH_TRAINER_ID.into(),
            trainer_revision: NOESIS_GRAPH_PATH_TRAINER_REVISION.into(),
            trainer_config: Some(TrainingJobConfig::NoesisGraphPath {
                train_graphs: 8,
                validation_graphs: 4,
                test_graphs: 4,
                learning_rate_micros: 1_000,
                task_schema_id: NOESIS_GRAPH_PATH_SCHEMA_ID.into(),
            }),
            dataset_sha256: sha256(b"expert-requirement-dataset"),
            train_split_sha256: sha256(b"expert-requirement-train"),
            validation_split_sha256: sha256(b"expert-requirement-validation"),
            test_split_sha256: sha256(b"expert-requirement-test"),
            source: "authored-fixture".into(),
            license: "CC0".into(),
            seed: 48127,
            max_epochs: 2,
            max_updates: 16,
            max_trainable_parameters: NOESIS_GRAPH_PATH_PARAMETER_COUNT,
            max_wall_seconds: 3600,
            max_cuda_vram_bytes: 0,
        }
    }

    fn maze_solver_spec() -> TrainingJobSpec {
        TrainingJobSpec {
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
            dataset_sha256: sha256(b"maze Solver requirement dataset"),
            train_split_sha256: sha256(b"maze Solver requirement train"),
            validation_split_sha256: sha256(b"maze Solver requirement validation"),
            test_split_sha256: sha256(b"maze Solver requirement test"),
            source: "authored-fixture".into(),
            license: "CC0".into(),
            seed: 24680,
            max_epochs: 2,
            max_updates: 16,
            max_trainable_parameters: NOESIS_ROLE_PARAMETER_COUNT,
            max_wall_seconds: 3600,
            max_cuda_vram_bytes: 0,
        }
    }

    fn noesis_pair_spec() -> TrainingJobSpec {
        TrainingJobSpec {
            format_version: 2,
            capability: crate::store::noesis_pair_candidates::NOESIS_PAIR_CAPABILITY.into(),
            role: "solver_critic_pair".into(),
            architecture_id: NOESIS_ROLE_ARCHITECTURE_ID.into(),
            architecture_revision: "2".into(),
            trainer_id: NOESIS_ROLE_TRAINER_ID.into(),
            trainer_revision: NOESIS_ROLE_TRAINER_REVISION.into(),
            trainer_config: Some(TrainingJobConfig::NoesisSolverCriticPair {
                train_instances: 8,
                validation_instances: 4,
                test_instances: 4,
                learning_rate_micros: 1_000,
                pair_run_sha256: sha256(b"pair-run-identity"),
                teacher_model_sha256: sha256(b"solver-teacher-identity"),
            }),
            dataset_sha256: sha256(b"Noesis pair requirement dataset"),
            train_split_sha256: sha256(b"Noesis pair requirement train"),
            validation_split_sha256: sha256(b"Noesis pair requirement validation"),
            test_split_sha256: sha256(b"Noesis pair requirement test"),
            source: "authored-fixture".into(),
            license: "CC0".into(),
            seed: 991,
            max_epochs: 1,
            max_updates: 24,
            max_trainable_parameters: NOESIS_PAIR_PARAMETER_COUNT,
            max_wall_seconds: 3600,
            max_cuda_vram_bytes: 0,
        }
    }

    fn praxis_maze_dispatch_spec() -> TrainingJobSpec {
        TrainingJobSpec {
            format_version: 2,
            capability: "maze.executor.dispatch.v1".into(),
            role: "praxis".into(),
            architecture_id: PRAXIS_ORCHESTRATION_ARCHITECTURE_ID.into(),
            architecture_revision: "2".into(),
            trainer_id: PRAXIS_MAZE_DISPATCH_TRAINER_ID.into(),
            trainer_revision: PRAXIS_MAZE_DISPATCH_TRAINER_REVISION.into(),
            trainer_config: Some(TrainingJobConfig::PraxisMazeDispatch {
                train_examples: 32,
                validation_examples: 8,
                test_examples: 8,
                learning_rate_micros: 1_000,
            }),
            dataset_sha256: sha256(b"praxis requirement dataset"),
            train_split_sha256: sha256(b"praxis requirement train"),
            validation_split_sha256: sha256(b"praxis requirement validation"),
            test_split_sha256: sha256(b"praxis requirement test"),
            source: "authored-fixture".into(),
            license: "CC0".into(),
            seed: 8721,
            max_epochs: 2,
            max_updates: 64,
            max_trainable_parameters: PRAXIS_MAZE_DISPATCH_PARAMETER_COUNT,
            max_wall_seconds: 3600,
            max_cuda_vram_bytes: 0,
        }
    }

    fn praxis_graph_dispatch_spec() -> TrainingJobSpec {
        TrainingJobSpec {
            format_version: 2,
            capability: "path.executor.dispatch.v1".into(),
            role: "praxis".into(),
            architecture_id: PRAXIS_ORCHESTRATION_ARCHITECTURE_ID.into(),
            architecture_revision: "2".into(),
            trainer_id: PRAXIS_GRAPH_DISPATCH_TRAINER_ID.into(),
            trainer_revision: PRAXIS_GRAPH_DISPATCH_TRAINER_REVISION.into(),
            trainer_config: Some(TrainingJobConfig::PraxisGraphDispatch {
                train_examples: 32,
                validation_examples: 8,
                test_examples: 8,
                learning_rate_micros: 1_000,
            }),
            dataset_sha256: sha256(b"praxis graph-dispatch requirement dataset"),
            train_split_sha256: sha256(b"praxis graph-dispatch requirement train"),
            validation_split_sha256: sha256(b"praxis graph-dispatch requirement validation"),
            test_split_sha256: sha256(b"praxis graph-dispatch requirement test"),
            source: "authored-fixture".into(),
            license: "CC0".into(),
            seed: 8722,
            max_epochs: 2,
            max_updates: 64,
            max_trainable_parameters: PRAXIS_GRAPH_DISPATCH_PARAMETER_COUNT,
            max_wall_seconds: 3600,
            max_cuda_vram_bytes: 0,
        }
    }

    fn waypoint_planner_spec() -> TrainingJobSpec {
        TrainingJobSpec {
            format_version: 2,
            capability: "waypoint.plan".into(),
            role: "planner".into(),
            architecture_id: NOESIS_ROLE_ARCHITECTURE_ID.into(),
            architecture_revision: "2".into(),
            trainer_id: NOESIS_WAYPOINT_PLANNER_TRAINER_ID.into(),
            trainer_revision: NOESIS_WAYPOINT_PLANNER_TRAINER_REVISION.into(),
            trainer_config: Some(TrainingJobConfig::NoesisWaypointPlan {
                train_mazes: 16,
                validation_mazes: 8,
                test_mazes: 8,
                learning_rate_micros: 1_000,
                task_schema_id: NOESIS_WAYPOINT_PLANNER_SCHEMA_ID.into(),
            }),
            dataset_sha256: sha256(b"waypoint Planner requirement dataset"),
            train_split_sha256: sha256(b"waypoint Planner requirement train"),
            validation_split_sha256: sha256(b"waypoint Planner requirement validation"),
            test_split_sha256: sha256(b"waypoint Planner requirement test"),
            source: "authored-fixture".into(),
            license: "CC0".into(),
            seed: 17,
            max_epochs: 1,
            max_updates: 16,
            max_trainable_parameters: NOESIS_WAYPOINT_PLANNER_PARAMETER_COUNT,
            max_wall_seconds: 3600,
            max_cuda_vram_bytes: 0,
        }
    }

    fn waypoint_reflector_spec() -> TrainingJobSpec {
        TrainingJobSpec {
            format_version: 2,
            capability: "waypoint.reflect".into(),
            role: "reflector".into(),
            architecture_id: NOESIS_ROLE_ARCHITECTURE_ID.into(),
            architecture_revision: "2".into(),
            trainer_id: NOESIS_WAYPOINT_REFLECTOR_TRAINER_ID.into(),
            trainer_revision: NOESIS_WAYPOINT_REFLECTOR_TRAINER_REVISION.into(),
            trainer_config: Some(TrainingJobConfig::NoesisWaypointReflect {
                train_mazes: 16,
                validation_mazes: 8,
                test_mazes: 8,
                learning_rate_micros: 1_000,
                task_schema_id: NOESIS_WAYPOINT_REFLECTOR_SCHEMA_ID.into(),
            }),
            dataset_sha256: sha256(b"waypoint Reflector requirement dataset"),
            train_split_sha256: sha256(b"waypoint Reflector requirement train"),
            validation_split_sha256: sha256(b"waypoint Reflector requirement validation"),
            test_split_sha256: sha256(b"waypoint Reflector requirement test"),
            source: "authored-fixture".into(),
            license: "CC0".into(),
            seed: 17,
            max_epochs: 1,
            max_updates: 64,
            max_trainable_parameters: NOESIS_WAYPOINT_REFLECTOR_PARAMETER_COUNT,
            max_wall_seconds: 3600,
            max_cuda_vram_bytes: 0,
        }
    }

    #[test]
    fn requirement_and_training_job_remain_pinned_to_exact_gap_across_reopen() {
        let root =
            std::env::temp_dir().join(format!("expert-requirement-{}", uuid::Uuid::new_v4()));
        std::fs::DirBuilder::new()
            .mode(0o700)
            .create(&root)
            .unwrap();
        let database = root.join("fabric.sqlite3");
        let store = Store::open(&database).unwrap();
        let task = store
            .create_task("Find a graph path Solver", "standard")
            .unwrap();
        store
            .event(
                &task,
                "capability_gap",
                "praxis",
                serde_json::json!({"missing":["path.solve"]}),
            )
            .unwrap();

        let requirement = store
            .create_expert_requirement_from_gap(&task, graph_path_spec())
            .unwrap();
        let repeated = store
            .create_expert_requirement_from_gap(&task, graph_path_spec())
            .unwrap();
        assert_eq!(requirement.id, repeated.id);
        assert_eq!(requirement.version, 1);
        assert_eq!(requirement.gap_task_id, task);
        assert_eq!(requirement.gap_checksum.len(), 64);
        assert_eq!(
            store
                .expert_requirements(Some("path.solve"), 8)
                .unwrap()
                .len(),
            1
        );

        let runner_root = root.join("training-runners");
        std::fs::DirBuilder::new()
            .mode(0o700)
            .create(&runner_root)
            .unwrap();
        store
            .register_training_runner(
                NOESIS_GRAPH_PATH_TRAINER_ID,
                NOESIS_GRAPH_PATH_TRAINER_REVISION,
                b"\x7fELF-reviewed-test-runner",
                &runner_root,
            )
            .unwrap();
        let job = store
            .create_training_job_from_expert_requirement(&requirement.id)
            .unwrap();
        let repeated_job = store
            .create_training_job_from_expert_requirement(&requirement.id)
            .unwrap();
        assert_eq!(job.id, repeated_job.id);
        let pin = job.expert_requirement.unwrap();
        assert_eq!(pin.requirement_id, requirement.id);
        assert_eq!(pin.requirement_sha256, requirement.requirement_sha256);
        assert_eq!(pin.gap_task_id, task);
        drop(store);

        let reopened = Store::open(&database).unwrap();
        let restored = reopened.training_job(&job.id).unwrap();
        assert_eq!(
            restored.expert_requirement.unwrap().requirement_id,
            requirement.id
        );
        drop(reopened);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn maze_solver_requirement_binds_exact_gap_and_runner_gated_job() {
        let root =
            std::env::temp_dir().join(format!("maze-solver-requirement-{}", uuid::Uuid::new_v4()));
        std::fs::DirBuilder::new()
            .mode(0o700)
            .recursive(true)
            .create(&root)
            .unwrap();
        let database = root.join("fabric.sqlite3");
        let store = Store::open(&database).unwrap();
        let task = store
            .create_task("Find a Maze4x4 Solver for a recorded gap", "standard")
            .unwrap();
        store
            .event(
                &task,
                "capability_gap",
                "praxis",
                serde_json::json!({"missing":["maze.solve"]}),
            )
            .unwrap();

        let spec = maze_solver_spec();
        validate_spec(&spec).unwrap();
        let mut wrong_role = spec.clone();
        wrong_role.role = "critic".into();
        assert!(validate_spec(&wrong_role).is_err());
        let mut wrong_updates = spec.clone();
        wrong_updates.max_updates -= 1;
        assert!(validate_spec(&wrong_updates).is_err());
        let mut wrong_parameters = spec.clone();
        wrong_parameters.max_trainable_parameters += 1;
        assert!(validate_spec(&wrong_parameters).is_err());

        let requirement = store
            .create_expert_requirement_from_gap(&task, spec.clone())
            .unwrap();
        let repeated = store
            .create_expert_requirement_from_gap(&task, spec)
            .unwrap();
        assert_eq!(requirement.id, repeated.id);
        assert_eq!(requirement.capability, "maze.solve");
        assert_eq!(requirement.spec.role, "solver");
        assert!(store
            .create_training_job_from_expert_requirement(&requirement.id)
            .is_err());

        let runner_root = root.join("training-runners");
        std::fs::DirBuilder::new()
            .mode(0o700)
            .create(&runner_root)
            .unwrap();
        store
            .register_training_runner(
                NOESIS_ROLE_TRAINER_ID,
                NOESIS_ROLE_TRAINER_REVISION,
                b"\x7fELF-reviewed-maze-Solver-runner",
                &runner_root,
            )
            .unwrap();
        let job = store
            .create_training_job_from_expert_requirement(&requirement.id)
            .unwrap();
        let repeated_job = store
            .create_training_job_from_expert_requirement(&requirement.id)
            .unwrap();
        assert_eq!(job.id, repeated_job.id);
        assert_eq!(job.spec.capability, "maze.solve");
        assert!(matches!(
            job.spec.trainer_config,
            Some(TrainingJobConfig::NoesisRoles { .. })
        ));
        let pin = job.expert_requirement.unwrap();
        assert_eq!(pin.requirement_id, requirement.id);
        assert_eq!(pin.gap_task_id, task);

        drop(store);
        let reopened = Store::open(&database).unwrap();
        assert_eq!(
            reopened
                .training_job(&job.id)
                .unwrap()
                .expert_requirement
                .unwrap()
                .requirement_id,
            requirement.id
        );
        drop(reopened);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn requirement_rejects_a_gap_that_does_not_name_the_requested_capability() {
        let root =
            std::env::temp_dir().join(format!("expert-requirement-gap-{}", uuid::Uuid::new_v4()));
        std::fs::DirBuilder::new()
            .mode(0o700)
            .create(&root)
            .unwrap();
        let store = Store::open(&root.join("fabric.sqlite3")).unwrap();
        let task = store
            .create_task("Find another expert", "standard")
            .unwrap();
        store
            .event(
                &task,
                "capability_gap",
                "praxis",
                serde_json::json!({"missing":["maze.solve"]}),
            )
            .unwrap();
        assert!(store
            .create_expert_requirement_from_gap(&task, graph_path_spec())
            .is_err());
        assert!(store.expert_requirements(None, 8).unwrap().is_empty());
        drop(store);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn praxis_dispatch_requirement_is_gap_bound_runner_gated_and_persistent() {
        let root = std::env::temp_dir().join(format!(
            "praxis-dispatch-requirement-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::DirBuilder::new()
            .mode(0o700)
            .create(&root)
            .unwrap();
        let database = root.join("fabric.sqlite3");
        let store = Store::open(&database).unwrap();
        let task = store
            .create_task("Find a bounded maze executor dispatcher", "standard")
            .unwrap();
        store
            .event(
                &task,
                "capability_gap",
                "praxis",
                serde_json::json!({"missing":["maze.executor.dispatch.v1"]}),
            )
            .unwrap();

        let spec = praxis_maze_dispatch_spec();
        validate_spec(&spec).unwrap();
        let mut wrong_schema = spec.clone();
        wrong_schema.architecture_id = NOESIS_ROLE_ARCHITECTURE_ID.into();
        assert!(validate_spec(&wrong_schema).is_err());
        let mut wrong_trainer = spec.clone();
        wrong_trainer.trainer_revision.push_str("-other");
        assert!(validate_spec(&wrong_trainer).is_err());
        let mut wrong_budget = spec.clone();
        wrong_budget.max_updates += 1;
        assert!(validate_spec(&wrong_budget).is_err());
        let mut wrong_role = spec.clone();
        wrong_role.role = "solver".into();
        assert!(validate_spec(&wrong_role).is_err());

        let requirement = store
            .create_expert_requirement_from_gap(&task, spec.clone())
            .unwrap();
        let repeated = store
            .create_expert_requirement_from_gap(&task, spec)
            .unwrap();
        assert_eq!(requirement.id, repeated.id);
        assert_eq!(requirement.capability, "maze.executor.dispatch.v1");
        let job_without_runner = store.create_training_job_from_expert_requirement(&requirement.id);
        assert!(job_without_runner.is_err());
        let events: Vec<String> = store
            .lock()
            .unwrap()
            .prepare("SELECT payload_json FROM expert_requirement_events WHERE requirement_id=?1")
            .unwrap()
            .query_map([&requirement.id], |row| row.get(0))
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap();
        assert!(events[0].contains(cogfabric_jev_model::praxis_task_schema::OBSERVATION_SCHEMA_ID));

        let runner_root = root.join("training-runners");
        std::fs::DirBuilder::new()
            .mode(0o700)
            .create(&runner_root)
            .unwrap();
        store
            .register_training_runner(
                PRAXIS_MAZE_DISPATCH_TRAINER_ID,
                PRAXIS_MAZE_DISPATCH_TRAINER_REVISION,
                b"\x7fELF-reviewed-praxis-dispatch-runner",
                &runner_root,
            )
            .unwrap();
        let job = store
            .create_training_job_from_expert_requirement(&requirement.id)
            .unwrap();
        let repeated_job = store
            .create_training_job_from_expert_requirement(&requirement.id)
            .unwrap();
        assert_eq!(job.id, repeated_job.id);
        let pin = job.expert_requirement.unwrap();
        assert_eq!(pin.requirement_id, requirement.id);
        assert_eq!(pin.gap_task_id, task);
        assert_eq!(pin.requirement_sha256, requirement.requirement_sha256);
        drop(store);

        let reopened = Store::open(&database).unwrap();
        let restored = reopened.training_job(&job.id).unwrap();
        assert_eq!(
            restored.expert_requirement.unwrap().requirement_id,
            requirement.id
        );
        assert_eq!(
            reopened
                .expert_requirement(&requirement.id)
                .unwrap()
                .spec
                .capability,
            "maze.executor.dispatch.v1"
        );
        drop(reopened);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn praxis_graph_dispatch_requirement_pins_schema_and_rejects_profile_drift() {
        let root = std::env::temp_dir().join(format!(
            "praxis-graph-dispatch-requirement-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::DirBuilder::new()
            .mode(0o700)
            .create(&root)
            .unwrap();
        let database = root.join("fabric.sqlite3");
        let store = Store::open(&database).unwrap();
        let task = store
            .create_task("Find a graph-path executor dispatcher", "standard")
            .unwrap();
        store
            .event(
                &task,
                "capability_gap",
                "praxis",
                serde_json::json!({"missing":["path.executor.dispatch.v1"]}),
            )
            .unwrap();

        let spec = praxis_graph_dispatch_spec();
        validate_spec(&spec).unwrap();
        let mut wrong_schema = spec.clone();
        wrong_schema.trainer_revision.push_str("-other");
        assert!(validate_spec(&wrong_schema).is_err());
        let mut wrong_budget = spec.clone();
        wrong_budget.max_updates -= 1;
        assert!(validate_spec(&wrong_budget).is_err());
        let mut wrong_capability = spec.clone();
        wrong_capability.capability = "maze.executor.dispatch.v1".into();
        assert!(validate_spec(&wrong_capability).is_err());

        let requirement = store
            .create_expert_requirement_from_gap(&task, spec.clone())
            .unwrap();
        let repeated = store
            .create_expert_requirement_from_gap(&task, spec)
            .unwrap();
        assert_eq!(requirement.id, repeated.id);
        assert_eq!(requirement.capability, "path.executor.dispatch.v1");
        assert!(store
            .create_training_job_from_expert_requirement(&requirement.id)
            .is_err());
        let events: Vec<String> = store
            .lock()
            .unwrap()
            .prepare("SELECT payload_json FROM expert_requirement_events WHERE requirement_id=?1")
            .unwrap()
            .query_map([&requirement.id], |row| row.get(0))
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap();
        assert!(events[0]
            .contains(cogfabric_jev_model::praxis_graph_dispatch_schema::OBSERVATION_SCHEMA_ID));

        drop(store);
        let reopened = Store::open(&database).unwrap();
        let restored = reopened.expert_requirement(&requirement.id).unwrap();
        assert_eq!(restored.requirement_sha256, requirement.requirement_sha256);
        drop(reopened);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn graph_explorer_requirement_is_bound_to_its_distinct_gap_and_trainer() {
        let store = Store::in_memory().unwrap();
        let task = store
            .create_task("Find a graph path Explorer", "standard")
            .unwrap();
        store
            .event(
                &task,
                "capability_gap",
                "praxis",
                serde_json::json!({"missing":["path.explore"]}),
            )
            .unwrap();
        let mut spec = graph_path_spec();
        spec.capability = "path.explore".into();
        spec.role = "explorer".into();
        spec.trainer_id = NOESIS_GRAPH_EXPLORER_TRAINER_ID.into();
        spec.trainer_revision = NOESIS_GRAPH_EXPLORER_TRAINER_REVISION.into();
        spec.max_trainable_parameters = NOESIS_GRAPH_EXPLORER_PARAMETER_COUNT;
        if let Some(TrainingJobConfig::NoesisGraphPath { task_schema_id, .. }) =
            spec.trainer_config.as_mut()
        {
            *task_schema_id = NOESIS_GRAPH_EXPLORER_SCHEMA_ID.into();
        }
        let requirement = store
            .create_expert_requirement_from_gap(&task, spec.clone())
            .unwrap();
        assert_eq!(requirement.capability, "path.explore");
        assert_eq!(requirement.spec.role, "explorer");
        assert!(store
            .create_training_job_from_expert_requirement(&requirement.id)
            .is_err());
        let runner_root = std::env::temp_dir().join(format!(
            "graph-explorer-requirement-runner-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::DirBuilder::new()
            .mode(0o700)
            .create(&runner_root)
            .unwrap();
        store
            .register_training_runner(
                NOESIS_GRAPH_EXPLORER_TRAINER_ID,
                NOESIS_GRAPH_EXPLORER_TRAINER_REVISION,
                b"\x7fELF-reviewed-Explorer-runner-fixture",
                &runner_root,
            )
            .unwrap();
        let job = store
            .create_training_job_from_expert_requirement(&requirement.id)
            .unwrap();
        assert_eq!(job.spec_sha256, requirement.requirement_sha256);
        assert_eq!(job.spec.capability, "path.explore");
        assert_eq!(job.spec.role, "explorer");
        let repeated = store
            .create_training_job_from_expert_requirement(&requirement.id)
            .unwrap();
        assert_eq!(repeated.id, job.id);
        std::fs::remove_dir_all(runner_root).unwrap();
        let mut invalid = spec;
        invalid.capability = "path.solve".into();
        assert!(validate_spec(&invalid).is_err());
    }

    #[test]
    fn noesis_pair_requirement_binds_exact_gap_and_creates_runner_gated_job() {
        let store = Store::in_memory().unwrap();
        let task = store
            .create_task("Prepare a paired Noesis Solver and Critic", "standard")
            .unwrap();
        let capability = crate::store::noesis_pair_candidates::NOESIS_PAIR_CAPABILITY;
        store
            .event(
                &task,
                "capability_gap",
                "praxis",
                serde_json::json!({"missing":[capability]}),
            )
            .unwrap();

        let spec = noesis_pair_spec();
        validate_spec(&spec).unwrap();
        let mut wrong_updates = spec.clone();
        wrong_updates.max_updates = 23;
        assert!(validate_spec(&wrong_updates).is_err());
        let mut wrong_revision = spec.clone();
        wrong_revision.trainer_revision.push_str("-other");
        assert!(validate_spec(&wrong_revision).is_err());

        let requirement = store
            .create_expert_requirement_from_gap(&task, spec.clone())
            .unwrap();
        let repeated = store
            .create_expert_requirement_from_gap(&task, spec)
            .unwrap();
        assert_eq!(requirement.id, repeated.id);
        assert_eq!(requirement.capability, capability);
        assert_eq!(requirement.spec.role, "solver_critic_pair");
        assert_eq!(requirement.gap_task_id, task);
        assert!(store
            .create_training_job_from_expert_requirement(&requirement.id)
            .is_err());

        let runner_root = std::env::temp_dir().join(format!(
            "noesis-pair-requirement-runner-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::DirBuilder::new()
            .mode(0o700)
            .create(&runner_root)
            .unwrap();
        store
            .register_training_runner(
                NOESIS_ROLE_TRAINER_ID,
                NOESIS_ROLE_TRAINER_REVISION,
                b"\x7fELF-reviewed-Noesis-pair-runner-fixture",
                &runner_root,
            )
            .unwrap();
        let job = store
            .create_training_job_from_expert_requirement(&requirement.id)
            .unwrap();
        let repeated_job = store
            .create_training_job_from_expert_requirement(&requirement.id)
            .unwrap();
        assert_eq!(job.id, repeated_job.id);
        assert_eq!(job.spec.capability, capability);
        assert_eq!(job.spec.role, "solver_critic_pair");
        let pin = job.expert_requirement.unwrap();
        assert_eq!(pin.requirement_id, requirement.id);
        assert_eq!(pin.gap_task_id, task);
        assert_eq!(pin.requirement_sha256, requirement.requirement_sha256);
        assert!(matches!(
            job.spec.trainer_config,
            Some(TrainingJobConfig::NoesisSolverCriticPair { .. })
        ));

        std::fs::remove_dir_all(runner_root).unwrap();
    }

    #[test]
    fn waypoint_planner_requirement_requires_its_exact_gap_and_schema() {
        let store = Store::in_memory().unwrap();
        let runner_root = std::env::temp_dir().join(format!(
            "waypoint-planner-requirement-runner-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::DirBuilder::new()
            .mode(0o700)
            .create(&runner_root)
            .unwrap();
        store
            .register_training_runner(
                NOESIS_WAYPOINT_PLANNER_TRAINER_ID,
                NOESIS_WAYPOINT_PLANNER_TRAINER_REVISION,
                b"\x7fELF-waypoint-planner-requirement-fixture",
                &runner_root,
            )
            .unwrap();
        let task = store
            .create_task("Plan a route through ordered waypoints", "standard")
            .unwrap();
        store
            .event(
                &task,
                "capability_gap",
                "praxis",
                serde_json::json!({"missing":["waypoint.plan"]}),
            )
            .unwrap();
        let mut bad = waypoint_planner_spec();
        bad.max_updates = 15;
        assert!(store
            .create_expert_requirement_from_gap(&task, bad)
            .is_err());

        let spec = waypoint_planner_spec();
        let requirement = store
            .create_expert_requirement_from_gap(&task, spec.clone())
            .unwrap();
        assert_eq!(requirement.capability, "waypoint.plan");
        assert_eq!(requirement.spec.role, "planner");
        let job = store
            .create_training_job_from_expert_requirement(&requirement.id)
            .unwrap();
        assert_eq!(job.spec.capability, "waypoint.plan");
        assert!(matches!(
            job.spec.trainer_config,
            Some(TrainingJobConfig::NoesisWaypointPlan { .. })
        ));
        std::fs::remove_dir_all(runner_root).unwrap();
    }

    #[test]
    fn waypoint_reflector_requirement_requires_its_exact_gap_and_schema() {
        let store = Store::in_memory().unwrap();
        let runner_root = std::env::temp_dir().join(format!(
            "waypoint-reflector-requirement-runner-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::DirBuilder::new()
            .mode(0o700)
            .create(&runner_root)
            .unwrap();
        store
            .register_training_runner(
                NOESIS_WAYPOINT_REFLECTOR_TRAINER_ID,
                NOESIS_WAYPOINT_REFLECTOR_TRAINER_REVISION,
                b"\x7fELF-waypoint-reflector-requirement-fixture",
                &runner_root,
            )
            .unwrap();
        let task = store
            .create_task("Revise a route through ordered waypoints", "standard")
            .unwrap();
        store
            .event(
                &task,
                "capability_gap",
                "praxis",
                serde_json::json!({"missing":["waypoint.reflect"]}),
            )
            .unwrap();
        let mut bad = waypoint_reflector_spec();
        bad.max_updates = 16;
        assert!(store
            .create_expert_requirement_from_gap(&task, bad)
            .is_err());

        let spec = waypoint_reflector_spec();
        let requirement = store
            .create_expert_requirement_from_gap(&task, spec.clone())
            .unwrap();
        assert_eq!(requirement.capability, "waypoint.reflect");
        assert_eq!(requirement.spec.role, "reflector");
        let job = store
            .create_training_job_from_expert_requirement(&requirement.id)
            .unwrap();
        assert_eq!(job.spec.capability, "waypoint.reflect");
        assert!(matches!(
            job.spec.trainer_config,
            Some(TrainingJobConfig::NoesisWaypointReflect { .. })
        ));
        std::fs::remove_dir_all(runner_root).unwrap();
    }
}
