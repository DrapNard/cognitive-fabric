//! Immutable native-expert requirements bound to exact capability-gap evidence.
use super::{sha256, Store};
use crate::store::training_jobs::{
    TrainingJobConfig, TrainingJobSpec, MAX_CUDA_VRAM_BYTES, NOESIS_GRAPH_CRITIC_PARAMETER_COUNT,
    NOESIS_GRAPH_CRITIC_SCHEMA_ID, NOESIS_GRAPH_CRITIC_TRAINER_ID,
    NOESIS_GRAPH_CRITIC_TRAINER_REVISION, NOESIS_GRAPH_PATH_PARAMETER_COUNT,
    NOESIS_GRAPH_PATH_SCHEMA_ID, NOESIS_GRAPH_PATH_TRAINER_ID, NOESIS_GRAPH_PATH_TRAINER_REVISION,
    NOESIS_ROLE_ARCHITECTURE_ID,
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

fn validate_spec(spec: &TrainingJobSpec) -> Result<()> {
    spec.validate()?;
    ensure!(
        spec.format_version == 2
            && spec.architecture_id == NOESIS_ROLE_ARCHITECTURE_ID
            && spec.architecture_revision == "2"
            && spec.max_cuda_vram_bytes <= MAX_CUDA_VRAM_BYTES,
        "Expert requirement is not bound to a supported Arche-based profile"
    );
    match (
        spec.capability.as_str(),
        spec.role.as_str(),
        spec.trainer_config.as_ref(),
    ) {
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

impl Store {
    /// Record one immutable graph Solver/Critic requirement from the latest exact matching gap.
    pub fn create_expert_requirement_from_gap(
        &self,
        task_id: &str,
        spec: TrainingJobSpec,
    ) -> Result<ExpertRequirement> {
        crate::security::authorize("human-cli", "training.job.manage")?;
        validate_spec(&spec)?;
        let gap = crate::gaps::prepare(self, task_id, &spec.capability)?;
        uuid::Uuid::parse_str(task_id)?;
        let requirement_json = serde_json::to_string(&spec)?;
        let requirement_sha256 = sha256(requirement_json.as_bytes());
        let mut connection = self.lock()?;
        let tx = connection.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        validate_gap_pin(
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
            "task_schema_id":spec.trainer_config.as_ref().and_then(|config| match config {
                TrainingJobConfig::NoesisGraphPath { task_schema_id, .. }
                | TrainingJobConfig::NoesisGraphCritic { task_schema_id, .. } => Some(task_schema_id),
                _ => None,
            }),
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::training_jobs::{
        TrainingJobConfig, NOESIS_GRAPH_PATH_PARAMETER_COUNT, NOESIS_GRAPH_PATH_SCHEMA_ID,
        NOESIS_GRAPH_PATH_TRAINER_ID, NOESIS_GRAPH_PATH_TRAINER_REVISION,
        NOESIS_ROLE_ARCHITECTURE_ID,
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
}
