//! Atomic inactive registry entries for paired Solver→Critic artifacts.
use super::Store;
use crate::store::training_jobs::{
    self, TrainingJob, TrainingJobConfig, TrainingJobState, TrainingResult,
    NOESIS_ROLE_ARCHITECTURE_ID, NOESIS_ROLE_TRAINER_ID, NOESIS_ROLE_TRAINER_REVISION,
};
use anyhow::{ensure, Result};
use cogfabric_jev_model::modular_noesis::{
    decode_artifact_bundle, LoadedModularNoesis, ModularNoesisPairContract, NoesisMechanism,
};
use rusqlite::{params, OptionalExtension};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::Path;
use uuid::Uuid;

pub const NOESIS_PAIR_CAPABILITY: &str = "noesis.solver_critic_pair.maze4x4.v1";
const MAX_PAIR_CANDIDATES: usize = 256;

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(crate) struct PairArtifactBundle {
    pub(crate) format_version: u16,
    pub(crate) pair_run_sha256: String,
    pub(crate) solver_artifact_bundle: Vec<u8>,
    pub(crate) critic_artifact_bundle: Vec<u8>,
    pub(crate) pair_contract_json: Vec<u8>,
    pub(crate) pair_contract_sha256: String,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct NoesisPairCandidate {
    pub id: String,
    pub version: u32,
    pub job_id: String,
    pub spec_sha256: String,
    pub trainer_sha256: String,
    pub artifact_sha256: String,
    pub artifact_bytes: u64,
    pub pair_run_sha256: String,
    pub pair_contract_sha256: String,
    pub state: String,
    pub created: f64,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct NoesisPairCandidateSelection {
    pub id: String,
    pub revision: u32,
    pub action: String,
    pub candidate_id: String,
    pub candidate_version: u32,
    pub artifact_sha256: String,
    pub previous_selection_id: Option<String>,
    pub rollback_target_selection_id: Option<String>,
    pub created: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct NoesisPairCandidateArtifacts {
    pub candidate: NoesisPairCandidate,
    pub artifact_bundle: Vec<u8>,
}

fn validate_bundle(bytes: &[u8], expected_pair_run_sha256: &str) -> Result<PairArtifactBundle> {
    ensure!(
        !bytes.is_empty() && bytes.len() <= training_jobs::MAX_CHECKPOINT_BYTES,
        "Noesis pair artifact bundle is empty or oversized"
    );
    let value = crate::strict_json::value(bytes, training_jobs::MAX_CHECKPOINT_BYTES)?;
    let bundle: PairArtifactBundle = serde_json::from_value(value)?;
    ensure!(
        bundle.format_version == 1 && bundle.pair_run_sha256 == expected_pair_run_sha256,
        "Noesis pair artifact bundle does not match the pinned training run"
    );
    let (solver_manifest_bytes, solver_checkpoint_bytes) =
        decode_artifact_bundle(&bundle.solver_artifact_bundle)?;
    let (critic_manifest_bytes, critic_checkpoint_bytes) =
        decode_artifact_bundle(&bundle.critic_artifact_bundle)?;
    let solver =
        LoadedModularNoesis::load_bytes_flex(&solver_manifest_bytes, &solver_checkpoint_bytes)?;
    let critic =
        LoadedModularNoesis::load_bytes_flex(&critic_manifest_bytes, &critic_checkpoint_bytes)?;
    ensure!(
        solver.manifest.mechanism == NoesisMechanism::Solver
            && critic.manifest.mechanism == NoesisMechanism::Critic
            && solver.manifest.training_steps > 0
            && critic.manifest.training_steps > 0,
        "Noesis pair bundle requires trained Solver and Critic roles"
    );
    // This registry capability names one fixed task contract. Refuse pair
    // artifacts with merely compatible message widths but incompatible task
    // inputs or outputs; otherwise selection could succeed while execution
    // fails later or silently adapts the wrong schema.
    let task_schema = cogfabric_jev_model::modular_noesis::MODULAR_NOESIS_MAZE4X4_SOLVER_SCHEMA_ID;
    for (role, manifest) in [("Solver", &solver.manifest), ("Critic", &critic.manifest)] {
        ensure!(
            manifest.observation_width == crate::verification::maze4x4::OBSERVATION_WIDTH
                && manifest.candidate_width == crate::verification::maze4x4::CANDIDATE_WIDTH
                && manifest.hidden_width == 24
                && manifest.message_width == 12
                && manifest.output_width == crate::verification::maze4x4::OUTPUT_WIDTH,
            "Noesis pair {role} dimensions do not match the maze4x4/v1 trainer contract"
        );
    }
    ensure!(
        solver.manifest.task_schema_id.as_deref() == Some(task_schema),
        "Noesis pair Solver is missing the maze4x4/v1 task schema"
    );
    let contract = ModularNoesisPairContract::from_json_bytes(&bundle.pair_contract_json)?;
    contract.validate(&solver.manifest, &critic.manifest)?;
    ensure!(
        contract.pair_training_run_sha256 == expected_pair_run_sha256
            && contract.contract_sha256()? == bundle.pair_contract_sha256,
        "Noesis pair contract identity does not match the pinned artifacts"
    );
    Ok(bundle)
}

pub(crate) fn validate_candidate_artifact_bundle(
    candidate: &NoesisPairCandidate,
    bytes: &[u8],
) -> Result<PairArtifactBundle> {
    ensure!(
        candidate.state == "inactive"
            && candidate.version > 0
            && super::sha256(bytes) == candidate.artifact_sha256,
        "Noesis pair artifact bytes do not match the inactive candidate"
    );
    let bundle = validate_bundle(bytes, &candidate.pair_run_sha256)?;
    ensure!(
        bundle.pair_contract_sha256 == candidate.pair_contract_sha256,
        "Noesis pair contract digest differs from the candidate registry"
    );
    Ok(bundle)
}

fn pair_job_details(
    store: &Store,
    job_id: &str,
    artifact_root: &Path,
) -> Result<(TrainingJob, String, String, String, u64)> {
    let job = store.training_job(job_id)?;
    ensure!(
        job.state == TrainingJobState::Completed
            && job.spec.format_version == 2
            && job.spec.capability == NOESIS_PAIR_CAPABILITY
            && job.spec.role == "solver_critic_pair"
            && job.spec.trainer_id == NOESIS_ROLE_TRAINER_ID
            && job.spec.trainer_revision == NOESIS_ROLE_TRAINER_REVISION
            && job.spec.architecture_id == NOESIS_ROLE_ARCHITECTURE_ID
            && job.spec.architecture_revision == "2",
        "Only a completed pinned Solver→Critic pair job can register"
    );
    ensure!(
        matches!(
            job.spec.trainer_config.as_ref(),
            Some(TrainingJobConfig::NoesisSolverCriticPair { .. })
        ),
        "Training job does not contain a pair configuration"
    );
    let (pair_run_sha256, teacher_sha256) = match job.spec.trainer_config.as_ref().unwrap() {
        TrainingJobConfig::NoesisSolverCriticPair {
            pair_run_sha256,
            teacher_model_sha256,
            ..
        } => (pair_run_sha256.clone(), teacher_model_sha256.as_str()),
        _ => unreachable!(),
    };
    let trainer_sha256 = job
        .trainer_sha256
        .clone()
        .ok_or_else(|| anyhow::anyhow!("Pair job has no pinned trainer binary"))?;
    let result: TrainingResult = serde_json::from_value(crate::strict_json::value(
        job.result_json
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("Completed pair job has no result"))?
            .as_bytes(),
        training_jobs::MAX_JOB_RESULT_BYTES,
    )?)?;
    ensure!(
        result.evaluator_id == "noesis_roles.paired_test_ablation.v1"
            && result.metric_name == "learned_message_selected_success_rate"
            && result.held_out_examples > 0,
        "Pair job result does not match the paired evaluator contract"
    );
    let artifact = store.read_training_job_blob(&job, "artifact", artifact_root)?;
    ensure!(
        artifact.len() as u64 == result.artifact_bytes,
        "Pair artifact size differs from the completed job result"
    );
    let evaluation = store.read_training_job_blob(&job, "evaluation", artifact_root)?;
    let report: Value =
        crate::strict_json::value(&evaluation, training_jobs::MAX_JOB_RESULT_BYTES)?;
    let identity = report.get("dataset_identity");
    let train_instances = match job.spec.trainer_config.as_ref().unwrap() {
        TrainingJobConfig::NoesisSolverCriticPair {
            train_instances, ..
        } => *train_instances,
        _ => unreachable!(),
    };
    let expected_updates = u64::from(job.spec.max_epochs)
        .checked_mul(u64::from(train_instances))
        .and_then(|updates| updates.checked_mul(3))
        .ok_or_else(|| anyhow::anyhow!("Pair update count overflow"))?;
    ensure!(
        report.get("experiment").and_then(Value::as_str)
            == Some("jev_modular_noesis_solver_critic_pair_v1")
            && report.get("selected_role").and_then(Value::as_str) == Some("solver_critic_pair")
            && report.get("pair_run_sha256").and_then(Value::as_str)
                == Some(pair_run_sha256.as_str())
            && report.get("evaluator_independent").and_then(Value::as_bool) == Some(false)
            && report.get("trainer_sha256").and_then(Value::as_str)
                == Some(trainer_sha256.as_str())
            && report.get("optimizer_updates").and_then(Value::as_u64) == Some(expected_updates)
            && identity
                .and_then(|value| value.get("role"))
                .and_then(Value::as_str)
                == Some("solver_critic_pair")
            && identity
                .and_then(|value| value.get("seed"))
                .and_then(Value::as_u64)
                == Some(job.spec.seed)
            && identity
                .and_then(|value| value.get("dataset_sha256"))
                .and_then(Value::as_str)
                == Some(job.spec.dataset_sha256.as_str())
            && identity
                .and_then(|value| value.get("train_split_sha256"))
                .and_then(Value::as_str)
                == Some(job.spec.train_split_sha256.as_str())
            && identity
                .and_then(|value| value.get("validation_split_sha256"))
                .and_then(Value::as_str)
                == Some(job.spec.validation_split_sha256.as_str())
            && identity
                .and_then(|value| value.get("test_split_sha256"))
                .and_then(Value::as_str)
                == Some(job.spec.test_split_sha256.as_str())
            && identity
                .and_then(|value| value.get("teacher_model_sha256"))
                .and_then(Value::as_str)
                == Some(teacher_sha256),
        "Pair evaluation report does not match its durable training-job pins"
    );
    let bundle = validate_bundle(&artifact, &pair_run_sha256)?;
    ensure!(
        bundle.pair_contract_sha256.len() == 64,
        "Pair contract digest is malformed"
    );
    Ok((
        job,
        trainer_sha256,
        result.artifact_sha256,
        bundle.pair_contract_sha256,
        artifact.len() as u64,
    ))
}

fn candidate_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<NoesisPairCandidate> {
    Ok(NoesisPairCandidate {
        id: row.get(0)?,
        version: row.get(1)?,
        job_id: row.get(2)?,
        spec_sha256: row.get(3)?,
        trainer_sha256: row.get(4)?,
        artifact_sha256: row.get(5)?,
        artifact_bytes: row.get(6)?,
        pair_run_sha256: row.get(7)?,
        pair_contract_sha256: row.get(8)?,
        state: row.get(9)?,
        created: row.get(10)?,
    })
}

fn selection_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<NoesisPairCandidateSelection> {
    Ok(NoesisPairCandidateSelection {
        id: row.get(0)?,
        revision: row.get(1)?,
        action: row.get(2)?,
        candidate_id: row.get(3)?,
        candidate_version: row.get(4)?,
        artifact_sha256: row.get(5)?,
        previous_selection_id: row.get(6)?,
        rollback_target_selection_id: row.get(7)?,
        created: row.get(8)?,
    })
}

const SELECTION_COLUMNS: &str = "id,revision,action,candidate_id,candidate_version,artifact_sha256,previous_selection_id,rollback_target_selection_id,created";

impl Store {
    /// Validate a completed paired job and record its two roles plus contract
    /// as one immutable inactive object. This never selects or loads it.
    pub fn register_noesis_pair_candidate(
        &self,
        job_id: &str,
        artifact_root: &Path,
    ) -> Result<NoesisPairCandidate> {
        crate::security::authorize("human-cli", "model.register")?;
        let (job, trainer_sha256, artifact_sha256, pair_contract_sha256, artifact_bytes) =
            pair_job_details(self, job_id, artifact_root)?;
        let mut connection = self.lock()?;
        let tx = connection.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let duplicate: bool = tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM noesis_pair_candidates WHERE job_id=?1)",
            [&job.id],
            |row| row.get(0),
        )?;
        ensure!(!duplicate, "This pair job is already registered");
        let count: u64 =
            tx.query_row("SELECT count(*) FROM noesis_pair_candidates", [], |row| {
                row.get(0)
            })?;
        ensure!(
            count < MAX_PAIR_CANDIDATES as u64,
            "Noesis pair candidate capacity exhausted"
        );
        let version: u32 = tx.query_row(
            "SELECT coalesce(max(version),0)+1 FROM noesis_pair_candidates",
            [],
            |row| row.get(0),
        )?;
        ensure!(
            version <= 1_000_000,
            "Noesis pair candidate version limit reached"
        );
        let candidate = NoesisPairCandidate {
            id: Uuid::new_v4().to_string(),
            version,
            job_id: job.id,
            spec_sha256: job.spec_sha256,
            trainer_sha256,
            artifact_sha256,
            artifact_bytes,
            pair_run_sha256: match job.spec.trainer_config.as_ref().unwrap() {
                TrainingJobConfig::NoesisSolverCriticPair {
                    pair_run_sha256, ..
                } => pair_run_sha256.clone(),
                _ => unreachable!(),
            },
            pair_contract_sha256,
            state: "inactive".into(),
            created: super::now(),
        };
        tx.execute(
            "INSERT INTO noesis_pair_candidates(id,version,job_id,spec_sha256,trainer_sha256,artifact_kind,artifact_sha256,artifact_bytes,pair_run_sha256,pair_contract_sha256,state,created) VALUES(?1,?2,?3,?4,?5,'artifact',?6,?7,?8,?9,'inactive',?10)",
            params![candidate.id,candidate.version,candidate.job_id,candidate.spec_sha256,candidate.trainer_sha256,candidate.artifact_sha256,candidate.artifact_bytes,candidate.pair_run_sha256,candidate.pair_contract_sha256,candidate.created],
        )?;
        tx.execute(
            "INSERT INTO noesis_pair_candidate_events(candidate_id,kind,payload_json,created) VALUES(?1,'registered_inactive',?2,?3)",
            params![candidate.id,serde_json::to_string(&json!({"job_id":candidate.job_id,"state":"inactive","pair_run_sha256":candidate.pair_run_sha256,"pair_contract_sha256":candidate.pair_contract_sha256,"artifact_sha256":candidate.artifact_sha256}))?,candidate.created],
        )?;
        tx.commit()?;
        Ok(candidate)
    }

    pub fn noesis_pair_candidate(&self, id: &str) -> Result<NoesisPairCandidate> {
        crate::security::authorize("human-cli", "model.select")?;
        Uuid::parse_str(id)?;
        let db = self.lock()?;
        db.query_row(
            "SELECT id,version,job_id,spec_sha256,trainer_sha256,artifact_sha256,artifact_bytes,pair_run_sha256,pair_contract_sha256,state,created FROM noesis_pair_candidates WHERE id=?1",
            [id], candidate_from_row,
        )
        .optional()?
        .ok_or_else(|| anyhow::anyhow!("Unknown Noesis pair candidate"))
    }

    /// Resolve an exact pair candidate back to its validated role bundles and
    /// contract. The immutable registry row remains inactive; callers still
    /// need an explicit host-side approval before loading it into an Engine.
    pub fn noesis_pair_candidate_artifacts(
        &self,
        id: &str,
        expected_version: u32,
        expected_artifact_sha256: &str,
        artifact_root: &Path,
    ) -> Result<NoesisPairCandidateArtifacts> {
        crate::security::authorize("human-cli", "model.select")?;
        let candidate = self.noesis_pair_candidate(id)?;
        ensure!(
            candidate.state == "inactive"
                && candidate.version == expected_version
                && candidate.artifact_sha256 == expected_artifact_sha256,
            "Noesis pair selection pin does not match an inactive candidate"
        );
        let (job, trainer_sha256, checked_artifact_sha256, contract_sha256, artifact_bytes) =
            pair_job_details(self, &candidate.job_id, artifact_root)?;
        ensure!(
            candidate.spec_sha256 == job.spec_sha256
                && candidate.trainer_sha256 == trainer_sha256
                && candidate.artifact_sha256 == checked_artifact_sha256
                && candidate.pair_contract_sha256 == contract_sha256
                && candidate.artifact_bytes == artifact_bytes,
            "Noesis pair candidate no longer matches its validated training artifact"
        );
        let bytes = self.read_training_job_blob(&job, "artifact", artifact_root)?;
        validate_candidate_artifact_bundle(&candidate, &bytes)?;
        Ok(NoesisPairCandidateArtifacts {
            candidate,
            artifact_bundle: bytes,
        })
    }

    pub fn noesis_pair_candidates(&self) -> Result<Vec<NoesisPairCandidate>> {
        crate::security::authorize("human-cli", "model.select")?;
        let db = self.lock()?;
        let mut statement = db.prepare(
            "SELECT id,version,job_id,spec_sha256,trainer_sha256,artifact_sha256,artifact_bytes,pair_run_sha256,pair_contract_sha256,state,created FROM noesis_pair_candidates ORDER BY version DESC LIMIT 256",
        )?;
        let rows = statement
            .query_map([], candidate_from_row)?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    /// Append an operator-approved current pair pin. Selection is a durable
    /// startup choice; the candidate remains immutable and inactive.
    pub fn select_noesis_pair_candidate(
        &self,
        candidate_id: &str,
        candidate_version: u32,
        artifact_sha256: &str,
        expected_revision: u32,
        human_approve: bool,
        artifact_root: &Path,
    ) -> Result<NoesisPairCandidateSelection> {
        crate::security::authorize("human-cli", "model.select")?;
        ensure!(human_approve, "Noesis pair selection requires --approve");
        Uuid::parse_str(candidate_id)?;
        let candidate = self.noesis_pair_candidate(candidate_id)?;
        let (job, trainer_sha256, checked_artifact_sha256, contract_sha256, artifact_bytes) =
            pair_job_details(self, &candidate.job_id, artifact_root)?;
        ensure!(
            candidate.state == "inactive"
                && candidate.version == candidate_version
                && candidate.artifact_sha256 == artifact_sha256
                && candidate.spec_sha256 == job.spec_sha256
                && candidate.trainer_sha256 == trainer_sha256
                && candidate.artifact_sha256 == checked_artifact_sha256
                && candidate.pair_contract_sha256 == contract_sha256
                && candidate.artifact_bytes == artifact_bytes,
            "Noesis pair candidate no longer matches its validated training artifact"
        );
        let created = super::now();
        let mut connection = self.lock()?;
        let tx = connection.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let current: Option<(String, u32)> = tx
            .query_row(
                "SELECT id,revision FROM noesis_pair_candidate_selections ORDER BY revision DESC LIMIT 1",
                [],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()?;
        let (previous_selection_id, current_revision) = match current {
            Some((id, revision)) => (Some(id), revision),
            None => (None, 0),
        };
        ensure!(
            expected_revision == current_revision,
            "Noesis pair selection revision changed"
        );
        let exact_candidate: bool = tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM noesis_pair_candidates WHERE id=?1 AND version=?2 AND artifact_sha256=?3 AND state='inactive')",
            params![candidate.id, candidate.version, candidate.artifact_sha256],
            |row| row.get(0),
        )?;
        ensure!(
            exact_candidate,
            "Noesis pair candidate changed before selection"
        );
        let selection = NoesisPairCandidateSelection {
            id: Uuid::new_v4().to_string(),
            revision: current_revision
                .checked_add(1)
                .filter(|revision| *revision <= 1_000_000)
                .ok_or_else(|| anyhow::anyhow!("Noesis pair selection revision exhausted"))?,
            action: "select".into(),
            candidate_id: candidate.id,
            candidate_version: candidate.version,
            artifact_sha256: candidate.artifact_sha256,
            previous_selection_id,
            rollback_target_selection_id: None,
            created,
        };
        insert_pair_selection(&tx, &selection)?;
        tx.commit()?;
        drop(connection);
        self.noesis_pair_candidate_selection(&selection.id)
    }

    /// Append a new current pin to an earlier exact pair selection.
    pub fn rollback_noesis_pair_candidate_selection(
        &self,
        target_selection_id: &str,
        expected_revision: u32,
        human_approve: bool,
        artifact_root: &Path,
    ) -> Result<NoesisPairCandidateSelection> {
        crate::security::authorize("human-cli", "model.select")?;
        ensure!(human_approve, "Noesis pair rollback requires --approve");
        Uuid::parse_str(target_selection_id)?;
        let target = self.noesis_pair_candidate_selection(target_selection_id)?;
        let candidate = self.noesis_pair_candidate(&target.candidate_id)?;
        let (job, trainer_sha256, checked_artifact_sha256, contract_sha256, artifact_bytes) =
            pair_job_details(self, &candidate.job_id, artifact_root)?;
        ensure!(
            candidate.state == "inactive"
                && candidate.version == target.candidate_version
                && candidate.artifact_sha256 == target.artifact_sha256
                && candidate.spec_sha256 == job.spec_sha256
                && candidate.trainer_sha256 == trainer_sha256
                && candidate.artifact_sha256 == checked_artifact_sha256
                && candidate.pair_contract_sha256 == contract_sha256
                && candidate.artifact_bytes == artifact_bytes,
            "Noesis pair rollback target no longer matches its validated artifact"
        );
        let created = super::now();
        let mut connection = self.lock()?;
        let tx = connection.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let current: Option<(String, u32)> = tx
            .query_row(
                "SELECT id,revision FROM noesis_pair_candidate_selections ORDER BY revision DESC LIMIT 1",
                [],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()?;
        let (previous_selection_id, current_revision) = match current {
            Some((id, revision)) => (Some(id), revision),
            None => (None, 0),
        };
        ensure!(
            expected_revision == current_revision,
            "Noesis pair selection revision changed"
        );
        ensure!(
            target.revision < current_revision,
            "Noesis pair rollback target is not an earlier selection"
        );
        let selection = NoesisPairCandidateSelection {
            id: Uuid::new_v4().to_string(),
            revision: current_revision
                .checked_add(1)
                .filter(|revision| *revision <= 1_000_000)
                .ok_or_else(|| anyhow::anyhow!("Noesis pair selection revision exhausted"))?,
            action: "rollback".into(),
            candidate_id: target.candidate_id,
            candidate_version: target.candidate_version,
            artifact_sha256: target.artifact_sha256,
            previous_selection_id,
            rollback_target_selection_id: Some(target.id),
            created,
        };
        insert_pair_selection(&tx, &selection)?;
        tx.commit()?;
        drop(connection);
        self.noesis_pair_candidate_selection(&selection.id)
    }

    pub fn current_noesis_pair_candidate_selection(
        &self,
    ) -> Result<Option<NoesisPairCandidateSelection>> {
        crate::security::authorize("human-cli", "model.select")?;
        let db = self.lock()?;
        db.query_row(
            &format!("SELECT {SELECTION_COLUMNS} FROM noesis_pair_candidate_selections ORDER BY revision DESC LIMIT 1"),
            [], selection_from_row,
        ).optional().map_err(Into::into)
    }

    pub fn noesis_pair_candidate_selection_history(
        &self,
    ) -> Result<Vec<NoesisPairCandidateSelection>> {
        crate::security::authorize("human-cli", "model.select")?;
        let db = self.lock()?;
        let mut statement = db.prepare(&format!(
            "SELECT {SELECTION_COLUMNS} FROM noesis_pair_candidate_selections ORDER BY revision LIMIT 1024"
        ))?;
        let rows = statement
            .query_map([], selection_from_row)?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    pub fn noesis_pair_candidate_selection(
        &self,
        selection_id: &str,
    ) -> Result<NoesisPairCandidateSelection> {
        crate::security::authorize("human-cli", "model.select")?;
        Uuid::parse_str(selection_id)?;
        let db = self.lock()?;
        db.query_row(
            &format!(
                "SELECT {SELECTION_COLUMNS} FROM noesis_pair_candidate_selections WHERE id=?1"
            ),
            [selection_id],
            selection_from_row,
        )
        .optional()?
        .ok_or_else(|| anyhow::anyhow!("Unknown Noesis pair selection"))
    }
}

fn insert_pair_selection(
    tx: &rusqlite::Transaction<'_>,
    selection: &NoesisPairCandidateSelection,
) -> Result<()> {
    tx.execute(
        "INSERT INTO noesis_pair_candidate_selections(id,revision,action,candidate_id,candidate_version,artifact_sha256,previous_selection_id,rollback_target_selection_id,created) VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9)",
        params![selection.id, selection.revision, selection.action, selection.candidate_id, selection.candidate_version, selection.artifact_sha256, selection.previous_selection_id, selection.rollback_target_selection_id, selection.created],
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::sha256;
    use crate::store::training_jobs::{
        TrainingJobSpec, TrainingResult, NOESIS_PAIR_PARAMETER_COUNT,
    };
    use cogfabric_jev_model::modular_noesis::{
        encode_artifact_bundle, ModularNoesisManifest, ModularNoesisModel,
    };
    use cogfabric_jev_model::{checkpoint_bytes, cpu_device};

    fn pair_artifact(
        pair_run_sha256: &str,
        wrong_critic_role: bool,
        wrong_solver_schema: bool,
    ) -> Vec<u8> {
        let device = cpu_device();
        let solver = ModularNoesisModel::new(
            NoesisMechanism::Solver,
            crate::verification::maze4x4::OBSERVATION_WIDTH,
            crate::verification::maze4x4::CANDIDATE_WIDTH,
            24,
            12,
            crate::verification::maze4x4::OUTPUT_WIDTH,
            &device,
        )
        .unwrap();
        let critic_mechanism = if wrong_critic_role {
            NoesisMechanism::Explorer
        } else {
            NoesisMechanism::Critic
        };
        let critic = ModularNoesisModel::new(
            critic_mechanism,
            crate::verification::maze4x4::OBSERVATION_WIDTH,
            crate::verification::maze4x4::CANDIDATE_WIDTH,
            24,
            12,
            crate::verification::maze4x4::OUTPUT_WIDTH,
            &device,
        )
        .unwrap();
        let solver_checkpoint = checkpoint_bytes(&solver).unwrap();
        let critic_checkpoint = checkpoint_bytes(&critic).unwrap();
        let mut solver_manifest = ModularNoesisManifest::for_model(
            "pair-test-solver",
            NoesisMechanism::Solver,
            &solver,
            1,
            &solver_checkpoint,
        );
        solver_manifest.task_schema_id = (!wrong_solver_schema).then(|| {
            cogfabric_jev_model::modular_noesis::MODULAR_NOESIS_MAZE4X4_SOLVER_SCHEMA_ID.into()
        });
        let critic_manifest = ModularNoesisManifest::for_model(
            "pair-test-critic",
            critic_mechanism,
            &critic,
            1,
            &critic_checkpoint,
        );
        let contract = ModularNoesisPairContract::solver_to_critic(
            &solver_manifest,
            &critic_manifest,
            pair_run_sha256,
        );
        let (contract_json, contract_sha256) = match contract {
            Ok(contract) => (
                contract.to_json_bytes().unwrap(),
                contract.contract_sha256().unwrap(),
            ),
            Err(_) => (b"{}".to_vec(), "0".repeat(64)),
        };
        serde_json::to_vec(&PairArtifactBundle {
            format_version: 1,
            pair_run_sha256: pair_run_sha256.into(),
            solver_artifact_bundle: encode_artifact_bundle(
                &solver_manifest.to_json_bytes().unwrap(),
                &solver_checkpoint,
            )
            .unwrap(),
            critic_artifact_bundle: encode_artifact_bundle(
                &critic_manifest.to_json_bytes().unwrap(),
                &critic_checkpoint,
            )
            .unwrap(),
            pair_contract_json: contract_json,
            pair_contract_sha256: contract_sha256,
        })
        .unwrap()
    }

    fn completed_pair_job(
        wrong_critic_role: bool,
        wrong_solver_schema: bool,
    ) -> (Store, TrainingJob, std::path::PathBuf) {
        let store = Store::in_memory().unwrap();
        let root = std::env::temp_dir().join(format!("cgf-pair-candidate-{}", Uuid::new_v4()));
        let runner_root = root.join("runners");
        let artifact_root = root.join("artifacts");
        use std::os::unix::fs::DirBuilderExt;
        std::fs::DirBuilder::new()
            .mode(0o700)
            .recursive(true)
            .create(&runner_root)
            .unwrap();
        std::fs::DirBuilder::new()
            .mode(0o700)
            .recursive(true)
            .create(&artifact_root)
            .unwrap();
        let runner = store
            .register_training_runner(
                NOESIS_ROLE_TRAINER_ID,
                NOESIS_ROLE_TRAINER_REVISION,
                b"\x7fELF-reviewed-pair-runner",
                &runner_root,
            )
            .unwrap();
        let pair_run_sha256 = sha256(b"pair-run");
        let teacher_sha256 = sha256(b"teacher");
        let job = store
            .create_training_job(TrainingJobSpec {
                format_version: 2,
                capability: NOESIS_PAIR_CAPABILITY.into(),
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
                    pair_run_sha256: pair_run_sha256.clone(),
                    teacher_model_sha256: teacher_sha256.clone(),
                }),
                dataset_sha256: sha256(b"dataset"),
                train_split_sha256: sha256(b"train"),
                validation_split_sha256: sha256(b"validation"),
                test_split_sha256: sha256(b"test"),
                source: "fixture".into(),
                license: "CC0".into(),
                seed: 7,
                max_epochs: 1,
                max_updates: 24,
                max_trainable_parameters: NOESIS_PAIR_PARAMETER_COUNT,
                max_wall_seconds: 30,
                max_cuda_vram_bytes: 0,
            })
            .unwrap();
        let running = store
            .start_training_job_with_runner(&job.id, job.revision, &runner.sha256)
            .unwrap();
        let artifact = pair_artifact(&pair_run_sha256, wrong_critic_role, wrong_solver_schema);
        let evaluation = serde_json::to_vec(&json!({
            "evaluator_id":"noesis_roles.paired_test_ablation.v1",
            "held_out_examples":4,
            "metric_name":"learned_message_selected_success_rate",
            "metric_value":0.25,
            "experiment":"jev_modular_noesis_solver_critic_pair_v1",
            "selected_role":"solver_critic_pair",
            "pair_run_sha256":pair_run_sha256,
            "evaluator_independent":false,
            "trainer_sha256":runner.sha256,
            "optimizer_updates":24,
            "dataset_identity":{
                "role":"solver_critic_pair","seed":7,"dataset_sha256":sha256(b"dataset"),
                "train_split_sha256":sha256(b"train"),
                "validation_split_sha256":sha256(b"validation"),
                "test_split_sha256":sha256(b"test"),"teacher_model_sha256":teacher_sha256
            }
        }))
        .unwrap();
        let result = TrainingResult {
            artifact_sha256: sha256(&artifact),
            artifact_bytes: artifact.len() as u64,
            evaluation_sha256: sha256(&evaluation),
            evaluation_bytes: evaluation.len() as u64,
            evaluator_id: "noesis_roles.paired_test_ablation.v1".into(),
            held_out_examples: 4,
            metric_name: "learned_message_selected_success_rate".into(),
            metric_value: 0.25,
        };
        let completed = store
            .finish_executed_training_job(
                &job.id,
                running.revision,
                result,
                &artifact,
                &evaluation,
                &artifact_root,
            )
            .unwrap();
        (store, completed, artifact_root)
    }

    #[test]
    fn pair_candidate_registration_is_atomic_inactive_and_pinned_to_one_completed_job() {
        let (store, job, artifact_root) = completed_pair_job(false, false);
        let candidate = store
            .register_noesis_pair_candidate(&job.id, &artifact_root)
            .unwrap();
        assert_eq!(candidate.state, "inactive");
        assert_eq!(candidate.version, 1);
        assert_eq!(candidate.job_id, job.id);
        assert_eq!(
            candidate.artifact_sha256,
            sha256(
                &store
                    .read_training_job_blob(&job, "artifact", &artifact_root)
                    .unwrap()
            )
        );
        assert_eq!(
            candidate.pair_run_sha256,
            match job.spec.trainer_config.as_ref().unwrap() {
                TrainingJobConfig::NoesisSolverCriticPair {
                    pair_run_sha256, ..
                } => pair_run_sha256.clone(),
                _ => unreachable!(),
            }
        );
        assert_eq!(
            store.noesis_pair_candidates().unwrap(),
            vec![candidate.clone()]
        );
        assert!(store
            .lock()
            .unwrap()
            .execute(
                "UPDATE noesis_pair_candidates SET state='active' WHERE id=?1",
                [&candidate.id],
            )
            .is_err());
        assert!(store
            .lock()
            .unwrap()
            .execute(
                "DELETE FROM noesis_pair_candidates WHERE id=?1",
                [&candidate.id],
            )
            .is_err());
        assert!(store
            .register_noesis_pair_candidate(&job.id, &artifact_root)
            .is_err());
        std::fs::remove_dir_all(artifact_root.parent().unwrap()).unwrap();
    }

    #[test]
    fn pair_candidate_registration_rejects_mixed_role_bundle_without_writing_a_row() {
        let (store, job, artifact_root) = completed_pair_job(true, false);
        assert!(store
            .register_noesis_pair_candidate(&job.id, &artifact_root)
            .is_err());
        assert!(store.noesis_pair_candidates().unwrap().is_empty());
        std::fs::remove_dir_all(artifact_root.parent().unwrap()).unwrap();
    }

    #[test]
    fn pair_candidate_registration_rejects_wrong_solver_task_schema() {
        let (store, job, artifact_root) = completed_pair_job(false, true);
        assert!(store
            .register_noesis_pair_candidate(&job.id, &artifact_root)
            .is_err());
        assert!(store.noesis_pair_candidates().unwrap().is_empty());
        std::fs::remove_dir_all(artifact_root.parent().unwrap()).unwrap();
    }

    #[test]
    fn pair_selection_is_versioned_immutable_and_supports_authorized_rollback() {
        let (store, job, artifact_root) = completed_pair_job(false, false);
        let candidate = store
            .register_noesis_pair_candidate(&job.id, &artifact_root)
            .unwrap();
        let first = store
            .select_noesis_pair_candidate(
                &candidate.id,
                candidate.version,
                &candidate.artifact_sha256,
                0,
                true,
                &artifact_root,
            )
            .unwrap();
        assert_eq!(first.revision, 1);
        assert!(store
            .select_noesis_pair_candidate(
                &candidate.id,
                candidate.version,
                &candidate.artifact_sha256,
                0,
                true,
                &artifact_root,
            )
            .is_err());
        let second = store
            .select_noesis_pair_candidate(
                &candidate.id,
                candidate.version,
                &candidate.artifact_sha256,
                1,
                true,
                &artifact_root,
            )
            .unwrap();
        assert_eq!(
            second.previous_selection_id.as_deref(),
            Some(first.id.as_str())
        );
        let rollback = store
            .rollback_noesis_pair_candidate_selection(&first.id, 2, true, &artifact_root)
            .unwrap();
        assert_eq!(rollback.revision, 3);
        assert_eq!(rollback.action, "rollback");
        assert_eq!(
            rollback.rollback_target_selection_id.as_deref(),
            Some(first.id.as_str())
        );
        assert_eq!(
            store.current_noesis_pair_candidate_selection().unwrap(),
            Some(rollback.clone())
        );
        assert_eq!(
            store
                .noesis_pair_candidate_selection_history()
                .unwrap()
                .len(),
            3
        );
        assert!(store
            .lock()
            .unwrap()
            .execute(
                "UPDATE noesis_pair_candidate_selections SET action='select' WHERE id=?1",
                [&rollback.id],
            )
            .is_err());
        std::fs::remove_dir_all(artifact_root.parent().unwrap()).unwrap();
    }

    #[test]
    fn selected_pair_loads_both_roles_and_rejects_a_different_contract() {
        let (store, job, artifact_root) = completed_pair_job(false, false);
        let candidate = store
            .register_noesis_pair_candidate(&job.id, &artifact_root)
            .unwrap();
        store
            .select_noesis_pair_candidate(
                &candidate.id,
                candidate.version,
                &candidate.artifact_sha256,
                0,
                true,
                &artifact_root,
            )
            .unwrap();
        let artifacts = store
            .noesis_pair_candidate_artifacts(
                &candidate.id,
                candidate.version,
                &candidate.artifact_sha256,
                &artifact_root,
            )
            .unwrap();
        let candidate = artifacts.candidate;
        let pair_bundle =
            validate_candidate_artifact_bundle(&candidate, &artifacts.artifact_bundle).unwrap();
        let contract =
            ModularNoesisPairContract::from_json_bytes(&pair_bundle.pair_contract_json).unwrap();
        let engine = crate::engine::Engine::new(
            crate::config::Config::default(),
            std::sync::Arc::new(store),
        )
        .with_registered_modular_noesis_pair_candidate(
            &candidate,
            artifacts.artifact_bundle.clone(),
            true,
        )
        .unwrap();
        assert_eq!(
            engine
                .validate_modular_noesis_pair_contract(&contract)
                .unwrap(),
            candidate.pair_contract_sha256
        );

        let mut mismatched = contract;
        mismatched.pair_training_run_sha256 = sha256(b"different-run");
        assert!(engine
            .validate_modular_noesis_pair_contract(&mismatched)
            .is_err());
        assert!(
            crate::engine::Engine::new(
                crate::config::Config::default(),
                std::sync::Arc::new(Store::in_memory().unwrap()),
            )
            .with_registered_modular_noesis_pair_candidate(
                &candidate,
                artifacts.artifact_bundle,
                false,
            )
            .is_err()
        );
        std::fs::remove_dir_all(artifact_root.parent().unwrap()).unwrap();
    }

    #[test]
    fn schema_twenty_migrates_pair_candidate_tables_and_selections_transactionally() {
        let root = std::env::temp_dir().join(format!("cgf-pair-migration-{}", Uuid::new_v4()));
        use std::os::unix::fs::DirBuilderExt;
        std::fs::DirBuilder::new()
            .mode(0o700)
            .create(&root)
            .unwrap();
        let path = root.join("fabric.sqlite3");
        drop(Store::open(&path).unwrap());
        let db = rusqlite::Connection::open(&path).unwrap();
        crate::store::drop_pair_candidate_schema_for_migration_fixture(&db).unwrap();
        db.execute_batch("PRAGMA user_version=20;").unwrap();
        drop(db);
        drop(Store::open(&path).unwrap());
        let db = rusqlite::Connection::open(&path).unwrap();
        assert_eq!(
            db.pragma_query_value(None, "user_version", |row| row.get::<_, i64>(0))
                .unwrap(),
            22
        );
        let table_exists: bool = db.query_row(
            "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type='table' AND name='noesis_pair_candidates')",
            [],
            |row| row.get(0),
        ).unwrap();
        assert!(table_exists);
        let selection_table_exists: bool = db.query_row(
            "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type='table' AND name='noesis_pair_candidate_selections')",
            [],
            |row| row.get(0),
        ).unwrap();
        assert!(selection_table_exists);
        drop(db);
        std::fs::remove_dir_all(root).unwrap();
    }
}
