//! Immutable, repository-disjoint episode snapshots for durable joint training.

use super::{sha256, Store};
use crate::store::developer_episode_bindings::EligibleVerifiedDeveloperExperienceCursor;
use crate::store::training_jobs::{
    self, TrainingJob, TrainingJobConfig, TrainingJobSpec, TrainingJobState,
};
use anyhow::{ensure, Context, Result};
use rusqlite::{params, OptionalExtension};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

pub const MAX_EPISODE_SPLIT_BYTES: usize = 64 * 1024 * 1024;
pub const MAX_SPLIT_MANIFEST_BYTES: usize = 1024 * 1024;

fn valid_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

#[derive(Clone, Debug)]
pub struct JointDeveloperEpisodeSplits {
    pub train: Vec<u8>,
    pub validation: Vec<u8>,
    pub test: Vec<u8>,
    pub manifest: Vec<u8>,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct StoredJointDeveloperEpisodeDataset {
    pub job_id: String,
    pub train_sha256: String,
    pub validation_sha256: String,
    pub test_sha256: String,
    pub manifest_sha256: String,
    pub train_episodes: u32,
    pub validation_episodes: u32,
    pub test_episodes: u32,
    pub repository_counts: BTreeMap<String, u32>,
    pub bytes: u64,
}

struct ValidatedEpisodeDataset {
    train_sha256: String,
    validation_sha256: String,
    test_sha256: String,
    manifest_sha256: String,
    train_episodes: u32,
    validation_episodes: u32,
    test_episodes: u32,
    repository_counts: BTreeMap<String, u32>,
    bytes: u64,
}

impl ValidatedEpisodeDataset {
    fn stored(&self, job_id: &str) -> StoredJointDeveloperEpisodeDataset {
        StoredJointDeveloperEpisodeDataset {
            job_id: job_id.to_owned(),
            train_sha256: self.train_sha256.clone(),
            validation_sha256: self.validation_sha256.clone(),
            test_sha256: self.test_sha256.clone(),
            manifest_sha256: self.manifest_sha256.clone(),
            train_episodes: self.train_episodes,
            validation_episodes: self.validation_episodes,
            test_episodes: self.test_episodes,
            repository_counts: self.repository_counts.clone(),
            bytes: self.bytes,
        }
    }
}

fn validate_episode_dataset(
    spec: &TrainingJobSpec,
    splits: &JointDeveloperEpisodeSplits,
) -> Result<ValidatedEpisodeDataset> {
    spec.validate()?;
    let Some(TrainingJobConfig::JointDeveloperEpisodes {
        train_episodes,
        validation_episodes,
        test_episodes,
        ..
    }) = spec.trainer_config.as_ref()
    else {
        anyhow::bail!("Training job is not configured for joint developer episodes")
    };
    let (train_count, train_repos) = validate_split(&splits.train, "train")?;
    let (validation_count, validation_repos) = validate_split(&splits.validation, "validation")?;
    let (test_count, test_repos) = validate_split(&splits.test, "test")?;
    ensure!(
        train_count == *train_episodes as usize
            && validation_count == *validation_episodes as usize
            && test_count == *test_episodes as usize,
        "Prepared episode counts do not match the immutable training job"
    );
    ensure!(
        train_repos.is_disjoint(&validation_repos)
            && train_repos.is_disjoint(&test_repos)
            && validation_repos.is_disjoint(&test_repos),
        "Repository families overlap across prepared episode splits"
    );
    let manifest: Value = crate::strict_json::value(&splits.manifest, MAX_SPLIT_MANIFEST_BYTES)?;
    let train_sha256 = sha256(&splits.train);
    let validation_sha256 = sha256(&splits.validation);
    let test_sha256 = sha256(&splits.test);
    let manifest_sha256 = sha256(&splits.manifest);
    ensure!(
        manifest_sha256 == spec.dataset_sha256,
        "Split manifest hash does not match the job dataset identity"
    );
    ensure!(
        manifest.get("format_version").and_then(Value::as_u64) == Some(1)
            && manifest.get("train_sha256").and_then(Value::as_str) == Some(train_sha256.as_str())
            && manifest.get("validation_sha256").and_then(Value::as_str)
                == Some(validation_sha256.as_str())
            && manifest.get("test_sha256").and_then(Value::as_str) == Some(test_sha256.as_str()),
        "Split manifest does not bind the exact episode files"
    );
    ensure!(
        manifest
            .get("episode_counts")
            .and_then(|counts| counts.get("train"))
            .and_then(Value::as_u64)
            == Some(train_count as u64)
            && manifest
                .get("episode_counts")
                .and_then(|counts| counts.get("validation"))
                .and_then(Value::as_u64)
                == Some(validation_count as u64)
            && manifest
                .get("episode_counts")
                .and_then(|counts| counts.get("test"))
                .and_then(Value::as_u64)
                == Some(test_count as u64),
        "Split manifest episode counts do not match attached data"
    );
    ensure!(
        train_sha256 == spec.train_split_sha256
            && validation_sha256 == spec.validation_split_sha256
            && test_sha256 == spec.test_split_sha256,
        "Prepared split file hash does not match the immutable training job"
    );
    validate_manifest_assignments(&manifest, &train_repos, &validation_repos, &test_repos)?;
    let bytes = u64::try_from(
        splits
            .train
            .len()
            .checked_add(splits.validation.len())
            .and_then(|value| value.checked_add(splits.test.len()))
            .and_then(|value| value.checked_add(splits.manifest.len()))
            .context("Episode split byte count overflow")?,
    )?;
    Ok(ValidatedEpisodeDataset {
        train_sha256,
        validation_sha256,
        test_sha256,
        manifest_sha256,
        train_episodes: u32::try_from(train_count)?,
        validation_episodes: u32::try_from(validation_count)?,
        test_episodes: u32::try_from(test_count)?,
        repository_counts: BTreeMap::from([
            ("train".to_owned(), u32::try_from(train_repos.len())?),
            (
                "validation".to_owned(),
                u32::try_from(validation_repos.len())?,
            ),
            ("test".to_owned(), u32::try_from(test_repos.len())?),
        ]),
        bytes,
    })
}

fn insert_episode_dataset(
    tx: &rusqlite::Transaction<'_>,
    job_id: &str,
    splits: &JointDeveloperEpisodeSplits,
    validated: &ValidatedEpisodeDataset,
) -> Result<()> {
    tx.execute(
        "INSERT INTO joint_developer_episode_datasets(job_id,train_json,validation_json,test_json,manifest_json,train_sha256,validation_sha256,test_sha256,manifest_sha256,train_episodes,validation_episodes,test_episodes,repository_counts_json,created) VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14)",
        params![
            job_id,
            splits.train,
            splits.validation,
            splits.test,
            splits.manifest,
            validated.train_sha256,
            validated.validation_sha256,
            validated.test_sha256,
            validated.manifest_sha256,
            validated.train_episodes,
            validated.validation_episodes,
            validated.test_episodes,
            serde_json::to_string(&validated.repository_counts)?,
            super::now(),
        ],
    )?;
    Ok(())
}

fn existing_job_with_exact_dataset(
    tx: &rusqlite::Transaction<'_>,
    spec_json: &str,
    spec_sha256: &str,
    splits: &JointDeveloperEpisodeSplits,
) -> Result<Option<TrainingJob>> {
    let mut statement =
        tx.prepare("SELECT id,spec_json FROM training_jobs WHERE spec_sha256=?1")?;
    let rows = statement
        .query_map([spec_sha256], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    drop(statement);
    if rows.is_empty() {
        return Ok(None);
    }
    ensure!(
        rows.len() == 1 && rows[0].1 == spec_json,
        "An ambiguous or conflicting training job already uses this exact specification hash"
    );
    let job_id = &rows[0].0;
    type EpisodeSplitBytesRow = (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>);
    let existing: Option<EpisodeSplitBytesRow> = tx
        .query_row(
            "SELECT train_json,validation_json,test_json,manifest_json FROM joint_developer_episode_datasets WHERE job_id=?1",
            [job_id],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
        )
        .optional()?;
    let Some(existing) = existing else {
        anyhow::bail!("An incomplete matching training job already exists")
    };
    ensure!(
        existing.0 == splits.train
            && existing.1 == splits.validation
            && existing.2 == splits.test
            && existing.3 == splits.manifest,
        "A training job with the same specification has different episode bytes"
    );
    training_jobs::read_job(tx, job_id)
}

impl Store {
    /// Create a queued joint developer job and attach its immutable episode
    /// splits in one transaction. Repeating the exact serialized job spec and
    /// split bytes returns the original job; a conflicting or incomplete
    /// matching job is refused. The supplied profile carries the caller's
    /// bounded training approval, while candidate selection remains separate.
    pub fn create_joint_developer_training_job_with_episode_splits(
        &self,
        spec: TrainingJobSpec,
        splits: JointDeveloperEpisodeSplits,
    ) -> Result<(TrainingJob, StoredJointDeveloperEpisodeDataset)> {
        crate::security::authorize("human-cli", "training.job.manage")?;
        let validated = validate_episode_dataset(&spec, &splits)?;
        let spec_json = serde_json::to_string(&spec)?;
        ensure!(
            spec_json.len() <= training_jobs::MAX_JOB_SPEC_BYTES,
            "Training job specification exceeds its storage bound"
        );
        let spec_sha256 = sha256(spec_json.as_bytes());

        let mut connection = self.lock()?;
        let tx = connection.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        if let Some(job) = existing_job_with_exact_dataset(&tx, &spec_json, &spec_sha256, &splits)?
        {
            tx.commit()?;
            let stored = validated.stored(&job.id);
            return Ok((job, stored));
        }

        let count: u64 =
            tx.query_row("SELECT count(*) FROM training_jobs", [], |row| row.get(0))?;
        ensure!(
            count < training_jobs::MAX_TRAINING_JOBS,
            "Training job capacity exhausted"
        );
        if let Some(TrainingJobConfig::JointDeveloperEpisodes {
            dimensions,
            pretraining_parent: Some(pin),
            ..
        }) = spec.trainer_config.as_ref()
        {
            training_jobs::validate_pretraining_parent_tx(&tx, &spec, dimensions, pin)?;
        }
        let job_id = uuid::Uuid::new_v4().to_string();
        let timestamp = super::now();
        tx.execute(
            "INSERT INTO training_jobs(id,format_version,spec_json,spec_sha256,state,revision,created,updated) VALUES(?1,1,?2,?3,'queued',0,?4,?4)",
            params![job_id, spec_json, spec_sha256, timestamp],
        )?;
        training_jobs::insert_event(
            &tx,
            &job_id,
            0,
            "created",
            serde_json::json!({
                "spec_sha256":spec_sha256,
                "permissions_granted":false,
                "automatic_promotion":false,
                "episode_splits_attached":true,
            }),
            timestamp,
        )?;
        insert_episode_dataset(&tx, &job_id, &splits, &validated)?;
        let job = training_jobs::read_job(&tx, &job_id)?
            .context("New joint developer training job disappeared")?;
        tx.commit()?;
        Ok((job, validated.stored(&job_id)))
    }

    /// Create or recover one queued job while atomically committing the exact
    /// cohort cursor. A concurrent watcher retry returns the already-pinned
    /// job only when both the exact cursor and dataset identity match.
    pub fn create_joint_developer_training_job_with_episode_splits_and_watermark(
        &self,
        spec: TrainingJobSpec,
        splits: JointDeveloperEpisodeSplits,
        profile_sha256: &str,
        expected_cursor: Option<&EligibleVerifiedDeveloperExperienceCursor>,
        next_cursor: &EligibleVerifiedDeveloperExperienceCursor,
    ) -> Result<(TrainingJob, StoredJointDeveloperEpisodeDataset, bool)> {
        crate::security::authorize("human-cli", "training.job.manage")?;
        ensure!(
            valid_sha256(profile_sha256),
            "Episode assembly profile must be lowercase SHA-256"
        );
        uuid::Uuid::parse_str(&next_cursor.binding_id)?;
        ensure!(
            next_cursor.created.is_finite(),
            "Episode assembly cursor timestamp must be finite"
        );
        if let Some(expected) = expected_cursor {
            uuid::Uuid::parse_str(&expected.binding_id)?;
            ensure!(
                expected.created.is_finite(),
                "Invalid expected assembly cursor"
            );
            ensure!(
                (next_cursor.created, next_cursor.binding_id.as_str())
                    > (expected.created, expected.binding_id.as_str()),
                "Episode assembly cursor must advance monotonically"
            );
        }

        let validated = validate_episode_dataset(&spec, &splits)?;
        let spec_json = serde_json::to_string(&spec)?;
        ensure!(
            spec_json.len() <= training_jobs::MAX_JOB_SPEC_BYTES,
            "Training job specification exceeds its storage bound"
        );
        let spec_sha256 = sha256(spec_json.as_bytes());

        let mut connection = self.lock()?;
        let tx = connection.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let current: Option<(u32, f64, String)> = tx
            .query_row(
                "SELECT generation,cursor_created,cursor_binding_id FROM developer_episode_assembly_watermarks WHERE profile_sha256=?1 ORDER BY generation DESC LIMIT 1",
                [profile_sha256],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .optional()?;
        let current_cursor = current.as_ref().map(|(_, created, binding_id)| {
            EligibleVerifiedDeveloperExperienceCursor {
                created: *created,
                binding_id: binding_id.clone(),
            }
        });
        if current_cursor.as_ref() != expected_cursor {
            // A second watcher may have committed this same cohort while the
            // current process was converting it. Recover the exact receipt;
            // never move the cursor backward or accept different bytes.
            let committed: Option<(String, String, String)> = tx
                .query_row(
                    "SELECT job_id,spec_sha256,dataset_sha256 FROM developer_episode_assembly_watermarks WHERE profile_sha256=?1 AND cursor_created=?2 AND cursor_binding_id=?3",
                    params![profile_sha256,next_cursor.created,next_cursor.binding_id],
                    |row| Ok((row.get(0)?,row.get(1)?,row.get(2)?)),
                )
                .optional()?;
            if let Some((job_id, committed_spec_sha256, committed_dataset_sha256)) = committed {
                ensure!(
                    committed_spec_sha256 == spec_sha256
                        && committed_dataset_sha256 == validated.manifest_sha256,
                    "A committed cohort cursor is pinned to different training data"
                );
                let job = existing_job_with_exact_dataset(&tx, &spec_json, &spec_sha256, &splits)?
                    .context("Committed cohort watermark has no matching queued job snapshot")?;
                ensure!(
                    job.id == job_id,
                    "Committed cohort watermark references a different training job"
                );
                tx.commit()?;
                return Ok((job, validated.stored(&job_id), false));
            }
            anyhow::bail!("Episode assembly watermark changed; reload the committed cursor")
        }

        let generation = current
            .as_ref()
            .map_or(1, |(generation, _, _)| generation.saturating_add(1));
        ensure!(
            generation <= 1_000_000,
            "Episode assembly watermark generation capacity exhausted"
        );
        let (job, created) = if let Some(job) =
            existing_job_with_exact_dataset(&tx, &spec_json, &spec_sha256, &splits)?
        {
            (job, false)
        } else {
            let count: u64 =
                tx.query_row("SELECT count(*) FROM training_jobs", [], |row| row.get(0))?;
            ensure!(
                count < training_jobs::MAX_TRAINING_JOBS,
                "Training job capacity exhausted"
            );
            if let Some(TrainingJobConfig::JointDeveloperEpisodes {
                dimensions,
                pretraining_parent: Some(pin),
                ..
            }) = spec.trainer_config.as_ref()
            {
                training_jobs::validate_pretraining_parent_tx(&tx, &spec, dimensions, pin)?;
            }
            let job_id = uuid::Uuid::new_v4().to_string();
            let timestamp = super::now();
            tx.execute(
                "INSERT INTO training_jobs(id,format_version,spec_json,spec_sha256,state,revision,created,updated) VALUES(?1,1,?2,?3,'queued',0,?4,?4)",
                params![job_id, spec_json, spec_sha256, timestamp],
            )?;
            training_jobs::insert_event(
                &tx,
                &job_id,
                0,
                "created",
                serde_json::json!({
                    "spec_sha256":spec_sha256,
                    "permissions_granted":false,
                    "automatic_promotion":false,
                    "episode_splits_attached":true,
                    "assembly_watermark_profile_sha256":profile_sha256,
                    "assembly_watermark_generation":generation
                }),
                timestamp,
            )?;
            insert_episode_dataset(&tx, &job_id, &splits, &validated)?;
            let job = training_jobs::read_job(&tx, &job_id)?
                .context("New joint developer training job disappeared")?;
            (job, true)
        };
        tx.execute(
            "INSERT INTO developer_episode_assembly_watermarks(profile_sha256,generation,cursor_created,cursor_binding_id,job_id,spec_sha256,dataset_sha256,created) VALUES(?1,?2,?3,?4,?5,?6,?7,?8)",
            params![profile_sha256,generation,next_cursor.created,next_cursor.binding_id,job.id,spec_sha256,validated.manifest_sha256,super::now()],
        )?;
        tx.commit()?;
        Ok((job.clone(), validated.stored(&job.id), created))
    }

    /// Attach exact prepared split bytes to an immutable queued developer job.
    /// The manifest hash is the job's `dataset_sha256` identity.
    pub fn attach_joint_developer_episode_splits(
        &self,
        job_id: &str,
        expected_revision: u32,
        splits: JointDeveloperEpisodeSplits,
    ) -> Result<StoredJointDeveloperEpisodeDataset> {
        crate::security::authorize("human-cli", "training.job.manage")?;
        uuid::Uuid::parse_str(job_id)?;
        let job = self.training_job(job_id)?;
        ensure!(
            job.revision == expected_revision && job.state == TrainingJobState::Queued,
            "Episode splits may only be attached to the expected queued training job"
        );
        let validated = validate_episode_dataset(&job.spec, &splits)?;
        let mut connection = self.lock()?;
        let tx = connection.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let current: (u32, String) = tx
            .query_row(
                "SELECT revision,state FROM training_jobs WHERE id=?1",
                [job_id],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()?
            .context("Training job disappeared before dataset attachment")?;
        ensure!(
            current.0 == expected_revision && current.1 == "queued",
            "Training job changed before episode splits were attached"
        );
        insert_episode_dataset(&tx, job_id, &splits, &validated)?;
        tx.commit()?;
        Ok(validated.stored(job_id))
    }

    /// Read and revalidate the immutable dataset snapshot before execution.
    pub fn joint_developer_episode_splits(
        &self,
        job_id: &str,
    ) -> Result<JointDeveloperEpisodeSplits> {
        crate::security::authorize("human-cli", "training.job.manage")?;
        uuid::Uuid::parse_str(job_id)?;
        let job = self.training_job(job_id)?;
        ensure!(
            matches!(
                job.spec.trainer_config,
                Some(TrainingJobConfig::JointDeveloperEpisodes { .. })
            ),
            "Training job is not configured for joint developer episodes"
        );
        let db = self.lock()?;
        type StoredEpisodeSplitRow = (
            Vec<u8>,
            Vec<u8>,
            Vec<u8>,
            Vec<u8>,
            String,
            String,
            String,
            String,
        );
        let row: StoredEpisodeSplitRow = db
            .query_row(
                "SELECT train_json,validation_json,test_json,manifest_json,train_sha256,validation_sha256,test_sha256,manifest_sha256 FROM joint_developer_episode_datasets WHERE job_id=?1",
                [job_id],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?, row.get(4)?, row.get(5)?, row.get(6)?, row.get(7)?)),
            )
            .optional()?
            .ok_or_else(|| anyhow::anyhow!("Joint developer job has no durable episode splits"))?;
        let splits = JointDeveloperEpisodeSplits {
            train: row.0,
            validation: row.1,
            test: row.2,
            manifest: row.3,
        };
        ensure!(
            sha256(&splits.train) == row.4
                && row.4 == job.spec.train_split_sha256
                && sha256(&splits.validation) == row.5
                && row.5 == job.spec.validation_split_sha256
                && sha256(&splits.test) == row.6
                && row.6 == job.spec.test_split_sha256
                && sha256(&splits.manifest) == row.7
                && row.7 == job.spec.dataset_sha256,
            "Durable joint developer dataset integrity check failed"
        );
        Ok(splits)
    }
}

fn validate_split(bytes: &[u8], name: &str) -> Result<(usize, BTreeSet<String>)> {
    ensure!(
        !bytes.is_empty() && bytes.len() <= MAX_EPISODE_SPLIT_BYTES,
        "{name} episode split is empty or exceeds its byte limit"
    );
    let value = crate::strict_json::value(bytes, MAX_EPISODE_SPLIT_BYTES)?;
    ensure!(
        matches!(
            value.get("schema_version").and_then(Value::as_u64),
            Some(1..=3)
        ),
        "{name} episode split has an unsupported schema version"
    );
    let episodes = value
        .get("episodes")
        .and_then(Value::as_array)
        .context("Episode split has no episodes array")?;
    ensure!(
        !episodes.is_empty() && episodes.len() <= 10_000,
        "{name} episode count is invalid"
    );
    let mut repositories = BTreeSet::new();
    for episode in episodes {
        let repository_id = episode
            .get("repository")
            .and_then(|repository| repository.get("repository_id"))
            .and_then(Value::as_str)
            .context("Episode is missing repository-family identity")?;
        ensure!(
            !repository_id.is_empty()
                && repository_id.len() <= 256
                && !repository_id.chars().any(char::is_control),
            "Episode repository-family identity is invalid"
        );
        repositories.insert(repository_id.to_owned());
    }
    Ok((episodes.len(), repositories))
}

fn validate_manifest_assignments(
    manifest: &Value,
    train: &BTreeSet<String>,
    validation: &BTreeSet<String>,
    test: &BTreeSet<String>,
) -> Result<()> {
    let counts = manifest
        .get("repository_counts")
        .and_then(Value::as_object)
        .context("Split manifest has no repository counts")?;
    ensure!(
        counts.get("train").and_then(Value::as_u64) == Some(train.len() as u64)
            && counts.get("validation").and_then(Value::as_u64) == Some(validation.len() as u64)
            && counts.get("test").and_then(Value::as_u64) == Some(test.len() as u64),
        "Split manifest repository counts do not match attached data"
    );
    let assignments = manifest
        .get("repository_assignments")
        .and_then(Value::as_object)
        .context("Split manifest has no repository assignments")?;
    let expected = [("train", train), ("validation", validation), ("test", test)];
    ensure!(
        assignments.len() == train.len() + validation.len() + test.len(),
        "Split manifest repository assignment count is invalid"
    );
    for (name, repositories) in expected {
        for repository in repositories {
            ensure!(
                assignments.get(repository).and_then(Value::as_str) == Some(name),
                "Split manifest assigns repository to a different partition"
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::training_jobs::{
        joint_developer_parameter_count, TrainingJobConfig, TrainingJobSpec,
        JOINT_DEVELOPER_ARCHITECTURE_ID, JOINT_DEVELOPER_ARCHITECTURE_REVISION,
        JOINT_DEVELOPER_TRAINER_ID, JOINT_DEVELOPER_TRAINER_REVISION,
    };
    use cogfabric_jev_model::joint_developer::JointDeveloperDimensions;
    use serde_json::json;
    use std::{fs, path::PathBuf};

    fn temp_database() -> PathBuf {
        std::env::temp_dir().join(format!(
            "cgf-joint-dev-dataset-{}.sqlite",
            uuid::Uuid::new_v4()
        ))
    }

    fn dimension_fixture() -> JointDeveloperDimensions {
        JointDeveloperDimensions {
            encoder_width: 8,
            encoder_embedding_width: 2,
            encoder_hidden_width: 4,
            encoder_window: 16,
            praxis_hidden_width: 4,
            praxis_message_width: 2,
            praxis_actions: 2,
            noesis_candidate_width: 1,
            noesis_hidden_width: 4,
            noesis_message_width: 2,
            noesis_candidates: 2,
            decoder_conditioning_width: 8,
            decoder_hidden_width: 4,
            decoder_embedding_width: 2,
        }
    }

    fn split(repository_id: &str, name: &str) -> Vec<u8> {
        serde_json::to_vec(&json!({
            "schema_version":3,
            "episodes":[{"repository":{"repository_id":repository_id},"episode_id":name}]
        }))
        .unwrap()
    }

    fn create_spec(splits: &JointDeveloperEpisodeSplits) -> TrainingJobSpec {
        let dimensions = dimension_fixture();
        let mut spec = TrainingJobSpec {
            format_version: 2,
            capability: "developer.agent".into(),
            role: "expert".into(),
            architecture_id: JOINT_DEVELOPER_ARCHITECTURE_ID.into(),
            architecture_revision: JOINT_DEVELOPER_ARCHITECTURE_REVISION.into(),
            trainer_id: JOINT_DEVELOPER_TRAINER_ID.into(),
            trainer_revision: JOINT_DEVELOPER_TRAINER_REVISION.into(),
            trainer_config: Some(TrainingJobConfig::JointDeveloperEpisodes {
                train_episodes: 1,
                validation_episodes: 1,
                test_episodes: 1,
                learning_rate_micros: 300,
                max_episode_context_bytes: 4096,
                max_episode_target_bytes: 1024,
                gradient_accumulation: 1,
                micro_batch_size: 1,
                dimensions: dimensions.clone(),
                execution: Default::default(),
                parent_candidates: Vec::new(),
                pretraining_parent: None,
            }),
            dataset_sha256: sha256(&splits.manifest),
            train_split_sha256: sha256(&splits.train),
            validation_split_sha256: sha256(&splits.validation),
            test_split_sha256: sha256(&splits.test),
            source: "fixture://joint-developer".into(),
            license: "MIT".into(),
            seed: 7,
            max_epochs: 1,
            max_updates: 1,
            max_trainable_parameters: joint_developer_parameter_count(&dimensions).unwrap() as u32,
            max_wall_seconds: 3600,
            max_cuda_vram_bytes: 0,
        };
        spec.dataset_sha256 = sha256(&splits.manifest);
        spec
    }

    fn fixture() -> JointDeveloperEpisodeSplits {
        let train = split("repo.train", "ep.train");
        let validation = split("repo.validation", "ep.validation");
        let test = split("repo.test", "ep.test");
        let manifest = serde_json::to_vec(&json!({
            "format_version":1,
            "source_sha256":"a".repeat(64),
            "train_sha256":sha256(&train),
            "validation_sha256":sha256(&validation),
            "test_sha256":sha256(&test),
            "episode_counts":{"train":1,"validation":1,"test":1},
            "repository_counts":{"train":1,"validation":1,"test":1},
            "repository_assignments":{
                "repo.train":"train",
                "repo.validation":"validation",
                "repo.test":"test"
            }
        }))
        .unwrap();
        JointDeveloperEpisodeSplits {
            train,
            validation,
            test,
            manifest,
        }
    }

    fn store_with_job(
        path: &std::path::Path,
        splits: &JointDeveloperEpisodeSplits,
    ) -> (Store, String) {
        let store = Store::open(path).unwrap();
        let job = store.create_training_job(create_spec(splits)).unwrap();
        (store, job.id)
    }

    #[test]
    fn stores_and_reloads_exact_pinned_repository_disjoint_splits() {
        let path = temp_database();
        let splits = fixture();
        let (store, id) = store_with_job(&path, &splits);
        let stored = store
            .attach_joint_developer_episode_splits(&id, 0, splits.clone())
            .unwrap();
        assert_eq!(stored.train_episodes, 1);
        assert_eq!(stored.repository_counts["validation"], 1);
        let restored = store.joint_developer_episode_splits(&id).unwrap();
        assert_eq!(restored.train, splits.train);
        assert_eq!(restored.validation, splits.validation);
        assert_eq!(restored.test, splits.test);
        assert_eq!(restored.manifest, splits.manifest);
        drop(store);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn creates_job_and_episode_splits_atomically_and_retries_exact_identity() {
        let path = temp_database();
        let store = Store::open(&path).unwrap();
        let splits = fixture();
        let spec = create_spec(&splits);
        let (first, stored) = store
            .create_joint_developer_training_job_with_episode_splits(spec.clone(), splits.clone())
            .unwrap();
        assert_eq!(first.state, TrainingJobState::Queued);
        assert_eq!(first.revision, 0);
        assert_eq!(stored.job_id, first.id);
        assert_eq!(
            store
                .joint_developer_episode_splits(&first.id)
                .unwrap()
                .train,
            splits.train
        );

        let (retried, retry_stored) = store
            .create_joint_developer_training_job_with_episode_splits(spec.clone(), splits.clone())
            .unwrap();
        assert_eq!(retried.id, first.id);
        assert_eq!(retry_stored, stored);
        assert_eq!(store.training_jobs_for_worker().unwrap().len(), 1);

        let mut conflicting = splits;
        conflicting.manifest.push(b' ');
        assert!(store
            .create_joint_developer_training_job_with_episode_splits(spec, conflicting)
            .is_err());
        assert_eq!(store.training_jobs_for_worker().unwrap().len(), 1);
        drop(store);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn assembled_developer_job_binds_to_exact_current_gap_idempotently() {
        use std::os::unix::fs::DirBuilderExt;

        let path = temp_database();
        let runner_root = path.with_extension("runners");
        fs::DirBuilder::new()
            .mode(0o700)
            .create(&runner_root)
            .unwrap();
        let store = Store::open(&path).unwrap();
        store
            .register_training_runner(
                JOINT_DEVELOPER_TRAINER_ID,
                JOINT_DEVELOPER_TRAINER_REVISION,
                b"\x7fELF-joint-developer-binding-fixture",
                &runner_root,
            )
            .unwrap();
        let task = store
            .create_task("Need a native developer agent", "standard")
            .unwrap();
        store
            .event(
                &task,
                "capability_gap",
                "praxis",
                json!({"format_version":1,"missing":["developer.agent"]}),
            )
            .unwrap();
        let gap = crate::gaps::prepare(&store, &task, "developer.agent").unwrap();
        let splits = fixture();
        let spec = create_spec(&splits);
        let (job, _) = store
            .create_joint_developer_training_job_with_episode_splits(spec.clone(), splits)
            .unwrap();
        let requirement = store
            .create_expert_requirement_from_gap_exact(
                &task,
                spec,
                gap.gap_event_id,
                &gap.gap_checksum,
            )
            .unwrap();
        assert!(!store
            .has_open_expert_evolution_for_gap(
                &task,
                "developer.agent",
                gap.gap_event_id,
                &gap.gap_checksum,
            )
            .unwrap());

        let bound = store
            .bind_queued_joint_developer_job_to_requirement(
                &job.id,
                &requirement.id,
                gap.gap_event_id,
                &gap.gap_checksum,
            )
            .unwrap();
        let provenance = bound.expert_requirement.unwrap();
        assert_eq!(provenance.requirement_id, requirement.id);
        assert_eq!(provenance.gap_task_id, task);
        assert_eq!(provenance.gap_event_id, gap.gap_event_id);
        assert_eq!(provenance.gap_checksum, gap.gap_checksum);
        assert!(store
            .has_open_expert_evolution_for_gap(
                &task,
                "developer.agent",
                gap.gap_event_id,
                &gap.gap_checksum,
            )
            .unwrap());
        assert_eq!(
            store
                .joint_developer_episode_splits(&job.id)
                .unwrap()
                .manifest,
            fixture().manifest
        );

        let replay = store
            .bind_queued_joint_developer_job_to_requirement(
                &job.id,
                &requirement.id,
                gap.gap_event_id,
                &gap.gap_checksum,
            )
            .unwrap();
        assert_eq!(
            replay.expert_requirement.unwrap().requirement_id,
            requirement.id
        );
        drop(store);
        fs::remove_file(path).unwrap();
        fs::remove_dir_all(runner_root).unwrap();
    }

    #[test]
    fn episode_assembly_watermark_commits_atomically_and_recovers_exact_retry() {
        let path = temp_database();
        let store = Store::open(&path).unwrap();
        let splits = fixture();
        let spec = create_spec(&splits);
        let profile = sha256(b"reviewed assembler profile v1");
        let next = EligibleVerifiedDeveloperExperienceCursor {
            created: 1.0,
            binding_id: uuid::Uuid::new_v4().to_string(),
        };
        let task_id = store.create_task("watermark fixture", "fast").unwrap();
        let acquisition_id = uuid::Uuid::new_v4().to_string();
        {
            let db = store.lock().unwrap();
            db.execute(
                "INSERT INTO events(task_id,kind,source,payload,created) VALUES(?1,'fixture','test','{}',1.0)",
                [&task_id],
            )
            .unwrap();
            let event_id: i64 = db
                .query_row(
                    "SELECT max(id) FROM events WHERE task_id=?1",
                    [&task_id],
                    |row| row.get(0),
                )
                .unwrap();
            db.execute(
                "INSERT INTO evolution_acquisition_jobs(id,task_id,capability,gap_event_id,gap_checksum,catalog_path,catalog_sha256,output_bundle,skill,state,attempts,revision,lease_owner,lease_token,lease_expires,result_json,error,created,updated) VALUES(?1,?2,'fixture',?3,?4,'/fixture',?4,'fixture','fixture','queued',0,0,NULL,NULL,NULL,NULL,NULL,1.0,1.0)",
                params![acquisition_id, task_id, event_id, "a".repeat(64)],
            )
            .unwrap();
            db.execute(
                "INSERT INTO developer_episode_bindings(id,task_id,acquisition_job_id,binding_json,binding_sha256,prepared_report_sha256,reference_context_sha256,catalog_sha256,reviewer,created) VALUES(?1,?2,?3,'{}',?4,?4,?4,?4,'fixture',1.0)",
                params![next.binding_id, task_id, acquisition_id, "a".repeat(64)],
            )
            .unwrap();
        }
        let (first, stored, created) = store
            .create_joint_developer_training_job_with_episode_splits_and_watermark(
                spec.clone(),
                splits.clone(),
                &profile,
                None,
                &next,
            )
            .unwrap();
        assert!(created);
        assert_eq!(stored.job_id, first.id);
        let state = store
            .developer_episode_assembly_watermark_state(&profile)
            .unwrap();
        assert_eq!(state.generation, 1);
        assert_eq!(state.cursor.as_ref(), Some(&next));
        assert_eq!(state.job_ids, [first.id.clone()].into_iter().collect());

        let (retried, retry_stored, created) = store
            .create_joint_developer_training_job_with_episode_splits_and_watermark(
                spec.clone(),
                splits.clone(),
                &profile,
                None,
                &next,
            )
            .unwrap();
        assert!(!created);
        assert_eq!(retried.id, first.id);
        assert_eq!(retry_stored, stored);
        assert_eq!(store.training_jobs_for_worker().unwrap().len(), 1);

        // The assembler's durable handoff is a queued job, not an implicit
        // worker launch. Reopen the Store to model a watcher/process restart:
        // the cursor receipt and dormant job must remain recoverable together.
        drop(store);
        let store = Store::open(&path).unwrap();
        let recovered = store
            .developer_episode_assembly_watermark_state(&profile)
            .unwrap();
        assert_eq!(recovered.generation, 1);
        assert_eq!(recovered.cursor.as_ref(), Some(&next));
        assert_eq!(recovered.job_ids, [first.id.clone()].into_iter().collect());
        let recovered_job = store.training_job(&first.id).unwrap();
        assert_eq!(recovered_job.state, TrainingJobState::Queued);
        assert_eq!(recovered_job.revision, 0);

        let (after_restart, after_restart_stored, created) = store
            .create_joint_developer_training_job_with_episode_splits_and_watermark(
                spec.clone(),
                splits.clone(),
                &profile,
                None,
                &next,
            )
            .unwrap();
        assert!(!created);
        assert_eq!(after_restart.id, first.id);
        assert_eq!(after_restart_stored, stored);

        let mut conflicting = splits;
        conflicting.manifest.push(b' ');
        assert!(store
            .create_joint_developer_training_job_with_episode_splits_and_watermark(
                spec,
                conflicting,
                &profile,
                None,
                &next,
            )
            .is_err());
        assert_eq!(store.training_jobs_for_worker().unwrap().len(), 1);
        drop(store);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn invalid_episode_snapshot_never_leaves_a_queued_job() {
        let path = temp_database();
        let store = Store::open(&path).unwrap();
        let splits = fixture();
        let mut spec = create_spec(&splits);
        spec.dataset_sha256 = "f".repeat(64);
        assert!(store
            .create_joint_developer_training_job_with_episode_splits(spec, splits)
            .is_err());
        assert!(store.training_jobs_for_worker().unwrap().is_empty());
        drop(store);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn rejects_split_hash_mismatch_repository_overlap_and_duplicate_attachment() {
        let path = temp_database();
        let mut splits = fixture();
        let (store, id) = store_with_job(&path, &splits);
        splits.train = split("repo.validation", "ep.other");
        assert!(store
            .attach_joint_developer_episode_splits(&id, 0, splits)
            .is_err());

        let splits = fixture();
        store
            .attach_joint_developer_episode_splits(&id, 0, splits.clone())
            .unwrap();
        assert!(store
            .attach_joint_developer_episode_splits(&id, 0, splits)
            .is_err());
        drop(store);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn rejects_manifest_repository_assignment_drift() {
        let path = temp_database();
        let mut splits = fixture();
        let mut manifest: Value = serde_json::from_slice(&splits.manifest).unwrap();
        manifest["repository_assignments"]["repo.train"] = Value::String("test".into());
        splits.manifest = serde_json::to_vec(&manifest).unwrap();
        let (store, id) = store_with_job(&path, &splits);
        assert!(store
            .attach_joint_developer_episode_splits(&id, 0, splits)
            .is_err());
        drop(store);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn durable_training_job_rejects_parameter_count_above_checkpoint_capacity() {
        let splits = fixture();
        let mut spec = create_spec(&splits);
        let Some(TrainingJobConfig::JointDeveloperEpisodes { dimensions, .. }) =
            spec.trainer_config.as_mut()
        else {
            unreachable!()
        };
        dimensions.encoder_hidden_width = 2048;
        spec.max_trainable_parameters = joint_developer_parameter_count(dimensions).unwrap() as u32;
        assert!(spec.validate().is_err());
    }

    #[test]
    fn episode_splits_job_creation_validates_pretraining_parent_pin() {
        use crate::store::training_jobs::{
            PretrainingJobPin, TrainingResult, SOURCE_CONTINUATION_CAPABILITY,
        };

        let root = std::env::temp_dir().join(format!(
            "cgf-joint-dev-pretrain-pin-{}",
            uuid::Uuid::new_v4()
        ));
        fs::create_dir(&root).unwrap();
        let store = Store::open(&root.join("fabric.sqlite3")).unwrap();
        let splits = fixture();
        let dimensions = dimension_fixture();
        let source_spec = TrainingJobSpec {
            format_version: 2,
            capability: SOURCE_CONTINUATION_CAPABILITY.into(),
            role: "pretraining".into(),
            architecture_id: JOINT_DEVELOPER_ARCHITECTURE_ID.into(),
            architecture_revision: JOINT_DEVELOPER_ARCHITECTURE_REVISION.into(),
            trainer_id: JOINT_DEVELOPER_TRAINER_ID.into(),
            trainer_revision: JOINT_DEVELOPER_TRAINER_REVISION.into(),
            trainer_config: Some(TrainingJobConfig::SourceContinuation {
                train_examples: 1,
                validation_examples: 1,
                test_examples: 1,
                learning_rate_micros: 300,
                dimensions: dimensions.clone(),
                execution: Default::default(),
            }),
            dataset_sha256: sha256(b"src-manifest"),
            train_split_sha256: sha256(b"src-train"),
            validation_split_sha256: sha256(b"src-val"),
            test_split_sha256: sha256(b"src-test"),
            source: "authored-fixture".into(),
            license: "MIT".into(),
            seed: 7,
            max_epochs: 1,
            max_updates: 1,
            max_trainable_parameters: joint_developer_parameter_count(&dimensions).unwrap() as u32,
            max_wall_seconds: 60,
            max_cuda_vram_bytes: 0,
        };
        let source_job = store.create_training_job(source_spec).unwrap();
        let artifact = b"pretraining weights";
        let evaluation = serde_json::to_vec(&json!({
            "evaluator_id": "heldout.fixed.v1",
            "held_out_examples": 1,
            "metric_name": "test_loss",
            "metric_value": 0.42
        }))
        .unwrap();
        let result = TrainingResult {
            artifact_sha256: sha256(artifact),
            artifact_bytes: artifact.len() as u64,
            evaluation_sha256: sha256(&evaluation),
            evaluation_bytes: evaluation.len() as u64,
            evaluator_id: "heldout.fixed.v1".into(),
            held_out_examples: 1,
            metric_name: "test_loss".into(),
            metric_value: 0.42,
        };

        let mut bad_spec = create_spec(&splits);
        if let Some(TrainingJobConfig::JointDeveloperEpisodes {
            pretraining_parent, ..
        }) = bad_spec.trainer_config.as_mut()
        {
            *pretraining_parent = Some(PretrainingJobPin {
                job_id: source_job.id.clone(),
                artifact_sha256: result.artifact_sha256.clone(),
            });
        }
        assert!(store
            .create_joint_developer_training_job_with_episode_splits(
                bad_spec.clone(),
                splits.clone()
            )
            .is_err());

        let running = store
            .start_training_job(&source_job.id, source_job.revision, &root.join("ckpt"))
            .unwrap();
        let checkpointed = store
            .checkpoint_training_job(
                &source_job.id,
                running.revision,
                1,
                b"ckpt",
                &root.join("ckpt"),
            )
            .unwrap();
        let resumed = store
            .start_training_job(&source_job.id, checkpointed.revision, &root.join("ckpt"))
            .unwrap();
        store
            .finish_training_job(
                &source_job.id,
                resumed.revision,
                result,
                artifact,
                &evaluation,
                &root.join("artifacts"),
            )
            .unwrap();

        let (created, _) = store
            .create_joint_developer_training_job_with_episode_splits(bad_spec, splits.clone())
            .unwrap();
        assert_eq!(created.state, TrainingJobState::Queued);

        let mut wrong_hash_spec = create_spec(&splits);
        if let Some(TrainingJobConfig::JointDeveloperEpisodes {
            pretraining_parent, ..
        }) = wrong_hash_spec.trainer_config.as_mut()
        {
            *pretraining_parent = Some(PretrainingJobPin {
                job_id: source_job.id,
                artifact_sha256: "f".repeat(64),
            });
        }
        assert!(store
            .create_joint_developer_training_job_with_episode_splits(wrong_hash_spec, splits)
            .is_err());

        drop(store);
        fs::remove_dir_all(root).unwrap();
    }
}
