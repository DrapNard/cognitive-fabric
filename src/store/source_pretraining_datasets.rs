//! Immutable source-continuation snapshots bound to gap acquisition jobs.
//!
//! These jobs train only source-prefix continuation. Their artifacts are
//! pretraining checkpoints, not executable experts, and never enter candidate
//! registration through this Store contract.

use super::{now, sha256, Store};
use crate::store::training_jobs::{
    self, TrainingJob, TrainingJobConfig, TrainingJobSpec, MAX_JOB_SPEC_BYTES,
    SOURCE_CONTINUATION_OBJECTIVE,
};
use anyhow::{ensure, Context, Result};
use rusqlite::{params, OptionalExtension};
use serde_json::Value;
use std::collections::BTreeSet;

pub(crate) const MAX_SOURCE_SPLIT_BYTES: usize = 64 * 1024 * 1024;
pub(crate) const MAX_SOURCE_MANIFEST_BYTES: usize = 1024 * 1024;
const MAX_SOURCE_TOTAL_BYTES: usize = 64 * 1024 * 1024;

#[derive(Clone, Debug)]
pub struct SourceContinuationTrainingSplits {
    pub train: Vec<u8>,
    pub validation: Vec<u8>,
    pub test: Vec<u8>,
    pub manifest: Vec<u8>,
}

#[derive(Clone)]
struct ValidatedSplits {
    train_examples: u32,
    validation_examples: u32,
    test_examples: u32,
}

impl Store {
    /// Atomically create one source-only training job and attach its immutable
    /// splits to the exact active acquisition lease. Repeated calls with the
    /// same acquisition and bytes return the original job; changed pins fail.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn create_source_continuation_training_job_for_acquisition(
        &self,
        acquisition_job_id: &str,
        lease_token: &str,
        catalog_sha256: &str,
        gap_event_id: i64,
        gap_checksum: &str,
        spec: TrainingJobSpec,
        splits: SourceContinuationTrainingSplits,
    ) -> Result<TrainingJob> {
        uuid::Uuid::parse_str(acquisition_job_id)?;
        uuid::Uuid::parse_str(lease_token)?;
        ensure!(
            is_sha256(catalog_sha256) && is_sha256(gap_checksum) && gap_event_id > 0,
            "Source continuation acquisition pins are invalid"
        );
        spec.validate()?;
        let Some(TrainingJobConfig::SourceContinuation {
            train_examples,
            validation_examples,
            test_examples,
            ..
        }) = spec.trainer_config.as_ref()
        else {
            anyhow::bail!("Training job is not a source-continuation pretraining profile")
        };
        let validated = validate_splits(&splits, catalog_sha256, gap_event_id, gap_checksum)?;
        ensure!(
            *train_examples == validated.train_examples
                && *validation_examples == validated.validation_examples
                && *test_examples == validated.test_examples,
            "Source split example counts do not match the immutable job"
        );
        ensure!(
            spec.source == format!("catalog:{catalog_sha256}"),
            "Source continuation job source does not match its catalog pin"
        );
        ensure!(
            sha256(&splits.manifest) == spec.dataset_sha256
                && sha256(&splits.train) == spec.train_split_sha256
                && sha256(&splits.validation) == spec.validation_split_sha256
                && sha256(&splits.test) == spec.test_split_sha256,
            "Source continuation bytes do not match the immutable training job hashes"
        );
        let total_bytes = splits
            .train
            .len()
            .checked_add(splits.validation.len())
            .and_then(|bytes| bytes.checked_add(splits.test.len()))
            .and_then(|bytes| bytes.checked_add(splits.manifest.len()))
            .context("Source continuation dataset byte count overflow")?;
        ensure!(
            total_bytes <= MAX_SOURCE_TOTAL_BYTES,
            "Source continuation dataset exceeds its aggregate storage bound"
        );
        let spec_json = serde_json::to_string(&spec)?;
        ensure!(
            spec_json.len() <= MAX_JOB_SPEC_BYTES,
            "Source continuation job specification exceeds its storage bound"
        );
        let spec_sha256 = sha256(spec_json.as_bytes());

        let mut connection = self.lock()?;
        let tx = connection.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let acquisition: (String, String, i64, String, String, String, Option<f64>) = tx
            .query_row(
                "SELECT task_id,capability,gap_event_id,gap_checksum,catalog_sha256,state,lease_expires FROM evolution_acquisition_jobs WHERE id=?1 AND lease_token=?2",
                params![acquisition_job_id, lease_token],
                |row| {
                    Ok((
                        row.get(0)?,
                        row.get(1)?,
                        row.get(2)?,
                        row.get(3)?,
                        row.get(4)?,
                        row.get(5)?,
                        row.get(6)?,
                    ))
                },
            )
            .optional()?
            .context("Acquisition lease was reclaimed before source training handoff")?;
        ensure!(
            acquisition.5 == "running"
                && acquisition.6.is_some_and(|expires| expires > now())
                && acquisition.2 == gap_event_id
                && acquisition.3 == gap_checksum
                && acquisition.4 == catalog_sha256,
            "Source training handoff does not match the live acquisition job pins"
        );
        crate::store::expert_requirements::validate_current_gap_pin(
            &tx,
            &acquisition.0,
            gap_event_id,
            gap_checksum,
            &acquisition.1,
        )?;
        let manifest: Value =
            crate::strict_json::value(&splits.manifest, MAX_SOURCE_MANIFEST_BYTES)?;
        ensure!(
            manifest.get("task_id").and_then(Value::as_str) == Some(acquisition.0.as_str())
                && manifest.get("capability").and_then(Value::as_str)
                    == Some(acquisition.1.as_str()),
            "Source continuation manifest task or capability does not match its acquisition"
        );

        if let Some(existing) = read_by_acquisition(&tx, acquisition_job_id)? {
            ensure!(
                existing.catalog_sha256 == catalog_sha256
                    && existing.gap_event_id == gap_event_id
                    && existing.gap_checksum == gap_checksum
                    && existing.manifest_sha256 == spec.dataset_sha256
                    && existing.train_sha256 == spec.train_split_sha256
                    && existing.validation_sha256 == spec.validation_split_sha256
                    && existing.test_sha256 == spec.test_split_sha256
                    && existing.spec_sha256 == spec_sha256,
                "Acquisition already created source training with different immutable pins"
            );
            let job = training_jobs::read_job(&tx, &existing.job_id)?
                .context("Source continuation training job disappeared")?;
            tx.commit()?;
            return Ok(job);
        }

        let capacity: u64 =
            tx.query_row("SELECT count(*) FROM training_jobs", [], |row| row.get(0))?;
        ensure!(
            capacity < training_jobs::MAX_TRAINING_JOBS,
            "Training job capacity exhausted"
        );
        let id = uuid::Uuid::new_v4().to_string();
        let timestamp = now();
        tx.execute(
            "INSERT INTO training_jobs(id,format_version,spec_json,spec_sha256,state,revision,created,updated) VALUES(?1,1,?2,?3,'queued',0,?4,?4)",
            params![id, spec_json, spec_sha256, timestamp],
        )?;
        training_jobs::insert_event(
            &tx,
            &id,
            0,
            "created",
            serde_json::json!({
                "spec_sha256":spec_sha256,
                "source_acquisition_job_id":acquisition_job_id,
                "catalog_sha256":catalog_sha256,
                "gap_event_id":gap_event_id,
                "gap_checksum":gap_checksum,
                "pretraining_only":true,
                "executable_candidate":false,
                "automatic_promotion":false,
                "permissions_granted":false
            }),
            timestamp,
        )?;
        tx.execute(
            "INSERT INTO source_continuation_datasets(acquisition_job_id,job_id,catalog_sha256,gap_event_id,gap_checksum,train_json,validation_json,test_json,manifest_json,train_sha256,validation_sha256,test_sha256,manifest_sha256,train_examples,validation_examples,test_examples,created) VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17)",
            params![
                acquisition_job_id,
                id,
                catalog_sha256,
                gap_event_id,
                gap_checksum,
                splits.train,
                splits.validation,
                splits.test,
                splits.manifest,
                spec.train_split_sha256,
                spec.validation_split_sha256,
                spec.test_split_sha256,
                spec.dataset_sha256,
                validated.train_examples,
                validated.validation_examples,
                validated.test_examples,
                timestamp,
            ],
        )?;
        let job =
            training_jobs::read_job(&tx, &id)?.context("New source training job disappeared")?;
        tx.commit()?;
        Ok(job)
    }

    /// Read and revalidate the exact source-only split snapshot for a worker.
    pub fn source_continuation_training_splits(
        &self,
        job_id: &str,
    ) -> Result<SourceContinuationTrainingSplits> {
        uuid::Uuid::parse_str(job_id)?;
        let connection = self.lock()?;
        let job = training_jobs::read_job(&connection, job_id)?
            .context("Unknown source continuation training job")?;
        let Some(TrainingJobConfig::SourceContinuation { .. }) = job.spec.trainer_config else {
            anyhow::bail!("Training job is not configured for source continuation")
        };
        type StoredSourceContinuationRow = (
            String,
            i64,
            String,
            Vec<u8>,
            Vec<u8>,
            Vec<u8>,
            Vec<u8>,
            String,
            String,
            String,
            String,
        );
        let row: StoredSourceContinuationRow = connection.query_row(
            "SELECT catalog_sha256,gap_event_id,gap_checksum,train_json,validation_json,test_json,manifest_json,train_sha256,validation_sha256,test_sha256,manifest_sha256 FROM source_continuation_datasets WHERE job_id=?1",
            [job_id],
            |row| {
                Ok((
                    row.get(0)?,
                    row.get(1)?,
                    row.get(2)?,
                    row.get(3)?,
                    row.get(4)?,
                    row.get(5)?,
                    row.get(6)?,
                    row.get(7)?,
                    row.get(8)?,
                    row.get(9)?,
                    row.get(10)?,
                ))
            },
        )?;
        let splits = SourceContinuationTrainingSplits {
            train: row.3,
            validation: row.4,
            test: row.5,
            manifest: row.6,
        };
        ensure!(
            row.0 == job.spec.source.strip_prefix("catalog:").unwrap_or("")
                && row.7 == job.spec.train_split_sha256
                && row.8 == job.spec.validation_split_sha256
                && row.9 == job.spec.test_split_sha256
                && row.10 == job.spec.dataset_sha256
                && sha256(&splits.train) == row.7
                && sha256(&splits.validation) == row.8
                && sha256(&splits.test) == row.9
                && sha256(&splits.manifest) == row.10,
            "Source continuation snapshot integrity check failed"
        );
        let acquisition: (String, String, i64, String) = connection.query_row(
            "SELECT task_id,capability,gap_event_id,gap_checksum FROM evolution_acquisition_jobs WHERE id=(SELECT acquisition_job_id FROM source_continuation_datasets WHERE job_id=?1)",
            [job_id],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
        )?;
        ensure!(
            acquisition.2 == row.1 && acquisition.3 == row.2,
            "Source continuation acquisition pins changed"
        );
        let manifest: Value =
            crate::strict_json::value(&splits.manifest, MAX_SOURCE_MANIFEST_BYTES)?;
        ensure!(
            manifest.get("task_id").and_then(Value::as_str) == Some(acquisition.0.as_str())
                && manifest.get("capability").and_then(Value::as_str)
                    == Some(acquisition.1.as_str()),
            "Source continuation manifest task or capability no longer matches its acquisition"
        );
        let validated = validate_splits(&splits, &row.0, row.1, &row.2)?;
        let Some(TrainingJobConfig::SourceContinuation {
            train_examples,
            validation_examples,
            test_examples,
            ..
        }) = job.spec.trainer_config
        else {
            unreachable!()
        };
        ensure!(
            validated.train_examples == train_examples
                && validated.validation_examples == validation_examples
                && validated.test_examples == test_examples,
            "Source continuation snapshot counts differ from the job"
        );
        Ok(splits)
    }
}

struct StoredSourceTrainingPins {
    job_id: String,
    catalog_sha256: String,
    gap_event_id: i64,
    gap_checksum: String,
    train_sha256: String,
    validation_sha256: String,
    test_sha256: String,
    manifest_sha256: String,
    spec_sha256: String,
}

fn read_by_acquisition(
    db: &rusqlite::Connection,
    acquisition_job_id: &str,
) -> Result<Option<StoredSourceTrainingPins>> {
    Ok(db
        .query_row(
            "SELECT job_id,catalog_sha256,gap_event_id,gap_checksum,train_sha256,validation_sha256,test_sha256,manifest_sha256,(SELECT spec_sha256 FROM training_jobs WHERE id=source_continuation_datasets.job_id) FROM source_continuation_datasets WHERE acquisition_job_id=?1",
            [acquisition_job_id],
            |row| {
                Ok(StoredSourceTrainingPins {
                    job_id: row.get(0)?,
                    catalog_sha256: row.get(1)?,
                    gap_event_id: row.get(2)?,
                    gap_checksum: row.get(3)?,
                    train_sha256: row.get(4)?,
                    validation_sha256: row.get(5)?,
                    test_sha256: row.get(6)?,
                    manifest_sha256: row.get(7)?,
                    spec_sha256: row.get(8)?,
                })
            },
        )
        .optional()?)
}

fn validate_splits(
    splits: &SourceContinuationTrainingSplits,
    catalog_sha256: &str,
    gap_event_id: i64,
    gap_checksum: &str,
) -> Result<ValidatedSplits> {
    for (name, bytes) in [
        ("train", splits.train.as_slice()),
        ("validation", splits.validation.as_slice()),
        ("test", splits.test.as_slice()),
    ] {
        ensure!(
            !bytes.is_empty() && bytes.len() <= MAX_SOURCE_SPLIT_BYTES,
            "Source continuation {name} split is empty or exceeds its byte limit"
        );
    }
    ensure!(
        !splits.manifest.is_empty() && splits.manifest.len() <= MAX_SOURCE_MANIFEST_BYTES,
        "Source continuation manifest is empty or exceeds its byte limit"
    );
    let train = validate_dataset(&splits.train, "train")?;
    let validation = validate_dataset(&splits.validation, "validation")?;
    let test = validate_dataset(&splits.test, "test")?;
    ensure!(
        train
            .example_count
            .saturating_add(validation.example_count)
            .saturating_add(test.example_count)
            <= 100_000,
        "Source continuation corpus exceeds its 100000-example bound"
    );
    let train_hash = sha256(&splits.train);
    let validation_hash = sha256(&splits.validation);
    let test_hash = sha256(&splits.test);
    let manifest: Value = crate::strict_json::value(&splits.manifest, MAX_SOURCE_MANIFEST_BYTES)?;
    ensure!(
        manifest.get("format_version").and_then(Value::as_u64) == Some(1)
            && manifest.get("objective").and_then(Value::as_str)
                == Some(SOURCE_CONTINUATION_OBJECTIVE)
            && manifest.get("catalog_sha256").and_then(Value::as_str) == Some(catalog_sha256)
            && manifest.get("gap_event_id").and_then(Value::as_i64) == Some(gap_event_id)
            && manifest.get("gap_checksum").and_then(Value::as_str) == Some(gap_checksum)
            && manifest
                .get("automatic_training_approved")
                .and_then(Value::as_bool)
                == Some(true)
            && manifest
                .get("verified_agent_labels_present")
                .and_then(Value::as_bool)
                == Some(false)
            && manifest
                .get("learned_competence_claimed")
                .and_then(Value::as_bool)
                == Some(false),
        "Source continuation manifest is malformed or contains fabricated supervision"
    );
    let split_hashes = manifest
        .get("split_sha256")
        .and_then(Value::as_object)
        .context("Source continuation manifest has no split hashes")?;
    ensure!(
        split_hashes.get("reference").and_then(Value::as_str) == Some(train_hash.as_str())
            && split_hashes.get("validation").and_then(Value::as_str)
                == Some(validation_hash.as_str())
            && split_hashes.get("test").and_then(Value::as_str) == Some(test_hash.as_str()),
        "Source continuation manifest does not bind the exact split files"
    );
    let counts = manifest
        .get("split_example_counts")
        .and_then(Value::as_object)
        .context("Source continuation manifest has no split counts")?;
    ensure!(
        counts.get("reference").and_then(Value::as_u64) == Some(train.example_count as u64)
            && counts.get("validation").and_then(Value::as_u64)
                == Some(validation.example_count as u64)
            && counts.get("test").and_then(Value::as_u64) == Some(test.example_count as u64),
        "Source continuation manifest example counts do not match the split files"
    );
    let assignments = manifest
        .get("repository_family_assignments")
        .and_then(Value::as_object)
        .context("Source continuation manifest has no repository-family assignments")?;
    let expected_assignments = [
        ("reference", &train.families),
        ("validation", &validation.families),
        ("test", &test.families),
    ];
    let expected_total = expected_assignments
        .iter()
        .map(|(_, families)| families.len())
        .sum::<usize>();
    ensure!(
        assignments.len() == expected_total,
        "Source continuation repository-family assignment count is invalid"
    );
    for (split, families) in expected_assignments {
        for family in families {
            ensure!(
                assignments.get(family).and_then(Value::as_str) == Some(split),
                "Source continuation manifest assigns a repository family to the wrong split"
            );
        }
    }
    Ok(ValidatedSplits {
        train_examples: u32::try_from(train.example_count)?,
        validation_examples: u32::try_from(validation.example_count)?,
        test_examples: u32::try_from(test.example_count)?,
    })
}

struct ValidatedDataset {
    example_count: usize,
    families: BTreeSet<String>,
}

fn validate_dataset(bytes: &[u8], expected_split: &str) -> Result<ValidatedDataset> {
    let value = crate::strict_json::value(bytes, MAX_SOURCE_SPLIT_BYTES)?;
    ensure!(
        value.get("format_version").and_then(Value::as_u64) == Some(1)
            && value.get("objective").and_then(Value::as_str)
                == Some(SOURCE_CONTINUATION_OBJECTIVE)
            && value.get("split").and_then(Value::as_str) == Some(expected_split),
        "Source continuation split format, objective, or name is invalid"
    );
    let examples = value
        .get("examples")
        .and_then(Value::as_array)
        .context("Source continuation split has no examples")?;
    ensure!(
        !examples.is_empty() && examples.len() <= 100_000,
        "Source continuation example count is outside its bound"
    );
    let mut families = BTreeSet::new();
    for example in examples {
        let family = required_text(example, "repository_family_id", 128)?;
        let source_id = required_text(example, "source_id", 128)?;
        let license = required_text(example, "license", 128)?;
        crate::security::validate_provenance(source_id, license)?;
        ensure!(
            is_sha256(required_text(example, "normalized_source_sha256", 64)?)
                && (1..=2048).contains(&required_text(example, "prefix_utf8", 2048)?.len())
                && (1..=512).contains(&required_text(example, "target_utf8", 512)?.len()),
            "Source continuation example hash or text exceeds its bound"
        );
        families.insert(family.to_owned());
    }
    Ok(ValidatedDataset {
        example_count: examples.len(),
        families,
    })
}

fn required_text<'a>(value: &'a Value, key: &str, max_bytes: usize) -> Result<&'a str> {
    let text = value
        .get(key)
        .and_then(Value::as_str)
        .with_context(|| format!("Source continuation example is missing {key}"))?;
    ensure!(
        !text.is_empty() && text.len() <= max_bytes && !text.contains('\0'),
        "Source continuation {key} is empty or exceeds its bound"
    );
    Ok(text)
}

fn is_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::training_jobs::{
        joint_developer_parameter_count, TrainingJobState, JOINT_DEVELOPER_ARCHITECTURE_ID,
        JOINT_DEVELOPER_ARCHITECTURE_REVISION, JOINT_DEVELOPER_TRAINER_ID,
        JOINT_DEVELOPER_TRAINER_REVISION, SOURCE_CONTINUATION_CAPABILITY,
    };
    use cogfabric_jev_model::joint_developer::JointDeveloperDimensions;
    use serde_json::json;

    fn fixture() -> (
        Store,
        String,
        String,
        String,
        i64,
        String,
        TrainingJobSpec,
        SourceContinuationTrainingSplits,
    ) {
        let store = Store::in_memory().unwrap();
        let task_id = uuid::Uuid::new_v4().to_string();
        let acquisition_job_id = uuid::Uuid::new_v4().to_string();
        let lease_token = uuid::Uuid::new_v4().to_string();
        let catalog_sha256 = "a".repeat(64);
        let capability = "path.assess";
        let payload = json!({"format_version":1,"missing":[capability]});
        let payload_json = serde_json::to_string(&payload).unwrap();
        let gap_checksum = sha256(payload_json.as_bytes());
        let mut connection = store.lock().unwrap();
        let tx = connection
            .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
            .unwrap();
        tx.execute(
            "INSERT INTO tasks(id,query,mode,status,answer,created,updated) VALUES(?1,'find path assess expert','standard','running','',?2,?2)",
            params![task_id, now()],
        )
        .unwrap();
        tx.execute(
            "INSERT INTO events(task_id,kind,source,payload,created) VALUES(?1,'capability_gap','praxis',?2,?3)",
            params![task_id,payload_json,now()],
        )
        .unwrap();
        let gap_event_id = tx.last_insert_rowid();
        tx.execute(
            "INSERT INTO evolution_acquisition_jobs(id,task_id,capability,gap_event_id,gap_checksum,catalog_path,catalog_sha256,output_bundle,skill,state,attempts,revision,lease_owner,lease_token,lease_expires,result_json,error,created,updated) VALUES(?1,?2,?3,?4,?5,'/tmp/catalog.json',?6,'/tmp/source-bundle','docs','running',1,1,'worker',?7,?8,NULL,NULL,?9,?9)",
            params![acquisition_job_id,task_id,capability,gap_event_id,gap_checksum,catalog_sha256,lease_token,now()+300.0,now()],
        )
        .unwrap();
        tx.commit().unwrap();
        drop(connection);

        let train = source_dataset("train", "repository.train");
        let validation = source_dataset("validation", "repository.validation");
        let test = source_dataset("test", "repository.test");
        let manifest = serde_json::to_vec(&json!({
            "format_version":1,
            "objective":SOURCE_CONTINUATION_OBJECTIVE,
            "task_id":task_id,
            "capability":capability,
            "gap_event_id":gap_event_id,
            "gap_checksum":gap_checksum,
            "catalog_sha256":catalog_sha256,
            "automatic_training_approved":true,
            "prepared_report_sha256":"b".repeat(64),
            "reference_context_sha256":"c".repeat(64),
            "held_out_sha256":"d".repeat(64),
            "split_sha256":{
                "reference":sha256(&train),
                "validation":sha256(&validation),
                "test":sha256(&test)
            },
            "split_example_counts":{"reference":1,"validation":1,"test":1},
            "repository_family_assignments":{
                "repository.train":"reference",
                "repository.validation":"validation",
                "repository.test":"test"
            },
            "verified_agent_labels_present":false,
            "learned_competence_claimed":false
        }))
        .unwrap();
        let dimensions = tiny_dimensions();
        let spec = TrainingJobSpec {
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
            dataset_sha256: sha256(&manifest),
            train_split_sha256: sha256(&train),
            validation_split_sha256: sha256(&validation),
            test_split_sha256: sha256(&test),
            source: format!("catalog:{catalog_sha256}"),
            license: "reviewed source catalog".into(),
            seed: 7,
            max_epochs: 1,
            max_updates: 1,
            max_trainable_parameters: joint_developer_parameter_count(&dimensions).unwrap() as u32,
            max_wall_seconds: 30,
            max_cuda_vram_bytes: 0,
        };
        (
            store,
            acquisition_job_id,
            lease_token,
            catalog_sha256,
            gap_event_id,
            gap_checksum,
            spec,
            SourceContinuationTrainingSplits {
                train,
                validation,
                test,
                manifest,
            },
        )
    }

    fn tiny_dimensions() -> JointDeveloperDimensions {
        JointDeveloperDimensions {
            encoder_width: 8,
            encoder_embedding_width: 2,
            encoder_hidden_width: 4,
            encoder_window: 16,
            praxis_hidden_width: 4,
            praxis_message_width: 4,
            praxis_actions: 3,
            noesis_candidate_width: 2,
            noesis_hidden_width: 4,
            noesis_message_width: 4,
            noesis_candidates: 3,
            decoder_conditioning_width: 16,
            decoder_hidden_width: 4,
            decoder_embedding_width: 2,
        }
    }

    fn source_dataset(split: &str, family: &str) -> Vec<u8> {
        serde_json::to_vec(&json!({
            "format_version":1,
            "objective":SOURCE_CONTINUATION_OBJECTIVE,
            "split":split,
            "examples":[{
                "repository_family_id":family,
                "source_id":format!("doc.{family}"),
                "license":"MIT",
                "normalized_source_sha256":"e".repeat(64),
                "prefix_utf8":"fn main() {",
                "target_utf8":"}\n"
            }]
        }))
        .unwrap()
    }

    #[test]
    fn source_handoff_is_idempotent_hash_pinned_and_non_executable() {
        let (
            store,
            acquisition_job_id,
            lease_token,
            catalog_sha256,
            gap_event_id,
            gap_checksum,
            spec,
            splits,
        ) = fixture();
        let job = store
            .create_source_continuation_training_job_for_acquisition(
                &acquisition_job_id,
                &lease_token,
                &catalog_sha256,
                gap_event_id,
                &gap_checksum,
                spec.clone(),
                splits.clone(),
            )
            .unwrap();
        assert_eq!(job.state, TrainingJobState::Queued);
        assert!(job.expert_requirement.is_none());
        assert_eq!(job.spec.role, "pretraining");
        assert_eq!(job.spec.capability, SOURCE_CONTINUATION_CAPABILITY);
        let repeated = store
            .create_source_continuation_training_job_for_acquisition(
                &acquisition_job_id,
                &lease_token,
                &catalog_sha256,
                gap_event_id,
                &gap_checksum,
                spec.clone(),
                splits.clone(),
            )
            .unwrap();
        assert_eq!(repeated.id, job.id);
        assert_eq!(
            store
                .source_continuation_training_splits(&job.id)
                .unwrap()
                .train,
            splits.train
        );

        let mut changed_spec = spec;
        changed_spec.seed += 1;
        assert!(store
            .create_source_continuation_training_job_for_acquisition(
                &acquisition_job_id,
                &lease_token,
                &catalog_sha256,
                gap_event_id,
                &gap_checksum,
                changed_spec,
                splits,
            )
            .is_err());
        let db = store.lock().unwrap();
        assert!(db
            .execute(
                "UPDATE source_continuation_datasets SET catalog_sha256=?1 WHERE job_id=?2",
                params!["f".repeat(64), job.id]
            )
            .is_err());
    }

    #[test]
    fn source_handoff_rejects_stale_lease_and_repository_overlap() {
        let (
            store,
            acquisition_job_id,
            lease_token,
            catalog_sha256,
            gap_event_id,
            gap_checksum,
            spec,
            mut splits,
        ) = fixture();
        let mut validation: Value = serde_json::from_slice(&splits.validation).unwrap();
        validation["examples"][0]["repository_family_id"] = "repository.train".into();
        splits.validation = serde_json::to_vec(&validation).unwrap();
        spec.validate().unwrap();
        assert!(store
            .create_source_continuation_training_job_for_acquisition(
                &acquisition_job_id,
                &lease_token,
                &catalog_sha256,
                gap_event_id,
                &gap_checksum,
                spec.clone(),
                splits.clone(),
            )
            .is_err());

        let tx = store.lock().unwrap();
        tx.execute(
            "UPDATE evolution_acquisition_jobs SET lease_owner='replacement-worker',lease_token=?1,lease_expires=?2,attempts=attempts+1,revision=revision+1 WHERE id=?3",
            params![uuid::Uuid::new_v4().to_string(),now()+300.0,acquisition_job_id],
        )
        .unwrap();
        drop(tx);
        assert!(store
            .create_source_continuation_training_job_for_acquisition(
                &acquisition_job_id,
                &lease_token,
                &catalog_sha256,
                gap_event_id,
                &gap_checksum,
                spec,
                splits,
            )
            .is_err());
    }

    #[test]
    fn source_handoff_requires_separate_training_consent() {
        let (
            store,
            acquisition_job_id,
            lease_token,
            catalog_sha256,
            gap_event_id,
            gap_checksum,
            mut spec,
            mut splits,
        ) = fixture();
        let mut manifest: Value = serde_json::from_slice(&splits.manifest).unwrap();
        manifest["automatic_training_approved"] = false.into();
        splits.manifest = serde_json::to_vec(&manifest).unwrap();
        spec.dataset_sha256 = sha256(&splits.manifest);
        assert!(store
            .create_source_continuation_training_job_for_acquisition(
                &acquisition_job_id,
                &lease_token,
                &catalog_sha256,
                gap_event_id,
                &gap_checksum,
                spec,
                splits,
            )
            .is_err());
        let db = store.lock().unwrap();
        let jobs: u64 = db
            .query_row("SELECT count(*) FROM training_jobs", [], |row| row.get(0))
            .unwrap();
        assert_eq!(
            jobs, 0,
            "non-consenting acquisition must enqueue no training"
        );
    }

    #[test]
    fn cuda_source_handoff_accepts_8gib_and_rejects_oversized_vram() {
        use crate::store::training_jobs::{
            JointDeveloperDevice, JointDeveloperExecutionSettings, JointDeveloperPrecision,
            MAX_CUDA_VRAM_BYTES,
        };

        let (
            store,
            acquisition_job_id,
            lease_token,
            catalog_sha256,
            gap_event_id,
            gap_checksum,
            mut spec,
            splits,
        ) = fixture();
        let cuda_execution = JointDeveloperExecutionSettings {
            device: JointDeveloperDevice::Cuda,
            precision: JointDeveloperPrecision::F16Mixed,
            activation_checkpointing: true,
            gpu_index: 0,
            max_vram_mib: 8192,
            startup_reserve_mib: 2048,
            monitor_interval_seconds: 1,
            loss_scale_millis: 128_000,
            dynamic_loss_scale: true,
            min_loss_scale_millis: 1_000,
            max_loss_scale_millis: 65_536_000,
            loss_scale_growth_interval: 100,
        };
        if let Some(TrainingJobConfig::SourceContinuation { execution, .. }) =
            spec.trainer_config.as_mut()
        {
            *execution = cuda_execution;
        }
        spec.max_cuda_vram_bytes = MAX_CUDA_VRAM_BYTES;
        let job = store
            .create_source_continuation_training_job_for_acquisition(
                &acquisition_job_id,
                &lease_token,
                &catalog_sha256,
                gap_event_id,
                &gap_checksum,
                spec.clone(),
                splits.clone(),
            )
            .unwrap();
        assert_eq!(job.spec.max_cuda_vram_bytes, MAX_CUDA_VRAM_BYTES);

        spec.max_cuda_vram_bytes = MAX_CUDA_VRAM_BYTES + 1;
        assert!(store
            .create_source_continuation_training_job_for_acquisition(
                &acquisition_job_id,
                &lease_token,
                &catalog_sha256,
                gap_event_id,
                &gap_checksum,
                spec,
                splits,
            )
            .is_err());
    }
}
