//! Immutable registry for trained native Jev artifacts.
//!
//! Registration records provenance only. Every candidate remains inactive and
//! this module exposes no activation or dispatch path.

use super::{
    now, training_jobs,
    training_jobs::{TrainingJobState, TrainingResult},
    Store,
};
use anyhow::{anyhow, ensure, Result};
use rusqlite::{params, OptionalExtension, TransactionBehavior};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::path::Path;
use uuid::Uuid;

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct NativeModelCandidate {
    pub id: String,
    pub capability: String,
    pub role: String,
    pub version: u32,
    pub job_id: String,
    pub spec_sha256: String,
    pub trainer_sha256: String,
    pub architecture_id: String,
    pub architecture_revision: String,
    pub artifact_sha256: String,
    pub artifact_bytes: u64,
    pub evaluation_sha256: String,
    pub state: String,
    pub created: f64,
}

impl Store {
    /// Validate a completed job artifact and record it as an inactive native
    /// candidate. The job's evaluator is retained as provenance, not approval.
    pub fn register_native_candidate(
        &self,
        job_id: &str,
        artifact_root: &Path,
    ) -> Result<NativeModelCandidate> {
        crate::security::authorize("human-cli", "model.register")?;
        let job = self.training_job(job_id)?;
        ensure!(
            job.state == TrainingJobState::Completed,
            "Only completed training jobs can register candidates"
        );
        ensure!(
            job.spec.format_version == 2
                && job.spec.trainer_id == training_jobs::NOESIS_ROLE_TRAINER_ID
                && job.spec.trainer_revision == training_jobs::NOESIS_ROLE_TRAINER_REVISION
                && job.spec.role == "solver"
                && job.spec.architecture_id == training_jobs::NOESIS_ROLE_ARCHITECTURE_ID,
            "Native candidates require the supported supervised Noesis Solver job contract"
        );
        let trainer_sha256 = job
            .trainer_sha256
            .as_deref()
            .ok_or_else(|| anyhow!("Training job has no pinned trainer"))?;
        let result: TrainingResult = serde_json::from_str(
            job.result_json
                .as_deref()
                .ok_or_else(|| anyhow!("Completed training job has no result"))?,
        )?;
        let artifact = self.read_training_job_blob(&job, "artifact", artifact_root)?;
        let evaluation = self.read_training_job_blob(&job, "evaluation", artifact_root)?;
        let evaluation: serde_json::Value =
            crate::strict_json::value(&evaluation, training_jobs::MAX_JOB_RESULT_BYTES)?;
        let (train_instances, test_instances) = match job.spec.trainer_config.as_ref() {
            Some(training_jobs::TrainingJobConfig::NoesisRoles {
                train_instances,
                test_instances,
                ..
            }) => (*train_instances, *test_instances),
            _ => {
                return Err(anyhow!(
                    "Native Solver candidate has no pinned role configuration"
                ))
            }
        };
        let expected_updates = u64::from(job.spec.max_epochs)
            .checked_mul(u64::from(train_instances))
            .ok_or_else(|| anyhow!("Training optimizer update total overflow"))?;
        let identity = evaluation.get("dataset_identity");
        ensure!(
            evaluation
                .get("evaluator_independent")
                .and_then(serde_json::Value::as_bool)
                == Some(false)
                && evaluation
                    .get("evaluator_id")
                    .and_then(serde_json::Value::as_str)
                    == Some(result.evaluator_id.as_str())
                && evaluation
                    .get("held_out_examples")
                    .and_then(serde_json::Value::as_u64)
                    == Some(u64::from(test_instances))
                && evaluation
                    .get("metric_name")
                    .and_then(serde_json::Value::as_str)
                    == Some(result.metric_name.as_str())
                && result.metric_name == "solver_trajectory_success_rate"
                && evaluation
                    .get("metric_value")
                    .and_then(serde_json::Value::as_f64)
                    == Some(result.metric_value)
                && evaluation
                    .get("trainer_sha256")
                    .and_then(serde_json::Value::as_str)
                    == Some(trainer_sha256)
                && evaluation
                    .get("optimizer_updates")
                    .and_then(serde_json::Value::as_u64)
                    == Some(expected_updates)
                && identity
                    .and_then(|value| value.get("role"))
                    .and_then(serde_json::Value::as_str)
                    == Some(job.spec.role.as_str())
                && identity
                    .and_then(|value| value.get("seed"))
                    .and_then(serde_json::Value::as_u64)
                    == Some(job.spec.seed)
                && identity
                    .and_then(|value| value.get("dataset_sha256"))
                    .and_then(serde_json::Value::as_str)
                    == Some(job.spec.dataset_sha256.as_str())
                && identity
                    .and_then(|value| value.get("train_split_sha256"))
                    .and_then(serde_json::Value::as_str)
                    == Some(job.spec.train_split_sha256.as_str())
                && identity
                    .and_then(|value| value.get("validation_split_sha256"))
                    .and_then(serde_json::Value::as_str)
                    == Some(job.spec.validation_split_sha256.as_str())
                && identity
                    .and_then(|value| value.get("test_split_sha256"))
                    .and_then(serde_json::Value::as_str)
                    == Some(job.spec.test_split_sha256.as_str()),
            "Native candidate provenance requires a same-runner Solver evaluation report"
        );
        let (manifest_bytes, checkpoint_bytes) =
            cogfabric_jev_model::modular_noesis::decode_artifact_bundle(&artifact)?;
        let loaded = cogfabric_jev_model::modular_noesis::LoadedModularNoesis::load_bytes_flex(
            &manifest_bytes,
            &checkpoint_bytes,
        )?;
        ensure!(
            loaded.manifest.architecture_id == job.spec.architecture_id
                && loaded.manifest.mechanism.canonical_name() == job.spec.role
                && loaded.manifest.parameter_count <= job.spec.max_trainable_parameters as usize,
            "Native artifact does not match the completed job contract"
        );
        ensure!(
            result.artifact_bytes == artifact.len() as u64
                && result.evaluator_id == "noesis_roles.same_runner_test_split.v1",
            "Training result does not match the supported native artifact lifecycle"
        );
        let created = now();
        let mut connection = self.lock()?;
        let tx = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let persisted: Option<(String, String, Option<String>)> = tx
            .query_row(
                "SELECT state,spec_sha256,trainer_sha256 FROM training_jobs WHERE id=?1",
                [job_id],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .optional()?;
        let (state, spec_sha256, persisted_trainer) =
            persisted.ok_or_else(|| anyhow!("Unknown training job"))?;
        ensure!(
            state == "completed"
                && spec_sha256 == job.spec_sha256
                && persisted_trainer.as_deref() == Some(trainer_sha256),
            "Training job changed during candidate validation"
        );
        let runner_registered: bool = tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM training_runners WHERE trainer_id=?1 AND trainer_revision=?2 AND sha256=?3)",
            params![job.spec.trainer_id, job.spec.trainer_revision, trainer_sha256],
            |row| row.get(0),
        )?;
        ensure!(
            runner_registered,
            "Training job trainer is no longer registered"
        );
        let previous: Option<u32> = tx.query_row(
            "SELECT max(version) FROM native_model_candidates WHERE capability=?1 AND role=?2",
            params![job.spec.capability, job.spec.role],
            |row| row.get::<_, Option<u32>>(0),
        )?;
        let version = previous
            .unwrap_or(0)
            .checked_add(1)
            .ok_or_else(|| anyhow!("Native candidate version exhausted"))?;
        let id = Uuid::new_v4().to_string();
        let artifact_sha256 = result.artifact_sha256.clone();
        let candidate = NativeModelCandidate {
            id: id.clone(),
            capability: job.spec.capability.clone(),
            role: job.spec.role.clone(),
            version,
            job_id: job.id,
            spec_sha256: job.spec_sha256,
            trainer_sha256: trainer_sha256.to_owned(),
            architecture_id: job.spec.architecture_id,
            architecture_revision: job.spec.architecture_revision,
            artifact_sha256,
            artifact_bytes: result.artifact_bytes,
            evaluation_sha256: result.evaluation_sha256,
            state: "inactive".into(),
            created,
        };
        tx.execute(
            "INSERT INTO native_model_candidates(id,capability,role,version,job_id,spec_sha256,trainer_sha256,architecture_id,architecture_revision,artifact_sha256,artifact_bytes,evaluation_sha256,state,created) VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,'inactive',?13)",
            params![candidate.id,candidate.capability,candidate.role,candidate.version,candidate.job_id,candidate.spec_sha256,candidate.trainer_sha256,candidate.architecture_id,candidate.architecture_revision,candidate.artifact_sha256,candidate.artifact_bytes,candidate.evaluation_sha256,candidate.created],
        )?;
        tx.execute(
            "INSERT INTO native_model_candidate_events(candidate_id,kind,payload_json,created) VALUES(?1,'registered_inactive',?2,?3)",
            params![candidate.id, serde_json::to_string(&json!({"job_id":candidate.job_id,"state":"inactive","evaluation_independent":false}))?, candidate.created],
        )?;
        tx.commit()?;
        Ok(candidate)
    }

    pub fn native_model_candidates(&self) -> Result<Vec<NativeModelCandidate>> {
        let db = self.lock()?;
        let mut statement = db.prepare(
            "SELECT id,capability,role,version,job_id,spec_sha256,trainer_sha256,architecture_id,architecture_revision,artifact_sha256,artifact_bytes,evaluation_sha256,state,created FROM native_model_candidates ORDER BY capability,role,version DESC LIMIT 1024",
        )?;
        let rows = statement.query_map([], |row| {
            Ok(NativeModelCandidate {
                id: row.get(0)?,
                capability: row.get(1)?,
                role: row.get(2)?,
                version: row.get(3)?,
                job_id: row.get(4)?,
                spec_sha256: row.get(5)?,
                trainer_sha256: row.get(6)?,
                architecture_id: row.get(7)?,
                architecture_revision: row.get(8)?,
                artifact_sha256: row.get(9)?,
                artifact_bytes: row.get(10)?,
                evaluation_sha256: row.get(11)?,
                state: row.get(12)?,
                created: row.get(13)?,
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    /// Return the verified content-addressed bundle for one inactive candidate.
    pub fn native_candidate_bundle(
        &self,
        candidate_id: &str,
        artifact_root: &Path,
    ) -> Result<(NativeModelCandidate, Vec<u8>)> {
        crate::security::authorize("human-cli", "model.select")?;
        let candidate = self
            .native_model_candidates()?
            .into_iter()
            .find(|candidate| candidate.id == candidate_id)
            .ok_or_else(|| anyhow!("Unknown native model candidate"))?;
        ensure!(
            candidate.state == "inactive",
            "Native candidate is not inactive"
        );
        let job = self.training_job(&candidate.job_id)?;
        ensure!(
            job.spec_sha256 == candidate.spec_sha256
                && job.spec.capability == candidate.capability
                && job.spec.role == candidate.role
                && job.spec.architecture_id == candidate.architecture_id
                && job.spec.architecture_revision == candidate.architecture_revision
                && job.trainer_sha256.as_deref() == Some(candidate.trainer_sha256.as_str()),
            "Native candidate provenance no longer matches its training job"
        );
        let bundle = self.read_training_job_blob(&job, "artifact", artifact_root)?;
        ensure!(
            bundle.len() as u64 == candidate.artifact_bytes
                && super::sha256(&bundle) == candidate.artifact_sha256,
            "Native candidate artifact integrity check failed"
        );
        let (manifest_bytes, checkpoint_bytes) =
            cogfabric_jev_model::modular_noesis::decode_artifact_bundle(&bundle)?;
        let loaded = cogfabric_jev_model::modular_noesis::LoadedModularNoesis::load_bytes_flex(
            &manifest_bytes,
            &checkpoint_bytes,
        )?;
        ensure!(
            loaded.manifest.architecture_id == candidate.architecture_id
                && loaded.manifest.mechanism.canonical_name() == candidate.role,
            "Native candidate manifest identity changed"
        );
        Ok((candidate, bundle))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::training_jobs::{
        TrainingJobConfig, TrainingJobSpec, TrainingResult, NOESIS_ROLE_ARCHITECTURE_ID,
        NOESIS_ROLE_PARAMETER_COUNT, NOESIS_ROLE_TRAINER_ID, NOESIS_ROLE_TRAINER_REVISION,
    };
    use cogfabric_jev_model::modular_noesis::{
        encode_artifact_bundle, ModularNoesisManifest, ModularNoesisModel, NoesisMechanism,
    };
    use serde_json::json;
    use sha2::{Digest, Sha256};
    use std::os::unix::fs::{DirBuilderExt, PermissionsExt};

    fn hash(bytes: &[u8]) -> String {
        format!("{:x}", Sha256::digest(bytes))
    }

    #[tokio::test]
    async fn completed_bundle_registers_inactive_and_runs_through_engine_by_explicit_approval() {
        let store = std::sync::Arc::new(Store::in_memory().unwrap());
        let root = std::env::temp_dir().join(format!("native-candidate-{}", Uuid::new_v4()));
        let runner_root = root.join("runners");
        let artifact_root = root.join("artifacts");
        std::fs::DirBuilder::new()
            .mode(0o700)
            .recursive(true)
            .create(&runner_root)
            .unwrap();
        let runner = store
            .register_training_runner(
                NOESIS_ROLE_TRAINER_ID,
                NOESIS_ROLE_TRAINER_REVISION,
                b"\x7fELF-reviewed-test-runner",
                &runner_root,
            )
            .unwrap();
        let job_spec = TrainingJobSpec {
            format_version: 2,
            capability: "noesis.solver.navigation".into(),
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
            dataset_sha256: hash(b"dataset"),
            train_split_sha256: hash(b"train"),
            validation_split_sha256: hash(b"validation"),
            test_split_sha256: hash(b"test"),
            source: "fixture".into(),
            license: "CC0".into(),
            seed: 7,
            max_epochs: 1,
            max_updates: 8,
            max_trainable_parameters: NOESIS_ROLE_PARAMETER_COUNT,
            max_wall_seconds: 30,
            max_cuda_vram_bytes: 0,
        };
        let job = store.create_training_job(job_spec).unwrap();
        let running = store
            .start_training_job_with_runner(&job.id, job.revision, &runner.sha256)
            .unwrap();

        let device = cogfabric_jev_model::cpu_device();
        let model =
            ModularNoesisModel::new(NoesisMechanism::Solver, 3, 2, 16, 4, 3, &device).unwrap();
        let checkpoint = cogfabric_jev_model::checkpoint_bytes(&model).unwrap();
        let manifest = ModularNoesisManifest::for_model(
            "native-candidate-test",
            NoesisMechanism::Solver,
            &model,
            8,
            &checkpoint,
        );
        let bundle =
            encode_artifact_bundle(&manifest.to_json_bytes().unwrap(), &checkpoint).unwrap();
        let evaluation = serde_json::to_vec(&json!({
            "evaluator_id":"noesis_roles.same_runner_test_split.v1",
            "evaluator_independent":false,
            "held_out_examples":4,
            "metric_name":"solver_trajectory_success_rate",
            "metric_value":0.5,
            "trainer_sha256":runner.sha256,
            "optimizer_updates":8,
            "dataset_identity":{
                "role":"solver","seed":7,"dataset_sha256":job.spec.dataset_sha256,
                "train_split_sha256":job.spec.train_split_sha256,
                "validation_split_sha256":job.spec.validation_split_sha256,
                "test_split_sha256":job.spec.test_split_sha256
            }
        }))
        .unwrap();
        let result = TrainingResult {
            artifact_sha256: hash(&bundle),
            artifact_bytes: bundle.len() as u64,
            evaluation_sha256: hash(&evaluation),
            evaluation_bytes: evaluation.len() as u64,
            evaluator_id: "noesis_roles.same_runner_test_split.v1".into(),
            held_out_examples: 4,
            metric_name: "solver_trajectory_success_rate".into(),
            metric_value: 0.5,
        };
        store
            .finish_executed_training_job(
                &job.id,
                running.revision,
                result,
                &bundle,
                &evaluation,
                &artifact_root,
            )
            .unwrap();

        let candidate = store
            .register_native_candidate(&job.id, &artifact_root)
            .unwrap();
        assert_eq!(candidate.state, "inactive");
        assert_eq!(candidate.role, "solver");
        assert_eq!(candidate.version, 1);
        assert_eq!(
            store.native_model_candidates().unwrap(),
            vec![candidate.clone()]
        );
        assert!(store
            .register_native_candidate(&job.id, &artifact_root)
            .is_err());
        let (_, registered_bundle) = store
            .native_candidate_bundle(&candidate.id, &artifact_root)
            .unwrap();
        let (manifest_bytes, checkpoint_bytes) =
            cogfabric_jev_model::modular_noesis::decode_artifact_bundle(&registered_bundle)
                .unwrap();
        let loaded = cogfabric_jev_model::modular_noesis::LoadedModularNoesis::load_bytes_flex(
            &manifest_bytes,
            &checkpoint_bytes,
        )
        .unwrap();
        let state = loaded.initialize_state(vec!["entity-a".into()]).unwrap();
        let engine = crate::engine::Engine::new(crate::config::Config::default(), store.clone())
            .with_registered_modular_noesis_candidates(
                [(
                    NoesisMechanism::Solver,
                    (candidate.clone(), registered_bundle),
                )]
                .into_iter()
                .collect(),
                true,
            )
            .unwrap();
        let inference = engine
            .infer_modular_noesis(
                NoesisMechanism::Solver,
                cogfabric_jev_model::modular_noesis::ModularNoesisInput::new(
                    vec![0.1, 0.2, 0.3],
                    vec![0.4, 0.5],
                ),
                vec![1],
                vec![0.0; 4],
                state,
                1,
                0.99,
                std::future::pending::<()>(),
            )
            .await
            .unwrap();
        assert_eq!(inference.mechanism, NoesisMechanism::Solver);
        assert_eq!(inference.status, "unverified");
        assert!(!inference.verified);
        let trace = store.task(&inference.task_id).unwrap();
        let dispatch = trace["events"]
            .as_array()
            .unwrap()
            .iter()
            .find(|event| event["kind"] == "jev_modular_dispatch")
            .unwrap();
        assert_eq!(dispatch["payload"]["native_candidate_id"], candidate.id);
        assert_eq!(
            dispatch["payload"]["native_candidate_version"],
            candidate.version
        );
        let db = store.lock().unwrap();
        assert!(db
            .execute("UPDATE native_model_candidates SET state='active'", [])
            .is_err());
        assert!(db
            .execute("DELETE FROM native_model_candidates", [])
            .is_err());
        drop(db);
        let artifact_path = artifact_root
            .join(&candidate.job_id)
            .join(format!("{}.artifact", candidate.artifact_sha256));
        std::fs::set_permissions(&artifact_path, std::fs::Permissions::from_mode(0o600)).unwrap();
        std::fs::write(&artifact_path, b"tampered bundle").unwrap();
        assert!(store
            .native_candidate_bundle(&candidate.id, &artifact_root)
            .is_err());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn schema_thirteen_database_migrates_with_empty_native_registry() {
        let root = std::env::temp_dir().join(format!("native-candidate-v13-{}", Uuid::new_v4()));
        std::fs::create_dir(&root).unwrap();
        let database = root.join("fabric.sqlite3");
        let store = Store::open(&database).unwrap();
        drop(store);
        let connection = rusqlite::Connection::open(&database).unwrap();
        connection
            .execute_batch(
                "DROP TRIGGER native_model_candidate_events_no_delete;
                 DROP TRIGGER native_model_candidate_events_no_update;
                 DROP INDEX native_model_candidate_events_candidate;
                 DROP TRIGGER episodic_memory_audit_no_delete; DROP TRIGGER episodic_memory_audit_no_update; DROP INDEX episodic_memory_audit_record; DROP TABLE episodic_memory_audit; DROP TRIGGER episodic_memory_revocations_no_delete; DROP TRIGGER episodic_memory_revocations_no_update; DROP TABLE episodic_memory_revocations; DROP INDEX episodic_memory_tags_lookup; DROP TRIGGER episodic_memory_tags_no_delete; DROP TRIGGER episodic_memory_tags_no_update; DROP TRIGGER episodic_memory_tags_quota; DROP TABLE episodic_memory_tags; DROP TRIGGER episodic_memory_records_no_delete; DROP TRIGGER episodic_memory_records_no_update; DROP TRIGGER episodic_memory_records_quota; DROP TABLE episodic_memory_records; DROP TABLE native_model_candidate_events;
                 DROP TRIGGER native_model_candidates_no_delete;
                 DROP TRIGGER native_model_candidates_no_update;
                 DROP INDEX native_model_candidates_role_version;
                 DROP TABLE native_model_candidates;
                 PRAGMA user_version=13;",
            )
            .unwrap();
        drop(connection);
        let migrated = Store::open(&database).unwrap();
        assert!(migrated.native_model_candidates().unwrap().is_empty());
        assert_eq!(
            migrated
                .lock()
                .unwrap()
                .pragma_query_value(None, "user_version", |row| row.get::<_, i64>(0))
                .unwrap(),
            crate::store::CURRENT_SCHEMA_VERSION
        );
        drop(migrated);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn schema_fourteen_migration_rolls_back_on_table_conflict() {
        let root =
            std::env::temp_dir().join(format!("native-candidate-conflict-{}", Uuid::new_v4()));
        std::fs::create_dir(&root).unwrap();
        let database = root.join("fabric.sqlite3");
        let store = Store::open(&database).unwrap();
        drop(store);
        let connection = rusqlite::Connection::open(&database).unwrap();
        connection
            .execute_batch(
                "DROP TRIGGER native_model_candidate_events_no_delete;
                 DROP TRIGGER native_model_candidate_events_no_update;
                 DROP INDEX native_model_candidate_events_candidate;
                 DROP TRIGGER episodic_memory_audit_no_delete; DROP TRIGGER episodic_memory_audit_no_update; DROP INDEX episodic_memory_audit_record; DROP TABLE episodic_memory_audit; DROP TRIGGER episodic_memory_revocations_no_delete; DROP TRIGGER episodic_memory_revocations_no_update; DROP TABLE episodic_memory_revocations; DROP INDEX episodic_memory_tags_lookup; DROP TRIGGER episodic_memory_tags_no_delete; DROP TRIGGER episodic_memory_tags_no_update; DROP TRIGGER episodic_memory_tags_quota; DROP TABLE episodic_memory_tags; DROP TRIGGER episodic_memory_records_no_delete; DROP TRIGGER episodic_memory_records_no_update; DROP TRIGGER episodic_memory_records_quota; DROP TABLE episodic_memory_records; DROP TABLE native_model_candidate_events;
                 DROP TRIGGER native_model_candidates_no_delete;
                 DROP TRIGGER native_model_candidates_no_update;
                 DROP INDEX native_model_candidates_role_version;
                 DROP TABLE native_model_candidates;
                 CREATE TABLE native_model_candidates(conflict INTEGER);
                 PRAGMA user_version=13;",
            )
            .unwrap();
        drop(connection);
        assert!(Store::open(&database).is_err());
        let connection = rusqlite::Connection::open(&database).unwrap();
        assert_eq!(
            connection
                .pragma_query_value(None, "user_version", |row| row.get::<_, i64>(0))
                .unwrap(),
            13
        );
        drop(connection);
        std::fs::remove_dir_all(root).unwrap();
    }
}
