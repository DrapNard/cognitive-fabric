//! Durable, operator-authorized queue for gap-bound source acquisition.
//!
//! Queue rows pin the exact gap event, catalog path and digest, output bundle,
//! and retrieval skill. Leases make crashed workers recoverable without
//! allowing stale workers to complete a reclaimed job.

use super::{expert_requirements, now, sha256, Store};
use anyhow::{bail, ensure, Context, Result};
use rusqlite::{params, OptionalExtension, Row};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::{Component, Path};
use uuid::Uuid;

pub const MAX_ACQUISITION_JOBS: u64 = 4096;
pub const MAX_ACQUISITION_JOB_EVENTS: u32 = 1000;
pub const MAX_LEASE_SECONDS: u64 = 900;
pub const MAX_ATTEMPTS: u32 = 5;
pub const MAX_RESULT_BYTES: usize = 65_536;

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct EvolutionAcquisitionJobSpec {
    pub task_id: String,
    pub capability: String,
    pub gap_event_id: i64,
    pub gap_checksum: String,
    pub catalog_path: String,
    pub catalog_sha256: String,
    pub output_bundle: String,
    pub skill: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct EvolutionAcquisitionJob {
    pub id: String,
    pub task_id: String,
    pub capability: String,
    pub gap_event_id: i64,
    pub gap_checksum: String,
    pub catalog_path: String,
    pub catalog_sha256: String,
    pub output_bundle: String,
    pub skill: String,
    pub state: String,
    pub attempts: u32,
    pub revision: u32,
    pub lease_owner: Option<String>,
    #[serde(skip)]
    pub lease_token: Option<String>,
    pub lease_expires: Option<f64>,
    pub result: Option<Value>,
    pub error: Option<String>,
    pub created: f64,
    pub updated: f64,
}

impl Store {
    /// Enqueue one source acquisition from an operator-approved, exact catalog.
    /// Repeating the same request returns its original immutable queue record.
    pub fn create_evolution_acquisition_job(
        &self,
        spec: EvolutionAcquisitionJobSpec,
    ) -> Result<EvolutionAcquisitionJob> {
        crate::security::authorize("human-cli", "candidate.acquire")?;
        validate_spec(&spec)?;

        let mut db = self.lock()?;
        let tx = db.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        expert_requirements::validate_current_gap_pin(
            &tx,
            &spec.task_id,
            spec.gap_event_id,
            &spec.gap_checksum,
            &spec.capability,
        )?;
        let skill_exists: bool = tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM skills WHERE id=?1 AND enabled=1)",
            [&spec.skill],
            |row| row.get(0),
        )?;
        ensure!(skill_exists, "Unknown or disabled retrieval skill");

        if let Some(existing) = query_job_by_spec(&tx, &spec)? {
            tx.commit()?;
            return Ok(existing);
        }
        let count: u64 = tx.query_row(
            "SELECT count(*) FROM evolution_acquisition_jobs",
            [],
            |row| row.get(0),
        )?;
        ensure!(
            count < MAX_ACQUISITION_JOBS,
            "Acquisition job capacity exhausted"
        );

        let id = Uuid::new_v4().to_string();
        let timestamp = now();
        tx.execute(
            "INSERT INTO evolution_acquisition_jobs(id,task_id,capability,gap_event_id,gap_checksum,catalog_path,catalog_sha256,output_bundle,skill,state,attempts,revision,lease_owner,lease_token,lease_expires,result_json,error,created,updated) VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,'queued',0,0,NULL,NULL,NULL,NULL,NULL,?10,?10)",
            params![id,spec.task_id,spec.capability,spec.gap_event_id,spec.gap_checksum,spec.catalog_path,spec.catalog_sha256,spec.output_bundle,spec.skill,timestamp],
        )?;
        append_event(
            &tx,
            &id,
            0,
            "created",
            serde_json::json!({"gap_event_id":spec.gap_event_id,"catalog_sha256":spec.catalog_sha256}),
        )?;
        let job = query_job(&tx, &id)?.context("New acquisition job was not persisted")?;
        tx.commit()?;
        Ok(job)
    }

    /// Return the newest bounded acquisition jobs for operator inspection.
    pub fn list_evolution_acquisition_jobs(
        &self,
        task_id: Option<&str>,
        limit: usize,
    ) -> Result<Vec<EvolutionAcquisitionJob>> {
        crate::security::authorize("human-cli", "candidate.acquire")?;
        ensure!(
            (1..=256).contains(&limit),
            "Job list limit must be between 1 and 256"
        );
        if let Some(task_id) = task_id {
            Uuid::parse_str(task_id)?;
        }
        let db = self.lock()?;
        let mut statement = db.prepare(
            "SELECT id,task_id,capability,gap_event_id,gap_checksum,catalog_path,catalog_sha256,output_bundle,skill,state,attempts,revision,lease_owner,lease_token,lease_expires,result_json,error,created,updated FROM evolution_acquisition_jobs WHERE (?1 IS NULL OR task_id=?1) ORDER BY created DESC,id DESC LIMIT ?2",
        )?;
        let rows = statement.query_map(params![task_id, limit as i64], job_from_row)?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .context("Could not read acquisition job inventory")
    }

    /// Claim the oldest queued or lease-expired job. Each claim receives a new
    /// token; a previous worker cannot complete after another process recovers it.
    pub fn claim_evolution_acquisition_job(
        &self,
        worker_id: &str,
        lease_seconds: u64,
    ) -> Result<Option<EvolutionAcquisitionJob>> {
        crate::security::authorize("human-cli", "candidate.acquire")?;
        claim_at(self, worker_id, lease_seconds, now())
    }

    /// Complete a claimed job with its bounded provenance report.
    pub fn complete_evolution_acquisition_job(
        &self,
        job_id: &str,
        lease_token: &str,
        result: Value,
    ) -> Result<EvolutionAcquisitionJob> {
        crate::security::authorize("human-cli", "candidate.acquire")?;
        Uuid::parse_str(job_id)?;
        Uuid::parse_str(lease_token)?;
        let result_json = serde_json::to_string(&result)?;
        ensure!(
            result_json.len() <= MAX_RESULT_BYTES,
            "Acquisition job result exceeds its byte limit"
        );
        let mut db = self.lock()?;
        let tx = db.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let job = query_job(&tx, job_id)?.context("Unknown acquisition job")?;
        expert_requirements::validate_gap_pin(
            &tx,
            &job.task_id,
            job.gap_event_id,
            &job.gap_checksum,
            &job.capability,
        )?;
        let revision = active_lease_revision(&job, lease_token)?;
        let timestamp = now();
        let changed = tx.execute(
            "UPDATE evolution_acquisition_jobs SET state='succeeded',revision=?2,lease_owner=NULL,lease_token=NULL,lease_expires=NULL,result_json=?3,error=NULL,updated=?4 WHERE id=?1 AND state='running' AND lease_token=?5 AND lease_expires>?4",
            params![job_id,revision+1,result_json,timestamp,lease_token],
        )?;
        ensure!(
            changed == 1,
            "Acquisition job lease expired or was replaced"
        );
        append_event(
            &tx,
            job_id,
            revision + 1,
            "completed",
            serde_json::json!({"result_sha256":sha256(result_json.as_bytes())}),
        )?;
        let completed = query_job(&tx, job_id)?.context("Completed acquisition job disappeared")?;
        tx.commit()?;
        Ok(completed)
    }

    /// Fail a claimed job with a small stable reason code; arbitrary error text
    /// is deliberately not retained in the durable queue.
    pub fn fail_evolution_acquisition_job(
        &self,
        job_id: &str,
        lease_token: &str,
        reason_code: &str,
    ) -> Result<EvolutionAcquisitionJob> {
        crate::security::authorize("human-cli", "candidate.acquire")?;
        Uuid::parse_str(job_id)?;
        Uuid::parse_str(lease_token)?;
        ensure!(
            crate::registry::identifier(reason_code),
            "Invalid acquisition failure code"
        );
        let mut db = self.lock()?;
        let tx = db.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let job = query_job(&tx, job_id)?.context("Unknown acquisition job")?;
        let revision = active_lease_revision(&job, lease_token)?;
        let timestamp = now();
        let changed = tx.execute(
            "UPDATE evolution_acquisition_jobs SET state='failed',revision=?2,lease_owner=NULL,lease_token=NULL,lease_expires=NULL,result_json=NULL,error=?3,updated=?4 WHERE id=?1 AND state='running' AND lease_token=?5 AND lease_expires>?4",
            params![job_id,revision+1,reason_code,timestamp,lease_token],
        )?;
        ensure!(
            changed == 1,
            "Acquisition job lease expired or was replaced"
        );
        append_event(
            &tx,
            job_id,
            revision + 1,
            "failed",
            serde_json::json!({"reason_code":reason_code}),
        )?;
        let failed = query_job(&tx, job_id)?.context("Failed acquisition job disappeared")?;
        tx.commit()?;
        Ok(failed)
    }
}

fn validate_spec(spec: &EvolutionAcquisitionJobSpec) -> Result<()> {
    Uuid::parse_str(&spec.task_id)?;
    ensure!(
        crate::registry::identifier(&spec.capability),
        "Invalid capability identity"
    );
    ensure!(spec.gap_event_id > 0, "Invalid capability-gap event ID");
    ensure!(
        valid_sha256(&spec.gap_checksum),
        "Invalid capability-gap checksum"
    );
    ensure!(
        valid_sha256(&spec.catalog_sha256),
        "Invalid catalog checksum"
    );
    ensure!(
        crate::registry::identifier(&spec.skill),
        "Invalid retrieval skill identity"
    );
    validate_pinned_path(&spec.catalog_path, "catalog")?;
    validate_pinned_path(&spec.output_bundle, "output bundle")?;
    ensure!(
        spec.catalog_path != spec.output_bundle,
        "Catalog and output paths must differ"
    );
    Ok(())
}

fn validate_pinned_path(path: &str, name: &str) -> Result<()> {
    ensure!(
        !path.is_empty() && path.len() <= 4096,
        "Invalid {name} path length"
    );
    let path = Path::new(path);
    ensure!(path.is_absolute(), "{name} path must be absolute");
    ensure!(
        path.components()
            .all(|component| !matches!(component, Component::ParentDir)),
        "{name} path cannot traverse parent directories"
    );
    ensure!(path.to_str().is_some(), "{name} path must be UTF-8");
    Ok(())
}

fn valid_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
}

fn claim_at(
    store: &Store,
    worker_id: &str,
    lease_seconds: u64,
    timestamp: f64,
) -> Result<Option<EvolutionAcquisitionJob>> {
    ensure!(
        crate::registry::identifier(worker_id) && worker_id.len() <= 64,
        "Invalid acquisition worker identity"
    );
    ensure!(
        (1..=MAX_LEASE_SECONDS).contains(&lease_seconds),
        "Acquisition lease must be between 1 and 900 seconds"
    );
    let mut db = store.lock()?;
    let tx = db.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
    for _ in 0..MAX_ACQUISITION_JOBS {
        let candidate: Option<EvolutionAcquisitionJob> = tx
            .query_row(
                "SELECT id,task_id,capability,gap_event_id,gap_checksum,catalog_path,catalog_sha256,output_bundle,skill,state,attempts,revision,lease_owner,lease_token,lease_expires,result_json,error,created,updated FROM evolution_acquisition_jobs WHERE state='queued' OR (state='running' AND lease_expires<=?1) ORDER BY created,id LIMIT 1",
                [timestamp],
                job_from_row,
            )
            .optional()?;
        let Some(job) = candidate else {
            tx.commit()?;
            return Ok(None);
        };
        let stale = expert_requirements::validate_current_gap_pin(
            &tx,
            &job.task_id,
            job.gap_event_id,
            &job.gap_checksum,
            &job.capability,
        )
        .is_err();
        let next_revision = job.revision + 1;
        if stale || job.attempts >= MAX_ATTEMPTS {
            let reason = if stale {
                "stale_gap"
            } else {
                "attempts_exhausted"
            };
            tx.execute(
                "UPDATE evolution_acquisition_jobs SET state='failed',revision=?2,lease_owner=NULL,lease_token=NULL,lease_expires=NULL,error=?3,updated=?4 WHERE id=?1",
                params![job.id,next_revision,reason,timestamp],
            )?;
            append_event(
                &tx,
                &job.id,
                next_revision,
                "failed",
                serde_json::json!({"reason_code":reason}),
            )?;
            continue;
        }
        let token = Uuid::new_v4().to_string();
        let lease_expires = timestamp + lease_seconds as f64;
        let recovered = job.state == "running";
        let changed = tx.execute(
            "UPDATE evolution_acquisition_jobs SET state='running',attempts=?2,revision=?3,lease_owner=?4,lease_token=?5,lease_expires=?6,result_json=NULL,error=NULL,updated=?7 WHERE id=?1 AND revision=?8 AND (state='queued' OR (state='running' AND lease_expires<=?7))",
            params![job.id,job.attempts+1,next_revision,worker_id,token,lease_expires,timestamp,job.revision],
        )?;
        ensure!(changed == 1, "Acquisition job was claimed concurrently");
        append_event(
            &tx,
            &job.id,
            next_revision,
            if recovered { "recovered" } else { "claimed" },
            serde_json::json!({"worker":worker_id,"attempt":job.attempts+1}),
        )?;
        let claimed = query_job(&tx, &job.id)?.context("Claimed acquisition job disappeared")?;
        tx.commit()?;
        return Ok(Some(claimed));
    }
    bail!("Acquisition queue scan exceeded its record bound")
}

fn active_lease_revision(job: &EvolutionAcquisitionJob, token: &str) -> Result<u32> {
    ensure!(job.state == "running", "Acquisition job is not running");
    ensure!(
        job.lease_token.as_deref() == Some(token),
        "Acquisition job lease token mismatch"
    );
    ensure!(
        job.lease_expires.is_some_and(|expires| expires > now()),
        "Acquisition job lease expired"
    );
    Ok(job.revision)
}

fn query_job_by_spec(
    db: &rusqlite::Connection,
    spec: &EvolutionAcquisitionJobSpec,
) -> Result<Option<EvolutionAcquisitionJob>> {
    db.query_row(
        "SELECT id,task_id,capability,gap_event_id,gap_checksum,catalog_path,catalog_sha256,output_bundle,skill,state,attempts,revision,lease_owner,lease_token,lease_expires,result_json,error,created,updated FROM evolution_acquisition_jobs WHERE task_id=?1 AND capability=?2 AND gap_event_id=?3 AND gap_checksum=?4 AND catalog_path=?5 AND catalog_sha256=?6 AND output_bundle=?7 AND skill=?8",
        params![spec.task_id,spec.capability,spec.gap_event_id,spec.gap_checksum,spec.catalog_path,spec.catalog_sha256,spec.output_bundle,spec.skill],
        job_from_row,
    )
    .optional()
    .map_err(Into::into)
}

fn query_job(db: &rusqlite::Connection, id: &str) -> Result<Option<EvolutionAcquisitionJob>> {
    db.query_row(
        "SELECT id,task_id,capability,gap_event_id,gap_checksum,catalog_path,catalog_sha256,output_bundle,skill,state,attempts,revision,lease_owner,lease_token,lease_expires,result_json,error,created,updated FROM evolution_acquisition_jobs WHERE id=?1",
        [id],
        job_from_row,
    )
    .optional()
    .map_err(Into::into)
}

fn job_from_row(row: &Row<'_>) -> rusqlite::Result<EvolutionAcquisitionJob> {
    let result: Option<String> = row.get(15)?;
    Ok(EvolutionAcquisitionJob {
        id: row.get(0)?,
        task_id: row.get(1)?,
        capability: row.get(2)?,
        gap_event_id: row.get(3)?,
        gap_checksum: row.get(4)?,
        catalog_path: row.get(5)?,
        catalog_sha256: row.get(6)?,
        output_bundle: row.get(7)?,
        skill: row.get(8)?,
        state: row.get(9)?,
        attempts: row.get(10)?,
        revision: row.get(11)?,
        lease_owner: row.get(12)?,
        lease_token: row.get(13)?,
        lease_expires: row.get(14)?,
        result: result.and_then(|raw| serde_json::from_str(&raw).ok()),
        error: row.get(16)?,
        created: row.get(17)?,
        updated: row.get(18)?,
    })
}

fn append_event(
    db: &rusqlite::Connection,
    job_id: &str,
    revision: u32,
    kind: &str,
    payload: Value,
) -> Result<()> {
    ensure!(
        revision <= MAX_ACQUISITION_JOB_EVENTS,
        "Acquisition job history exhausted"
    );
    let payload_json = serde_json::to_string(&payload)?;
    ensure!(
        payload_json.len() <= 4096,
        "Acquisition job event exceeds its byte limit"
    );
    db.execute(
        "INSERT INTO evolution_acquisition_job_events(job_id,revision,kind,payload_json,created) VALUES(?1,?2,?3,?4,?5)",
        params![job_id,revision,kind,payload_json,now()],
    )?;
    Ok(())
}

#[cfg(test)]
fn claim_at_for_test(
    store: &Store,
    worker_id: &str,
    lease_seconds: u64,
    timestamp: f64,
) -> Result<Option<EvolutionAcquisitionJob>> {
    claim_at(store, worker_id, lease_seconds, timestamp)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{security, store};

    fn setup() -> (Store, EvolutionAcquisitionJobSpec) {
        assert!(security::authorize("human-cli", "candidate.acquire").is_ok());
        let store = Store::in_memory().unwrap();
        store::bootstrap(&store).unwrap();
        store
            .ensure_skill("rust.runtime", "Runtime references", &["rust".into()])
            .unwrap();
        let task = store
            .create_task("Find a source for rust.runtime", "standard")
            .unwrap();
        let event_id = store
            .event_with_id(
                &task,
                "capability_gap",
                "praxis",
                serde_json::json!({"missing":["rust.runtime"]}),
            )
            .unwrap() as i64;
        let payload: String = store
            .lock()
            .unwrap()
            .query_row(
                "SELECT payload FROM events WHERE id=?1",
                [event_id],
                |row| row.get(0),
            )
            .unwrap();
        let spec = EvolutionAcquisitionJobSpec {
            task_id: task,
            capability: "rust.runtime".into(),
            gap_event_id: event_id,
            gap_checksum: sha256(payload.as_bytes()),
            catalog_path: "/etc/cogfabric/source-catalog-v2.json".into(),
            catalog_sha256: "a".repeat(64),
            output_bundle: "/var/lib/cogfabric/acquired/runtime-fixture".into(),
            skill: "rust.runtime".into(),
        };
        (store, spec)
    }

    #[test]
    fn enqueue_is_idempotent_and_job_pins_are_immutable() {
        let (store, spec) = setup();
        let first = store
            .create_evolution_acquisition_job(spec.clone())
            .unwrap();
        let repeated = store
            .create_evolution_acquisition_job(spec.clone())
            .unwrap();
        assert_eq!(first.id, repeated.id);
        assert_eq!(first.state, "queued");
        assert_eq!(
            store
                .list_evolution_acquisition_jobs(None, 10)
                .unwrap()
                .len(),
            1
        );
        assert!(store
            .lock()
            .unwrap()
            .execute(
                "UPDATE evolution_acquisition_jobs SET catalog_sha256=?2 WHERE id=?1",
                params![first.id, "b".repeat(64)]
            )
            .is_err());
        assert_eq!(
            store
                .lock()
                .unwrap()
                .query_row(
                    "SELECT count(*) FROM evolution_acquisition_job_events WHERE job_id=?1",
                    [&first.id],
                    |row| row.get::<_, i64>(0)
                )
                .unwrap(),
            1
        );
    }

    #[test]
    fn lease_recovery_replaces_token_and_terminal_completion_is_immutable() {
        let (store, spec) = setup();
        let queued = store.create_evolution_acquisition_job(spec).unwrap();
        let timestamp = now();
        let first = claim_at_for_test(&store, "evolution.worker.1", 10, timestamp)
            .unwrap()
            .unwrap();
        assert_eq!(first.id, queued.id);
        assert_eq!(first.attempts, 1);
        assert!(
            claim_at_for_test(&store, "evolution.worker.2", 10, timestamp + 5.0)
                .unwrap()
                .is_none()
        );
        let recovered = claim_at_for_test(&store, "evolution.worker.2", 10, timestamp + 11.0)
            .unwrap()
            .unwrap();
        assert_eq!(recovered.id, first.id);
        assert_eq!(recovered.attempts, 2);
        assert_ne!(recovered.lease_token, first.lease_token);
        assert!(store
            .complete_evolution_acquisition_job(
                &first.id,
                first.lease_token.as_deref().unwrap(),
                serde_json::json!({"unused":true})
            )
            .is_err());
        let completed = store
            .complete_evolution_acquisition_job(
                &recovered.id,
                recovered.lease_token.as_deref().unwrap(),
                serde_json::json!({"external_llm_calls":0}),
            )
            .unwrap();
        assert_eq!(completed.state, "succeeded");
        assert!(completed.lease_token.is_none());
        assert!(
            claim_at_for_test(&store, "evolution.worker.3", 10, timestamp + 30.0)
                .unwrap()
                .is_none()
        );
        assert!(store.lock().unwrap().execute(
            "UPDATE evolution_acquisition_jobs SET state='failed',revision=revision+1,error='wrong' WHERE id=?1",
            [&completed.id]
        ).is_err());
    }

    #[test]
    fn stale_gap_is_rejected_when_worker_claims_job() {
        let (store, spec) = setup();
        let queued = store
            .create_evolution_acquisition_job(spec.clone())
            .unwrap();
        store
            .event(
                &spec.task_id,
                "capability_gap",
                "praxis",
                serde_json::json!({"missing":["rust.other"]}),
            )
            .unwrap();
        assert!(claim_at_for_test(&store, "evolution.worker.1", 10, now())
            .unwrap()
            .is_none());
        let job = store
            .list_evolution_acquisition_jobs(Some(&spec.task_id), 10)
            .unwrap();
        assert_eq!(job.len(), 1);
        assert_eq!(job[0].state, "failed");
        assert_eq!(job[0].error.as_deref(), Some("stale_gap"));
        assert_eq!(queued.id, job[0].id);
    }

    #[test]
    fn stale_gap_is_rejected_at_enqueue_and_terminal_failure_is_not_claimable() {
        let (store, spec) = setup();
        let mut stale = spec.clone();
        stale.gap_checksum = "f".repeat(64);
        assert!(store.create_evolution_acquisition_job(stale).is_err());
        let queued = store.create_evolution_acquisition_job(spec).unwrap();
        let claimed = store
            .claim_evolution_acquisition_job("evolution.worker.1", 30)
            .unwrap()
            .unwrap();
        let failed = store
            .fail_evolution_acquisition_job(
                &claimed.id,
                claimed.lease_token.as_deref().unwrap(),
                "network.unavailable",
            )
            .unwrap();
        assert_eq!(failed.state, "failed");
        assert!(store
            .claim_evolution_acquisition_job("evolution.worker.2", 30)
            .unwrap()
            .is_none());
        assert_eq!(failed.id, queued.id);
    }
}
