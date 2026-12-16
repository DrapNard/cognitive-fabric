//! Content-minimized records of terminal task episodes.
//!
//! Episodes contain hashes and bounded operator tags, never raw objectives,
//! answers, conversation text, permissions, or verification claims.

use crate::{security, store::Store};
use anyhow::{bail, ensure, Result};
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

pub const MAX_EPISODIC_RECORDS: u64 = 4096;
pub const MAX_EPISODIC_TAGS: usize = 16;
pub const MAX_EPISODIC_TAG_BYTES: usize = 48;
pub const MAX_EPISODIC_EVIDENCE_EVENTS: u64 = 10_000;
pub const MAX_EPISODIC_EVIDENCE_BYTES: u64 = 1_000_000;
pub const MAX_EPISODIC_OBJECTIVE_BYTES: u64 = 512_000;
pub const MAX_EPISODIC_RESULT_BYTES: u64 = 512_000;
pub const MAX_EPISODIC_SEARCH_LIMIT: u32 = 100;

pub(crate) const SCHEMA_V15: &str = r#"
CREATE TABLE episodic_memory_records (
 id TEXT PRIMARY KEY CHECK(length(CAST(id AS BLOB))=36),
 task_id TEXT NOT NULL UNIQUE REFERENCES tasks(id) ON DELETE RESTRICT,
 task_status TEXT NOT NULL CHECK(task_status IN ('completed','unverified','demo','failed','rejected','exhausted','cancelled','needs_clarification','interrupted')),
 task_mode TEXT NOT NULL CHECK(length(CAST(task_mode AS BLOB)) BETWEEN 1 AND 32),
 objective_sha256 TEXT NOT NULL CHECK(length(objective_sha256)=64 AND objective_sha256 NOT GLOB '*[^0-9a-f]*'),
 result_sha256 TEXT NOT NULL CHECK(length(result_sha256)=64 AND result_sha256 NOT GLOB '*[^0-9a-f]*'),
 evidence_sha256 TEXT NOT NULL CHECK(length(evidence_sha256)=64 AND evidence_sha256 NOT GLOB '*[^0-9a-f]*'),
 record_sha256 TEXT NOT NULL CHECK(length(record_sha256)=64 AND record_sha256 NOT GLOB '*[^0-9a-f]*'),
 created REAL NOT NULL
);
CREATE TRIGGER episodic_memory_records_quota BEFORE INSERT ON episodic_memory_records
WHEN (SELECT count(*) FROM episodic_memory_records)>=4096
BEGIN SELECT RAISE(ABORT,'episodic memory capacity exhausted'); END;
CREATE TRIGGER episodic_memory_records_no_update BEFORE UPDATE ON episodic_memory_records BEGIN
 SELECT RAISE(ABORT,'episodic memory records are immutable'); END;
CREATE TRIGGER episodic_memory_records_no_delete BEFORE DELETE ON episodic_memory_records BEGIN
 SELECT RAISE(ABORT,'episodic memory records are retained'); END;
CREATE TABLE episodic_memory_tags (
 record_id TEXT NOT NULL REFERENCES episodic_memory_records(id) ON DELETE RESTRICT,
 tag TEXT NOT NULL CHECK(length(CAST(tag AS BLOB)) BETWEEN 2 AND 48
   AND tag NOT GLOB '*[^a-z0-9._+-]*'),
 PRIMARY KEY(record_id,tag)
);
CREATE TRIGGER episodic_memory_tags_quota BEFORE INSERT ON episodic_memory_tags
WHEN (SELECT count(*) FROM episodic_memory_tags WHERE record_id=NEW.record_id)>=16
BEGIN SELECT RAISE(ABORT,'episodic memory tag capacity exhausted'); END;
CREATE TRIGGER episodic_memory_tags_no_update BEFORE UPDATE ON episodic_memory_tags BEGIN
 SELECT RAISE(ABORT,'episodic memory tags are immutable'); END;
CREATE TRIGGER episodic_memory_tags_no_delete BEFORE DELETE ON episodic_memory_tags BEGIN
 SELECT RAISE(ABORT,'episodic memory tags are retained'); END;
CREATE INDEX episodic_memory_tags_lookup ON episodic_memory_tags(tag,record_id);
CREATE TABLE episodic_memory_revocations (
 id INTEGER PRIMARY KEY AUTOINCREMENT,
 record_id TEXT NOT NULL UNIQUE REFERENCES episodic_memory_records(id) ON DELETE RESTRICT,
 note TEXT NOT NULL CHECK(length(CAST(note AS BLOB)) BETWEEN 1 AND 256),
 created REAL NOT NULL
);
CREATE TRIGGER episodic_memory_revocations_no_update BEFORE UPDATE ON episodic_memory_revocations BEGIN
 SELECT RAISE(ABORT,'episodic memory revocations are append-only'); END;
CREATE TRIGGER episodic_memory_revocations_no_delete BEFORE DELETE ON episodic_memory_revocations BEGIN
 SELECT RAISE(ABORT,'episodic memory revocations are append-only'); END;
CREATE TABLE episodic_memory_audit (
 id INTEGER PRIMARY KEY AUTOINCREMENT,
 record_id TEXT NOT NULL REFERENCES episodic_memory_records(id) ON DELETE RESTRICT,
 kind TEXT NOT NULL CHECK(kind IN ('published','revoked')),
 payload_json TEXT NOT NULL CHECK(length(CAST(payload_json AS BLOB)) BETWEEN 2 AND 4096),
 created REAL NOT NULL
);
CREATE INDEX episodic_memory_audit_record ON episodic_memory_audit(record_id,id);
CREATE TRIGGER episodic_memory_audit_no_update BEFORE UPDATE ON episodic_memory_audit BEGIN
 SELECT RAISE(ABORT,'episodic memory audit is append-only'); END;
CREATE TRIGGER episodic_memory_audit_no_delete BEFORE DELETE ON episodic_memory_audit BEGIN
 SELECT RAISE(ABORT,'episodic memory audit is append-only'); END;
PRAGMA user_version=15;
"#;

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct EpisodicMemoryRecord {
    pub id: String,
    pub task_id: String,
    pub task_status: String,
    pub task_mode: String,
    pub objective_sha256: String,
    pub result_sha256: String,
    pub evidence_sha256: String,
    pub record_sha256: String,
    /// `operator` records were explicitly published; `verified_engine` records
    /// were captured after a trusted Rust verifier passed.
    pub origin: String,
    pub tags: Vec<String>,
    /// Derived from the separate append-only revocation ledger.
    pub revoked: bool,
    pub created: f64,
}

impl EpisodicMemoryRecord {
    fn digest(&self) -> Result<String> {
        let fields = (
            &self.id,
            &self.task_id,
            &self.task_status,
            &self.task_mode,
            &self.objective_sha256,
            &self.result_sha256,
            &self.evidence_sha256,
            &self.tags,
            self.created,
        );
        let bytes = if self.origin == "operator" {
            // Preserve the record checksum format of schema v15 records.
            serde_json::to_vec(&fields)?
        } else {
            serde_json::to_vec(&("episodic-memory/v2", &self.origin, fields))?
        };
        Ok(crate::store::sha256(&bytes))
    }

    fn validate(&self) -> Result<()> {
        ensure!(
            uuid(&self.id) && uuid(&self.task_id),
            "Invalid episode identity"
        );
        ensure!(terminal_status(&self.task_status), "Invalid episode status");
        ensure!(
            matches!(self.origin.as_str(), "operator" | "verified_engine"),
            "Invalid episode origin"
        );
        ensure!(
            !self.task_mode.is_empty() && self.task_mode.len() <= 32,
            "Invalid episode mode"
        );
        for hash in [
            &self.objective_sha256,
            &self.result_sha256,
            &self.evidence_sha256,
            &self.record_sha256,
        ] {
            ensure!(
                hash.len() == 64
                    && hash
                        .bytes()
                        .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase()),
                "Invalid episode checksum"
            );
        }
        validate_tags(&self.tags)?;
        ensure!(
            self.digest()? == self.record_sha256,
            "Episodic memory integrity check failed"
        );
        Ok(())
    }
}

fn uuid(value: &str) -> bool {
    uuid::Uuid::parse_str(value).is_ok()
}

fn terminal_status(status: &str) -> bool {
    matches!(
        status,
        "completed"
            | "unverified"
            | "demo"
            | "failed"
            | "rejected"
            | "exhausted"
            | "cancelled"
            | "needs_clarification"
            | "interrupted"
    )
}

fn validate_tags(tags: &[String]) -> Result<()> {
    ensure!(
        tags.len() <= MAX_EPISODIC_TAGS,
        "Too many episodic memory tags"
    );
    let mut unique = BTreeSet::new();
    for tag in tags {
        ensure!(
            (2..=MAX_EPISODIC_TAG_BYTES).contains(&tag.len())
                && tag.bytes().all(|byte| byte.is_ascii_lowercase()
                    || byte.is_ascii_digit()
                    || b"._+-".contains(&byte))
                && unique.insert(tag),
            "Invalid or duplicate episodic memory tag"
        );
    }
    Ok(())
}

impl Store {
    /// Publish a hash-only episode for an existing terminal task. Publication
    /// never marks the task verified and never copies its raw content.
    pub fn publish_episodic_memory(
        &self,
        task_id: &str,
        tags: &[String],
    ) -> Result<EpisodicMemoryRecord> {
        security::authorize("human-cli", "episodic_memory.publish")?;
        ensure!(uuid(task_id), "Invalid task identity");
        validate_tags(tags)?;
        let mut db = self.lock()?;
        let tx = db.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        crate::storage::admit(&tx)?;
        if let Some(mut existing) = tx
            .query_row(
                "SELECT id,task_id,task_status,task_mode,objective_sha256,result_sha256,evidence_sha256,record_sha256,origin,created FROM episodic_memory_records WHERE task_id=?1",
                [task_id],
                record_from_row,
            )
            .optional()?
        {
            existing.tags = tags_for(&tx, &existing.id)?;
            existing.revoked = tx.query_row(
                "SELECT EXISTS(SELECT 1 FROM episodic_memory_revocations WHERE record_id=?1)",
                [&existing.id],
                |row| row.get(0),
            )?;
            existing.validate()?;
            validate_source_snapshot(&tx, &existing)?;
            let mut requested_tags = tags.to_vec();
            requested_tags.sort();
            if (existing.origin == "verified_engine" && requested_tags.is_empty())
                || (existing.origin == "operator" && existing.tags == requested_tags)
            {
                tx.commit()?;
                return Ok(existing);
            }
            bail!("An immutable episode already exists for this task")
        }
        let (objective_bytes, result_bytes, status, mode): (u64, u64, String, String) = tx.query_row(
            "SELECT length(CAST(query AS BLOB)),length(CAST(answer AS BLOB)),status,mode FROM tasks WHERE id=?1",
            [task_id],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
        )?;
        ensure!(
            terminal_status(&status),
            "Only terminal task episodes can be published"
        );
        ensure!(
            objective_bytes <= MAX_EPISODIC_OBJECTIVE_BYTES,
            "Task objective exceeds episodic memory bounds"
        );
        ensure!(
            result_bytes <= MAX_EPISODIC_RESULT_BYTES,
            "Task result exceeds episodic memory bounds"
        );
        ensure!(mode.len() <= 32, "Task mode exceeds episodic memory bounds");
        let (objective, result): (String, String) = tx.query_row(
            "SELECT query,answer FROM tasks WHERE id=?1",
            [task_id],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )?;
        let evidence_sha256 = evidence_digest(&tx, task_id)?;
        let mut record = EpisodicMemoryRecord {
            id: uuid::Uuid::new_v4().to_string(),
            task_id: task_id.to_owned(),
            task_status: status,
            task_mode: mode,
            objective_sha256: crate::store::sha256(objective.as_bytes()),
            result_sha256: crate::store::sha256(result.as_bytes()),
            evidence_sha256,
            record_sha256: String::new(),
            origin: "operator".into(),
            tags: tags.to_vec(),
            revoked: false,
            created: now(),
        };
        record.tags.sort();
        record.record_sha256 = record.digest()?;
        record.validate()?;
        tx.execute(
            "INSERT INTO episodic_memory_records(id,task_id,task_status,task_mode,objective_sha256,result_sha256,evidence_sha256,record_sha256,created) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9)",
            params![record.id, record.task_id, record.task_status, record.task_mode, record.objective_sha256, record.result_sha256, record.evidence_sha256, record.record_sha256, record.created],
        )?;
        for tag in &record.tags {
            tx.execute(
                "INSERT INTO episodic_memory_tags(record_id,tag) VALUES (?1,?2)",
                params![record.id, tag],
            )?;
        }
        let payload = serde_json::json!({"task_id":record.task_id,"record_sha256":record.record_sha256,"tags":record.tags});
        tx.execute("INSERT INTO episodic_memory_audit(record_id,kind,payload_json,created) VALUES (?1,'published',?2,?3)", params![record.id, serde_json::to_string(&payload)?, record.created])?;
        tx.execute("INSERT INTO events(task_id,kind,source,payload,created) VALUES (?1,'episodic_memory_publish','human-cli',?2,?3)", params![task_id, serde_json::to_string(&serde_json::json!({"record_id":record.id,"record_sha256":record.record_sha256}))?, record.created])?;
        tx.commit()?;
        Ok(record)
    }

    /// Capture an episode only when the completed task has a matching,
    /// successful trusted-verifier event and its persisted answer still passes
    /// the matching Rust checker. The record contains hashes and metadata only.
    pub(crate) fn capture_verified_episodic_memory(
        &self,
        task_id: &str,
    ) -> Result<Option<EpisodicMemoryRecord>> {
        ensure!(uuid(task_id), "Invalid task identity");
        let mut db = self.lock()?;
        let tx = db.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        crate::storage::admit(&tx)?;
        let task = tx
            .query_row(
                "SELECT query,answer,status,mode FROM tasks WHERE id=?1",
                [task_id],
                |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, String>(2)?,
                        row.get::<_, String>(3)?,
                    ))
                },
            )
            .optional()?;
        let Some((objective, result, status, mode)) = task else {
            bail!("Cannot capture an episode for an unknown task")
        };
        if status != "completed"
            || objective.len() as u64 > MAX_EPISODIC_OBJECTIVE_BYTES
            || result.len() as u64 > MAX_EPISODIC_RESULT_BYTES
            || mode.is_empty()
            || mode.len() > 32
        {
            tx.commit()?;
            return Ok(None);
        }
        let (checker, criterion_name, check_result) = if let Some(criterion) =
            crate::verification::Criterion::from_query(&objective)?
        {
            (
                "compiled_criterion/v1",
                Some(criterion.name()),
                criterion.check(&result),
            )
        } else if let Some(maze) = crate::verification::maze4x4::Maze4x4::from_query(&objective)? {
            let path = serde_json::from_str::<Vec<usize>>(&result).map_err(anyhow::Error::from);
            ("maze4x4/v1", None, path.and_then(|path| maze.check(&path)))
        } else {
            tx.commit()?;
            return Ok(None);
        };
        if check_result.is_err() {
            tx.commit()?;
            return Ok(None);
        }
        let result_hash = crate::store::sha256(result.as_bytes());
        let verified_proof: bool = {
            let mut statement = tx.prepare(
                "SELECT payload FROM events WHERE task_id=?1 AND kind='verification' AND source='verifier-r' ORDER BY id",
            )?;
            let rows = statement.query_map([task_id], |row| row.get::<_, String>(0))?;
            let mut matched = false;
            for row in rows {
                let payload: serde_json::Value = serde_json::from_str(&row?)?;
                if payload["checker"] == checker
                    && criterion_name.is_none_or(|name| payload["criterion"] == name)
                    && payload["verified"] == true
                    && payload["answer_sha256"] == result_hash
                {
                    matched = true;
                }
            }
            matched
        };
        if !verified_proof {
            tx.commit()?;
            return Ok(None);
        }
        if let Some(mut existing) = tx
            .query_row(
                "SELECT id,task_id,task_status,task_mode,objective_sha256,result_sha256,evidence_sha256,record_sha256,origin,created FROM episodic_memory_records WHERE task_id=?1",
                [task_id],
                record_from_row,
            )
            .optional()?
        {
            existing.tags = tags_for(&tx, &existing.id)?;
            existing.revoked = tx.query_row(
                "SELECT EXISTS(SELECT 1 FROM episodic_memory_revocations WHERE record_id=?1)",
                [&existing.id],
                |row| row.get(0),
            )?;
            existing.validate()?;
            validate_source_snapshot(&tx, &existing)?;
            tx.commit()?;
            return Ok((existing.origin == "verified_engine").then_some(existing));
        }
        let evidence_sha256 = evidence_digest(&tx, task_id)?;
        let mut record = EpisodicMemoryRecord {
            id: uuid::Uuid::new_v4().to_string(),
            task_id: task_id.to_owned(),
            task_status: status,
            task_mode: mode,
            objective_sha256: crate::store::sha256(objective.as_bytes()),
            result_sha256: result_hash,
            evidence_sha256,
            record_sha256: String::new(),
            origin: "verified_engine".into(),
            tags: Vec::new(),
            revoked: false,
            created: now(),
        };
        record.record_sha256 = record.digest()?;
        record.validate()?;
        tx.execute(
            "INSERT INTO episodic_memory_records(id,task_id,task_status,task_mode,objective_sha256,result_sha256,evidence_sha256,record_sha256,created,origin) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10)",
            params![record.id, record.task_id, record.task_status, record.task_mode, record.objective_sha256, record.result_sha256, record.evidence_sha256, record.record_sha256, record.created, record.origin],
        )?;
        let audit = serde_json::json!({
            "task_id": record.task_id,
            "record_sha256": record.record_sha256,
            "checker": checker,
            "criterion": criterion_name,
        });
        tx.execute(
            "INSERT INTO episodic_memory_audit(record_id,kind,payload_json,created) VALUES (?1,'published',?2,?3)",
            params![record.id, serde_json::to_string(&audit)?, record.created],
        )?;
        tx.execute(
            "INSERT INTO events(task_id,kind,source,payload,created) VALUES (?1,'episodic_memory_capture','engine',?2,?3)",
            params![task_id, serde_json::to_string(&serde_json::json!({"record_id":record.id,"record_sha256":record.record_sha256,"origin":record.origin}))?, record.created],
        )?;
        tx.commit()?;
        Ok(Some(record))
    }

    /// Revoke retrieval by appending an immutable revocation event. The record
    /// remains present for audit and is never edited or deleted.
    pub fn revoke_episodic_memory(&self, id: &str, note: &str) -> Result<()> {
        security::authorize("human-cli", "episodic_memory.revoke")?;
        ensure!(uuid(id), "Invalid episodic memory identity");
        ensure!(
            !note.trim().is_empty() && note.len() <= 256,
            "Invalid revocation note"
        );
        let mut db = self.lock()?;
        let tx = db.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        crate::storage::admit(&tx)?;
        let task_id: String = tx.query_row(
            "SELECT task_id FROM episodic_memory_records WHERE id=?1",
            [id],
            |row| row.get(0),
        )?;
        let created = now();
        tx.execute(
            "INSERT INTO episodic_memory_revocations(record_id,note,created) VALUES (?1,?2,?3)",
            params![id, note, created],
        )?;
        tx.execute("INSERT INTO episodic_memory_audit(record_id,kind,payload_json,created) VALUES (?1,'revoked',?2,?3)", params![id,serde_json::to_string(&serde_json::json!({"note":note}))?,created])?;
        tx.execute("INSERT INTO events(task_id,kind,source,payload,created) VALUES (?1,'episodic_memory_revoke','human-cli',?2,?3)", params![task_id,serde_json::to_string(&serde_json::json!({"record_id":id}))?,created])?;
        tx.commit()?;
        Ok(())
    }

    /// Search active records by exact metadata. Results contain hashes and tags
    /// only; they are not automatically inserted into a task or treated as proof.
    pub fn search_episodic_memories(
        &self,
        tag: Option<&str>,
        status: Option<&str>,
        mode: Option<&str>,
        limit: u32,
    ) -> Result<Vec<EpisodicMemoryRecord>> {
        security::authorize("human-cli", "episodic_memory.search")?;
        ensure!(
            (1..=MAX_EPISODIC_SEARCH_LIMIT).contains(&limit),
            "Invalid episodic memory search limit"
        );
        if let Some(tag) = tag {
            validate_tags(&[tag.to_owned()])?;
        }
        if let Some(status) = status {
            ensure!(
                terminal_status(status),
                "Invalid episodic memory status filter"
            );
        }
        if let Some(mode) = mode {
            ensure!(
                !mode.is_empty() && mode.len() <= 32,
                "Invalid episodic memory mode filter"
            );
        }
        let mut db = self.lock()?;
        let tx = db.transaction_with_behavior(rusqlite::TransactionBehavior::Deferred)?;
        let records = {
            let mut statement = tx.prepare(
                "SELECT r.id,r.task_id,r.task_status,r.task_mode,r.objective_sha256,r.result_sha256,r.evidence_sha256,r.record_sha256,r.origin,r.created FROM episodic_memory_records r WHERE (?1 IS NULL OR r.task_status=?1) AND (?2 IS NULL OR r.task_mode=?2) AND (?3 IS NULL OR EXISTS(SELECT 1 FROM episodic_memory_tags t WHERE t.record_id=r.id AND t.tag=?3)) AND NOT EXISTS(SELECT 1 FROM episodic_memory_revocations v WHERE v.record_id=r.id) ORDER BY r.created DESC,r.id LIMIT ?4"
            )?;
            let rows = statement
                .query_map(params![status, mode, tag, limit], record_from_row)?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            rows
        };
        let mut verified = Vec::with_capacity(records.len());
        for mut record in records {
            record.tags = tags_for(&tx, &record.id)?;
            record.validate()?;
            validate_source_snapshot(&tx, &record)?;
            verified.push(record);
        }
        tx.commit()?;
        Ok(verified)
    }

    /// Return the immutable record by ID, including revocation state inferred
    /// separately from the append-only event table.
    pub fn episodic_memory(&self, id: &str) -> Result<Option<EpisodicMemoryRecord>> {
        security::authorize("human-cli", "episodic_memory.search")?;
        ensure!(uuid(id), "Invalid episodic memory identity");
        let mut db = self.lock()?;
        let tx = db.transaction_with_behavior(rusqlite::TransactionBehavior::Deferred)?;
        let record = tx.query_row(
            "SELECT id,task_id,task_status,task_mode,objective_sha256,result_sha256,evidence_sha256,record_sha256,origin,created FROM episodic_memory_records WHERE id=?1",
            [id], record_from_row,
        ).optional()?;
        let Some(mut record) = record else {
            return Ok(None);
        };
        record.tags = tags_for(&tx, id)?;
        record.revoked = tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM episodic_memory_revocations WHERE record_id=?1)",
            [id],
            |row| row.get(0),
        )?;
        record.validate()?;
        if !record.revoked {
            validate_source_snapshot(&tx, &record)?;
        }
        tx.commit()?;
        Ok(Some(record))
    }
}

/// Verify that each episodic evidence reference in a project-memory revision
/// points to an active, integrity-checked episode produced under that exact
/// project profile. `false` means an otherwise valid referenced episode was
/// revoked; callers must not project that revision into a new task.
pub(crate) fn project_memory_episode_evidence_active(
    db: &Connection,
    record: &crate::project_memory::ProjectMemoryRecord,
    profile_sha256: &str,
) -> Result<bool> {
    Ok(project_memory_episode_revocations(db, record, profile_sha256)?.is_empty())
}

/// Capture the minimum hash-only episode provenance needed for a proposal
/// review. Every selected episode must still be active and tied to the exact
/// project profile; raw task content is never copied into proposal storage.
pub(crate) fn project_memory_episode_sources(
    db: &Connection,
    record: &crate::project_memory::ProjectMemoryRecord,
    profile_sha256: &str,
) -> Result<Vec<crate::project_memory::EpisodeSourceSnapshot>> {
    use crate::project_memory::EvidenceKind;

    let selected = record
        .evidence
        .iter()
        .filter(|evidence| evidence.kind == EvidenceKind::EpisodicMemory)
        .collect::<Vec<_>>();
    ensure!(
        !selected.is_empty(),
        "A project memory proposal must cite at least one explicitly selected terminal episode"
    );
    ensure!(
        project_memory_episode_evidence_active(db, record, profile_sha256)?,
        "Project memory proposal references a revoked episodic record"
    );
    let mut sources = Vec::with_capacity(selected.len());
    for evidence in selected {
        let episode = db.query_row(
            "SELECT id,task_id,task_status,task_mode,objective_sha256,result_sha256,evidence_sha256,record_sha256,origin,created FROM episodic_memory_records WHERE id=?1",
            [&evidence.id],
            record_from_row,
        )?;
        sources.push(crate::project_memory::EpisodeSourceSnapshot {
            id: episode.id,
            task_id: episode.task_id,
            task_status: episode.task_status,
            task_mode: episode.task_mode,
            objective_sha256: episode.objective_sha256,
            result_sha256: episode.result_sha256,
            evidence_sha256: episode.evidence_sha256,
            record_sha256: episode.record_sha256,
        });
    }
    Ok(sources)
}

/// Return hash-only source metadata after the caller has verified the cited
/// episode set against the selected project profile in this transaction.
pub(crate) fn project_memory_episode_source(
    db: &Connection,
    id: &str,
) -> Result<crate::project_memory::EpisodeSourceSnapshot> {
    let mut episode = db.query_row(
        "SELECT id,task_id,task_status,task_mode,objective_sha256,result_sha256,evidence_sha256,record_sha256,origin,created FROM episodic_memory_records WHERE id=?1",
        [id],
        record_from_row,
    )?;
    episode.tags = tags_for(db, id)?;
    episode.revoked = db.query_row(
        "SELECT EXISTS(SELECT 1 FROM episodic_memory_revocations WHERE record_id=?1)",
        [id],
        |row| row.get(0),
    )?;
    episode.validate()?;
    ensure!(
        !episode.revoked,
        "Project memory search evidence is revoked"
    );
    validate_source_snapshot(db, &episode)?;
    Ok(crate::project_memory::EpisodeSourceSnapshot {
        id: episode.id,
        task_id: episode.task_id,
        task_status: episode.task_status,
        task_mode: episode.task_mode,
        objective_sha256: episode.objective_sha256,
        result_sha256: episode.result_sha256,
        evidence_sha256: episode.evidence_sha256,
        record_sha256: episode.record_sha256,
    })
}

/// Validate every episodic evidence reference and return the revoked episode
/// IDs so project-memory projection can exclude only claims that cite them.
pub(crate) fn project_memory_episode_revocations(
    db: &Connection,
    record: &crate::project_memory::ProjectMemoryRecord,
    profile_sha256: &str,
) -> Result<std::collections::BTreeSet<String>> {
    use crate::project_memory::EvidenceKind;

    let mut revoked_ids = std::collections::BTreeSet::new();
    for evidence in &record.evidence {
        if evidence.kind != EvidenceKind::EpisodicMemory {
            continue;
        }
        ensure!(
            uuid(&evidence.id),
            "Invalid episodic memory evidence identity"
        );
        let Some(mut episode) = db
            .query_row(
                "SELECT id,task_id,task_status,task_mode,objective_sha256,result_sha256,evidence_sha256,record_sha256,origin,created FROM episodic_memory_records WHERE id=?1",
                [&evidence.id],
                record_from_row,
            )
            .optional()?
        else {
            bail!("Project memory references a missing episodic record")
        };
        episode.tags = tags_for(db, &episode.id)?;
        episode.revoked = db.query_row(
            "SELECT EXISTS(SELECT 1 FROM episodic_memory_revocations WHERE record_id=?1)",
            [&episode.id],
            |row| row.get(0),
        )?;
        episode.validate()?;
        ensure!(
            episode.record_sha256 == evidence.sha256,
            "Project memory episodic evidence checksum does not match"
        );
        if episode.revoked {
            revoked_ids.insert(episode.id);
            continue;
        }
        validate_source_snapshot(db, &episode)?;

        let mut statement = db.prepare(
            "SELECT CASE WHEN length(CAST(payload AS BLOB))<=16000 THEN payload END FROM events WHERE task_id=?1 AND kind='project_profile_snapshot' AND source='interface' ORDER BY id DESC LIMIT 65",
        )?;
        let snapshots = statement
            .query_map([&episode.task_id], |row| row.get::<_, Option<String>>(0))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        ensure!(
            !snapshots.is_empty() && snapshots.len() <= 64,
            "Episodic evidence has no project profile snapshot or exceeds its snapshot bound"
        );
        for snapshot in snapshots {
            let snapshot = snapshot
                .as_deref()
                .ok_or_else(|| anyhow::anyhow!("Episodic project snapshot exceeds its bound"))?;
            let payload = crate::strict_json::value(snapshot.as_bytes(), 16_000)?;
            ensure!(
                payload["reference"].as_str() == Some(record.project_ref.as_str())
                    && project_snapshot_hash_matches(
                        &payload,
                        &record.project_ref,
                        profile_sha256,
                    )?,
                "Episodic evidence belongs to a different project profile"
            );
        }
    }
    Ok(revoked_ids)
}

fn project_snapshot_hash_matches(
    payload: &serde_json::Value,
    project_ref: &str,
    profile_sha256: &str,
) -> Result<bool> {
    let Some(snapshot_hash) = payload["profile_sha256"].as_str() else {
        return Ok(false);
    };
    let Some(profile_value) = payload.get("profile") else {
        return Ok(snapshot_hash == profile_sha256);
    };
    let profile: crate::projects::ProjectProfile = serde_json::from_value(profile_value.clone())?;
    profile.validate()?;
    let selection = crate::projects::Selection::parse(project_ref)?;
    Ok(profile.id == selection.id()
        && profile.version == selection.version()
        && profile.checksum == profile_sha256
        && crate::store::sha256(&serde_json::to_vec(&profile)?) == snapshot_hash)
}

fn validate_source_snapshot(db: &Connection, record: &EpisodicMemoryRecord) -> Result<()> {
    let (objective, result, status, mode): (Option<String>, Option<String>, String, String) = db
        .query_row(
            "SELECT CASE WHEN length(CAST(query AS BLOB))<=?2 THEN query END, \
                    CASE WHEN length(CAST(answer AS BLOB))<=?3 THEN answer END,status,mode \
             FROM tasks WHERE id=?1",
            params![
                record.task_id,
                MAX_EPISODIC_OBJECTIVE_BYTES,
                MAX_EPISODIC_RESULT_BYTES
            ],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
        )
        .optional()?
        .ok_or_else(|| anyhow::anyhow!("Episodic source task is missing"))?;
    let objective =
        objective.ok_or_else(|| anyhow::anyhow!("Episodic source objective exceeds its bound"))?;
    let result =
        result.ok_or_else(|| anyhow::anyhow!("Episodic source result exceeds its bound"))?;
    ensure!(
        terminal_status(&status)
            && status == record.task_status
            && mode == record.task_mode
            && crate::store::sha256(objective.as_bytes()) == record.objective_sha256
            && crate::store::sha256(result.as_bytes()) == record.result_sha256,
        "Episodic source task snapshot changed after publication"
    );
    ensure!(
        evidence_digest(db, &record.task_id)? == record.evidence_sha256,
        "Episodic source task evidence changed after publication"
    );
    Ok(())
}

fn evidence_digest(db: &Connection, task_id: &str) -> Result<String> {
    // Publication and revocation audit markers are bookkeeping for this
    // subsystem, not task evidence; excluding them keeps the source digest
    // stable when those markers are appended after publication.
    let (count, bytes): (u64, u64) = db.query_row(
        "SELECT count(*),coalesce(sum(length(CAST(kind AS BLOB))+length(CAST(source AS BLOB))+length(CAST(payload AS BLOB))),0) \
         FROM events WHERE task_id=?1 AND NOT (source='human-cli' AND kind IN ('episodic_memory_publish','episodic_memory_revoke')) AND NOT (source='engine' AND kind='episodic_memory_capture')",
        [task_id], |row| Ok((row.get(0)?, row.get(1)?)),
    )?;
    ensure!(
        count <= MAX_EPISODIC_EVIDENCE_EVENTS && bytes <= MAX_EPISODIC_EVIDENCE_BYTES,
        "Task evidence exceeds episodic memory bounds"
    );
    let mut statement = db.prepare(
        "SELECT id,kind,source,payload FROM events WHERE task_id=?1 AND NOT (source='human-cli' AND kind IN ('episodic_memory_publish','episodic_memory_revoke')) AND NOT (source='engine' AND kind='episodic_memory_capture') ORDER BY id",
    )?;
    let mut rows = statement.query([task_id])?;
    let mut hasher = sha2::Sha256::new();
    use sha2::Digest;
    while let Some(row) = rows.next()? {
        let id: i64 = row.get(0)?;
        let kind: String = row.get(1)?;
        let source: String = row.get(2)?;
        let payload: String = row.get(3)?;
        let id_bytes = id.to_be_bytes();
        for bytes in [
            id_bytes.as_slice(),
            kind.as_bytes(),
            source.as_bytes(),
            payload.as_bytes(),
        ] {
            hasher.update((bytes.len() as u64).to_be_bytes());
            hasher.update(bytes);
        }
    }
    Ok(hex::encode(hasher.finalize()))
}

fn record_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<EpisodicMemoryRecord> {
    Ok(EpisodicMemoryRecord {
        id: row.get(0)?,
        task_id: row.get(1)?,
        task_status: row.get(2)?,
        task_mode: row.get(3)?,
        objective_sha256: row.get(4)?,
        result_sha256: row.get(5)?,
        evidence_sha256: row.get(6)?,
        record_sha256: row.get(7)?,
        origin: row.get(8)?,
        tags: Vec::new(),
        revoked: false,
        created: row.get(9)?,
    })
}

fn tags_for(db: &Connection, id: &str) -> Result<Vec<String>> {
    let mut statement =
        db.prepare("SELECT tag FROM episodic_memory_tags WHERE record_id=?1 ORDER BY tag")?;
    let rows = statement.query_map([id], |row| row.get(0))?;
    let tags = rows.collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(tags)
}

fn now() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs_f64()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn project(store: &Store, id: &str) -> crate::projects::ProjectProfile {
        store
            .publish_project(crate::projects::ProjectDraft {
                format_version: 1,
                id: id.into(),
                name: "Project memory test".into(),
                goal: "Exercise scoped episodic lessons".into(),
                preferences: crate::projects::Preferences::default(),
            })
            .unwrap()
    }

    fn project_episode(
        store: &Store,
        profile: &crate::projects::ProjectProfile,
    ) -> EpisodicMemoryRecord {
        let task = store.create_task("private objective text", "fast").unwrap();
        store
            .event(
                &task,
                "project_profile_snapshot",
                "interface",
                serde_json::json!({
                    "format_version":1,
                    "reference":format!("{}@{}", profile.id, profile.version),
                    "profile_sha256":profile.checksum,
                    "permissions_granted":false
                }),
            )
            .unwrap();
        store
            .finish_task(&task, "completed", "private result text")
            .unwrap();
        store.publish_episodic_memory(&task, &[]).unwrap()
    }

    fn lesson_record(
        project_ref: String,
        episode: &EpisodicMemoryRecord,
    ) -> crate::project_memory::ProjectMemoryRecord {
        crate::project_memory::ProjectMemoryRecord::new(
            project_ref,
            1,
            vec![crate::project_memory::Fact {
                id: "episode.lesson.v1".into(),
                subject: "maze.navigation".into(),
                predicate: "lesson".into(),
                value: serde_json::json!("Keep a visited-cell set while following a route."),
                evidence: vec![episode.id.clone()],
            }],
            Vec::new(),
            Vec::new(),
            vec![crate::project_memory::EvidenceRef {
                id: episode.id.clone(),
                kind: crate::project_memory::EvidenceKind::EpisodicMemory,
                sha256: episode.record_sha256.clone(),
            }],
        )
        .unwrap()
    }

    fn task(store: &Store, status: &str) -> String {
        let id = store.create_task("private objective text", "fast").unwrap();
        store
            .event(
                &id,
                "evidence",
                "test",
                serde_json::json!({"private":"payload"}),
            )
            .unwrap();
        store
            .finish_task(&id, status, "private result text")
            .unwrap();
        id
    }

    #[test]
    fn automatic_capture_requires_a_matching_compiled_verification_and_is_idempotent() {
        let store = Store::in_memory().unwrap();
        let query = r#"sort:{"values":[3,1,3]}"#;
        let result = "[1,3,3]";

        let unverified = store.create_task(query, "fast").unwrap();
        store.finish_task(&unverified, "completed", result).unwrap();
        assert!(store
            .capture_verified_episodic_memory(&unverified)
            .unwrap()
            .is_none());

        for (verified, proof_hash, criterion) in [
            (
                false,
                crate::store::sha256(result.as_bytes()),
                "integer_sort/v1",
            ),
            (
                true,
                crate::store::sha256(b"different answer"),
                "integer_sort/v1",
            ),
            (
                true,
                crate::store::sha256(result.as_bytes()),
                "shortest_path/v1",
            ),
        ] {
            let id = store.create_task(query, "fast").unwrap();
            store
                .event(
                    &id,
                    "verification",
                    "verifier-r",
                    serde_json::json!({
                        "checker":"compiled_criterion/v1",
                        "criterion":criterion,
                        "answer_sha256":proof_hash,
                        "verified":verified
                    }),
                )
                .unwrap();
            store.finish_task(&id, "completed", result).unwrap();
            assert!(store
                .capture_verified_episodic_memory(&id)
                .unwrap()
                .is_none());
        }

        let verified = store.create_task(query, "fast").unwrap();
        store
            .event(
                &verified,
                "verification",
                "verifier-r",
                serde_json::json!({
                    "checker":"compiled_criterion/v1",
                    "criterion":"integer_sort/v1",
                    "answer_sha256":crate::store::sha256(result.as_bytes()),
                    "verified":true
                }),
            )
            .unwrap();
        store.finish_task(&verified, "completed", result).unwrap();
        let first = store
            .capture_verified_episodic_memory(&verified)
            .unwrap()
            .unwrap();
        assert_eq!(first.origin, "verified_engine");
        assert!(first.tags.is_empty());
        assert_eq!(first.result_sha256, crate::store::sha256(result.as_bytes()));
        let second = store
            .capture_verified_episodic_memory(&verified)
            .unwrap()
            .unwrap();
        assert_eq!(second.id, first.id);
        assert_eq!(
            store.publish_episodic_memory(&verified, &[]).unwrap().id,
            first.id
        );
        assert!(store
            .publish_episodic_memory(&verified, &["routing".into()])
            .is_err());
        let encoded = serde_json::to_string(&first).unwrap();
        assert!(!encoded.contains(query));
        assert!(!encoded.contains(result));

        let maze_query = r#"maze4x4:{"walls":[],"start":0,"goal":1}"#;
        let maze_answer = "[0,1]";
        let maze_task = store.create_task(maze_query, "standard").unwrap();
        store
            .event(
                &maze_task,
                "verification",
                "verifier-r",
                serde_json::json!({
                    "checker":"maze4x4/v1",
                    "answer_sha256":crate::store::sha256(maze_answer.as_bytes()),
                    "verified":true
                }),
            )
            .unwrap();
        store
            .finish_task(&maze_task, "completed", maze_answer)
            .unwrap();
        assert_eq!(
            store
                .capture_verified_episodic_memory(&maze_task)
                .unwrap()
                .unwrap()
                .origin,
            "verified_engine"
        );
    }

    #[test]
    fn episodes_are_hash_only_searchable_revocable_and_never_verify_a_task() {
        let store = Store::in_memory().unwrap();
        let source = task(&store, "unverified");
        let record = store
            .publish_episodic_memory(&source, &["routing".into(), "tool-use".into()])
            .unwrap();
        assert_eq!(
            record.objective_sha256,
            crate::store::sha256(b"private objective text")
        );
        assert_eq!(
            record.result_sha256,
            crate::store::sha256(b"private result text")
        );
        assert_ne!(record.evidence_sha256, crate::store::sha256(b""));
        let encoded = serde_json::to_string(&record).unwrap();
        assert!(!encoded.contains("private objective text"));
        assert!(!encoded.contains("private result text"));
        assert!(!encoded.contains("private payload"));
        assert_eq!(
            store
                .search_episodic_memories(Some("routing"), None, None, 10)
                .unwrap(),
            vec![record.clone()]
        );

        // Historical status and retrieval are metadata only; they neither alter
        // a new task nor authorize an operation or mark that task verified.
        let fresh = store
            .create_task("independent new objective", "fast")
            .unwrap();
        assert!(store
            .search_episodic_memories(None, Some("unverified"), None, 10)
            .unwrap()
            .iter()
            .any(|entry| entry.id == record.id));
        assert_eq!(store.task(&fresh).unwrap()["task"]["status"], "running");
        assert!(security::authorize("noesis", "episodic_memory.publish").is_err());
        assert!(security::authorize("praxis", "episodic_memory.revoke").is_err());

        store
            .revoke_episodic_memory(&record.id, "operator review")
            .unwrap();
        assert!(store
            .search_episodic_memories(Some("routing"), None, None, 10)
            .unwrap()
            .is_empty());
        let inspection = store.episodic_memory(&record.id).unwrap().unwrap();
        let mut retained_record = record.clone();
        retained_record.revoked = true;
        assert_eq!(inspection, retained_record);
        assert!(inspection.revoked);
        assert!(store.revoke_episodic_memory(&record.id, "again").is_err());
        let db = store.lock().unwrap();
        assert!(db
            .execute(
                "UPDATE episodic_memory_records SET task_status='completed' WHERE id=?1",
                [&record.id]
            )
            .is_err());
        assert!(db
            .execute(
                "DELETE FROM episodic_memory_records WHERE id=?1",
                [&record.id]
            )
            .is_err());
        assert!(db
            .execute(
                "UPDATE episodic_memory_revocations SET note='tampered' WHERE record_id=?1",
                [&record.id]
            )
            .is_err());
    }

    #[test]
    fn project_lessons_require_matching_active_episode_and_revoke_from_future_retrieval() {
        let store = Store::in_memory().unwrap();
        let profile = project(&store, "maze.project");
        let other_profile = project(&store, "other.project");
        let episode = project_episode(&store, &profile);
        let unrelated_episode = project_episode(&store, &profile);
        let project_ref = format!("{}@{}", profile.id, profile.version);

        assert!(store
            .publish_project_memory(&lesson_record(
                format!("{}@{}", other_profile.id, other_profile.version),
                &episode,
            ))
            .is_err());

        let mut memory = lesson_record(project_ref.clone(), &episode);
        memory.facts.push(crate::project_memory::Fact {
            id: "episode.unrelated.v1".into(),
            subject: "maze.validation".into(),
            predicate: "lesson".into(),
            value: serde_json::json!("Check that each move is adjacent."),
            evidence: vec![unrelated_episode.id.clone()],
        });
        memory.evidence.push(crate::project_memory::EvidenceRef {
            id: unrelated_episode.id.clone(),
            kind: crate::project_memory::EvidenceKind::EpisodicMemory,
            sha256: unrelated_episode.record_sha256.clone(),
        });
        memory = crate::project_memory::ProjectMemoryRecord::new(
            memory.project_ref,
            memory.revision,
            memory.facts,
            memory.relations,
            memory.constraints,
            memory.evidence,
        )
        .unwrap();
        store.publish_project_memory(&memory).unwrap();
        let mut context = serde_json::json!({"project_memories":[]});
        let (stored, revoked_episode_ids) =
            Store::latest_project_memory_from(&store.lock().unwrap(), &project_ref)
                .unwrap()
                .unwrap();
        assert!(crate::project_memory::context::add(
            &mut context,
            "maze navigation route visited cell move adjacent",
            &stored,
            &revoked_episode_ids,
            8_000,
        )
        .unwrap()
        .is_some());
        assert!(context.to_string().contains("visited-cell set"));
        assert!(context
            .to_string()
            .contains("Check that each move is adjacent."));
        assert!(!context.to_string().contains("private objective text"));

        store
            .revoke_episodic_memory(&episode.id, "operator withdrew lesson evidence")
            .unwrap();
        let (stored, revoked_episode_ids) =
            Store::latest_project_memory_from(&store.lock().unwrap(), &project_ref)
                .unwrap()
                .unwrap();
        assert_eq!(
            revoked_episode_ids,
            std::collections::BTreeSet::from([episode.id.clone()])
        );
        let mut partial_context = serde_json::json!({"project_memories":[]});
        let (projection, _) = crate::project_memory::context::add(
            &mut partial_context,
            "maze navigation route visited cell move adjacent",
            &stored,
            &revoked_episode_ids,
            8_000,
        )
        .unwrap()
        .unwrap();
        assert!(partial_context
            .to_string()
            .contains("Check that each move is adjacent."));
        assert!(!partial_context.to_string().contains("visited-cell set"));
        assert_eq!(projection["partial"], true);
        assert_eq!(projection["excluded_revoked_episode_claims"]["facts"], 1);

        store
            .revoke_episodic_memory(&unrelated_episode.id, "operator withdrew second lesson")
            .unwrap();
        let (stored, revoked_episode_ids) =
            Store::latest_project_memory_from(&store.lock().unwrap(), &project_ref)
                .unwrap()
                .unwrap();
        let mut empty_context = serde_json::json!({"project_memories":[]});
        assert!(crate::project_memory::context::add(
            &mut empty_context,
            "maze navigation route visited cell move adjacent",
            &stored,
            &revoked_episode_ids,
            8_000,
        )
        .unwrap()
        .is_none());
        assert_eq!(empty_context["project_memories"], serde_json::json!([]));
        assert!(store
            .publish_project_memory(&lesson_record(project_ref, &episode))
            .is_err());
    }

    #[test]
    fn task_context_ranks_relevant_claims_before_large_unmatched_memory() {
        let store = Store::in_memory().unwrap();
        let profile = project(&store, "memory.relevance");
        let other_profile = project(&store, "memory.other-profile");
        let unrelated_episode = project_episode(&store, &profile);
        let relevant_episode = project_episode(&store, &profile);
        let project_ref = format!("{}@{}", profile.id, profile.version);
        let mut facts = (0..40)
            .map(|index| crate::project_memory::Fact {
                id: format!("memory.unrelated-{index:02}.v1"),
                subject: format!("release.history-{index:02}"),
                predicate: "note".into(),
                value: serde_json::json!("unrelated archive note"),
                evidence: vec![unrelated_episode.id.clone()],
            })
            .collect::<Vec<_>>();
        facts.push(crate::project_memory::Fact {
            id: "memory.timeout-retry.v1".into(),
            subject: "runtime.timeout".into(),
            predicate: "lesson".into(),
            value: serde_json::json!("Retry only within a bounded timeout."),
            evidence: vec![relevant_episode.id.clone()],
        });
        let memory = crate::project_memory::ProjectMemoryRecord::new(
            project_ref.clone(),
            1,
            facts,
            Vec::new(),
            Vec::new(),
            vec![
                crate::project_memory::EvidenceRef {
                    id: unrelated_episode.id.clone(),
                    kind: crate::project_memory::EvidenceKind::EpisodicMemory,
                    sha256: unrelated_episode.record_sha256.clone(),
                },
                crate::project_memory::EvidenceRef {
                    id: relevant_episode.id.clone(),
                    kind: crate::project_memory::EvidenceKind::EpisodicMemory,
                    sha256: relevant_episode.record_sha256.clone(),
                },
            ],
        )
        .unwrap();
        store.publish_project_memory(&memory).unwrap();

        let (stored, revoked) = store
            .project_task_context_snapshot(&project_ref)
            .unwrap()
            .memory
            .unwrap();
        let mut context = serde_json::json!({"project_memories":[]});
        let (projection, pin) = crate::project_memory::context::add(
            &mut context,
            "timeout retry",
            &stored,
            &revoked,
            6_000,
        )
        .unwrap()
        .expect("the matching later claim fits the bounded context");

        assert_eq!(projection["facts"].as_array().unwrap().len(), 1);
        assert_eq!(projection["facts"][0]["id"], "memory.timeout-retry.v1");
        assert_eq!(
            projection["retrieval"]["method"],
            "bounded_lexical_overlap_v1"
        );
        assert_eq!(projection["retrieval"]["query_term_count"], 2);
        assert_eq!(
            projection["retrieval"]["query_sha256"],
            crate::store::sha256(b"timeout retry")
        );
        assert_eq!(
            projection["retrieval"]["selected_claims"][0]["matched_terms"],
            serde_json::json!(["retry", "timeout"])
        );
        assert!(!projection.to_string().contains("unrelated archive"));
        assert!(!projection.to_string().contains("timeout retry"));
        assert_eq!(pin["retrieval"], projection["retrieval"]);
        assert!(store
            .project_task_context_snapshot(&format!(
                "{}@{}",
                other_profile.id, other_profile.version
            ))
            .unwrap()
            .memory
            .is_none());
    }

    #[test]
    fn project_task_context_keeps_one_sqlite_snapshot_across_episode_revocation() {
        use rusqlite::TransactionBehavior;

        let root = std::env::temp_dir().join(format!(
            "cgf-project-memory-snapshot-{}",
            uuid::Uuid::new_v4()
        ));
        fs::create_dir(&root).unwrap();
        let database = root.join("fabric.sqlite3");
        let store = Store::open(&database).unwrap();
        crate::store::bootstrap(&store).unwrap();
        let profile = project(&store, "maze.snapshot");
        let episode = project_episode(&store, &profile);
        let project_ref = format!("{}@{}", profile.id, profile.version);
        store
            .publish_project_memory(&lesson_record(project_ref.clone(), &episode))
            .unwrap();
        drop(store);

        let reader = Store::open(&database).unwrap();
        let writer = Store::open(&database).unwrap();
        let mut reader_db = reader.lock().unwrap();
        let tx = reader_db
            .transaction_with_behavior(TransactionBehavior::Deferred)
            .unwrap();
        // The first read establishes the transaction's WAL snapshot before the
        // concurrent revocation commits on its independent connection.
        Store::project_profile_from(&tx, &project_ref).unwrap();
        writer
            .revoke_episodic_memory(&episode.id, "concurrent snapshot regression")
            .unwrap();

        let snapshot = Store::project_task_context_from(&tx, &project_ref).unwrap();
        assert_eq!(snapshot.profile.checksum, profile.checksum);
        let (_, active_episode_ids) = snapshot.memory.unwrap();
        assert!(active_episode_ids.is_empty());
        tx.commit().unwrap();
        drop(reader_db);

        let later_snapshot = reader.project_task_context_snapshot(&project_ref).unwrap();
        assert_eq!(later_snapshot.profile.checksum, profile.checksum);
        let (_, revoked_episode_ids) = later_snapshot.memory.unwrap();
        assert_eq!(revoked_episode_ids, BTreeSet::from([episode.id]));

        drop(writer);
        drop(reader);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn episode_retrieval_rejects_changed_source_evidence_and_result() {
        let store = Store::in_memory().unwrap();
        let profile = project(&store, "maze.source-integrity");
        let project_ref = format!("{}@{}", profile.id, profile.version);

        let evidence_task = task(&store, "completed");
        let evidence_episode = store.publish_episodic_memory(&evidence_task, &[]).unwrap();
        store
            .event(
                &evidence_task,
                "late_evidence_sentinel",
                "test",
                serde_json::json!({"value":"private-late-evidence"}),
            )
            .unwrap();
        assert!(store
            .search_episodic_memories(None, None, None, 10)
            .is_err());
        let source_error = store
            .episodic_memory(&evidence_episode.id)
            .unwrap_err()
            .to_string();
        assert!(!source_error.contains("private-late-evidence"));

        let result_task = store.create_task("private objective text", "fast").unwrap();
        store
            .event(
                &result_task,
                "project_profile_snapshot",
                "interface",
                serde_json::json!({
                    "format_version":1,
                    "reference":project_ref,
                    "profile_sha256":profile.checksum,
                    "permissions_granted":false
                }),
            )
            .unwrap();
        store
            .finish_task(&result_task, "completed", "original private result")
            .unwrap();
        let result_episode = store.publish_episodic_memory(&result_task, &[]).unwrap();
        let memory = lesson_record(
            format!("{}@{}", profile.id, profile.version),
            &result_episode,
        );
        store.publish_project_memory(&memory).unwrap();
        store
            .finish_task(&result_task, "completed", "changed private result")
            .unwrap();
        assert!(store
            .project_task_context_snapshot(&memory.project_ref)
            .is_err());
        assert!(store
            .search_project_memories("visited", std::slice::from_ref(&memory.project_ref), 10)
            .is_err());
    }

    #[test]
    fn episode_lesson_proposal_requires_review_then_separate_publication() {
        let store = Store::in_memory().unwrap();
        let profile = project(&store, "maze.proposal-lifecycle");
        let project_ref = format!("{}@{}", profile.id, profile.version);
        let episode = project_episode(&store, &profile);
        let record = lesson_record(project_ref.clone(), &episode);

        let proposal = store.propose_project_memory(&record).unwrap();
        assert_eq!(
            proposal.status,
            crate::project_memory::ProjectMemoryProposalStatus::PendingReview
        );
        assert_eq!(proposal.record, record);
        assert_eq!(proposal.episode_sources.len(), 1);
        assert_eq!(proposal.episode_sources[0].task_status, "completed");
        assert_eq!(proposal.episode_sources[0].task_mode, "fast");
        let proposal_json = serde_json::to_string(&proposal).unwrap();
        assert!(!proposal_json.contains("private objective text"));
        assert!(!proposal_json.contains("private result text"));
        assert!(store.project_memories(&project_ref).unwrap().is_empty());
        assert!(store.publish_project_memory(&record).is_err());

        let approved = store
            .review_project_memory_proposal(&record.id, true)
            .unwrap();
        assert_eq!(
            approved.status,
            crate::project_memory::ProjectMemoryProposalStatus::Approved
        );
        assert!(store.project_memories(&project_ref).unwrap().is_empty());
        let published = store.publish_project_memory_proposal(&record.id).unwrap();
        assert_eq!(published.record, record);
        assert_eq!(store.project_memories(&project_ref).unwrap().len(), 1);
        assert_eq!(
            store.project_memory_proposal(&record.id).unwrap().status,
            crate::project_memory::ProjectMemoryProposalStatus::Published
        );
        assert!(store
            .review_project_memory_proposal(&record.id, false)
            .is_err());
        assert!(store.publish_project_memory_proposal(&record.id).is_err());

        let db = store.lock().unwrap();
        assert!(db
            .execute(
                "UPDATE project_memory_proposals SET record_json='{}' WHERE id=?1",
                [&record.id],
            )
            .is_err());
        assert!(db
            .execute(
                "DELETE FROM project_memory_proposal_events WHERE proposal_id=?1",
                [&record.id],
            )
            .is_err());
    }

    #[test]
    fn proposal_rejects_missing_episode_and_revocation_blocks_approval() {
        let store = Store::in_memory().unwrap();
        let profile = project(&store, "maze.proposal-source-gate");
        let project_ref = format!("{}@{}", profile.id, profile.version);
        let episode = project_episode(&store, &profile);
        let without_episode = crate::project_memory::ProjectMemoryRecord::new(
            project_ref.clone(),
            1,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            vec![crate::project_memory::EvidenceRef {
                id: "external.reference".into(),
                kind: crate::project_memory::EvidenceKind::ExternalReference,
                sha256: "a".repeat(64),
            }],
        )
        .unwrap();
        assert!(store.propose_project_memory(&without_episode).is_err());

        let record = lesson_record(project_ref, &episode);
        store.propose_project_memory(&record).unwrap();
        store
            .revoke_episodic_memory(&episode.id, "operator found stale source")
            .unwrap();
        assert!(store
            .review_project_memory_proposal(&record.id, true)
            .is_err());
        assert_eq!(
            store.project_memory_proposal(&record.id).unwrap().status,
            crate::project_memory::ProjectMemoryProposalStatus::PendingReview
        );
        assert!(store.publish_project_memory_proposal(&record.id).is_err());
        assert!(store
            .project_memories(&record.project_ref)
            .unwrap()
            .is_empty());
        assert_eq!(
            store
                .review_project_memory_proposal(&record.id, false)
                .unwrap()
                .status,
            crate::project_memory::ProjectMemoryProposalStatus::Rejected
        );
    }

    #[test]
    fn project_memory_search_is_explicit_ranked_bounded_and_evidence_aware() {
        use crate::project_memory::{EvidenceKind, EvidenceRef, Fact, ProjectMemoryRecord};

        let store = Store::in_memory().unwrap();
        let first_profile = project(&store, "maze.search-first");
        let first_ref = format!("{}@{}", first_profile.id, first_profile.version);
        let revoked_episode = project_episode(&store, &first_profile);
        let active_episode = project_episode(&store, &first_profile);
        let historical_record = ProjectMemoryRecord::new(
            first_ref.clone(),
            1,
            vec![Fact {
                id: "search.legacy.v1".into(),
                subject: "maze.route".into(),
                predicate: "lesson".into(),
                value: serde_json::json!("Keep the legacy checkpoint."),
                evidence: vec![active_episode.id.clone()],
            }],
            Vec::new(),
            Vec::new(),
            vec![EvidenceRef {
                id: active_episode.id.clone(),
                kind: EvidenceKind::EpisodicMemory,
                sha256: active_episode.record_sha256.clone(),
            }],
        )
        .unwrap();
        store.publish_project_memory(&historical_record).unwrap();
        let first_record = ProjectMemoryRecord::new(
            first_ref.clone(),
            2,
            vec![
                Fact {
                    id: "search.visited.v1".into(),
                    subject: "maze.navigation".into(),
                    predicate: "lesson".into(),
                    value: serde_json::json!("Mark each visited cell before moving."),
                    evidence: vec![revoked_episode.id.clone()],
                },
                Fact {
                    id: "search.carry.v1".into(),
                    subject: "maze.route".into(),
                    predicate: "lesson".into(),
                    value: serde_json::json!("Carry the route map through each step."),
                    evidence: vec![active_episode.id.clone()],
                },
            ],
            Vec::new(),
            Vec::new(),
            vec![
                EvidenceRef {
                    id: revoked_episode.id.clone(),
                    kind: EvidenceKind::EpisodicMemory,
                    sha256: revoked_episode.record_sha256.clone(),
                },
                EvidenceRef {
                    id: active_episode.id.clone(),
                    kind: EvidenceKind::EpisodicMemory,
                    sha256: active_episode.record_sha256.clone(),
                },
            ],
        )
        .unwrap();
        store.publish_project_memory(&first_record).unwrap();
        store
            .revoke_episodic_memory(&revoked_episode.id, "source no longer reusable")
            .unwrap();

        let second_profile = project(&store, "maze.search-second");
        let second_ref = format!("{}@{}", second_profile.id, second_profile.version);
        let second_episode = project_episode(&store, &second_profile);
        let second_record = lesson_record(second_ref.clone(), &second_episode);
        store.publish_project_memory(&second_record).unwrap();

        let selected = vec![first_ref.clone(), second_ref.clone()];
        let hits = store
            .search_project_memories("visited carry", &selected, 10)
            .unwrap();
        assert_eq!(hits.len(), 2);
        let first_hit = hits
            .iter()
            .find(|hit| hit.project_ref == first_ref)
            .unwrap();
        assert_eq!(first_hit.matched_terms, vec!["carry"]);
        assert_eq!(first_hit.claims.len(), 1);
        assert_eq!(first_hit.evidence.len(), 1);
        assert_eq!(first_hit.evidence[0].id, active_episode.id);
        assert_eq!(first_hit.episode_sources.len(), 1);
        assert!(first_hit.claims_untrusted);
        let only_explicit_profile = store
            .search_project_memories("visited carry", &[second_ref], 10)
            .unwrap();
        assert_eq!(only_explicit_profile.len(), 1);
        assert!(store
            .search_project_memories("checkpoint", std::slice::from_ref(&first_ref), 10)
            .unwrap()
            .is_empty());
        assert!(store.search_project_memories("visited", &[], 10).is_err());
        assert!(store
            .search_project_memories("visited", &[first_ref.clone(), first_ref], 10)
            .is_err());
    }

    #[test]
    fn rejects_nonterminal_duplicate_oversized_and_tampered_records() {
        let store = Store::in_memory().unwrap();
        let running = store.create_task("not done", "standard").unwrap();
        assert!(store.publish_episodic_memory(&running, &[]).is_err());
        let id = task(&store, "completed");
        let mut tags = vec!["same".to_owned(), "same".to_owned()];
        assert!(store.publish_episodic_memory(&id, &tags).is_err());
        tags = (0..=MAX_EPISODIC_TAGS)
            .map(|i| format!("tag-{i}"))
            .collect();
        assert!(store.publish_episodic_memory(&id, &tags).is_err());
        let record = store
            .publish_episodic_memory(&id, &["safe-tag".into()])
            .unwrap();
        assert!(store.publish_episodic_memory(&id, &[]).is_err());
        store
            .lock()
            .unwrap()
            .execute_batch("DROP TRIGGER episodic_memory_tags_no_update;")
            .unwrap();
        store
            .lock()
            .unwrap()
            .execute(
                "UPDATE episodic_memory_tags SET tag='tampered' WHERE record_id=?1",
                [&record.id],
            )
            .unwrap();
        assert!(store.episodic_memory(&record.id).is_err());
    }

    #[test]
    fn oversized_objective_and_result_are_refused_before_hashing() {
        let store = Store::in_memory().unwrap();
        let oversized_objective = store
            .create_task(
                &"o".repeat(MAX_EPISODIC_OBJECTIVE_BYTES as usize + 1),
                "fast",
            )
            .unwrap();
        store
            .finish_task(&oversized_objective, "completed", "small")
            .unwrap();
        assert!(store
            .publish_episodic_memory(&oversized_objective, &[])
            .is_err());

        let oversized_result = store.create_task("small", "fast").unwrap();
        store
            .finish_task(
                &oversized_result,
                "completed",
                &"r".repeat(MAX_EPISODIC_RESULT_BYTES as usize + 1),
            )
            .unwrap();
        assert!(store
            .publish_episodic_memory(&oversized_result, &[])
            .is_err());
    }

    #[test]
    fn episodic_record_quota_is_enforced_by_sqlite() {
        let store = Store::in_memory().unwrap();
        let first = task(&store, "completed");
        let second = task(&store, "completed");
        let db = store.lock().unwrap();
        db.execute_batch("DROP TRIGGER episodic_memory_records_quota; CREATE TRIGGER episodic_memory_records_quota BEFORE INSERT ON episodic_memory_records WHEN (SELECT count(*) FROM episodic_memory_records)>=1 BEGIN SELECT RAISE(ABORT,'episodic memory capacity exhausted'); END;").unwrap();
        db.execute("INSERT INTO episodic_memory_records(id,task_id,task_status,task_mode,objective_sha256,result_sha256,evidence_sha256,record_sha256,created) VALUES (?1,?2,'completed','fast',?3,?3,?3,?3,?4)", params![uuid::Uuid::new_v4().to_string(), first, "a".repeat(64), 1.0]).unwrap();
        let err = db.execute("INSERT INTO episodic_memory_records(id,task_id,task_status,task_mode,objective_sha256,result_sha256,evidence_sha256,record_sha256,created) VALUES (?1,?2,'completed','fast',?3,?3,?3,?3,?4)", params![uuid::Uuid::new_v4().to_string(), second, "b".repeat(64), 2.0]).unwrap_err();
        assert!(err
            .to_string()
            .contains("episodic memory capacity exhausted"));
    }

    #[test]
    fn schema_fourteen_migration_rolls_back_on_conflict_and_preserves_task_data() {
        let path =
            std::env::temp_dir().join(format!("episodic-migration-{}.db", uuid::Uuid::new_v4()));
        let store = Store::open(&path).unwrap();
        let task_id = task(&store, "completed");
        {
            let db = store.lock().unwrap();
            db.execute_batch("DROP TRIGGER episodic_memory_audit_no_delete; DROP TRIGGER episodic_memory_audit_no_update; DROP INDEX episodic_memory_audit_record; DROP TABLE episodic_memory_audit; DROP TRIGGER episodic_memory_revocations_no_delete; DROP TRIGGER episodic_memory_revocations_no_update; DROP TABLE episodic_memory_revocations; DROP INDEX episodic_memory_tags_lookup; DROP TRIGGER episodic_memory_tags_no_delete; DROP TRIGGER episodic_memory_tags_no_update; DROP TRIGGER episodic_memory_tags_quota; DROP TABLE episodic_memory_tags; DROP TRIGGER episodic_memory_records_no_delete; DROP TRIGGER episodic_memory_records_no_update; DROP TRIGGER episodic_memory_records_quota; DROP TABLE episodic_memory_records; CREATE TABLE episodic_memory_audit(id TEXT); INSERT INTO episodic_memory_audit VALUES ('fixture'); PRAGMA user_version=14;").unwrap();
        }
        drop(store);
        let result = Store::open(&path);
        assert!(result.is_err());
        let db = Connection::open(&path).unwrap();
        let version: i64 = db
            .pragma_query_value(None, "user_version", |row| row.get(0))
            .unwrap();
        assert_eq!(version, 14);
        let task_result: String = db
            .query_row("SELECT answer FROM tasks WHERE id=?1", [&task_id], |row| {
                row.get(0)
            })
            .unwrap();
        assert_eq!(task_result, "private result text");
        let records_table: bool = db.query_row("SELECT EXISTS(SELECT 1 FROM sqlite_schema WHERE type='table' AND name='episodic_memory_records')", [], |row| row.get(0)).unwrap();
        assert!(
            !records_table,
            "migration DDL before the conflict must roll back atomically"
        );
        let audit_row: String = db
            .query_row("SELECT id FROM episodic_memory_audit", [], |row| row.get(0))
            .unwrap();
        assert_eq!(audit_row, "fixture");
        drop(db);
        std::fs::remove_file(path).unwrap();
    }
}
