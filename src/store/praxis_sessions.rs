//! Durable, single-writer recurrent sessions for the native Praxis endpoint.
use super::Store;
use anyhow::{bail, Context, Result};
use rusqlite::{params, OptionalExtension, TransactionBehavior};
use serde::{Deserialize, Serialize};
use std::time::{SystemTime, UNIX_EPOCH};
use uuid::Uuid;

pub const MAX_SESSION_STEPS: u32 = 64;
type SessionRow = (
    String,
    String,
    Option<String>,
    Option<u32>,
    String,
    u32,
    u32,
    u32,
    String,
);

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PraxisSession {
    pub id: String,
    pub model_id: String,
    pub artifact_sha256: String,
    pub native_candidate: Option<(String, u32)>,
    pub memory: Vec<f32>,
    pub cycle: u32,
    pub revision: u32,
    pub steps: u32,
    pub status: String,
}

fn now() -> Result<f64> {
    Ok(SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs_f64())
}

impl Store {
    pub fn close_praxis_session(&self, id: &str) -> Result<()> {
        crate::security::authorize("human-cli", "jev.praxis.session.close")?;
        let db = self.lock()?;
        if db.execute(
            "UPDATE praxis_sessions SET status='closed',updated=?2 WHERE id=?1 AND status='active'",
            params![id, now()?],
        )? != 1
        {
            bail!("Praxis session is missing, running, or already closed")
        }
        Ok(())
    }

    pub fn create_praxis_session(
        &self,
        model_id: &str,
        artifact_sha256: &str,
        native_candidate: Option<(String, u32)>,
        hidden_width: usize,
    ) -> Result<PraxisSession> {
        crate::security::authorize("human-cli", "jev.praxis.session.create")?;
        if model_id.is_empty()
            || model_id.len() > 128
            || artifact_sha256.len() > 160
            || hidden_width == 0
            || hidden_width > 2048
        {
            bail!("Praxis session identity or dimensions exceed their bounds")
        }
        let id = Uuid::new_v4().to_string();
        let memory = vec![0.0; hidden_width];
        let memory_json = serde_json::to_string(&memory)?;
        let (candidate_id, candidate_version) = native_candidate
            .clone()
            .map(|(id, version)| (Some(id), Some(version)))
            .unwrap_or((None, None));
        let timestamp = now()?;
        let db = self.lock()?;
        db.execute(
            "INSERT INTO praxis_sessions(id,model_id,artifact_sha256,candidate_id,candidate_version,memory_json,cycle,revision,steps,status,created,updated) VALUES(?1,?2,?3,?4,?5,?6,0,0,0,'active',?7,?7)",
            params![id, model_id, artifact_sha256, candidate_id, candidate_version, memory_json, timestamp],
        )?;
        Ok(PraxisSession {
            id,
            model_id: model_id.to_owned(),
            artifact_sha256: artifact_sha256.to_owned(),
            native_candidate,
            memory,
            cycle: 0,
            revision: 0,
            steps: 0,
            status: "active".into(),
        })
    }

    pub fn claim_praxis_session(
        &self,
        id: &str,
        model_id: &str,
        artifact_sha256: &str,
        native_candidate: &Option<(String, u32)>,
    ) -> Result<PraxisSession> {
        crate::security::authorize("human-cli", "jev.praxis.session.step")?;
        let mut db = self.lock()?;
        let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let row: Option<SessionRow> = tx.query_row(
            "SELECT model_id,artifact_sha256,candidate_id,candidate_version,memory_json,cycle,revision,steps,status FROM praxis_sessions WHERE id=?1", [id],
            |r| Ok((r.get(0)?,r.get(1)?,r.get(2)?,r.get(3)?,r.get(4)?,r.get(5)?,r.get(6)?,r.get(7)?,r.get(8)?)),
        ).optional()?;
        let Some((
            stored_model,
            stored_artifact,
            candidate_id,
            candidate_version,
            memory_json,
            cycle,
            revision,
            steps,
            status,
        )) = row
        else {
            bail!("Praxis session does not exist")
        };
        let stored_candidate = candidate_id.zip(candidate_version);
        if stored_model != model_id
            || stored_artifact != artifact_sha256
            || &stored_candidate != native_candidate
        {
            bail!("Praxis session belongs to a different loaded artifact")
        }
        if status != "active" || steps >= MAX_SESSION_STEPS || cycle >= 4096 {
            bail!("Praxis session is not available for another step")
        }
        let updated = tx.execute("UPDATE praxis_sessions SET status='running',updated=?2 WHERE id=?1 AND revision=?3 AND status='active'", params![id, now()?, revision])?;
        if updated != 1 {
            bail!("Praxis session was concurrently claimed")
        }
        tx.commit()?;
        let memory: Vec<f32> =
            serde_json::from_str(&memory_json).context("Stored Praxis memory is invalid")?;
        if memory.is_empty()
            || memory.len() > 2048
            || memory.iter().any(|v| !v.is_finite() || v.abs() > 1.0)
        {
            bail!("Stored Praxis memory is outside bounds")
        }
        Ok(PraxisSession {
            id: id.into(),
            model_id: stored_model,
            artifact_sha256: stored_artifact,
            native_candidate: stored_candidate,
            memory,
            cycle,
            revision,
            steps,
            status: "running".into(),
        })
    }

    pub fn finish_praxis_session_step(
        &self,
        claimed: &PraxisSession,
        memory: &[f32],
    ) -> Result<PraxisSession> {
        if memory.is_empty()
            || memory.len() > 2048
            || memory.iter().any(|v| !v.is_finite() || v.abs() > 1.0)
        {
            bail!("Praxis memory output is outside bounds")
        }
        let memory_json = serde_json::to_string(memory)?;
        if memory_json.len() > 32768 {
            bail!("Praxis memory exceeds persistence bounds")
        }
        let mut db = self.lock()?;
        let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let updated = tx.execute("UPDATE praxis_sessions SET memory_json=?2,cycle=cycle+1,revision=revision+1,steps=steps+1,status='active',updated=?3 WHERE id=?1 AND revision=?4 AND status='running' AND steps<64", params![claimed.id,memory_json,now()?,claimed.revision])?;
        if updated != 1 {
            bail!("Praxis session completion lost its claim")
        }
        tx.commit()?;
        Ok(PraxisSession {
            memory: memory.to_vec(),
            cycle: claimed.cycle + 1,
            revision: claimed.revision + 1,
            steps: claimed.steps + 1,
            status: "active".into(),
            ..claimed.clone()
        })
    }

    pub fn interrupt_praxis_session(&self, id: &str, revision: u32) -> Result<()> {
        let db = self.lock()?;
        db.execute("UPDATE praxis_sessions SET status='interrupted',updated=?3 WHERE id=?1 AND revision=?2 AND status='running'", params![id,revision,now()?])?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn praxis_session_claim_is_single_writer_and_progress_is_durable() {
        let root = std::env::temp_dir().join(format!("praxis-session-{}", Uuid::new_v4()));
        std::fs::create_dir(&root).unwrap();
        let database = root.join("fabric.sqlite3");
        let store = Store::open(&database).unwrap();
        let identity = Some((Uuid::new_v4().to_string(), 3));
        let created = store
            .create_praxis_session("model-a", &"a".repeat(129), identity.clone(), 4)
            .unwrap();
        let claimed = store
            .claim_praxis_session(&created.id, "model-a", &"a".repeat(129), &identity)
            .unwrap();
        assert!(store
            .claim_praxis_session(&created.id, "model-a", &"a".repeat(129), &identity)
            .is_err());
        let completed = store
            .finish_praxis_session_step(&claimed, &[0.1, 0.2, 0.3, 0.4])
            .unwrap();
        assert_eq!(completed.cycle, 1);
        assert_eq!(completed.steps, 1);
        drop(store);
        let store = Store::open(&database).unwrap();
        let next = store
            .claim_praxis_session(&created.id, "model-a", &"a".repeat(129), &identity)
            .unwrap();
        assert_eq!(next.memory, vec![0.1, 0.2, 0.3, 0.4]);
        assert_eq!(next.revision, 1);
        assert!(store
            .claim_praxis_session(&created.id, "model-b", &"a".repeat(129), &identity)
            .is_err());
        drop(store);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn failed_praxis_step_is_marked_interrupted_and_not_replayed() {
        let store = Store::in_memory().unwrap();
        let created = store
            .create_praxis_session("model-a", &"a".repeat(129), None, 2)
            .unwrap();
        let claimed = store
            .claim_praxis_session(&created.id, "model-a", &"a".repeat(129), &None)
            .unwrap();
        store
            .interrupt_praxis_session(&claimed.id, claimed.revision)
            .unwrap();
        assert!(store
            .claim_praxis_session(&created.id, "model-a", &"a".repeat(129), &None)
            .is_err());
    }
}
