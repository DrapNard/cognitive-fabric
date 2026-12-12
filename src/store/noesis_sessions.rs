//! Durable, single-writer recurrent sessions for native Noesis mechanisms.
use super::Store;
use anyhow::{bail, Context, Result};
use cogfabric_jev_model::modular_noesis::{ModularNoesisState, NoesisMechanism};
use rusqlite::{params, OptionalExtension, TransactionBehavior};
use serde::{Deserialize, Serialize};
use std::time::{SystemTime, UNIX_EPOCH};
use uuid::Uuid;

pub const MAX_SESSION_STEPS: u32 = 64;
const MAX_STATE_BYTES: usize = 256 * 1024;
type SessionRow = (
    String,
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
pub struct NoesisSession {
    pub id: String,
    pub mechanism: NoesisMechanism,
    pub model_id: String,
    pub artifact_sha256: String,
    pub native_candidate: Option<(String, u32)>,
    pub state: ModularNoesisState,
    pub cycle: u32,
    pub revision: u32,
    pub steps: u32,
    pub status: String,
}

fn now() -> Result<f64> {
    Ok(SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs_f64())
}

pub(crate) fn validate_state(state: &ModularNoesisState) -> Result<()> {
    if state.model_id.is_empty()
        || state.model_id.len() > 128
        || state.artifact_sha256.is_empty()
        || state.artifact_sha256.len() > 160
        || state.entity_ids.is_empty()
        || state.entity_ids.len() > cogfabric_jev_model::modular_noesis::MAX_REASONING_ENTITIES
        || state.format_version != cogfabric_jev_model::modular_noesis::MODULAR_NOESIS_STATE_VERSION
        || state.cycle > 4096
        || state.latent.len() > 32_768
        || state.memory.is_empty()
        || state.memory.len() > 2048
        || state.latent.len() != state.entity_ids.len().saturating_mul(state.memory.len())
        || state
            .latent
            .iter()
            .chain(&state.memory)
            .any(|value| !value.is_finite() || value.abs() > 1.0)
    {
        bail!("Noesis session state is outside its storage bounds")
    }
    Ok(())
}

impl Store {
    pub fn close_noesis_session(&self, id: &str) -> Result<()> {
        crate::security::authorize("human-cli", "jev.noesis.session.close")?;
        let db = self.lock()?;
        if db.execute(
            "UPDATE noesis_sessions SET status='closed',updated=?2 WHERE id=?1 AND status='active'",
            params![id, now()?],
        )? != 1
        {
            bail!("Noesis session is missing, running, or already closed")
        }
        Ok(())
    }

    pub fn active_noesis_session_count(&self, mechanism: NoesisMechanism) -> Result<u32> {
        crate::security::authorize("human-cli", "model.select")?;
        let db = self.lock()?;
        Ok(db.query_row(
            "SELECT count(*) FROM noesis_sessions WHERE mechanism=?1 AND status IN ('active','running')",
            [mechanism.canonical_name()],
            |row| row.get(0),
        )?)
    }

    pub fn create_noesis_session(
        &self,
        mechanism: NoesisMechanism,
        model_id: &str,
        artifact_sha256: &str,
        native_candidate: Option<(String, u32)>,
        state: ModularNoesisState,
    ) -> Result<NoesisSession> {
        crate::security::authorize("human-cli", "jev.noesis.session.create")?;
        validate_state(&state)?;
        if state.mechanism != mechanism || state.model_id != model_id {
            bail!("Noesis session state does not match the loaded artifact")
        }
        let state_json = serde_json::to_string(&state)?;
        if state_json.len() > MAX_STATE_BYTES {
            bail!("Noesis session state exceeds storage limit")
        }
        let id = Uuid::new_v4().to_string();
        let (candidate_id, candidate_version) = native_candidate
            .clone()
            .map_or((None, None), |(id, version)| (Some(id), Some(version)));
        let timestamp = now()?;
        self.lock()?.execute(
            "INSERT INTO noesis_sessions(id,mechanism,model_id,artifact_sha256,candidate_id,candidate_version,state_json,cycle,revision,steps,status,created,updated) VALUES(?1,?2,?3,?4,?5,?6,?7,?8,0,0,'active',?9,?9)",
            params![id, mechanism.canonical_name(), model_id, artifact_sha256, candidate_id, candidate_version, state_json, state.cycle, timestamp],
        )?;
        Ok(NoesisSession {
            id,
            mechanism,
            model_id: model_id.into(),
            artifact_sha256: artifact_sha256.into(),
            native_candidate,
            cycle: state.cycle as u32,
            state,
            revision: 0,
            steps: 0,
            status: "active".into(),
        })
    }

    pub fn claim_noesis_session(
        &self,
        id: &str,
        mechanism: NoesisMechanism,
        model_id: &str,
        artifact_sha256: &str,
        native_candidate: &Option<(String, u32)>,
    ) -> Result<NoesisSession> {
        crate::security::authorize("human-cli", "jev.noesis.session.step")?;
        let mut db = self.lock()?;
        let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let row: Option<SessionRow> = tx.query_row(
            "SELECT mechanism,model_id,artifact_sha256,candidate_id,candidate_version,state_json,cycle,revision,steps,status FROM noesis_sessions WHERE id=?1",
            [id],
            |r| Ok((r.get(0)?,r.get(1)?,r.get(2)?,r.get(3)?,r.get(4)?,r.get(5)?,r.get(6)?,r.get(7)?,r.get(8)?,r.get(9)?)),
        ).optional()?;
        let Some((
            stored_mechanism,
            stored_model,
            stored_artifact,
            candidate_id,
            candidate_version,
            state_json,
            cycle,
            revision,
            steps,
            status,
        )) = row
        else {
            bail!("Noesis session does not exist")
        };
        let stored_candidate = candidate_id.zip(candidate_version);
        if stored_mechanism != mechanism.canonical_name()
            || stored_model != model_id
            || stored_artifact != artifact_sha256
            || &stored_candidate != native_candidate
        {
            bail!("Noesis session belongs to a different loaded artifact")
        }
        if status != "active" || steps >= MAX_SESSION_STEPS || cycle >= 4096 {
            bail!("Noesis session is not available for another step")
        }
        if tx.execute("UPDATE noesis_sessions SET status='running',updated=?2 WHERE id=?1 AND revision=?3 AND status='active'", params![id, now()?, revision])? != 1 {
            bail!("Noesis session was concurrently claimed")
        }
        tx.commit()?;
        let state: ModularNoesisState =
            serde_json::from_str(&state_json).context("Stored Noesis state is invalid")?;
        validate_state(&state)?;
        if state.cycle != cycle as u64 || state.mechanism != mechanism || state.model_id != model_id
        {
            bail!("Stored Noesis state identity is inconsistent")
        }
        Ok(NoesisSession {
            id: id.into(),
            mechanism,
            model_id: stored_model,
            artifact_sha256: stored_artifact,
            native_candidate: stored_candidate,
            state,
            cycle,
            revision,
            steps,
            status: "running".into(),
        })
    }

    pub fn finish_noesis_session_step(
        &self,
        claimed: &NoesisSession,
        state: ModularNoesisState,
    ) -> Result<NoesisSession> {
        crate::security::authorize("human-cli", "jev.noesis.session.step")?;
        validate_state(&state)?;
        if state.mechanism != claimed.mechanism
            || state.model_id != claimed.model_id
            || state.artifact_sha256 != claimed.state.artifact_sha256
            || state.cycle <= claimed.cycle as u64
            || state.cycle > 4096
        {
            bail!("Noesis result state does not advance the pinned session")
        }
        let state_json = serde_json::to_string(&state)?;
        if state_json.len() > MAX_STATE_BYTES {
            bail!("Noesis session state exceeds storage limit")
        }
        let cycle = state.cycle as u32;
        let db = self.lock()?;
        let updated = db.execute("UPDATE noesis_sessions SET state_json=?2,cycle=?3,revision=revision+1,steps=steps+1,status='active',updated=?4 WHERE id=?1 AND revision=?5 AND status='running' AND steps<64", params![claimed.id,state_json,state.cycle,now()?,claimed.revision])?;
        if updated != 1 {
            bail!("Noesis session claim became stale")
        }
        Ok(NoesisSession {
            state,
            cycle,
            revision: claimed.revision.saturating_add(1),
            steps: claimed.steps.saturating_add(1),
            status: "active".into(),
            ..claimed.clone()
        })
    }

    pub fn interrupt_noesis_session(&self, id: &str, revision: u32) -> Result<()> {
        crate::security::authorize("human-cli", "jev.noesis.session.step")?;
        let db = self.lock()?;
        db.execute("UPDATE noesis_sessions SET status='interrupted',updated=?3 WHERE id=?1 AND revision=?2 AND status='running'", params![id,revision,now()?])?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state(cycle: u64) -> ModularNoesisState {
        ModularNoesisState {
            format_version: cogfabric_jev_model::modular_noesis::MODULAR_NOESIS_STATE_VERSION,
            mechanism: NoesisMechanism::Solver,
            model_id: "noesis.solver.test".into(),
            artifact_sha256: "a".repeat(64),
            cycle,
            entity_ids: vec!["task".into()],
            latent: vec![0.0; 4],
            memory: vec![0.0; 4],
            hypotheses: vec![],
            actions: vec![],
        }
    }

    #[test]
    fn noesis_session_pins_identity_persists_progress_and_rejects_replay() {
        let root = std::env::temp_dir().join(format!("noesis-session-{}", Uuid::new_v4()));
        std::fs::create_dir(&root).unwrap();
        let database = root.join("fabric.sqlite3");
        let store = Store::open(&database).unwrap();
        let candidate = Some((Uuid::new_v4().to_string(), 3));
        let session = store
            .create_noesis_session(
                NoesisMechanism::Solver,
                "noesis.solver.test",
                &"a".repeat(64),
                candidate.clone(),
                state(0),
            )
            .unwrap();
        assert!(store
            .claim_noesis_session(
                &session.id,
                NoesisMechanism::Solver,
                "noesis.solver.test",
                &"a".repeat(64),
                &Some((Uuid::new_v4().to_string(), 3)),
            )
            .is_err());
        let claimed = store
            .claim_noesis_session(
                &session.id,
                NoesisMechanism::Solver,
                "noesis.solver.test",
                &"a".repeat(64),
                &candidate,
            )
            .unwrap();
        assert!(store
            .claim_noesis_session(
                &session.id,
                NoesisMechanism::Solver,
                "noesis.solver.test",
                &"a".repeat(64),
                &candidate,
            )
            .is_err());
        let finished = store
            .finish_noesis_session_step(&claimed, state(2))
            .unwrap();
        assert_eq!(finished.cycle, 2);
        assert_eq!(finished.steps, 1);
        drop(store);
        let store = Store::open(&database).unwrap();
        let claimed = store
            .claim_noesis_session(
                &session.id,
                NoesisMechanism::Solver,
                "noesis.solver.test",
                &"a".repeat(64),
                &candidate,
            )
            .unwrap();
        assert_eq!(claimed.state.cycle, 2);
        store
            .interrupt_noesis_session(&session.id, claimed.revision)
            .unwrap();
        assert!(store
            .claim_noesis_session(
                &session.id,
                NoesisMechanism::Solver,
                "noesis.solver.test",
                &"a".repeat(64),
                &candidate,
            )
            .is_err());
        drop(store);
        std::fs::remove_dir_all(root).unwrap();
    }
}
