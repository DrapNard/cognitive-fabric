//! Durable single-writer state for the contract-bound Solver→Critic workflow.
use super::{noesis_sessions::validate_state, Store};
use anyhow::{bail, Context, Result};
use cogfabric_jev_model::modular_noesis::{ModularNoesisState, NoesisMechanism};
use rusqlite::{params, OptionalExtension, TransactionBehavior};
use serde::{Deserialize, Serialize};
use std::time::{SystemTime, UNIX_EPOCH};
use uuid::Uuid;

const MAX_STATE_BYTES: usize = 256 * 1024;
pub const MAX_PAIR_SESSION_STEPS: u32 = 64;

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct NoesisPairSession {
    pub id: String,
    pub contract_sha256: String,
    pub solver_state: ModularNoesisState,
    pub critic_state: ModularNoesisState,
    pub cycle: u32,
    pub revision: u32,
    pub steps: u32,
    pub status: String,
}

fn now() -> Result<f64> {
    Ok(SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs_f64())
}

fn validate_pair(
    contract_sha256: &str,
    solver: &ModularNoesisState,
    critic: &ModularNoesisState,
) -> Result<()> {
    if contract_sha256.len() != 64
        || !contract_sha256
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
        || solver.mechanism != NoesisMechanism::Solver
        || critic.mechanism != NoesisMechanism::Critic
        || solver.entity_ids != critic.entity_ids
        || solver.cycle.abs_diff(critic.cycle) > MAX_PAIR_SESSION_STEPS as u64
    {
        bail!("Noesis pair session identity is invalid")
    }
    validate_state(solver)?;
    validate_state(critic)?;
    Ok(())
}

impl Store {
    pub fn create_noesis_pair_session(
        &self,
        contract_sha256: &str,
        solver_state: ModularNoesisState,
        critic_state: ModularNoesisState,
    ) -> Result<NoesisPairSession> {
        crate::security::authorize("human-cli", "jev.noesis.session.create")?;
        validate_pair(contract_sha256, &solver_state, &critic_state)?;
        let solver_json = serde_json::to_string(&solver_state)?;
        let critic_json = serde_json::to_string(&critic_state)?;
        if solver_json.len() > MAX_STATE_BYTES || critic_json.len() > MAX_STATE_BYTES {
            bail!("Noesis pair session state exceeds storage limit")
        }
        let id = Uuid::new_v4().to_string();
        let cycle = solver_state.cycle.min(critic_state.cycle) as u32;
        let timestamp = now()?;
        self.lock()?.execute(
            "INSERT INTO noesis_pair_sessions(id,contract_sha256,solver_state_json,critic_state_json,cycle,revision,steps,status,created,updated) VALUES(?1,?2,?3,?4,?5,0,0,'active',?6,?6)",
            params![id, contract_sha256, solver_json, critic_json, cycle, timestamp],
        )?;
        Ok(NoesisPairSession {
            id,
            contract_sha256: contract_sha256.into(),
            solver_state,
            critic_state,
            cycle,
            revision: 0,
            steps: 0,
            status: "active".into(),
        })
    }

    pub fn claim_noesis_pair_session(
        &self,
        id: &str,
        contract_sha256: &str,
    ) -> Result<NoesisPairSession> {
        crate::security::authorize("human-cli", "jev.noesis.session.step")?;
        let mut db = self.lock()?;
        let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let row: Option<(String, String, String, u32, u32, u32, String)> = tx
            .query_row(
                "SELECT contract_sha256,solver_state_json,critic_state_json,cycle,revision,steps,status FROM noesis_pair_sessions WHERE id=?1",
                [id],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?, row.get(4)?, row.get(5)?, row.get(6)?)),
            )
            .optional()?;
        let Some((stored_contract, solver_json, critic_json, cycle, revision, steps, status)) = row
        else {
            bail!("Noesis pair session does not exist")
        };
        if stored_contract != contract_sha256 {
            bail!("Noesis pair session belongs to a different contract")
        }
        if status != "active" || steps >= MAX_PAIR_SESSION_STEPS || cycle >= 4096 {
            bail!("Noesis pair session is not available for another step")
        }
        if tx.execute("UPDATE noesis_pair_sessions SET status='running',updated=?2 WHERE id=?1 AND revision=?3 AND status='active'", params![id, now()?, revision])? != 1 {
            bail!("Noesis pair session was concurrently claimed")
        }
        tx.commit()?;
        let solver_state: ModularNoesisState =
            serde_json::from_str(&solver_json).context("Stored Solver session state is invalid")?;
        let critic_state: ModularNoesisState =
            serde_json::from_str(&critic_json).context("Stored Critic session state is invalid")?;
        validate_pair(contract_sha256, &solver_state, &critic_state)?;
        if solver_state.cycle < cycle as u64 || critic_state.cycle < cycle as u64 {
            bail!("Stored Noesis pair cycle is inconsistent")
        }
        Ok(NoesisPairSession {
            id: id.into(),
            contract_sha256: stored_contract,
            solver_state,
            critic_state,
            cycle,
            revision,
            steps,
            status: "running".into(),
        })
    }

    pub fn finish_noesis_pair_session_step(
        &self,
        claimed: &NoesisPairSession,
        solver_state: ModularNoesisState,
        critic_state: ModularNoesisState,
    ) -> Result<NoesisPairSession> {
        crate::security::authorize("human-cli", "jev.noesis.session.step")?;
        validate_pair(&claimed.contract_sha256, &solver_state, &critic_state)?;
        if solver_state.cycle <= claimed.solver_state.cycle
            || critic_state.cycle <= claimed.critic_state.cycle
            || solver_state.entity_ids != claimed.solver_state.entity_ids
            || solver_state.model_id != claimed.solver_state.model_id
            || solver_state.artifact_sha256 != claimed.solver_state.artifact_sha256
            || critic_state.entity_ids != claimed.critic_state.entity_ids
            || critic_state.model_id != claimed.critic_state.model_id
            || critic_state.artifact_sha256 != claimed.critic_state.artifact_sha256
        {
            bail!("Noesis pair result does not advance its pinned session")
        }
        let solver_json = serde_json::to_string(&solver_state)?;
        let critic_json = serde_json::to_string(&critic_state)?;
        if solver_json.len() > MAX_STATE_BYTES || critic_json.len() > MAX_STATE_BYTES {
            bail!("Noesis pair session state exceeds storage limit")
        }
        // The scalar session cycle is the lower of the two role-local cycle
        // counts. Bidirectional sessions run Solver twice for each Critic
        // step, so the role states may legitimately advance by different
        // amounts while the session revision advances once.
        let cycle = solver_state.cycle.min(critic_state.cycle) as u32;
        let updated = self.lock()?.execute(
            "UPDATE noesis_pair_sessions SET solver_state_json=?2,critic_state_json=?3,cycle=?4,revision=revision+1,steps=steps+1,status='active',updated=?5 WHERE id=?1 AND revision=?6 AND status='running' AND steps<64",
            params![claimed.id, solver_json, critic_json, cycle, now()?, claimed.revision],
        )?;
        if updated != 1 {
            bail!("Noesis pair session claim became stale")
        }
        Ok(NoesisPairSession {
            solver_state,
            critic_state,
            cycle,
            revision: claimed.revision.saturating_add(1),
            steps: claimed.steps.saturating_add(1),
            status: "active".into(),
            ..claimed.clone()
        })
    }

    pub fn interrupt_noesis_pair_session(&self, id: &str, revision: u32) -> Result<()> {
        crate::security::authorize("human-cli", "jev.noesis.session.step")?;
        self.lock()?.execute(
            "UPDATE noesis_pair_sessions SET status='interrupted',updated=?3 WHERE id=?1 AND revision=?2 AND status='running'",
            params![id, revision, now()?],
        )?;
        Ok(())
    }

    pub fn close_noesis_pair_session(&self, id: &str) -> Result<()> {
        crate::security::authorize("human-cli", "jev.noesis.session.close")?;
        if self.lock()?.execute(
            "UPDATE noesis_pair_sessions SET status='closed',updated=?2 WHERE id=?1 AND status='active'",
            params![id, now()?],
        )? != 1 {
            bail!("Noesis pair session is missing, running, or already closed")
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state(mechanism: NoesisMechanism, cycle: u64) -> ModularNoesisState {
        ModularNoesisState {
            format_version: cogfabric_jev_model::modular_noesis::MODULAR_NOESIS_STATE_VERSION,
            mechanism,
            model_id: format!("noesis.{}.test", mechanism.canonical_name()),
            artifact_sha256: if mechanism == NoesisMechanism::Solver {
                "a"
            } else {
                "b"
            }
            .repeat(64),
            cycle,
            entity_ids: vec!["task".into()],
            latent: vec![0.0; 4],
            memory: vec![0.0; 4],
            hypotheses: vec![],
            actions: vec![],
        }
    }

    #[test]
    fn noesis_pair_session_advances_both_states_under_one_claim() {
        let root = std::env::temp_dir().join(format!("noesis-pair-session-{}", Uuid::new_v4()));
        std::fs::create_dir(&root).unwrap();
        let database = root.join("fabric.sqlite3");
        let store = Store::open(&database).unwrap();
        let contract = "c".repeat(64);
        let session = store
            .create_noesis_pair_session(
                &contract,
                state(NoesisMechanism::Solver, 0),
                state(NoesisMechanism::Critic, 0),
            )
            .unwrap();
        assert!(store
            .claim_noesis_pair_session(&session.id, &"d".repeat(64))
            .is_err());
        let claimed = store
            .claim_noesis_pair_session(&session.id, &contract)
            .unwrap();
        assert!(store
            .claim_noesis_pair_session(&session.id, &contract)
            .is_err());
        let finished = store
            .finish_noesis_pair_session_step(
                &claimed,
                state(NoesisMechanism::Solver, 2),
                state(NoesisMechanism::Critic, 1),
            )
            .unwrap();
        assert_eq!(finished.cycle, 1);
        assert_eq!(finished.steps, 1);
        drop(store);

        let store = Store::open(&database).unwrap();
        let claimed = store
            .claim_noesis_pair_session(&session.id, &contract)
            .unwrap();
        assert_eq!(claimed.solver_state.cycle, 2);
        assert_eq!(claimed.critic_state.cycle, 1);
        store
            .interrupt_noesis_pair_session(&session.id, claimed.revision)
            .unwrap();
        assert!(store
            .claim_noesis_pair_session(&session.id, &contract)
            .is_err());
        drop(store);
        std::fs::remove_dir_all(root).unwrap();
    }
}
