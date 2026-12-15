//! Durable coupled recurrent state for native Praxis–Noesis sessions.
use super::Store;
use anyhow::{bail, Context, Result};
use cogfabric_jev_model::PersistentCognitiveState;
use rusqlite::{params, OptionalExtension, TransactionBehavior};
use serde::{Deserialize, Serialize};
use std::time::{SystemTime, UNIX_EPOCH};
use uuid::Uuid;

pub const MAX_SESSION_STEPS: u32 = 64;
const MAX_STATE_BYTES: usize = 256 * 1024;
const MAX_IDENTITY_BYTES: usize = 8192;

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct NativeCandidatePin {
    pub id: String,
    pub version: u32,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct NativeSelectionPin {
    pub id: String,
    pub revision: u32,
    pub action: String,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct JevRolePin {
    pub model_id: String,
    /// Full manifest and checkpoint digest pair used by Engine loading.
    pub artifact_sha256: String,
    /// Checkpoint digest embedded in `PersistentCognitiveState`.
    pub checkpoint_sha256: String,
    pub native_candidate: Option<NativeCandidatePin>,
    pub native_selection: Option<NativeSelectionPin>,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct JevPairIdentity {
    pub praxis: JevRolePin,
    pub noesis: JevRolePin,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct JevPairSession {
    pub id: String,
    pub identity: JevPairIdentity,
    pub state: PersistentCognitiveState,
    pub cycle: u32,
    pub revision: u32,
    pub steps: u32,
    pub status: String,
}

/// Shared cross-process runtime ownership held while a native session request
/// runs. Exclusive recovery cannot proceed until this guard is dropped.
#[must_use = "keep the native session lease alive until request processing is complete"]
pub struct NativeSessionRuntimeLease {
    _runtime_lease: Option<crate::recovery::ExecutionLease>,
}

type SessionRow = (String, String, u32, u32, u32, String);

fn now() -> Result<f64> {
    Ok(SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs_f64())
}

fn valid_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn validate_role_pin(pin: &JevRolePin) -> Result<()> {
    let mut artifact_digests = pin.artifact_sha256.split(':');
    let manifest_digest = artifact_digests.next();
    let checkpoint_digest = artifact_digests.next();
    if pin.model_id.is_empty()
        || pin.model_id.len() > 128
        || artifact_digests.next().is_some()
        || manifest_digest.is_none_or(|digest| !valid_sha256(digest))
        || checkpoint_digest.is_none_or(|digest| !valid_sha256(digest))
        || !valid_sha256(&pin.checkpoint_sha256)
        || checkpoint_digest != Some(pin.checkpoint_sha256.as_str())
    {
        bail!("Jev pair role identity is outside its bounds")
    }
    if let Some(candidate) = &pin.native_candidate {
        Uuid::parse_str(&candidate.id)?;
        if !(1..=1_000_000).contains(&candidate.version) {
            bail!("Jev pair candidate version is outside its bounds")
        }
    }
    if let Some(selection) = &pin.native_selection {
        Uuid::parse_str(&selection.id)?;
        if !(1..=1_000_000).contains(&selection.revision)
            || !matches!(selection.action.as_str(), "select" | "rollback")
            || pin.native_candidate.is_none()
        {
            bail!("Jev pair selection pin is invalid")
        }
    }
    Ok(())
}

pub fn validate_pair_state(
    identity: &JevPairIdentity,
    state: &PersistentCognitiveState,
) -> Result<()> {
    validate_role_pin(&identity.praxis)?;
    validate_role_pin(&identity.noesis)?;
    let mut entity_ids = std::collections::BTreeSet::new();
    if state.format_version != 2
        || state.cycle > 4096
        || state.praxis_model_id != identity.praxis.model_id
        || state.noesis_model_id != identity.noesis.model_id
        || state.praxis_artifact_sha256 != identity.praxis.checkpoint_sha256
        || state.noesis_artifact_sha256 != identity.noesis.checkpoint_sha256
        || state.entity_ids.is_empty()
        || state.architecture_id != cogfabric_jev_model::ARTIFACT_ARCHITECTURE_ID
        || state.architecture_revision != "2"
        || state.entity_ids.len() > 64
        || state.entity_ids.iter().any(|id| {
            id.is_empty()
                || id.len() > 128
                || id.chars().any(char::is_control)
                || !entity_ids.insert(id)
        })
        || state.praxis_latent.is_empty()
        || state.praxis_latent.len() > 2048
        || state.noesis_latent.is_empty()
        || state.noesis_latent.len() > 32_768
        || !state
            .noesis_latent
            .len()
            .is_multiple_of(state.entity_ids.len())
        || state.praxis_to_noesis.is_empty()
        || state.praxis_to_noesis.len() > 2048
        || state.noesis_to_praxis.is_empty()
        || state.noesis_to_praxis.len() > 2048
        || state
            .praxis_latent
            .iter()
            .chain(&state.noesis_latent)
            .chain(&state.praxis_to_noesis)
            .chain(&state.noesis_to_praxis)
            .any(|value| !value.is_finite() || value.abs() > 1.0)
    {
        bail!("Jev pair session state does not match its pinned roles or bounds")
    }
    Ok(())
}

impl Store {
    /// Acquire shared runtime ownership for a complete native session request.
    /// Persistent Stores use an OS flock that is released if the process exits.
    pub fn acquire_native_session_runtime_lease(&self) -> Result<NativeSessionRuntimeLease> {
        crate::security::authorize("human-cli", "jev.cognitive.session.step")?;
        Ok(NativeSessionRuntimeLease {
            _runtime_lease: self.execution_lease()?,
        })
    }

    pub fn inspect_jev_pair_session(&self, id: &str) -> Result<JevPairSession> {
        crate::security::authorize("human-cli", "model.select")?;
        Uuid::parse_str(id)?;
        let db = self.lock()?;
        let row: Option<SessionRow> = db
            .query_row(
                "SELECT identity_json,state_json,cycle,revision,steps,status FROM jev_pair_sessions WHERE id=?1",
                [id],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?, row.get(4)?, row.get(5)?)),
            )
            .optional()?;
        let Some((identity_json, state_json, cycle, revision, steps, status)) = row else {
            bail!("Jev pair session does not exist")
        };
        let identity: JevPairIdentity =
            serde_json::from_str(&identity_json).context("Stored Jev pair identity is invalid")?;
        let state: PersistentCognitiveState =
            serde_json::from_str(&state_json).context("Stored Jev pair state is invalid")?;
        validate_pair_state(&identity, &state)?;
        if state.cycle != cycle as u64 {
            bail!("Stored Jev pair cycle differs from its checkpoint")
        }
        Ok(JevPairSession {
            id: id.into(),
            identity,
            state,
            cycle,
            revision,
            steps,
            status,
        })
    }

    pub fn create_jev_pair_session(
        &self,
        identity: JevPairIdentity,
        state: PersistentCognitiveState,
    ) -> Result<JevPairSession> {
        crate::security::authorize("human-cli", "jev.cognitive.session.create")?;
        validate_pair_state(&identity, &state)?;
        if state.cycle != 0 {
            bail!("New Jev pair session must start at cycle zero")
        }
        let identity_json = serde_json::to_string(&identity)?;
        let state_json = serde_json::to_string(&state)?;
        if identity_json.len() > MAX_IDENTITY_BYTES || state_json.len() > MAX_STATE_BYTES {
            bail!("Jev pair session snapshot exceeds storage limits")
        }
        let id = Uuid::new_v4().to_string();
        let timestamp = now()?;
        self.lock()?.execute(
            "INSERT INTO jev_pair_sessions(id,identity_json,state_json,cycle,revision,steps,status,created,updated) VALUES(?1,?2,?3,0,0,0,'active',?4,?4)",
            params![id, identity_json, state_json, timestamp],
        )?;
        Ok(JevPairSession {
            id,
            identity,
            state,
            cycle: 0,
            revision: 0,
            steps: 0,
            status: "active".into(),
        })
    }

    /// Atomically grant one local native-inference cycle to the exact pinned
    /// Praxis/Noesis pair. Provider calls and external effects are not covered.
    pub fn claim_jev_pair_session(
        &self,
        id: &str,
        expected_revision: u32,
        identity: &JevPairIdentity,
    ) -> Result<JevPairSession> {
        crate::security::authorize("human-cli", "jev.cognitive.session.step")?;
        let mut db = self.lock()?;
        let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let row: Option<SessionRow> = tx
            .query_row(
                "SELECT identity_json,state_json,cycle,revision,steps,status FROM jev_pair_sessions WHERE id=?1",
                [id],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?, row.get(4)?, row.get(5)?)),
            )
            .optional()?;
        let Some((identity_json, state_json, cycle, revision, steps, status)) = row else {
            bail!("Jev pair session does not exist")
        };
        let saved_identity: JevPairIdentity =
            serde_json::from_str(&identity_json).context("Stored Jev pair identity is invalid")?;
        if &saved_identity != identity {
            bail!("Jev pair session belongs to different loaded artifacts or selections")
        }
        if revision != expected_revision
            || status != "active"
            || steps >= MAX_SESSION_STEPS
            || cycle >= 4096
        {
            bail!("Jev pair session is stale, claimed, or exhausted")
        }
        let state: PersistentCognitiveState =
            serde_json::from_str(&state_json).context("Stored Jev pair state is invalid")?;
        validate_pair_state(&saved_identity, &state)?;
        if state.cycle != cycle as u64 {
            bail!("Stored Jev pair cycle differs from its checkpoint")
        }
        if tx.execute(
            "UPDATE jev_pair_sessions SET status='running',revision=revision+1,updated=?2 WHERE id=?1 AND revision=?3 AND status='active'",
            params![id, now()?, revision],
        )? != 1
        {
            bail!("Jev pair session was concurrently claimed")
        }
        tx.commit()?;
        Ok(JevPairSession {
            id: id.into(),
            identity: saved_identity,
            state,
            cycle,
            revision: revision + 1,
            steps,
            status: "running".into(),
        })
    }

    /// Commit both roles' recurrent state and learned bidirectional messages
    /// together. A partial pair update can never become the next checkpoint.
    pub fn finish_jev_pair_session_step(
        &self,
        claimed: &JevPairSession,
        state: PersistentCognitiveState,
    ) -> Result<JevPairSession> {
        crate::security::authorize("human-cli", "jev.cognitive.session.step")?;
        validate_pair_state(&claimed.identity, &state)?;
        if state.cycle != claimed.cycle as u64 + 1
            || state.cycle > 4096
            || state.entity_ids != claimed.state.entity_ids
            || state.praxis_latent.len() != claimed.state.praxis_latent.len()
            || state.noesis_latent.len() != claimed.state.noesis_latent.len()
            || state.praxis_to_noesis.len() != claimed.state.praxis_to_noesis.len()
            || state.noesis_to_praxis.len() != claimed.state.noesis_to_praxis.len()
        {
            bail!("Jev pair session result must advance exactly one cycle")
        }
        let state_json = serde_json::to_string(&state)?;
        if state_json.len() > MAX_STATE_BYTES {
            bail!("Jev pair session state exceeds storage limit")
        }
        let timestamp = now()?;
        let db = self.lock()?;
        let changed = db.execute(
            "UPDATE jev_pair_sessions SET state_json=?2,cycle=?3,revision=revision+1,steps=steps+1,status='active',updated=?4 WHERE id=?1 AND revision=?5 AND status='running' AND steps<64",
            params![claimed.id, state_json, state.cycle, timestamp, claimed.revision],
        )?;
        if changed != 1 {
            bail!("Jev pair session claim became stale")
        }
        Ok(JevPairSession {
            state,
            cycle: claimed.cycle + 1,
            revision: claimed.revision + 1,
            steps: claimed.steps + 1,
            status: "active".into(),
            ..claimed.clone()
        })
    }

    pub fn interrupt_jev_pair_session(&self, id: &str, revision: u32) -> Result<()> {
        crate::security::authorize("human-cli", "jev.cognitive.session.step")?;
        let changed = self.lock()?.execute(
            "UPDATE jev_pair_sessions SET status='interrupted',updated=?3 WHERE id=?1 AND revision=?2 AND status='running'",
            params![id, revision, now()?],
        )?;
        if changed != 1 {
            bail!("Jev pair session is not claimed at that revision")
        }
        Ok(())
    }

    /// Recover a local, side-effect-free native inference claim after explicit
    /// operator confirmation that replaying the last uncommitted cycle is safe.
    /// The revision increment fences any stale worker that later attempts to
    /// commit the pre-recovery result.
    pub fn recover_jev_pair_session(
        &self,
        id: &str,
        revision: u32,
        operator_confirm_no_external_effects: bool,
    ) -> Result<()> {
        crate::security::authorize("human-cli", "jev.cognitive.session.recover")?;
        if !operator_confirm_no_external_effects {
            bail!("Interrupted Jev pair session requires explicit operator approval")
        }
        // Persistent native workers hold a shared runtime lease until their
        // claim guard drops. Exclusive recovery therefore proves no server
        // process using this database still owns a native inference claim.
        // In-memory stores have no cross-process workers or lease path.
        let _exclusive_runtime_lease = self
            .runtime_lock
            .as_deref()
            .map(|path| {
                crate::recovery::ExecutionLease::acquire(path, true).map_err(|error| {
                    error.context("Cannot recover a native session while a runtime worker is live")
                })
            })
            .transpose()?;
        let changed = self.lock()?.execute(
            "UPDATE jev_pair_sessions SET status='active',revision=revision+1,updated=?3 WHERE id=?1 AND revision=?2 AND status IN ('running','interrupted')",
            params![id, revision, now()?],
        )?;
        if changed != 1 {
            bail!("Jev pair session is not interrupted at that revision")
        }
        Ok(())
    }

    pub fn close_jev_pair_session(&self, id: &str) -> Result<()> {
        crate::security::authorize("human-cli", "jev.cognitive.session.close")?;
        let changed = self.lock()?.execute(
            "UPDATE jev_pair_sessions SET status='closed',updated=?2 WHERE id=?1 AND status='active'",
            params![id, now()?],
        )?;
        if changed != 1 {
            bail!("Jev pair session is missing, running, or already closed")
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::native_session_data::{NativeSessionDataKind, NativeSessionDataRecord};

    fn identity() -> JevPairIdentity {
        JevPairIdentity {
            praxis: JevRolePin {
                model_id: "praxis.test".into(),
                artifact_sha256: format!("{}:{}", "a".repeat(64), "b".repeat(64)),
                checkpoint_sha256: "b".repeat(64),
                native_candidate: Some(NativeCandidatePin {
                    id: Uuid::new_v4().to_string(),
                    version: 3,
                }),
                native_selection: Some(NativeSelectionPin {
                    id: Uuid::new_v4().to_string(),
                    revision: 2,
                    action: "select".into(),
                }),
            },
            noesis: JevRolePin {
                model_id: "noesis.test".into(),
                artifact_sha256: format!("{}:{}", "c".repeat(64), "d".repeat(64)),
                checkpoint_sha256: "d".repeat(64),
                native_candidate: Some(NativeCandidatePin {
                    id: Uuid::new_v4().to_string(),
                    version: 4,
                }),
                native_selection: Some(NativeSelectionPin {
                    id: Uuid::new_v4().to_string(),
                    revision: 5,
                    action: "rollback".into(),
                }),
            },
        }
    }

    fn state(identity: &JevPairIdentity, cycle: u64) -> PersistentCognitiveState {
        PersistentCognitiveState {
            format_version: 2,
            cycle,
            praxis_model_id: identity.praxis.model_id.clone(),
            praxis_artifact_sha256: identity.praxis.checkpoint_sha256.clone(),
            noesis_model_id: identity.noesis.model_id.clone(),
            noesis_artifact_sha256: identity.noesis.checkpoint_sha256.clone(),
            architecture_id: cogfabric_jev_model::ARTIFACT_ARCHITECTURE_ID.into(),
            architecture_revision: "2".into(),
            entity_ids: vec!["root".into()],
            praxis_latent: vec![0.0; 4],
            noesis_latent: vec![0.0; 4],
            praxis_to_noesis: vec![0.0; 2],
            noesis_to_praxis: vec![0.0; 2],
        }
    }

    #[test]
    fn coupled_checkpoint_is_atomic_pinned_and_reopenable() {
        let root = std::env::temp_dir().join(format!("jev-pair-session-{}", Uuid::new_v4()));
        std::fs::create_dir(&root).unwrap();
        let database = root.join("state.sqlite3");
        let store = Store::open(&database).unwrap();
        let identity = identity();
        let created = store
            .create_jev_pair_session(identity.clone(), state(&identity, 0))
            .unwrap();
        let first_claim = store
            .claim_jev_pair_session(&created.id, 0, &identity)
            .unwrap();
        assert_eq!(first_claim.revision, 1);
        assert!(store
            .claim_jev_pair_session(&created.id, 0, &identity)
            .is_err());

        let reopened = Store::open(&database).unwrap();
        assert!(reopened
            .claim_jev_pair_session(&created.id, 1, &identity)
            .is_err());
        reopened
            .recover_jev_pair_session(&created.id, 1, false)
            .unwrap_err();
        reopened
            .recover_jev_pair_session(&created.id, 1, true)
            .unwrap();
        let claimed = reopened
            .claim_jev_pair_session(&created.id, 2, &identity)
            .unwrap();
        assert!(reopened
            .finish_jev_pair_session_step(&first_claim, state(&identity, 1))
            .unwrap_err()
            .to_string()
            .contains("stale"));
        let changed_identity = JevPairIdentity {
            praxis: JevRolePin {
                artifact_sha256: format!("{}:{}", "e".repeat(64), "b".repeat(64)),
                ..identity.praxis.clone()
            },
            ..identity.clone()
        };
        assert!(reopened
            .claim_jev_pair_session(&created.id, 0, &changed_identity)
            .is_err());
        let mut next = state(&identity, 1);
        next.praxis_to_noesis = vec![0.25, -0.5];
        next.noesis_to_praxis = vec![-0.25, 0.5];
        let complete = reopened
            .finish_jev_pair_session_step(&claimed, next.clone())
            .unwrap();
        assert_eq!(complete.revision, 4);
        assert_eq!(complete.steps, 1);
        assert_eq!(complete.state.praxis_to_noesis, next.praxis_to_noesis);
        assert_eq!(complete.state.noesis_to_praxis, next.noesis_to_praxis);
        drop(store);
        drop(reopened);
        let after_reopen = Store::open(&database).unwrap();
        let claimed = after_reopen
            .claim_jev_pair_session(&created.id, 4, &identity)
            .unwrap();
        assert_eq!(claimed.state.cycle, 1);
        assert_eq!(claimed.state.praxis_to_noesis, next.praxis_to_noesis);
        assert_eq!(claimed.state.noesis_to_praxis, next.noesis_to_praxis);
        after_reopen
            .interrupt_jev_pair_session(&created.id, 5)
            .unwrap();
        drop(after_reopen);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn session_lease_child_holds_runtime_lock() {
        let Ok(database) = std::env::var("CGF_SESSION_LEASE_CHILD_DB") else {
            return;
        };
        let ready = std::env::var("CGF_SESSION_LEASE_CHILD_READY").unwrap();
        let session_id = std::env::var("CGF_SESSION_LEASE_CHILD_SESSION").unwrap();
        let revision = std::env::var("CGF_SESSION_LEASE_CHILD_REVISION")
            .unwrap()
            .parse::<u32>()
            .unwrap();
        let store = Store::open(std::path::Path::new(&database)).unwrap();
        let _lease = store.execution_lease().unwrap().unwrap();
        let session = store.inspect_jev_pair_session(&session_id).unwrap();
        store
            .claim_jev_pair_session(&session_id, revision, &session.identity)
            .unwrap();
        std::fs::write(ready, b"ready").unwrap();
        loop {
            std::thread::sleep(std::time::Duration::from_secs(30));
        }
    }

    #[cfg(unix)]
    #[test]
    fn crashed_owner_releases_cross_process_lease_and_preserves_checkpoint_for_recovery() {
        use std::{
            process::{Command, Stdio},
            time::{Duration, Instant},
        };

        let root = std::env::temp_dir().join(format!("jev-pair-crash-{}", Uuid::new_v4()));
        std::fs::create_dir(&root).unwrap();
        let database = root.join("state.sqlite3");
        let ready = root.join("child.ready");
        let store = Store::open(&database).unwrap();
        let identity = identity();
        let created = store
            .create_jev_pair_session(identity.clone(), state(&identity, 0))
            .unwrap();
        let first_claim = store
            .claim_jev_pair_session(&created.id, 0, &identity)
            .unwrap();
        let mut next = state(&identity, 1);
        next.praxis_to_noesis = vec![0.25, -0.5];
        let committed = store
            .finish_jev_pair_session_step(&first_claim, next.clone())
            .unwrap();
        let generation = NativeSessionDataRecord {
            sequence: u8::MAX.into(),
            kind: NativeSessionDataKind::Generation,
            record_id: "generation-1".into(),
            media_type: "text/plain".into(),
            metadata: serde_json::json!({"decoder_id":"native.decoder.fixture"}),
            payload: b"committed decoder output".to_vec(),
            representation: vec![0.5, -0.25],
        };
        store
            .retain_jev_native_outputs(&created.id, committed.revision, &[generation])
            .unwrap();
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "store::jev_pair_sessions::tests::session_lease_child_holds_runtime_lock",
                "--nocapture",
            ])
            .env("CGF_SESSION_LEASE_CHILD_DB", &database)
            .env("CGF_SESSION_LEASE_CHILD_READY", &ready)
            .env("CGF_SESSION_LEASE_CHILD_SESSION", &created.id)
            .env(
                "CGF_SESSION_LEASE_CHILD_REVISION",
                committed.revision.to_string(),
            )
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while !ready.exists() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(ready.exists(), "child did not acquire its runtime lease");
        let running_revision = committed.revision + 1;
        assert!(store
            .claim_jev_pair_session(&created.id, committed.revision, &identity)
            .is_err());
        assert!(store
            .recover_jev_pair_session(&created.id, running_revision, true)
            .is_err());
        assert_eq!(
            store.inspect_jev_pair_session(&created.id).unwrap().status,
            "running"
        );

        child.kill().unwrap();
        child.wait().unwrap();
        store
            .recover_jev_pair_session(&created.id, running_revision, true)
            .unwrap();
        let recovered = store.inspect_jev_pair_session(&created.id).unwrap();
        assert_eq!(recovered.status, "active");
        assert_eq!(recovered.revision, running_revision + 1);
        assert_eq!(recovered.state.cycle, next.cycle);
        assert_eq!(recovered.state.praxis_latent, next.praxis_latent);
        assert_eq!(recovered.state.noesis_latent, next.noesis_latent);
        assert_eq!(recovered.state.praxis_to_noesis, next.praxis_to_noesis);
        assert_eq!(recovered.state.noesis_to_praxis, next.noesis_to_praxis);
        let outputs = store
            .list_jev_native_session_data(&created.id, committed.cycle, 8)
            .unwrap();
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].payload, b"committed decoder output".to_vec());
        assert!(store
            .finish_jev_pair_session_step(
                &JevPairSession {
                    status: "running".into(),
                    revision: running_revision,
                    ..committed
                },
                state(&identity, 2),
            )
            .is_err());

        drop(store);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn schema_thirty_nine_migrates_pair_session_storage_from_v38() {
        let root = std::env::temp_dir().join(format!("jev-pair-schema-{}", Uuid::new_v4()));
        std::fs::create_dir(&root).unwrap();
        let database = root.join("state.sqlite3");
        drop(Store::open(&database).unwrap());
        let connection = rusqlite::Connection::open(&database).unwrap();
        connection
            .execute_batch(
                "DROP TRIGGER jev_pair_sessions_update_quota;
                 DROP TRIGGER jev_pair_sessions_quota;
                 DROP INDEX jev_pair_sessions_status_updated;
                 DROP TABLE jev_pair_sessions;
                 PRAGMA user_version=38;",
            )
            .unwrap();
        drop(connection);
        let migrated = Store::open(&database).unwrap();
        let version: i64 = migrated
            .lock()
            .unwrap()
            .pragma_query_value(None, "user_version", |row| row.get(0))
            .unwrap();
        assert_eq!(version, super::super::CURRENT_SCHEMA_VERSION);
        let table: i64 = migrated
            .lock()
            .unwrap()
            .query_row(
                "SELECT count(*) FROM sqlite_schema WHERE type='table' AND name='jev_pair_sessions'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(table, 1);
        drop(migrated);
        std::fs::remove_dir_all(root).unwrap();
    }
}
