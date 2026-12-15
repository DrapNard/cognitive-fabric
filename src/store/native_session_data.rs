//! Durable, immutable source and native output records for paired Jev sessions.
use super::{jev_pair_sessions::JevPairSession, Store};
use anyhow::{ensure, Context, Result};
use rusqlite::{params, TransactionBehavior};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::time::{SystemTime, UNIX_EPOCH};

const MAX_RECORDS_PER_APPEND: usize = 129;
const MAX_METADATA_BYTES: usize = 16 * 1024;
const MAX_REPRESENTATION_WIDTH: usize = 4096;

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum NativeSessionDataKind {
    Input,
    CognitiveOutput,
    Generation,
    ToolResult,
}

impl NativeSessionDataKind {
    fn as_str(&self) -> &'static str {
        match self {
            Self::Input => "input",
            Self::CognitiveOutput => "cognitive_output",
            Self::Generation => "generation",
            Self::ToolResult => "tool_result",
        }
    }
}

/// Bytes and provenance retained with a native representation. The payload is
/// opaque; only a caller-specific decoder may interpret it.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct NativeSessionDataRecord {
    pub sequence: u16,
    pub kind: NativeSessionDataKind,
    pub record_id: String,
    pub media_type: String,
    pub metadata: Value,
    pub payload: Vec<u8>,
    #[serde(default)]
    pub representation: Vec<f32>,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct StoredNativeSessionData {
    pub session_id: String,
    pub cycle: u32,
    pub sequence: u16,
    pub kind: NativeSessionDataKind,
    pub record_id: String,
    pub media_type: String,
    pub metadata: Value,
    pub payload: Vec<u8>,
    pub representation: Vec<f32>,
    pub payload_sha256: String,
}

fn now() -> Result<f64> {
    Ok(SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs_f64())
}

fn validate_record(record: &NativeSessionDataRecord) -> Result<String> {
    ensure!(
        !record.record_id.is_empty()
            && record.record_id.len() <= 128
            && !record.record_id.chars().any(char::is_control)
            && !record.media_type.is_empty()
            && record.media_type.len() <= 128
            && !record.media_type.chars().any(char::is_control)
            && !record.payload.is_empty()
            && record.payload.len() <= crate::native_input::MAX_NATIVE_INPUT_BYTES
            && record.representation.len() <= MAX_REPRESENTATION_WIDTH
            && record
                .representation
                .iter()
                .all(|v| v.is_finite() && v.abs() <= 32.0),
        "Native session data record exceeds its schema or resource bounds"
    );
    let metadata_json = serde_json::to_string(&record.metadata)?;
    ensure!(
        metadata_json.len() <= MAX_METADATA_BYTES,
        "Native session data metadata exceeds its storage limit"
    );
    Ok(metadata_json)
}

impl Store {
    /// Keep a durable session on the first trained artifact revision used for
    /// each modality, including across server restarts.
    pub fn validate_jev_native_encoder_pins(
        &self,
        session_id: &str,
        inputs: &[crate::native_input::EncodedInput],
    ) -> Result<()> {
        crate::security::authorize("human-cli", "jev.cognitive.session.step")?;
        ensure!(
            !inputs.is_empty() && inputs.len() <= crate::native_input::MAX_NATIVE_INPUTS_PER_BATCH,
            "Native encoder pin check has an invalid input batch"
        );
        let db = self.lock()?;
        let mut statement = db.prepare(
            "SELECT metadata_json FROM jev_native_session_data WHERE session_id=?1 AND kind IN ('input','tool_result') ORDER BY id DESC LIMIT 65536",
        )?;
        let rows = statement.query_map([session_id], |row| row.get::<_, String>(0))?;
        let mut pins = std::collections::BTreeMap::<(String, usize), (String, String)>::new();
        for row in rows {
            let metadata: Value =
                serde_json::from_str(&row?).context("Stored native encoder metadata is invalid")?;
            let (Some(modality), Some(encoder), Some(revision)) = (
                metadata.get("modality").and_then(Value::as_str),
                metadata.get("encoder_id").and_then(Value::as_str),
                metadata.get("encoder_revision").and_then(Value::as_str),
            ) else {
                continue;
            };
            let width = metadata
                .get("encoder_output_width")
                .and_then(Value::as_u64)
                .and_then(|width| usize::try_from(width).ok())
                .unwrap_or(0);
            let key = (modality.to_owned(), width);
            if let Some(existing) = pins.get(&key) {
                ensure!(
                    existing == &(encoder.to_owned(), revision.to_owned()),
                    "Durable native session cannot change its pinned modality and width encoder artifact"
                );
            } else {
                pins.insert(key, (encoder.to_owned(), revision.to_owned()));
            }
        }
        for input in inputs {
            if let Some(existing) = pins.get(&(
                input.original.modality.as_str().to_owned(),
                input.representation.len(),
            )) {
                ensure!(
                    existing == &(input.encoder_id.clone(), input.encoder_revision.clone()),
                    "Durable native session cannot change its pinned modality and width encoder artifact"
                );
            }
        }
        Ok(())
    }

    /// Append records to the next uncommitted cycle before inference starts.
    /// Session revision and status fencing prevent storing input against a
    /// stale or closed session; duplicate request IDs are idempotent only when
    /// the complete stored record matches.
    pub fn retain_jev_native_inputs(
        &self,
        session_id: &str,
        expected_revision: u32,
        records: &[NativeSessionDataRecord],
    ) -> Result<u32> {
        crate::security::authorize("human-cli", "jev.cognitive.session.step")?;
        self.append_native_session_records(session_id, expected_revision, true, records)
    }

    /// Append generation/tool-result records after a native cycle has
    /// committed. These records are immutable and subject to the same global
    /// quota as source inputs.
    pub fn retain_jev_native_outputs(
        &self,
        session_id: &str,
        expected_revision: u32,
        records: &[NativeSessionDataRecord],
    ) -> Result<u32> {
        crate::security::authorize("human-cli", "jev.cognitive.session.step")?;
        self.append_native_session_records(session_id, expected_revision, false, records)
    }

    fn append_native_session_records(
        &self,
        session_id: &str,
        expected_revision: u32,
        next_cycle: bool,
        records: &[NativeSessionDataRecord],
    ) -> Result<u32> {
        ensure!(
            !records.is_empty() && records.len() <= MAX_RECORDS_PER_APPEND,
            "Native session data append is empty or too large"
        );
        ensure!(
            records.iter().all(|record| {
                if next_cycle {
                    matches!(
                        &record.kind,
                        NativeSessionDataKind::Input | NativeSessionDataKind::ToolResult
                    )
                } else {
                    matches!(
                        &record.kind,
                        NativeSessionDataKind::CognitiveOutput
                            | NativeSessionDataKind::Generation
                            | NativeSessionDataKind::ToolResult
                    )
                }
            }),
            "Native session data kind does not match the append phase"
        );
        let mut ids = std::collections::BTreeSet::new();
        let serialized = records
            .iter()
            .map(|record| {
                ensure!(
                    ids.insert((record.kind.as_str(), record.record_id.as_str())),
                    "Duplicate native session record ID"
                );
                let metadata = validate_record(record)?;
                let mut representation = Vec::with_capacity(record.representation.len() * 4);
                for value in &record.representation {
                    representation.extend_from_slice(&value.to_le_bytes());
                }
                let digest = hex::encode(Sha256::digest(&record.payload));
                Ok((record, metadata, representation, digest))
            })
            .collect::<Result<Vec<_>>>()?;

        let mut db = self.lock()?;
        let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let session = session_row(&tx, session_id)?;
        ensure!(
            session.revision == expected_revision && session.status == "active",
            "Native session record references a stale or inactive session"
        );
        let cycle = if next_cycle {
            session
                .cycle
                .checked_add(1)
                .context("Native session cycle overflow")?
        } else {
            session.cycle
        };
        ensure!(
            (1..=4096).contains(&cycle),
            "Native session cycle is outside its storage bounds"
        );
        for (record, metadata, representation, digest) in serialized {
            let correlation_id = record.metadata.get("tool_call_id").and_then(Value::as_str);
            ensure!(
                correlation_id.is_none_or(|value| {
                    !value.is_empty() && value.len() <= 128 && !value.chars().any(char::is_control)
                }),
                "Native session tool-call correlation is invalid"
            );
            let result = tx.execute(
                "INSERT INTO jev_native_session_data(session_id,cycle,sequence,kind,record_id,correlation_id,media_type,metadata_json,payload,representation,payload_sha256,created) VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12)",
                params![session_id, cycle, record.sequence, record.kind.as_str(), record.record_id, correlation_id, record.media_type, metadata, record.payload, representation, digest, now()?],
            );
            if let Err(error) = result {
                if error.sqlite_error_code() == Some(rusqlite::ErrorCode::ConstraintViolation) {
                    let existing = tx.query_row(
                        "SELECT media_type,metadata_json,payload,representation,payload_sha256 FROM jev_native_session_data WHERE session_id=?1 AND cycle=?2 AND kind=?3 AND record_id=?4",
                        params![session_id, cycle, record.kind.as_str(), record.record_id],
                        |row| Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?, row.get::<_, Vec<u8>>(2)?, row.get::<_, Vec<u8>>(3)?, row.get::<_, String>(4)?)),
                    );
                    if let Ok((
                        media_type,
                        saved_metadata,
                        payload,
                        saved_representation,
                        saved_digest,
                    )) = existing
                    {
                        ensure!(
                            media_type == record.media_type
                                && saved_metadata == metadata
                                && payload == record.payload
                                && saved_representation == representation
                                && saved_digest == digest,
                            "Native session record ID was reused with different content"
                        );
                        continue;
                    }
                }
                return Err(error.into());
            }
        }
        tx.commit()?;
        Ok(cycle)
    }

    pub fn list_jev_native_session_data(
        &self,
        session_id: &str,
        from_cycle: u32,
        limit: usize,
    ) -> Result<Vec<StoredNativeSessionData>> {
        crate::security::authorize("human-cli", "jev.cognitive.session.inspect")?;
        ensure!(
            limit > 0 && limit <= 1024,
            "Native session data page size is outside its bounds"
        );
        let db = self.lock()?;
        let mut statement = db.prepare(
            "SELECT cycle,sequence,kind,record_id,media_type,metadata_json,payload,representation,payload_sha256 FROM jev_native_session_data WHERE session_id=?1 AND cycle>=?2 ORDER BY cycle,id LIMIT ?3",
        )?;
        let rows = statement.query_map(params![session_id, from_cycle, limit], |row| {
            let representation_bytes: Vec<u8> = row.get(7)?;
            let representation = representation_bytes
                .chunks_exact(4)
                .map(|chunk| f32::from_le_bytes(chunk.try_into().expect("chunk size is fixed")))
                .collect();
            let kind: String = row.get(2)?;
            let kind = match kind.as_str() {
                "input" => NativeSessionDataKind::Input,
                "cognitive_output" => NativeSessionDataKind::CognitiveOutput,
                "generation" => NativeSessionDataKind::Generation,
                "tool_result" => NativeSessionDataKind::ToolResult,
                _ => return Err(rusqlite::Error::InvalidQuery),
            };
            Ok(StoredNativeSessionData {
                session_id: session_id.to_string(),
                cycle: row.get(0)?,
                sequence: row.get(1)?,
                kind,
                record_id: row.get(3)?,
                media_type: row.get(4)?,
                metadata: serde_json::from_str(&row.get::<_, String>(5)?)
                    .map_err(|_| rusqlite::Error::InvalidQuery)?,
                payload: row.get(6)?,
                representation,
                payload_sha256: row.get(8)?,
            })
        })?;
        let records = rows
            .collect::<rusqlite::Result<Vec<_>>>()
            .context("Stored native session data is invalid")?;
        for record in &records {
            ensure!(
                record.payload_sha256 == hex::encode(Sha256::digest(&record.payload))
                    && record
                        .representation
                        .iter()
                        .all(|value| value.is_finite() && value.abs() <= 32.0),
                "Stored native session record failed its integrity checks"
            );
        }
        Ok(records)
    }

    /// Resolve an OpenAI tool result to the durable native session that
    /// emitted its correlated call. Tool call IDs are opaque and globally
    /// checked for ambiguity; the caller must still validate the full history.
    pub fn find_jev_native_session_for_tool_call(&self, tool_call_id: &str) -> Result<String> {
        crate::security::authorize("human-cli", "jev.cognitive.session.inspect")?;
        ensure!(
            !tool_call_id.is_empty()
                && tool_call_id.len() <= 128
                && !tool_call_id.chars().any(char::is_control),
            "Invalid native tool-call identity"
        );
        let db = self.lock()?;
        let session_id: String = db
            .query_row(
                "SELECT session_id FROM jev_native_session_data WHERE kind='generation' AND correlation_id=?1",
                [tool_call_id],
                |row| row.get(0),
            )
            .context("Native tool result has no originating session")?;
        let status: Option<String> = db
            .query_row(
                "SELECT status FROM jev_pair_sessions WHERE id=?1",
                [&session_id],
                |row| row.get(0),
            )
            .ok();
        ensure!(
            status.as_deref() == Some("active"),
            "Native originating session is not active"
        );
        Ok(session_id)
    }
}

fn session_row(tx: &rusqlite::Transaction<'_>, session_id: &str) -> Result<JevPairSession> {
    let row: (String, String, u32, u32, u32, String) = tx
        .query_row(
            "SELECT identity_json,state_json,cycle,revision,steps,status FROM jev_pair_sessions WHERE id=?1",
            [session_id],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?, row.get(4)?, row.get(5)?)),
        )
        .map_err(|error| {
            if error == rusqlite::Error::QueryReturnedNoRows {
                anyhow::anyhow!("Jev pair session does not exist")
            } else {
                error.into()
            }
        })?;
    let identity = serde_json::from_str(&row.0).context("Stored Jev pair identity is invalid")?;
    let state = serde_json::from_str(&row.1).context("Stored Jev pair state is invalid")?;
    super::jev_pair_sessions::validate_pair_state(&identity, &state)?;
    Ok(JevPairSession {
        id: session_id.to_string(),
        identity,
        state,
        cycle: row.2,
        revision: row.3,
        steps: row.4,
        status: row.5,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::jev_pair_sessions::{JevPairIdentity, JevRolePin};

    fn identity() -> JevPairIdentity {
        JevPairIdentity {
            praxis: JevRolePin {
                model_id: "praxis.native-data-test".into(),
                artifact_sha256: format!("{}:{}", "a".repeat(64), "b".repeat(64)),
                checkpoint_sha256: "b".repeat(64),
                native_candidate: None,
                native_selection: None,
            },
            noesis: JevRolePin {
                model_id: "noesis.native-data-test".into(),
                artifact_sha256: format!("{}:{}", "c".repeat(64), "d".repeat(64)),
                checkpoint_sha256: "d".repeat(64),
                native_candidate: None,
                native_selection: None,
            },
        }
    }

    fn state(
        identity: &JevPairIdentity,
        cycle: u64,
    ) -> cogfabric_jev_model::PersistentCognitiveState {
        cogfabric_jev_model::PersistentCognitiveState {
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
    fn native_session_sources_and_outputs_are_durable_immutable_and_revision_bound() {
        let store = Store::in_memory().unwrap();
        let identity = identity();
        let created = store
            .create_jev_pair_session(identity.clone(), state(&identity, 0))
            .unwrap();
        let source = NativeSessionDataRecord {
            sequence: 0,
            kind: NativeSessionDataKind::Input,
            record_id: "source-1".into(),
            media_type: "text/x-rust".into(),
            metadata: serde_json::json!({
                "source":"opencode",
                "tool_call_id":"call-1",
                "modality":"source_code",
                "encoder_id":"encoder-v1",
                "encoder_revision":"digest-v1",
                "encoder_output_width":2
            }),
            payload: b"fn main() {}".to_vec(),
            representation: vec![0.25, -0.5],
        };
        assert_eq!(
            store
                .retain_jev_native_inputs(&created.id, 0, &[source])
                .unwrap(),
            1
        );
        let native_input = crate::native_input::NativeInput::new(
            "source-2".into(),
            crate::native_input::Modality::SourceCode,
            crate::native_input::Target::Praxis,
            crate::native_input::Provenance {
                source: "opencode".into(),
                source_id: None,
                tool_call_id: None,
                media_type: None,
            },
            b"fn main() {}".to_vec(),
        )
        .unwrap();
        let encoded = |encoder_id: &str| crate::native_input::EncodedInput {
            original: native_input.clone(),
            encoder_id: encoder_id.into(),
            encoder_revision: "digest-v1".into(),
            encoder_generation: 1,
            encoder_has_learned_parameters: true,
            execution_device: crate::native_input::ExecutionDevice::Cpu,
            representation: vec![0.1, 0.2],
            cache_hit: false,
        };
        assert!(store
            .validate_jev_native_encoder_pins(&created.id, &[encoded("encoder-v1")])
            .is_ok());
        assert!(store
            .validate_jev_native_encoder_pins(&created.id, &[encoded("encoder-v2")])
            .is_err());
        assert!(store
            .retain_jev_native_inputs(
                &created.id,
                1,
                &[NativeSessionDataRecord {
                    sequence: 0,
                    kind: NativeSessionDataKind::Input,
                    record_id: "stale".into(),
                    media_type: "application/octet-stream".into(),
                    metadata: serde_json::json!({}),
                    payload: vec![1],
                    representation: vec![],
                }]
            )
            .is_err());
        let claim = store
            .claim_jev_pair_session(&created.id, 0, &identity)
            .unwrap();
        let completed = store
            .finish_jev_pair_session_step(&claim, state(&identity, 1))
            .unwrap();
        let output = NativeSessionDataRecord {
            sequence: 1,
            kind: NativeSessionDataKind::Generation,
            record_id: "generation-1".into(),
            media_type: "text/plain".into(),
            metadata: serde_json::json!({"decoder_id":"native.decoder.fixture","tool_call_id":"call_1"}),
            payload: b"Ready.".to_vec(),
            representation: vec![],
        };
        assert_eq!(
            store
                .retain_jev_native_outputs(&created.id, completed.revision, &[output])
                .unwrap(),
            1
        );
        let records = store
            .list_jev_native_session_data(&created.id, 1, 16)
            .unwrap();
        assert_eq!(records.len(), 2);
        assert_eq!(records[0].payload, b"fn main() {}".to_vec());
        assert_eq!(records[0].metadata["tool_call_id"], "call-1");
        assert_eq!(records[0].representation, vec![0.25, -0.5]);
        assert_eq!(records[1].payload, b"Ready.".to_vec());
        assert_eq!(
            store
                .find_jev_native_session_for_tool_call("call_1")
                .unwrap(),
            created.id
        );
        let session_id = created.id;
        let db = store.lock().unwrap();
        assert!(db
            .execute(
                "UPDATE jev_native_session_data SET payload=?1 WHERE session_id=?2",
                params![b"tampered".as_slice(), session_id],
            )
            .is_err());
    }
}
