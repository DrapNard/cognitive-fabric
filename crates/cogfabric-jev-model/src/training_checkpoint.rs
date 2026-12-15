//! Bounded, hash-checked envelopes for resumable Noesis optimizer checkpoints.
//!
//! The payload contains Burn model and optimizer records. It is not a model
//! artifact and cannot be loaded by inference APIs.

use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

const MAGIC: &[u8; 8] = b"CGFJNS01";
pub const CHECKPOINT_FORMAT_VERSION: u16 = 1;
pub const MAX_CHECKPOINT_HEADER_BYTES: usize = 16 * 1024;
pub const MAX_CHECKPOINT_STATE_BYTES: usize = 64 * 1024 * 1024;

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct NoesisTrainingCheckpointMetadata {
    pub format_version: u16,
    pub trainer_id: String,
    pub trainer_revision: String,
    pub architecture_id: String,
    pub architecture_revision: String,
    pub role: String,
    pub seed: u64,
    pub max_epochs: u32,
    pub train_instances: u32,
    pub learning_rate_bits: u64,
    pub dataset_sha256: String,
    pub train_split_sha256: String,
    pub validation_split_sha256: String,
    pub test_split_sha256: String,
    pub teacher_model_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pair_run_sha256: Option<String>,
    pub completed_updates: u32,
    pub planned_updates: u32,
    pub model_state_sha256: String,
    pub optimizer_state_sha256: String,
}

impl NoesisTrainingCheckpointMetadata {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.format_version == CHECKPOINT_FORMAT_VERSION,
            "Unsupported Noesis training checkpoint format"
        );
        for value in [
            self.trainer_id.as_str(),
            self.trainer_revision.as_str(),
            self.architecture_id.as_str(),
            self.architecture_revision.as_str(),
        ] {
            ensure!(
                !value.is_empty()
                    && value.len() <= 96
                    && value
                        .bytes()
                        .all(|byte| { byte.is_ascii_alphanumeric() || b"._-+/".contains(&byte) }),
                "Invalid Noesis training checkpoint identity"
            );
        }
        ensure!(
            matches!(
                self.role.as_str(),
                "solver"
                    | "critic"
                    | "explorer"
                    | "planner"
                    | "reflector"
                    | "verifier"
                    | "solver_critic_pair"
            ),
            "Invalid Noesis training checkpoint role"
        );
        ensure!(
            self.max_epochs > 0 && self.max_epochs <= 1000 && self.train_instances >= 8,
            "Noesis training checkpoint budget is invalid"
        );
        let rate = f64::from_bits(self.learning_rate_bits);
        ensure!(
            rate.is_finite() && rate > 0.0 && rate <= 0.02,
            "Noesis training checkpoint learning rate is invalid"
        );
        let planned = self
            .max_epochs
            .checked_mul(self.train_instances)
            .ok_or_else(|| anyhow::anyhow!("Noesis training checkpoint update count overflow"))?;
        ensure!(
            self.planned_updates == planned
                && self.completed_updates > 0
                && self.completed_updates <= planned,
            "Noesis training checkpoint update count is invalid"
        );
        for hash in [
            &self.dataset_sha256,
            &self.train_split_sha256,
            &self.validation_split_sha256,
            &self.test_split_sha256,
            &self.model_state_sha256,
            &self.optimizer_state_sha256,
        ] {
            ensure!(
                is_sha256(hash),
                "Noesis training checkpoint hash is invalid"
            );
        }
        if let Some(pair_run_sha256) = &self.pair_run_sha256 {
            ensure!(
                is_sha256(pair_run_sha256),
                "Invalid Noesis pair run identity"
            );
            ensure!(
                self.role == "solver_critic_pair",
                "Pair run identity is only valid for paired training"
            );
        }
        ensure!(
            self.train_split_sha256 != self.validation_split_sha256
                && self.train_split_sha256 != self.test_split_sha256
                && self.validation_split_sha256 != self.test_split_sha256,
            "Noesis training checkpoint splits must be distinct"
        );
        if let Some(hash) = &self.teacher_model_sha256 {
            ensure!(
                is_sha256(hash),
                "Noesis training checkpoint teacher hash is invalid"
            );
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DecodedNoesisTrainingCheckpoint {
    pub metadata: NoesisTrainingCheckpointMetadata,
    pub model_state: Vec<u8>,
    pub optimizer_state: Vec<u8>,
}

pub fn encode_noesis_training_checkpoint(
    metadata: &NoesisTrainingCheckpointMetadata,
    model_state: &[u8],
    optimizer_state: &[u8],
) -> Result<Vec<u8>> {
    metadata.validate()?;
    ensure!(
        !model_state.is_empty()
            && !optimizer_state.is_empty()
            && model_state.len() <= MAX_CHECKPOINT_STATE_BYTES
            && optimizer_state.len() <= MAX_CHECKPOINT_STATE_BYTES
            && model_state.len().saturating_add(optimizer_state.len())
                <= MAX_CHECKPOINT_STATE_BYTES,
        "Noesis training checkpoint state exceeds its byte bound"
    );
    ensure!(
        sha256(model_state) == metadata.model_state_sha256
            && sha256(optimizer_state) == metadata.optimizer_state_sha256,
        "Noesis training checkpoint state hashes do not match metadata"
    );
    let header = serde_json::to_vec(metadata)?;
    ensure!(
        header.len() <= MAX_CHECKPOINT_HEADER_BYTES,
        "Noesis training checkpoint header exceeds its byte bound"
    );
    let total = MAGIC.len() + 4 + header.len() + 8 + model_state.len() + 8 + optimizer_state.len();
    ensure!(
        total <= MAX_CHECKPOINT_STATE_BYTES,
        "Noesis training checkpoint exceeds its total byte bound"
    );
    let mut bytes = Vec::with_capacity(total);
    bytes.extend_from_slice(MAGIC);
    bytes.extend_from_slice(&(header.len() as u32).to_le_bytes());
    bytes.extend_from_slice(&header);
    bytes.extend_from_slice(&(model_state.len() as u64).to_le_bytes());
    bytes.extend_from_slice(model_state);
    bytes.extend_from_slice(&(optimizer_state.len() as u64).to_le_bytes());
    bytes.extend_from_slice(optimizer_state);
    Ok(bytes)
}

pub fn decode_noesis_training_checkpoint(bytes: &[u8]) -> Result<DecodedNoesisTrainingCheckpoint> {
    ensure!(
        bytes.len() <= MAX_CHECKPOINT_STATE_BYTES && bytes.starts_with(MAGIC),
        "Invalid Noesis training checkpoint framing"
    );
    let mut offset = MAGIC.len();
    let header_len = read_u32(bytes, &mut offset)? as usize;
    ensure!(
        header_len > 0 && header_len <= MAX_CHECKPOINT_HEADER_BYTES,
        "Noesis training checkpoint header length is invalid"
    );
    let header_end = offset
        .checked_add(header_len)
        .filter(|end| *end <= bytes.len())
        .ok_or_else(|| anyhow::anyhow!("Noesis training checkpoint header is truncated"))?;
    let header = &bytes[offset..header_end];
    let metadata: NoesisTrainingCheckpointMetadata = serde_json::from_slice(header)?;
    ensure!(
        serde_json::to_vec(&metadata)? == header,
        "Noesis training checkpoint metadata is not canonical"
    );
    metadata.validate()?;
    offset = header_end;
    let model_len = read_u64(bytes, &mut offset)? as usize;
    ensure!(
        model_len > 0 && model_len <= MAX_CHECKPOINT_STATE_BYTES,
        "Noesis training model-state length is invalid"
    );
    let model_end = offset
        .checked_add(model_len)
        .filter(|end| *end <= bytes.len())
        .ok_or_else(|| anyhow::anyhow!("Noesis training model state is truncated"))?;
    let model_state = bytes[offset..model_end].to_vec();
    offset = model_end;
    let optimizer_len = read_u64(bytes, &mut offset)? as usize;
    ensure!(
        optimizer_len > 0 && optimizer_len <= MAX_CHECKPOINT_STATE_BYTES,
        "Noesis training optimizer-state length is invalid"
    );
    let optimizer_end = offset
        .checked_add(optimizer_len)
        .filter(|end| *end == bytes.len())
        .ok_or_else(|| {
            anyhow::anyhow!("Noesis training optimizer state is truncated or trailing bytes exist")
        })?;
    let optimizer_state = bytes[offset..optimizer_end].to_vec();
    ensure!(
        sha256(&model_state) == metadata.model_state_sha256
            && sha256(&optimizer_state) == metadata.optimizer_state_sha256,
        "Noesis training checkpoint state hash mismatch"
    );
    Ok(DecodedNoesisTrainingCheckpoint {
        metadata,
        model_state,
        optimizer_state,
    })
}

fn read_u32(bytes: &[u8], offset: &mut usize) -> Result<u32> {
    let end = offset
        .checked_add(4)
        .filter(|end| *end <= bytes.len())
        .ok_or_else(|| anyhow::anyhow!("Noesis training checkpoint is truncated"))?;
    let value = u32::from_le_bytes(bytes[*offset..end].try_into()?);
    *offset = end;
    Ok(value)
}

fn read_u64(bytes: &[u8], offset: &mut usize) -> Result<u64> {
    let end = offset
        .checked_add(8)
        .filter(|end| *end <= bytes.len())
        .ok_or_else(|| anyhow::anyhow!("Noesis training checkpoint is truncated"))?;
    let value = u64::from_le_bytes(bytes[*offset..end].try_into()?);
    *offset = end;
    Ok(value)
}

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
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

    fn metadata(model: &[u8], optimizer: &[u8]) -> NoesisTrainingCheckpointMetadata {
        NoesisTrainingCheckpointMetadata {
            format_version: CHECKPOINT_FORMAT_VERSION,
            trainer_id: "jev_lab.noesis_roles".into(),
            trainer_revision: "0.1.4".into(),
            architecture_id: "jev.arche.modular_noesis/v2".into(),
            architecture_revision: "2".into(),
            role: "critic".into(),
            seed: 7,
            max_epochs: 2,
            train_instances: 8,
            learning_rate_bits: 0.001f64.to_bits(),
            dataset_sha256: "a".repeat(64),
            train_split_sha256: "b".repeat(64),
            validation_split_sha256: "c".repeat(64),
            test_split_sha256: "d".repeat(64),
            teacher_model_sha256: Some("e".repeat(64)),
            pair_run_sha256: None,
            completed_updates: 3,
            planned_updates: 16,
            model_state_sha256: sha256(model),
            optimizer_state_sha256: sha256(optimizer),
        }
    }

    #[test]
    fn checkpoint_roundtrips_bounded_metadata_model_and_optimizer_records() {
        let model = b"burn-model-record";
        let optimizer = b"burn-optimizer-record";
        let expected = metadata(model, optimizer);
        let encoded = encode_noesis_training_checkpoint(&expected, model, optimizer).unwrap();
        let decoded = decode_noesis_training_checkpoint(&encoded).unwrap();
        assert_eq!(decoded.metadata, expected);
        assert_eq!(decoded.model_state, model);
        assert_eq!(decoded.optimizer_state, optimizer);
    }

    #[test]
    fn checkpoint_accepts_the_native_verifier_role() {
        let model = b"verifier model state";
        let optimizer = b"verifier optimizer state";
        let mut metadata = metadata(model, optimizer);
        metadata.trainer_id = "jev_lab.noesis_graph_verifier".into();
        metadata.trainer_revision = "0.1.0".into();
        metadata.role = "verifier".into();
        metadata.teacher_model_sha256 = None;
        let bytes = encode_noesis_training_checkpoint(&metadata, model, optimizer).unwrap();
        let decoded = decode_noesis_training_checkpoint(&bytes).unwrap();
        assert_eq!(decoded.metadata.role, "verifier");
        assert_eq!(decoded.model_state, model);
        assert_eq!(decoded.optimizer_state, optimizer);
    }

    #[test]
    fn format_one_single_role_checkpoint_without_pair_field_still_decodes() {
        let expected = metadata(b"model", b"optimizer");
        let mut legacy = serde_json::to_value(expected).unwrap();
        legacy.as_object_mut().unwrap().remove("pair_run_sha256");
        let decoded: NoesisTrainingCheckpointMetadata = serde_json::from_value(legacy).unwrap();
        assert_eq!(decoded.role, "critic");
        assert_eq!(decoded.pair_run_sha256, None);
        decoded.validate().unwrap();
    }

    #[test]
    fn checkpoint_rejects_tampered_records_truncation_and_trailing_data() {
        let model = b"model";
        let optimizer = b"optimizer";
        let encoded =
            encode_noesis_training_checkpoint(&metadata(model, optimizer), model, optimizer)
                .unwrap();
        let mut tampered = encoded.clone();
        let last = tampered.len() - 1;
        tampered[last] ^= 0x80;
        assert!(decode_noesis_training_checkpoint(&tampered).is_err());
        assert!(decode_noesis_training_checkpoint(&encoded[..encoded.len() - 1]).is_err());
        let mut trailing = encoded;
        trailing.push(0);
        assert!(decode_noesis_training_checkpoint(&trailing).is_err());
    }

    #[test]
    fn checkpoint_rejects_wrong_budget_and_unknown_metadata() {
        let model = b"model";
        let optimizer = b"optimizer";
        let mut invalid = metadata(model, optimizer);
        invalid.completed_updates = invalid.planned_updates + 1;
        assert!(encode_noesis_training_checkpoint(&invalid, model, optimizer).is_err());

        let valid = serde_json::to_value(metadata(model, optimizer)).unwrap();
        let mut unknown = valid;
        unknown["new_field"] = serde_json::json!(true);
        let header = serde_json::to_vec(&unknown).unwrap();
        let mut bytes = Vec::new();
        bytes.extend_from_slice(MAGIC);
        bytes.extend_from_slice(&(header.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&header);
        bytes.extend_from_slice(&(model.len() as u64).to_le_bytes());
        bytes.extend_from_slice(model);
        bytes.extend_from_slice(&(optimizer.len() as u64).to_le_bytes());
        bytes.extend_from_slice(optimizer);
        assert!(decode_noesis_training_checkpoint(&bytes).is_err());
    }
}
