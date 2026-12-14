//! Bounded, job-bound Praxis optimizer checkpoints.
//!
//! These records resume the isolated trainer; they are not loadable as
//! inference artifacts and cannot activate a model.

use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

const MAGIC: &[u8; 8] = b"CGFJPS01";
pub const CHECKPOINT_FORMAT_VERSION: u16 = 1;
pub const MAX_CHECKPOINT_HEADER_BYTES: usize = 16 * 1024;
pub const MAX_CHECKPOINT_STATE_BYTES: usize = 64_000_000;

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PraxisTrainingCheckpointMetadata {
    pub format_version: u16,
    pub job_id: String,
    pub job_spec_sha256: String,
    pub runner_sha256: String,
    pub trainer_id: String,
    pub trainer_revision: String,
    pub architecture_id: String,
    pub architecture_revision: String,
    pub seed: u64,
    pub episodes: u32,
    pub epochs: u32,
    pub learning_rate_bits: u64,
    pub dataset_sha256: String,
    pub train_split_sha256: String,
    pub validation_split_sha256: String,
    pub test_split_sha256: String,
    pub completed_updates: u32,
    pub completed_epoch: u32,
    pub next_episode: u32,
    pub planned_updates: u32,
    pub model_state_sha256: String,
    pub optimizer_state_sha256: String,
}

impl PraxisTrainingCheckpointMetadata {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.format_version == CHECKPOINT_FORMAT_VERSION,
            "Unsupported Praxis training checkpoint format"
        );
        ensure!(
            is_uuid(&self.job_id),
            "Invalid Praxis training checkpoint job ID"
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
                        .all(|byte| byte.is_ascii_alphanumeric() || b"._-+/".contains(&byte)),
                "Invalid Praxis training checkpoint identity"
            );
        }
        ensure!(
            matches!(
                self.trainer_id.as_str(),
                "jev_lab.praxis_orchestration"
                    | "jev_lab.praxis_maze_dispatch"
                    | "jev_lab.praxis_graph_path_dispatch"
            ) && self.architecture_id == "jev_shared_recurrent_graph_v2"
                && self.architecture_revision == "2",
            "Unsupported Praxis training checkpoint trainer or architecture"
        );
        ensure!(
            (8..=10_000).contains(&self.episodes)
                && (1..=100).contains(&self.epochs)
                && self.epochs.saturating_mul(self.episodes) <= 20_000,
            "Praxis checkpoint training budget is invalid"
        );
        let rate = f64::from_bits(self.learning_rate_bits);
        ensure!(
            rate.is_finite() && (0.00001..=0.05).contains(&rate),
            "Praxis checkpoint learning rate is invalid"
        );
        let planned = self
            .epochs
            .checked_mul(self.episodes)
            .ok_or_else(|| anyhow::anyhow!("Praxis checkpoint update count overflow"))?;
        ensure!(
            self.planned_updates == planned
                && self.completed_updates > 0
                && self.completed_updates <= planned
                && self.completed_epoch <= self.epochs,
            "Praxis checkpoint update cursor is invalid"
        );
        let cursor = self
            .completed_epoch
            .checked_mul(self.episodes)
            .and_then(|value| value.checked_add(self.next_episode))
            .ok_or_else(|| anyhow::anyhow!("Praxis checkpoint cursor overflow"))?;
        ensure!(
            self.completed_updates == cursor
                && if self.completed_epoch == self.epochs {
                    self.next_episode == 0
                } else {
                    self.next_episode < self.episodes
                },
            "Praxis checkpoint cursor does not match completed updates"
        );
        for hash in [
            &self.job_spec_sha256,
            &self.runner_sha256,
            &self.dataset_sha256,
            &self.train_split_sha256,
            &self.validation_split_sha256,
            &self.test_split_sha256,
            &self.model_state_sha256,
            &self.optimizer_state_sha256,
        ] {
            ensure!(is_sha256(hash), "Praxis checkpoint hash is invalid");
        }
        ensure!(
            self.train_split_sha256 != self.validation_split_sha256
                && self.train_split_sha256 != self.test_split_sha256
                && self.validation_split_sha256 != self.test_split_sha256,
            "Praxis checkpoint data splits must be distinct"
        );
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DecodedPraxisTrainingCheckpoint {
    pub metadata: PraxisTrainingCheckpointMetadata,
    pub model_state: Vec<u8>,
    pub optimizer_state: Vec<u8>,
}

pub fn encode_praxis_training_checkpoint(
    metadata: &PraxisTrainingCheckpointMetadata,
    model_state: &[u8],
    optimizer_state: &[u8],
) -> Result<Vec<u8>> {
    metadata.validate()?;
    ensure!(
        !model_state.is_empty()
            && !optimizer_state.is_empty()
            && model_state.len().saturating_add(optimizer_state.len())
                <= MAX_CHECKPOINT_STATE_BYTES,
        "Praxis checkpoint state exceeds its byte bound"
    );
    ensure!(
        sha256(model_state) == metadata.model_state_sha256
            && sha256(optimizer_state) == metadata.optimizer_state_sha256,
        "Praxis checkpoint state hashes do not match metadata"
    );
    let header = serde_json::to_vec(metadata)?;
    ensure!(
        header.len() <= MAX_CHECKPOINT_HEADER_BYTES,
        "Praxis checkpoint header exceeds its byte bound"
    );
    let total = MAGIC.len() + 4 + header.len() + 8 + model_state.len() + 8 + optimizer_state.len();
    ensure!(
        total <= MAX_CHECKPOINT_STATE_BYTES,
        "Praxis checkpoint exceeds its total byte bound"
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

pub fn decode_praxis_training_checkpoint(bytes: &[u8]) -> Result<DecodedPraxisTrainingCheckpoint> {
    ensure!(
        bytes.len() <= MAX_CHECKPOINT_STATE_BYTES && bytes.starts_with(MAGIC),
        "Invalid Praxis training checkpoint framing"
    );
    let mut offset = MAGIC.len();
    let header_len = read_u32(bytes, &mut offset)? as usize;
    ensure!(
        header_len > 0 && header_len <= MAX_CHECKPOINT_HEADER_BYTES,
        "Praxis checkpoint header length is invalid"
    );
    let header_end = offset
        .checked_add(header_len)
        .filter(|end| *end <= bytes.len())
        .ok_or_else(|| anyhow::anyhow!("Praxis checkpoint header is truncated"))?;
    let header = &bytes[offset..header_end];
    let metadata: PraxisTrainingCheckpointMetadata = serde_json::from_slice(header)?;
    ensure!(
        serde_json::to_vec(&metadata)? == header,
        "Praxis checkpoint metadata is not canonical"
    );
    metadata.validate()?;
    offset = header_end;
    let model_len = read_u64(bytes, &mut offset)? as usize;
    ensure!(
        model_len > 0 && model_len <= MAX_CHECKPOINT_STATE_BYTES,
        "Praxis model-state length is invalid"
    );
    let model_end = offset
        .checked_add(model_len)
        .filter(|end| *end <= bytes.len())
        .ok_or_else(|| anyhow::anyhow!("Praxis model state is truncated"))?;
    let model_state = bytes[offset..model_end].to_vec();
    offset = model_end;
    let optimizer_len = read_u64(bytes, &mut offset)? as usize;
    ensure!(
        optimizer_len > 0 && optimizer_len <= MAX_CHECKPOINT_STATE_BYTES,
        "Praxis optimizer-state length is invalid"
    );
    let optimizer_end = offset
        .checked_add(optimizer_len)
        .filter(|end| *end == bytes.len())
        .ok_or_else(|| {
            anyhow::anyhow!("Praxis optimizer state is truncated or trailing bytes exist")
        })?;
    let optimizer_state = bytes[offset..optimizer_end].to_vec();
    ensure!(
        sha256(&model_state) == metadata.model_state_sha256
            && sha256(&optimizer_state) == metadata.optimizer_state_sha256,
        "Praxis checkpoint state hash mismatch"
    );
    Ok(DecodedPraxisTrainingCheckpoint {
        metadata,
        model_state,
        optimizer_state,
    })
}

fn is_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn is_uuid(value: &str) -> bool {
    value.len() == 36
        && value.bytes().enumerate().all(|(index, byte)| {
            if matches!(index, 8 | 13 | 18 | 23) {
                byte == b'-'
            } else {
                byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)
            }
        })
}

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn read_u32(bytes: &[u8], offset: &mut usize) -> Result<u32> {
    let end = offset
        .checked_add(4)
        .filter(|end| *end <= bytes.len())
        .ok_or_else(|| anyhow::anyhow!("Praxis checkpoint is truncated"))?;
    let value = u32::from_le_bytes(bytes[*offset..end].try_into()?);
    *offset = end;
    Ok(value)
}

fn read_u64(bytes: &[u8], offset: &mut usize) -> Result<u64> {
    let end = offset
        .checked_add(8)
        .filter(|end| *end <= bytes.len())
        .ok_or_else(|| anyhow::anyhow!("Praxis checkpoint is truncated"))?;
    let value = u64::from_le_bytes(bytes[*offset..end].try_into()?);
    *offset = end;
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn metadata(model: &[u8], optimizer: &[u8]) -> PraxisTrainingCheckpointMetadata {
        PraxisTrainingCheckpointMetadata {
            format_version: CHECKPOINT_FORMAT_VERSION,
            job_id: "00000000-0000-4000-8000-000000000001".into(),
            job_spec_sha256: "a".repeat(64),
            runner_sha256: "b".repeat(64),
            trainer_id: "jev_lab.praxis_orchestration".into(),
            trainer_revision: "0.1.4".into(),
            architecture_id: "jev_shared_recurrent_graph_v2".into(),
            architecture_revision: "2".into(),
            seed: 7,
            episodes: 16,
            epochs: 2,
            learning_rate_bits: 0.001_f64.to_bits(),
            dataset_sha256: "c".repeat(64),
            train_split_sha256: "d".repeat(64),
            validation_split_sha256: "e".repeat(64),
            test_split_sha256: "f".repeat(64),
            completed_updates: 17,
            completed_epoch: 1,
            next_episode: 1,
            planned_updates: 32,
            model_state_sha256: sha256(model),
            optimizer_state_sha256: sha256(optimizer),
        }
    }

    #[test]
    fn praxis_checkpoint_roundtrips_job_bound_model_and_optimizer_records() {
        let model = b"burn-model-record";
        let optimizer = b"burn-adam-record";
        let expected = metadata(model, optimizer);
        let bytes = encode_praxis_training_checkpoint(&expected, model, optimizer).unwrap();
        let actual = decode_praxis_training_checkpoint(&bytes).unwrap();
        assert_eq!(actual.metadata, expected);
        assert_eq!(actual.model_state, model);
        assert_eq!(actual.optimizer_state, optimizer);
    }

    #[test]
    fn praxis_checkpoint_rejects_bad_hashes_cursors_and_trailing_bytes() {
        let model = b"burn-model-record";
        let optimizer = b"burn-adam-record";
        let mut invalid = metadata(model, optimizer);
        invalid.next_episode += 1;
        assert!(encode_praxis_training_checkpoint(&invalid, model, optimizer).is_err());
        let bytes =
            encode_praxis_training_checkpoint(&metadata(model, optimizer), model, optimizer)
                .unwrap();
        let mut tampered = bytes.clone();
        *tampered.last_mut().unwrap() ^= 1;
        assert!(decode_praxis_training_checkpoint(&tampered).is_err());
        let mut trailing = bytes;
        trailing.push(0);
        assert!(decode_praxis_training_checkpoint(&trailing).is_err());
    }

    #[test]
    fn praxis_checkpoint_accepts_the_task_dispatch_profile_without_weakening_pins() {
        let model = b"dispatch-model-record";
        let optimizer = b"dispatch-adam-record";
        let mut metadata = metadata(model, optimizer);
        metadata.trainer_id = "jev_lab.praxis_maze_dispatch".into();
        metadata.trainer_revision = "0.1.0".into();
        metadata.episodes = 8;
        metadata.completed_updates = 9;
        metadata.completed_epoch = 1;
        metadata.next_episode = 1;
        metadata.planned_updates = 16;
        let bytes = encode_praxis_training_checkpoint(&metadata, model, optimizer).unwrap();
        assert_eq!(
            decode_praxis_training_checkpoint(&bytes).unwrap().metadata,
            metadata
        );

        metadata.trainer_id = "jev_lab.unreviewed".into();
        assert!(encode_praxis_training_checkpoint(&metadata, model, optimizer).is_err());

        metadata.trainer_id = "jev_lab.praxis_graph_path_dispatch".into();
        metadata.trainer_revision = "0.1.0".into();
        assert!(encode_praxis_training_checkpoint(&metadata, model, optimizer).is_ok());
    }
}
