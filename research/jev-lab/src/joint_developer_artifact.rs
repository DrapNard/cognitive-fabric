//! Bounded, versioned inference artifacts for the jointly trained developer model.
//!
//! Training checkpoints also contain optimizer state and update metadata. This
//! envelope stores only the model record plus the architecture/input contract,
//! so it can be copied, hashed and loaded independently for inference tests.

use anyhow::{ensure, Context, Result};
use burn::{module::Module, tensor::Device};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::joint_developer_training::{JointDeveloperModel, JointModelConfig};

pub const FORMAT_VERSION: u16 = 1;
pub const ARCHITECTURE_ID: &str = "cgf.native.joint_developer_agent";
pub const ARCHITECTURE_REVISION: &str = "1";
pub const INPUT_SCHEMA_ID: &str = "cgf.developer_episode.context_tool_feedback.v1";
pub const OUTPUT_SCHEMA_ID: &str = "cgf.native.byte_generation_with_cognitive_actions.v1";
pub const MAX_ARTIFACT_BYTES: usize = 256 * 1024 * 1024;
const MAGIC: &[u8; 8] = b"CGFJDM01";
const MAX_MANIFEST_BYTES: usize = 32 * 1024;

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ModelDimensions {
    pub encoder_width: usize,
    pub encoder_embedding_width: usize,
    pub encoder_hidden_width: usize,
    pub encoder_window: usize,
    pub praxis_hidden_width: usize,
    pub praxis_message_width: usize,
    pub praxis_actions: usize,
    pub noesis_candidate_width: usize,
    pub noesis_hidden_width: usize,
    pub noesis_message_width: usize,
    pub noesis_candidates: usize,
    pub decoder_conditioning_width: usize,
    pub decoder_hidden_width: usize,
    pub decoder_embedding_width: usize,
}

impl From<JointModelConfig> for ModelDimensions {
    fn from(config: JointModelConfig) -> Self {
        Self {
            encoder_width: config.encoder_width,
            encoder_embedding_width: config.encoder_embedding_width,
            encoder_hidden_width: config.encoder_hidden_width,
            encoder_window: config.encoder_window,
            praxis_hidden_width: config.praxis_hidden_width,
            praxis_message_width: config.praxis_message_width,
            praxis_actions: config.praxis_actions,
            noesis_candidate_width: config.noesis_candidate_width,
            noesis_hidden_width: config.noesis_hidden_width,
            noesis_message_width: config.noesis_message_width,
            noesis_candidates: config.noesis_candidates,
            decoder_conditioning_width: config.decoder_conditioning_width,
            decoder_hidden_width: config.decoder_hidden_width,
            decoder_embedding_width: config.decoder_embedding_width,
        }
    }
}

impl From<ModelDimensions> for JointModelConfig {
    fn from(dimensions: ModelDimensions) -> Self {
        Self {
            encoder_width: dimensions.encoder_width,
            encoder_embedding_width: dimensions.encoder_embedding_width,
            encoder_hidden_width: dimensions.encoder_hidden_width,
            encoder_window: dimensions.encoder_window,
            praxis_hidden_width: dimensions.praxis_hidden_width,
            praxis_message_width: dimensions.praxis_message_width,
            praxis_actions: dimensions.praxis_actions,
            noesis_candidate_width: dimensions.noesis_candidate_width,
            noesis_hidden_width: dimensions.noesis_hidden_width,
            noesis_message_width: dimensions.noesis_message_width,
            noesis_candidates: dimensions.noesis_candidates,
            decoder_conditioning_width: dimensions.decoder_conditioning_width,
            decoder_hidden_width: dimensions.decoder_hidden_width,
            decoder_embedding_width: dimensions.decoder_embedding_width,
        }
    }
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct JointDeveloperArtifactManifest {
    pub format_version: u16,
    pub architecture_id: String,
    pub architecture_revision: String,
    pub model_id: String,
    /// Training phase that produced this model. Non-joint phases remain
    /// loadable for staged initialization, but callers must not treat them as
    /// jointly trained agent candidates.
    pub training_stage: String,
    pub training_objective: String,
    pub training_steps: u64,
    pub trainer_id: String,
    pub trainer_revision: String,
    pub training_seed: u64,
    pub train_dataset_sha256: String,
    pub validation_dataset_sha256: String,
    pub test_dataset_sha256: String,
    pub input_schema_id: String,
    pub output_schema_id: String,
    pub dimensions: ModelDimensions,
    pub parameter_count: usize,
    pub checkpoint_sha256: String,
}

pub struct LoadedJointDeveloperArtifact {
    pub manifest: JointDeveloperArtifactManifest,
    pub model: JointDeveloperModel,
    pub artifact_sha256: String,
}

pub fn encode_artifact(
    model: &JointDeveloperModel,
    config: JointModelConfig,
    model_id: &str,
    training_stage: &str,
    training_steps: u64,
    trainer_id: &str,
    trainer_revision: &str,
    training_seed: u64,
    train_dataset_sha256: &str,
    validation_dataset_sha256: &str,
    test_dataset_sha256: &str,
) -> Result<Vec<u8>> {
    config.validate()?;
    ensure!(
        model.config() == config,
        "joint developer model dimensions differ from requested artifact dimensions"
    );
    let checkpoint = model.checkpoint_bytes()?;
    let manifest = JointDeveloperArtifactManifest {
        format_version: FORMAT_VERSION,
        architecture_id: ARCHITECTURE_ID.into(),
        architecture_revision: ARCHITECTURE_REVISION.into(),
        model_id: model_id.to_owned(),
        training_stage: training_stage.to_owned(),
        training_objective: if training_stage == "source_pretrain" {
            "source-continuation/v1".into()
        } else {
            "developer-agent-episode/v1".into()
        },
        training_steps,
        trainer_id: trainer_id.to_owned(),
        trainer_revision: trainer_revision.to_owned(),
        training_seed,
        train_dataset_sha256: train_dataset_sha256.to_owned(),
        validation_dataset_sha256: validation_dataset_sha256.to_owned(),
        test_dataset_sha256: test_dataset_sha256.to_owned(),
        input_schema_id: INPUT_SCHEMA_ID.into(),
        output_schema_id: OUTPUT_SCHEMA_ID.into(),
        dimensions: config.into(),
        parameter_count: model.num_params(),
        checkpoint_sha256: sha256(&checkpoint),
    };
    validate_manifest(&manifest, checkpoint.len())?;
    let manifest_bytes = serde_json::to_vec(&manifest)?;
    ensure!(
        manifest_bytes.len() <= MAX_MANIFEST_BYTES,
        "joint developer model manifest exceeds 32 KiB"
    );
    let mut bundle = Vec::with_capacity(20 + manifest_bytes.len() + checkpoint.len());
    bundle.extend_from_slice(MAGIC);
    bundle.extend_from_slice(&u32::try_from(manifest_bytes.len())?.to_be_bytes());
    bundle.extend_from_slice(&manifest_bytes);
    bundle.extend_from_slice(&u64::try_from(checkpoint.len())?.to_be_bytes());
    bundle.extend_from_slice(&checkpoint);
    ensure!(
        bundle.len() <= MAX_ARTIFACT_BYTES,
        "joint developer model artifact exceeds 256 MiB"
    );
    Ok(bundle)
}

pub fn load_artifact(bytes: &[u8], device: &Device) -> Result<LoadedJointDeveloperArtifact> {
    ensure!(
        bytes.len() <= MAX_ARTIFACT_BYTES && bytes.starts_with(MAGIC),
        "joint developer model artifact is oversized or has invalid magic"
    );
    let mut cursor = 8usize;
    let manifest_len = take_u32(bytes, &mut cursor)?;
    ensure!(
        manifest_len <= MAX_MANIFEST_BYTES,
        "joint developer model manifest exceeds 32 KiB"
    );
    let manifest_end = cursor
        .checked_add(manifest_len)
        .context("joint developer manifest offset overflow")?;
    ensure!(
        manifest_end <= bytes.len(),
        "truncated joint developer manifest"
    );
    let manifest: JointDeveloperArtifactManifest =
        serde_json::from_slice(&bytes[cursor..manifest_end])?;
    cursor = manifest_end;
    let checkpoint_len = take_u64(bytes, &mut cursor)?;
    let checkpoint_end = cursor
        .checked_add(checkpoint_len)
        .context("joint developer checkpoint offset overflow")?;
    ensure!(
        checkpoint_end == bytes.len(),
        "truncated or trailing model bytes"
    );
    let checkpoint = &bytes[cursor..checkpoint_end];
    validate_manifest(&manifest, checkpoint.len())?;
    ensure!(
        sha256(checkpoint) == manifest.checkpoint_sha256,
        "joint developer checkpoint digest differs from its manifest"
    );
    let config: JointModelConfig = manifest.dimensions.clone().into();
    config.validate()?;
    let mut model = JointDeveloperModel::new(config, device)?;
    model.restore_checkpoint(checkpoint.to_vec())?;
    ensure!(
        model.num_params() == manifest.parameter_count,
        "joint developer parameter count differs from the manifest"
    );
    Ok(LoadedJointDeveloperArtifact {
        manifest,
        model,
        artifact_sha256: sha256(bytes),
    })
}

fn validate_manifest(
    manifest: &JointDeveloperArtifactManifest,
    checkpoint_len: usize,
) -> Result<()> {
    ensure!(
        manifest.format_version == FORMAT_VERSION
            && manifest.architecture_id == ARCHITECTURE_ID
            && manifest.architecture_revision == ARCHITECTURE_REVISION
            && valid_identifier(&manifest.model_id)
            && matches!(
                manifest.training_stage.as_str(),
                "source_pretrain" | "encoder_decoder" | "cognitive" | "joint"
            )
            && manifest.training_objective
                == if manifest.training_stage == "source_pretrain" {
                    "source-continuation/v1"
                } else {
                    "developer-agent-episode/v1"
                }
            && manifest.training_steps > 0
            && manifest.trainer_id == "jev_lab.developer_agent_train"
            && !manifest.trainer_revision.is_empty()
            && manifest.trainer_revision.len() <= 32
            && manifest.input_schema_id == INPUT_SCHEMA_ID
            && manifest.output_schema_id == OUTPUT_SCHEMA_ID
            && (1..=MAX_ARTIFACT_BYTES).contains(&checkpoint_len)
            && valid_sha256(&manifest.train_dataset_sha256)
            && valid_sha256(&manifest.validation_dataset_sha256)
            && valid_sha256(&manifest.test_dataset_sha256)
            && valid_sha256(&manifest.checkpoint_sha256)
            && manifest.parameter_count > 0,
        "joint developer model manifest is incompatible or invalid"
    );
    let dimensions: JointModelConfig = manifest.dimensions.clone().into();
    dimensions.validate()?;
    Ok(())
}

fn take_u32(bytes: &[u8], cursor: &mut usize) -> Result<usize> {
    let end = cursor.checked_add(4).context("manifest length overflow")?;
    ensure!(
        end <= bytes.len(),
        "truncated joint developer manifest length"
    );
    let value = u32::from_be_bytes(bytes[*cursor..end].try_into()?);
    *cursor = end;
    Ok(value as usize)
}

fn take_u64(bytes: &[u8], cursor: &mut usize) -> Result<usize> {
    let end = cursor
        .checked_add(8)
        .context("checkpoint length overflow")?;
    ensure!(
        end <= bytes.len(),
        "truncated joint developer checkpoint length"
    );
    let value = u64::from_be_bytes(bytes[*cursor..end].try_into()?);
    *cursor = end;
    usize::try_from(value).context("joint developer checkpoint exceeds address space")
}

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn valid_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
}

fn valid_identifier(value: &str) -> bool {
    (1..=96).contains(&value.len())
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"._/-".contains(&byte))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> JointModelConfig {
        JointModelConfig {
            encoder_width: 8,
            encoder_embedding_width: 2,
            encoder_hidden_width: 4,
            encoder_window: 16,
            praxis_hidden_width: 4,
            praxis_message_width: 4,
            praxis_actions: 3,
            noesis_candidate_width: 2,
            noesis_hidden_width: 4,
            noesis_message_width: 4,
            noesis_candidates: 3,
            decoder_conditioning_width: 16,
            decoder_hidden_width: 4,
            decoder_embedding_width: 2,
        }
    }

    #[test]
    fn artifact_roundtrip_pins_architecture_data_and_model_weights() {
        let device = Device::flex();
        device.seed(7765);
        let config = config();
        let model = JointDeveloperModel::new(config, &device).unwrap();
        let bundle = encode_artifact(
            &model,
            config,
            "native.developer-agent.fixture",
            "joint",
            1,
            "jev_lab.developer_agent_train",
            "0.4.0",
            7,
            &"a".repeat(64),
            &"b".repeat(64),
            &"c".repeat(64),
        )
        .unwrap();
        let loaded = load_artifact(&bundle, &Device::flex()).unwrap();
        assert_eq!(loaded.manifest.model_id, "native.developer-agent.fixture");
        assert_eq!(loaded.manifest.training_stage, "joint");
        assert_eq!(loaded.manifest.dimensions, config.into());
        assert_eq!(loaded.manifest.training_seed, 7);
        assert_eq!(loaded.manifest.trainer_revision, "0.4.0");
        assert_eq!(
            loaded.model.checkpoint_bytes().unwrap(),
            model.checkpoint_bytes().unwrap()
        );
        assert_eq!(loaded.artifact_sha256, sha256(&bundle));
        let mut mismatched = config;
        mismatched.encoder_width += 1;
        assert!(encode_artifact(
            &model,
            mismatched,
            "native.developer-agent.fixture",
            "joint",
            1,
            "jev_lab.developer_agent_train",
            "0.4.0",
            7,
            &"a".repeat(64),
            &"b".repeat(64),
            &"c".repeat(64),
        )
        .is_err());
    }

    #[test]
    fn artifact_loader_rejects_tampering_trailing_bytes_and_incompatible_schema() {
        let device = Device::flex();
        let config = config();
        let model = JointDeveloperModel::new(config, &device).unwrap();
        let mut bundle = encode_artifact(
            &model,
            config,
            "native.developer-agent.fixture",
            "joint",
            1,
            "jev_lab.developer_agent_train",
            "0.4.0",
            7,
            &"a".repeat(64),
            &"b".repeat(64),
            &"c".repeat(64),
        )
        .unwrap();
        bundle.push(0);
        assert!(load_artifact(&bundle, &Device::flex()).is_err());
        let mut bundle = encode_artifact(
            &model,
            config,
            "native.developer-agent.fixture",
            "joint",
            1,
            "jev_lab.developer_agent_train",
            "0.4.0",
            7,
            &"a".repeat(64),
            &"b".repeat(64),
            &"c".repeat(64),
        )
        .unwrap();
        let last = bundle.len() - 1;
        bundle[last] ^= 0x40;
        assert!(load_artifact(&bundle, &Device::flex()).is_err());
    }
}
