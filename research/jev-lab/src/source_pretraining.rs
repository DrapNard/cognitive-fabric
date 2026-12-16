//! Hash-pinned self-supervised source continuation examples.

use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{fs, io::Read, path::Path};

const MAX_DATASET_BYTES: usize = 64 * 1024 * 1024;
const MAX_EXAMPLES: usize = 100_000;
const MAX_PREFIX_BYTES: usize = 2 * 1024;
const MAX_TARGET_BYTES: usize = 512;

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Dataset {
    pub format_version: u16,
    pub objective: String,
    pub split: String,
    pub examples: Vec<SourceContinuationExample>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SourceContinuationExample {
    pub repository_family_id: String,
    pub source_id: String,
    pub license: String,
    pub normalized_source_sha256: String,
    pub prefix_utf8: String,
    pub target_utf8: String,
}

pub fn load(path: &Path, expected_split: &str) -> Result<Vec<SourceContinuationExample>> {
    let mut bytes = Vec::new();
    fs::File::open(path)?
        .take(u64::try_from(MAX_DATASET_BYTES)?.saturating_add(1))
        .read_to_end(&mut bytes)
        .context("Read source continuation dataset")?;
    ensure!(bytes.len() <= MAX_DATASET_BYTES, "Dataset exceeds 64 MiB");
    load_bytes(&bytes, expected_split)
}

pub fn load_bytes(bytes: &[u8], expected_split: &str) -> Result<Vec<SourceContinuationExample>> {
    ensure!(bytes.len() <= MAX_DATASET_BYTES, "Dataset exceeds 64 MiB");
    let dataset: Dataset = serde_json::from_slice(bytes).context("Parse source dataset")?;
    ensure!(
        dataset.format_version == 1
            && dataset.objective == "source-continuation/v1"
            && dataset.split == expected_split
            && !dataset.examples.is_empty()
            && dataset.examples.len() <= MAX_EXAMPLES,
        "Source continuation dataset identity or size is invalid"
    );
    for (index, example) in dataset.examples.iter().enumerate() {
        ensure!(
            valid_identifier(&example.repository_family_id)
                && valid_identifier(&example.source_id)
                && !example.license.trim().is_empty()
                && example.license.len() <= 128
                && valid_sha256(&example.normalized_source_sha256)
                && !example.prefix_utf8.is_empty()
                && example.prefix_utf8.len() <= MAX_PREFIX_BYTES
                && !example.target_utf8.is_empty()
                && example.target_utf8.len() <= MAX_TARGET_BYTES,
            "Invalid source continuation example at row {}",
            index + 1
        );
    }
    Ok(dataset.examples)
}

pub fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn valid_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
}

fn valid_identifier(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 128
        && value
            .bytes()
            .next()
            .is_some_and(|byte| byte.is_ascii_lowercase())
        && value.bytes().all(|byte| {
            byte.is_ascii_lowercase() || byte.is_ascii_digit() || b"_.-".contains(&byte)
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loader_pins_split_and_rejects_bad_source_rows() {
        let root =
            std::env::temp_dir().join(format!("cgf-source-pretrain-{}", uuid::Uuid::new_v4()));
        fs::create_dir(&root).unwrap();
        let path = root.join("train.json");
        let bytes = serde_json::to_vec(&serde_json::json!({
            "format_version":1,
            "objective":"source-continuation/v1",
            "split":"train",
            "examples":[{
                "repository_family_id":"repo.family.abc",
                "source_id":"doc.fixture",
                "license":"MIT",
                "normalized_source_sha256":"a".repeat(64),
                "prefix_utf8":"first part",
                "target_utf8":"second part"
            }]
        }))
        .unwrap();
        fs::write(&path, bytes).unwrap();
        assert_eq!(load(&path, "train").unwrap().len(), 1);
        assert!(load(&path, "validation").is_err());
        fs::remove_dir_all(root).unwrap();
    }
}
