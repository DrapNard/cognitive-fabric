//! Export compiled-verified task experiences for offline episode preparation.

use anyhow::{ensure, Context, Result};
use clap::Parser;
use cogfabric::{config::Config, security, store::Store};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeSet, fs::OpenOptions, io::Write, os::unix::fs::OpenOptionsExt, path::PathBuf,
};

const MAX_BINDINGS_BYTES: usize = 2 * 1024 * 1024;
const MAX_EXPERIENCES: usize = 10_000;
const MAX_EXPORT_BYTES: usize = 64 * 1024 * 1024;

#[derive(Debug, Parser)]
#[command(about = "Export explicitly selected compiled-verified task experiences")]
struct Args {
    #[arg(long)]
    home: Option<PathBuf>,
    /// Operator-reviewed repository and source-context annotations.
    #[arg(long)]
    bindings: PathBuf,
    /// SHA-256 of the exact bindings file.
    #[arg(long)]
    bindings_sha256: String,
    /// New file path; existing files are refused.
    #[arg(long)]
    output: PathBuf,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Bindings {
    format_version: u32,
    dataset_id: String,
    reviewer: String,
    tasks: Vec<TaskBinding>,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct TaskBinding {
    task_id: String,
    repository_id: String,
    repository_url: String,
    commit: String,
    license: String,
    source_sha256: String,
    context_source_ids: Vec<String>,
    answer_labels: StepLabels,
    verification_labels: StepLabels,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct StepLabels {
    praxis_action: usize,
    noesis_candidate_features: Vec<f32>,
    noesis_candidate_label: usize,
    noesis_control_label: usize,
}

#[derive(Serialize)]
struct Export {
    format_version: u32,
    bindings_sha256: String,
    reviewer: String,
    dataset_id: String,
    experiences: Vec<ExportedExperience>,
}

#[derive(Serialize)]
struct ExportedExperience {
    experience: cogfabric::store::developer_experiences::VerifiedTrainingExperience,
    binding: TaskBinding,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let bindings_bytes = security::read_regular_bytes(&args.bindings, MAX_BINDINGS_BYTES)?;
    let bindings_sha256 = cogfabric::store::sha256(&bindings_bytes);
    ensure!(
        args.bindings_sha256 == bindings_sha256,
        "Repository bindings checksum mismatch"
    );
    let bindings: Bindings = serde_json::from_slice(&bindings_bytes)?;
    ensure!(
        bindings.format_version == 1
            && !bindings.reviewer.trim().is_empty()
            && bindings.reviewer.len() <= 100
            && valid_token(&bindings.dataset_id, 128)
            && !bindings.tasks.is_empty()
            && bindings.tasks.len() <= MAX_EXPERIENCES,
        "Repository bindings have invalid identity, review or size"
    );

    let mut seen = BTreeSet::new();
    for binding in &bindings.tasks {
        validate_binding(binding)?;
        ensure!(
            seen.insert(binding.task_id.as_str()),
            "duplicate task binding"
        );
    }

    let cfg = Config::load(args.home, None)?;
    let store = Store::open_existing_with_limit(&cfg.db(), cfg.max_database_bytes)?;
    let mut experiences = Vec::with_capacity(bindings.tasks.len());
    for binding in bindings.tasks {
        let experience = store
            .export_verified_training_experience(&binding.task_id)?
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "Task {} lacks a current completed compiled-verifier attestation",
                    binding.task_id
                )
            })?;
        experiences.push(ExportedExperience {
            experience,
            binding,
        });
    }
    let export = Export {
        format_version: 1,
        bindings_sha256,
        reviewer: bindings.reviewer,
        dataset_id: bindings.dataset_id,
        experiences,
    };
    let bytes = serde_json::to_vec_pretty(&export)?;
    ensure!(
        bytes.len() <= MAX_EXPORT_BYTES,
        "Experience export exceeds 64 MiB"
    );
    write_new(&args.output, &bytes).context("Write verified experience export")?;
    println!(
        "{}",
        serde_json::json!({
            "format_version":1,
            "output":args.output,
            "experiences":export.experiences.len(),
            "bindings_sha256":export.bindings_sha256,
            "export_sha256":cogfabric::store::sha256(&bytes),
            "compiled_verified_only":true,
            "permissions_granted":false,
            "external_llm_calls":0
        })
    );
    Ok(())
}

fn validate_binding(binding: &TaskBinding) -> Result<()> {
    ensure!(
        uuid::Uuid::parse_str(&binding.task_id).is_ok()
            && valid_token(&binding.repository_id, 256)
            && valid_token(&binding.commit, 128)
            && digest(&binding.source_sha256)
            && valid_token(&binding.context_source_ids.join("."), 1024)
            && !binding.context_source_ids.is_empty()
            && binding.context_source_ids.len() <= 32
            && valid_labels(&binding.answer_labels)
            && valid_labels(&binding.verification_labels),
        "Task binding contains an invalid task, repository, label or source selection"
    );
    let url = url::Url::parse(&binding.repository_url)?;
    ensure!(
        url.scheme() == "https" && url.host_str().is_some(),
        "Repository URL must be HTTPS"
    );
    security::validate_provenance(&binding.repository_url, &binding.license)?;
    let mut ids = BTreeSet::new();
    for id in &binding.context_source_ids {
        ensure!(
            valid_token(id, 64) && ids.insert(id.as_str()),
            "invalid context source ID"
        );
    }
    Ok(())
}

fn valid_labels(labels: &StepLabels) -> bool {
    labels.praxis_action <= 255
        && labels.noesis_candidate_features.len() <= 4096
        && labels
            .noesis_candidate_features
            .iter()
            .all(|feature| feature.is_finite())
        && labels.noesis_candidate_label <= 4095
        && labels.noesis_control_label < 5
}

fn valid_token(value: &str, max_bytes: usize) -> bool {
    !value.is_empty()
        && value.len() <= max_bytes
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"._:/@+-".contains(&byte))
}

fn digest(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn write_new(path: &std::path::Path, bytes: &[u8]) -> Result<()> {
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW)
        .open(path)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    if let Some(parent) = path.parent() {
        std::fs::File::open(parent)?.sync_all()?;
    }
    Ok(())
}
