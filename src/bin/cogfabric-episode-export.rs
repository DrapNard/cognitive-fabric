//! Export compiled-verified task experiences for offline episode preparation.

use anyhow::{ensure, Context, Result};
use clap::Parser;
use cogfabric::{
    config::Config,
    security,
    store::{developer_episode_bindings::DeveloperEpisodeBindingDraftRequest, Store},
};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeSet, fs::OpenOptions, io::Write, os::unix::fs::OpenOptionsExt, path::PathBuf,
};

const MAX_BINDINGS_BYTES: usize = 2 * 1024 * 1024;
const MAX_REVIEWED_EPISODE_BINDING_BYTES: usize = 16 * 1024;
const MAX_EXPERIENCES: usize = 10_000;
const MAX_EXPORT_BYTES: usize = 64 * 1024 * 1024;

#[derive(Debug, Parser)]
#[command(about = "Export explicitly selected compiled-verified task experiences")]
struct Args {
    #[arg(long)]
    home: Option<PathBuf>,
    #[command(subcommand)]
    command: Option<Command>,
    /// Operator-reviewed repository and source-context annotations.
    #[arg(long)]
    bindings: Option<PathBuf>,
    /// SHA-256 of the exact bindings file.
    #[arg(long)]
    bindings_sha256: Option<String>,
    /// New file path; existing files are refused.
    #[arg(long)]
    output: Option<PathBuf>,
}

#[derive(Debug, clap::Subcommand)]
enum Command {
    /// Explicitly enable bounded raw agent trace retention for a fresh session.
    CaptureTrainingTrace { task_id: String },
    /// Revoke trace retention and erase the retained task payloads.
    RevokeTrainingTrace { task_id: String },
    /// Persist one exact, operator-reviewed acquired-source binding for a verified task.
    BindReviewed {
        /// JSON `CuratedDeveloperEpisodeBinding` file.
        #[arg(long)]
        binding: PathBuf,
        /// SHA-256 of the exact binding file bytes.
        #[arg(long)]
        binding_sha256: String,
        /// Explicitly approve this immutable binding for episode assembly.
        #[arg(long)]
        approve: bool,
    },
    /// Create an unapproved proposal using exact Store-tracked task and acquisition pins.
    ProposeBinding {
        /// JSON with task/acquisition IDs and curator-selected repository/source metadata.
        #[arg(long)]
        request: PathBuf,
        /// New output path for the binding draft; existing files are refused.
        #[arg(long)]
        output: PathBuf,
    },
    /// Export every current operator-bound experience and its exact acquired source bundle.
    ExportCurated {
        /// Output path; an existing file is refused.
        #[arg(long)]
        output: PathBuf,
        /// Maximum binding rows scanned per page (1..=1024).
        #[arg(long, default_value_t = 128)]
        page_size: usize,
        /// Upper bound on eligible experiences in this export.
        #[arg(long, default_value_t = 4096)]
        max_experiences: usize,
    },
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
    #[serde(default)]
    answer_labels: Option<StepLabels>,
    #[serde(default)]
    verification_labels: Option<StepLabels>,
    /// Optional operator-authored labels for retained trace generations.
    #[serde(default)]
    agent_trace_labels: Vec<Option<StepLabels>>,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct StepLabels {
    #[serde(default)]
    praxis_action: Option<usize>,
    #[serde(default)]
    noesis_candidate_features: Option<Vec<f32>>,
    #[serde(default)]
    noesis_candidate_label: Option<usize>,
    #[serde(default)]
    noesis_control_label: Option<usize>,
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

#[derive(Serialize)]
struct CuratedExport {
    format_version: u32,
    experiences: Vec<CuratedExportedExperience>,
}

#[derive(Serialize)]
struct CuratedExportedExperience {
    binding_id: String,
    binding_sha256: String,
    binding: cogfabric::store::developer_episode_bindings::CuratedDeveloperEpisodeBinding,
    experience: cogfabric::store::developer_experiences::VerifiedTrainingExperience,
    prepared_report_bytes: Vec<u8>,
    prepared_artifact_bytes: Vec<u8>,
    reference_context_bytes: Vec<u8>,
}

fn main() -> Result<()> {
    let mut args = Args::parse();
    let cfg = Config::load(args.home.take(), None)?;
    let store = Store::open_existing_with_limit(&cfg.db(), cfg.max_database_bytes)?;
    match args.command.take() {
        Some(Command::CaptureTrainingTrace { task_id }) => {
            store.authorize_agent_training_trace_capture(&task_id)?;
            println!(
                "{}",
                serde_json::json!({"task_id":task_id,"capture":"enabled","raw_trace_retention":true,"operator_authorized":true,"permissions_granted":false})
            );
            return Ok(());
        }
        Some(Command::RevokeTrainingTrace { task_id }) => {
            store.revoke_agent_training_trace_capture(&task_id)?;
            println!(
                "{}",
                serde_json::json!({"task_id":task_id,"capture":"revoked","raw_trace_payloads_erased":true,"permissions_granted":false})
            );
            return Ok(());
        }
        Some(Command::BindReviewed {
            binding,
            binding_sha256,
            approve,
        }) => {
            println!(
                "{}",
                bind_reviewed(&store, &binding, &binding_sha256, approve)?
            );
            return Ok(());
        }
        Some(Command::ProposeBinding { request, output }) => {
            let request_bytes =
                security::read_regular_bytes(&request, MAX_REVIEWED_EPISODE_BINDING_BYTES)?;
            let request: DeveloperEpisodeBindingDraftRequest =
                serde_json::from_slice(&request_bytes)
                    .context("Parse developer binding draft request")?;
            let binding = store.propose_curated_developer_episode_binding(request)?;
            let binding_bytes = serde_json::to_vec_pretty(&binding)?;
            ensure!(
                binding_bytes.len() <= MAX_REVIEWED_EPISODE_BINDING_BYTES,
                "Proposed developer episode binding exceeds 16 KiB"
            );
            let binding_sha256 = cogfabric::store::sha256(&binding_bytes);
            write_new(&output, &binding_bytes)
                .context("Write unapproved developer episode binding draft")?;
            println!(
                "{}",
                serde_json::json!({
                    "format_version":1,
                    "status":"binding_draft_proposed",
                    "output":output,
                    "binding_sha256":binding_sha256,
                    "task_id":binding.task_id,
                    "acquisition_job_id":binding.acquisition_job_id,
                    "current_compiled_verification_rechecked":true,
                    "exact_acquisition_and_source_pins_rechecked":true,
                    "stored":false,
                    "approval_required":true,
                    "training_job_created":false,
                    "candidate_created":false,
                    "model_promoted":false,
                    "permissions_granted":false
                })
            );
            return Ok(());
        }
        Some(Command::ExportCurated {
            output,
            page_size,
            max_experiences,
        }) => {
            ensure!(
                (1..=1024).contains(&page_size),
                "page-size must be 1..=1024"
            );
            ensure!(
                (1..=MAX_EXPERIENCES).contains(&max_experiences),
                "max-experiences must be 1..=10000"
            );
            let mut rows = Vec::new();
            let mut cursor: Option<
                cogfabric::store::developer_episode_bindings::EligibleVerifiedDeveloperExperienceCursor,
            > = None;
            loop {
                let page = store.list_eligible_verified_developer_experiences(
                    cursor.as_ref().map(|value| value.created),
                    cursor.as_ref().map(|value| value.binding_id.as_str()),
                    page_size,
                )?;
                ensure!(
                    rows.len().saturating_add(page.items.len()) <= max_experiences,
                    "Eligible curated experience count exceeds configured limit"
                );
                rows.extend(
                    page.items
                        .into_iter()
                        .map(|item| CuratedExportedExperience {
                            binding_id: item.binding_id,
                            binding_sha256: item.binding_sha256,
                            binding: item.binding,
                            experience: item.experience,
                            prepared_report_bytes: item.prepared_report_bytes,
                            prepared_artifact_bytes: item.prepared_artifact_bytes,
                            reference_context_bytes: item.reference_context_bytes,
                        }),
                );
                let Some(next) = page.next else { break };
                cursor = Some(next);
            }
            rows.sort_by(|left, right| {
                left.binding
                    .task_id
                    .cmp(&right.binding.task_id)
                    .then_with(|| {
                        left.binding
                            .acquisition_job_id
                            .cmp(&right.binding.acquisition_job_id)
                    })
            });
            let eligible_count = rows.len();
            let bytes = serde_json::to_vec_pretty(&CuratedExport {
                format_version: 1,
                experiences: rows,
            })?;
            ensure!(
                bytes.len() <= MAX_EXPORT_BYTES,
                "Experience export exceeds 64 MiB"
            );
            write_new(&output, &bytes).context("Write curated developer episode export")?;
            println!(
                "{}",
                serde_json::json!({
                    "format_version":1,
                    "output":output,
                    "export_sha256":cogfabric::store::sha256(&bytes),
                    "eligible_curated_bindings":eligible_count,
                    "current_compiled_verification_rechecked":true,
                    "source_report_context_artifact_bytes_pinned":true,
                    "permissions_granted":false,
                    "external_llm_calls":0
                })
            );
            return Ok(());
        }
        None => {}
    }
    let bindings_path = args
        .bindings
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("Export requires --bindings"))?;
    let expected_bindings_sha256 = args
        .bindings_sha256
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("Export requires --bindings-sha256"))?;
    let output_path = args
        .output
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("Export requires --output"))?;
    let bindings_bytes = security::read_regular_bytes(bindings_path, MAX_BINDINGS_BYTES)?;
    let bindings_sha256 = cogfabric::store::sha256(&bindings_bytes);
    ensure!(
        expected_bindings_sha256 == bindings_sha256,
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
        validate_trace_label_count(&binding, experience.agent_traces.len())?;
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
    write_new(output_path, &bytes).context("Write verified experience export")?;
    println!(
        "{}",
        serde_json::json!({
            "format_version":1,
            "output":output_path,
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

fn bind_reviewed(
    store: &Store,
    binding_path: &std::path::Path,
    binding_sha256: &str,
    approve: bool,
) -> Result<serde_json::Value> {
    ensure!(
        approve,
        "Reviewed developer episode binding requires --approve"
    );
    let bytes = security::read_regular_bytes(binding_path, MAX_REVIEWED_EPISODE_BINDING_BYTES)?;
    let stored =
        store.store_reviewed_developer_episode_binding_bytes(&bytes, binding_sha256, approve)?;
    Ok(serde_json::json!({
        "format_version":1,
        "status":"reviewed_binding_stored",
        "binding_id":stored.id,
        "binding_sha256":stored.binding_sha256,
        "task_id":stored.binding.task_id,
        "acquisition_job_id":stored.binding.acquisition_job_id,
        "reviewer":stored.binding.reviewer,
        "episode_assembly_eligible":true,
        "training_job_created":false,
        "training_approval_granted":false,
        "candidate_created":false,
        "model_promoted":false,
        "permissions_granted":false
    }))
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
            && binding.answer_labels.as_ref().is_none_or(valid_labels)
            && binding
                .verification_labels
                .as_ref()
                .is_none_or(valid_labels),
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
    ensure!(
        binding.agent_trace_labels.len() <= 64
            && binding
                .agent_trace_labels
                .iter()
                .flatten()
                .all(valid_labels),
        "invalid per-generation agent trace labels"
    );
    Ok(())
}

fn valid_labels(labels: &StepLabels) -> bool {
    labels.praxis_action.is_none_or(|action| action <= 255)
        && labels
            .noesis_candidate_features
            .as_ref()
            .is_none_or(|features| {
                features.len() <= 4096 && features.iter().all(|feature| feature.is_finite())
            })
        && labels
            .noesis_candidate_label
            .is_none_or(|label| label <= 4095)
        && labels.noesis_control_label.is_none_or(|label| label < 5)
        && (labels.noesis_candidate_features.is_some() == labels.noesis_candidate_label.is_some())
}

fn validate_trace_label_count(binding: &TaskBinding, trace_generations: usize) -> Result<()> {
    ensure!(
        trace_generations <= 64
            && (binding.agent_trace_labels.is_empty()
                || binding.agent_trace_labels.len() == trace_generations),
        "Task {} trace labels must be omitted or provide one optional row per generation",
        binding.task_id
    );
    Ok(())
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn operator_capture_and_revoke_commands_do_not_change_export_arguments() {
        let capture = Args::try_parse_from([
            "cogfabric-episode-export",
            "capture-training-trace",
            "00000000-0000-4000-8000-000000000001",
        ])
        .unwrap();
        assert!(matches!(
            capture.command,
            Some(Command::CaptureTrainingTrace { .. })
        ));
        let revoke = Args::try_parse_from([
            "cogfabric-episode-export",
            "revoke-training-trace",
            "00000000-0000-4000-8000-000000000001",
        ])
        .unwrap();
        assert!(matches!(
            revoke.command,
            Some(Command::RevokeTrainingTrace { .. })
        ));
        let export = Args::try_parse_from([
            "cogfabric-episode-export",
            "--bindings",
            "bindings.json",
            "--bindings-sha256",
            &"a".repeat(64),
            "--output",
            "episodes.json",
        ])
        .unwrap();
        assert!(export.command.is_none());
        assert_eq!(
            export.bindings.as_deref(),
            Some(std::path::Path::new("bindings.json"))
        );
    }

    #[test]
    fn reviewed_binding_command_exposes_exact_hash_and_approval_state() {
        let binding = Args::try_parse_from([
            "cogfabric-episode-export",
            "bind-reviewed",
            "--binding",
            "binding.json",
            "--binding-sha256",
            &"a".repeat(64),
            "--approve",
        ])
        .unwrap();
        assert!(matches!(
            binding.command,
            Some(Command::BindReviewed { approve: true, .. })
        ));
        let unapproved = Args::try_parse_from([
            "cogfabric-episode-export",
            "bind-reviewed",
            "--binding",
            "binding.json",
            "--binding-sha256",
            &"a".repeat(64),
        ])
        .unwrap();
        assert!(matches!(
            unapproved.command,
            Some(Command::BindReviewed { approve: false, .. })
        ));
        let store = Store::in_memory().unwrap();
        let missing_path = std::path::Path::new("missing-reviewed-binding.json");
        assert!(bind_reviewed(&store, missing_path, &"a".repeat(64), false)
            .unwrap_err()
            .to_string()
            .contains("requires --approve"));
        let directory = std::env::temp_dir().join(format!(
            "cogfabric-reviewed-binding-cli-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir(&directory).unwrap();
        let path = directory.join("binding.json");
        std::fs::write(&path, b"{}").unwrap();
        assert!(bind_reviewed(&store, &path, &"0".repeat(64), true)
            .unwrap_err()
            .to_string()
            .contains("checksum mismatch"));
        std::fs::remove_dir_all(directory).unwrap();

        let proposal = Args::try_parse_from([
            "cogfabric-episode-export",
            "propose-binding",
            "--request",
            "proposal.json",
            "--output",
            "binding-draft.json",
        ])
        .unwrap();
        assert!(matches!(
            proposal.command,
            Some(Command::ProposeBinding { .. })
        ));
    }

    #[test]
    fn operator_binding_accepts_optional_per_generation_labels() {
        let label = serde_json::json!({
            "praxis_action":1,
            "noesis_candidate_features":[0.0,0.5],
            "noesis_candidate_label":2,
            "noesis_control_label":1
        });
        let raw = serde_json::json!({
            "task_id":"00000000-0000-4000-8000-000000000001",
            "repository_id":"repo-family-1",
            "repository_url":"https://example.test/repo",
            "commit":"deadbeef",
            "license":"MIT",
            "source_sha256":"a".repeat(64),
            "context_source_ids":["docs"],
            "answer_labels":label,
            "verification_labels":label,
            "agent_trace_labels":[label,label]
        });
        let binding: TaskBinding = serde_json::from_value(raw).unwrap();
        validate_binding(&binding).unwrap();
        assert_eq!(binding.agent_trace_labels.len(), 2);
        assert!(validate_trace_label_count(&binding, 2).is_ok());
        assert!(validate_trace_label_count(&binding, 1).is_err());
        assert!(validate_trace_label_count(&binding, 0).is_err());

        let mut malformed = binding;
        malformed.agent_trace_labels[1]
            .as_mut()
            .unwrap()
            .praxis_action = Some(usize::MAX);
        assert!(validate_binding(&malformed).is_err());
    }

    #[test]
    fn opted_in_trace_binding_can_omit_cognitive_labels_without_weakening_provenance() {
        let raw = serde_json::json!({
            "task_id":"00000000-0000-4000-8000-000000000001",
            "repository_id":"repo-family-1",
            "repository_url":"https://example.test/repo",
            "commit":"deadbeef",
            "license":"MIT",
            "source_sha256":"a".repeat(64),
            "context_source_ids":["docs"]
        });
        let binding: TaskBinding = serde_json::from_value(raw).unwrap();
        validate_binding(&binding).unwrap();
        assert!(binding.answer_labels.is_none());
        assert!(binding.verification_labels.is_none());
        assert!(binding.agent_trace_labels.is_empty());
        assert!(validate_trace_label_count(&binding, 3).is_ok());
        assert!(validate_trace_label_count(&binding, 65).is_err());

        let mut missing_context = binding;
        missing_context.context_source_ids.clear();
        assert!(validate_binding(&missing_context).is_err());
    }
}
