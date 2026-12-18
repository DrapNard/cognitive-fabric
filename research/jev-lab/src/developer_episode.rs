//! Validate developer-agent episodes and split by repository identity.
//!
//! This preparation utility preserves evidence and supervision in a bounded,
//! versioned format. Splitting by repository prevents episodes from the same
//! repository identity appearing in more than one evaluation partition.

use crate::joint_developer_training::{compose_native_turn_context, MAX_TURN_CONTEXT_BYTES};
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::Read,
    path::Path,
};

const MAX_DATASET_BYTES: usize = 256 * 1024 * 1024;
const MAX_EPISODES: usize = 100_000;
const MAX_EPISODE_BYTES: usize = 2 * 1024 * 1024;
const MAX_CONTEXT_FILES: usize = 512;
const MAX_VERIFICATIONS: usize = 128;

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Dataset {
    pub schema_version: u16,
    pub episodes: Vec<Episode>,
}

/// Stable public names for trainer and external dataset tooling.
pub type DeveloperEpisodeDataset = Dataset;
pub type DeveloperEpisodeRecord = Episode;
pub type EpisodeTurn = EpisodeStep;

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Episode {
    pub episode_id: String,
    pub repository: RepositoryProvenance,
    pub objective: String,
    pub source_context: Vec<SourceFile>,
    pub steps: Vec<EpisodeStep>,
    pub verification_outcomes: Vec<VerificationOutcome>,
    /// Trusted compiled-checker attestation bound to the exact final assistant
    /// completion. Client-reported tool results are never used as this proof.
    #[serde(default)]
    pub compiled_verification: Option<CompiledVerification>,
    pub outcome: EpisodeOutcome,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct EpisodeStep {
    pub step_id: String,
    /// Current human instruction or the native summary of the latest tool event.
    pub input_text: String,
    /// Exact newly submitted agent request deltas, retained only for episodes
    /// whose raw trace capture was explicitly authorized.
    #[serde(default)]
    pub agent_request_messages: Vec<AgentRequestMessage>,
    #[serde(default)]
    pub agent_trace_provenance: Option<AgentTraceProvenance>,
    /// Tool results arrive as structured native data on the next step.
    pub tool_results: Vec<ToolResult>,
    pub target_text: Option<String>,
    pub target_code: Option<String>,
    pub target_patch: Option<CodePatch>,
    pub target_tool_call: Option<ToolCall>,
    /// Multiple calls emitted by one assistant completion, including mixed
    /// text-and-call completions. `target_tool_call` remains for schema v1.
    #[serde(default)]
    pub target_tool_calls: Vec<ToolCall>,
    /// Optional curated Praxis target. Missing labels are masked during the
    /// shared objective; they are never filled with guessed actions.
    #[serde(default)]
    pub praxis_action: Option<usize>,
    /// Optional candidate features and target. Features may be omitted when a
    /// captured trace has no Noesis annotation.
    #[serde(default)]
    pub noesis_candidate_features: Option<Vec<f32>>,
    #[serde(default)]
    pub noesis_candidate_label: Option<usize>,
    #[serde(default)]
    pub noesis_control_label: Option<usize>,
    /// Missing means no verifier signal exists for this step.
    #[serde(default)]
    pub verification_succeeded: Option<bool>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AgentRequestMessage {
    pub role: String,
    pub content: String,
    pub tool_call_id: Option<String>,
    pub provenance: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AgentTraceProvenance {
    pub session_id: String,
    pub generation: u32,
    pub envelope_sha256: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CompiledVerification {
    pub final_step_id: String,
    /// Which exact output field the compiled checker evaluated.
    pub final_target_kind: String,
    pub checker: String,
    pub criterion: Option<String>,
    pub result_sha256: String,
    pub verification_event_sha256: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RepositoryProvenance {
    /// Stable split key. Curators must assign the same repository-family ID to
    /// forks, mirrors, and renamed copies; URL-based family inference is not
    /// reliable and is intentionally not attempted.
    pub repository_id: String,
    pub url: String,
    pub commit: String,
    pub license: String,
    pub source_sha256: String,
    pub dataset_id: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SourceFile {
    pub path: String,
    pub language: String,
    pub content: String,
    pub sha256: String,
    #[serde(default)]
    pub provenance: Option<SourceFileProvenance>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SourceFileProvenance {
    pub source: String,
    pub license: String,
    pub original_sha256: String,
    pub acquisition_url_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repository_family_id: Option<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CodePatch {
    pub path: String,
    pub unified_diff: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ToolCall {
    pub call_id: String,
    pub name: String,
    pub arguments: Value,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ToolResult {
    pub call_id: String,
    pub content: Value,
    /// `None` means the client protocol did not declare whether this result was
    /// an error; do not infer that from user-controlled result text.
    pub is_error: Option<bool>,
    #[serde(default)]
    pub provenance: Option<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct VerificationOutcome {
    pub call_id: String,
    pub checker: String,
    pub passed: bool,
    pub details: String,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EpisodeOutcome {
    Success,
    Partial,
    Failure,
}

#[derive(Debug, Serialize)]
pub struct SplitManifest {
    pub format_version: u16,
    pub seed: u64,
    pub train_fraction: f64,
    pub validation_fraction: f64,
    pub test_fraction: f64,
    pub source_sha256: String,
    pub train_sha256: String,
    pub validation_sha256: String,
    pub test_sha256: String,
    pub episode_counts: BTreeMap<String, usize>,
    pub repository_counts: BTreeMap<String, usize>,
    pub repository_assignments: BTreeMap<String, String>,
}

pub struct PreparedSplits {
    pub datasets: BTreeMap<String, Dataset>,
    pub episode_counts: BTreeMap<String, usize>,
    pub repository_counts: BTreeMap<String, usize>,
    pub repository_assignments: BTreeMap<String, String>,
    pub hashes: BTreeMap<String, String>,
}

pub fn prepare(
    source: &[u8],
    seed: u64,
    train_fraction: f64,
    validation_fraction: f64,
) -> Result<PreparedSplits> {
    ensure!(source.len() <= MAX_DATASET_BYTES, "dataset exceeds 256 MiB");
    validate_fractions(train_fraction, validation_fraction)?;
    let dataset: Dataset = serde_json::from_slice(source).context("Parse episode dataset")?;
    ensure!(
        matches!(dataset.schema_version, 1 | 2 | 3),
        "unsupported episode schema version"
    );
    ensure!(
        (3..=MAX_EPISODES).contains(&dataset.episodes.len()),
        "episode dataset must contain 3..=100000 episodes"
    );

    let mut ids = BTreeSet::new();
    let mut canonical_rows = BTreeSet::new();
    let mut repo_rows: BTreeMap<String, Vec<Episode>> = BTreeMap::new();
    for episode in dataset.episodes {
        validate_episode(&episode, dataset.schema_version)?;
        ensure!(
            ids.insert(episode.episode_id.clone()),
            "duplicate episode_id"
        );
        let canonical = serde_json::to_vec(&episode)?;
        ensure!(
            canonical_rows.insert(sha256(&canonical)),
            "duplicate episode row"
        );
        repo_rows
            .entry(episode.repository.repository_id.clone())
            .or_default()
            .push(episode);
    }
    ensure!(
        repo_rows.len() >= 3,
        "at least three distinct repository_id values are required for train/validation/test"
    );

    let mut ranked = repo_rows
        .keys()
        .map(|repository_id| {
            let mut hasher = Sha256::new();
            hasher.update(b"cgf-developer-repository-split-v1\0");
            hasher.update(seed.to_be_bytes());
            hasher.update(repository_id.as_bytes());
            (format!("{:x}", hasher.finalize()), repository_id.clone())
        })
        .collect::<Vec<_>>();
    ranked.sort();
    let (train_repo_count, validation_repo_count, test_repo_count) =
        split_counts(ranked.len(), train_fraction, validation_fraction);
    let mut assignments = BTreeMap::new();
    for (_, repository_id) in ranked.iter().take(train_repo_count) {
        assignments.insert(repository_id.clone(), "train".to_string());
    }
    for (_, repository_id) in ranked
        .iter()
        .skip(train_repo_count)
        .take(validation_repo_count)
    {
        assignments.insert(repository_id.clone(), "validation".to_string());
    }
    for (_, repository_id) in ranked
        .iter()
        .skip(train_repo_count + validation_repo_count)
        .take(test_repo_count)
    {
        assignments.insert(repository_id.clone(), "test".to_string());
    }
    ensure!(
        assignments.len() == repo_rows.len(),
        "repository partition is incomplete"
    );

    let mut buckets: BTreeMap<String, Vec<Episode>> = [
        ("train".to_string(), Vec::new()),
        ("validation".to_string(), Vec::new()),
        ("test".to_string(), Vec::new()),
    ]
    .into_iter()
    .collect();
    let mut repository_counts: BTreeMap<String, usize> = BTreeMap::new();
    for (repository_id, episodes) in repo_rows {
        let split = assignments
            .get(&repository_id)
            .context("missing repository assignment")?;
        *repository_counts.entry(split.clone()).or_default() += 1;
        buckets
            .get_mut(split)
            .context("invalid split name")?
            .extend(episodes);
    }

    let mut splits = BTreeMap::new();
    let mut counts = BTreeMap::new();
    let mut hashes = BTreeMap::new();
    for (name, mut episodes) in buckets {
        episodes.sort_by(|left, right| left.episode_id.cmp(&right.episode_id));
        let output = Dataset {
            schema_version: dataset.schema_version,
            episodes,
        };
        // The preparation CLIs persist pretty-printed split files. Hash those
        // exact bytes so the manifest pins the artifacts consumers receive,
        // rather than an equivalent but byte-distinct compact encoding.
        let bytes = serde_json::to_vec_pretty(&output)?;
        counts.insert(name.clone(), output.episodes.len());
        hashes.insert(name.clone(), sha256(&bytes));
        splits.insert(name, output);
    }
    Ok(PreparedSplits {
        datasets: splits,
        episode_counts: counts,
        repository_counts,
        repository_assignments: assignments,
        hashes,
    })
}

/// Load a prepared split, validate all evidence and convert it to the shared
/// differentiable trainer's in-memory episode format.
pub fn load_training_episodes(
    path: &Path,
) -> Result<Vec<crate::joint_developer_training::DeveloperEpisode>> {
    let bytes = read_bounded(path, MAX_DATASET_BYTES).context("Read developer episode split")?;
    load_training_episodes_bytes(&bytes)
}

/// Parse and validate a split from the exact bytes already read by a caller.
/// Training runners can hash these bytes and consume this parsed value without
/// reopening a mutable pathname between provenance hashing and training.
pub fn load_training_episodes_bytes(
    bytes: &[u8],
) -> Result<Vec<crate::joint_developer_training::DeveloperEpisode>> {
    ensure!(bytes.len() <= MAX_DATASET_BYTES, "dataset exceeds 256 MiB");
    let dataset: Dataset =
        serde_json::from_slice(bytes).context("Parse developer episode split")?;
    ensure!(
        matches!(dataset.schema_version, 1 | 2 | 3),
        "unsupported episode schema version"
    );
    ensure!(
        !dataset.episodes.is_empty() && dataset.episodes.len() <= MAX_EPISODES,
        "episode split must contain 1..=100000 episodes"
    );
    let mut ids = BTreeSet::new();
    let mut converted = Vec::with_capacity(dataset.episodes.len());
    for episode in &dataset.episodes {
        validate_episode(episode, dataset.schema_version)?;
        ensure!(
            ids.insert(episode.episode_id.as_str()),
            "duplicate episode_id in split"
        );
        let source_context = serde_json::to_vec(&episode.source_context)?;
        let turns = episode
            .steps
            .iter()
            .map(|step| {
                let tool_result_context = serde_json::to_vec(&serde_json::json!({
                    "input_text": step.input_text,
                    "tool_results": step.tool_results,
                    "agent_request_messages": step.agent_request_messages,
                }))?;
                let output_target = if !step.target_tool_calls.is_empty() {
                    serde_json::to_vec(&serde_json::json!({
                        "content": step.target_text,
                        "tool_calls": step.target_tool_calls,
                    }))?
                } else if let (Some(text), Some(call)) = (&step.target_text, &step.target_tool_call)
                {
                    serde_json::to_vec(&serde_json::json!({
                        "content": text,
                        "tool_calls": [{
                            "call_id": call.call_id,
                            "name": call.name,
                            "arguments": call.arguments,
                        }],
                    }))?
                } else if let Some(text) = &step.target_text {
                    text.as_bytes().to_vec()
                } else if let Some(code) = &step.target_code {
                    code.as_bytes().to_vec()
                } else if let Some(patch) = &step.target_patch {
                    serde_json::to_vec(patch)?
                } else if let Some(call) = &step.target_tool_call {
                    serde_json::to_vec(&serde_json::json!({
                        "tool_call": {
                            "call_id": call.call_id,
                            "name": call.name,
                            "arguments": call.arguments,
                        }
                    }))?
                } else {
                    anyhow::bail!("step target missing after validation")
                };
                ensure!(
                    source_context.len() <= 512 * 1024
                        && tool_result_context.len() <= 512 * 1024
                        && output_target.len() <= 16 * 1024,
                    "converted training turn exceeds trainer input bounds"
                );
                Ok(crate::joint_developer_training::DeveloperTurn {
                    source_context: source_context.clone(),
                    objective: episode.objective.clone(),
                    tool_result_context,
                    output_target,
                    praxis_action: step.praxis_action,
                    noesis_candidate_features: step.noesis_candidate_features.clone(),
                    noesis_candidate_label: step.noesis_candidate_label,
                    noesis_control_label: step.noesis_control_label,
                    verification_succeeded: step.verification_succeeded,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        converted.push(crate::joint_developer_training::DeveloperEpisode {
            repository_id: episode.repository.repository_id.clone(),
            outcome_label: match episode.outcome {
                EpisodeOutcome::Success => 0,
                EpisodeOutcome::Partial => 1,
                EpisodeOutcome::Failure => 2,
            },
            turns,
        });
    }
    Ok(converted)
}

/// Compatibility-friendly loader name for callers consuming prepared splits.
pub fn load_dataset(path: &Path) -> Result<Vec<crate::joint_developer_training::DeveloperEpisode>> {
    load_training_episodes(path)
}

fn validate_episode(episode: &Episode, schema_version: u16) -> Result<()> {
    ensure!(valid_token(&episode.episode_id, 128), "invalid episode_id");
    let repository = &episode.repository;
    ensure!(
        valid_token(&repository.repository_id, 256)
            && valid_text(&repository.url, 2048)
            && valid_token(&repository.commit, 128)
            && valid_token(&repository.license, 128)
            && valid_token(&repository.dataset_id, 128)
            && is_sha256(&repository.source_sha256),
        "invalid repository provenance"
    );
    ensure!(
        valid_text(&episode.objective, 64 * 1024),
        "invalid episode objective"
    );
    ensure!(
        !episode.source_context.is_empty() && episode.source_context.len() <= MAX_CONTEXT_FILES,
        "source_context must contain 1..=512 files"
    );
    ensure!(
        !episode.steps.is_empty() && episode.steps.len() <= 64,
        "episode must contain 1..=64 steps"
    );
    ensure!(
        episode.verification_outcomes.len() <= MAX_VERIFICATIONS
            && (!episode.verification_outcomes.is_empty()
                || episode.compiled_verification.is_some()),
        "episode must contain a compiled attestation or tool verification"
    );

    let mut context_paths = BTreeSet::new();
    for source in &episode.source_context {
        ensure!(
            safe_relative_path(&source.path)
                && valid_token(&source.language, 64)
                && !source.content.is_empty()
                && source.content.len() <= 512 * 1024
                && is_sha256(&source.sha256)
                && source.sha256 == sha256(source.content.as_bytes()),
            "invalid source context or source hash"
        );
        if let Some(provenance) = &source.provenance {
            ensure!(
                valid_text(&provenance.source, 2048)
                    && valid_token(&provenance.license, 128)
                    && is_sha256(&provenance.original_sha256)
                    && provenance
                        .acquisition_url_sha256
                        .as_deref()
                        .is_none_or(is_sha256)
                    && provenance
                        .repository_family_id
                        .as_deref()
                        .is_none_or(|family| valid_token(family, 128)),
                "invalid acquired source provenance"
            );
        }
        ensure!(
            context_paths.insert(source.path.as_str()),
            "duplicate source context path"
        );
    }
    let serialized_source_context = serde_json::to_vec(&episode.source_context)?;
    ensure!(
        serialized_source_context.len() <= MAX_TURN_CONTEXT_BYTES,
        "serialized source context exceeds joint trainer's 64 KiB turn limit"
    );
    let mut call_ids = BTreeSet::new();
    let mut result_ids = BTreeSet::new();
    for step in &episode.steps {
        ensure!(
            valid_token(&step.step_id, 128)
                && (step.input_text.is_empty() || valid_text(&step.input_text, 256 * 1024))
                && (!step.input_text.is_empty() || !step.agent_request_messages.is_empty())
                && step.tool_results.len() <= 64
                && step.agent_request_messages.len() <= 64,
            "invalid episode step"
        );
        let target_count = usize::from(step.target_text.is_some())
            + usize::from(step.target_code.is_some())
            + usize::from(step.target_patch.is_some())
            + usize::from(step.target_tool_call.is_some())
            + usize::from(!step.target_tool_calls.is_empty());
        ensure!(
            target_count >= 1
                && (step.target_code.is_none() && step.target_patch.is_none() || target_count == 1)
                && !(step.target_tool_call.is_some() && !step.target_tool_calls.is_empty()),
            "each step must have one output target, except assistant text may accompany calls"
        );
        ensure!(
            step.praxis_action.is_none_or(|action| action <= 255)
                && step
                    .noesis_candidate_features
                    .as_ref()
                    .is_none_or(|features| {
                        features.len() <= 4096 && features.iter().all(|feature| feature.is_finite())
                    })
                && step
                    .noesis_candidate_label
                    .is_none_or(|label| label <= 4095)
                && step.noesis_control_label.is_none_or(|label| label < 5)
                && (step.noesis_candidate_features.is_some()
                    == step.noesis_candidate_label.is_some()),
            "invalid cognitive training labels"
        );
        if schema_version < 3 {
            ensure!(
                step.praxis_action.is_some()
                    && step.noesis_candidate_features.is_some()
                    && step.noesis_candidate_label.is_some()
                    && step.noesis_control_label.is_some()
                    && step.verification_succeeded.is_some(),
                "episode schema versions 1 and 2 require complete cognitive labels"
            );
        }
        if let Some(text) = &step.target_text {
            ensure!(
                (!text.is_empty() || !step.target_tool_calls.is_empty()) && text.len() <= 16 * 1024,
                "invalid text target"
            );
        }
        if let Some(code) = &step.target_code {
            ensure!(
                !code.is_empty() && code.len() <= 16 * 1024,
                "invalid code target"
            );
        }
        if let Some(patch) = &step.target_patch {
            validate_patch(patch)?;
            ensure!(
                serde_json::to_vec(patch)?.len() <= 16 * 1024,
                "patch target exceeds joint trainer's 16 KiB limit"
            );
        }
        if let Some(call) = &step.target_tool_call {
            ensure!(
                valid_token(&call.call_id, 128) && valid_token(&call.name, 128),
                "invalid tool call identity"
            );
            ensure!(
                call_ids.insert(call.call_id.as_str()),
                "duplicate tool call id"
            );
            validate_json_value(&call.arguments)?;
            ensure!(
                serde_json::to_vec(call)?.len() <= 16 * 1024,
                "tool-call target exceeds joint trainer's 16 KiB limit"
            );
        }
        for call in &step.target_tool_calls {
            ensure!(
                valid_token(&call.call_id, 128)
                    && valid_token(&call.name, 128)
                    && call_ids.insert(call.call_id.as_str()),
                "invalid or duplicate tool call identity"
            );
            validate_json_value(&call.arguments)?;
            ensure!(
                serde_json::to_vec(call)?.len() <= 16 * 1024,
                "tool-call target exceeds joint trainer's 16 KiB limit"
            );
        }
        for message in &step.agent_request_messages {
            ensure!(
                message.content.len() <= 32_000
                    && !message.content.contains('\0')
                    && match message.role.as_str() {
                        "user" =>
                            message.tool_call_id.is_none() && message.provenance == "client_input",
                        "tool" =>
                            message.tool_call_id.is_some()
                                && message.provenance == "client_reported_tool_result",
                        _ => false,
                    },
                "invalid retained agent request message"
            );
        }
        if let Some(provenance) = &step.agent_trace_provenance {
            ensure!(
                valid_token(&provenance.session_id, 128)
                    && (1..=64).contains(&provenance.generation)
                    && is_sha256(&provenance.envelope_sha256),
                "invalid agent trace provenance"
            );
        }
        for result in &step.tool_results {
            ensure!(
                call_ids.contains(result.call_id.as_str()),
                "tool result does not correlate to a prior episode tool call"
            );
            ensure!(
                result_ids.insert(result.call_id.as_str()),
                "duplicate tool result call_id"
            );
            validate_json_value(&result.content)?;
            ensure!(
                result
                    .provenance
                    .as_deref()
                    .is_none_or(|value| value == "client_reported_tool_result"),
                "unsupported tool-result provenance"
            );
        }
        let serialized_tool_feedback = serde_json::to_vec(&serde_json::json!({
            "input_text": step.input_text,
            "tool_results": step.tool_results,
            "agent_request_messages": step.agent_request_messages,
        }))?;
        ensure!(
            serialized_tool_feedback.len() <= MAX_TURN_CONTEXT_BYTES,
            "tool feedback exceeds joint trainer's 64 KiB limit"
        );
        ensure!(
            compose_native_turn_context(
                &serialized_source_context,
                &episode.objective,
                &serialized_tool_feedback,
            )
            .len()
                <= MAX_TURN_CONTEXT_BYTES,
            "composed source/objective/tool context exceeds native inference limit"
        );
    }
    let mut verified_call_ids = BTreeSet::new();
    for verification in &episode.verification_outcomes {
        ensure!(
            call_ids.contains(verification.call_id.as_str())
                && result_ids.contains(verification.call_id.as_str())
                && valid_token(&verification.checker, 128)
                && verification.details.len() <= 64 * 1024,
            "verification outcome must reference a completed tool call"
        );
        ensure!(
            verified_call_ids.insert(verification.call_id.as_str()),
            "each tool call may have only one verification outcome"
        );
    }
    let verification_by_call = episode
        .verification_outcomes
        .iter()
        .map(|outcome| (outcome.call_id.as_str(), outcome.passed))
        .collect::<BTreeMap<_, _>>();
    for step in &episode.steps {
        let expected = step.tool_results.iter().any(|result| {
            verification_by_call
                .get(result.call_id.as_str())
                .is_some_and(|passed| *passed)
        });
        let compiled_verified = episode
            .compiled_verification
            .as_ref()
            .is_some_and(|compiled| {
                compiled.final_step_id == step.step_id
                    && compiled_target_bytes(step, &compiled.final_target_kind)
                        .is_some_and(|bytes| sha256(bytes) == compiled.result_sha256)
            });
        let known_verification = expected || compiled_verified;
        if let Some(label) = step.verification_succeeded {
            ensure!(
                label == known_verification,
                "verification label must match correlated verification evidence"
            );
        } else {
            ensure!(
                !known_verification,
                "known compiled or tool verification must not be dropped"
            );
        }
    }
    if let Some(compiled) = &episode.compiled_verification {
        ensure!(
            episode.steps.last().is_some_and(|step| {
                step.step_id == compiled.final_step_id
                    && compiled_target_bytes(step, &compiled.final_target_kind)
                        .is_some_and(|bytes| sha256(bytes) == compiled.result_sha256)
            }) && matches!(
                compiled.final_target_kind.as_str(),
                "text" | "code" | "patch"
            ) && valid_token(&compiled.checker, 128)
                && compiled
                    .criterion
                    .as_deref()
                    .is_none_or(|value| valid_token(value, 128))
                && is_sha256(&compiled.result_sha256)
                && is_sha256(&compiled.verification_event_sha256),
            "compiled checker attestation is not bound to the exact final assistant completion"
        );
    }
    let encoded = serde_json::to_vec(episode)?;
    ensure!(encoded.len() <= MAX_EPISODE_BYTES, "episode exceeds 2 MiB");
    Ok(())
}

fn compiled_target_bytes<'a>(step: &'a EpisodeStep, kind: &str) -> Option<&'a [u8]> {
    match kind {
        "text" => step.target_text.as_deref().map(str::as_bytes),
        "code" => step.target_code.as_deref().map(str::as_bytes),
        "patch" => step
            .target_patch
            .as_ref()
            .map(|patch| patch.unified_diff.as_bytes()),
        _ => None,
    }
}

fn validate_patch(patch: &CodePatch) -> Result<()> {
    ensure!(
        safe_relative_path(&patch.path)
            && !patch.unified_diff.is_empty()
            && patch.unified_diff.len() <= 512 * 1024,
        "invalid patch"
    );
    Ok(())
}

fn validate_json_value(value: &Value) -> Result<()> {
    let bytes = serde_json::to_vec(value)?;
    ensure!(bytes.len() <= 512 * 1024, "tool payload exceeds 512 KiB");
    Ok(())
}

fn validate_fractions(train: f64, validation: f64) -> Result<()> {
    ensure!(
        train.is_finite()
            && validation.is_finite()
            && train > 0.0
            && validation > 0.0
            && train + validation < 1.0,
        "fractions must be finite, positive, and leave a positive test fraction"
    );
    Ok(())
}

fn split_counts(
    repositories: usize,
    train_fraction: f64,
    validation_fraction: f64,
) -> (usize, usize, usize) {
    let mut train = (repositories as f64 * train_fraction).round() as usize;
    let mut validation = (repositories as f64 * validation_fraction).round() as usize;
    train = train.clamp(1, repositories - 2);
    validation = validation.clamp(1, repositories - train - 1);
    let test = repositories - train - validation;
    (train, validation, test)
}

fn valid_text(value: &str, max_bytes: usize) -> bool {
    !value.trim().is_empty() && value.len() <= max_bytes && !value.contains('\0')
}

fn valid_token(value: &str, max_bytes: usize) -> bool {
    valid_text(value, max_bytes)
        && value
            .chars()
            .all(|character| character.is_ascii_alphanumeric() || "._:/@+-".contains(character))
}

fn safe_relative_path(path: &str) -> bool {
    !path.is_empty()
        && path.len() <= 1024
        && !path.starts_with('/')
        && !path.contains('\\')
        && path
            .split('/')
            .all(|segment| !segment.is_empty() && segment != "." && segment != "..")
}

fn is_sha256(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn read_bounded(path: &Path, max_bytes: usize) -> Result<Vec<u8>> {
    let file = fs::File::open(path)?;
    let mut bytes = Vec::new();
    file.take(u64::try_from(max_bytes)?.saturating_add(1))
        .read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() <= max_bytes,
        "{} exceeds byte limit",
        path.display()
    );
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn episode(id: &str, repository_id: &str) -> Episode {
        let source = "fn main() {}";
        Episode {
            episode_id: id.into(),
            repository: RepositoryProvenance {
                repository_id: repository_id.into(),
                url: format!("https://example.test/{repository_id}"),
                commit: "deadbeef".into(),
                license: "MIT".into(),
                source_sha256: "a".repeat(64),
                dataset_id: "fixture-v1".into(),
            },
            objective: "Add a small function".into(),
            source_context: vec![SourceFile {
                path: "src/main.rs".into(),
                language: "rust".into(),
                content: source.into(),
                sha256: sha256(source.as_bytes()),
                provenance: None,
            }],
            steps: vec![
                EpisodeStep {
                    step_id: "step-1".into(),
                    input_text: "Add a function".into(),
                    agent_request_messages: vec![],
                    agent_trace_provenance: None,
                    tool_results: vec![],
                    target_text: None,
                    target_code: None,
                    target_patch: Some(CodePatch {
                        path: "src/main.rs".into(),
                        unified_diff: "--- a/src/main.rs\n+++ b/src/main.rs\n".into(),
                    }),
                    target_tool_call: None,
                    target_tool_calls: vec![],
                    praxis_action: Some(0),
                    noesis_candidate_features: Some(vec![0.0, 1.0]),
                    noesis_candidate_label: Some(0),
                    noesis_control_label: Some(0),
                    verification_succeeded: Some(false),
                },
                EpisodeStep {
                    step_id: "step-2".into(),
                    input_text: "Run the tests".into(),
                    agent_request_messages: vec![],
                    agent_trace_provenance: None,
                    tool_results: vec![],
                    target_text: None,
                    target_code: None,
                    target_patch: None,
                    target_tool_call: Some(ToolCall {
                        call_id: "call-1".into(),
                        name: "cargo_test".into(),
                        arguments: serde_json::json!({"package":"demo"}),
                    }),
                    target_tool_calls: vec![],
                    praxis_action: Some(1),
                    noesis_candidate_features: Some(vec![0.5, 0.2]),
                    noesis_candidate_label: Some(1),
                    noesis_control_label: Some(0),
                    verification_succeeded: Some(false),
                },
                EpisodeStep {
                    step_id: "step-3".into(),
                    input_text: "Continue with test result".into(),
                    agent_request_messages: vec![],
                    agent_trace_provenance: None,
                    tool_results: vec![ToolResult {
                        call_id: "call-1".into(),
                        content: serde_json::json!({"exit_code":0}),
                        is_error: Some(false),
                        provenance: None,
                    }],
                    target_text: Some("Tests passed; implementation is complete.".into()),
                    target_code: None,
                    target_patch: None,
                    target_tool_call: None,
                    target_tool_calls: vec![],
                    praxis_action: Some(2),
                    noesis_candidate_features: Some(vec![0.5, 0.2]),
                    noesis_candidate_label: Some(1),
                    noesis_control_label: Some(4),
                    verification_succeeded: Some(true),
                },
            ],
            verification_outcomes: vec![VerificationOutcome {
                call_id: "call-1".into(),
                checker: "cargo_test".into(),
                passed: true,
                details: "one test passed".into(),
            }],
            compiled_verification: None,
            outcome: EpisodeOutcome::Success,
        }
    }

    fn dataset() -> Vec<u8> {
        let mut mirror_episode = episode("ep-2", "repo-a");
        mirror_episode.repository.url = "https://mirror.example.test/repo-a".into();
        mirror_episode.repository.commit = "cafebabe".into();
        serde_json::to_vec(&Dataset {
            schema_version: 1,
            episodes: vec![
                episode("ep-1", "repo-a"),
                mirror_episode,
                episode("ep-3", "repo-b"),
                episode("ep-4", "repo-c"),
                episode("ep-5", "repo-d"),
            ],
        })
        .unwrap()
    }

    #[test]
    fn split_is_deterministic_repository_disjoint_and_keeps_episode_evidence() {
        let source = dataset();
        let first = prepare(&source, 42, 0.6, 0.2).unwrap();
        let second = prepare(&source, 42, 0.6, 0.2).unwrap();
        assert_eq!(
            first.datasets.keys().collect::<Vec<_>>(),
            second.datasets.keys().collect::<Vec<_>>()
        );
        for key in first.datasets.keys() {
            assert_eq!(
                serde_json::to_value(&first.datasets[key]).unwrap(),
                serde_json::to_value(&second.datasets[key]).unwrap()
            );
            let persisted_bytes = serde_json::to_vec_pretty(&first.datasets[key]).unwrap();
            assert_eq!(
                first.hashes[key],
                sha256(&persisted_bytes),
                "manifest hash must match the pretty-printed split bytes persisted by the CLIs"
            );
        }
        let repo_splits = first
            .datasets
            .iter()
            .flat_map(|(split, data)| {
                data.episodes
                    .iter()
                    .map(move |episode| (episode.repository.repository_id.as_str(), split.as_str()))
            })
            .fold(
                BTreeMap::<&str, BTreeSet<&str>>::new(),
                |mut acc, (repo, split)| {
                    acc.entry(repo).or_default().insert(split);
                    acc
                },
            );
        assert!(repo_splits.values().all(|splits| splits.len() == 1));
        // Two revisions from the same curated repository family have different
        // URLs and commits; they must remain together despite that variation.
        let family_partition = |episode_id: &str| {
            first
                .datasets
                .iter()
                .find_map(|(split, data)| {
                    data.episodes
                        .iter()
                        .any(|episode| episode.episode_id == episode_id)
                        .then_some(split.as_str())
                })
                .unwrap()
        };
        assert_eq!(family_partition("ep-1"), family_partition("ep-2"));
        let combined = first
            .datasets
            .values()
            .flat_map(|dataset| dataset.episodes.iter())
            .find(|episode| episode.episode_id == "ep-1")
            .unwrap();
        assert_eq!(combined.source_context[0].content, "fn main() {}");
        assert_eq!(combined.objective, "Add a small function");
        assert_eq!(
            combined.steps[0].target_patch.as_ref().unwrap().path,
            "src/main.rs"
        );
        assert_eq!(
            combined.steps[1].target_tool_call.as_ref().unwrap().call_id,
            combined.steps[2].tool_results[0].call_id
        );
        assert_eq!(
            combined.steps[2].tool_results[0].content,
            serde_json::json!({"exit_code": 0})
        );
        assert!(combined.verification_outcomes[0].passed);
        assert_eq!(combined.verification_outcomes[0].details, "one test passed");
    }

    #[test]
    fn loader_preserves_text_and_legacy_single_tool_call_targets() {
        let mut source = episode("mixed-output", "repo-mixed");
        let step = &mut source.steps[1];
        step.target_text = Some("I will run the tests now.".into());

        let bytes = serde_json::to_vec(&Dataset {
            schema_version: 1,
            episodes: vec![source],
        })
        .unwrap();
        let loaded = load_training_episodes_bytes(&bytes).unwrap();
        let output: serde_json::Value =
            serde_json::from_slice(&loaded[0].turns[1].output_target).unwrap();

        assert_eq!(output["content"], "I will run the tests now.");
        assert_eq!(output["tool_calls"].as_array().unwrap().len(), 1);
        assert_eq!(output["tool_calls"][0]["call_id"], "call-1");
        assert_eq!(output["tool_calls"][0]["name"], "cargo_test");
        assert_eq!(
            output["tool_calls"][0]["arguments"],
            serde_json::json!({
                "package": "demo"
            })
        );
    }

    #[test]
    fn rejects_composed_turn_context_above_native_inference_limit() {
        let mut row = episode("oversized-composed-context", "repo-context-limit");
        let source = "s".repeat(40 * 1024);
        row.source_context[0].content = source.clone();
        row.source_context[0].sha256 = sha256(source.as_bytes());
        row.steps[2].tool_results[0].content = serde_json::json!({
            "output": "t".repeat(30 * 1024)
        });
        let bytes = serde_json::to_vec(&Dataset {
            schema_version: 1,
            episodes: vec![row],
        })
        .unwrap();

        let error = load_training_episodes_bytes(&bytes).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("composed source/objective/tool context"),
            "unexpected error: {error:#}"
        );
    }

    #[test]
    fn rejects_tool_feedback_without_correlated_call() {
        let mut data: Dataset = serde_json::from_slice(&dataset()).unwrap();
        data.episodes[0].steps[2].tool_results[0].call_id = "unknown-call".into();
        let bytes = serde_json::to_vec(&data).unwrap();
        assert!(prepare(&bytes, 42, 0.6, 0.2).is_err());
    }

    #[test]
    fn rejects_source_and_patch_paths_that_escape_the_repository() {
        let mut source_escape = episode("source-escape", "repo-safe");
        source_escape.source_context[0].path = "../Cargo.toml".into();
        assert!(validate_episode(&source_escape, 1).is_err());

        let mut patch_escape = episode("patch-escape", "repo-safe");
        patch_escape.steps[0].target_patch.as_mut().unwrap().path = "src/../../outside.rs".into();
        assert!(validate_episode(&patch_escape, 1).is_err());

        let mut absolute_patch = episode("absolute-patch", "repo-safe");
        absolute_patch.steps[0].target_patch.as_mut().unwrap().path = "/tmp/outside.rs".into();
        assert!(validate_episode(&absolute_patch, 1).is_err());
    }

    #[test]
    fn rejects_verification_labels_that_conflict_with_correlated_checker_results() {
        let mut failed_outcome_label = episode("verification-label", "repo-label");
        failed_outcome_label.steps[2].verification_succeeded = Some(false);
        let error = validate_episode(&failed_outcome_label, 1).unwrap_err();
        assert!(error.to_string().contains("verification label must match"));

        let mut contradictory_checker = episode("checker-label", "repo-checker");
        contradictory_checker.verification_outcomes[0].passed = false;
        let error = validate_episode(&contradictory_checker, 1).unwrap_err();
        assert!(error.to_string().contains("verification label must match"));
    }

    #[test]
    fn rejects_conflicting_verification_outcomes_for_one_tool_call() {
        let mut data: Dataset = serde_json::from_slice(&dataset()).unwrap();
        let mut conflicting = data.episodes[0].verification_outcomes[0].clone();
        conflicting.checker = "independent_checker".into();
        conflicting.passed = false;
        data.episodes[0].verification_outcomes.push(conflicting);
        let bytes = serde_json::to_vec(&data).unwrap();
        let error = prepare(&bytes, 42, 0.6, 0.2)
            .err()
            .expect("conflicting verifier outcomes must be rejected");
        assert!(error.to_string().contains("only one verification outcome"));
    }

    #[test]
    fn loader_maps_episode_steps_into_joint_trainer_turns() {
        let bytes = dataset();
        let path = std::env::temp_dir().join(format!("cgf-episodes-{}.json", sha256(&bytes)));
        fs::write(&path, &bytes).unwrap();
        let loaded = load_training_episodes(&path).unwrap();
        fs::remove_file(path).unwrap();
        let repo_a = loaded
            .iter()
            .find(|episode| episode.repository_id == "repo-a")
            .unwrap();
        assert_eq!(repo_a.turns.len(), 3);
        assert!(!repo_a.turns[1].output_target.is_empty());
        assert!(!repo_a.turns[2].tool_result_context.is_empty());
        assert_eq!(repo_a.turns[2].verification_succeeded, Some(true));
        assert_eq!(repo_a.outcome_label, 0);
    }

    #[test]
    fn loader_preserves_partial_and_failure_outcomes_as_supervision() {
        let mut data: Dataset = serde_json::from_slice(&dataset()).unwrap();
        data.episodes[2].outcome = EpisodeOutcome::Partial;
        data.episodes[3].outcome = EpisodeOutcome::Failure;
        let bytes = serde_json::to_vec(&data).unwrap();
        let path = std::env::temp_dir().join(format!("cgf-outcomes-{}.json", sha256(&bytes)));
        fs::write(&path, bytes).unwrap();
        let loaded = load_training_episodes(&path).unwrap();
        fs::remove_file(path).unwrap();

        assert_eq!(
            loaded
                .iter()
                .find(|episode| episode.repository_id == "repo-b")
                .unwrap()
                .outcome_label,
            1
        );
        assert_eq!(
            loaded
                .iter()
                .find(|episode| episode.repository_id == "repo-c")
                .unwrap()
                .outcome_label,
            2
        );
    }

    #[test]
    fn rejects_source_hash_mismatch_and_unknown_fields() {
        let mut data: Dataset = serde_json::from_slice(&dataset()).unwrap();
        data.episodes[0].source_context[0].sha256 = "b".repeat(64);
        assert!(validate_episode(&data.episodes[0], data.schema_version).is_err());
        let unknown = br#"{"schema_version":1,"episodes":[],"training_label":"trusted"}"#;
        assert!(serde_json::from_slice::<Dataset>(unknown).is_err());

        let mut missing_provenance: Value = serde_json::from_slice(&dataset()).unwrap();
        missing_provenance["episodes"][0]["repository"]
            .as_object_mut()
            .unwrap()
            .remove("license");
        assert!(serde_json::from_value::<Dataset>(missing_provenance).is_err());
    }

    #[test]
    fn acquired_source_family_is_preserved_separately_from_curated_repository_identity() {
        let mut item = episode("family-check", "repo-a");
        item.source_context[0].provenance = Some(SourceFileProvenance {
            source: "public docs".into(),
            license: "MIT".into(),
            original_sha256: "b".repeat(64),
            acquisition_url_sha256: None,
            repository_family_id: Some("repo-family.b".into()),
        });
        let result = validate_episode(&item, 3);
        assert!(
            result.is_ok(),
            "unexpected family validation error: {result:?}"
        );
    }

    #[test]
    fn rejects_episode_missing_required_training_evidence() {
        let original: Value = serde_json::from_slice(&dataset()).unwrap();
        for field in [
            "objective",
            "source_context",
            "steps",
            "verification_outcomes",
        ] {
            let mut incomplete = original.clone();
            incomplete["episodes"][0]
                .as_object_mut()
                .unwrap()
                .remove(field);
            let error = prepare(&serde_json::to_vec(&incomplete).unwrap(), 42, 0.6, 0.2)
                .err()
                .expect("episode missing required training evidence must be rejected");
            assert!(
                error.to_string().contains("Parse episode dataset"),
                "missing {field} should fail schema validation: {error:#}"
            );
        }
    }
}
