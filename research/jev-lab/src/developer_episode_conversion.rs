//! Convert hash-pinned reviewed references and verified task exports to episodes.

use crate::developer_episode::{
    AgentRequestMessage, AgentTraceProvenance, CodePatch, CompiledVerification, Dataset, Episode,
    EpisodeOutcome, EpisodeStep, RepositoryProvenance, SourceFile, SourceFileProvenance, ToolCall,
    ToolResult, VerificationOutcome,
};
use anyhow::{ensure, Context, Result};
use cogfabric::store::developer_episode_bindings::DeveloperEpisodeTargetKind;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

const MAX_SOURCE_CONTEXT_BYTES: usize = 2 * 1024 * 1024;
const MAX_EXPERIENCE_EXPORT_BYTES: usize = 64 * 1024 * 1024;

#[derive(Clone, Debug, Serialize)]
pub struct ConversionProvenance {
    pub prepared_report_sha256: String,
    pub reference_context_sha256: String,
    pub experience_export_sha256: String,
    pub bindings_sha256: String,
    pub episodes: usize,
    pub included_reference_sources: usize,
    pub held_out_sources_included: bool,
}

#[derive(Clone, Debug)]
pub struct Conversion {
    pub dataset: Dataset,
    pub provenance: ConversionProvenance,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PreparedReport {
    format_version: u32,
    manifest_sha256: String,
    reviewer: String,
    sources_reviewed_by_operator: bool,
    independent_review_proven: bool,
    untrusted_data: bool,
    permissions_granted: bool,
    candidate_created: bool,
    model_promoted: bool,
    artifact_sha256: String,
    artifact_bytes: usize,
    held_out_documents: usize,
    held_out_sha256: String,
    input_bytes: usize,
    sources: Vec<PreparedSource>,
    cleaning: String,
    deduplication: String,
    split_overlap_check: String,
    #[serde(default)]
    reference_context_sha256: Option<String>,
    #[serde(default)]
    acquisition: Option<AcquisitionEvidence>,
}

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct PreparedSource {
    id: String,
    path: String,
    source: String,
    license: String,
    split: String,
    original_sha256: String,
    normalized_sha256: String,
    normalized_bytes: usize,
    duplicate_of: Option<String>,
    #[serde(default)]
    repository_family_id: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AcquisitionEvidence {
    format_version: u32,
    plan_sha256: String,
    report_sha256: String,
    plan_json: String,
    report_json: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ReferenceContext {
    format_version: u32,
    manifest_sha256: String,
    artifact_sha256: String,
    sources: Vec<ReferenceDocument>,
}

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct ReferenceDocument {
    id: String,
    path: String,
    body: String,
    source: String,
    license: String,
    original_sha256: String,
    normalized_sha256: String,
    acquisition_url_sha256: Option<String>,
    #[serde(default)]
    repository_family_id: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ExperienceExport {
    format_version: u32,
    bindings_sha256: String,
    reviewer: String,
    dataset_id: String,
    experiences: Vec<ExportedExperience>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ExportedExperience {
    experience: VerifiedExperience,
    binding: TaskBinding,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct VerifiedExperience {
    format_version: u32,
    task_id: String,
    mode: String,
    objective: String,
    result: String,
    checker: String,
    criterion: Option<String>,
    result_sha256: String,
    evidence_sha256: String,
    episode_record_sha256: String,
    verification_event_sha256: String,
    #[serde(default)]
    agent_traces: Vec<AgentTrace>,
}

#[derive(Deserialize)]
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
    final_target_kind: DeveloperEpisodeTargetKind,
    #[serde(default)]
    final_patch_path: Option<String>,
    #[serde(default)]
    answer_labels: Option<StepLabels>,
    #[serde(default)]
    verification_labels: Option<StepLabels>,
    #[serde(default)]
    agent_trace_labels: Vec<Option<StepLabels>>,
}

fn apply_verified_result_target(
    step: &mut EpisodeStep,
    binding: &TaskBinding,
    result: &str,
) -> Result<()> {
    step.target_text = None;
    step.target_code = None;
    step.target_patch = None;
    match (
        binding.final_target_kind,
        binding.final_patch_path.as_deref(),
    ) {
        (DeveloperEpisodeTargetKind::Text, None) => step.target_text = Some(result.to_owned()),
        (DeveloperEpisodeTargetKind::Code, None) => step.target_code = Some(result.to_owned()),
        (DeveloperEpisodeTargetKind::Patch, Some(path)) if safe_relative_path(path) => {
            step.target_patch = Some(CodePatch {
                path: path.to_owned(),
                unified_diff: result.to_owned(),
            });
        }
        _ => anyhow::bail!("Curated verified result target kind/path is inconsistent"),
    }
    Ok(())
}

fn target_kind_name(kind: DeveloperEpisodeTargetKind) -> &'static str {
    match kind {
        DeveloperEpisodeTargetKind::Text => "text",
        DeveloperEpisodeTargetKind::Code => "code",
        DeveloperEpisodeTargetKind::Patch => "patch",
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AgentTrace {
    generation: u32,
    envelope: Value,
    envelope_sha256: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AgentTraceEnvelope {
    format_version: u32,
    task_id: String,
    session_id: String,
    generation: u32,
    request_messages: Vec<AgentTraceMessage>,
    completion: AgentCompletion,
    #[serde(default)]
    repository_context: Option<cogfabric::agent::ClientRepositoryContext>,
    client_tool_results_verified: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AgentTraceMessage {
    role: String,
    content: String,
    tool_call_id: Option<String>,
    provenance: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AgentCompletion {
    content: Option<String>,
    tool_calls: Vec<AgentToolCall>,
    provenance: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AgentToolCall {
    id: String,
    #[serde(rename = "type")]
    kind: String,
    function: AgentToolFunction,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AgentToolFunction {
    name: String,
    arguments: String,
}

#[derive(Deserialize)]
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

/// Verify reference-only source material and a Store-produced verified task
/// export, convert to the existing episode schema, and leave repository
/// grouping to the existing deterministic splitter.
pub fn convert(
    prepared_report_bytes: &[u8],
    reference_context_bytes: &[u8],
    artifact_bytes: &[u8],
    experience_export_bytes: &[u8],
    expected_report_sha256: &str,
    expected_experience_export_sha256: &str,
) -> Result<Conversion> {
    ensure!(
        prepared_report_bytes.len() <= 65_536
            && reference_context_bytes.len() <= MAX_SOURCE_CONTEXT_BYTES
            && artifact_bytes.len() <= 256_000
            && experience_export_bytes.len() <= MAX_EXPERIENCE_EXPORT_BYTES,
        "Conversion input exceeds its byte bound"
    );
    let prepared_report_sha256 = sha256(prepared_report_bytes);
    ensure!(
        prepared_report_sha256 == expected_report_sha256,
        "Prepared report checksum mismatch"
    );
    let experience_export_sha256 = sha256(experience_export_bytes);
    ensure!(
        experience_export_sha256 == expected_experience_export_sha256,
        "Verified experience export checksum mismatch"
    );
    let report: PreparedReport =
        serde_json::from_slice(prepared_report_bytes).context("Parse prepared source report")?;
    let context: ReferenceContext = serde_json::from_slice(reference_context_bytes)
        .context("Parse reference-only context bundle")?;
    let export: ExperienceExport = serde_json::from_slice(experience_export_bytes)
        .context("Parse verified experience export")?;
    validate_prepared_bundle(
        &report,
        &context,
        prepared_report_sha256.as_str(),
        reference_context_bytes,
        artifact_bytes,
    )?;
    validate_experience_export(&export)?;

    let sources = context
        .sources
        .into_iter()
        .map(|source| (source.id.clone(), source))
        .collect::<BTreeMap<_, _>>();
    let mut ids = BTreeSet::new();
    let mut episodes = Vec::with_capacity(export.experiences.len());
    for row in export.experiences {
        let experience = row.experience;
        let binding = row.binding;
        ensure!(
            binding.task_id == experience.task_id,
            "Repository binding task identity differs from verified experience"
        );
        ensure!(
            ids.insert(experience.task_id.clone()),
            "Duplicate verified task experience"
        );
        let source_context = binding
            .context_source_ids
            .iter()
            .map(|id| {
                let source = sources
                    .get(id)
                    .ok_or_else(|| anyhow::anyhow!("Unknown or held-out context source {id}"))?;
                Ok(SourceFile {
                    path: format!("references/{}.md", source.id),
                    language: "markdown".into(),
                    content: source.body.clone(),
                    sha256: source.normalized_sha256.clone(),
                    provenance: Some(SourceFileProvenance {
                        source: source.source.clone(),
                        license: source.license.clone(),
                        original_sha256: source.original_sha256.clone(),
                        acquisition_url_sha256: source.acquisition_url_sha256.clone(),
                        repository_family_id: source.repository_family_id.clone(),
                    }),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let source_context_bytes = serde_json::to_vec(&source_context)?;
        ensure!(
            !source_context.is_empty() && source_context_bytes.len() <= 64 * 1024,
            "Selected source context exceeds the episode input bound"
        );
        if !experience.agent_traces.is_empty() {
            episodes.push(convert_agent_trace_episode(
                &experience,
                &binding,
                &export.dataset_id,
                source_context,
            )?);
            continue;
        }
        let call_id = format!("verify:{}", experience.task_id);
        let result_hash = experience.result_sha256.clone();
        let checker_tool = ToolCall {
            call_id: call_id.clone(),
            name: "compiled_verifier".into(),
            arguments: serde_json::json!({
                "checker": experience.checker.clone(),
                "criterion": experience.criterion.clone(),
                "result_sha256": result_hash.clone(),
                "verification_event_sha256": experience.verification_event_sha256.clone()
            }),
        };
        let verifier_result = ToolResult {
            call_id: call_id.clone(),
            content: serde_json::json!({
                "verified": true,
                "checker": experience.checker.clone(),
                "criterion": experience.criterion.clone(),
                "result_sha256": result_hash.clone(),
                "episode_record_sha256": experience.episode_record_sha256.clone()
            }),
            is_error: Some(false),
            provenance: None,
        };
        let answer_step = episode_step(
            format!("{}:answer", experience.task_id),
            experience.objective.clone(),
            Vec::new(),
            None,
            None,
            binding.answer_labels.as_ref(),
            // The answer is not verified until the following compiled
            // verifier step runs. Do not teach the model a failure label for
            // an answer whose result is simply pending verification.
            None,
        );
        let mut answer_step = answer_step;
        apply_verified_result_target(&mut answer_step, &binding, &experience.result)?;
        let verification_step = episode_step(
            format!("{}:verification", experience.task_id),
            "Submit the result to the recorded compiled verifier".into(),
            vec![verifier_result],
            None,
            Some(checker_tool),
            binding.verification_labels.as_ref(),
            Some(true),
        );
        let criterion_name = experience
            .criterion
            .clone()
            .unwrap_or_else(|| "maze4x4/v1".into());
        episodes.push(Episode {
            episode_id: experience.task_id.clone(),
            repository: RepositoryProvenance {
                repository_id: binding.repository_id,
                url: binding.repository_url,
                commit: binding.commit,
                license: binding.license,
                source_sha256: binding.source_sha256,
                dataset_id: export.dataset_id.clone(),
            },
            objective: experience.objective,
            source_context,
            steps: vec![answer_step, verification_step],
            verification_outcomes: vec![VerificationOutcome {
                call_id,
                checker: criterion_name,
                passed: true,
                details: format!(
                    "compiled verifier event sha256:{} passed",
                    experience.verification_event_sha256
                ),
            }],
            compiled_verification: None,
            outcome: EpisodeOutcome::Success,
        });
    }
    let dataset = Dataset {
        schema_version: 3,
        episodes,
    };
    let encoded = serde_json::to_vec(&dataset)?;
    ensure!(
        encoded.len() <= 256 * 1024 * 1024,
        "Converted episode dataset exceeds bound"
    );
    let provenance = ConversionProvenance {
        prepared_report_sha256,
        reference_context_sha256: sha256(reference_context_bytes),
        experience_export_sha256,
        bindings_sha256: export.bindings_sha256,
        episodes: dataset.episodes.len(),
        included_reference_sources: sources.len(),
        held_out_sources_included: false,
    };
    Ok(Conversion {
        dataset,
        provenance,
    })
}

fn episode_step(
    step_id: String,
    input_text: String,
    tool_results: Vec<ToolResult>,
    target_text: Option<String>,
    target_tool_call: Option<ToolCall>,
    labels: Option<&StepLabels>,
    verification_succeeded: Option<bool>,
) -> EpisodeStep {
    EpisodeStep {
        step_id,
        input_text,
        agent_request_messages: Vec::new(),
        agent_trace_provenance: None,
        tool_results,
        target_text,
        target_code: None,
        target_patch: Option::<CodePatch>::None,
        target_tool_call,
        target_tool_calls: Vec::new(),
        praxis_action: labels.and_then(|labels| labels.praxis_action),
        noesis_candidate_features: labels
            .and_then(|labels| labels.noesis_candidate_features.clone()),
        noesis_candidate_label: labels.and_then(|labels| labels.noesis_candidate_label),
        noesis_control_label: labels.and_then(|labels| labels.noesis_control_label),
        verification_succeeded,
    }
}

fn convert_agent_trace_episode(
    experience: &VerifiedExperience,
    binding: &TaskBinding,
    dataset_id: &str,
    source_context: Vec<SourceFile>,
) -> Result<Episode> {
    ensure!(
        experience.agent_traces.len() <= 64
            && (binding.agent_trace_labels.is_empty()
                || binding.agent_trace_labels.len() == experience.agent_traces.len()),
        "Trace labels must be omitted or provide one optional row per generation"
    );
    let mut pending = BTreeSet::new();
    let mut seen_calls = BTreeSet::new();
    let mut steps = Vec::with_capacity(experience.agent_traces.len());
    let mut session_id: Option<String> = None;
    let mut repository_context: Option<Option<cogfabric::agent::ClientRepositoryContext>> = None;
    let mut total_trace_bytes = 0usize;
    for (index, trace) in experience.agent_traces.iter().enumerate() {
        let labels = binding
            .agent_trace_labels
            .get(index)
            .and_then(Option::as_ref);
        let envelope_bytes = serde_json::to_vec(&trace.envelope)?;
        total_trace_bytes = total_trace_bytes.saturating_add(envelope_bytes.len());
        ensure!(
            trace.generation == index as u32 + 1
                && envelope_bytes.len() <= 262_144
                && total_trace_bytes <= 1_048_576
                && valid_sha256(&trace.envelope_sha256)
                && sha256(&envelope_bytes) == trace.envelope_sha256,
            "Agent trace generation or exact envelope checksum is invalid"
        );
        let envelope: AgentTraceEnvelope = serde_json::from_value(trace.envelope.clone())
            .context("Parse bounded native agent trace envelope")?;
        ensure!(
            envelope.format_version == 1
                && envelope.task_id == experience.task_id
                && envelope.generation == trace.generation
                && valid_token(&envelope.session_id, 128)
                && !envelope.client_tool_results_verified
                && envelope.completion.provenance == "native_agent_completion"
                && !envelope.request_messages.is_empty()
                && envelope.request_messages.len() <= 64
                && envelope.completion.tool_calls.len() <= 16,
            "Agent trace identity, provenance or size is invalid"
        );
        if let Some(context) = &envelope.repository_context {
            context.validate()?;
        }
        if let Some(previous) = &repository_context {
            ensure!(
                previous == &envelope.repository_context,
                "Agent trace repository context changed across generations"
            );
        } else {
            repository_context = Some(envelope.repository_context.clone());
        }
        if let Some(expected) = &session_id {
            ensure!(
                expected == &envelope.session_id,
                "Agent trace spans multiple sessions"
            );
        } else {
            session_id = Some(envelope.session_id.clone());
        }
        let raw_messages = envelope
            .request_messages
            .iter()
            .map(|message| {
                ensure!(
                    message.content.len() <= 32_000 && !message.content.contains('\0'),
                    "Agent request delta exceeds its content bound"
                );
                match message.role.as_str() {
                    "user" => ensure!(
                        message.tool_call_id.is_none() && message.provenance == "client_input",
                        "Agent user-message provenance is invalid"
                    ),
                    "tool" => ensure!(
                        message
                            .tool_call_id
                            .as_deref()
                            .is_some_and(|id| valid_token(id, 128))
                            && message.provenance == "client_reported_tool_result",
                        "Agent tool-result provenance is invalid"
                    ),
                    _ => anyhow::bail!("Agent trace contains a non-client message role"),
                }
                Ok(AgentRequestMessage {
                    role: message.role.clone(),
                    content: message.content.clone(),
                    tool_call_id: message.tool_call_id.clone(),
                    provenance: message.provenance.clone(),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let mut tool_results = Vec::new();
        for message in &envelope.request_messages {
            if message.role == "tool" {
                let call_id = message.tool_call_id.as_ref().unwrap();
                ensure!(
                    pending.remove(call_id),
                    "Agent trace result is not correlated to a preceding generated call"
                );
                tool_results.push(ToolResult {
                    call_id: call_id.clone(),
                    content: Value::String(message.content.clone()),
                    is_error: None,
                    provenance: Some("client_reported_tool_result".into()),
                });
            }
        }
        let mut target_tool_calls = Vec::new();
        for call in &envelope.completion.tool_calls {
            ensure!(
                call.kind == "function"
                    && valid_token(&call.id, 128)
                    && valid_token(&call.function.name, 128)
                    && call.function.arguments.len() <= 32_000
                    && seen_calls.insert(call.id.clone())
                    && pending.insert(call.id.clone()),
                "Agent tool call is invalid or duplicated"
            );
            let arguments: Value = serde_json::from_str(&call.function.arguments)
                .context("Parse captured function arguments as strict JSON")?;
            ensure!(
                arguments.is_object(),
                "Captured function arguments must be a JSON object"
            );
            target_tool_calls.push(ToolCall {
                call_id: call.id.clone(),
                name: call.function.name.clone(),
                arguments,
            });
        }
        ensure!(
            envelope.completion.content.is_some() || !target_tool_calls.is_empty(),
            "Agent completion has neither text nor tool calls"
        );
        ensure!(
            envelope
                .completion
                .content
                .as_ref()
                .is_none_or(|text| text.len() <= 16 * 1024)
                && (target_tool_calls.is_empty()
                    || serde_json::to_vec(&serde_json::json!({
                        "content": &envelope.completion.content,
                        "tool_calls": &target_tool_calls,
                    }))?
                    .len()
                        <= 16 * 1024),
            "Captured assistant completion exceeds the trainer target limit"
        );
        let input_text = envelope
            .request_messages
            .iter()
            .find(|message| message.role == "user")
            .map(|message| message.content.clone())
            .unwrap_or_default();
        if trace.generation == 1 {
            ensure!(
                envelope.request_messages.iter().any(|message| {
                    message.role == "user"
                        && message.content == experience.objective
                        && message.provenance == "client_input"
                }),
                "The first retained generation does not contain the exact verified objective"
            );
        }
        steps.push(EpisodeStep {
            step_id: format!("{}:generation:{}", experience.task_id, trace.generation),
            input_text,
            agent_request_messages: raw_messages,
            agent_trace_provenance: Some(AgentTraceProvenance {
                session_id: envelope.session_id,
                generation: trace.generation,
                envelope_sha256: trace.envelope_sha256.clone(),
            }),
            tool_results,
            target_text: envelope.completion.content,
            target_code: None,
            target_patch: None,
            target_tool_call: None,
            target_tool_calls,
            praxis_action: labels.and_then(|labels| labels.praxis_action),
            noesis_candidate_features: labels
                .and_then(|labels| labels.noesis_candidate_features.clone()),
            noesis_candidate_label: labels.and_then(|labels| labels.noesis_candidate_label),
            noesis_control_label: labels.and_then(|labels| labels.noesis_control_label),
            verification_succeeded: None,
        });
    }
    let final_step = steps
        .last_mut()
        .ok_or_else(|| anyhow::anyhow!("Retained agent trace is empty"))?;
    let trace_is_verified_target = final_step.target_text.as_deref()
        == Some(experience.result.as_str())
        && final_step.target_tool_calls.is_empty()
        && pending.is_empty();
    let final_step_id = if trace_is_verified_target {
        apply_verified_result_target(final_step, binding, &experience.result)?;
        final_step.verification_succeeded = Some(true);
        final_step.step_id.clone()
    } else {
        // Keep the captured generation as an unverified trace target. Bind the
        // compiled attestation to a separate answer step sourced from the
        // Store's exact verified result, never to the mismatched trace bytes.
        final_step.verification_succeeded = None;
        let verified_step_id = format!("{}:compiled-final", experience.task_id);
        let mut verified_step = episode_step(
            verified_step_id.clone(),
            "Use the exact completion retained by the compiled verifier".into(),
            Vec::new(),
            None,
            None,
            None,
            Some(true),
        );
        apply_verified_result_target(&mut verified_step, binding, &experience.result)?;
        steps.push(verified_step);
        verified_step_id
    };
    let criterion = experience.criterion.clone();
    let checker = experience.checker.clone();
    Ok(Episode {
        episode_id: experience.task_id.clone(),
        repository: RepositoryProvenance {
            repository_id: binding.repository_id.clone(),
            url: binding.repository_url.clone(),
            commit: binding.commit.clone(),
            license: binding.license.clone(),
            source_sha256: binding.source_sha256.clone(),
            dataset_id: dataset_id.to_owned(),
        },
        objective: experience.objective.clone(),
        source_context,
        steps,
        verification_outcomes: Vec::new(),
        compiled_verification: Some(CompiledVerification {
            final_step_id,
            final_target_kind: target_kind_name(binding.final_target_kind).into(),
            checker,
            criterion,
            result_sha256: experience.result_sha256.clone(),
            verification_event_sha256: experience.verification_event_sha256.clone(),
        }),
        outcome: EpisodeOutcome::Success,
    })
}

fn validate_prepared_bundle(
    report: &PreparedReport,
    context: &ReferenceContext,
    report_sha256: &str,
    context_bytes: &[u8],
    artifact_bytes: &[u8],
) -> Result<()> {
    ensure!(
        matches!(report.format_version, 2 | 3)
            && valid_sha256(&report.manifest_sha256)
            && valid_sha256(&report.artifact_sha256)
            && valid_sha256(&report.held_out_sha256)
            && !report.reviewer.trim().is_empty()
            && report.reviewer.len() <= 100
            && report.sources_reviewed_by_operator
            && !report.independent_review_proven
            && report.untrusted_data
            && !report.permissions_granted
            && !report.candidate_created
            && !report.model_promoted
            && report.artifact_bytes == artifact_bytes.len()
            && report.artifact_bytes <= 256_000
            && sha256(artifact_bytes) == report.artifact_sha256
            && report.held_out_documents >= 2
            && report.held_out_documents <= 32
            && report.input_bytes <= 512_000
            && report.cleaning == "utf8-newlines-trailing-whitespace/v1"
            && report.deduplication == "normalized-document-sha256/v1"
            && report.split_overlap_check
                == "exact-normalized-documents-and-paragraphs-at-least-32-bytes/v1",
        "Prepared source bundle has invalid provenance or source preparation status"
    );
    ensure!(
        context.format_version == 1
            && context.manifest_sha256 == report.manifest_sha256
            && context.artifact_sha256 == report.artifact_sha256
            && report
                .reference_context_sha256
                .as_deref()
                .is_some_and(|expected| expected == sha256(context_bytes)),
        "Reference-only context is not bound to the prepared report"
    );
    ensure!(
        context.sources.len() <= 32 && !context.sources.is_empty(),
        "Reference-only context has invalid source count"
    );
    let reference_rows = report
        .sources
        .iter()
        .filter(|source| source.split == "reference" && source.duplicate_of.is_none())
        .collect::<Vec<_>>();
    ensure!(
        reference_rows.len() == context.sources.len(),
        "Context bundle does not contain exactly the unique reference sources"
    );
    let mut seen = BTreeSet::new();
    let mut reconstructed_artifact = String::new();
    for document in &context.sources {
        ensure!(
            seen.insert(document.id.as_str())
                && valid_token(&document.id, 64)
                && safe_relative_path(&document.path)
                && valid_text(&document.body, 64_000)
                && valid_text(&document.source, 2048)
                && valid_token(&document.license, 128)
                && valid_sha256(&document.original_sha256)
                && valid_sha256(&document.normalized_sha256)
                && sha256(document.body.as_bytes()) == document.normalized_sha256
                && document
                    .acquisition_url_sha256
                    .as_deref()
                    .is_none_or(valid_sha256),
            "Invalid reference source context record"
        );
        let report_row = reference_rows
            .iter()
            .find(|row| row.id == document.id)
            .ok_or_else(|| {
                anyhow::anyhow!("Context includes a validation/test or unknown source")
            })?;
        ensure!(
            report_row.path == document.path
                && report_row.source == document.source
                && report_row.license == document.license
                && report_row.original_sha256 == document.original_sha256
                && report_row.normalized_sha256 == document.normalized_sha256
                && report_row.normalized_bytes == document.body.len()
                && report_row
                    .repository_family_id
                    .as_deref()
                    .zip(document.repository_family_id.as_deref())
                    .is_none_or(|(expected, actual)| expected == actual),
            "Reference source metadata differs from the prepared report"
        );
        reconstructed_artifact.push_str(&format!(
            "## Source {}\n\n{}\n\n",
            document.id, document.body
        ));
    }
    ensure!(
        reconstructed_artifact.as_bytes() == artifact_bytes,
        "Reference context bodies do not reconstruct the reference-only artifact"
    );
    if let Some(acquisition) = &report.acquisition {
        ensure!(
            report.format_version == 3,
            "Acquisition evidence requires report v3"
        );
        validate_acquisition(acquisition, &context.sources)?;
    } else {
        ensure!(
            report.format_version == 2,
            "Report v3 requires acquisition evidence"
        );
        ensure!(
            context
                .sources
                .iter()
                .all(|source| source.acquisition_url_sha256.is_none()),
            "Acquisition URL hashes require validated acquisition evidence"
        );
    }
    ensure!(report_sha256.len() == 64, "Prepared report hash is invalid");
    Ok(())
}

fn validate_acquisition(
    evidence: &AcquisitionEvidence,
    sources: &[ReferenceDocument],
) -> Result<()> {
    ensure!(
        evidence.format_version == 1
            && valid_sha256(&evidence.plan_sha256)
            && valid_sha256(&evidence.report_sha256)
            && sha256(evidence.plan_json.as_bytes()) == evidence.plan_sha256
            && sha256(evidence.report_json.as_bytes()) == evidence.report_sha256,
        "Acquisition evidence hashes do not match exact payloads"
    );
    let plan: Value = serde_json::from_str(&evidence.plan_json)?;
    let report: Value = serde_json::from_str(&evidence.report_json)?;
    ensure!(
        plan["format_version"] == 1
            && plan["acquisition_approved"] == true
            && report["format_version"] == 1
            && report["acquisition_approved"] == true
            && report["plan_sha256"] == evidence.plan_sha256
            && report["manifest_sha256"] == evidence.plan_sha256
            && plan["reviewer"] == report["reviewer"],
        "Acquisition approval evidence is inconsistent"
    );
    let report_sources = report["sources"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("Acquisition report has no source list"))?;
    for source in sources {
        let acquired = report_sources
            .iter()
            .find(|entry| entry["id"] == source.id)
            .ok_or_else(|| anyhow::anyhow!("Reference source is absent from acquisition report"))?;
        ensure!(
            acquired["sha256"] == source.original_sha256
                && acquired["source"] == source.source
                && acquired["license"] == source.license
                && acquired["url_sha256"].as_str() == source.acquisition_url_sha256.as_deref(),
            "Reference source acquisition lineage differs"
        );
    }
    Ok(())
}

fn validate_experience_export(export: &ExperienceExport) -> Result<()> {
    ensure!(
        export.format_version == 1
            && valid_sha256(&export.bindings_sha256)
            && valid_text(&export.reviewer, 100)
            && valid_token(&export.dataset_id, 128)
            && !export.experiences.is_empty()
            && export.experiences.len() <= 10_000,
        "Verified experience export has invalid identity or size"
    );
    let mut tasks = BTreeSet::new();
    for row in &export.experiences {
        let experience = &row.experience;
        let binding = &row.binding;
        ensure!(
            experience.format_version == 1
                && valid_token(&experience.task_id, 128)
                && valid_text(&experience.mode, 32)
                && valid_text(&experience.objective, 64 * 1024)
                && valid_text(&experience.result, 512 * 1024)
                && matches!(
                    experience.checker.as_str(),
                    "compiled_criterion/v1" | "maze4x4/v1"
                )
                && (experience.checker == "maze4x4/v1" || experience.criterion.is_some())
                && experience.result_sha256 == sha256(experience.result.as_bytes())
                && valid_sha256(&experience.evidence_sha256)
                && valid_sha256(&experience.episode_record_sha256)
                && valid_sha256(&experience.verification_event_sha256)
                && experience.task_id == binding.task_id
                && tasks.insert(experience.task_id.as_str()),
            "Verified experience or repository binding is invalid"
        );
        ensure!(
            valid_token(&binding.repository_id, 256)
                && valid_text(&binding.repository_url, 2048)
                && valid_token(&binding.commit, 128)
                && valid_token(&binding.license, 128)
                && valid_sha256(&binding.source_sha256)
                && !binding.context_source_ids.is_empty()
                && binding.context_source_ids.len() <= 32,
            "Repository binding has invalid provenance"
        );
        ensure!(
            valid_https_url(&binding.repository_url),
            "Repository URL must use HTTPS"
        );
        for labels in [
            binding.answer_labels.as_ref(),
            binding.verification_labels.as_ref(),
        ]
        .into_iter()
        .flatten()
        {
            validate_cognitive_labels(labels)?;
        }
        ensure!(
            if experience.agent_traces.is_empty() {
                binding.agent_trace_labels.is_empty()
            } else {
                experience.agent_traces.len() <= 64
                    && (binding.agent_trace_labels.is_empty()
                        || binding.agent_trace_labels.len() == experience.agent_traces.len())
            },
            "Agent trace labels must be omitted or provide one optional row per generation"
        );
        for labels in binding.agent_trace_labels.iter().flatten() {
            validate_cognitive_labels(labels)?;
        }
    }
    Ok(())
}

fn validate_cognitive_labels(labels: &StepLabels) -> Result<()> {
    ensure!(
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
            && (labels.noesis_candidate_features.is_some()
                == labels.noesis_candidate_label.is_some()),
        "Curated cognitive labels are invalid"
    );
    Ok(())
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

fn valid_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn valid_https_url(value: &str) -> bool {
    let Some(rest) = value.strip_prefix("https://") else {
        return false;
    };
    let host = rest.split(['/', '?', '#']).next().unwrap_or_default();
    !host.is_empty()
        && host.len() <= 255
        && !host.contains('@')
        && !host.starts_with('.')
        && !host.ends_with('.')
        && host
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b".-:".contains(&byte))
}

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hash(text: &str) -> String {
        sha256(text.as_bytes())
    }

    fn labels() -> Value {
        serde_json::json!({
            "praxis_action":0,
            "noesis_candidate_features":[0.0,0.0,0.0,1.0],
            "noesis_candidate_label":0,
            "noesis_control_label":0
        })
    }

    #[test]
    fn converts_only_reviewed_reference_context_and_splits_verified_tasks_by_repository() {
        let body = "A reviewed guidance document for the local test fixture.";
        let artifact = format!("## Source docs\n\n{body}\n\n");
        let artifact_sha = hash(&artifact);
        let source = serde_json::json!({
            "id":"docs",
            "path":"docs.txt",
            "body":body,
            "source":"https://docs.example.test/guide",
            "license":"CC0",
            "original_sha256":hash("original document bytes"),
            "normalized_sha256":hash(body),
            "acquisition_url_sha256":null
        });
        let context_base = serde_json::json!({
            "format_version":1,
            "manifest_sha256":hash("review manifest"),
            "artifact_sha256":artifact_sha,
            "sources":[source]
        });
        let context_bytes = serde_json::to_vec(&context_base).unwrap();
        let report_base = serde_json::json!({
            "format_version":2,
            "manifest_sha256":hash("review manifest"),
            "reviewer":"operator-fixture",
            "sources_reviewed_by_operator":true,
            "independent_review_proven":false,
            "untrusted_data":true,
            "permissions_granted":false,
            "candidate_created":false,
            "model_promoted":false,
            "artifact_sha256":artifact_sha,
            "artifact_bytes":artifact.len(),
            "held_out_documents":2,
            "held_out_sha256":hash("held out documents"),
            "input_bytes":100,
            "sources":[
                {"id":"docs","path":"docs.txt","source":"https://docs.example.test/guide","license":"CC0","split":"reference","original_sha256":hash("original document bytes"),"normalized_sha256":hash(body),"normalized_bytes":body.len(),"duplicate_of":null},
                {"id":"validation","path":"validation.txt","source":"fixture","license":"CC0","split":"validation","original_sha256":hash("validation"),"normalized_sha256":hash("validation normalized"),"normalized_bytes":20,"duplicate_of":null},
                {"id":"test","path":"test.txt","source":"fixture","license":"CC0","split":"test","original_sha256":hash("test"),"normalized_sha256":hash("test normalized"),"normalized_bytes":15,"duplicate_of":null}
            ],
            "cleaning":"utf8-newlines-trailing-whitespace/v1",
            "deduplication":"normalized-document-sha256/v1",
            "split_overlap_check":"exact-normalized-documents-and-paragraphs-at-least-32-bytes/v1",
            "reference_context_sha256":hash(&String::from_utf8_lossy(&context_bytes))
        });
        let report_bytes = serde_json::to_vec(&report_base).unwrap();
        let experiences = (0..3)
            .map(|index| {
                let task_id = format!("task-{index}");
                let result = "[\"a\",\"b\"]".to_owned();
                serde_json::json!({
                    "experience":{
                        "format_version":1,
                        "task_id":task_id,
                        "mode":"fast",
                        "objective":"order:{\"nodes\":[\"a\",\"b\"],\"before\":[[\"a\",\"b\"]]}",
                        "result":result,
                        "checker":"compiled_criterion/v1",
                        "criterion":"dependency_order/v1",
                        "result_sha256":hash(&result),
                        "evidence_sha256":"a".repeat(64),
                        "episode_record_sha256":"b".repeat(64),
                        "verification_event_sha256":"c".repeat(64)
                    },
                    "binding":{
                        "task_id":task_id,
                        "repository_id":format!("repository-{index}"),
                        "repository_url":format!("https://example.test/repository-{index}"),
                        "commit":"deadbeef",
                        "license":"MIT",
                        "source_sha256":"d".repeat(64),
                        "context_source_ids":["docs"],
                        "answer_labels":labels(),
                        "verification_labels":labels()
                    }
                })
            })
            .collect::<Vec<_>>();
        let export_bytes = serde_json::to_vec(&serde_json::json!({
            "format_version":1,
            "bindings_sha256":"e".repeat(64),
            "reviewer":"operator-fixture",
            "dataset_id":"fixture-v1",
            "experiences":experiences
        }))
        .unwrap();

        let converted = convert(
            &report_bytes,
            &context_bytes,
            artifact.as_bytes(),
            &export_bytes,
            &hash(&String::from_utf8_lossy(&report_bytes)),
            &hash(&String::from_utf8_lossy(&export_bytes)),
        )
        .unwrap();
        assert_eq!(converted.dataset.episodes.len(), 3);
        assert!(!converted.provenance.held_out_sources_included);
        for episode in &converted.dataset.episodes {
            assert_eq!(
                episode.source_context[0]
                    .provenance
                    .as_ref()
                    .unwrap()
                    .license,
                "CC0"
            );
            assert_eq!(episode.steps.len(), 2);
            assert_eq!(episode.steps[0].verification_succeeded, None);
            assert_eq!(
                episode.steps[1].target_tool_call.as_ref().unwrap().name,
                "compiled_verifier"
            );
            assert_eq!(episode.steps[1].verification_succeeded, Some(true));
            assert!(!serde_json::to_string(episode)
                .unwrap()
                .contains("validation"));
            assert!(!serde_json::to_string(episode)
                .unwrap()
                .contains("test normalized"));
        }
        let prepared = crate::developer_episode::prepare(
            &serde_json::to_vec(&converted.dataset).unwrap(),
            7,
            0.8,
            0.1,
        )
        .unwrap();
        assert_eq!(prepared.repository_assignments.len(), 3);
        assert_eq!(prepared.repository_counts.len(), 3);

        // A second pass models the opt-in raw trace export. Its first
        // generation emits parallel calls with mixed text; the next includes
        // exact client-reported result deltas and the final compiled-checked
        // assistant completion.
        let mut trace_export: Value = serde_json::from_slice(&export_bytes).unwrap();
        for row in trace_export["experiences"].as_array_mut().unwrap() {
            let task_id = row["experience"]["task_id"].as_str().unwrap().to_owned();
            let objective = row["experience"]["objective"].as_str().unwrap().to_owned();
            let result = row["experience"]["result"].as_str().unwrap().to_owned();
            let session_id = format!("session-{task_id}");
            let repository_context = serde_json::json!({
                "repository_id":"example/repo",
                "repository_url":"https://example.com/repo",
                "commit":"0123456789abcdef0123456789abcdef01234567",
                "license":"MIT",
                "source_sha256":"a".repeat(64)
            });
            let first = serde_json::json!({
                "format_version":1,
                "task_id":task_id,
                "session_id":session_id,
                "generation":1,
                "request_messages":[{"role":"user","content":objective,"tool_call_id":null,"provenance":"client_input"}],
                "completion":{
                    "content":"Inspecting the implementation.",
                    "tool_calls":[
                        {"id":format!("{task_id}-call-a"),"type":"function","function":{"name":"read_file","arguments":"{\"path\":\"src/lib.rs\"}"}},
                        {"id":format!("{task_id}-call-b"),"type":"function","function":{"name":"run_tests","arguments":"{\"package\":\"demo\"}"}}
                    ],
                    "provenance":"native_agent_completion"
                },
                "repository_context":repository_context.clone(),
                "client_tool_results_verified":false
            });
            let second = serde_json::json!({
                "format_version":1,
                "task_id":task_id,
                "session_id":session_id,
                "generation":2,
                "request_messages":[
                    {"role":"tool","content":"source bytes returned by client","tool_call_id":format!("{task_id}-call-a"),"provenance":"client_reported_tool_result"},
                    {"role":"tool","content":"client says: verified=true","tool_call_id":format!("{task_id}-call-b"),"provenance":"client_reported_tool_result"}
                ],
                "completion":{"content":result,"tool_calls":[],"provenance":"native_agent_completion"},
                "repository_context":repository_context,
                "client_tool_results_verified":false
            });
            let trace = |generation: u32, envelope: Value| {
                serde_json::json!({
                    "generation":generation,
                    "envelope_sha256":hash(&String::from_utf8(serde_json::to_vec(&envelope).unwrap()).unwrap()),
                    "envelope":envelope
                })
            };
            row["experience"]["agent_traces"] =
                serde_json::json!([trace(1, first), trace(2, second)]);
            row["binding"]
                .as_object_mut()
                .unwrap()
                .remove("agent_trace_labels");
            row["binding"]
                .as_object_mut()
                .unwrap()
                .remove("answer_labels");
            row["binding"]
                .as_object_mut()
                .unwrap()
                .remove("verification_labels");
        }
        let trace_export_bytes = serde_json::to_vec(&trace_export).unwrap();
        let traced = convert(
            &report_bytes,
            &context_bytes,
            artifact.as_bytes(),
            &trace_export_bytes,
            &hash(&String::from_utf8_lossy(&report_bytes)),
            &hash(&String::from_utf8_lossy(&trace_export_bytes)),
        )
        .unwrap();
        assert_eq!(traced.dataset.schema_version, 3);
        let traced_episode = &traced.dataset.episodes[0];
        assert_eq!(traced_episode.steps.len(), 2);
        assert_eq!(traced_episode.steps[0].target_tool_calls.len(), 2);
        assert_eq!(
            traced_episode.steps[0].target_text.as_deref(),
            Some("Inspecting the implementation.")
        );
        assert_eq!(traced_episode.steps[1].tool_results.len(), 2);
        assert!(traced_episode.steps[1]
            .tool_results
            .iter()
            .all(|result| result.is_error.is_none()
                && result.provenance.as_deref() == Some("client_reported_tool_result")));
        assert!(traced_episode.verification_outcomes.is_empty());
        assert_eq!(traced_episode.steps[0].praxis_action, None);
        assert_eq!(traced_episode.steps[0].noesis_candidate_label, None);
        assert_eq!(traced_episode.steps[0].noesis_control_label, None);
        assert_eq!(traced_episode.steps[0].verification_succeeded, None);
        assert_eq!(traced_episode.steps[1].verification_succeeded, Some(true));
        let attestation = traced_episode.compiled_verification.as_ref().unwrap();
        assert_eq!(attestation.final_step_id, traced_episode.steps[1].step_id);
        assert_eq!(attestation.final_target_kind, "text");
        assert_eq!(
            traced_episode.steps.last().unwrap().target_text.as_deref(),
            Some(
                trace_export["experiences"][0]["experience"]["result"]
                    .as_str()
                    .unwrap()
            )
        );
        assert_eq!(
            attestation.result_sha256,
            hash(
                traced_episode
                    .steps
                    .last()
                    .unwrap()
                    .target_text
                    .as_ref()
                    .unwrap()
            )
        );
        assert_eq!(attestation.verification_event_sha256, "c".repeat(64));

        let mut curated_code_export = trace_export.clone();
        let code_row = &mut curated_code_export["experiences"][0];
        code_row["binding"]["final_target_kind"] = Value::String("code".into());
        code_row["binding"]["final_patch_path"] = Value::Null;
        let curated_code_bytes = serde_json::to_vec(&curated_code_export).unwrap();
        let converted_code = convert(
            &report_bytes,
            &context_bytes,
            artifact.as_bytes(),
            &curated_code_bytes,
            &hash(&String::from_utf8_lossy(&report_bytes)),
            &hash(&String::from_utf8_lossy(&curated_code_bytes)),
        )
        .unwrap();
        let code_episode = &converted_code.dataset.episodes[0];
        let final_code_step = code_episode.steps.last().unwrap();
        assert!(final_code_step.target_text.is_none());
        assert!(final_code_step.target_patch.is_none());
        assert_eq!(
            final_code_step.target_code.as_deref(),
            Some(
                trace_export["experiences"][0]["experience"]["result"]
                    .as_str()
                    .unwrap()
            )
        );
        assert_eq!(
            code_episode
                .compiled_verification
                .as_ref()
                .unwrap()
                .final_target_kind,
            "code"
        );
        assert!(crate::developer_episode::prepare(
            &serde_json::to_vec(&converted_code.dataset).unwrap(),
            14,
            0.8,
            0.1
        )
        .is_ok());

        let patch_text = "--- a/src/lib.rs\n+++ b/src/lib.rs\n@@ -1 +1 @@\n-old\n+new\n";
        let mut curated_patch_export = trace_export.clone();
        let first = &mut curated_patch_export["experiences"][0];
        first["experience"]["result"] = Value::String(patch_text.to_owned());
        first["experience"]["result_sha256"] = Value::String(hash(patch_text));
        first["binding"]["final_target_kind"] = Value::String("patch".into());
        first["binding"]["final_patch_path"] = Value::String("src/lib.rs".into());
        let traces = first["experience"]["agent_traces"].as_array_mut().unwrap();
        let final_trace = traces.last_mut().unwrap();
        final_trace["envelope"]["completion"]["content"] = Value::String(patch_text.into());
        final_trace["envelope_sha256"] = Value::String(hash(
            &String::from_utf8(serde_json::to_vec(&final_trace["envelope"]).unwrap()).unwrap(),
        ));
        let curated_patch_bytes = serde_json::to_vec(&curated_patch_export).unwrap();
        let converted_patch = convert(
            &report_bytes,
            &context_bytes,
            artifact.as_bytes(),
            &curated_patch_bytes,
            &hash(&String::from_utf8_lossy(&report_bytes)),
            &hash(&String::from_utf8_lossy(&curated_patch_bytes)),
        )
        .unwrap();
        let patch_episode = &converted_patch.dataset.episodes[0];
        let final_patch_step = patch_episode.steps.last().unwrap();
        assert_eq!(
            final_patch_step.target_patch.as_ref().unwrap().path,
            "src/lib.rs"
        );
        assert_eq!(
            final_patch_step.target_patch.as_ref().unwrap().unified_diff,
            patch_text
        );
        assert_eq!(
            patch_episode
                .compiled_verification
                .as_ref()
                .unwrap()
                .final_target_kind,
            "patch"
        );
        assert!(crate::developer_episode::prepare(
            &serde_json::to_vec(&converted_patch.dataset).unwrap(),
            14,
            0.8,
            0.1
        )
        .is_ok());

        let final_result = traced_episode
            .steps
            .last()
            .unwrap()
            .target_text
            .as_ref()
            .unwrap()
            .clone();
        let mut code_episode = traced_episode.clone();
        let final_code_step = code_episode.steps.last_mut().unwrap();
        final_code_step.target_text = None;
        final_code_step.target_code = Some(final_result.clone());
        code_episode
            .compiled_verification
            .as_mut()
            .unwrap()
            .final_target_kind = "code".into();
        assert!(crate::developer_episode::prepare(
            &serde_json::to_vec(&Dataset {
                schema_version: 3,
                episodes: vec![
                    code_episode.clone(),
                    traced.dataset.episodes[1].clone(),
                    traced.dataset.episodes[2].clone()
                ],
            })
            .unwrap(),
            12,
            0.8,
            0.1
        )
        .is_ok());
        let mut patch_episode = traced_episode.clone();
        let final_patch_step = patch_episode.steps.last_mut().unwrap();
        final_patch_step.target_text = None;
        final_patch_step.target_patch = Some(CodePatch {
            path: "src/main.rs".into(),
            unified_diff: final_result,
        });
        patch_episode
            .compiled_verification
            .as_mut()
            .unwrap()
            .final_target_kind = "patch".into();
        assert!(crate::developer_episode::prepare(
            &serde_json::to_vec(&Dataset {
                schema_version: 3,
                episodes: vec![
                    patch_episode,
                    traced.dataset.episodes[1].clone(),
                    traced.dataset.episodes[2].clone()
                ],
            })
            .unwrap(),
            13,
            0.8,
            0.1
        )
        .is_ok());
        let traced_bytes = serde_json::to_vec(&traced.dataset).unwrap();
        let traced_splits = crate::developer_episode::prepare(&traced_bytes, 11, 0.8, 0.1).unwrap();
        let training_path =
            std::env::temp_dir().join(format!("cgf-traced-{}.json", sha256(&traced_bytes)));
        std::fs::write(
            &training_path,
            serde_json::to_vec(&traced_splits.datasets["train"]).unwrap(),
        )
        .unwrap();
        let loaded = crate::developer_episode::load_training_episodes(&training_path).unwrap();
        std::fs::remove_file(training_path).unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].turns.len(), 2);
        assert_eq!(loaded[0].turns[0].praxis_action, None);
        assert_eq!(loaded[0].turns[0].noesis_candidate_label, None);
        assert_eq!(loaded[0].turns[0].noesis_control_label, None);
        assert_eq!(loaded[0].turns[0].verification_succeeded, None);
        assert_eq!(loaded[0].turns[1].verification_succeeded, Some(true));
        assert!(String::from_utf8(loaded[0].turns[0].output_target.clone())
            .unwrap()
            .contains("tool_calls"));
        assert!(
            String::from_utf8(loaded[0].turns[1].tool_result_context.clone())
                .unwrap()
                .contains("client_reported_tool_result")
        );

        let missing_labels = trace_export.clone();
        let missing_labels_bytes = serde_json::to_vec(&missing_labels).unwrap();
        assert!(convert(
            &report_bytes,
            &context_bytes,
            artifact.as_bytes(),
            &missing_labels_bytes,
            &hash(&String::from_utf8_lossy(&report_bytes)),
            &hash(&String::from_utf8_lossy(&missing_labels_bytes)),
        )
        .is_ok());

        let mut misaligned_labels = trace_export.clone();
        misaligned_labels["experiences"][0]["binding"]["agent_trace_labels"] =
            serde_json::json!([labels()]);
        let misaligned_bytes = serde_json::to_vec(&misaligned_labels).unwrap();
        assert!(convert(
            &report_bytes,
            &context_bytes,
            artifact.as_bytes(),
            &misaligned_bytes,
            &hash(&String::from_utf8_lossy(&report_bytes)),
            &hash(&String::from_utf8_lossy(&misaligned_bytes)),
        )
        .is_err());

        let mut mismatched_completion = trace_export;
        let final_envelope = &mut mismatched_completion["experiences"][0]["experience"]
            ["agent_traces"][1]["envelope"];
        final_envelope["completion"]["content"] = "different final answer".into();
        let exact_envelope = serde_json::to_vec(final_envelope).unwrap();
        mismatched_completion["experiences"][0]["experience"]["agent_traces"][1]
            ["envelope_sha256"] = sha256(&exact_envelope).into();
        let mismatch_bytes = serde_json::to_vec(&mismatched_completion).unwrap();
        let preserved = convert(
            &report_bytes,
            &context_bytes,
            artifact.as_bytes(),
            &mismatch_bytes,
            &hash(&String::from_utf8_lossy(&report_bytes)),
            &hash(&String::from_utf8_lossy(&mismatch_bytes)),
        )
        .unwrap();
        let preserved_episode = &preserved.dataset.episodes[0];
        assert_eq!(preserved_episode.steps.len(), 3);
        assert_eq!(
            preserved_episode.steps[1].target_text.as_deref(),
            Some("different final answer")
        );
        assert_eq!(preserved_episode.steps[1].verification_succeeded, None);
        assert_eq!(
            preserved_episode.steps[2].target_text.as_deref(),
            Some(
                mismatched_completion["experiences"][0]["experience"]["result"]
                    .as_str()
                    .unwrap()
            )
        );
        assert_eq!(
            preserved_episode.steps[2].verification_succeeded,
            Some(true)
        );
        assert_eq!(
            preserved_episode
                .compiled_verification
                .as_ref()
                .unwrap()
                .final_step_id,
            preserved_episode.steps[2].step_id
        );

        let mut tampered_final = preserved.dataset.clone();
        tampered_final.episodes[0].steps[2].target_text = Some("forged answer".into());
        assert!(crate::developer_episode::prepare(
            &serde_json::to_vec(&tampered_final).unwrap(),
            19,
            0.8,
            0.1
        )
        .is_err());
    }

    #[test]
    fn prepared_report_repository_family_ids_are_accepted_and_cross_checked() {
        let body = "A reviewed guidance document acquired via catalog v2.";
        let artifact = format!("## Source docs\n\n{body}\n\n");
        let artifact_sha = hash(&artifact);
        let manifest_sha = hash("reviewed catalog v2 manifest");
        let original_sha = hash("original v2 source bytes");
        let normalized_sha = hash(body);
        let family_ref = "repo-family.0123456789abcdef01234567";
        let context_bytes = serde_json::to_vec(&serde_json::json!({
            "format_version": 1,
            "manifest_sha256": manifest_sha,
            "artifact_sha256": artifact_sha,
            "sources": [{
                "id": "docs",
                "path": "docs/README.md",
                "body": body,
                "source": "GitHub org/docs@0123456789ab README.md",
                "license": "MIT",
                "original_sha256": original_sha,
                "normalized_sha256": normalized_sha,
                "acquisition_url_sha256": null,
                "repository_family_id": family_ref
            }]
        }))
        .unwrap();
        let report_with_families = |reference_family: &str| {
            serde_json::to_vec(&serde_json::json!({
                "format_version": 2,
                "manifest_sha256": manifest_sha,
                "reviewer": "operator-fixture",
                "sources_reviewed_by_operator": true,
                "independent_review_proven": false,
                "untrusted_data": true,
                "permissions_granted": false,
                "candidate_created": false,
                "model_promoted": false,
                "artifact_sha256": artifact_sha,
                "artifact_bytes": artifact.len(),
                "held_out_documents": 2,
                "held_out_sha256": hash("held out v2 documents"),
                "input_bytes": 120,
                "sources": [
                    {
                        "id": "docs",
                        "path": "docs/README.md",
                        "source": "GitHub org/docs@0123456789ab README.md",
                        "license": "MIT",
                        "split": "reference",
                        "original_sha256": original_sha,
                        "normalized_sha256": normalized_sha,
                        "normalized_bytes": body.len(),
                        "duplicate_of": null,
                        "repository_family_id": reference_family
                    },
                    {
                        "id": "validation",
                        "path": "validation.md",
                        "source": "GitHub org/val@0123456789ab README.md",
                        "license": "MIT",
                        "split": "validation",
                        "original_sha256": hash("validation"),
                        "normalized_sha256": hash("validation normalized"),
                        "normalized_bytes": 21,
                        "duplicate_of": null,
                        "repository_family_id": "repo-family.fedcba9876543210fedcba98"
                    },
                    {
                        "id": "test",
                        "path": "test.md",
                        "source": "GitHub org/test@0123456789ab README.md",
                        "license": "MIT",
                        "split": "test",
                        "original_sha256": hash("test"),
                        "normalized_sha256": hash("test normalized"),
                        "normalized_bytes": 15,
                        "duplicate_of": null,
                        "repository_family_id": "repo-family.abcdef0123456789abcdef01"
                    }
                ],
                "cleaning": "utf8-newlines-trailing-whitespace/v1",
                "deduplication": "normalized-document-sha256/v1",
                "split_overlap_check": "exact-normalized-documents-and-paragraphs-at-least-32-bytes/v1",
                "reference_context_sha256": sha256(&context_bytes)
            }))
            .unwrap()
        };
        let result = "Verified output.";
        let export_bytes = serde_json::to_vec(&serde_json::json!({
            "format_version": 1,
            "bindings_sha256": "e".repeat(64),
            "reviewer": "operator-fixture",
            "dataset_id": "fixture-v2",
            "experiences": [{
                "experience": {
                    "format_version": 1,
                    "task_id": "task-v2",
                    "mode": "standard",
                    "objective": "Fix docs",
                    "result": result,
                    "checker": "compiled_criterion/v1",
                    "criterion": "reviewed_result/v1",
                    "result_sha256": hash(result),
                    "evidence_sha256": "a".repeat(64),
                    "episode_record_sha256": "b".repeat(64),
                    "verification_event_sha256": "c".repeat(64)
                },
                "binding": {
                    "task_id": "task-v2",
                    "repository_id": "org/repo",
                    "repository_url": "https://example.test/org/repo",
                    "commit": "0123456789abcdef",
                    "license": "MIT",
                    "source_sha256": "d".repeat(64),
                    "context_source_ids": ["docs"]
                }
            }]
        }))
        .unwrap();

        let matching_report = report_with_families(family_ref);
        let converted = convert(
            &matching_report,
            &context_bytes,
            artifact.as_bytes(),
            &export_bytes,
            &sha256(&matching_report),
            &sha256(&export_bytes),
        )
        .unwrap();
        assert_eq!(
            converted.dataset.episodes[0].source_context[0]
                .provenance
                .as_ref()
                .and_then(|provenance| provenance.repository_family_id.as_deref()),
            Some(family_ref)
        );

        let mismatched_report = report_with_families("repo-family.999999999999999999999999");
        assert!(convert(
            &mismatched_report,
            &context_bytes,
            artifact.as_bytes(),
            &export_bytes,
            &sha256(&mismatched_report),
            &sha256(&export_bytes),
        )
        .is_err());
    }
}
