//! Convert hash-pinned reviewed references and verified task exports to episodes.

use crate::developer_episode::{
    CodePatch, Dataset, Episode, EpisodeOutcome, EpisodeStep, RepositoryProvenance, SourceFile,
    SourceFileProvenance, ToolCall, ToolResult, VerificationOutcome,
};
use anyhow::{ensure, Context, Result};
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
    answer_labels: StepLabels,
    verification_labels: StepLabels,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StepLabels {
    praxis_action: usize,
    noesis_candidate_features: Vec<f32>,
    noesis_candidate_label: usize,
    noesis_control_label: usize,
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
                    }),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let source_context_bytes = serde_json::to_vec(&source_context)?;
        ensure!(
            !source_context.is_empty() && source_context_bytes.len() <= 64 * 1024,
            "Selected source context exceeds the episode input bound"
        );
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
            is_error: false,
        };
        let answer_step = episode_step(
            format!("{}:answer", experience.task_id),
            experience.objective.clone(),
            Vec::new(),
            Some(experience.result.clone()),
            None,
            &binding.answer_labels,
            false,
        );
        let verification_step = episode_step(
            format!("{}:verification", experience.task_id),
            "Submit the result to the recorded compiled verifier".into(),
            vec![verifier_result],
            None,
            Some(checker_tool),
            &binding.verification_labels,
            true,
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
            outcome: EpisodeOutcome::Success,
        });
    }
    let dataset = Dataset {
        schema_version: 1,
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
    labels: &StepLabels,
    verification_succeeded: bool,
) -> EpisodeStep {
    EpisodeStep {
        step_id,
        input_text,
        tool_results,
        target_text,
        target_code: None,
        target_patch: Option::<CodePatch>::None,
        target_tool_call,
        praxis_action: labels.praxis_action,
        noesis_candidate_features: labels.noesis_candidate_features.clone(),
        noesis_candidate_label: labels.noesis_candidate_label,
        noesis_control_label: labels.noesis_control_label,
        verification_succeeded,
    }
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
            && report.reviewer.trim().len() > 0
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
                && report_row.normalized_bytes == document.body.len(),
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
        for labels in [&binding.answer_labels, &binding.verification_labels] {
            ensure!(
                labels.praxis_action <= 255
                    && labels.noesis_candidate_features.len() <= 4096
                    && labels
                        .noesis_candidate_features
                        .iter()
                        .all(|feature| feature.is_finite())
                    && labels.noesis_candidate_label <= 4095
                    && labels.noesis_control_label < 5,
                "Curated cognitive labels are invalid"
            );
        }
    }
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
                let result = format!("[\"a\",\"b\"]");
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
        assert_eq!(converted.provenance.held_out_sources_included, false);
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
            assert_eq!(
                episode.steps[1].target_tool_call.as_ref().unwrap().name,
                "compiled_verifier"
            );
            assert!(episode.steps[1].verification_succeeded);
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
    }
}
