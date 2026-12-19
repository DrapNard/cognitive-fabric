//! Immutable curator bindings for verified developer traces and acquired context.
//!
//! Bindings do not create jobs or promote models. They make an experience
//! eligible for a later, separately authorized training handoff only while the
//! compiled verification, trace consent, acquisition report, and selected
//! reference source bytes still match their original pins.

use super::{sha256, Store};
use crate::store::developer_experiences::VerifiedTrainingExperience;
use anyhow::{ensure, Context, Result};
use rusqlite::{params, OptionalExtension};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::PathBuf,
};

const MAX_BINDING_BYTES: usize = 16 * 1024;
const MAX_PREPARED_REPORT_BYTES: usize = 65_536;
const MAX_PREPARED_ARTIFACT_BYTES: usize = 256_000;
const MAX_REFERENCE_CONTEXT_BYTES: usize = 2 * 1024 * 1024;
const MAX_CONTEXT_SOURCES: usize = 32;

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CuratedRepositoryBinding {
    pub repository_id: String,
    pub repository_url: String,
    pub commit: String,
    pub license: String,
    pub source_sha256: String,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CuratedDeveloperEpisodeBinding {
    pub format_version: u16,
    /// Completed task whose verified native trace is being curated.
    pub task_id: String,
    /// Gap-trigger task pinned by the source-acquisition lineage.
    pub acquisition_task_id: String,
    pub acquisition_job_id: String,
    pub reviewer: String,
    pub dataset_id: String,
    pub catalog_sha256: String,
    pub gap_event_id: i64,
    pub gap_checksum: String,
    pub prepared_report_sha256: String,
    pub reference_context_sha256: String,
    pub context_source_ids: Vec<String>,
    pub repository: CuratedRepositoryBinding,
    /// Reviewer-declared representation for the exact compiled-verified result.
    /// The default is omitted from serialization to preserve existing binding hashes.
    #[serde(default, skip_serializing_if = "is_text_target")]
    pub final_target_kind: DeveloperEpisodeTargetKind,
    /// Required only when `final_target_kind` is `patch`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub final_patch_path: Option<String>,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DeveloperEpisodeTargetKind {
    #[default]
    Text,
    Code,
    Patch,
}

fn is_text_target(kind: &DeveloperEpisodeTargetKind) -> bool {
    *kind == DeveloperEpisodeTargetKind::Text
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CuratedReferenceSource {
    pub id: String,
    pub path: String,
    pub body: String,
    pub source: String,
    pub license: String,
    pub original_sha256: String,
    pub normalized_sha256: String,
    pub acquisition_url_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repository_family_id: Option<String>,
}

#[derive(Clone, Debug)]
pub struct EligibleVerifiedDeveloperExperience {
    pub binding_id: String,
    pub binding_sha256: String,
    pub binding: CuratedDeveloperEpisodeBinding,
    pub experience: VerifiedTrainingExperience,
    pub reference_sources: Vec<CuratedReferenceSource>,
    /// Exact pinned bytes for the existing verified-experience converter.
    pub prepared_report_bytes: Vec<u8>,
    /// Exact reviewed artifact bytes bound by the prepared source report.
    pub prepared_artifact_bytes: Vec<u8>,
    pub reference_context_bytes: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct StoredDeveloperEpisodeBinding {
    pub id: String,
    pub binding_sha256: String,
    pub binding: CuratedDeveloperEpisodeBinding,
    pub created: f64,
}

/// Curator-supplied identity and source-selection fields for a binding draft.
/// Store-derived acquisition and verification pins are never accepted here.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DeveloperEpisodeBindingDraftRequest {
    pub task_id: String,
    pub acquisition_job_id: String,
    pub reviewer: String,
    /// Optional dataset identity; omitted values are deterministically derived
    /// from the exact completed task/acquisition pair.
    #[serde(default)]
    pub dataset_id: Option<String>,
    /// Optional exact source subset; an empty selection infers every pinned
    /// reference source carrying the bound repository license.
    #[serde(default)]
    pub context_source_ids: Vec<String>,
    /// Optional curator override. When omitted, the repository identity is
    /// copied from an opted-in client trace as an untrusted claim; final
    /// binding persistence still requires explicit human approval.
    #[serde(default)]
    pub repository: Option<CuratedRepositoryBinding>,
    #[serde(default)]
    pub final_target_kind: DeveloperEpisodeTargetKind,
    #[serde(default)]
    pub final_patch_path: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct EligibleVerifiedDeveloperExperienceCursor {
    pub created: f64,
    pub binding_id: String,
}

#[derive(Clone, Debug)]
pub struct EligibleVerifiedDeveloperExperiencePage {
    pub items: Vec<EligibleVerifiedDeveloperExperience>,
    /// Cursor after the last scanned row, including stale or revoked rows.
    pub next: Option<EligibleVerifiedDeveloperExperienceCursor>,
}

/// Durable progress for one exact reviewed episode-assembly profile. The
/// cursor advances only in the same SQLite transaction that attaches the
/// corresponding immutable training dataset to a queued job.
#[derive(Clone, Debug, Default)]
pub struct DeveloperEpisodeAssemblyWatermarkState {
    pub generation: u32,
    pub cursor: Option<EligibleVerifiedDeveloperExperienceCursor>,
    pub job_ids: BTreeSet<String>,
}

const MAX_BINDING_PAGE: usize = 1024;

impl Store {
    /// Build an unpersisted binding proposal from exact Store-tracked task,
    /// verification, acquisition and source bytes plus curator annotations.
    pub fn propose_curated_developer_episode_binding(
        &self,
        request: DeveloperEpisodeBindingDraftRequest,
    ) -> Result<CuratedDeveloperEpisodeBinding> {
        crate::security::authorize("human-cli", "training.job.manage")?;
        crate::security::authorize("human-cli", "episodic_memory.export_training")?;
        uuid::Uuid::parse_str(&request.task_id)?;
        uuid::Uuid::parse_str(&request.acquisition_job_id)?;
        ensure!(
            !request.reviewer.trim().is_empty()
                && request.reviewer.len() <= 100
                && request
                    .dataset_id
                    .as_ref()
                    .is_none_or(|dataset_id| valid_token(dataset_id, 128)),
            "Developer episode draft reviewer, dataset or source selection is invalid"
        );
        let mut selected_ids = BTreeSet::new();
        ensure!(
            request
                .context_source_ids
                .iter()
                .all(|id| valid_token(id, 64) && selected_ids.insert(id.clone()))
                && request.context_source_ids.len() <= MAX_CONTEXT_SOURCES,
            "Developer episode draft source IDs are invalid or duplicated"
        );
        let experience = self
            .export_verified_training_experience(&request.task_id)?
            .context("Task has no current compiled-verified training experience")?;
        ensure!(
            !experience.agent_traces.is_empty(),
            "Developer episode draft requires an explicitly retained native agent trace"
        );
        let repository = match request.repository {
            Some(repository) => repository,
            None => {
                let context = experience.agent_traces[0]
                    .envelope
                    .get("repository_context")
                    .filter(|value| !value.is_null())
                    .cloned()
                    .context(
                        "Repository metadata must be supplied by the curator or included in the retained agent trace",
                    )?;
                let context: crate::agent::ClientRepositoryContext =
                    serde_json::from_value(context)
                        .context("Parse untrusted repository context from agent trace")?;
                context.validate()?;
                CuratedRepositoryBinding {
                    repository_id: context.repository_id,
                    repository_url: context.repository_url,
                    commit: context.commit,
                    license: context.license,
                    source_sha256: context.source_sha256,
                }
            }
        };
        ensure!(
            valid_token(&repository.repository_id, 256)
                && valid_token(&repository.commit, 128)
                && valid_sha256(&repository.source_sha256),
            "Developer episode draft repository metadata is invalid"
        );
        let repository_url = url::Url::parse(&repository.repository_url)?;
        ensure!(
            repository_url.scheme() == "https" && repository_url.host_str().is_some(),
            "Developer episode draft repository URL must use HTTPS"
        );
        crate::security::validate_provenance(&repository.repository_url, &repository.license)?;
        let acquisition = {
            let db = self.lock()?;
            db.query_row(
                "SELECT task_id,gap_event_id,gap_checksum,catalog_sha256,result_json FROM evolution_acquisition_jobs WHERE id=?1 AND state='succeeded'",
                [&request.acquisition_job_id],
                |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, i64>(1)?,
                        row.get::<_, String>(2)?,
                        row.get::<_, String>(3)?,
                        row.get::<_, String>(4)?,
                    ))
                },
            )?
        };
        let result: Value = crate::strict_json::value(acquisition.4.as_bytes(), 65_536)?;
        let prepared_report_sha256 = result
            .get("prepared_report_sha256")
            .and_then(Value::as_str)
            .context("Successful acquisition has no prepared report digest")?
            .to_owned();
        let reference_context_sha256 = result
            .get("reference_context_sha256")
            .and_then(Value::as_str)
            .context("Successful acquisition has no reference context digest")?
            .to_owned();
        let dataset_id = request.dataset_id.unwrap_or_else(|| {
            let identity = format!("{}:{}", request.task_id, request.acquisition_job_id);
            format!("developer-agent-{}", &sha256(identity.as_bytes())[..24])
        });
        let mut binding = CuratedDeveloperEpisodeBinding {
            format_version: 1,
            task_id: request.task_id,
            acquisition_task_id: acquisition.0,
            acquisition_job_id: request.acquisition_job_id,
            reviewer: request.reviewer,
            dataset_id,
            catalog_sha256: acquisition.3,
            gap_event_id: acquisition.1,
            gap_checksum: acquisition.2,
            prepared_report_sha256,
            reference_context_sha256,
            context_source_ids: request.context_source_ids,
            repository,
            final_target_kind: request.final_target_kind,
            final_patch_path: request.final_patch_path,
        };
        let (_, _, _, _, _, _, _, _, _, sources) = validate_current_acquisition(self, &binding)?;
        if binding.context_source_ids.is_empty() {
            let mut inferred = sources
                .iter()
                .filter(|source| source.license == binding.repository.license)
                .map(|source| source.id.clone())
                .collect::<Vec<_>>();
            inferred.sort();
            ensure!(
                (1..=MAX_CONTEXT_SOURCES).contains(&inferred.len()),
                "Pinned acquisition has no bounded reference-source set matching the repository license; select sources explicitly"
            );
            binding.context_source_ids = inferred;
        }
        validate_binding(&binding)?;
        ensure!(
            selected_ids.iter().all(|selected| {
                sources.iter().any(|source| {
                    source.id.as_str() == selected.as_str()
                        && source.license == binding.repository.license
                })
            }),
            "Selected draft sources must exist in the exact acquired context and share the repository license"
        );
        Ok(binding)
    }

    /// Persist one exact, explicitly approved binding manifest supplied by a
    /// human CLI action. This keeps approval and byte identity checks at the
    /// same boundary as the Store verification used by the assembler.
    pub fn store_reviewed_developer_episode_binding_bytes(
        &self,
        binding_bytes: &[u8],
        expected_sha256: &str,
        human_approve: bool,
    ) -> Result<StoredDeveloperEpisodeBinding> {
        crate::security::authorize("human-cli", "training.job.manage")?;
        ensure!(
            human_approve,
            "Reviewed developer episode binding requires explicit approval"
        );
        ensure!(
            !binding_bytes.is_empty() && binding_bytes.len() <= MAX_BINDING_BYTES,
            "Reviewed developer episode binding exceeds its byte limit"
        );
        ensure!(
            valid_sha256(expected_sha256) && sha256(binding_bytes) == expected_sha256,
            "Reviewed developer episode binding checksum mismatch"
        );
        let binding: CuratedDeveloperEpisodeBinding = serde_json::from_slice(binding_bytes)?;
        self.store_curated_developer_episode_binding(binding)
    }

    /// Read the last committed cohort cursor and distinct queued job identities
    /// for an exact training-template/seed/split profile.
    pub fn developer_episode_assembly_watermark_state(
        &self,
        profile_sha256: &str,
    ) -> Result<DeveloperEpisodeAssemblyWatermarkState> {
        crate::security::authorize("human-cli", "training.job.manage")?;
        ensure!(
            valid_hash(profile_sha256),
            "Episode assembly profile must be lowercase SHA-256"
        );
        let db = self.lock()?;
        let mut statement = db.prepare(
            "SELECT generation,cursor_created,cursor_binding_id,job_id FROM developer_episode_assembly_watermarks WHERE profile_sha256=?1 ORDER BY generation DESC",
        )?;
        let rows = statement
            .query_map([profile_sha256], |row| {
                Ok((
                    row.get::<_, u32>(0)?,
                    row.get::<_, f64>(1)?,
                    row.get::<_, String>(2)?,
                    row.get::<_, String>(3)?,
                ))
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        let mut state = DeveloperEpisodeAssemblyWatermarkState::default();
        if let Some((generation, created, binding_id, _)) = rows.first() {
            state.generation = *generation;
            state.cursor = Some(EligibleVerifiedDeveloperExperienceCursor {
                created: *created,
                binding_id: binding_id.clone(),
            });
        }
        state.job_ids = rows.into_iter().map(|(_, _, _, job_id)| job_id).collect();
        Ok(state)
    }

    /// Persist one exact, operator-reviewed repository/context binding.
    /// Repeating the exact binding is idempotent; conflicting edits require a
    /// new acquisition lineage rather than mutating the old training record.
    pub fn store_curated_developer_episode_binding(
        &self,
        binding: CuratedDeveloperEpisodeBinding,
    ) -> Result<StoredDeveloperEpisodeBinding> {
        crate::security::authorize("human-cli", "training.job.manage")?;
        validate_binding(&binding)?;

        let experience = self
            .export_verified_training_experience(&binding.task_id)?
            .context("Task has no current compiled-verified training experience")?;
        ensure!(
            !experience.agent_traces.is_empty(),
            "Developer training binding requires opt-in retained native traces"
        );
        let (_, _, _, _, _, _, source_report, _, _, reference_sources) =
            validate_current_acquisition(self, &binding)?;
        ensure!(
            sha256(&source_report) == binding.prepared_report_sha256,
            "Prepared source report changed during binding registration"
        );
        let context_ids = reference_sources
            .iter()
            .map(|source| source.id.as_str())
            .collect::<std::collections::BTreeSet<_>>();
        ensure!(
            binding
                .context_source_ids
                .iter()
                .all(|id| context_ids.contains(id.as_str())),
            "Curated binding selects a missing or held-out source"
        );
        ensure!(
            reference_sources
                .iter()
                .filter(|source| binding.context_source_ids.contains(&source.id))
                .all(|source| source.license == binding.repository.license),
            "Curated repository license does not match the selected source report"
        );

        let binding_json = serde_json::to_vec(&binding)?;
        ensure!(
            binding_json.len() <= MAX_BINDING_BYTES,
            "Curated developer episode binding exceeds its byte limit"
        );
        let binding_sha256 = sha256(&binding_json);
        let mut connection = self.lock()?;
        let tx = connection.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        if let Some((id, existing_json, existing_sha256)) = tx
            .query_row(
                "SELECT id,binding_json,binding_sha256 FROM developer_episode_bindings WHERE task_id=?1 AND acquisition_job_id=?2",
                params![binding.task_id, binding.acquisition_job_id],
                |row| Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?, row.get::<_, String>(2)?)),
            )
            .optional()?
        {
            ensure!(
                existing_sha256 == binding_sha256
                    && existing_json.as_bytes() == binding_json.as_slice(),
                "A different immutable binding already exists for this task and acquisition"
            );
            let revoked: bool = tx.query_row(
                "SELECT EXISTS(SELECT 1 FROM developer_episode_binding_revocations WHERE binding_id=?1)",
                [&id],
                |row| row.get(0),
            )?;
            ensure!(!revoked, "Curated developer episode binding was revoked");
            let created: f64 = tx.query_row(
                "SELECT created FROM developer_episode_bindings WHERE id=?1",
                [&id],
                |row| row.get(0),
            )?;
            tx.commit()?;
            return Ok(StoredDeveloperEpisodeBinding {
                id,
                binding_sha256,
                binding,
                created,
            });
        }

        let id = uuid::Uuid::new_v4().to_string();
        let created = super::now();
        tx.execute(
            "INSERT INTO developer_episode_bindings(id,task_id,acquisition_job_id,binding_json,binding_sha256,prepared_report_sha256,reference_context_sha256,catalog_sha256,reviewer,created) VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10)",
            params![
                id,
                binding.task_id,
                binding.acquisition_job_id,
                String::from_utf8(binding_json)?,
                binding_sha256,
                binding.prepared_report_sha256,
                binding.reference_context_sha256,
                binding.catalog_sha256,
                binding.reviewer,
                created,
            ],
        )?;
        tx.commit()?;
        Ok(StoredDeveloperEpisodeBinding {
            id,
            binding_sha256,
            binding,
            created,
        })
    }

    /// Return an experience only while its current Store verification, opt-in
    /// trace, reviewed acquisition report, and selected source bytes all match.
    pub fn eligible_verified_developer_experience(
        &self,
        task_id: &str,
        acquisition_job_id: &str,
    ) -> Result<Option<EligibleVerifiedDeveloperExperience>> {
        crate::security::authorize("human-cli", "training.job.manage")?;
        uuid::Uuid::parse_str(task_id)?;
        uuid::Uuid::parse_str(acquisition_job_id)?;
        let row: Option<(String, String, String, bool)> = {
            let db = self.lock()?;
            db.query_row(
                "SELECT b.id,b.binding_json,b.binding_sha256,EXISTS(SELECT 1 FROM developer_episode_binding_revocations r WHERE r.binding_id=b.id) FROM developer_episode_bindings b WHERE b.task_id=?1 AND b.acquisition_job_id=?2",
                params![task_id, acquisition_job_id],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
            )
            .optional()?
        };
        let Some((binding_id, binding_json, binding_sha256, revoked)) = row else {
            return Ok(None);
        };
        if revoked || sha256(binding_json.as_bytes()) != binding_sha256 {
            return Ok(None);
        }
        let binding: CuratedDeveloperEpisodeBinding =
            serde_json::from_slice(binding_json.as_bytes())?;
        if validate_binding(&binding).is_err()
            || binding.task_id != task_id
            || binding.acquisition_job_id != acquisition_job_id
        {
            return Ok(None);
        }
        let (_, _, _, _, _, _, source_report, reference_context, artifact, reference_sources) =
            match validate_current_acquisition(self, &binding) {
                Ok(value) => value,
                Err(_) => return Ok(None),
            };
        if sha256(&source_report) != binding.prepared_report_sha256 {
            return Ok(None);
        }
        let selected = binding
            .context_source_ids
            .iter()
            .filter_map(|id| {
                reference_sources
                    .iter()
                    .find(|source| &source.id == id)
                    .cloned()
            })
            .collect::<Vec<_>>();
        if selected.len() != binding.context_source_ids.len()
            || selected
                .iter()
                .any(|source| source.license != binding.repository.license)
        {
            return Ok(None);
        }
        let Some(experience) = self.export_verified_training_experience(task_id)? else {
            return Ok(None);
        };
        if experience.agent_traces.is_empty()
            || experience.task_id != binding.task_id
            || experience.result_sha256 != sha256(experience.result.as_bytes())
        {
            return Ok(None);
        }
        Ok(Some(EligibleVerifiedDeveloperExperience {
            binding_id,
            binding_sha256,
            binding,
            experience,
            reference_sources: selected,
            prepared_report_bytes: source_report,
            prepared_artifact_bytes: artifact,
            reference_context_bytes: reference_context,
        }))
    }

    /// Enumerate a bounded, stable page of bindings whose task, verifier,
    /// trace consent, acquisition report, and source pins remain eligible.
    /// The cursor advances over rejected rows so stale bindings cannot pin a
    /// background assembler to the beginning of the queue.
    pub fn list_eligible_verified_developer_experiences(
        &self,
        after_created: Option<f64>,
        after_id: Option<&str>,
        limit: usize,
    ) -> Result<EligibleVerifiedDeveloperExperiencePage> {
        crate::security::authorize("human-cli", "training.job.manage")?;
        ensure!(
            (1..=MAX_BINDING_PAGE).contains(&limit),
            "Eligible developer episode page limit must be between 1 and 1024"
        );
        ensure!(
            after_created.is_some() == after_id.is_some(),
            "Eligible developer episode cursor must include both fields"
        );
        if let Some(id) = after_id {
            uuid::Uuid::parse_str(id)?;
        }
        let rows: Vec<(String, String, f64, String)> = {
            let db = self.lock()?;
            let mut statement = db.prepare(
                "SELECT b.task_id,b.acquisition_job_id,b.created,b.id FROM developer_episode_bindings b WHERE (?1 IS NULL OR b.created>?1 OR (b.created=?1 AND b.id>?2)) ORDER BY b.created,b.id LIMIT ?3",
            )?;
            let rows = statement
                .query_map(params![after_created, after_id, limit as i64], |row| {
                    Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?))
                })?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            rows
        };
        let next =
            rows.last().map(
                |(_, _, created, id)| EligibleVerifiedDeveloperExperienceCursor {
                    created: *created,
                    binding_id: id.clone(),
                },
            );
        let mut items = Vec::new();
        for (task_id, acquisition_job_id, _, _) in rows {
            if let Some(item) =
                self.eligible_verified_developer_experience(&task_id, &acquisition_job_id)?
            {
                items.push(item);
            }
        }
        Ok(EligibleVerifiedDeveloperExperiencePage { items, next })
    }

    /// Append an irreversible operator revocation for one curated binding.
    pub fn revoke_curated_developer_episode_binding(
        &self,
        binding_id: &str,
        reviewer: &str,
        reason_code: &str,
    ) -> Result<()> {
        crate::security::authorize("human-cli", "training.job.manage")?;
        uuid::Uuid::parse_str(binding_id)?;
        ensure!(
            !reviewer.trim().is_empty() && reviewer.len() <= 100 && valid_token(reason_code, 64),
            "Developer binding revocation metadata is invalid"
        );
        let mut connection = self.lock()?;
        let tx = connection.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let existing: Option<(String, String)> = tx
            .query_row(
                "SELECT reviewer,reason_code FROM developer_episode_binding_revocations WHERE binding_id=?1",
                [binding_id],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()?;
        if let Some(existing) = existing {
            ensure!(
                existing == (reviewer.to_owned(), reason_code.to_owned()),
                "Binding was already revoked with different immutable metadata"
            );
            tx.commit()?;
            return Ok(());
        }
        let id = uuid::Uuid::new_v4().to_string();
        tx.execute(
            "INSERT INTO developer_episode_binding_revocations(id,binding_id,reviewer,reason_code,created) VALUES(?1,?2,?3,?4,?5)",
            params![id,binding_id,reviewer,reason_code,super::now()],
        )?;
        tx.commit()?;
        Ok(())
    }
}

fn validate_binding(binding: &CuratedDeveloperEpisodeBinding) -> Result<()> {
    ensure!(
        binding.format_version == 1
            && uuid::Uuid::parse_str(&binding.task_id).is_ok()
            && uuid::Uuid::parse_str(&binding.acquisition_task_id).is_ok()
            && uuid::Uuid::parse_str(&binding.acquisition_job_id).is_ok()
            && !binding.reviewer.trim().is_empty()
            && binding.reviewer.len() <= 100
            && valid_token(&binding.dataset_id, 128)
            && valid_sha256(&binding.catalog_sha256)
            && binding.gap_event_id > 0
            && valid_sha256(&binding.gap_checksum)
            && valid_sha256(&binding.prepared_report_sha256)
            && valid_sha256(&binding.reference_context_sha256)
            && (1..=MAX_CONTEXT_SOURCES).contains(&binding.context_source_ids.len())
            && valid_token(&binding.repository.repository_id, 256)
            && valid_token(&binding.repository.commit, 128)
            && valid_sha256(&binding.repository.source_sha256),
        "Curated developer episode binding identity or digest is invalid"
    );
    match (
        binding.final_target_kind,
        binding.final_patch_path.as_deref(),
    ) {
        (DeveloperEpisodeTargetKind::Text | DeveloperEpisodeTargetKind::Code, None) => {}
        (DeveloperEpisodeTargetKind::Patch, Some(path)) => ensure!(
            safe_relative_path(path),
            "Curated patch target path must be a bounded relative path"
        ),
        _ => anyhow::bail!("Curated patch path does not match the final target kind"),
    }
    let url = url::Url::parse(&binding.repository.repository_url)?;
    ensure!(
        url.scheme() == "https" && url.host_str().is_some(),
        "Bound repository URL must use HTTPS"
    );
    crate::security::validate_provenance(
        &binding.repository.repository_url,
        &binding.repository.license,
    )?;
    let mut ids = std::collections::BTreeSet::new();
    for source_id in &binding.context_source_ids {
        ensure!(
            valid_token(source_id, 64) && ids.insert(source_id.as_str()),
            "Curated context source IDs must be valid and unique"
        );
    }
    Ok(())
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

#[allow(clippy::type_complexity)]
fn validate_current_acquisition(
    store: &Store,
    binding: &CuratedDeveloperEpisodeBinding,
) -> Result<(
    String,
    String,
    i64,
    String,
    String,
    String,
    Vec<u8>,
    Vec<u8>,
    Vec<u8>,
    Vec<CuratedReferenceSource>,
)> {
    let db = store.lock()?;
    let acquisition: (String, String, i64, String, String, String, String) = db
        .query_row(
            "SELECT task_id,capability,gap_event_id,gap_checksum,catalog_sha256,output_bundle,result_json FROM evolution_acquisition_jobs WHERE id=?1 AND state='succeeded'",
            [&binding.acquisition_job_id],
            |row| Ok((row.get(0)?,row.get(1)?,row.get(2)?,row.get(3)?,row.get(4)?,row.get(5)?,row.get(6)?)),
        )?;
    drop(db);
    ensure!(
        acquisition.0 == binding.acquisition_task_id
            && acquisition.2 == binding.gap_event_id
            && acquisition.3 == binding.gap_checksum
            && acquisition.4 == binding.catalog_sha256,
        "Curated binding acquisition lineage no longer matches"
    );
    let result: Value = crate::strict_json::value(acquisition.6.as_bytes(), 65_536)?;
    ensure!(
        result
            .get("automatic_training_approved")
            .and_then(Value::as_bool)
            == Some(true)
            && result.get("task_id").and_then(Value::as_str)
                == Some(binding.acquisition_task_id.as_str())
            && result.get("capability").and_then(Value::as_str) == Some(acquisition.1.as_str())
            && result.get("catalog_sha256").and_then(Value::as_str)
                == Some(binding.catalog_sha256.as_str())
            && result.get("gap_event_id").and_then(Value::as_i64) == Some(binding.gap_event_id)
            && result.get("gap_checksum").and_then(Value::as_str)
                == Some(binding.gap_checksum.as_str())
            && result.get("candidate_created").and_then(Value::as_bool) == Some(false)
            && result.get("model_promoted").and_then(Value::as_bool) == Some(false),
        "Acquisition result does not authorize this training binding"
    );

    let bundle = PathBuf::from(&acquisition.5);
    let prepared = bundle.join("prepared");
    for directory in [&bundle, &prepared] {
        let metadata = fs::symlink_metadata(directory)?;
        ensure!(
            metadata.is_dir() && !metadata.file_type().is_symlink(),
            "Acquired prepared bundle path is not a real directory"
        );
    }
    let report_path = prepared.join("report.json");
    let context_path = prepared.join("reference-context.json");
    let report_bytes =
        crate::security::read_regular_bytes(&report_path, MAX_PREPARED_REPORT_BYTES)?;
    let context_bytes =
        crate::security::read_regular_bytes(&context_path, MAX_REFERENCE_CONTEXT_BYTES)?;
    let artifact_bytes = crate::security::read_regular_bytes(
        &prepared.join("artifact.md"),
        MAX_PREPARED_ARTIFACT_BYTES,
    )?;
    ensure!(
        sha256(&report_bytes) == binding.prepared_report_sha256
            && sha256(&context_bytes) == binding.reference_context_sha256
            && result.get("prepared_report_sha256").and_then(Value::as_str)
                == Some(binding.prepared_report_sha256.as_str())
            && result
                .get("reference_context_sha256")
                .and_then(Value::as_str)
                == Some(binding.reference_context_sha256.as_str()),
        "Acquired report or reference context source pin is stale"
    );
    let report: Value = crate::strict_json::value(&report_bytes, MAX_PREPARED_REPORT_BYTES)?;
    let context: Value = crate::strict_json::value(&context_bytes, MAX_REFERENCE_CONTEXT_BYTES)?;
    let acquisition_evidence = report
        .get("acquisition")
        .context("Prepared source report has no pinned acquisition approval")?;
    let plan_json = acquisition_evidence
        .get("plan_json")
        .and_then(Value::as_str)
        .context("Prepared acquisition evidence has no exact plan")?;
    let acquisition_report_json = acquisition_evidence
        .get("report_json")
        .and_then(Value::as_str)
        .context("Prepared acquisition evidence has no exact report")?;
    let plan_sha256 = sha256(plan_json.as_bytes());
    let acquisition_report_sha256 = sha256(acquisition_report_json.as_bytes());
    ensure!(
        acquisition_evidence
            .get("format_version")
            .and_then(Value::as_u64)
            == Some(1)
            && acquisition_evidence
                .get("plan_sha256")
                .and_then(Value::as_str)
                == Some(plan_sha256.as_str())
            && acquisition_evidence
                .get("report_sha256")
                .and_then(Value::as_str)
                == Some(acquisition_report_sha256.as_str()),
        "Prepared acquisition plan/report hashes are invalid"
    );
    let acquisition_report: Value =
        crate::strict_json::value(acquisition_report_json.as_bytes(), 32_000)?;
    let catalog_binding = acquisition_report
        .get("catalog_binding")
        .context("Acquisition report has no catalog approval binding")?;
    ensure!(
        catalog_binding
            .get("automatic_training_approved")
            .and_then(Value::as_bool)
            == Some(true)
            && catalog_binding
                .get("automatic_acquisition_approved")
                .and_then(Value::as_bool)
                == Some(true)
            && catalog_binding
                .get("catalog_sha256")
                .and_then(Value::as_str)
                == Some(binding.catalog_sha256.as_str())
            && catalog_binding.get("task_id").and_then(Value::as_str)
                == Some(binding.acquisition_task_id.as_str())
            && catalog_binding.get("gap_event_id").and_then(Value::as_i64)
                == Some(binding.gap_event_id)
            && catalog_binding.get("gap_checksum").and_then(Value::as_str)
                == Some(binding.gap_checksum.as_str())
            && catalog_binding.get("capability").and_then(Value::as_str)
                == Some(acquisition.1.as_str()),
        "Acquisition catalog did not grant explicit automatic training consent"
    );
    ensure!(
        matches!(
            report.get("format_version").and_then(Value::as_u64),
            Some(2 | 3)
        ) && report
            .get("sources_reviewed_by_operator")
            .and_then(Value::as_bool)
            == Some(true)
            && report.get("untrusted_data").and_then(Value::as_bool) == Some(true)
            && report.get("permissions_granted").and_then(Value::as_bool) == Some(false)
            && report.get("candidate_created").and_then(Value::as_bool) == Some(false)
            && report.get("model_promoted").and_then(Value::as_bool) == Some(false)
            && report.get("artifact_bytes").and_then(Value::as_u64)
                == Some(artifact_bytes.len() as u64)
            && report.get("artifact_sha256").and_then(Value::as_str)
                == Some(sha256(&artifact_bytes).as_str())
            && report
                .get("reference_context_sha256")
                .and_then(Value::as_str)
                == Some(binding.reference_context_sha256.as_str())
            && context.get("format_version").and_then(Value::as_u64) == Some(1),
        "Prepared source report or context contract is invalid"
    );
    let report_sources = report
        .get("sources")
        .and_then(Value::as_array)
        .context("Prepared source report has no source rows")?;
    let mut reference_rows = BTreeMap::new();
    for source in report_sources {
        if source.get("split").and_then(Value::as_str) != Some("reference")
            || source
                .get("duplicate_of")
                .is_some_and(|value| !value.is_null())
        {
            continue;
        }
        let id = source
            .get("id")
            .and_then(Value::as_str)
            .context("Prepared reference source has no identity")?;
        ensure!(
            reference_rows.insert(id.to_owned(), source).is_none(),
            "Prepared report contains duplicate reference source identities"
        );
    }
    let sources = context
        .get("sources")
        .and_then(Value::as_array)
        .context("Prepared reference context has no sources")?;
    ensure!(
        !sources.is_empty() && sources.len() <= 128,
        "Prepared reference context source count is invalid"
    );
    let mut seen = std::collections::BTreeSet::new();
    let mut verified_sources = Vec::with_capacity(sources.len());
    for source in sources {
        let id = source
            .get("id")
            .and_then(Value::as_str)
            .context("Reference context source has no id")?;
        let row = reference_rows
            .get(id)
            .context("Reference context source is absent from the prepared report")?;
        let body = source
            .get("body")
            .and_then(Value::as_str)
            .context("Reference context source has no body")?;
        let source_label = source
            .get("source")
            .and_then(Value::as_str)
            .context("Reference context source has no source label")?;
        let license = source
            .get("license")
            .and_then(Value::as_str)
            .context("Reference context source has no license")?;
        let original_sha256 = source
            .get("original_sha256")
            .and_then(Value::as_str)
            .context("Reference context source has no original digest")?;
        let normalized_sha256 = source
            .get("normalized_sha256")
            .and_then(Value::as_str)
            .context("Reference context source has no normalized digest")?;
        let repository_family_id = source
            .get("repository_family_id")
            .and_then(Value::as_str)
            .map(str::to_owned);
        if let Some(family) = &repository_family_id {
            ensure!(
                valid_token(family, 128),
                "Reference source repository-family identity is invalid"
            );
        }
        ensure!(
            valid_token(id, 64)
                && seen.insert(id.to_owned())
                && valid_sha256(original_sha256)
                && valid_sha256(normalized_sha256)
                && sha256(body.as_bytes()) == normalized_sha256
                && row.get("source").and_then(Value::as_str) == Some(source_label)
                && row.get("license").and_then(Value::as_str) == Some(license)
                && row.get("original_sha256").and_then(Value::as_str) == Some(original_sha256)
                && row.get("normalized_sha256").and_then(Value::as_str) == Some(normalized_sha256)
                && row.get("repository_family_id").and_then(Value::as_str)
                    == repository_family_id.as_deref()
                && row.get("normalized_bytes").and_then(Value::as_u64) == Some(body.len() as u64),
            "Reference source bytes or provenance do not match the reviewed report"
        );
        let path = source
            .get("path")
            .and_then(Value::as_str)
            .context("Reference context source has no path")?;
        let acquisition_url_sha256 = source
            .get("acquisition_url_sha256")
            .and_then(Value::as_str)
            .map(str::to_owned);
        if let Some(digest) = &acquisition_url_sha256 {
            ensure!(valid_sha256(digest), "Acquisition URL digest is invalid");
        }
        verified_sources.push(CuratedReferenceSource {
            id: id.to_owned(),
            path: path.to_owned(),
            body: body.to_owned(),
            source: source_label.to_owned(),
            license: license.to_owned(),
            original_sha256: original_sha256.to_owned(),
            normalized_sha256: normalized_sha256.to_owned(),
            acquisition_url_sha256,
            repository_family_id,
        });
    }
    Ok((
        acquisition.0,
        acquisition.1,
        acquisition.2,
        acquisition.3,
        acquisition.4,
        acquisition.5,
        report_bytes,
        context_bytes,
        artifact_bytes,
        verified_sources,
    ))
}

fn valid_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn valid_token(value: &str, max_bytes: usize) -> bool {
    !value.is_empty()
        && value.len() <= max_bytes
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"._:/@+-".contains(&byte))
}

fn valid_hash(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    struct Fixture {
        store: Store,
        directory: PathBuf,
        binding: CuratedDeveloperEpisodeBinding,
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.directory);
        }
    }

    fn append_opted_in_trace(store: &Store, task: &str, objective: &str) {
        let session = uuid::Uuid::new_v4().to_string();
        let claim = uuid::Uuid::new_v4().to_string();
        let snapshot = "{}";
        store.lock().unwrap().execute(
            "INSERT INTO agent_sessions(id,task_id,state,generation,claim,snapshot,snapshot_sha256,updated) VALUES(?1,?2,'active',0,?3,?4,?5,unixepoch())",
            rusqlite::params![session,task,claim,snapshot,sha256(snapshot.as_bytes())],
        ).unwrap();
        store.authorize_agent_training_trace_capture(task).unwrap();
        let envelope = json!({
            "format_version":1,
            "task_id":task,
            "session_id":session,
            "generation":1,
            "request_messages":[{"role":"user","content":objective,"tool_call_id":null,"provenance":"client_input"}],
            "completion":{"content":"[1,2]","tool_calls":[],"provenance":"native_agent_completion"},
            "repository_context":{
                "repository_id":"example/repo",
                "repository_url":"https://example.com/repo",
                "commit":"0123456789abcdef0123456789abcdef01234567",
                "license":"MIT",
                "source_sha256":sha256(b"Reference documentation selected by a curator.")
            },
            "client_tool_results_verified":false
        });
        let mut db = store.lock().unwrap();
        let tx = db.transaction().unwrap();
        tx.execute(
            "UPDATE agent_sessions SET generation=1 WHERE id=?1",
            [&session],
        )
        .unwrap();
        assert!(
            super::super::agent_training_traces::append_in(&tx, task, &session, 1, &envelope)
                .unwrap()
        );
        tx.commit().unwrap();
    }

    fn fixture(with_trace: bool) -> Fixture {
        fixture_with_sources(
            with_trace,
            &[(
                "repo-docs",
                "docs/guide.txt",
                "Reference documentation selected by a curator.",
                "MIT",
                "repo-family.abc",
            )],
        )
    }

    fn fixture_with_sources(
        with_trace: bool,
        custom_sources: &[(&str, &str, &str, &str, &str)],
    ) -> Fixture {
        let store = Store::in_memory().unwrap();
        let directory =
            std::env::temp_dir().join(format!("cgf-curated-episode-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&directory).unwrap();
        let objective = r#"sort:{"values":[2,1]}"#;
        let task_id = store.create_task(objective, "standard").unwrap();
        let result = "[1,2]";
        if with_trace {
            append_opted_in_trace(&store, &task_id, objective);
        }
        store
            .event(
                &task_id,
                "verification",
                "verifier-r",
                json!({
                    "checker":"compiled_criterion/v1",
                    "criterion":"integer_sort/v1",
                    "answer_sha256":sha256(result.as_bytes()),
                    "verified":true
                }),
            )
            .unwrap();
        store.finish_task(&task_id, "completed", result).unwrap();

        let acquisition_task_id = store
            .create_task("Acquire repository context for path.assess", "standard")
            .unwrap();
        let acquisition_job_id = uuid::Uuid::new_v4().to_string();
        let catalog_sha256 = "a".repeat(64);
        let gap_checksum = "b".repeat(64);
        let gap_payload = json!({"format_version":1,"missing":["path.assess"]});
        let gap_payload = serde_json::to_string(&gap_payload).unwrap();
        let now = super::super::now();
        let mut connection = store.lock().unwrap();
        let tx = connection.transaction().unwrap();
        tx.execute(
            "INSERT INTO events(task_id,kind,source,payload,created) VALUES(?1,'capability_gap','praxis',?2,?3)",
            rusqlite::params![acquisition_task_id,gap_payload,now],
        ).unwrap();
        let gap_event_id = tx.last_insert_rowid();
        let output_bundle = directory.join("bundle");
        std::fs::create_dir_all(output_bundle.join("prepared")).unwrap();
        let primary_body = custom_sources[0].2;
        let source_hash = sha256(primary_body.as_bytes());
        let context_sources = custom_sources
            .iter()
            .map(|(id, path, body, license, family)| {
                let hash = sha256(body.as_bytes());
                json!({
                    "id":id,
                    "path":path,
                    "body":body,
                    "source":"https://example.com/repo",
                    "license":license,
                    "original_sha256":hash,
                    "normalized_sha256":hash,
                    "acquisition_url_sha256":null,
                    "repository_family_id":family
                })
            })
            .collect::<Vec<_>>();
        let report_sources = custom_sources
            .iter()
            .map(|(id, path, body, license, family)| {
                let hash = sha256(body.as_bytes());
                json!({
                    "id":id,"path":path,"source":"https://example.com/repo",
                    "license":license,"split":"reference","original_sha256":hash,
                    "normalized_sha256":hash,"normalized_bytes":body.len(),"duplicate_of":null,
                    "repository_family_id":family
                })
            })
            .collect::<Vec<_>>();
        let context_bytes =
            serde_json::to_vec(&json!({"format_version":1,"sources":context_sources})).unwrap();
        let context_sha = sha256(&context_bytes);
        let artifact_bytes = b"Reviewed reference preparation fixture.";
        let acquisition_report_json = serde_json::to_string(&json!({
            "format_version":1,
            "catalog_binding":{
                "format_version":1,
                "catalog_sha256":catalog_sha256,
                "reviewer":"catalog-curator",
                "automatic_acquisition_approved":true,
                "automatic_training_approved":true,
                "task_id":acquisition_task_id,
                "gap_event_id":gap_event_id,
                "gap_checksum":gap_checksum,
                "capability":"path.assess"
            }
        }))
        .unwrap();
        let plan_json = "{}";
        let report_bytes = serde_json::to_vec(&json!({
            "format_version":3,
            "sources_reviewed_by_operator":true,
            "untrusted_data":true,
            "permissions_granted":false,
            "candidate_created":false,
            "model_promoted":false,
            "artifact_bytes":artifact_bytes.len(),
            "artifact_sha256":sha256(artifact_bytes),
            "reference_context_sha256":context_sha,
            "acquisition":{
                "format_version":1,
                "plan_sha256":sha256(plan_json.as_bytes()),
                "report_sha256":sha256(acquisition_report_json.as_bytes()),
                "plan_json":plan_json,
                "report_json":acquisition_report_json
            },
            "sources":report_sources
        }))
        .unwrap();
        let report_sha = sha256(&report_bytes);
        std::fs::write(output_bundle.join("prepared/report.json"), &report_bytes).unwrap();
        std::fs::write(
            output_bundle.join("prepared/reference-context.json"),
            &context_bytes,
        )
        .unwrap();
        std::fs::write(output_bundle.join("prepared/artifact.md"), artifact_bytes).unwrap();
        let acquisition_result = json!({
            "automatic_training_approved":true,
                "task_id":acquisition_task_id,
            "capability":"path.assess",
            "catalog_sha256":catalog_sha256,
            "gap_event_id":gap_event_id,
            "gap_checksum":gap_checksum,
            "prepared_report_sha256":report_sha,
            "reference_context_sha256":context_sha,
            "candidate_created":false,
            "model_promoted":false
        });
        tx.execute(
            "INSERT INTO evolution_acquisition_jobs(id,task_id,capability,gap_event_id,gap_checksum,catalog_path,catalog_sha256,output_bundle,skill,state,attempts,revision,lease_owner,lease_token,lease_expires,result_json,error,created,updated) VALUES(?1,?2,'path.assess',?3,?4,'/tmp/reviewed-catalog.json',?5,?6,'docs','succeeded',1,2,NULL,NULL,NULL,?7,NULL,?8,?8)",
            rusqlite::params![acquisition_job_id,acquisition_task_id,gap_event_id,gap_checksum,catalog_sha256,output_bundle.to_string_lossy(),serde_json::to_string(&acquisition_result).unwrap(),now],
        ).unwrap();
        tx.commit().unwrap();
        drop(connection);

        let binding = CuratedDeveloperEpisodeBinding {
            format_version: 1,
            task_id,
            acquisition_task_id,
            acquisition_job_id,
            reviewer: "curator-1".into(),
            dataset_id: "developer-agent-reviewed-2026-01".into(),
            catalog_sha256,
            gap_event_id,
            gap_checksum,
            prepared_report_sha256: report_sha,
            reference_context_sha256: context_sha,
            context_source_ids: vec!["repo-docs".into()],
            repository: CuratedRepositoryBinding {
                repository_id: "example/repo".into(),
                repository_url: "https://example.com/repo".into(),
                commit: "0123456789abcdef0123456789abcdef01234567".into(),
                license: "MIT".into(),
                source_sha256: source_hash,
            },
            final_target_kind: DeveloperEpisodeTargetKind::Text,
            final_patch_path: None,
        };
        Fixture {
            store,
            directory,
            binding,
        }
    }

    #[test]
    fn only_verified_traced_experience_can_be_curated_and_binding_is_idempotent() {
        let fixture = fixture(true);
        let first = fixture
            .store
            .store_curated_developer_episode_binding(fixture.binding.clone())
            .unwrap();
        let repeated = fixture
            .store
            .store_curated_developer_episode_binding(fixture.binding.clone())
            .unwrap();
        assert_eq!(first.id, repeated.id);
        assert_eq!(first.binding_sha256, repeated.binding_sha256);
        let eligible = fixture
            .store
            .eligible_verified_developer_experience(
                &fixture.binding.task_id,
                &fixture.binding.acquisition_job_id,
            )
            .unwrap()
            .unwrap();
        assert_eq!(eligible.experience.agent_traces.len(), 1);
        assert_eq!(eligible.reference_sources.len(), 1);
        assert_eq!(
            eligible.reference_sources[0]
                .repository_family_id
                .as_deref(),
            Some("repo-family.abc")
        );
        assert!(!eligible.prepared_report_bytes.is_empty());
        assert_eq!(
            sha256(&eligible.prepared_artifact_bytes),
            sha256(b"Reviewed reference preparation fixture.")
        );
        assert_eq!(
            sha256(&eligible.reference_context_bytes),
            fixture.binding.reference_context_sha256
        );
        assert_eq!(
            eligible.experience.agent_traces[0].envelope["client_tool_results_verified"],
            false
        );
        let page = fixture
            .store
            .list_eligible_verified_developer_experiences(None, None, 10)
            .unwrap();
        assert_eq!(page.items.len(), 1);
        assert!(page.next.is_some());

        fixture
            .store
            .revoke_curated_developer_episode_binding(&first.id, "curator-1", "withdrawn")
            .unwrap();
        assert!(fixture
            .store
            .eligible_verified_developer_experience(
                &fixture.binding.task_id,
                &fixture.binding.acquisition_job_id,
            )
            .unwrap()
            .is_none());
        assert!(fixture
            .store
            .store_curated_developer_episode_binding(fixture.binding.clone())
            .is_err());
    }

    #[test]
    fn curated_patch_targets_require_a_safe_relative_path() {
        let fixture = fixture(true);
        let mut binding = fixture.binding.clone();
        binding.final_target_kind = DeveloperEpisodeTargetKind::Patch;
        binding.final_patch_path = Some("src/lib.rs".into());
        assert!(validate_binding(&binding).is_ok());
        binding.final_patch_path = Some("../secrets.txt".into());
        assert!(validate_binding(&binding).is_err());
        binding.final_target_kind = DeveloperEpisodeTargetKind::Code;
        assert!(validate_binding(&binding).is_err());
    }

    #[test]
    fn default_text_target_preserves_legacy_binding_serialization() {
        let fixture = fixture(true);
        let value = serde_json::to_value(&fixture.binding).unwrap();
        assert!(value.get("final_target_kind").is_none());
        assert!(value.get("final_patch_path").is_none());
    }

    #[test]
    fn binding_proposal_uses_live_pins_without_persisting_or_approving() {
        let fixture = fixture(true);
        let binding = &fixture.binding;
        let proposal = fixture
            .store
            .propose_curated_developer_episode_binding(DeveloperEpisodeBindingDraftRequest {
                task_id: binding.task_id.clone(),
                acquisition_job_id: binding.acquisition_job_id.clone(),
                reviewer: binding.reviewer.clone(),
                dataset_id: Some(binding.dataset_id.clone()),
                context_source_ids: binding.context_source_ids.clone(),
                repository: None,
                final_target_kind: binding.final_target_kind,
                final_patch_path: binding.final_patch_path.clone(),
            })
            .unwrap();

        assert_eq!(proposal, fixture.binding);
        assert!(fixture
            .store
            .eligible_verified_developer_experience(&proposal.task_id, &proposal.acquisition_job_id)
            .unwrap()
            .is_none());
    }

    #[test]
    fn binding_proposal_refuses_missing_trace_or_stale_acquired_context() {
        let no_trace = fixture(false);
        let binding = &no_trace.binding;
        assert!(no_trace
            .store
            .propose_curated_developer_episode_binding(DeveloperEpisodeBindingDraftRequest {
                task_id: binding.task_id.clone(),
                acquisition_job_id: binding.acquisition_job_id.clone(),
                reviewer: binding.reviewer.clone(),
                dataset_id: Some(binding.dataset_id.clone()),
                context_source_ids: binding.context_source_ids.clone(),
                repository: Some(binding.repository.clone()),
                final_target_kind: binding.final_target_kind,
                final_patch_path: binding.final_patch_path.clone(),
            })
            .is_err());

        let stale = fixture(true);
        let binding = &stale.binding;
        let context_path = stale
            .directory
            .join("bundle/prepared/reference-context.json");
        fs::write(&context_path, b"{}").unwrap();
        assert!(stale
            .store
            .propose_curated_developer_episode_binding(DeveloperEpisodeBindingDraftRequest {
                task_id: binding.task_id.clone(),
                acquisition_job_id: binding.acquisition_job_id.clone(),
                reviewer: binding.reviewer.clone(),
                dataset_id: Some(binding.dataset_id.clone()),
                context_source_ids: binding.context_source_ids.clone(),
                repository: Some(binding.repository.clone()),
                final_target_kind: binding.final_target_kind,
                final_patch_path: binding.final_patch_path.clone(),
            })
            .is_err());
    }

    #[test]
    fn reviewed_binding_bytes_require_approval_and_exact_hash_before_store_validation() {
        let fixture = fixture(true);
        let bytes = serde_json::to_vec(&fixture.binding).unwrap();
        let digest = sha256(&bytes);

        assert!(fixture
            .store
            .store_reviewed_developer_episode_binding_bytes(&bytes, &digest, false)
            .is_err());
        assert!(fixture
            .store
            .store_reviewed_developer_episode_binding_bytes(&bytes, &"0".repeat(64), true)
            .is_err());
        let stored = fixture
            .store
            .store_reviewed_developer_episode_binding_bytes(&bytes, &digest, true)
            .unwrap();
        assert_eq!(stored.binding, fixture.binding);
        assert!(fixture
            .store
            .eligible_verified_developer_experience(
                &stored.binding.task_id,
                &stored.binding.acquisition_job_id,
            )
            .unwrap()
            .is_some());
    }

    #[test]
    fn missing_opt_in_trace_and_stale_source_bytes_are_excluded() {
        let no_trace = fixture(false);
        assert!(no_trace
            .store
            .store_curated_developer_episode_binding(no_trace.binding.clone())
            .is_err());

        let stale = fixture(true);
        let stored = stale
            .store
            .store_curated_developer_episode_binding(stale.binding.clone())
            .unwrap();
        std::fs::write(
            stale
                .directory
                .join("bundle/prepared/reference-context.json"),
            b"{}",
        )
        .unwrap();
        assert!(stale
            .store
            .eligible_verified_developer_experience(
                &stale.binding.task_id,
                &stale.binding.acquisition_job_id,
            )
            .unwrap()
            .is_none());
        assert!(stale
            .store
            .revoke_curated_developer_episode_binding(&stored.id, "curator-1", "stale_source")
            .is_ok());
    }

    #[test]
    fn binding_proposal_derives_dataset_id_and_infers_sorted_matching_license_sources() {
        let zeta_body = "Reference documentation selected by a curator.";
        let alpha_body = "Additional MIT compiler reference documentation.";
        let apache_body = "Apache-2.0 documentation that must not be selected for an MIT repo.";
        let fixture = fixture_with_sources(
            true,
            &[
                (
                    "zeta-mit",
                    "docs/zeta.txt",
                    zeta_body,
                    "MIT",
                    "repo-family.zeta",
                ),
                (
                    "beta-apache",
                    "docs/beta.txt",
                    apache_body,
                    "Apache-2.0",
                    "repo-family.beta",
                ),
                (
                    "alpha-mit",
                    "docs/alpha.txt",
                    alpha_body,
                    "MIT",
                    "repo-family.alpha",
                ),
            ],
        );

        let request = DeveloperEpisodeBindingDraftRequest {
            task_id: fixture.binding.task_id.clone(),
            acquisition_job_id: fixture.binding.acquisition_job_id.clone(),
            reviewer: fixture.binding.reviewer.clone(),
            dataset_id: None,
            context_source_ids: Vec::new(),
            repository: None,
            final_target_kind: DeveloperEpisodeTargetKind::Text,
            final_patch_path: None,
        };
        let first = fixture
            .store
            .propose_curated_developer_episode_binding(request.clone())
            .unwrap();
        let second = fixture
            .store
            .propose_curated_developer_episode_binding(request)
            .unwrap();
        let identity = format!(
            "{}:{}",
            fixture.binding.task_id, fixture.binding.acquisition_job_id
        );
        let expected_dataset_id = format!("developer-agent-{}", &sha256(identity.as_bytes())[..24]);
        assert_eq!(first, second);
        assert_eq!(first.dataset_id, expected_dataset_id);
        assert_eq!(
            first.context_source_ids,
            vec!["alpha-mit".to_owned(), "zeta-mit".to_owned()]
        );

        let mut incompatible_repo = fixture.binding.repository.clone();
        incompatible_repo.license = "BSD-3-Clause".into();
        let refused = fixture.store.propose_curated_developer_episode_binding(
            DeveloperEpisodeBindingDraftRequest {
                task_id: fixture.binding.task_id.clone(),
                acquisition_job_id: fixture.binding.acquisition_job_id.clone(),
                reviewer: fixture.binding.reviewer.clone(),
                dataset_id: None,
                context_source_ids: Vec::new(),
                repository: Some(incompatible_repo),
                final_target_kind: DeveloperEpisodeTargetKind::Text,
                final_patch_path: None,
            },
        );
        assert!(refused.is_err());
    }
}
