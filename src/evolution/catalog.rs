//! Operator-reviewed, hash-pinned catalog discovery for recorded capability gaps.
//!
//! This reads a local catalog only. It does not resolve URLs, fetch documents,
//! create candidates, grant permissions, evaluate skills, or promote artifacts.

use crate::{
    evolution::{acquisition, preparation},
    gaps::{self, Preparation},
    security,
    store::{
        sha256,
        training_jobs::{
            joint_developer_parameter_count, JointDeveloperExecutionSettings,
            JOINT_DEVELOPER_MAX_PARAMETERS, MAX_CUDA_VRAM_BYTES,
        },
        Store,
    },
};
use anyhow::{bail, ensure, Context, Result};
use cogfabric_jev_model::joint_developer::{JointDeveloperConfig, JointDeveloperDimensions};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    ffi::CString,
    fs,
    io::Write,
    os::unix::{
        ffi::OsStrExt,
        fs::{DirBuilderExt, OpenOptionsExt},
    },
    path::{Path, PathBuf},
    time::{Duration, Instant},
};
use url::Url;

const MAX_CATALOG_BYTES: usize = 65_536;
const MAX_CATALOG_SOURCES: usize = 128;
const MAX_SELECTED_SOURCES: usize = 32;
const DISCOVERY_DEADLINE: Duration = Duration::from_secs(5);

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Catalog {
    format_version: u32,
    reviewer: String,
    catalog_reviewed: bool,
    #[serde(default)]
    automatic_acquisition_approved: bool,
    /// Separate authorization: acquisition approval alone does not start training.
    #[serde(default)]
    automatic_training_approved: bool,
    /// Optional exact lineage for catalogs finalized from public discovery.
    /// Older operator-authored catalogs remain compatible without this field.
    #[serde(default)]
    discovery_binding: Option<DiscoveryCatalogBinding>,
    sources: Vec<CatalogSource>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DiscoveryCatalogBinding {
    task_id: String,
    capability: String,
    gap_event_id: i64,
    gap_checksum: String,
    draft_sha256: String,
    draft_result_sha256: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CatalogSource {
    id: String,
    url: String,
    sha256: String,
    source: String,
    license: String,
    capabilities: Vec<String>,
    priority: u32,
    #[serde(default)]
    split: Option<acquisition::SourceSplit>,
    /// Optional curator-supplied repository or mirror-family identity for disjoint training splits.
    #[serde(default)]
    repository_family_id: Option<String>,
}

struct SelectedSource {
    id: String,
    url: String,
    sha256: String,
    source: String,
    license: String,
    priority: u32,
    split: Option<acquisition::SourceSplit>,
    repository_family_id: String,
}

/// A bounded acquisition-plan draft derived from a reviewed local catalog.
///
/// The store borrow lets `write` recheck that the original gap remains current
/// and unavailable immediately before the private bundle is published.
pub struct Draft<'a> {
    store: &'a Store,
    task: String,
    capability: String,
    gap: Preparation,
    started: Instant,
    manifest: Value,
    manifest_bytes: Vec<u8>,
    report: Value,
}

/// Discover exact-capability entries from an operator-reviewed local catalog.
///
/// Catalog URLs and hashes are metadata only. This function performs no DNS or
/// network access. The returned acquisition plan is deliberately unapproved.
pub fn discover<'a>(
    store: &'a Store,
    task: &str,
    capability: &str,
    catalog: &Path,
    expected_sha256: &str,
    max_sources: usize,
) -> Result<Draft<'a>> {
    let started = Instant::now();
    security::authorize("human-cli", "candidate.prepare")?;
    if !acquisition::valid_sha256(expected_sha256) {
        bail!("Catalog hash must be lowercase SHA-256")
    }
    if !(1..=MAX_SELECTED_SOURCES).contains(&max_sources) {
        bail!("Maximum selected source count must be between 1 and 32")
    }
    if !crate::registry::identifier(capability) {
        bail!("Invalid capability identity")
    }

    let gap = gaps::prepare_before(store, task, capability, started + DISCOVERY_DEADLINE)?;
    if gap.available_now {
        bail!("Capability is already available; reuse it before source discovery")
    }
    let raw = security::read_regular_bytes(catalog, MAX_CATALOG_BYTES)?;
    if expired(started) || sha256(&raw) != expected_sha256 {
        bail!("Catalog hash mismatch or discovery deadline exhausted")
    }
    let catalog_value = crate::strict_json::value(&raw, MAX_CATALOG_BYTES)?;
    let parsed: Catalog = serde_json::from_value(catalog_value)
        .context("Catalog must use the strict versioned source schema")?;
    validate_catalog_header(&parsed)?;

    // Validate every entry before selecting any match. This prevents malformed
    // or duplicate records from being hidden by the requested capability filter.
    let mut ids = BTreeSet::new();
    let mut urls = BTreeSet::new();
    let mut validated = Vec::with_capacity(parsed.sources.len());
    for source in parsed.sources {
        if expired(started) {
            bail!("Catalog discovery deadline exhausted")
        }
        let url = validate_catalog_entry(&source, &mut ids, &mut urls)?;
        validated.push((source, url));
    }
    if expired(started) {
        bail!("Catalog discovery deadline exhausted")
    }

    let mut matches = validated
        .into_iter()
        .filter_map(|(source, url)| {
            if !source.capabilities.iter().any(|entry| entry == capability) {
                return None;
            }
            let repository_family_id =
                repository_family_id(source.repository_family_id.as_deref(), &url);
            Some(SelectedSource {
                id: source.id,
                url: url.to_string(),
                sha256: source.sha256,
                source: source.source,
                license: source.license,
                priority: source.priority,
                split: source.split,
                repository_family_id,
            })
        })
        .collect::<Vec<_>>();
    matches.sort_by(|left, right| {
        left.priority
            .cmp(&right.priority)
            .then_with(|| left.id.cmp(&right.id))
    });
    let matched_count = matches.len();
    if matches.is_empty() {
        bail!("Catalog has no exact match for the recorded capability gap")
    }

    let mut content_hashes = BTreeSet::new();
    let mut selected = Vec::new();
    let mut duplicate_content_count = 0usize;
    for source in matches {
        if !content_hashes.insert(source.sha256.clone()) {
            duplicate_content_count += 1;
            continue;
        }
        if selected.len() < max_sources {
            selected.push(source);
        }
    }
    if selected.is_empty() {
        bail!("Catalog has no unique source content for the requested capability")
    }
    let selected_ids = selected
        .iter()
        .map(|source| source.id.clone())
        .collect::<Vec<_>>();
    let sources = selected
        .iter()
        .map(|source| {
            json!({
                "id": source.id,
                "url": source.url,
                "sha256": source.sha256,
                "source": source.source,
                "license": source.license
            })
        })
        .collect::<Vec<_>>();
    let manifest = json!({
        "format_version": 1,
        "reviewer": "",
        "acquisition_approved": false,
        "sources": sources
    });
    let manifest_bytes = serde_json::to_vec_pretty(&manifest)?;
    if manifest_bytes.len() > 32_000 {
        bail!("Generated acquisition plan exceeds its 32 KB limit")
    }
    let report = json!({
        "format_version": 1,
        "catalog_sha256": expected_sha256,
        "catalog_reviewer": parsed.reviewer,
        "catalog_reviewed": true,
        "task_id": task,
        "gap_event_id": gap.gap_event_id,
        "gap_checksum": gap.gap_checksum,
        "capability": capability,
        "available_now": false,
        "catalog_source_count": ids.len(),
        "matched_source_count": matched_count,
        "selected_source_count": selected_ids.len(),
        "duplicate_content_count": duplicate_content_count,
        "selected_ids": selected_ids,
        "manifest_sha256": sha256(&manifest_bytes),
        "untrusted_data": true,
        "network_used": false,
        "permissions_granted": false,
        "candidate_created": false,
        "evaluation_authority": false,
        "model_promoted": false
    });
    if serde_json::to_vec_pretty(&report)?.len() > 65_536 {
        bail!("Catalog discovery report exceeds its 64 KB limit")
    }
    if expired(started) {
        bail!("Catalog discovery deadline exhausted")
    }

    Ok(Draft {
        store,
        task: task.to_owned(),
        capability: capability.to_owned(),
        gap,
        started,
        manifest,
        manifest_bytes,
        report,
    })
}

/// Acquire a gap-matched source set from a version-2 catalog that explicitly
/// pre-authorizes automatic acquisition and assigns every source to a reviewed
/// split. The caller must provide a new private output directory. Network fetch,
/// preparation and immediate reference indexing reuse the existing validators;
/// no candidate or model is created or promoted.
/// Operator-pinned profile for automatic `SourceContinuation` pretraining jobs
/// enqueued by reviewed gap acquisitions.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SourcePretrainingJobProfile {
    pub dimensions: JointDeveloperDimensions,
    pub learning_rate_micros: u32,
    pub seed: u64,
    pub max_updates: u32,
    pub max_wall_seconds: u32,
    pub max_cuda_vram_bytes: u64,
    #[serde(default)]
    pub execution: JointDeveloperExecutionSettings,
}

impl Default for SourcePretrainingJobProfile {
    fn default() -> Self {
        Self {
            dimensions: JointDeveloperDimensions {
                encoder_width: 16,
                encoder_embedding_width: 16,
                encoder_hidden_width: 32,
                encoder_window: 64,
                praxis_hidden_width: 32,
                praxis_message_width: 16,
                praxis_actions: 8,
                noesis_candidate_width: 2,
                noesis_hidden_width: 32,
                noesis_message_width: 16,
                noesis_candidates: 8,
                decoder_conditioning_width: 64,
                decoder_hidden_width: 32,
                decoder_embedding_width: 16,
            },
            learning_rate_micros: 300,
            seed: 20261216,
            max_updates: 8,
            max_wall_seconds: 900,
            max_cuda_vram_bytes: 0,
            execution: JointDeveloperExecutionSettings::default(),
        }
    }
}

impl SourcePretrainingJobProfile {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            (1..=50_000).contains(&self.learning_rate_micros)
                && (1..=20_000).contains(&self.max_updates)
                && (1..=86_400).contains(&self.max_wall_seconds)
                && self.max_cuda_vram_bytes <= MAX_CUDA_VRAM_BYTES,
            "Source pretraining profile resource budget exceeds supported bounds"
        );
        self.execution.validate(self.max_cuda_vram_bytes)?;
        JointDeveloperConfig::from(self.dimensions.clone()).validate()?;
        let expected_parameters = joint_developer_parameter_count(&self.dimensions)?;
        ensure!(
            expected_parameters <= JOINT_DEVELOPER_MAX_PARAMETERS as u64
                && expected_parameters <= u64::from(u32::MAX),
            "Source pretraining profile parameter capacity exceeds the durable checkpoint limit"
        );
        Ok(())
    }
}

pub async fn acquire_gap_v2(
    store: &Store,
    task: &str,
    capability: &str,
    catalog: &Path,
    expected_sha256: &str,
    output_bundle: &Path,
    skill: &str,
) -> Result<Value> {
    security::authorize("human-cli", "candidate.acquire")?;
    security::authorize("human-cli", "knowledge.ingest")?;
    acquire_gap_v2_inner(
        store,
        None,
        None,
        task,
        capability,
        catalog,
        expected_sha256,
        output_bundle,
        skill,
        None,
    )
    .await
}

/// Trusted background Evolution Engine entry point. The worker must select the
/// catalog and output directory from operator configuration; models cannot
/// supply either value. Catalog contents still have to explicitly authorize
/// automatic acquisition and pin every source/split.
// Keep the job/lease, task-gap, catalog, output and skill pins explicit at this
// trusted worker boundary; combining them would hide distinct authorization
// and provenance inputs in an opaque request object.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn acquire_gap_v2_for_evolution(
    store: &Store,
    acquisition_job_id: &str,
    acquisition_lease_token: &str,
    task: &str,
    capability: &str,
    catalog: &Path,
    expected_sha256: &str,
    output_bundle: &Path,
    skill: &str,
    source_pretraining_profile: Option<&SourcePretrainingJobProfile>,
) -> Result<Value> {
    acquire_gap_v2_inner(
        store,
        Some(acquisition_job_id),
        Some(acquisition_lease_token),
        task,
        capability,
        catalog,
        expected_sha256,
        output_bundle,
        skill,
        source_pretraining_profile,
    )
    .await
}

fn sanitize_acquisition_error_reason(error: &anyhow::Error) -> &'static str {
    for cause in error.chain() {
        let message = cause.to_string();
        if message.contains("Source hostname")
            || message.contains("Source request failed")
            || message.contains("Source returned an unsuccessful HTTP status")
            || message.contains("Acquisition deadline exhausted")
            || message.contains("Could not initialize bounded source client")
            || message.contains("Source response")
            || message.contains("Unsupported source charset")
            || message.contains("Encoded source responses")
            || message.contains("Unsupported source response framing")
            || message.contains("Ambiguous source response framing")
            || message.contains("Source document")
            || message.contains("Downloaded source hash mismatch")
            || message.contains("Source URL")
        {
            return "acquisition.network_failed";
        }
        if message.contains("Reviewed catalog hash mismatch")
            || message.contains("Catalog must use")
            || message.contains("Automatic acquisition requires")
            || message.contains("Automatic source pretraining requires")
            || message.contains("Version-2 source is missing")
            || message.contains("Duplicate content is assigned across reviewed source splits")
            || message.contains("Catalog gap selection must contain")
            || message.contains("Repository family is assigned across acquisition splits")
            || message.contains("Catalog lacks")
            || message.contains("Invalid or duplicate catalog")
            || message.contains("Catalog source")
            || message.contains("Catalog provenance")
            || message.contains("Catalog priority")
            || message.contains("Catalog discovery lineage")
            || message.contains("Catalog-derived acquisition plan")
            || message.contains("Invalid catalog digest")
        {
            return "acquisition.catalog_invalid";
        }
        if message.contains("Source preparation")
            || message.contains("Source manifest")
            || message.contains("Source path")
            || message.contains("Source is")
            || message.contains("Source contains")
            || message.contains("Normalized source")
            || message.contains("Prepared RAG")
            || message.contains("Reference, validation and test sources")
            || message.contains("Exact paragraph overlap")
            || message.contains("Duplicate content crosses")
            || message.contains("Selected source does not match")
            || message.contains("Preparation")
            || message.contains("Source continuation")
        {
            return "acquisition.preparation_failed";
        }
    }
    "acquisition.failed"
}

/// Claim and execute one durable acquisition request using an optional pinned
/// `SourcePretrainingJobProfile`. Failures retain only a bounded static reason tag.
pub async fn execute_next_gap_acquisition_job_with_profile(
    store: &Store,
    worker_id: &str,
    source_pretraining_profile: Option<&SourcePretrainingJobProfile>,
) -> Result<Option<crate::store::evolution_acquisition_jobs::EvolutionAcquisitionJob>> {
    use crate::store::evolution_acquisition_jobs::MAX_LEASE_SECONDS;

    if let Some(profile) = source_pretraining_profile {
        profile.validate()?;
    }
    let Some(job) = store.claim_evolution_acquisition_job(worker_id, MAX_LEASE_SECONDS)? else {
        return Ok(None);
    };
    let lease_token = job
        .lease_token
        .as_deref()
        .context("Claimed acquisition job has no lease token")?;
    let acquired = acquire_gap_v2_for_evolution(
        store,
        &job.id,
        lease_token,
        &job.task_id,
        &job.capability,
        Path::new(&job.catalog_path),
        &job.catalog_sha256,
        Path::new(&job.output_bundle),
        &job.skill,
        source_pretraining_profile,
    )
    .await;
    match acquired {
        Ok(report) => Ok(Some(store.complete_evolution_acquisition_job(
            &job.id,
            lease_token,
            report,
        )?)),
        Err(error) => Ok(Some(store.fail_evolution_acquisition_job(
            &job.id,
            lease_token,
            sanitize_acquisition_error_reason(&error),
        )?)),
    }
}

/// Claim and execute one durable acquisition request. The job contains the
/// only catalog/output paths consumed by this worker; no model-provided values
/// enter the acquisition boundary. Crashed claims are recovered by the Store
/// lease protocol, and failures retain only a bounded stable reason code.
pub async fn execute_next_gap_acquisition_job(
    store: &Store,
    worker_id: &str,
) -> Result<Option<crate::store::evolution_acquisition_jobs::EvolutionAcquisitionJob>> {
    execute_next_gap_acquisition_job_with_profile(store, worker_id, None).await
}

/// Return capabilities named by an exact reviewed catalog that explicitly
/// allows automatic acquisition. Every catalog row is validated before its
/// capabilities can be used to queue a gap; this performs no network access.
pub fn automatic_catalog_capabilities(
    catalog_path: &Path,
    expected_sha256: &str,
) -> Result<BTreeSet<String>> {
    if !acquisition::valid_sha256(expected_sha256) {
        bail!("Catalog hash must be lowercase SHA-256")
    }
    let bytes = security::read_regular_bytes(catalog_path, MAX_CATALOG_BYTES)?;
    ensure!(
        sha256(&bytes) == expected_sha256,
        "Reviewed catalog hash mismatch"
    );
    let parsed: Catalog =
        serde_json::from_value(crate::strict_json::value(&bytes, MAX_CATALOG_BYTES)?)
            .context("Catalog must use the strict versioned source schema")?;
    validate_catalog_header(&parsed)?;
    ensure!(
        parsed.format_version == 2 && parsed.automatic_acquisition_approved,
        "Automatic gap scanning requires a reviewed, preapproved version-2 catalog"
    );

    let mut ids = BTreeSet::new();
    let mut urls = BTreeSet::new();
    let mut capabilities = BTreeSet::new();
    for source in &parsed.sources {
        validate_catalog_entry(source, &mut ids, &mut urls)?;
        capabilities.extend(source.capabilities.iter().cloned());
    }
    if let Some(binding) = parsed.discovery_binding {
        ensure!(
            uuid::Uuid::parse_str(&binding.task_id).is_ok()
                && crate::registry::identifier(&binding.capability)
                && binding.gap_event_id > 0
                && acquisition::valid_sha256(&binding.gap_checksum)
                && acquisition::valid_sha256(&binding.draft_sha256)
                && acquisition::valid_sha256(&binding.draft_result_sha256)
                && capabilities.contains(&binding.capability),
            "Catalog discovery lineage is malformed or does not include its capability"
        );
    }
    Ok(capabilities)
}

#[allow(clippy::too_many_arguments)]
async fn acquire_gap_v2_inner(
    store: &Store,
    acquisition_job_id: Option<&str>,
    acquisition_lease_token: Option<&str>,
    task: &str,
    capability: &str,
    catalog_path: &Path,
    expected_sha256: &str,
    output_bundle: &Path,
    skill: &str,
    source_pretraining_profile: Option<&SourcePretrainingJobProfile>,
) -> Result<Value> {
    ensure_new_output_target(output_bundle)?;
    let staging = private_staging_sibling(output_bundle)?;
    let result = async {
        let report = acquire_gap_v2_staged(
            store,
            acquisition_job_id,
            acquisition_lease_token,
            task,
            capability,
            catalog_path,
            expected_sha256,
            &staging,
            skill,
            source_pretraining_profile,
        )
        .await?;
        publish_staged_directory(&staging, output_bundle)?;
        Ok(report)
    }
    .await;
    if result.is_err() {
        remove_staging_directory(&staging)?;
    }
    result
}

#[allow(clippy::too_many_arguments)]
async fn acquire_gap_v2_staged(
    store: &Store,
    acquisition_job_id: Option<&str>,
    acquisition_lease_token: Option<&str>,
    task: &str,
    capability: &str,
    catalog_path: &Path,
    expected_sha256: &str,
    output_bundle: &Path,
    skill: &str,
    source_pretraining_profile: Option<&SourcePretrainingJobProfile>,
) -> Result<Value> {
    if !acquisition::valid_sha256(expected_sha256)
        || !crate::registry::identifier(capability)
        || !crate::registry::identifier(skill)
    {
        bail!("Invalid catalog digest, capability or retrieval skill")
    }
    if !store.skills()?.iter().any(|entry| entry.id == skill) {
        bail!("Unknown retrieval skill")
    }
    let gap = gaps::prepare_for_evolution(store, task, capability)?;
    if gap.available_now {
        bail!("Capability is already available; reuse it before source acquisition")
    }
    let catalog_bytes = security::read_regular_bytes(catalog_path, MAX_CATALOG_BYTES)?;
    if sha256(&catalog_bytes) != expected_sha256 {
        bail!("Reviewed catalog hash mismatch")
    }
    let parsed: Catalog = serde_json::from_value(crate::strict_json::value(
        &catalog_bytes,
        MAX_CATALOG_BYTES,
    )?)
    .context("Catalog must use the strict versioned source schema")?;
    validate_catalog_header(&parsed)?;
    if parsed.format_version != 2 || !parsed.automatic_acquisition_approved {
        bail!("Automatic acquisition requires a reviewed version-2 catalog authorization")
    }
    if parsed.automatic_training_approved
        && (parsed.format_version != 2 || !parsed.automatic_acquisition_approved)
    {
        bail!("Automatic source pretraining requires a separate reviewed training opt-in")
    }

    let mut ids = BTreeSet::new();
    let mut urls = BTreeSet::new();
    let mut selected = Vec::new();
    for source in &parsed.sources {
        let url = validate_catalog_entry(source, &mut ids, &mut urls)?;
        if source.capabilities.iter().any(|entry| entry == capability) {
            selected.push(SelectedSource {
                id: source.id.clone(),
                url: url.to_string(),
                sha256: source.sha256.clone(),
                source: source.source.clone(),
                license: source.license.clone(),
                priority: source.priority,
                split: source.split,
                repository_family_id: repository_family_id(
                    source.repository_family_id.as_deref(),
                    &url,
                ),
            });
        }
    }
    selected.sort_by(|left, right| {
        left.priority
            .cmp(&right.priority)
            .then_with(|| left.id.cmp(&right.id))
    });
    if selected.is_empty() {
        bail!("Reviewed catalog has no exact match for the recorded capability gap")
    }

    let mut selected_sources = Vec::new();
    let mut split_by_hash = BTreeMap::<String, acquisition::SourceSplit>::new();
    let mut duplicate_count = 0usize;
    let mut split_policy = BTreeMap::new();
    for source in selected {
        let split = source
            .split
            .context("Version-2 source is missing its declared split")?;
        if let Some(previous) = split_by_hash.get(&source.sha256) {
            if *previous != split {
                bail!("Duplicate content is assigned across reviewed source splits")
            }
            duplicate_count += 1;
            continue;
        }
        split_by_hash.insert(source.sha256.clone(), split);
        split_policy.insert(source.id.clone(), split);
        selected_sources.push(source);
    }
    let unique_splits = split_policy.values().copied().collect::<BTreeSet<_>>();
    if selected_sources.len() < 3 || unique_splits.len() != 3 {
        bail!("Catalog gap selection must contain reference, validation and test sources")
    }
    let mut repository_splits = BTreeMap::new();
    for source in &selected_sources {
        let split = source.split.context("Reviewed source split is missing")?;
        if let Some(previous) = repository_splits.insert(source.repository_family_id.clone(), split)
        {
            if previous != split {
                bail!("Repository family is assigned across acquisition splits")
            }
        }
    }

    let plan = json!({
        "format_version": 1,
        "reviewer": parsed.reviewer,
        "acquisition_approved": true,
        "sources": selected_sources.iter().map(|source| json!({
            "id": source.id,
            "url": source.url,
            "sha256": source.sha256,
            "source": source.source,
            "license": source.license,
            "repository_family_id": source.repository_family_id
        })).collect::<Vec<_>>()
    });
    let plan_bytes = serde_json::to_vec_pretty(&plan)?;
    if plan_bytes.len() > 32_000 {
        bail!("Catalog-derived acquisition plan exceeds its bound")
    }
    create_private_output(output_bundle)?;
    let plan_path = output_bundle.join("catalog-acquisition-plan.json");
    let mut plan_file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW)
        .open(&plan_path)?;
    plan_file.write_all(&plan_bytes)?;
    plan_file.sync_all()?;
    let plan_sha256 = sha256(&plan_bytes);
    let acquired = acquisition::acquire_preapproved_catalog_plan(&plan_path, &plan_sha256).await?;

    let current_gap = gaps::prepare_for_evolution(store, task, capability)?;
    if current_gap.gap_event_id != gap.gap_event_id
        || current_gap.gap_checksum != gap.gap_checksum
        || current_gap.available_now
    {
        bail!("Recorded capability gap changed or became available during source acquisition")
    }

    let source_root = output_bundle.join("acquired");
    let acquisition_report = acquired.write_reviewed_splits(
        &source_root,
        &parsed.reviewer,
        &split_policy,
        acquisition::lineage::CatalogBinding {
            format_version: 1,
            catalog_sha256: expected_sha256.to_owned(),
            reviewer: parsed.reviewer.clone(),
            automatic_acquisition_approved: parsed.automatic_acquisition_approved,
            automatic_training_approved: parsed.automatic_training_approved,
            task_id: task.to_owned(),
            gap_event_id: gap.gap_event_id,
            gap_checksum: gap.gap_checksum.clone(),
            capability: capability.to_owned(),
        },
    )?;
    let manifest = source_root.join("sources.json");
    let manifest_bytes = security::read_regular_bytes(&manifest, 32_000)?;
    let manifest_sha256 = sha256(&manifest_bytes);
    let prepared = preparation::prepare_for_evolution(&source_root, &manifest, &manifest_sha256)?;
    let prepared_root = output_bundle.join("prepared");
    let prepared_report = prepared.write(&prepared_root)?;
    let source_families = selected_sources
        .iter()
        .map(|source| (source.id.clone(), source.repository_family_id.clone()))
        .collect::<BTreeMap<_, _>>();
    let source_pretraining_report = super::source_pretraining::prepare(
        &prepared_root,
        &output_bundle.join("source-pretraining"),
        &source_families,
        task,
        capability,
        gap.gap_event_id,
        &gap.gap_checksum,
        parsed.automatic_training_approved,
        expected_sha256,
    )?;
    let current_gap = gaps::prepare_for_evolution(store, task, capability)?;
    if current_gap.gap_event_id != gap.gap_event_id
        || current_gap.gap_checksum != gap.gap_checksum
        || current_gap.available_now
    {
        bail!("Recorded capability gap changed or became available before reference indexing")
    }
    let index = super::knowledge::ingest_reviewed_references_for_evolution(
        store,
        skill,
        &source_root,
        &manifest,
        &manifest_sha256,
    )?;
    let source_training = match (parsed.automatic_training_approved, acquisition_job_id) {
        (true, Some(acquisition_job_id)) => Some(enqueue_source_pretraining(
            store,
            acquisition_job_id,
            acquisition_lease_token
                .context("Automatic source pretraining requires an acquisition lease")?,
            expected_sha256,
            gap.gap_event_id,
            &gap.gap_checksum,
            &output_bundle.join("source-pretraining"),
            &source_pretraining_report,
            source_pretraining_profile,
        )?),
        (true, None) => Some(json!({
            "state":"not_enqueued",
            "reason":"durable_acquisition_job_required",
            "learned_competence_claimed":false
        })),
        (false, _) => None,
    };
    let prepared_report_bytes = serde_json::to_vec_pretty(&prepared_report)?;
    let report = json!({
        "format_version": 1,
        "catalog_sha256": expected_sha256,
        "catalog_reviewer": parsed.reviewer,
        "automatic_acquisition_approved": true,
        "task_id": task,
        "gap_event_id": gap.gap_event_id,
        "gap_checksum": gap.gap_checksum,
        "capability": capability,
        "selected_source_ids": split_policy.keys().collect::<Vec<_>>(),
        "duplicate_content_count": duplicate_count,
        "acquisition": acquisition_report,
        "prepared_report_sha256": sha256(&prepared_report_bytes),
        "reference_context_sha256": prepared_report["reference_context_sha256"],
        "reference_index": index,
        "source_pretraining": source_pretraining_report,
        "source_pretraining_examples_created": true,
        "source_pretraining_objective":"source-continuation/v1",
        "source_pretraining_learned_competence_claimed":false,
        "automatic_training_approved": parsed.automatic_training_approved,
        "source_pretraining_job": source_training,
        "reference_context_ready_for_episode_conversion": true,
        "episodes_created": false,
        "episode_conversion_ready": false,
        "episode_conversion": source_episode_conversion_status(),
        "candidate_created": false,
        "model_promoted": false,
        "permissions_granted": false,
        "held_out_indexed": false,
        "external_llm_calls": 0
    });
    let report_bytes = serde_json::to_vec_pretty(&report)?;
    if report_bytes.len() > 65_536 {
        bail!("Catalog acquisition report exceeds its storage bound")
    }
    write_new_private_file(
        &output_bundle.join("evolution-acquisition.json"),
        &report_bytes,
    )?;
    Ok(report)
}

/// Explain why acquired reference text is not emitted as developer-agent
/// episodes. Source continuation has no truthful tool result, verified
/// completion, or Praxis/Noesis action labels, and must not manufacture them.
fn source_episode_conversion_status() -> Value {
    json!({
        "status": "not_created",
        "reason_code": "verified_agent_experience_required",
        "source_continuation_is_developer_episode": false,
        "message": "Acquired source text is prepared only for source-continuation/v1. Developer-agent episodes require verified agent experience or curator-supplied cognitive labels; source text alone provides neither."
    })
}

#[allow(clippy::too_many_arguments)]
fn enqueue_source_pretraining(
    store: &Store,
    acquisition_job_id: &str,
    acquisition_lease_token: &str,
    catalog_sha256: &str,
    gap_event_id: i64,
    gap_checksum: &str,
    source_directory: &Path,
    preparation_report: &Value,
    source_pretraining_profile: Option<&SourcePretrainingJobProfile>,
) -> Result<Value> {
    use crate::store::{
        source_pretraining_datasets::SourceContinuationTrainingSplits,
        training_jobs::{joint_developer_parameter_count, TrainingJobConfig, TrainingJobSpec},
    };

    let owned_default;
    let profile = match source_pretraining_profile {
        Some(profile) => profile,
        None => {
            owned_default = SourcePretrainingJobProfile::default();
            &owned_default
        }
    };
    profile.validate()?;

    let read = |name: &str, limit: usize| -> Result<Vec<u8>> {
        security::read_regular_bytes(&source_directory.join(name), limit)
    };
    let splits = SourceContinuationTrainingSplits {
        train: read("reference.json", 64 * 1024 * 1024)?,
        validation: read("validation.json", 64 * 1024 * 1024)?,
        test: read("test.json", 64 * 1024 * 1024)?,
        manifest: read("manifest.json", 1024 * 1024)?,
    };
    let counts = preparation_report["split_example_counts"]
        .as_object()
        .context("Source continuation report has no split counts")?;
    let examples = |name: &str| -> Result<u32> {
        u32::try_from(
            counts[name]
                .as_u64()
                .context("Source continuation count is not an integer")?,
        )
        .context("Source continuation count exceeds u32")
    };
    let dimensions = profile.dimensions.clone();
    let parameter_count = joint_developer_parameter_count(&dimensions)?;
    let source = format!("catalog:{catalog_sha256}");
    let license = format!("see-source-manifest-sha256:{}", sha256(&splits.manifest));
    let manifest: Value = crate::strict_json::value(&splits.manifest, 1024 * 1024)?;
    ensure!(
        manifest["verified_agent_labels_present"] == false
            && manifest["learned_competence_claimed"] == false
            && manifest["objective"] == "source-continuation/v1",
        "Source continuation manifest contains unsupported labels or objective"
    );
    let spec = TrainingJobSpec {
        format_version: 2,
        capability: "developer.agent.pretraining".into(),
        role: "pretraining".into(),
        architecture_id: cogfabric_jev_model::joint_developer::ARCHITECTURE_ID.into(),
        architecture_revision: cogfabric_jev_model::joint_developer::ARCHITECTURE_REVISION.into(),
        trainer_id: crate::store::training_jobs::JOINT_DEVELOPER_TRAINER_ID.into(),
        trainer_revision: crate::store::training_jobs::JOINT_DEVELOPER_TRAINER_REVISION.into(),
        trainer_config: Some(TrainingJobConfig::SourceContinuation {
            train_examples: examples("reference")?,
            validation_examples: examples("validation")?,
            test_examples: examples("test")?,
            learning_rate_micros: profile.learning_rate_micros,
            dimensions,
            execution: profile.execution.clone(),
        }),
        dataset_sha256: sha256(&splits.manifest),
        train_split_sha256: sha256(&splits.train),
        validation_split_sha256: sha256(&splits.validation),
        test_split_sha256: sha256(&splits.test),
        source,
        license,
        seed: profile.seed,
        max_epochs: 1,
        max_updates: profile.max_updates,
        max_trainable_parameters: u32::try_from(parameter_count)?,
        max_wall_seconds: profile.max_wall_seconds,
        max_cuda_vram_bytes: profile.max_cuda_vram_bytes,
    };
    let job = store.create_source_continuation_training_job_for_acquisition(
        acquisition_job_id,
        acquisition_lease_token,
        catalog_sha256,
        gap_event_id,
        gap_checksum,
        spec,
        splits,
    )?;
    Ok(json!({
        "job_id":job.id,
        "state":job.state,
        "objective":"source-continuation/v1",
        "automatic":true,
        "executable_candidate":false,
        "verified_agent_labels_present":false,
        "learned_competence_claimed":false
    }))
}

fn create_private_output(path: &Path) -> Result<()> {
    fs::DirBuilder::new()
        .mode(0o700)
        .create(path)
        .context("Output bundle must be a new directory")
}

fn ensure_new_output_target(path: &Path) -> Result<()> {
    match fs::symlink_metadata(path) {
        Ok(_) => bail!("Acquisition output name is already in use"),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error).context("Inspect acquisition output path"),
    }
}

/// Allocate a private sibling name so publishing the finished bundle is one
/// same-filesystem directory rename. Each lease attempt gets a unique name;
/// a process crash can leave an orphan staging directory without poisoning the
/// durable job's pinned final output path on its next retry.
fn private_staging_sibling(output: &Path) -> Result<PathBuf> {
    let parent = output
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let file_name = output
        .file_name()
        .and_then(|name| name.to_str())
        .filter(|name| !name.is_empty() && *name != "." && *name != "..")
        .context("Acquisition output path has no safe final component")?;
    Ok(parent.join(format!(".{file_name}.staging-{}", uuid::Uuid::new_v4())))
}

fn publish_staged_directory(staging: &Path, output: &Path) -> Result<()> {
    let metadata =
        fs::symlink_metadata(staging).context("Inspect completed acquisition staging")?;
    if !metadata.is_dir() || metadata.file_type().is_symlink() {
        bail!("Acquisition staging path must be a real directory")
    }
    ensure_new_output_target(output)?;
    rename_directory_noreplace(staging, output)
        .context("Atomically publish completed acquisition bundle")?;
    let parent = output
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    if let Err(error) = fs::File::open(parent).and_then(|directory| directory.sync_all()) {
        // Keep the durable job retryable if the final directory entry cannot
        // be synced: move our complete bundle back to the private attempt path
        // so the caller can clean it up and leave the pinned output unused.
        rename_directory_noreplace(output, staging)
            .context("Roll back acquisition bundle after directory sync failure")?;
        return Err(error).context("Persist acquisition bundle publication");
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn rename_directory_noreplace(staging: &Path, output: &Path) -> Result<()> {
    let staging = CString::new(staging.as_os_str().as_bytes())
        .context("Acquisition staging path contains a NUL byte")?;
    let output = CString::new(output.as_os_str().as_bytes())
        .context("Acquisition output path contains a NUL byte")?;
    // Both paths are siblings, so renameat2 keeps publication atomic and
    // RENAME_NOREPLACE prevents a concurrent path creator from being replaced.
    let result = unsafe {
        libc::renameat2(
            libc::AT_FDCWD,
            staging.as_ptr(),
            libc::AT_FDCWD,
            output.as_ptr(),
            libc::RENAME_NOREPLACE,
        )
    };
    if result != 0 {
        return Err(std::io::Error::last_os_error()).context("renameat2 acquisition bundle");
    }
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn rename_directory_noreplace(staging: &Path, output: &Path) -> Result<()> {
    ensure_new_output_target(output)?;
    fs::rename(staging, output).context("rename acquisition bundle")?;
    Ok(())
}

fn remove_staging_directory(staging: &Path) -> Result<()> {
    match fs::symlink_metadata(staging) {
        Ok(metadata) if metadata.is_dir() && !metadata.file_type().is_symlink() => {
            fs::remove_dir_all(staging).context("Remove incomplete acquisition staging directory")
        }
        Ok(metadata) if metadata.file_type().is_symlink() => {
            fs::remove_file(staging).context("Remove incomplete acquisition staging symlink")
        }
        Ok(_) => fs::remove_file(staging).context("Remove incomplete acquisition staging file"),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error).context("Inspect incomplete acquisition staging path"),
    }
}

fn write_new_private_file(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW)
        .open(path)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(())
}

impl Draft<'_> {
    /// Publish a private, unapproved acquisition plan and its discovery record.
    pub fn write(&self, output: &Path) -> Result<Value> {
        if expired(self.started) {
            bail!("Catalog discovery deadline exhausted")
        }
        let current_gap = gaps::prepare_before(
            self.store,
            &self.task,
            &self.capability,
            self.started + DISCOVERY_DEADLINE,
        )?;
        if current_gap.gap_event_id != self.gap.gap_event_id
            || current_gap.gap_checksum != self.gap.gap_checksum
            || current_gap.available_now
        {
            bail!("Recorded capability gap changed or became available")
        }
        if expired(self.started) {
            bail!("Catalog discovery deadline exhausted")
        }
        let manifest_bytes = serde_json::to_vec_pretty(&self.manifest)?;
        if manifest_bytes != self.manifest_bytes
            || self.report["manifest_sha256"].as_str() != Some(sha256(&manifest_bytes).as_str())
            || manifest_bytes.len() > 32_000
        {
            bail!("Generated acquisition plan changed or exceeds its bound")
        }
        let report_bytes = serde_json::to_vec_pretty(&self.report)?;
        if report_bytes.len() > 65_536 || expired(self.started) {
            bail!("Catalog discovery report exceeds its bound or deadline")
        }
        preparation::write_bundle(
            output,
            vec![
                ("acquisition-plan.json", manifest_bytes),
                ("discovery.json", report_bytes),
            ],
        )?;
        Ok(self.report.clone())
    }
}

fn expired(started: Instant) -> bool {
    started.elapsed() > DISCOVERY_DEADLINE
}

fn validate_catalog_header(catalog: &Catalog) -> Result<()> {
    if !matches!(catalog.format_version, 1 | 2)
        || !catalog.catalog_reviewed
        || catalog.reviewer.trim().is_empty()
        || catalog.reviewer.len() > 100
        || catalog.sources.is_empty()
        || catalog.sources.len() > MAX_CATALOG_SOURCES
        || (catalog.format_version == 2 && !catalog.automatic_acquisition_approved)
    {
        bail!("Catalog lacks bounded operator review or source entries")
    }
    if catalog.automatic_training_approved
        && (catalog.format_version != 2 || !catalog.automatic_acquisition_approved)
    {
        bail!("Automatic source pretraining requires a reviewed version-2 training opt-in")
    }
    if catalog.format_version == 2 && catalog.sources.iter().any(|source| source.split.is_none()) {
        bail!("Version 2 catalog requires an explicit source split policy")
    }
    Ok(())
}

fn validate_catalog_entry(
    source: &CatalogSource,
    ids: &mut BTreeSet<String>,
    urls: &mut BTreeSet<String>,
) -> Result<Url> {
    if source.id.len() > 64
        || !crate::registry::identifier(&source.id)
        || !ids.insert(source.id.clone())
    {
        bail!("Invalid or duplicate catalog source identity")
    }
    if !acquisition::valid_sha256(&source.sha256) {
        bail!("Catalog source hash must be lowercase SHA-256")
    }
    if source.source.trim().is_empty()
        || source.source.len() > 100
        || source.license.trim().is_empty()
        || source.license.trim().len() > 128
    {
        bail!("Catalog provenance or license label exceeds its bounds")
    }
    if source
        .repository_family_id
        .as_deref()
        .is_some_and(|family| family.len() > 128 || !crate::registry::identifier(family))
    {
        bail!("Catalog repository-family identity is invalid")
    }
    security::validate_provenance(&source.source, &source.license)?;
    let url = acquisition::parse_source_url(&source.url)?;
    if !urls.insert(url.as_str().to_owned()) {
        bail!("Duplicate catalog source URL")
    }
    if source.priority > 1000 || source.capabilities.is_empty() || source.capabilities.len() > 16 {
        bail!("Catalog priority or capability count is outside its bounds")
    }
    let mut capabilities = BTreeSet::new();
    for entry in &source.capabilities {
        if !crate::registry::identifier(entry) || !capabilities.insert(entry) {
            bail!("Invalid or duplicate catalog capability")
        }
    }
    Ok(url)
}

fn repository_family_id(supplied: Option<&str>, url: &Url) -> String {
    let family = if let Some(supplied) = supplied {
        format!("curated:{supplied}")
    } else {
        let host = url.host_str().unwrap_or("unknown").to_ascii_lowercase();
        let segments = url
            .path_segments()
            .map(|parts| parts.filter(|part| !part.is_empty()).collect::<Vec<_>>())
            .unwrap_or_default();
        if matches!(host.as_str(), "github.com" | "raw.githubusercontent.com")
            && segments.len() >= 2
        {
            format!(
                "github.com/{}/{}",
                segments[0].to_ascii_lowercase(),
                segments[1].trim_end_matches(".git").to_ascii_lowercase()
            )
        } else {
            // Grouping unknown hosts at the host level is conservative: it can
            // reduce training coverage, but cannot split a host's sources across
            // train and held-out partitions without an explicit curator pin.
            format!("host:{host}")
        }
    };
    format!("repo-family.{}", &sha256(family.as_bytes())[..24])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prepared_acquisition_sources_are_pinned_into_a_non_executable_training_job() {
        use crate::store::evolution_acquisition_jobs::EvolutionAcquisitionJobSpec;
        use serde_json::json;

        let store = Store::in_memory().unwrap();
        crate::store::bootstrap(&store).unwrap();
        store
            .ensure_skill(
                "developer.agent",
                "Developer source references",
                &["rust".into()],
            )
            .unwrap();
        let task = store
            .create_task("Acquire developer source material", "standard")
            .unwrap();
        let gap_event_id = store
            .event_with_id(
                &task,
                "capability_gap",
                "praxis",
                json!({"missing":["developer.agent"]}),
            )
            .unwrap() as i64;
        let gap_payload: String = store
            .lock()
            .unwrap()
            .query_row(
                "SELECT payload FROM events WHERE id=?1",
                [gap_event_id],
                |row| row.get(0),
            )
            .unwrap();
        let gap_checksum = sha256(gap_payload.as_bytes());
        let catalog_sha256 = "a".repeat(64);
        let root =
            std::env::temp_dir().join(format!("cgf-source-handoff-{}", uuid::Uuid::new_v4()));
        fs::create_dir(&root).unwrap();
        let acquisition = store
            .create_evolution_acquisition_job(EvolutionAcquisitionJobSpec {
                task_id: task.clone(),
                capability: "developer.agent".into(),
                gap_event_id,
                gap_checksum: gap_checksum.clone(),
                catalog_path: root.join("catalog.json").to_string_lossy().into_owned(),
                catalog_sha256: catalog_sha256.clone(),
                output_bundle: root.join("bundle").to_string_lossy().into_owned(),
                skill: "developer.agent".into(),
            })
            .unwrap();
        let claimed = store
            .claim_evolution_acquisition_job("test.acquisition.worker", 300)
            .unwrap()
            .unwrap();
        assert_eq!(claimed.id, acquisition.id);
        let lease_token = claimed.lease_token.unwrap();

        let prepared = root.join("prepared");
        fs::create_dir(&prepared).unwrap();
        let source_rows = [
            (
                "reference",
                "reference",
                "Reference text for source continuation.",
            ),
            (
                "validation",
                "validation",
                "Validation text for source continuation.",
            ),
            (
                "test",
                "test",
                "Held-out test text for source continuation.",
            ),
        ];
        let reference_bytes = serde_json::to_vec(&json!({
            "format_version":1,
            "sources":[{"id":"reference","body":source_rows[0].2}]
        }))
        .unwrap();
        let held_out_bytes = serde_json::to_vec(&json!({
            "validation":source_rows[1].2,
            "test":source_rows[2].2
        }))
        .unwrap();
        fs::write(prepared.join("reference-context.json"), &reference_bytes).unwrap();
        fs::write(prepared.join("held-out.json"), &held_out_bytes).unwrap();
        let acquisition_report = json!({
            "untrusted_data":true,
            "catalog_binding":{
                "task_id":task,
                "capability":"developer.agent",
                "gap_event_id":gap_event_id,
                "gap_checksum":gap_checksum,
                "automatic_training_approved":true,
                "catalog_sha256":catalog_sha256
            }
        });
        let report = json!({
            "format_version":3,
            "untrusted_data":true,
            "candidate_created":false,
            "model_promoted":false,
            "reference_context_sha256":sha256(&reference_bytes),
            "held_out_sha256":sha256(&held_out_bytes),
            "sources":source_rows.iter().map(|(id, split, body)| json!({
                "id":id,
                "split":split,
                "license":"CC0-1.0",
                "normalized_sha256":sha256(body.as_bytes()),
                "duplicate_of":null,
                "repository_family_id":format!("family.{split}")
            })).collect::<Vec<_>>(),
            "acquisition":{"report_json":acquisition_report.to_string()}
        });
        fs::write(
            prepared.join("report.json"),
            serde_json::to_vec(&report).unwrap(),
        )
        .unwrap();
        let families = BTreeMap::from([
            ("reference".to_owned(), "family.reference".to_owned()),
            ("validation".to_owned(), "family.validation".to_owned()),
            ("test".to_owned(), "family.test".to_owned()),
        ]);
        let mut mismatched_families = families.clone();
        mismatched_families.insert("reference".into(), "family.other".into());
        assert!(crate::evolution::source_pretraining::prepare(
            &prepared,
            &root.join("mismatched-source-pretraining"),
            &mismatched_families,
            &acquisition.task_id,
            &acquisition.capability,
            gap_event_id,
            &gap_checksum,
            true,
            &catalog_sha256,
        )
        .is_err());
        let source_dir = root.join("source-pretraining");
        let preparation_report = crate::evolution::source_pretraining::prepare(
            &prepared,
            &source_dir,
            &families,
            &acquisition.task_id,
            &acquisition.capability,
            gap_event_id,
            &gap_checksum,
            true,
            &catalog_sha256,
        )
        .unwrap();
        let training = enqueue_source_pretraining(
            &store,
            &acquisition.id,
            &lease_token,
            &catalog_sha256,
            gap_event_id,
            &gap_checksum,
            &source_dir,
            &preparation_report,
            None,
        )
        .unwrap();
        let job_id = training["job_id"].as_str().unwrap();
        let job = store.training_job(job_id).unwrap();
        assert_eq!(training["state"], "queued");
        assert_eq!(training["executable_candidate"], false);
        assert_eq!(job.spec.role, "pretraining");
        assert_eq!(job.spec.capability, "developer.agent.pretraining");
        assert!(job.expert_requirement.is_none());
        let splits = store.source_continuation_training_splits(job_id).unwrap();
        let manifest: Value = serde_json::from_slice(&splits.manifest).unwrap();
        assert_eq!(manifest["automatic_training_approved"], true);
        assert_eq!(manifest["verified_agent_labels_present"], false);
        assert_eq!(manifest["learned_competence_claimed"], false);
        assert_eq!(
            serde_json::from_slice::<Value>(&splits.train).unwrap()["examples"][0]["source_id"],
            "reference"
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn interrupted_acquisition_staging_does_not_block_retry_publication() {
        let root =
            std::env::temp_dir().join(format!("cgf-acquisition-staging-{}", uuid::Uuid::new_v4()));
        fs::create_dir(&root).unwrap();
        let output = root.join("bundle");

        // Model a process crash after creating a staging directory but before
        // the final acquisition report and directory rename.
        let interrupted = private_staging_sibling(&output).unwrap();
        create_private_output(&interrupted).unwrap();
        fs::write(interrupted.join("partial-source.bin"), b"partial").unwrap();
        assert!(!output.exists(), "partial data must stay unpublished");

        // A reclaimed durable job receives a fresh attempt path and can
        // publish its complete bundle to the same pinned final output.
        let retry = private_staging_sibling(&output).unwrap();
        assert_ne!(retry, interrupted);
        create_private_output(&retry).unwrap();
        fs::write(retry.join("evolution-acquisition.json"), b"complete report").unwrap();
        publish_staged_directory(&retry, &output).unwrap();

        assert_eq!(
            fs::read(output.join("evolution-acquisition.json")).unwrap(),
            b"complete report"
        );
        assert!(interrupted.join("partial-source.bin").exists());
        assert!(ensure_new_output_target(&output).is_err());
        let conflict = private_staging_sibling(&output).unwrap();
        create_private_output(&conflict).unwrap();
        fs::write(conflict.join("marker"), b"must not replace output").unwrap();
        assert!(publish_staged_directory(&conflict, &output).is_err());
        assert_eq!(
            fs::read(output.join("evolution-acquisition.json")).unwrap(),
            b"complete report"
        );
        remove_staging_directory(&conflict).unwrap();
        remove_staging_directory(&interrupted).unwrap();
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn catalog_schema_rejects_duplicate_capabilities_and_unreviewed_catalogs() {
        let duplicate = json!({
            "format_version":1,"reviewer":"operator","catalog_reviewed":true,
            "sources":[{"id":"docs.runtime","url":"https://docs.example.org/a.txt",
                "sha256":"a".repeat(64),"source":"upstream docs","license":"CC0",
                "capabilities":["rust.s1","rust.s1"],"priority":10}]
        });
        let parsed: Catalog = serde_json::from_value(duplicate).unwrap();
        assert!(validate_catalog_header(&parsed).is_ok());
        assert!(validate_catalog_entry(
            &parsed.sources[0],
            &mut BTreeSet::new(),
            &mut BTreeSet::new()
        )
        .is_err());
        let unreviewed = json!({
            "format_version":1,"reviewer":"operator","catalog_reviewed":false,
            "sources":[{"id":"docs.runtime","url":"https://docs.example.org/a.txt",
                "sha256":"a".repeat(64),"source":"upstream docs","license":"CC0",
                "capabilities":["rust.s1"],"priority":10}]
        });
        let parsed: Catalog = serde_json::from_value(unreviewed).unwrap();
        assert!(validate_catalog_header(&parsed).is_err());
    }

    #[test]
    fn catalog_v2_requires_explicit_automatic_approval_and_splits() {
        let source = json!({
            "id":"docs.runtime",
            "url":"https://docs.example.org/a.txt",
            "sha256":"a".repeat(64),
            "source":"upstream documentation",
            "license":"CC0-1.0",
            "capabilities":["rust.s1"],
            "priority":10,
            "split":"reference"
        });
        let approved = json!({
            "format_version":2,
            "reviewer":"operator",
            "catalog_reviewed":true,
            "automatic_acquisition_approved":true,
            "sources":[source]
        });
        let parsed: Catalog = serde_json::from_value(approved.clone()).unwrap();
        assert!(validate_catalog_header(&parsed).is_ok());

        let mut training_opted_in = approved.clone();
        training_opted_in["automatic_training_approved"] = true.into();
        let parsed: Catalog = serde_json::from_value(training_opted_in.clone()).unwrap();
        assert!(validate_catalog_header(&parsed).is_ok());

        training_opted_in["automatic_acquisition_approved"] = false.into();
        let parsed: Catalog = serde_json::from_value(training_opted_in).unwrap();
        assert!(validate_catalog_header(&parsed).is_err());

        let mut no_automatic_approval = approved.clone();
        no_automatic_approval["automatic_acquisition_approved"] = false.into();
        let parsed: Catalog = serde_json::from_value(no_automatic_approval).unwrap();
        assert!(validate_catalog_header(&parsed).is_err());

        let mut no_declared_split = approved;
        no_declared_split["sources"][0]
            .as_object_mut()
            .unwrap()
            .remove("split");
        let parsed: Catalog = serde_json::from_value(no_declared_split).unwrap();
        assert!(validate_catalog_header(&parsed).is_err());
    }

    #[test]
    fn source_only_acquisition_never_claims_verified_developer_episodes() {
        let status = source_episode_conversion_status();
        assert_eq!(status["status"], "not_created");
        assert_eq!(status["reason_code"], "verified_agent_experience_required");
        assert_eq!(status["source_continuation_is_developer_episode"], false);
        assert!(status["message"]
            .as_str()
            .unwrap()
            .contains("source text alone provides neither"));
    }

    #[test]
    fn source_pretraining_profile_allows_cuda_and_preserves_legacy_defaults() {
        use crate::store::training_jobs::{
            JointDeveloperDevice, JointDeveloperPrecision, TrainingJobConfig,
        };

        let root =
            std::env::temp_dir().join(format!("cgf-source-profile-{}", uuid::Uuid::new_v4()));
        fs::create_dir(&root).unwrap();
        let store = Store::open(&root.join("fabric.sqlite3")).unwrap();
        store
            .ensure_skill("docs.s1", "Docs", &["rust".into()])
            .unwrap();
        let task = store.create_task("Learn rust docs", "standard").unwrap();
        let gap_event_id = store
            .event_with_id(
                &task,
                "capability_gap",
                "praxis",
                json!({"format_version":1,"missing":["rust.docs"]}),
            )
            .unwrap() as i64;
        let gap_pin = crate::gaps::recent_capability_gap_pins(&store, 8)
            .unwrap()
            .into_iter()
            .find(|pin| pin.task_id == task && pin.gap_event_id == gap_event_id)
            .unwrap();
        let catalog_path = root.join("catalog.json");
        fs::write(&catalog_path, b"{}").unwrap();
        let catalog_sha256 = sha256(b"{}");
        let output_bundle = root.join("acquisition-output");

        let acquisition = store
            .create_evolution_acquisition_job(
                crate::store::evolution_acquisition_jobs::EvolutionAcquisitionJobSpec {
                    task_id: task.clone(),
                    capability: "rust.docs".into(),
                    gap_event_id,
                    gap_checksum: gap_pin.gap_checksum.clone(),
                    catalog_path: catalog_path.to_string_lossy().into_owned(),
                    catalog_sha256: catalog_sha256.clone(),
                    output_bundle: output_bundle.to_string_lossy().into_owned(),
                    skill: "docs.s1".into(),
                },
            )
            .unwrap();
        let claimed = store
            .claim_evolution_acquisition_job("test.cuda.worker", 300)
            .unwrap()
            .unwrap();
        let lease_token = claimed.lease_token.unwrap();

        let prepared = root.join("prepared");
        fs::create_dir(&prepared).unwrap();
        let source_rows = [
            ("reference", "reference", "fn alpha() { let x = 1; }"),
            ("validation", "validation", "fn beta() { let y = 2; }"),
            ("test", "test", "fn gamma() { let z = 3; }"),
        ];
        let reference_bytes = serde_json::to_vec(&json!({
            "format_version":1,
            "sources":[{"id":"reference","body":source_rows[0].2}]
        }))
        .unwrap();
        let held_out_bytes = serde_json::to_vec(&json!({
            "validation":source_rows[1].2,
            "test":source_rows[2].2
        }))
        .unwrap();
        fs::write(prepared.join("reference-context.json"), &reference_bytes).unwrap();
        fs::write(prepared.join("held-out.json"), &held_out_bytes).unwrap();
        let acquisition_report = json!({
            "untrusted_data":true,
            "catalog_binding":{
                "task_id":task,
                "capability":"rust.docs",
                "gap_event_id":gap_event_id,
                "gap_checksum":gap_pin.gap_checksum,
                "automatic_training_approved":true,
                "catalog_sha256":catalog_sha256
            }
        });
        let report = json!({
            "format_version":3,
            "untrusted_data":true,
            "candidate_created":false,
            "model_promoted":false,
            "reference_context_sha256":sha256(&reference_bytes),
            "held_out_sha256":sha256(&held_out_bytes),
            "sources":source_rows.iter().map(|(id, split, body)| json!({
                "id":id,
                "split":split,
                "license":"CC0-1.0",
                "normalized_sha256":sha256(body.as_bytes()),
                "duplicate_of":null,
                "repository_family_id":format!("family.{split}")
            })).collect::<Vec<_>>(),
            "acquisition":{"report_json":acquisition_report.to_string()}
        });
        fs::write(
            prepared.join("report.json"),
            serde_json::to_vec(&report).unwrap(),
        )
        .unwrap();
        let families = BTreeMap::from([
            ("reference".to_owned(), "family.reference".to_owned()),
            ("validation".to_owned(), "family.validation".to_owned()),
            ("test".to_owned(), "family.test".to_owned()),
        ]);
        let source_dir = root.join("source-pretraining");
        let preparation_report = crate::evolution::source_pretraining::prepare(
            &prepared,
            &source_dir,
            &families,
            &acquisition.task_id,
            &acquisition.capability,
            gap_event_id,
            &gap_pin.gap_checksum,
            true,
            &catalog_sha256,
        )
        .unwrap();

        let default_profile = SourcePretrainingJobProfile::default();
        default_profile.validate().unwrap();
        assert_eq!(default_profile.max_updates, 8);
        assert_eq!(default_profile.max_cuda_vram_bytes, 0);
        assert_eq!(default_profile.dimensions.encoder_width, 16);

        let cuda_profile = SourcePretrainingJobProfile {
            learning_rate_micros: 400,
            seed: 99,
            max_updates: 12,
            max_wall_seconds: 1200,
            max_cuda_vram_bytes: MAX_CUDA_VRAM_BYTES,
            execution: JointDeveloperExecutionSettings {
                device: JointDeveloperDevice::Cuda,
                precision: JointDeveloperPrecision::F16Mixed,
                activation_checkpointing: true,
                gpu_index: 0,
                max_vram_mib: 8192,
                startup_reserve_mib: 2048,
                monitor_interval_seconds: 1,
                loss_scale_millis: 128_000,
                dynamic_loss_scale: true,
                min_loss_scale_millis: 1_000,
                max_loss_scale_millis: 65_536_000,
                loss_scale_growth_interval: 100,
            },
            ..SourcePretrainingJobProfile::default()
        };
        cuda_profile.validate().unwrap();

        let training = enqueue_source_pretraining(
            &store,
            &acquisition.id,
            &lease_token,
            &catalog_sha256,
            gap_event_id,
            &gap_pin.gap_checksum,
            &source_dir,
            &preparation_report,
            Some(&cuda_profile),
        )
        .unwrap();
        let job = store
            .training_job(training["job_id"].as_str().unwrap())
            .unwrap();
        assert_eq!(job.spec.max_cuda_vram_bytes, MAX_CUDA_VRAM_BYTES);
        assert_eq!(job.spec.max_updates, 12);
        assert_eq!(job.spec.max_wall_seconds, 1200);
        assert_eq!(job.spec.seed, 99);
        match job.spec.trainer_config.as_ref().unwrap() {
            TrainingJobConfig::SourceContinuation {
                learning_rate_micros,
                execution,
                ..
            } => {
                assert_eq!(*learning_rate_micros, 400);
                assert_eq!(execution, &cuda_profile.execution);
            }
            _ => unreachable!(),
        }

        let mut invalid_profile = cuda_profile;
        invalid_profile.max_cuda_vram_bytes = MAX_CUDA_VRAM_BYTES + 1;
        assert!(invalid_profile.validate().is_err());

        drop(store);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn acquisition_error_sanitization_returns_bounded_static_tags() {
        let net = anyhow::anyhow!("Source request failed: https://secret.example/token=abc");
        assert_eq!(
            sanitize_acquisition_error_reason(&net),
            "acquisition.network_failed"
        );
        let cat = anyhow::anyhow!("Reviewed catalog hash mismatch");
        assert_eq!(
            sanitize_acquisition_error_reason(&cat),
            "acquisition.catalog_invalid"
        );
        let prep = anyhow::anyhow!("Source preparation deadline exhausted");
        assert_eq!(
            sanitize_acquisition_error_reason(&prep),
            "acquisition.preparation_failed"
        );
        let empty =
            anyhow::anyhow!("Reviewed catalog has no exact match for the recorded capability gap");
        assert_eq!(
            sanitize_acquisition_error_reason(&empty),
            "acquisition.failed"
        );
        for tag in [
            "acquisition.network_failed",
            "acquisition.catalog_invalid",
            "acquisition.preparation_failed",
            "acquisition.failed",
        ] {
            assert!(crate::registry::identifier(tag));
        }
    }
}
