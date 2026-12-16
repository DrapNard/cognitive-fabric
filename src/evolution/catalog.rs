//! Operator-reviewed, hash-pinned catalog discovery for recorded capability gaps.
//!
//! This reads a local catalog only. It does not resolve URLs, fetch documents,
//! create candidates, grant permissions, evaluate skills, or promote artifacts.

use crate::{
    evolution::{acquisition, preparation},
    gaps::{self, Preparation},
    security,
    store::{sha256, Store},
};
use anyhow::{bail, Context, Result};
use serde::Deserialize;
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
    sources: Vec<CatalogSource>,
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
        task,
        capability,
        catalog,
        expected_sha256,
        output_bundle,
        skill,
    )
    .await
}

/// Trusted background Evolution Engine entry point. The worker must select the
/// catalog and output directory from operator configuration; models cannot
/// supply either value. Catalog contents still have to explicitly authorize
/// automatic acquisition and pin every source/split.
pub(crate) async fn acquire_gap_v2_for_evolution(
    store: &Store,
    task: &str,
    capability: &str,
    catalog: &Path,
    expected_sha256: &str,
    output_bundle: &Path,
    skill: &str,
) -> Result<Value> {
    acquire_gap_v2_inner(
        store,
        task,
        capability,
        catalog,
        expected_sha256,
        output_bundle,
        skill,
    )
    .await
}

/// Claim and execute one durable acquisition request. The job contains the
/// only catalog/output paths consumed by this worker; no model-provided values
/// enter the acquisition boundary. Crashed claims are recovered by the Store
/// lease protocol, and failures retain only a bounded stable reason code.
pub async fn execute_next_gap_acquisition_job(
    store: &Store,
    worker_id: &str,
) -> Result<Option<crate::store::evolution_acquisition_jobs::EvolutionAcquisitionJob>> {
    use crate::store::evolution_acquisition_jobs::MAX_LEASE_SECONDS;

    let Some(job) = store.claim_evolution_acquisition_job(worker_id, MAX_LEASE_SECONDS)? else {
        return Ok(None);
    };
    let lease_token = job
        .lease_token
        .as_deref()
        .context("Claimed acquisition job has no lease token")?;
    let acquired = acquire_gap_v2_for_evolution(
        store,
        &job.task_id,
        &job.capability,
        Path::new(&job.catalog_path),
        &job.catalog_sha256,
        Path::new(&job.output_bundle),
        &job.skill,
    )
    .await;
    match acquired {
        Ok(report) => Ok(Some(store.complete_evolution_acquisition_job(
            &job.id,
            lease_token,
            report,
        )?)),
        Err(_) => Ok(Some(store.fail_evolution_acquisition_job(
            &job.id,
            lease_token,
            "acquisition.failed",
        )?)),
    }
}

async fn acquire_gap_v2_inner(
    store: &Store,
    task: &str,
    capability: &str,
    catalog_path: &Path,
    expected_sha256: &str,
    output_bundle: &Path,
    skill: &str,
) -> Result<Value> {
    ensure_new_output_target(output_bundle)?;
    let staging = private_staging_sibling(output_bundle)?;
    let result = async {
        let report = acquire_gap_v2_staged(
            store,
            task,
            capability,
            catalog_path,
            expected_sha256,
            &staging,
            skill,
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

async fn acquire_gap_v2_staged(
    store: &Store,
    task: &str,
    capability: &str,
    catalog_path: &Path,
    expected_sha256: &str,
    output_bundle: &Path,
    skill: &str,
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
            "license": source.license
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
        "reference_context_ready_for_episode_conversion": true,
        "episodes_created": false,
        "episode_conversion_ready": false,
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
}
