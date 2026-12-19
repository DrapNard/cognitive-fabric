//! Assemble currently eligible Store bindings into deterministic episode splits.

use anyhow::{ensure, Context, Result};
use clap::Parser;
use cogfabric::{
    config::Config,
    security,
    store::{
        developer_episode_bindings::{
            CuratedDeveloperEpisodeBinding, EligibleVerifiedDeveloperExperience,
            EligibleVerifiedDeveloperExperienceCursor,
        },
        developer_experiences::VerifiedTrainingExperience,
        joint_developer_datasets::{
            JointDeveloperEpisodeSplits, MAX_EPISODE_SPLIT_BYTES, MAX_SPLIT_MANIFEST_BYTES,
        },
        sha256,
        training_jobs::{TrainingJobConfig, TrainingJobSpec},
        Store,
    },
};
use cogfabric_jev_lab::{
    developer_episode::{prepare, Dataset, PreparedSplits},
    developer_episode_conversion::{convert, ConversionProvenance},
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File, OpenOptions},
    io::Write,
    os::unix::fs::{DirBuilderExt, OpenOptionsExt},
    path::{Path, PathBuf},
    thread,
    time::Duration,
};

const MAX_EXPORT_BYTES: usize = 64 * 1024 * 1024;
const MAX_OUTPUT_BYTES: usize = 256 * 1024 * 1024;
const MAX_BINDINGS: usize = 10_000;

#[derive(Debug, Parser)]
#[command(
    about = "Assemble eligible verified Store experiences into repository-disjoint episode splits"
)]
struct Args {
    #[arg(long)]
    home: Option<PathBuf>,
    /// Hash-pinned curated export from cogfabric-episode-export export-curated.
    #[arg(long)]
    experiences: Option<PathBuf>,
    #[arg(long)]
    experiences_sha256: Option<String>,
    /// Read current eligible curated bindings directly from Store. Requires a
    /// reviewed training-job template; no export file is created.
    #[arg(long, default_value_t = false)]
    store_backed: bool,
    /// New output directory; an existing path is refused. Omit in watch mode.
    #[arg(long)]
    output_dir: Option<PathBuf>,
    /// Optional reviewed TrainingJobSpec template. Split hashes and episode
    /// counts are derived from this assembly before an atomic queued-job handoff.
    #[arg(long)]
    training_job_template: Option<PathBuf>,
    #[arg(long, default_value_t = 20261216)]
    seed: u64,
    #[arg(long, default_value_t = 0.8)]
    train_fraction: f64,
    #[arg(long, default_value_t = 0.1)]
    validation_fraction: f64,
    /// Repeatedly scan eligible Store bindings and enqueue hash-pinned jobs.
    /// Requires --store-backed and a reviewed training-job template.
    #[arg(long, default_value_t = false)]
    watch: bool,
    /// Read and queue at most one ready Store-backed cohort, without writing local dataset files.
    #[arg(long, default_value_t = false)]
    once: bool,
    /// Delay between Store scans in watch mode (1..=3600 seconds).
    #[arg(long, default_value_t = 10)]
    poll_interval_seconds: u64,
    /// Stop after this many distinct queued job identities (1..=100).
    #[arg(long, default_value_t = 100)]
    max_queued_jobs: usize,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct CuratedExport {
    format_version: u32,
    experiences: Vec<CuratedExportedExperience>,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct CuratedExportedExperience {
    binding_id: String,
    binding_sha256: String,
    binding: CuratedDeveloperEpisodeBinding,
    experience: VerifiedTrainingExperience,
    prepared_report_bytes: Vec<u8>,
    prepared_artifact_bytes: Vec<u8>,
    reference_context_bytes: Vec<u8>,
}

#[derive(Serialize)]
struct CuratedExportView<'a> {
    format_version: u32,
    experiences: Vec<&'a CuratedExportedExperience>,
}

#[derive(Serialize)]
struct SplitManifest {
    format_version: u16,
    seed: u64,
    train_fraction: f64,
    validation_fraction: f64,
    test_fraction: f64,
    source_sha256: String,
    curated_export_sha256: String,
    train_sha256: String,
    validation_sha256: String,
    test_sha256: String,
    episode_counts: BTreeMap<String, usize>,
    repository_counts: BTreeMap<String, usize>,
    repository_assignments: BTreeMap<String, String>,
}

#[derive(Serialize)]
struct AssemblyManifest {
    format_version: u16,
    curated_export_sha256: String,
    eligible_bindings: usize,
    assembled_episodes: usize,
    conversions: Vec<ConversionProvenance>,
    held_out_split_files_read: bool,
    held_out_sources_copied: bool,
    permissions_granted: bool,
    candidate_created: bool,
    model_promoted: bool,
    queued_training_job_id: Option<String>,
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        if args.watch {
            args.store_backed
                && !args.once
                && args.experiences.is_none()
                && args.experiences_sha256.is_none()
                && args.training_job_template.is_some()
                && args.output_dir.is_none()
                && (1..=3600).contains(&args.poll_interval_seconds)
                && (1..=100).contains(&args.max_queued_jobs)
        } else if args.store_backed {
            args.once
                && args.experiences.is_none()
                && args.experiences_sha256.is_none()
                && args.training_job_template.is_some()
                && args.output_dir.is_none()
        } else {
            !args.once
                && args.experiences.is_some()
                && args.experiences_sha256.as_deref().is_some_and(is_sha256)
                && args.output_dir.is_some()
        },
        "Use one-shot export input, one-shot --store-backed --once without local output, or --watch with Store-backed input and a reviewed template"
    );
    let training_template = args
        .training_job_template
        .as_ref()
        .map(|path| -> Result<TrainingJobSpec> {
            let bytes = security::read_regular_bytes(
                path,
                cogfabric::store::training_jobs::MAX_JOB_SPEC_BYTES,
            )?;
            serde_json::from_slice(&bytes)
                .context("Parse reviewed joint developer training job template")
        })
        .transpose()?;
    ensure!(
        args.train_fraction.is_finite()
            && args.validation_fraction.is_finite()
            && args.train_fraction > 0.0
            && args.validation_fraction > 0.0
            && args.train_fraction + args.validation_fraction < 1.0,
        "Train and validation fractions must be positive and sum to less than one"
    );

    let cfg = Config::load(args.home, None)?;
    let store = Store::open_existing_with_limit(&cfg.db(), cfg.max_database_bytes)?;
    if args.watch {
        return watch_store(
            &store,
            training_template.expect("watch mode requires a reviewed job template"),
            args.seed,
            args.train_fraction,
            args.validation_fraction,
            args.poll_interval_seconds,
            args.max_queued_jobs,
        );
    }
    if args.once {
        let report = assemble_store_once(
            &store,
            training_template.expect("one-shot Store-backed mode requires a reviewed template"),
            args.seed,
            args.train_fraction,
            args.validation_fraction,
        )?;
        println!("{}", serde_json::to_string(&report)?);
        return Ok(());
    }
    let (export, experiences_sha256) = if args.store_backed {
        let rows = load_store_eligible_experiences(&store)?;
        let (bytes, digest) = serialize_curated_export(&rows)?;
        ensure!(
            bytes.len() <= MAX_EXPORT_BYTES,
            "Store-backed experience snapshot exceeds 64 MiB"
        );
        (
            CuratedExport {
                format_version: 1,
                experiences: rows,
            },
            digest,
        )
    } else {
        let path = args.experiences.as_ref().expect("validated input mode");
        let bytes = security::read_regular_bytes(path, MAX_EXPORT_BYTES)?;
        let expected = args
            .experiences_sha256
            .as_deref()
            .expect("validated input mode");
        ensure!(
            sha256(&bytes) == expected,
            "Curated experience export checksum mismatch"
        );
        (serde_json::from_slice(&bytes)?, expected.to_owned())
    };
    let output_dir = args.output_dir.as_deref().expect("validated output path");
    let assembly = assemble_export(
        &store,
        export,
        experiences_sha256,
        training_template,
        args.seed,
        args.train_fraction,
        args.validation_fraction,
        Some(output_dir),
        false,
        None,
    )?
    .context("One-shot assembly unexpectedly entered idle state")?;
    println!("{}", serde_json::to_string(&assembly)?);
    Ok(())
}

fn assemble_store_once(
    store: &Store,
    template: TrainingJobSpec,
    seed: u64,
    train_fraction: f64,
    validation_fraction: f64,
) -> Result<Value> {
    let rows = load_store_eligible_experiences(store)?;
    if let SnapshotReadiness::Idle {
        eligible_bindings,
        repository_families,
    } = snapshot_readiness(&rows)
    {
        return Ok(json!({
            "status":"idle",
            "eligible_bindings":eligible_bindings,
            "repository_families":repository_families,
            "required_repository_families":3,
            "queued_training_job_id":null,
            "local_dataset_files_written":false,
            "permissions_granted":false,
            "candidate_created":false,
            "model_promoted":false
        }));
    }
    let (snapshot_bytes, snapshot_sha256) = serialize_curated_export(&rows)?;
    ensure!(
        snapshot_bytes.len() <= MAX_EXPORT_BYTES,
        "Store-backed experience snapshot exceeds 64 MiB"
    );
    let export = CuratedExport {
        format_version: 1,
        experiences: rows,
    };
    let Some(assembly) = assemble_export(
        store,
        export,
        snapshot_sha256,
        Some(template),
        seed,
        train_fraction,
        validation_fraction,
        None,
        true,
        None,
    )?
    else {
        return Ok(json!({
            "status":"idle",
            "queued_training_job_id":null,
            "local_dataset_files_written":false,
            "permissions_granted":false,
            "candidate_created":false,
            "model_promoted":false
        }));
    };
    Ok(json!({
        "status":"queued",
        "assembly":assembly,
        "local_dataset_files_written":false,
        "permissions_granted":false,
        "candidate_created":false,
        "model_promoted":false
    }))
}

fn watch_store(
    store: &Store,
    template: TrainingJobSpec,
    seed: u64,
    train_fraction: f64,
    validation_fraction: f64,
    poll_interval_seconds: u64,
    max_queued_jobs: usize,
) -> Result<()> {
    ensure!(
        (1..=3600).contains(&poll_interval_seconds) && (1..=100).contains(&max_queued_jobs),
        "Watch poll interval and max queued jobs exceed their bounds"
    );
    let profile_sha256 =
        assembly_profile_sha256(&template, seed, train_fraction, validation_fraction)?;
    let mut idle_state = None;
    loop {
        let state = store.developer_episode_assembly_watermark_state(&profile_sha256)?;
        if state.job_ids.len() >= max_queued_jobs {
            return Ok(());
        }
        let (rows, through_cursor) =
            load_store_eligible_experiences_after(store, state.cursor.as_ref())?;
        match snapshot_readiness(&rows) {
            SnapshotReadiness::Idle {
                eligible_bindings,
                repository_families,
            } => {
                let idle_pair = (eligible_bindings, repository_families);
                if idle_state != Some(idle_pair) {
                    println!(
                        "{}",
                        json!({
                            "watch":true,
                            "status":"idle",
                            "eligible_bindings":eligible_bindings,
                            "repository_families":repository_families,
                            "required_repository_families":3,
                            "queued_jobs":state.job_ids.len(),
                            "max_queued_jobs":max_queued_jobs,
                            "permissions_granted":false,
                            "candidate_created":false,
                            "model_promoted":false
                        })
                    );
                    idle_state = Some(idle_pair);
                }
            }
            SnapshotReadiness::Ready => {
                idle_state = None;
                let (snapshot_bytes, snapshot_sha256) = serialize_curated_export(&rows)?;
                let snapshot = CuratedExport {
                    format_version: 1,
                    experiences: rows,
                };
                ensure!(
                    snapshot_bytes.len() <= MAX_EXPORT_BYTES,
                    "Store-backed experience snapshot exceeds 64 MiB"
                );
                let assembly_result = assemble_export(
                    store,
                    snapshot,
                    snapshot_sha256.clone(),
                    Some(template.clone()),
                    seed,
                    train_fraction,
                    validation_fraction,
                    None,
                    true,
                    Some((
                        profile_sha256.as_str(),
                        state.cursor.as_ref(),
                        through_cursor
                            .as_ref()
                            .context("Ready cohort has no scan cursor")?,
                    )),
                );
                let assembly = match assembly_result {
                    Err(error)
                        if error
                            .to_string()
                            .contains("Episode assembly watermark changed") =>
                    {
                        thread::sleep(Duration::from_secs(poll_interval_seconds));
                        continue;
                    }
                    result => result?,
                };
                let Some(assembly) = assembly else {
                    thread::sleep(Duration::from_secs(poll_interval_seconds));
                    continue;
                };
                let job_id = assembly
                    .queued_training_job_id
                    .context("Watch mode must create or recover one queued training job")?;
                if !state.job_ids.contains(&job_id) {
                    let queued_jobs = state.job_ids.len() + 1;
                    println!(
                        "{}",
                        json!({
                            "watch":true,
                            "status":"job_available",
                            "job_id":job_id,
                            "eligible_bindings":assembly.eligible_bindings,
                            "assembled_episodes":assembly.assembled_episodes,
                            "queued_jobs":queued_jobs,
                            "max_queued_jobs":max_queued_jobs,
                            "permissions_granted":false,
                            "candidate_created":false,
                            "model_promoted":false
                        })
                    );
                    if queued_jobs >= max_queued_jobs {
                        return Ok(());
                    }
                }
            }
        }
        thread::sleep(Duration::from_secs(poll_interval_seconds));
    }
}

enum SnapshotReadiness {
    Idle {
        eligible_bindings: usize,
        repository_families: usize,
    },
    Ready,
}

fn snapshot_readiness(rows: &[CuratedExportedExperience]) -> SnapshotReadiness {
    let repository_families = rows
        .iter()
        .map(|row| row.binding.repository.repository_id.as_str())
        .collect::<BTreeSet<_>>()
        .len();
    if rows.len() < 3 || repository_families < 3 {
        SnapshotReadiness::Idle {
            eligible_bindings: rows.len(),
            repository_families,
        }
    } else {
        SnapshotReadiness::Ready
    }
}

#[allow(clippy::too_many_arguments)]
fn assemble_export(
    store: &Store,
    export: CuratedExport,
    experiences_sha256: String,
    training_template: Option<TrainingJobSpec>,
    seed: u64,
    train_fraction: f64,
    validation_fraction: f64,
    output_dir: Option<&Path>,
    idle_on_insufficient: bool,
    watermark: Option<(
        &str,
        Option<&EligibleVerifiedDeveloperExperienceCursor>,
        &EligibleVerifiedDeveloperExperienceCursor,
    )>,
) -> Result<Option<AssemblyManifest>> {
    ensure!(
        export.format_version == 1 && export.experiences.len() <= MAX_BINDINGS,
        "Curated export must contain at most 10000 eligible bindings"
    );
    match snapshot_readiness(&export.experiences) {
        SnapshotReadiness::Idle {
            eligible_bindings,
            repository_families,
        } if idle_on_insufficient => {
            let _ = (eligible_bindings, repository_families);
            return Ok(None);
        }
        SnapshotReadiness::Idle { .. } => {
            anyhow::bail!("At least three current repository families and episodes are required")
        }
        SnapshotReadiness::Ready => {}
    }
    ensure!(
        output_dir.is_some() || idle_on_insufficient,
        "Assembly output directory is required outside watch mode"
    );

    let eligible_count = validate_rows_against_store(store, &export.experiences)?;
    let (dataset, prepared, conversions) = convert_and_split(
        &export.experiences,
        seed,
        train_fraction,
        validation_fraction,
    )?;
    let dataset_bytes = serde_json::to_vec_pretty(&dataset)?;
    ensure!(
        dataset_bytes.len() <= MAX_OUTPUT_BYTES,
        "Assembled episode dataset exceeds 256 MiB"
    );
    for split in ["train", "validation", "test"] {
        ensure!(
            !prepared.datasets[split].episodes.is_empty(),
            "Repository-disjoint split {split} is empty; curate more distinct repository families"
        );
    }

    let split_bytes = prepared
        .datasets
        .iter()
        .map(|(name, split)| Ok((name.clone(), serde_json::to_vec_pretty(split)?)))
        .collect::<Result<BTreeMap<_, _>>>()?;
    for (name, bytes) in &split_bytes {
        ensure!(
            sha256(bytes) == prepared.hashes[name],
            "Prepared {name} split hash does not match the exact bytes to be stored"
        );
    }

    let manifest = SplitManifest {
        format_version: 1,
        seed,
        train_fraction,
        validation_fraction,
        test_fraction: 1.0 - train_fraction - validation_fraction,
        source_sha256: sha256(&dataset_bytes),
        curated_export_sha256: experiences_sha256,
        train_sha256: prepared.hashes["train"].clone(),
        validation_sha256: prepared.hashes["validation"].clone(),
        test_sha256: prepared.hashes["test"].clone(),
        episode_counts: prepared.episode_counts,
        repository_counts: prepared.repository_counts,
        repository_assignments: prepared.repository_assignments,
    };
    let manifest_bytes = serde_json::to_vec_pretty(&manifest)?;
    let pinned_training_spec = training_template
        .map(|template| pin_training_job_to_assembly(template, &split_bytes, &manifest_bytes))
        .transpose()?;
    if pinned_training_spec.is_some() {
        ensure!(
            split_bytes
                .values()
                .all(|bytes| bytes.len() <= MAX_EPISODE_SPLIT_BYTES)
                && manifest_bytes.len() <= MAX_SPLIT_MANIFEST_BYTES,
            "Assembled episode splits exceed durable Store snapshot limits"
        );
    }
    if let Some(output_dir) = output_dir {
        fs::DirBuilder::new()
            .mode(0o700)
            .create(output_dir)
            .context("Output directory must not already exist")?;
        write_new(&output_dir.join("episodes.json"), &dataset_bytes)?;
        for (name, bytes) in &split_bytes {
            write_new(&output_dir.join(format!("{name}.json")), bytes)?;
        }
        write_new(&output_dir.join("split-manifest.json"), &manifest_bytes)?;
    }
    let queued_training_job_id = if let Some(spec) = pinned_training_spec {
        ensure!(
            validate_rows_against_store(store, &export.experiences)? == eligible_count,
            "Eligible verified experience set changed during episode assembly"
        );
        let splits = JointDeveloperEpisodeSplits {
            train: split_bytes["train"].clone(),
            validation: split_bytes["validation"].clone(),
            test: split_bytes["test"].clone(),
            manifest: manifest_bytes.clone(),
        };
        let (job, stored) = if let Some((profile, expected, next)) = watermark {
            let (job, stored, _) = store
                .create_joint_developer_training_job_with_episode_splits_and_watermark(
                    spec, splits, profile, expected, next,
                )?;
            (job, stored)
        } else {
            store.create_joint_developer_training_job_with_episode_splits(spec, splits)?
        };
        ensure!(
            stored.job_id == job.id
                && stored.train_sha256 == prepared.hashes["train"]
                && stored.validation_sha256 == prepared.hashes["validation"]
                && stored.test_sha256 == prepared.hashes["test"],
            "Store returned episode pins that differ from the assembled dataset"
        );
        Some(job.id)
    } else {
        None
    };
    let assembly = AssemblyManifest {
        format_version: 1,
        curated_export_sha256: manifest.curated_export_sha256.clone(),
        eligible_bindings: eligible_count,
        assembled_episodes: dataset.episodes.len(),
        conversions,
        held_out_split_files_read: false,
        held_out_sources_copied: false,
        permissions_granted: false,
        candidate_created: false,
        model_promoted: false,
        queued_training_job_id,
    };
    if let Some(output_dir) = output_dir {
        write_new(
            &output_dir.join("assembly-manifest.json"),
            &serde_json::to_vec_pretty(&assembly)?,
        )?;
        File::open(output_dir)?.sync_all()?;
    }
    Ok(Some(assembly))
}

fn validate_rows_against_store(store: &Store, rows: &[CuratedExportedExperience]) -> Result<usize> {
    let mut identities = BTreeSet::new();
    for row in rows {
        ensure!(
            identities.insert((
                row.binding.task_id.clone(),
                row.binding.acquisition_job_id.clone()
            )),
            "Curated export contains a duplicate task/acquisition binding"
        );
        let current = store
            .eligible_verified_developer_experience(
                &row.binding.task_id,
                &row.binding.acquisition_job_id,
            )?
            .context("Curated binding is no longer eligible in Store")?;
        ensure!(
            current.binding_id == row.binding_id
                && current.binding_sha256 == row.binding_sha256
                && current.binding == row.binding
                && serde_json::to_value(&current.experience)?
                    == serde_json::to_value(&row.experience)?
                && current.prepared_report_bytes == row.prepared_report_bytes
                && current.prepared_artifact_bytes == row.prepared_artifact_bytes
                && current.reference_context_bytes == row.reference_context_bytes,
            "Curated binding or source bytes are no longer eligible in Store"
        );
    }
    Ok(identities.len())
}

fn load_store_eligible_experiences(store: &Store) -> Result<Vec<CuratedExportedExperience>> {
    Ok(load_store_eligible_experiences_after(store, None)?.0)
}

fn load_store_eligible_experiences_after(
    store: &Store,
    after: Option<&EligibleVerifiedDeveloperExperienceCursor>,
) -> Result<(
    Vec<CuratedExportedExperience>,
    Option<EligibleVerifiedDeveloperExperienceCursor>,
)> {
    let mut rows = Vec::new();
    let mut cursor = after.cloned();
    let mut through_cursor = None;
    let mut estimated_bytes = 0usize;
    loop {
        let page = store.list_eligible_verified_developer_experiences(
            cursor.as_ref().map(|value| value.created),
            cursor.as_ref().map(|value| value.binding_id.as_str()),
            128,
        )?;
        ensure!(
            rows.len().saturating_add(page.items.len()) <= MAX_BINDINGS,
            "Eligible Store binding count exceeds 10000"
        );
        for item in page.items {
            let row = curated_export_row(item);
            estimated_bytes = estimated_bytes
                .checked_add(serde_json::to_vec_pretty(&row)?.len())
                .context("Curated Store export byte count overflow")?;
            ensure!(
                estimated_bytes <= MAX_EXPORT_BYTES,
                "Eligible Store experience snapshot exceeds 64 MiB"
            );
            rows.push(row);
        }
        let Some(next) = page.next else { break };
        through_cursor = Some(next.clone());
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
    Ok((rows, through_cursor))
}

fn assembly_profile_sha256(
    template: &TrainingJobSpec,
    seed: u64,
    train_fraction: f64,
    validation_fraction: f64,
) -> Result<String> {
    let profile = serde_json::json!({
        "format_version":1,
        "template":template,
        "seed":seed,
        "train_fraction_bits":train_fraction.to_bits(),
        "validation_fraction_bits":validation_fraction.to_bits(),
    });
    Ok(sha256(&serde_json::to_vec(&profile)?))
}

fn curated_export_row(item: EligibleVerifiedDeveloperExperience) -> CuratedExportedExperience {
    CuratedExportedExperience {
        binding_id: item.binding_id,
        binding_sha256: item.binding_sha256,
        binding: item.binding,
        experience: item.experience,
        prepared_report_bytes: item.prepared_report_bytes,
        prepared_artifact_bytes: item.prepared_artifact_bytes,
        reference_context_bytes: item.reference_context_bytes,
    }
}

fn serialize_curated_export(rows: &[CuratedExportedExperience]) -> Result<(Vec<u8>, String)> {
    ensure!(
        !rows.is_empty() && rows.len() <= MAX_BINDINGS,
        "Curated export must contain 1..=10000 eligible bindings"
    );
    let mut canonical_rows = rows.iter().collect::<Vec<_>>();
    canonical_rows.sort_by(|left, right| {
        left.binding
            .task_id
            .cmp(&right.binding.task_id)
            .then_with(|| {
                left.binding
                    .acquisition_job_id
                    .cmp(&right.binding.acquisition_job_id)
            })
    });
    let bytes = serde_json::to_vec_pretty(&CuratedExportView {
        format_version: 1,
        experiences: canonical_rows,
    })?;
    ensure!(
        bytes.len() <= MAX_EXPORT_BYTES,
        "Curated experience export exceeds 64 MiB"
    );
    let digest = sha256(&bytes);
    Ok((bytes, digest))
}

fn is_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn pin_training_job_to_assembly(
    mut spec: TrainingJobSpec,
    split_bytes: &BTreeMap<String, Vec<u8>>,
    manifest_bytes: &[u8],
) -> Result<TrainingJobSpec> {
    spec.dataset_sha256 = sha256(manifest_bytes);
    spec.train_split_sha256 = sha256(&split_bytes["train"]);
    spec.validation_split_sha256 = sha256(&split_bytes["validation"]);
    spec.test_split_sha256 = sha256(&split_bytes["test"]);
    let episode_count = |name: &str| -> Result<u32> {
        let dataset: Dataset = serde_json::from_slice(&split_bytes[name])?;
        u32::try_from(dataset.episodes.len()).context("Episode count exceeds job profile bound")
    };
    let train_count = episode_count("train")?;
    let validation_count = episode_count("validation")?;
    let test_count = episode_count("test")?;
    let Some(TrainingJobConfig::JointDeveloperEpisodes {
        train_episodes,
        validation_episodes,
        test_episodes,
        ..
    }) = spec.trainer_config.as_mut()
    else {
        anyhow::bail!("Training job template must use the joint developer episode trainer")
    };
    *train_episodes = train_count;
    *validation_episodes = validation_count;
    *test_episodes = test_count;
    spec.validate()?;
    Ok(spec)
}

fn convert_and_split(
    rows: &[CuratedExportedExperience],
    seed: u64,
    train_fraction: f64,
    validation_fraction: f64,
) -> Result<(Dataset, PreparedSplits, Vec<ConversionProvenance>)> {
    let mut rows = rows.iter().collect::<Vec<_>>();
    rows.sort_by(|left, right| {
        left.binding
            .repository
            .repository_id
            .cmp(&right.binding.repository.repository_id)
            .then_with(|| left.binding.task_id.cmp(&right.binding.task_id))
    });
    let mut episodes = Vec::with_capacity(rows.len());
    let mut conversions = Vec::with_capacity(rows.len());
    for row in rows {
        let experience_export = single_experience_export(row)?;
        let experience_export_bytes = serde_json::to_vec(&experience_export)?;
        let converted = convert(
            &row.prepared_report_bytes,
            &row.reference_context_bytes,
            &row.prepared_artifact_bytes,
            &experience_export_bytes,
            &row.binding.prepared_report_sha256,
            &sha256(&experience_export_bytes),
        )?;
        ensure!(
            converted.dataset.episodes.len() == 1,
            "One curated task binding must convert into exactly one episode"
        );
        episodes.extend(converted.dataset.episodes);
        conversions.push(converted.provenance);
    }
    episodes.sort_by(|left, right| {
        left.repository
            .repository_id
            .cmp(&right.repository.repository_id)
            .then_with(|| left.episode_id.cmp(&right.episode_id))
    });
    let dataset = Dataset {
        schema_version: 3,
        episodes,
    };
    let source_bytes = serde_json::to_vec(&dataset)?;
    let prepared = prepare(&source_bytes, seed, train_fraction, validation_fraction)?;
    Ok((dataset, prepared, conversions))
}

fn single_experience_export(row: &CuratedExportedExperience) -> Result<Value> {
    let binding = &row.binding;
    let mut binding_json = json!({
        "task_id": binding.task_id,
        "repository_id": binding.repository.repository_id,
        "repository_url": binding.repository.repository_url,
        "commit": binding.repository.commit,
        "license": binding.repository.license,
        "source_sha256": binding.repository.source_sha256,
        "context_source_ids": binding.context_source_ids,
        "final_target_kind": binding.final_target_kind,
        "answer_labels": null,
        "verification_labels": null,
        "agent_trace_labels": []
    });
    if let Some(final_patch_path) = &binding.final_patch_path {
        binding_json["final_patch_path"] = json!(final_patch_path);
    }
    Ok(json!({
        "format_version": 1,
        "bindings_sha256": row.binding_sha256,
        "reviewer": binding.reviewer,
        "dataset_id": binding.dataset_id,
        "experiences": [{
            "experience": row.experience,
            "binding": binding_json
        }]
    }))
}

fn write_new(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW)
        .open(path)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use cogfabric::store::developer_episode_bindings::CuratedRepositoryBinding;
    use sha2::{Digest, Sha256};

    fn hash(bytes: &[u8]) -> String {
        format!("{:x}", Sha256::digest(bytes))
    }

    fn row(index: usize) -> CuratedExportedExperience {
        let task_id = format!("00000000-0000-4000-8000-{index:012x}");
        let body = "A reviewed source document for the assembly fixture.";
        let artifact = format!("## Source source-a\n\n{body}\n\n");
        let manifest_sha256 = hash(b"reviewed source manifest");
        let artifact_sha256 = hash(artifact.as_bytes());
        let original_sha256 = hash(b"original reference bytes");
        let normalized_sha256 = hash(body.as_bytes());
        let context_bytes = serde_json::to_vec(&json!({
            "format_version":1,
            "manifest_sha256":manifest_sha256,
            "artifact_sha256":artifact_sha256,
            "sources":[{
                "id":"source-a",
                "path":"docs/guide.md",
                "body":body,
                "source":"https://docs.example.test/guide",
                "license":"MIT",
                "original_sha256":original_sha256,
                "normalized_sha256":normalized_sha256,
                "acquisition_url_sha256":null
            }]
        }))
        .unwrap();
        let report_bytes = serde_json::to_vec(&json!({
            "format_version":2,
            "manifest_sha256":manifest_sha256,
            "reviewer":"reviewer",
            "sources_reviewed_by_operator":true,
            "independent_review_proven":false,
            "untrusted_data":true,
            "permissions_granted":false,
            "candidate_created":false,
            "model_promoted":false,
            "artifact_sha256":artifact_sha256,
            "artifact_bytes":artifact.len(),
            "held_out_documents":2,
            "held_out_sha256":hash(b"held out documents"),
            "input_bytes":100,
            "sources":[
                {"id":"source-a","path":"docs/guide.md","source":"https://docs.example.test/guide","license":"MIT","split":"reference","original_sha256":original_sha256,"normalized_sha256":normalized_sha256,"normalized_bytes":body.len(),"duplicate_of":null},
                {"id":"validation","path":"validation.md","source":"fixture","license":"MIT","split":"validation","original_sha256":hash(b"validation"),"normalized_sha256":hash(b"validation normalized"),"normalized_bytes":21,"duplicate_of":null},
                {"id":"test","path":"test.md","source":"fixture","license":"MIT","split":"test","original_sha256":hash(b"test"),"normalized_sha256":hash(b"test normalized"),"normalized_bytes":14,"duplicate_of":null}
            ],
            "cleaning":"utf8-newlines-trailing-whitespace/v1",
            "deduplication":"normalized-document-sha256/v1",
            "split_overlap_check":"exact-normalized-documents-and-paragraphs-at-least-32-bytes/v1",
            "reference_context_sha256":hash(&context_bytes)
        }))
        .unwrap();
        CuratedExportedExperience {
            binding_id: format!("00000000-0000-4000-8000-{index:012x}"),
            binding_sha256: "a".repeat(64),
            binding: CuratedDeveloperEpisodeBinding {
                format_version: 1,
                task_id: task_id.clone(),
                acquisition_task_id: "00000000-0000-4000-8000-000000000003".into(),
                acquisition_job_id: "00000000-0000-4000-8000-000000000004".into(),
                reviewer: "reviewer".into(),
                dataset_id: "dataset".into(),
                catalog_sha256: "b".repeat(64),
                gap_event_id: 1,
                gap_checksum: "c".repeat(64),
                prepared_report_sha256: hash(&report_bytes),
                reference_context_sha256: hash(&context_bytes),
                context_source_ids: vec!["source-a".into()],
                repository: CuratedRepositoryBinding {
                    repository_id: format!("org/repo-{index}"),
                    repository_url: format!("https://example.test/org/repo-{index}"),
                    commit: "0123456789abcdef".into(),
                    license: "MIT".into(),
                    source_sha256: "f".repeat(64),
                },
                final_target_kind:
                    cogfabric::store::developer_episode_bindings::DeveloperEpisodeTargetKind::Text,
                final_patch_path: None,
            },
            experience: VerifiedTrainingExperience {
                format_version: 1,
                task_id,
                mode: "standard".into(),
                objective: "Fix the parser".into(),
                result: "Verified patch".into(),
                checker: "compiled_criterion/v1".into(),
                criterion: Some("fixture".into()),
                result_sha256: hash(b"Verified patch"),
                evidence_sha256: "2".repeat(64),
                episode_record_sha256: "3".repeat(64),
                verification_event_sha256: "4".repeat(64),
                agent_traces: Vec::new(),
            },
            prepared_report_bytes: report_bytes,
            prepared_artifact_bytes: artifact.into_bytes(),
            reference_context_bytes: context_bytes,
        }
    }

    #[test]
    fn converts_bound_experience_to_existing_converter_contract_without_inferred_labels() {
        let value = single_experience_export(&row(1)).unwrap();
        assert_eq!(value["format_version"], 1);
        assert_eq!(
            value["experiences"][0]["experience"]["objective"],
            "Fix the parser"
        );
        assert_eq!(
            value["experiences"][0]["binding"]["context_source_ids"][0],
            "source-a"
        );
        assert!(value["experiences"][0]["binding"]["answer_labels"].is_null());
        assert!(value["experiences"][0]["binding"]["verification_labels"].is_null());
        assert_eq!(
            value["experiences"][0]["binding"]["agent_trace_labels"],
            json!([])
        );
    }

    #[test]
    fn assembles_multiple_pinned_bundles_into_repeatable_repository_disjoint_splits() {
        let rows = vec![row(1), row(2), row(3)];
        let first = convert_and_split(&rows, 71, 0.34, 0.33).unwrap();
        let second = convert_and_split(&rows, 71, 0.34, 0.33).unwrap();
        assert_eq!(first.0.episodes.len(), 3);
        assert_eq!(first.1.hashes, second.1.hashes);
        assert_eq!(
            first.1.repository_assignments,
            second.1.repository_assignments
        );
        assert_eq!(first.2.len(), 3);
        assert!(first
            .1
            .datasets
            .values()
            .all(|split| !split.episodes.is_empty()));
        let repository_sets = ["train", "validation", "test"].map(|name| {
            first.1.datasets[name]
                .episodes
                .iter()
                .map(|episode| episode.repository.repository_id.clone())
                .collect::<BTreeSet<_>>()
        });
        assert!(repository_sets[0].is_disjoint(&repository_sets[1]));
        assert!(repository_sets[0].is_disjoint(&repository_sets[2]));
        assert!(repository_sets[1].is_disjoint(&repository_sets[2]));
    }

    #[test]
    fn training_job_template_is_pinned_to_exact_prepared_split_bytes_and_counts() {
        use cogfabric::store::training_jobs::{
            joint_developer_parameter_count, JOINT_DEVELOPER_ARCHITECTURE_ID,
            JOINT_DEVELOPER_ARCHITECTURE_REVISION, JOINT_DEVELOPER_TRAINER_ID,
            JOINT_DEVELOPER_TRAINER_REVISION,
        };
        use cogfabric_jev_model::joint_developer::JointDeveloperDimensions;

        let rows = vec![row(1), row(2), row(3)];
        let (_, prepared, _) = convert_and_split(&rows, 71, 0.34, 0.33).unwrap();
        let split_bytes = prepared
            .datasets
            .iter()
            .map(|(name, dataset)| (name.clone(), serde_json::to_vec_pretty(dataset).unwrap()))
            .collect::<BTreeMap<_, _>>();
        let manifest = json!({
            "format_version": 1,
            "source_sha256": "a".repeat(64),
            "train_sha256": sha256(&split_bytes["train"]),
            "validation_sha256": sha256(&split_bytes["validation"]),
            "test_sha256": sha256(&split_bytes["test"]),
            "episode_counts": prepared.episode_counts,
            "repository_counts": prepared.repository_counts,
            "repository_assignments": prepared.repository_assignments
        });
        let manifest_bytes = serde_json::to_vec_pretty(&manifest).unwrap();
        let dimensions = JointDeveloperDimensions {
            encoder_width: 4,
            encoder_embedding_width: 2,
            encoder_hidden_width: 4,
            encoder_window: 16,
            praxis_hidden_width: 4,
            praxis_message_width: 1,
            praxis_actions: 2,
            noesis_candidate_width: 1,
            noesis_hidden_width: 4,
            noesis_message_width: 1,
            noesis_candidates: 2,
            decoder_conditioning_width: 4,
            decoder_hidden_width: 4,
            decoder_embedding_width: 2,
        };
        let template = TrainingJobSpec {
            format_version: 2,
            capability: "developer.agent".into(),
            role: "expert".into(),
            architecture_id: JOINT_DEVELOPER_ARCHITECTURE_ID.into(),
            architecture_revision: JOINT_DEVELOPER_ARCHITECTURE_REVISION.into(),
            trainer_id: JOINT_DEVELOPER_TRAINER_ID.into(),
            trainer_revision: JOINT_DEVELOPER_TRAINER_REVISION.into(),
            trainer_config: Some(TrainingJobConfig::JointDeveloperEpisodes {
                train_episodes: 1,
                validation_episodes: 1,
                test_episodes: 1,
                learning_rate_micros: 300,
                max_episode_context_bytes: 4096,
                max_episode_target_bytes: 1024,
                gradient_accumulation: 1,
                micro_batch_size: 1,
                dimensions: dimensions.clone(),
                execution:
                    cogfabric::store::training_jobs::JointDeveloperExecutionSettings::default(),
                parent_candidates: Vec::new(),
                pretraining_parent: None,
            }),
            dataset_sha256: "0".repeat(64),
            train_split_sha256: "1".repeat(64),
            validation_split_sha256: "2".repeat(64),
            test_split_sha256: "3".repeat(64),
            source: "fixture://joint-developer".into(),
            license: "MIT".into(),
            seed: 7,
            max_epochs: 1,
            max_updates: 1,
            max_trainable_parameters: joint_developer_parameter_count(&dimensions).unwrap() as u32,
            max_wall_seconds: 3600,
            max_cuda_vram_bytes: 0,
        };
        let profile = assembly_profile_sha256(&template, 71, 0.34, 0.33).unwrap();
        assert_eq!(
            profile,
            assembly_profile_sha256(&template, 71, 0.34, 0.33).unwrap()
        );
        assert_ne!(
            profile,
            assembly_profile_sha256(&template, 72, 0.34, 0.33).unwrap()
        );
        let pinned = pin_training_job_to_assembly(template, &split_bytes, &manifest_bytes).unwrap();
        let Some(TrainingJobConfig::JointDeveloperEpisodes {
            train_episodes,
            validation_episodes,
            test_episodes,
            ..
        }) = pinned.trainer_config
        else {
            panic!("expected a joint developer training job")
        };
        assert_eq!(
            (train_episodes, validation_episodes, test_episodes),
            (1, 1, 1)
        );
        assert_eq!(pinned.train_split_sha256, sha256(&split_bytes["train"]));
        assert_eq!(
            pinned.validation_split_sha256,
            sha256(&split_bytes["validation"])
        );
        assert_eq!(pinned.test_split_sha256, sha256(&split_bytes["test"]));
        assert_eq!(pinned.dataset_sha256, sha256(&manifest_bytes));
        pinned.validate().unwrap();
    }

    #[test]
    fn store_backed_snapshot_digest_is_stable_across_page_order() {
        let forward = vec![row(1), row(2), row(3)];
        let reverse = vec![row(3), row(2), row(1)];
        let (forward_bytes, forward_digest) = serialize_curated_export(&forward).unwrap();
        let (reverse_bytes, reverse_digest) = serialize_curated_export(&reverse).unwrap();
        assert_eq!(forward_bytes, reverse_bytes);
        assert_eq!(forward_digest, reverse_digest);
        assert_eq!(forward_digest, sha256(&forward_bytes));
    }

    #[test]
    fn watcher_treats_empty_and_too_few_repository_snapshots_as_idle() {
        assert!(matches!(
            snapshot_readiness(&[]),
            SnapshotReadiness::Idle {
                eligible_bindings: 0,
                repository_families: 0
            }
        ));
        assert!(matches!(
            snapshot_readiness(&[row(1), row(2)]),
            SnapshotReadiness::Idle {
                eligible_bindings: 2,
                repository_families: 2
            }
        ));
        assert!(matches!(
            snapshot_readiness(&[row(1), row(2), row(3)]),
            SnapshotReadiness::Ready
        ));
    }

    #[test]
    fn curated_patch_binding_retains_target_kind_and_patch_path_after_assembly() {
        use cogfabric::store::developer_episode_bindings::DeveloperEpisodeTargetKind;

        let patch_text = "--- a/src/lib.rs\n+++ b/src/lib.rs\n@@ -1 +1 @@\n-old\n+new\n";
        let mut patch_row = row(1);
        patch_row.binding.final_target_kind = DeveloperEpisodeTargetKind::Patch;
        patch_row.binding.final_patch_path = Some("src/lib.rs".into());
        patch_row.experience.result = patch_text.into();
        patch_row.experience.result_sha256 = hash(patch_text.as_bytes());

        let export_value = single_experience_export(&patch_row).unwrap();
        assert_eq!(
            export_value["experiences"][0]["binding"]["final_target_kind"],
            "patch"
        );
        assert_eq!(
            export_value["experiences"][0]["binding"]["final_patch_path"],
            "src/lib.rs"
        );

        let text_export_value = single_experience_export(&row(2)).unwrap();
        assert_eq!(
            text_export_value["experiences"][0]["binding"]["final_target_kind"],
            "text"
        );
        assert!(text_export_value["experiences"][0]["binding"]
            .get("final_patch_path")
            .is_none());

        let (dataset, prepared, _) =
            convert_and_split(&[patch_row, row(2), row(3)], 71, 0.34, 0.33).unwrap();
        let assembled = dataset
            .episodes
            .iter()
            .find(|episode| episode.repository.repository_id == "org/repo-1")
            .unwrap();
        assert!(assembled.steps[0].target_text.is_none());
        assert!(assembled.steps[0].target_code.is_none());
        let patch = assembled.steps[0].target_patch.as_ref().unwrap();
        assert_eq!(patch.path, "src/lib.rs");
        assert_eq!(patch.unified_diff, patch_text);

        let split_episode = prepared
            .datasets
            .values()
            .flat_map(|split| split.episodes.iter())
            .find(|episode| episode.repository.repository_id == "org/repo-1")
            .unwrap();
        let split_patch = split_episode.steps[0].target_patch.as_ref().unwrap();
        assert_eq!(split_patch.path, "src/lib.rs");
        assert_eq!(split_patch.unified_diff, patch_text);
    }
}
