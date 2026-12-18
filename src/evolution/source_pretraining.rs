//! Build source-only continuation data without pretending it is verified agent experience.

use crate::store::sha256;
use anyhow::{bail, ensure, Context, Result};
use serde::Serialize;
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::{Read, Write},
    os::unix::fs::{DirBuilderExt, OpenOptionsExt},
    path::Path,
};

const MAX_SOURCE_REPORT_BYTES: usize = 65_536;
const MAX_REFERENCE_BYTES: usize = 2 * 1024 * 1024;
const MAX_HELD_OUT_BYTES: usize = 2 * 1024 * 1024;
const MAX_PREFIX_BYTES: usize = 2 * 1024;
// Keep teacher-forced decoder graphs small enough for a bounded 12 GB GPU run.
const MAX_TARGET_BYTES: usize = 512;
const MAX_EXAMPLES: usize = 100_000;

#[derive(Clone, Debug, Serialize)]
pub struct SourceContinuationExample {
    pub repository_family_id: String,
    pub source_id: String,
    pub license: String,
    pub normalized_source_sha256: String,
    pub prefix_utf8: String,
    pub target_utf8: String,
}

#[derive(Serialize)]
struct Dataset {
    format_version: u16,
    objective: &'static str,
    split: &'static str,
    examples: Vec<SourceContinuationExample>,
}

#[derive(Serialize)]
struct Manifest {
    format_version: u16,
    objective: &'static str,
    task_id: String,
    capability: String,
    gap_event_id: i64,
    gap_checksum: String,
    automatic_training_approved: bool,
    catalog_sha256: String,
    prepared_report_sha256: String,
    reference_context_sha256: String,
    held_out_sha256: String,
    split_sha256: BTreeMap<String, String>,
    split_example_counts: BTreeMap<String, usize>,
    repository_family_assignments: BTreeMap<String, String>,
    verified_agent_labels_present: bool,
    learned_competence_claimed: bool,
}

/// Turn the exact prepared source split into next-chunk continuation examples.
/// Validation/test sources stay held out, and a repository family cannot cross
/// partitions. This is self-supervised source pretraining only: it carries no
/// tool, verifier, Praxis, or Noesis labels.
// The parameters are separate provenance/approval pins; keep them visible at
// this preparation boundary instead of hiding them in a caller-defined blob.
#[allow(clippy::too_many_arguments)]
pub fn prepare(
    prepared_dir: &Path,
    output_dir: &Path,
    source_families: &BTreeMap<String, String>,
    task_id: &str,
    capability: &str,
    gap_event_id: i64,
    gap_checksum: &str,
    automatic_training_approved: bool,
    catalog_sha256: &str,
) -> Result<Value> {
    let report_bytes = read_bundle_file(prepared_dir, "report.json", MAX_SOURCE_REPORT_BYTES)?;
    let reference_bytes =
        read_bundle_file(prepared_dir, "reference-context.json", MAX_REFERENCE_BYTES)?;
    let held_out_bytes = read_bundle_file(prepared_dir, "held-out.json", MAX_HELD_OUT_BYTES)?;
    let report: Value = serde_json::from_slice(&report_bytes).context("Parse prepared report")?;
    let reference: Value =
        serde_json::from_slice(&reference_bytes).context("Parse reference context")?;
    let held_out: BTreeMap<String, String> =
        serde_json::from_slice(&held_out_bytes).context("Parse held-out documents")?;
    ensure!(
        report["format_version"] == 3
            && report["untrusted_data"] == true
            && report["candidate_created"] == false
            && report["model_promoted"] == false,
        "Source continuation requires an acquired, quarantined preparation report"
    );
    let acquisition_report: Value = serde_json::from_str(
        report["acquisition"]["report_json"]
            .as_str()
            .context("Prepared report has no acquisition lineage")?,
    )?;
    let binding = &acquisition_report["catalog_binding"];
    ensure!(
        binding["task_id"] == task_id
            && binding["capability"] == capability
            && binding["gap_event_id"] == gap_event_id
            && binding["gap_checksum"] == gap_checksum
            && binding["automatic_training_approved"] == automatic_training_approved
            && binding["catalog_sha256"] == catalog_sha256
            && acquisition_report["untrusted_data"] == true,
        "Prepared source bundle does not match the pinned acquisition job"
    );
    let reference_sha256 = sha256(&reference_bytes);
    let held_out_sha256 = sha256(&held_out_bytes);
    ensure!(
        report["reference_context_sha256"].as_str() == Some(reference_sha256.as_str())
            && report["held_out_sha256"].as_str() == Some(held_out_sha256.as_str()),
        "Prepared source split checksum mismatch"
    );
    let reference_sources = reference["sources"]
        .as_array()
        .context("Reference context has no sources")?;
    let mut reference_by_id = BTreeMap::new();
    for source in reference_sources {
        let id = source["id"]
            .as_str()
            .context("Reference source id missing")?;
        let body = source["body"]
            .as_str()
            .context("Reference source body missing")?;
        ensure!(
            reference_by_id
                .insert(id.to_owned(), body.to_owned())
                .is_none(),
            "Duplicate source in reference context"
        );
    }

    let source_rows = report["sources"]
        .as_array()
        .context("Prepared report has no source rows")?;
    let mut family_assignments = BTreeMap::new();
    let mut datasets: BTreeMap<String, Vec<SourceContinuationExample>> = [
        ("reference".to_owned(), Vec::new()),
        ("validation".to_owned(), Vec::new()),
        ("test".to_owned(), Vec::new()),
    ]
    .into_iter()
    .collect();
    let mut unique_sources = BTreeSet::new();
    for row in source_rows {
        if !row["duplicate_of"].is_null() {
            continue;
        }
        let id = row["id"].as_str().context("Prepared source id missing")?;
        let split = row["split"]
            .as_str()
            .context("Prepared source split missing")?;
        let family = match row.get("repository_family_id").and_then(Value::as_str) {
            Some(prepared_family) => {
                if let Some(expected_family) = source_families.get(id) {
                    ensure!(
                        expected_family == prepared_family,
                        "Prepared repository-family identity differs from the catalog pin"
                    );
                }
                prepared_family
            }
            None => source_families
                .get(id)
                .map(String::as_str)
                .context("Source is missing its repository-family pin")?,
        };
        ensure!(
            !family.is_empty()
                && family.len() <= 128
                && family.bytes().all(|byte| byte.is_ascii_lowercase()
                    || byte.is_ascii_digit()
                    || b"_.-".contains(&byte)),
            "Invalid source repository-family identity"
        );
        if let Some(previous) = family_assignments.insert(family.to_owned(), split.to_owned()) {
            ensure!(
                previous == split,
                "Repository family crosses acquisition train/validation/test splits"
            );
        }
        let license = row["license"].as_str().context("Source license missing")?;
        let source_hash = row["normalized_sha256"]
            .as_str()
            .context("Normalized source hash missing")?;
        let body = match split {
            "reference" => reference_by_id
                .get(id)
                .cloned()
                .context("Reference source is absent from reference-only context")?,
            "validation" | "test" => held_out
                .get(id)
                .cloned()
                .context("Held-out source is absent from held-out context")?,
            _ => bail!("Unknown prepared source split"),
        };
        ensure!(
            sha256(body.as_bytes()) == source_hash,
            "Prepared source content does not match its normalized hash"
        );
        ensure!(
            unique_sources.insert((id.to_owned(), source_hash.to_owned())),
            "Duplicate source row"
        );
        let examples = continuation_examples(family, id, license, source_hash, &body)?;
        datasets
            .get_mut(split)
            .context("Unknown continuation split")?
            .extend(examples);
    }
    ensure!(
        family_assignments.len() >= 3 && datasets.values().all(|examples| !examples.is_empty()),
        "At least one disjoint source family is required for each split"
    );
    ensure!(
        datasets.values().map(Vec::len).sum::<usize>() <= MAX_EXAMPLES,
        "Source continuation example count exceeds its bound"
    );

    fs::DirBuilder::new()
        .mode(0o700)
        .create(output_dir)
        .context("Source continuation output must be a new directory")?;
    let result = write_datasets(
        output_dir,
        datasets,
        Manifest {
            format_version: 1,
            objective: "source-continuation/v1",
            task_id: task_id.to_owned(),
            capability: capability.to_owned(),
            gap_event_id,
            gap_checksum: gap_checksum.to_owned(),
            automatic_training_approved,
            catalog_sha256: catalog_sha256.to_owned(),
            prepared_report_sha256: sha256(&report_bytes),
            reference_context_sha256: reference_sha256,
            held_out_sha256,
            split_sha256: BTreeMap::new(),
            split_example_counts: BTreeMap::new(),
            repository_family_assignments: family_assignments,
            verified_agent_labels_present: false,
            learned_competence_claimed: false,
        },
    );
    if result.is_err() {
        let _ = fs::remove_dir_all(output_dir);
    }
    result
}

fn continuation_examples(
    family: &str,
    source_id: &str,
    license: &str,
    source_hash: &str,
    text: &str,
) -> Result<Vec<SourceContinuationExample>> {
    ensure!(
        text.len() >= 2,
        "Source is too short for continuation training"
    );
    let mut target_start = (text.len() / 2).max(1);
    while !text.is_char_boundary(target_start) {
        target_start -= 1;
    }
    ensure!(
        target_start > 0,
        "Source has no safe UTF-8 continuation boundary"
    );
    let mut output = Vec::new();
    while target_start < text.len() {
        let mut target_end = (target_start + MAX_TARGET_BYTES).min(text.len());
        while !text.is_char_boundary(target_end) {
            target_end -= 1;
        }
        ensure!(
            target_end > target_start,
            "Could not form UTF-8 target chunk"
        );
        let mut prefix_start = target_start.saturating_sub(MAX_PREFIX_BYTES);
        while !text.is_char_boundary(prefix_start) {
            prefix_start += 1;
        }
        output.push(SourceContinuationExample {
            repository_family_id: family.to_owned(),
            source_id: source_id.to_owned(),
            license: license.to_owned(),
            normalized_source_sha256: source_hash.to_owned(),
            prefix_utf8: text[prefix_start..target_start].to_owned(),
            target_utf8: text[target_start..target_end].to_owned(),
        });
        target_start = target_end;
    }
    Ok(output)
}

fn write_datasets(
    output_dir: &Path,
    datasets: BTreeMap<String, Vec<SourceContinuationExample>>,
    mut manifest: Manifest,
) -> Result<Value> {
    let mut split_sha256 = BTreeMap::new();
    let mut split_example_counts = BTreeMap::new();
    for (name, examples) in datasets {
        let dataset = Dataset {
            format_version: 1,
            objective: "source-continuation/v1",
            split: match name.as_str() {
                "reference" => "train",
                "validation" => "validation",
                "test" => "test",
                _ => bail!("Unknown source continuation split"),
            },
            examples,
        };
        let bytes = serde_json::to_vec_pretty(&dataset)?;
        split_example_counts.insert(name.clone(), dataset.examples.len());
        split_sha256.insert(name.clone(), sha256(&bytes));
        write_new(&output_dir.join(format!("{name}.json")), &bytes)?;
    }
    manifest.split_sha256 = split_sha256.clone();
    manifest.split_example_counts = split_example_counts;
    let manifest_bytes = serde_json::to_vec_pretty(&manifest)?;
    write_new(&output_dir.join("manifest.json"), &manifest_bytes)?;
    fs::File::open(output_dir)?.sync_all()?;
    Ok(json!({
        "objective":manifest.objective,
        "manifest_sha256":sha256(&manifest_bytes),
        "split_sha256":split_sha256,
        "split_example_counts":manifest.split_example_counts,
        "repository_families":manifest.repository_family_assignments.len(),
        "verified_agent_labels_present":false,
        "learned_competence_claimed":false
    }))
}

fn read_bundle_file(directory: &Path, name: &str, max_bytes: usize) -> Result<Vec<u8>> {
    let metadata = fs::symlink_metadata(directory)?;
    ensure!(
        metadata.is_dir() && !metadata.file_type().is_symlink(),
        "Prepared bundle must be a real directory"
    );
    let path = directory.join(name);
    let metadata = fs::symlink_metadata(&path)?;
    ensure!(
        metadata.is_file() && !metadata.file_type().is_symlink(),
        "Prepared source input must be a regular non-symlink file"
    );
    let mut bytes = Vec::new();
    fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(&path)?
        .take(u64::try_from(max_bytes)?.saturating_add(1))
        .read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() <= max_bytes,
        "Prepared source input exceeds its byte limit"
    );
    Ok(bytes)
}

fn write_new(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(path)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;
    use uuid::Uuid;

    #[test]
    fn continuation_examples_preserve_ordered_source_and_bound_targets() {
        let text = "A🥐BC".repeat(5000);
        let examples = continuation_examples(
            "family.fixture",
            "doc.fixture",
            "MIT",
            &sha256(text.as_bytes()),
            &text,
        )
        .unwrap();
        assert!(examples.len() > 1);
        for example in examples {
            assert!(example.prefix_utf8.len() <= MAX_PREFIX_BYTES);
            assert!(example.target_utf8.len() <= MAX_TARGET_BYTES);
            assert!(text.contains(&example.target_utf8));
            assert!(!example.prefix_utf8.is_empty());
        }
    }

    #[test]
    fn repository_family_overlap_across_catalog_splits_is_rejected() {
        let root = std::env::temp_dir().join(format!("cgf-source-pretrain-{}", Uuid::new_v4()));
        fs::create_dir(&root).unwrap();
        fs::set_permissions(&root, fs::Permissions::from_mode(0o700)).unwrap();
        let prepared = root.join("prepared");
        write_prepared_fixture(&prepared);
        let output = root.join("source-pretraining");
        let families = BTreeMap::from([
            ("reference".to_owned(), "repo.family".to_owned()),
            ("validation".to_owned(), "repo.family".to_owned()),
            ("test".to_owned(), "repo.other".to_owned()),
        ]);
        assert!(prepare(
            &prepared,
            &output,
            &families,
            "20000000-0000-4000-8000-000000000001",
            "path.assess",
            1,
            &"a".repeat(64),
            false,
            &"b".repeat(64),
        )
        .is_err());
        assert!(!output.exists());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn prepared_source_splits_become_self_supervised_not_verified_labels() {
        let root = std::env::temp_dir().join(format!("cgf-source-pretrain-{}", Uuid::new_v4()));
        fs::create_dir(&root).unwrap();
        fs::set_permissions(&root, fs::Permissions::from_mode(0o700)).unwrap();
        let prepared = root.join("prepared");
        write_prepared_fixture(&prepared);
        let output = root.join("source-pretraining");
        let families = BTreeMap::from([
            ("reference".to_owned(), "repo.reference".to_owned()),
            ("validation".to_owned(), "repo.validation".to_owned()),
            ("test".to_owned(), "repo.test".to_owned()),
        ]);
        let report = prepare(
            &prepared,
            &output,
            &families,
            "20000000-0000-4000-8000-000000000001",
            "path.assess",
            1,
            &"a".repeat(64),
            false,
            &"b".repeat(64),
        )
        .unwrap();
        assert_eq!(report["verified_agent_labels_present"], false);
        assert_eq!(report["learned_competence_claimed"], false);
        for split in ["reference", "validation", "test"] {
            let bytes = fs::read(output.join(format!("{split}.json"))).unwrap();
            let dataset: Value = serde_json::from_slice(&bytes).unwrap();
            assert!(!dataset["examples"].as_array().unwrap().is_empty());
            assert!(dataset["examples"][0]["target_utf8"].is_string());
            assert!(dataset["examples"][0]["license"].is_string());
        }
        fs::remove_dir_all(root).unwrap();
    }

    fn write_prepared_fixture(directory: &Path) {
        fs::create_dir(directory).unwrap();
        let reference = json!({
            "format_version":1,
            "sources":[{"id":"reference","body":"Reference content about ordered native learning."}]
        });
        let held_out = json!({
            "validation":"Validation content about ordered native learning.",
            "test":"Test content about ordered native learning."
        });
        let reference_bytes = serde_json::to_vec(&reference).unwrap();
        let held_out_bytes = serde_json::to_vec(&held_out).unwrap();
        let content = [
            (
                "reference",
                "reference",
                "Reference content about ordered native learning.",
            ),
            (
                "validation",
                "validation",
                "Validation content about ordered native learning.",
            ),
            (
                "test",
                "test",
                "Test content about ordered native learning.",
            ),
        ];
        let sources = content
            .iter()
            .map(|(id, split, body)| {
                json!({
                    "id":id,
                    "split":split,
                    "license":"MIT",
                    "normalized_sha256":sha256(body.as_bytes()),
                    "duplicate_of":null
                })
            })
            .collect::<Vec<_>>();
        let binding = json!({
            "task_id":"20000000-0000-4000-8000-000000000001",
            "capability":"path.assess",
            "gap_event_id":1,
            "gap_checksum":"a".repeat(64),
            "automatic_training_approved":false,
            "catalog_sha256":"b".repeat(64)
        });
        let acquisition_report = json!({"catalog_binding":binding,"untrusted_data":true});
        let report = json!({
            "format_version":3,
            "untrusted_data":true,
            "candidate_created":false,
            "model_promoted":false,
            "reference_context_sha256":sha256(&reference_bytes),
            "held_out_sha256":sha256(&held_out_bytes),
            "sources":sources,
            "acquisition":{"report_json":acquisition_report.to_string()}
        });
        fs::write(
            directory.join("report.json"),
            serde_json::to_vec(&report).unwrap(),
        )
        .unwrap();
        fs::write(directory.join("reference-context.json"), reference_bytes).unwrap();
        fs::write(directory.join("held-out.json"), held_out_bytes).unwrap();
    }
}
