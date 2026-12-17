//! Publish reviewed reference-split documents into the active local retrieval index.
//!
//! This is an explicit human CLI action. It imports only material that the
//! existing source preparation validator assigns to `reference`; held-out
//! validation/test documents never enter runtime retrieval.

use super::preparation;
use crate::{
    security,
    store::{sha256, Document, Store},
};
use anyhow::{bail, Result};
use serde_json::{json, Value};
use std::path::Path;

/// Prepare and atomically index only reviewed reference documents for immediate
/// retrieval. Dataset labels and held-out text are not exposed to the runtime.
pub fn ingest_reviewed_references(
    store: &Store,
    skill: &str,
    source_root: &Path,
    manifest: &Path,
    expected_manifest_sha256: &str,
) -> Result<Value> {
    security::authorize("human-cli", "knowledge.ingest")?;
    ingest_reviewed_references_validated(
        store,
        skill,
        source_root,
        manifest,
        expected_manifest_sha256,
        false,
    )
}

/// Internal indexing for the Evolution Engine's catalog-authorized acquisition
/// pipeline. The call still runs the complete reviewed-manifest validator and
/// atomically indexes reference rows only; held-out rows remain out of memory.
pub(crate) fn ingest_reviewed_references_for_evolution(
    store: &Store,
    skill: &str,
    source_root: &Path,
    manifest: &Path,
    expected_manifest_sha256: &str,
) -> Result<Value> {
    ingest_reviewed_references_validated(
        store,
        skill,
        source_root,
        manifest,
        expected_manifest_sha256,
        true,
    )
}

fn ingest_reviewed_references_validated(
    store: &Store,
    skill: &str,
    source_root: &Path,
    manifest: &Path,
    expected_manifest_sha256: &str,
    preapproved_catalog: bool,
) -> Result<Value> {
    if !store.skills()?.iter().any(|entry| entry.id == skill) {
        bail!("Unknown skill")
    }

    let prepared = if preapproved_catalog {
        preparation::prepare_for_evolution(source_root, manifest, expected_manifest_sha256)?
    } else {
        preparation::prepare(source_root, manifest, expected_manifest_sha256)?
    };
    if prepared.reference_documents.is_empty() {
        bail!("Reviewed source manifest contains no unique reference documents")
    }

    let mut db = store.lock()?;
    let transaction = db.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
    let mut added = 0usize;
    let mut duplicates = 0usize;
    let mut sources = Vec::with_capacity(prepared.reference_documents.len());
    for source in &prepared.reference_documents {
        let body_hash = sha256(source.body.as_bytes());
        let provenance = match &source.acquisition_url_sha256 {
            Some(url_hash) => format!(
                "{}; original_sha256={}; url_sha256={}",
                source.source, source.original_sha256, url_hash
            ),
            None => format!(
                "{}; original_sha256={}",
                source.source, source.original_sha256
            ),
        };
        security::validate_provenance(&provenance, &source.license)?;
        if source.body.is_empty() || source.body.len() > 64_000 || provenance.len() > 1000 {
            bail!("Reviewed reference document exceeds runtime knowledge bounds")
        }
        let document = Document {
            id: uuid::Uuid::new_v4().to_string(),
            skill_id: skill.to_owned(),
            title: source.id.clone(),
            body: source.body.clone(),
            source: provenance,
            license: source.license.clone(),
        };
        let (inserted, _) = Store::add_document_tx(&transaction, &document)?;
        added += usize::from(inserted);
        duplicates += usize::from(!inserted);
        sources.push(json!({
            "id": source.id,
            "original_sha256": source.original_sha256,
            "indexed_sha256": body_hash,
            "acquisition_url_sha256": source.acquisition_url_sha256,
            "license": source.license
        }));
    }
    transaction.commit()?;

    Ok(json!({
        "skill": skill,
        "added": added,
        "duplicates": duplicates,
        "reference_sources": sources,
        "held_out_indexed": false,
        "immediately_searchable": true,
        "external_llm_calls": 0
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{config::Config, store};
    use std::{fs, path::PathBuf};

    fn temp() -> PathBuf {
        std::env::temp_dir().join(format!(
            "fabric-reviewed-knowledge-{}",
            uuid::Uuid::new_v4()
        ))
    }

    #[test]
    fn reviewed_and_preapproved_references_are_searchable_with_provenance() {
        let root = temp();
        fs::create_dir_all(&root).unwrap();
        let data = root.join("sources");
        fs::create_dir(&data).unwrap();
        let reference = "An operator reviewed reference note describing the frozen task lifecycle and retrieval behavior.";
        let validation = "Independent validation material remains private to held out evaluation.";
        let test = "Independent final test material remains private from production retrieval.";
        for (name, body) in [
            ("reference.txt", reference),
            ("validation.txt", validation),
            ("test.txt", test),
        ] {
            fs::write(data.join(name), body).unwrap();
        }
        let sources = [
            ("ref", "reference.txt", reference, "reference"),
            ("val", "validation.txt", validation, "validation"),
            ("test", "test.txt", test, "test"),
        ];
        let manifest = root.join("sources.json");
        let manifest_json = json!({
            "format_version": 1,
            "reviewer": "fixture-reviewer",
            "sources_reviewed": true,
            "sources": sources.iter().map(|(id, path, body, split)| json!({
                "id": id,
                "path": path,
                "sha256": sha256(body.as_bytes()),
                "source": "fixture reviewed source",
                "license": "CC0",
                "split": split
            })).collect::<Vec<_>>()
        });
        let manifest_bytes = serde_json::to_vec_pretty(&manifest_json).unwrap();
        fs::write(&manifest, &manifest_bytes).unwrap();

        let cfg = Config {
            home: root.join("home"),
            ..Config::default()
        };
        cfg.prepare().unwrap();
        let store = Store::open(&cfg.db()).unwrap();
        store::bootstrap(&store).unwrap();
        store
            .ensure_skill(
                "rust.runtime",
                "Reviewed runtime references",
                &["rust".into()],
            )
            .unwrap();

        // Exercise the non-CLI Evolution Engine handoff as well as the public
        // operator path below. Both paths must share the same strict manifest
        // validation, deduplication and held-out exclusion behavior.
        let report = ingest_reviewed_references_for_evolution(
            &store,
            "rust.runtime",
            &data,
            &manifest,
            &sha256(&manifest_bytes),
        )
        .unwrap();
        assert_eq!(report["added"], 1);
        assert_eq!(report["held_out_indexed"], false);
        assert_eq!(report["immediately_searchable"], true);
        assert_eq!(report["external_llm_calls"], 0);
        assert_eq!(report["reference_sources"][0]["id"], "ref");
        assert_eq!(
            report["reference_sources"][0]["original_sha256"],
            sha256(reference.as_bytes())
        );
        assert_eq!(
            report["reference_sources"][0]["indexed_sha256"],
            sha256(reference.as_bytes())
        );
        assert_eq!(
            store
                .search("frozen lifecycle", Some("rust.runtime"), 10)
                .unwrap()
                .len(),
            1
        );
        assert!(store
            .search("validation material", Some("rust.runtime"), 10)
            .unwrap()
            .is_empty());
        assert!(store
            .search("final test material", Some("rust.runtime"), 10)
            .unwrap()
            .is_empty());

        let repeated = ingest_reviewed_references(
            &store,
            "rust.runtime",
            &data,
            &manifest,
            &sha256(&manifest_bytes),
        )
        .unwrap();
        assert_eq!(repeated["added"], 0);
        assert_eq!(repeated["duplicates"], 1);
        let indexed = store
            .search("frozen lifecycle", Some("rust.runtime"), 10)
            .unwrap();
        assert!(indexed[0].source.contains(&sha256(reference.as_bytes())));
        assert_eq!(indexed[0].license, "CC0");

        store
            .ensure_skill("rust.docs", "Rust documentation", &["rust".into()])
            .unwrap();
        let reused = ingest_reviewed_references_for_evolution(
            &store,
            "rust.docs",
            &data,
            &manifest,
            &sha256(&manifest_bytes),
        )
        .unwrap();
        assert_eq!(reused["added"], 1);
        let rust_docs = store
            .search("frozen lifecycle", Some("rust.docs"), 10)
            .unwrap();
        assert_eq!(rust_docs.len(), 1);
        assert_eq!(rust_docs[0].id, indexed[0].id);
        assert_eq!(rust_docs[0].skill_id, "rust.docs");
        let database = store.lock().unwrap();
        assert_eq!(
            database
                .query_row("SELECT count(*) FROM documents", [], |row| row
                    .get::<_, u64>(0))
                .unwrap(),
            1
        );
        assert_eq!(
            database
                .query_row(
                    "SELECT count(*) FROM document_skill_references",
                    [],
                    |row| row.get::<_, u64>(0)
                )
                .unwrap(),
            2
        );
        drop(database);
        assert_eq!(store.search("frozen lifecycle", None, 10).unwrap().len(), 1);
        fs::remove_dir_all(root).unwrap();
    }
}
