//! Discovery selects declared catalog metadata, never network or permissions.
use cogfabric::{
    config::Config,
    evolution::{acquisition, catalog},
    store::{sha256, Store},
};
use serde_json::{json, Value};
use std::{path::PathBuf, process::Command};

struct Fixture {
    root: PathBuf,
    cfg: Config,
    store: Store,
    task: String,
    path: PathBuf,
    bytes: Vec<u8>,
}
impl Fixture {
    fn new() -> Self {
        let root =
            std::env::temp_dir().join(format!("fabric-source-catalog-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&root).unwrap();
        let cfg = Config {
            home: root.join("state"),
            backend: "demo".into(),
            ..Default::default()
        };
        cfg.save().unwrap();
        let store = Store::open(&cfg.db()).unwrap();
        let task = store
            .create_task("Missing async reference capability", "standard")
            .unwrap();
        store
            .event(
                &task,
                "capability_gap",
                "praxis",
                json!({"missing":["rust.async.s1"]}),
            )
            .unwrap();
        store
            .finish_task(&task, "failed", "Missing capability")
            .unwrap();
        let entries=[("doc.alpha",10,"a","rust.async.s1"),("doc.beta",5,"b","rust.async.s1"),
            ("doc.gamma",6,"b","rust.async.s1"),("doc.delta",0,"d","other.s1"),("doc.epsilon",10,"e","rust.async.s1")]
            .map(|(id,priority,hash,capability)|json!({"id":id,"url":format!("https://docs.network-source.org/{id}.txt"),
                "sha256":hash.repeat(64),"source":format!("reviewed fixture {id}"),"license":"CC0-1.0","capabilities":[capability],"priority":priority}));
        let bytes=serde_json::to_vec(&json!({"format_version":1,"reviewer":"catalog operator","catalog_reviewed":true,"sources":entries})).unwrap();
        let path = root.join("catalog.json");
        std::fs::write(&path, &bytes).unwrap();
        Self {
            root,
            cfg,
            store,
            task,
            path,
            bytes,
        }
    }
    fn hash(&self) -> String {
        sha256(&self.bytes)
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

#[tokio::test]
async fn catalog_discovery_is_deterministic_gap_bound_and_requires_separate_acquisition_approval() {
    use std::os::unix::fs::PermissionsExt;
    let f = Fixture::new();
    let draft =
        catalog::discover(&f.store, &f.task, "rust.async.s1", &f.path, &f.hash(), 2).unwrap();
    let output = f.root.join("draft");
    let report = draft.write(&output).unwrap();
    assert_eq!(report["matched_source_count"], 4);
    assert_eq!(report["duplicate_content_count"], 1);
    assert_eq!(report["selected_ids"], json!(["doc.beta", "doc.alpha"]));
    for flag in [
        "network_used",
        "permissions_granted",
        "candidate_created",
        "evaluation_authority",
        "model_promoted",
    ] {
        assert_eq!(report[flag], false);
    }
    let bytes = std::fs::read(output.join("acquisition-plan.json")).unwrap();
    assert_eq!(report["manifest_sha256"], sha256(&bytes));
    let plan: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(plan["acquisition_approved"], false);
    assert_eq!(plan["reviewer"], "");
    assert!(
        acquisition::acquire(&output.join("acquisition-plan.json"), &sha256(&bytes))
            .await
            .is_err()
    );
    assert_eq!(
        std::fs::metadata(&output).unwrap().permissions().mode() & 0o777,
        0o700
    );
    assert_eq!(
        std::fs::metadata(output.join("acquisition-plan.json"))
            .unwrap()
            .permissions()
            .mode()
            & 0o777,
        0o600
    );
    assert!(draft.write(&output).is_err());
    let cli_output = f.root.join("cli-draft");
    let result = Command::new(env!("CARGO_BIN_EXE_cogfabric"))
        .arg("--home")
        .arg(&f.cfg.home)
        .args([
            "--json",
            "candidate",
            "discover-remote-sources",
            &f.task,
            "--capability",
            "rust.async.s1",
            "--catalog",
        ])
        .arg(&f.path)
        .args(["--sha256", &f.hash(), "--max-sources", "2", "--output"])
        .arg(&cli_output)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert_eq!(
        std::fs::read(cli_output.join("acquisition-plan.json")).unwrap(),
        bytes
    );
    assert!(f.store.candidates().unwrap().is_empty());
    let db = rusqlite::Connection::open(f.cfg.db()).unwrap();
    assert_eq!(
        db.query_row("SELECT count(*) FROM events", [], |r| r.get::<_, u64>(0))
            .unwrap(),
        1
    );
}

#[test]
fn changed_gap_or_newly_available_skill_refuses_publication() {
    for scenario in 0..4 {
        let f = Fixture::new();
        let draft =
            catalog::discover(&f.store, &f.task, "rust.async.s1", &f.path, &f.hash(), 3).unwrap();
        match scenario {
            0 => f
                .store
                .event(
                    &f.task,
                    "capability_gap",
                    "praxis",
                    json!({"missing":["rust.async.s1"],"revision":1}),
                )
                .unwrap(),
            1 => f
                .store
                .ensure_skill(
                    "rust.async.s1",
                    "Reuse existing reference",
                    &["rust".into()],
                )
                .unwrap(),
            2 => {
                let db = rusqlite::Connection::open(f.cfg.db()).unwrap();
                db.execute(
                    "UPDATE events SET payload=?1 WHERE task_id=?2",
                    [
                        "{\"missing\":[\"rust.async.s1\"],\"changed\":true}",
                        &f.task,
                    ],
                )
                .unwrap();
            }
            _ => {
                // Even an orphan event left by an external FK-disabled writer
                // cannot keep a deleted task's draft alive.
                let db = rusqlite::Connection::open(f.cfg.db()).unwrap();
                db.execute("DELETE FROM tasks WHERE id=?1", [&f.task])
                    .unwrap();
            }
        }
        let output = f.root.join("refused");
        assert!(draft.write(&output).is_err());
        assert!(!output.exists());
        assert!(f.store.candidates().unwrap().is_empty());
    }
}

#[test]
fn invalid_catalogs_and_unrecorded_capabilities_never_publish() {
    let f = Fixture::new();
    assert!(catalog::discover(&f.store, &f.task, "shell.execute", &f.path, &f.hash(), 2).is_err());
    assert!(catalog::discover(
        &f.store,
        &f.task,
        "rust.async.s1",
        &f.path,
        &"0".repeat(64),
        2
    )
    .is_err());
    for limit in [0, 33] {
        assert!(catalog::discover(
            &f.store,
            &f.task,
            "rust.async.s1",
            &f.path,
            &f.hash(),
            limit
        )
        .is_err());
    }
    let original: Value = serde_json::from_slice(&f.bytes).unwrap();
    for scenario in 0..11 {
        let mut value = original.clone();
        match scenario {
            0 => value["catalog_reviewed"] = false.into(),
            1 => value["sources"][1]["id"] = value["sources"][0]["id"].clone(),
            2 => value["sources"][1]["url"] = value["sources"][0]["url"].clone(),
            3 => value["sources"][0]["capabilities"] = json!(["rust.async.s1", "rust.async.s1"]),
            4 => value["sources"][0]["priority"] = 1001.into(),
            5 => value["sources"][0]["url"] = "https://127.0.0.1/private".into(),
            6 => value["sources"][0]["sha256"] = "A".repeat(64).into(),
            7 => value["grant_tools"] = true.into(),
            8 => value["sources"][3]["url"] = "http://localhost/unmatched-entry".into(),
            9 => value["sources"][0]["source"] = format!("{}label", " ".repeat(100)).into(),
            _ => value["sources"] = json!([]),
        }
        let bytes = serde_json::to_vec(&value).unwrap();
        std::fs::write(&f.path, &bytes).unwrap();
        assert!(
            catalog::discover(
                &f.store,
                &f.task,
                "rust.async.s1",
                &f.path,
                &sha256(&bytes),
                2
            )
            .is_err(),
            "accepted invalid case {scenario}"
        );
    }
    assert!(f.store.candidates().unwrap().is_empty());
}

#[test]
fn queued_gap_acquisition_is_consumed_by_the_durable_worker() {
    let f = Fixture::new();
    f.store
        .ensure_skill("rust.runtime", "Runtime references", &["rust".into()])
        .unwrap();
    let catalog_path = f.root.join("approved-empty-catalog.json");
    let catalog_bytes = serde_json::to_vec(&json!({
        "format_version":2,
        "reviewer":"source curator",
        "catalog_reviewed":true,
        "automatic_acquisition_approved":true,
        "sources":[]
    }))
    .unwrap();
    std::fs::write(&catalog_path, &catalog_bytes).unwrap();
    let digest = sha256(&catalog_bytes);

    let queued = Command::new(env!("CARGO_BIN_EXE_cogfabric"))
        .arg("--home")
        .arg(&f.cfg.home)
        .args([
            "--json",
            "evolution",
            "queue-gap-v2",
            &f.task,
            "--capability",
            "rust.async.s1",
            "--catalog",
        ])
        .arg(&catalog_path)
        .args([
            "--catalog-sha256",
            &digest,
            "--output-name",
            "rust-async-smoke",
            "--skill",
            "rust.runtime",
        ])
        .output()
        .unwrap();
    assert!(
        queued.status.success(),
        "{}",
        String::from_utf8_lossy(&queued.stderr)
    );
    let queued: Value = serde_json::from_slice(&queued.stdout).unwrap();
    assert_eq!(queued["state"], "queued");
    assert_eq!(queued["catalog_sha256"], digest);
    assert_eq!(queued["gap_event_id"], 1);
    assert_eq!(
        queued["output_bundle"],
        f.cfg
            .home
            .join("evolution-acquisitions/rust-async-smoke")
            .to_string_lossy()
            .as_ref()
    );

    let listed = Command::new(env!("CARGO_BIN_EXE_cogfabric"))
        .arg("--home")
        .arg(&f.cfg.home)
        .args([
            "--json",
            "evolution",
            "acquisition-jobs",
            "--task",
            &f.task,
            "--limit",
            "10",
        ])
        .output()
        .unwrap();
    assert!(listed.status.success());
    assert_eq!(
        serde_json::from_slice::<Value>(&listed.stdout)
            .unwrap()
            .as_array()
            .unwrap()
            .len(),
        1
    );

    let worker = Command::new(env!("CARGO_BIN_EXE_cogfabric"))
        .arg("--home")
        .arg(&f.cfg.home)
        .args([
            "--json",
            "evolution",
            "acquisition-worker",
            "--once",
            "--worker-id",
            "evolution.test.worker",
        ])
        .output()
        .unwrap();
    assert!(
        worker.status.success(),
        "{}",
        String::from_utf8_lossy(&worker.stderr)
    );
    let worker: Value = serde_json::from_slice(&worker.stdout).unwrap();
    assert_eq!(worker["attempted"], 1);
    assert_eq!(worker["failed"], 1);
    assert_eq!(worker["completed"], 0);

    let jobs = f
        .store
        .list_evolution_acquisition_jobs(Some(&f.task), 10)
        .unwrap();
    assert_eq!(jobs.len(), 1);
    assert_eq!(jobs[0].state, "failed");
    assert_eq!(
        jobs[0].error.as_deref(),
        Some("acquisition.catalog_invalid")
    );
    assert!(!std::path::Path::new(&jobs[0].output_bundle).exists());
    assert!(f.store.candidates().unwrap().is_empty());
}

#[test]
fn discovery_bound_catalog_cannot_bypass_cli_approval_and_draft_pins() {
    let f = Fixture::new();
    let catalog_path = f.root.join("discovery-bound-catalog.json");
    let catalog_bytes = serde_json::to_vec(&json!({
        "format_version": 2,
        "reviewer": "source curator",
        "catalog_reviewed": true,
        "automatic_acquisition_approved": true,
        "automatic_training_approved": false,
        "discovery_binding": {
            "task_id": f.task,
            "capability": "rust.async.s1",
            "gap_event_id": 1,
            "gap_checksum": "a".repeat(64),
            "draft_sha256": "b".repeat(64),
            "draft_result_sha256": "c".repeat(64)
        },
        "sources": []
    }))
    .unwrap();
    std::fs::write(&catalog_path, &catalog_bytes).unwrap();
    let digest = sha256(&catalog_bytes);

    let output = Command::new(env!("CARGO_BIN_EXE_cogfabric"))
        .arg("--home")
        .arg(&f.cfg.home)
        .args([
            "--json",
            "evolution",
            "queue-gap-v2",
            &f.task,
            "--capability",
            "rust.async.s1",
            "--catalog",
        ])
        .arg(&catalog_path)
        .args([
            "--catalog-sha256",
            &digest,
            "--output-name",
            "discovery-bound-smoke",
            "--skill",
            "rust.runtime",
        ])
        .output()
        .unwrap();

    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr)
        .contains("--draft, --draft-sha256, and --approve-acquisition"));
    assert!(f
        .store
        .list_evolution_acquisition_jobs(Some(&f.task), 10)
        .unwrap()
        .is_empty());
}

#[test]
fn discovery_bound_cli_queue_persists_exact_gap_after_explicit_approval() {
    let f = Fixture::new();
    f.store
        .ensure_skill("rust.runtime", "Runtime references", &["rust".into()])
        .unwrap();
    let gap = cogfabric::gaps::prepare_for_evolution(&f.store, &f.task, "rust.async.s1").unwrap();
    let mut draft = cogfabric::evolution::web_discovery::PublicSourceDiscoveryDraft {
        format_version: 1,
        provider: "github.public.repository_search".into(),
        capability: "rust.async.s1".into(),
        query_terms: "rust async s1".into(),
        allowed_spdx_ids: vec!["MIT".into()],
        suggestions: vec![
            cogfabric::evolution::web_discovery::PublicRepositorySuggestion {
                repository: "fixture/async".into(),
                url: "https://github.com/fixture/async".into(),
                license_spdx_id: "MIT".into(),
                default_branch: "main".into(),
                description: None,
                language: Some("Rust".into()),
                stars: 0,
            },
        ],
        content_snapshots: Vec::new(),
        content_request_count: 0,
        source_content_bytes: 0,
        skipped_snapshot_count: 0,
        task_id: Some(f.task.clone()),
        gap_event_id: Some(gap.gap_event_id),
        gap_checksum: Some(gap.gap_checksum.clone()),
        response_bytes: 1,
        request_count: 1,
        result_sha256: String::new(),
        network_used: true,
        untrusted_data: true,
        acquisition_approved: false,
        catalog_created: false,
        candidate_created: false,
        permissions_granted: false,
    };
    draft.result_sha256 = sha256(&serde_json::to_vec(&draft).unwrap());
    let draft_bytes = serde_json::to_vec(&draft).unwrap();
    let draft_path = f.root.join("discovery-draft.json");
    std::fs::write(&draft_path, &draft_bytes).unwrap();
    let draft_sha256 = sha256(&draft_bytes);

    let catalog = json!({
        "format_version": 2,
        "reviewer": "fixture curator",
        "catalog_reviewed": true,
        "automatic_acquisition_approved": true,
        "automatic_training_approved": false,
        "discovery_binding": {
            "task_id": f.task,
            "capability": "rust.async.s1",
            "gap_event_id": gap.gap_event_id,
            "gap_checksum": gap.gap_checksum,
            "draft_sha256": draft_sha256,
            "draft_result_sha256": draft.result_sha256
        },
        "sources": [{
            "id": "fixture.async-docs",
            "url": "https://docs.example.org/async.md",
            "sha256": sha256(b"fixture source bytes"),
            "source": "fixture/async README",
            "license": "MIT",
            "capabilities": ["rust.async.s1"],
            "priority": 1,
            "split": "reference",
            "repository_family_id": "fixture.async"
        }]
    });
    let catalog_bytes = serde_json::to_vec(&catalog).unwrap();
    let catalog_path = f.root.join("reviewed-catalog.json");
    std::fs::write(&catalog_path, &catalog_bytes).unwrap();
    let catalog_sha256 = sha256(&catalog_bytes);

    let queued = Command::new(env!("CARGO_BIN_EXE_cogfabric"))
        .arg("--home")
        .arg(&f.cfg.home)
        .args([
            "--json",
            "evolution",
            "queue-gap-v2",
            &f.task,
            "--capability",
            "rust.async.s1",
            "--catalog",
        ])
        .arg(&catalog_path)
        .args(["--catalog-sha256", &catalog_sha256, "--draft"])
        .arg(&draft_path)
        .args([
            "--draft-sha256",
            &draft_sha256,
            "--approve-acquisition",
            "--output-name",
        ])
        .args(["discovery-bound-smoke", "--skill", "rust.runtime"])
        .output()
        .unwrap();
    assert!(
        queued.status.success(),
        "{}",
        String::from_utf8_lossy(&queued.stderr)
    );
    let queued: Value = serde_json::from_slice(&queued.stdout).unwrap();
    assert_eq!(queued["state"], "queued");
    assert_eq!(queued["task_id"], f.task);
    assert_eq!(queued["gap_event_id"], gap.gap_event_id);
    assert_eq!(queued["gap_checksum"], gap.gap_checksum);
    assert_eq!(queued["catalog_sha256"], catalog_sha256);
    assert_eq!(
        f.store
            .list_evolution_acquisition_jobs(Some(&f.task), 10)
            .unwrap()
            .len(),
        1
    );
    assert_eq!(catalog["automatic_training_approved"], false);
}

#[test]
fn maximum_catalog_and_selection_are_bounded_and_ignore_input_order() {
    let f = Fixture::new();
    let mut entries=(0..128).map(|index|{
        let id=format!("docs.source{index:03}");
        json!({"id":id,"url":format!("https://docs.network-source.org/{index}.txt"),
            "sha256":sha256(format!("document-{index}").as_bytes()),"source":"reviewed fixture","license":"CC0-1.0",
            "capabilities":["rust.async.s1"],"priority":10})
    }).collect::<Vec<_>>();
    let make = |sources: &[Value]| {
        serde_json::to_vec(&json!({"format_version":1,"reviewer":"catalog operator","catalog_reviewed":true,"sources":sources})).unwrap()
    };
    let first = make(&entries);
    std::fs::write(&f.path, &first).unwrap();
    let output = f.root.join("max-first");
    let report = catalog::discover(
        &f.store,
        &f.task,
        "rust.async.s1",
        &f.path,
        &sha256(&first),
        32,
    )
    .unwrap()
    .write(&output)
    .unwrap();
    assert_eq!(report["catalog_source_count"], 128);
    assert_eq!(report["selected_source_count"], 32);
    assert_eq!(report["selected_ids"][0], "docs.source000");
    assert_eq!(report["selected_ids"][31], "docs.source031");
    entries.reverse();
    let reversed = make(&entries);
    std::fs::write(&f.path, &reversed).unwrap();
    let second = f.root.join("max-reversed");
    catalog::discover(
        &f.store,
        &f.task,
        "rust.async.s1",
        &f.path,
        &sha256(&reversed),
        32,
    )
    .unwrap()
    .write(&second)
    .unwrap();
    assert_eq!(
        std::fs::read(output.join("acquisition-plan.json")).unwrap(),
        std::fs::read(second.join("acquisition-plan.json")).unwrap()
    );
    let mut extra = entries[0].clone();
    extra["id"] = "docs.extra".into();
    extra["url"] = "https://docs.network-source.org/extra.txt".into();
    entries.push(extra);
    let excess = make(&entries);
    std::fs::write(&f.path, &excess).unwrap();
    assert!(catalog::discover(
        &f.store,
        &f.task,
        "rust.async.s1",
        &f.path,
        &sha256(&excess),
        32
    )
    .is_err());
}

#[test]
fn automatic_gap_scan_queues_exact_reviewed_matches_without_fetching_sources() {
    let f = Fixture::new();
    f.store
        .ensure_skill("docs.s1", "Reviewed reference retrieval", &["docs".into()])
        .unwrap();
    let bytes = serde_json::to_vec(&json!({
        "format_version": 2,
        "reviewer": "catalog operator",
        "catalog_reviewed": true,
        "automatic_acquisition_approved": true,
        "automatic_training_approved": false,
        "sources": [{
            "id": "docs.rust_async",
            "url": "https://docs.network-source.org/rust-async.txt",
            "sha256": "a".repeat(64),
            "source": "reviewed fixture",
            "license": "CC0-1.0",
            "capabilities": ["rust.async.s1"],
            "priority": 1,
            "split": "reference",
            "repository_family_id": "rust-docs"
        }]
    }))
    .unwrap();
    std::fs::write(&f.path, &bytes).unwrap();
    let hash = sha256(&bytes);

    let run_scan = || {
        Command::new(env!("CARGO_BIN_EXE_cogfabric"))
            .arg("--home")
            .arg(&f.cfg.home)
            .args([
                "--json",
                "evolution",
                "acquisition-worker",
                "--discover-only",
                "--auto-catalog",
            ])
            .arg(&f.path)
            .args(["--auto-catalog-sha256", &hash, "--auto-skill", "docs.s1"])
            .output()
            .unwrap()
    };
    let first = run_scan();
    assert!(
        first.status.success(),
        "{}",
        String::from_utf8_lossy(&first.stderr)
    );
    let first: Value = serde_json::from_slice(&first.stdout).unwrap();
    assert_eq!(first["attempted"], 0);
    assert_eq!(first["scan"]["network_used"], false);
    assert_eq!(first["scan"]["permissions_granted"], false);
    assert_eq!(first["scan"]["queued_or_existing"], 1);
    let first_id = first["automatic_job_ids"][0].as_str().unwrap();

    let second = run_scan();
    assert!(
        second.status.success(),
        "{}",
        String::from_utf8_lossy(&second.stderr)
    );
    let second: Value = serde_json::from_slice(&second.stdout).unwrap();
    assert_eq!(second["automatic_job_ids"][0], first_id);
    let jobs = f
        .store
        .list_evolution_acquisition_jobs(Some(&f.task), 10)
        .unwrap();
    assert_eq!(jobs.len(), 1, "automatic scan must be idempotent");
    assert_eq!(jobs[0].state, "queued");
    assert_eq!(jobs[0].catalog_sha256, hash);
    assert_eq!(jobs[0].capability, "rust.async.s1");
    assert!(!std::path::Path::new(&jobs[0].output_bundle).exists());
}

fn build_source_pretraining_runner(repository: &std::path::Path) -> PathBuf {
    let manifest = repository.join("research/jev-lab/Cargo.toml");
    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let build = Command::new(&cargo)
        .args(["build", "--manifest-path"])
        .arg(&manifest)
        .args(["--bin", "developer_agent_train"])
        .current_dir(repository)
        .output()
        .unwrap();
    assert!(
        build.status.success(),
        "source trainer build failed:\n{}\n{}",
        String::from_utf8_lossy(&build.stdout),
        String::from_utf8_lossy(&build.stderr)
    );
    let metadata = Command::new(cargo)
        .args([
            "metadata",
            "--no-deps",
            "--format-version",
            "1",
            "--manifest-path",
        ])
        .arg(manifest)
        .current_dir(repository)
        .output()
        .unwrap();
    assert!(metadata.status.success());
    let metadata: Value = serde_json::from_slice(&metadata.stdout).unwrap();
    PathBuf::from(metadata["target_directory"].as_str().unwrap())
        .join("debug/developer_agent_train")
}

/// A bounded real-source smoke for the trust-preserving acquisition→source
/// pretraining→durable worker path. It is deliberately opt-in because it uses
/// public HTTPS and must not make the normal offline test suite networked.
#[tokio::test]
#[ignore = "requires public HTTPS access to immutable GitHub source snapshots"]
async fn pinned_public_acquisition_runs_source_pretraining_worker_to_evaluation() {
    use std::os::unix::fs::PermissionsExt;

    let f = Fixture::new();
    f.store
        .ensure_skill("rust.runtime", "Runtime references", &["rust".into()])
        .unwrap();
    let catalog = json!({
        "format_version": 2,
        "reviewer": "bounded source-pretraining smoke operator",
        "catalog_reviewed": true,
        "automatic_acquisition_approved": true,
        "automatic_training_approved": true,
        "sources": [
            {
                "id": "src.rust-readme",
                "url": "https://raw.githubusercontent.com/rust-lang/rust/09a4ad6b65feb4e363c5625faf96a1e53db026b5/README.md",
                "sha256": "b3f6ef2fef88b98cb9ec013a5c86213095e53e40eb228679574e4d06517f33c8",
                "source": "Rust repository README at pinned commit",
                "license": "MIT",
                "capabilities": ["rust.async.s1"],
                "priority": 1,
                "split": "reference",
                "repository_family_id": "rust.lang.rust"
            },
            {
                "id": "src.serde-readme",
                "url": "https://raw.githubusercontent.com/serde-rs/serde/0233d417233589e5429d6235cacdb93d738d543a/README.md",
                "sha256": "e17048dc4d1a702fdd9b66be0f3ef76260dcfe94ddf56554981643accac242bb",
                "source": "Serde repository README at pinned commit",
                "license": "MIT",
                "capabilities": ["rust.async.s1"],
                "priority": 1,
                "split": "validation",
                "repository_family_id": "serde.rs.serde"
            },
            {
                "id": "src.tokio-readme",
                "url": "https://raw.githubusercontent.com/tokio-rs/tokio/c0187b1b035d88c25f42d1fc3e60011791ad8196/README.md",
                "sha256": "88980c6303bde732bc726e23f27181fae9603f8d1d437ccb1d0ba8e68a92f897",
                "source": "Tokio repository README at pinned commit",
                "license": "MIT",
                "capabilities": ["rust.async.s1"],
                "priority": 1,
                "split": "test",
                "repository_family_id": "tokio.rs.tokio"
            }
        ]
    });
    let catalog_bytes = serde_json::to_vec(&catalog).unwrap();
    std::fs::write(&f.path, &catalog_bytes).unwrap();
    let catalog_sha256 = sha256(&catalog_bytes);

    let queued = Command::new(env!("CARGO_BIN_EXE_cogfabric"))
        .arg("--home")
        .arg(&f.cfg.home)
        .args([
            "--json",
            "evolution",
            "queue-gap-v2",
            &f.task,
            "--capability",
        ])
        .args(["rust.async.s1", "--catalog"])
        .arg(&f.path)
        .args(["--catalog-sha256", &catalog_sha256, "--output-name"])
        .args(["source-pretraining-smoke", "--skill", "rust.runtime"])
        .output()
        .unwrap();
    assert!(
        queued.status.success(),
        "queue failed: {}",
        String::from_utf8_lossy(&queued.stderr)
    );

    let acquired = Command::new(env!("CARGO_BIN_EXE_cogfabric"))
        .arg("--home")
        .arg(&f.cfg.home)
        .args([
            "--json",
            "evolution",
            "acquisition-worker",
            "--once",
            "--worker-id",
            "evolution.source-pretraining-smoke",
        ])
        .output()
        .unwrap();
    assert!(
        acquired.status.success(),
        "acquisition worker failed: {}",
        String::from_utf8_lossy(&acquired.stderr)
    );
    let acquisition_jobs = f
        .store
        .list_evolution_acquisition_jobs(Some(&f.task), 10)
        .unwrap();
    assert_eq!(acquisition_jobs.len(), 1);
    assert_eq!(
        acquisition_jobs[0].state,
        "succeeded",
        "acquisition failed: {:?}; worker stdout: {}; stderr: {}",
        acquisition_jobs[0].error,
        String::from_utf8_lossy(&acquired.stdout),
        String::from_utf8_lossy(&acquired.stderr)
    );
    let output_bundle = PathBuf::from(&acquisition_jobs[0].output_bundle);
    let acquisition_report: Value = serde_json::from_slice(
        &std::fs::read(output_bundle.join("evolution-acquisition.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(acquisition_report["external_llm_calls"], 0);
    assert_eq!(
        acquisition_report["source_pretraining_job"]["executable_candidate"],
        false
    );
    let source_job_id = acquisition_report["source_pretraining_job"]["job_id"]
        .as_str()
        .unwrap();
    let source_job = f.store.training_job(source_job_id).unwrap();
    assert_eq!(source_job.spec.role, "pretraining");
    assert!(source_job.expert_requirement.is_none());

    let repository = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let trainer = build_source_pretraining_runner(&repository);
    let trainer = trainer.to_string_lossy().into_owned();
    let registered = Command::new(env!("CARGO_BIN_EXE_cogfabric"))
        .arg("--home")
        .arg(&f.cfg.home)
        .args(["--json", "training-job", "register-runner"])
        .args([
            cogfabric::store::training_jobs::JOINT_DEVELOPER_TRAINER_ID,
            cogfabric::store::training_jobs::JOINT_DEVELOPER_TRAINER_REVISION,
            &trainer,
            "--approve",
        ])
        .output()
        .unwrap();
    assert!(
        registered.status.success(),
        "runner registration failed: {}",
        String::from_utf8_lossy(&registered.stderr)
    );

    let demand_directory = f.store.training_demand_directory().unwrap();
    std::fs::create_dir_all(&demand_directory).unwrap();
    std::fs::set_permissions(&demand_directory, std::fs::Permissions::from_mode(0o700)).unwrap();
    let trained = Command::new(env!("CARGO_BIN_EXE_cogfabric"))
        .arg("--home")
        .arg(&f.cfg.home)
        .args([
            "--json",
            "training-job",
            "work",
            "--approve",
            "--once",
            "--max-jobs",
            "1",
        ])
        .output()
        .unwrap();
    assert!(
        trained.status.success(),
        "source training worker failed: {}",
        String::from_utf8_lossy(&trained.stderr)
    );
    let worker_report: Value = serde_json::from_slice(&trained.stdout).unwrap();
    assert_eq!(
        worker_report["completed"],
        1,
        "source worker report: {worker_report}; stderr: {}",
        String::from_utf8_lossy(&trained.stderr)
    );
    let completed = f.store.training_job(source_job_id).unwrap();
    assert_eq!(format!("{:?}", completed.state), "Completed");
    assert_eq!(completed.checkpoint_step, Some(8));
    assert!(f.store.native_model_candidates().unwrap().is_empty());
    let evaluation: Value = serde_json::from_slice(
        &f.store
            .read_training_job_blob(
                &completed,
                "evaluation",
                &f.cfg.home.join("training-artifacts"),
            )
            .unwrap(),
    )
    .unwrap();
    assert_eq!(evaluation["dataset_objective"], "source-continuation/v1");
    assert_eq!(evaluation["learned_competence_claimed"], false);
    assert_eq!(evaluation["evaluator_independent"], false);
}

#[test]
fn symlink_catalog_and_output_are_refused_without_writes() {
    let f = Fixture::new();
    let link = f.root.join("catalog-link.json");
    std::os::unix::fs::symlink(&f.path, &link).unwrap();
    assert!(catalog::discover(&f.store, &f.task, "rust.async.s1", &link, &f.hash(), 2).is_err());
    let draft =
        catalog::discover(&f.store, &f.task, "rust.async.s1", &f.path, &f.hash(), 2).unwrap();
    let target = f.root.join("target");
    std::fs::create_dir(&target).unwrap();
    let output = f.root.join("output-link");
    std::os::unix::fs::symlink(&target, &output).unwrap();
    assert!(draft.write(&output).is_err());
    assert_eq!(std::fs::read_dir(&target).unwrap().count(), 0);
}
