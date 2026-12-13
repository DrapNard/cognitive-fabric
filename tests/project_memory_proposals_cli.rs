use cogfabric::{config::Config, store::Store};
use serde_json::{json, Value};
use std::{fs, path::Path, process::Command};
use uuid::Uuid;

fn run(home: &Path, args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_cogfabric"))
        .arg("--home")
        .arg(home)
        .arg("--json")
        .args(args)
        .output()
        .unwrap()
}

fn success(output: std::process::Output) -> Value {
    assert!(
        output.status.success(),
        "command failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

#[test]
fn cli_proposes_reviews_publishes_and_searches_episode_lessons() {
    let home = std::env::temp_dir().join(format!("cgf-project-proposal-{}", Uuid::new_v4()));
    fs::create_dir(&home).unwrap();
    let cfg = Config {
        home: home.clone(),
        ..Config::default()
    };
    cfg.save().unwrap();

    let store = Store::open(&cfg.db()).unwrap();
    let profile = store
        .publish_project(cogfabric::projects::ProjectDraft {
            format_version: 1,
            id: "maze.proposal-cli".into(),
            name: "Proposal CLI test".into(),
            goal: "Exercise reviewed lesson publication".into(),
            preferences: cogfabric::projects::Preferences::default(),
        })
        .unwrap();
    let task = store.create_task("private objective text", "fast").unwrap();
    store
        .event(
            &task,
            "project_profile_snapshot",
            "interface",
            json!({
                "format_version":1,
                "reference":format!("{}@{}", profile.id, profile.version),
                "profile_sha256":profile.checksum,
                "permissions_granted":false
            }),
        )
        .unwrap();
    store
        .event(
            &task,
            "checked_evidence",
            "fixture",
            json!({"private":"event payload"}),
        )
        .unwrap();
    store
        .finish_task(&task, "unverified", "private result text")
        .unwrap();
    let episode = store.publish_episodic_memory(&task, &[]).unwrap();
    drop(store);

    let manifest = home.join("lesson.json");
    fs::write(
        &manifest,
        serde_json::to_vec(&json!({
            "project_ref":format!("{}@{}", profile.id, profile.version),
            "revision":1,
            "facts":[{
                "id":"route.lesson.v1",
                "subject":"maze.navigation",
                "predicate":"lesson",
                "value":"Keep a visited-cell set while following a route.",
                "evidence":[episode.id]
            }],
            "relations":[],
            "constraints":[],
            "evidence":[{
                "id":episode.id,
                "kind":"episodic_memory",
                "sha256":episode.record_sha256
            }]
        }))
        .unwrap(),
    )
    .unwrap();

    let proposal = success(run(
        &home,
        &["project-memory-propose", manifest.to_str().unwrap()],
    ));
    assert_eq!(proposal["status"], "pending_review");
    assert_eq!(proposal["episode_sources"][0]["task_status"], "unverified");
    let private_free = proposal.to_string();
    assert!(!private_free.contains("private objective text"));
    assert!(!private_free.contains("private result text"));
    assert!(!private_free.contains("event payload"));
    let id = proposal["record"]["id"].as_str().unwrap();
    let reference = format!("{}@{}", profile.id, profile.version);
    assert!(success(run(&home, &["project-memory-show", &reference]))
        .as_array()
        .unwrap()
        .is_empty());

    let approved = success(run(&home, &["project-memory-review", id, "approve"]));
    assert_eq!(approved["status"], "approved");
    assert!(success(run(&home, &["project-memory-show", &reference]))
        .as_array()
        .unwrap()
        .is_empty());
    let published = success(run(&home, &["project-memory-publish-proposal", id]));
    assert_eq!(published["record"]["id"], id);
    assert_eq!(
        success(run(&home, &["project-memory-proposal-show", id]))["status"],
        "published"
    );
    assert_eq!(
        success(run(&home, &["project-memory-show", &reference]))
            .as_array()
            .unwrap()
            .len(),
        1
    );
    let searched = success(run(
        &home,
        &[
            "project-memory-search",
            "visited-cell",
            "--project",
            &reference,
        ],
    ));
    assert_eq!(searched.as_array().unwrap().len(), 1);
    assert_eq!(searched[0]["claims_untrusted"], true);
    assert_eq!(
        searched[0]["episode_sources"][0]["task_status"],
        "unverified"
    );
    assert_eq!(searched[0]["query_term_count"], 2);
    let search_output = searched.to_string();
    assert!(!search_output.contains("private objective text"));
    assert!(!search_output.contains("private result text"));
    assert!(!search_output.contains("event payload"));
    assert_eq!(
        success(run(&home, &["project-memory-proposals"]))
            .as_array()
            .unwrap()
            .len(),
        1
    );

    fs::remove_dir_all(home).unwrap();
}
