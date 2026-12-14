use cogfabric::{config::Config, store::Store};
use std::process::Command;

#[test]
fn cli_backup_and_explicit_restore_preserve_settings_in_a_new_workspace() {
    let root = std::env::temp_dir().join(format!("fabric-cli-restore-{}", uuid::Uuid::new_v4()));
    let cfg = Config {
        home: root.join("source"),
        max_tokens: 1024,
        ..Config::default()
    };
    cfg.save().unwrap();
    let store = Store::open(&cfg.db()).unwrap();
    cogfabric::store::bootstrap(&store).unwrap();
    let input = root.join("reviewed.md");
    std::fs::write(&input, "Reviewed CLI archive fixture").unwrap();
    cogfabric::evolution::create(&cfg, &store, "rust.s1", "rag", &input, "fixture", "CC0").unwrap();
    drop(store);
    let backup = Command::new(env!("CARGO_BIN_EXE_cogfabric"))
        .arg("--home")
        .arg(&cfg.home)
        .args(["--json", "backup", "--include-rag-artifacts"])
        .output()
        .unwrap();
    assert!(
        backup.status.success(),
        "{}",
        String::from_utf8_lossy(&backup.stderr)
    );
    let backup: serde_json::Value = serde_json::from_slice(&backup.stdout).unwrap();
    assert_eq!(backup["includes_configuration"], true);
    let destination = root.join("restored");
    let result = Command::new(env!("CARGO_BIN_EXE_cogfabric"))
        .arg("--home")
        .arg(root.join("unused-source"))
        .args([
            "--json",
            "restore-database",
            backup["path"].as_str().unwrap(),
            "--checksum",
            backup["checksum"].as_str().unwrap(),
            "--destination",
        ])
        .arg(&destination)
        .arg("--restore-configuration")
        .arg("--restore-rag-artifacts")
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let result: serde_json::Value = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(result["configuration_restored"], true);
    assert_eq!(result["rag_artifacts_restored"], 1);
    assert_eq!(
        std::fs::read_dir(destination.join("artifacts"))
            .unwrap()
            .count(),
        1
    );
    assert!(!root.join("unused-source").exists());
    let restored: Config =
        serde_json::from_slice(&std::fs::read(destination.join("config.json")).unwrap()).unwrap();
    assert_eq!(restored.max_tokens, 1024);
    assert!(restored.home.as_os_str().is_empty());
    let older = root.join("older.db");
    std::fs::copy(backup["path"].as_str().unwrap(), &older).unwrap();
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&older, std::fs::Permissions::from_mode(0o600)).unwrap();
    let db = rusqlite::Connection::open(&older).unwrap();
    db.execute_batch("DROP TRIGGER native_graph_explorer_candidate_evaluation_events_no_delete; DROP TRIGGER native_graph_explorer_candidate_evaluation_events_no_update; DROP INDEX native_graph_explorer_candidate_evaluation_events_record; DROP TABLE native_graph_explorer_candidate_evaluation_events; DROP TRIGGER native_graph_explorer_candidate_evaluations_no_delete; DROP TRIGGER native_graph_explorer_candidate_evaluations_no_update; DROP TRIGGER native_graph_explorer_candidate_evaluations_quota; DROP INDEX native_graph_explorer_candidate_evaluations_candidate; DROP TABLE native_graph_explorer_candidate_evaluations;").unwrap();
    db.execute_batch("DROP TRIGGER project_memory_proposal_events_no_delete; DROP TRIGGER project_memory_proposal_events_no_update; DROP TRIGGER project_memory_proposal_events_review_gate; DROP TRIGGER project_memory_proposals_no_delete; DROP TRIGGER project_memory_proposals_no_update; DROP TRIGGER project_memory_proposals_quota; DROP INDEX project_memory_proposal_events_record; DROP INDEX project_memory_proposal_one_publish; DROP INDEX project_memory_proposal_one_review; DROP INDEX project_memory_proposal_one_proposal; DROP TABLE project_memory_proposal_events; DROP INDEX project_memory_proposals_profile; DROP TABLE project_memory_proposals;").unwrap();
    db.execute_batch("DROP TRIGGER noesis_pair_candidate_evaluation_events_no_delete; DROP TRIGGER noesis_pair_candidate_evaluation_events_no_update; DROP TRIGGER noesis_pair_candidate_evaluations_no_delete; DROP TRIGGER noesis_pair_candidate_evaluations_no_update; DROP TRIGGER noesis_pair_candidate_evaluations_quota; DROP INDEX noesis_pair_candidate_evaluation_events_record; DROP INDEX noesis_pair_candidate_evaluations_candidate; DROP TABLE noesis_pair_candidate_evaluation_events; DROP TABLE noesis_pair_candidate_evaluations; DROP TRIGGER praxis_model_candidate_evaluation_events_no_delete; DROP TRIGGER praxis_model_candidate_evaluation_events_no_update; DROP TRIGGER praxis_model_candidate_evaluations_no_delete; DROP TRIGGER praxis_model_candidate_evaluations_no_update; DROP TRIGGER praxis_model_candidate_evaluations_quota; DROP INDEX praxis_model_candidate_evaluations_candidate; DROP TABLE praxis_model_candidate_evaluation_events; DROP TABLE praxis_model_candidate_evaluations; DROP INDEX noesis_pair_candidates_exact_binding;").unwrap();
    db.execute_batch("DROP TRIGGER noesis_pair_candidate_selections_no_delete; DROP TRIGGER noesis_pair_candidate_selections_no_update; DROP TRIGGER noesis_pair_candidate_selections_quota; DROP INDEX noesis_pair_candidate_selections_current; DROP TABLE noesis_pair_candidate_selections; DROP TRIGGER noesis_pair_candidate_events_no_delete; DROP TRIGGER noesis_pair_candidate_events_no_update; DROP TRIGGER noesis_pair_candidates_no_delete; DROP TRIGGER noesis_pair_candidates_no_update; DROP TRIGGER noesis_pair_candidates_quota; DROP INDEX noesis_pair_candidate_events_candidate; DROP TABLE noesis_pair_candidate_events; DROP TABLE noesis_pair_candidates;").unwrap();
    db.execute_batch("DROP TRIGGER praxis_model_candidate_external_evaluation_events_no_delete; DROP TRIGGER praxis_model_candidate_external_evaluation_events_no_update; DROP INDEX praxis_model_candidate_external_evaluation_events_record; DROP TABLE praxis_model_candidate_external_evaluation_events; DROP TRIGGER praxis_model_candidate_external_evaluations_no_delete; DROP TRIGGER praxis_model_candidate_external_evaluations_no_update; DROP TRIGGER praxis_model_candidate_external_evaluations_quota; DROP INDEX praxis_model_candidate_external_evaluations_candidate; DROP TABLE praxis_model_candidate_external_evaluations;").unwrap();
    db.execute_batch("DROP TRIGGER graph_noesis_pair_binding_selections_no_delete; DROP TRIGGER graph_noesis_pair_binding_selections_no_update; DROP TRIGGER graph_noesis_pair_binding_selections_quota; DROP TABLE graph_noesis_pair_binding_selections; DROP TRIGGER graph_noesis_pair_binding_events_no_delete; DROP TRIGGER graph_noesis_pair_binding_events_no_update; DROP INDEX graph_noesis_pair_binding_events_binding; DROP TABLE graph_noesis_pair_binding_events; DROP TRIGGER graph_noesis_pair_bindings_no_delete; DROP TRIGGER graph_noesis_pair_bindings_no_update; DROP TRIGGER graph_noesis_pair_bindings_quota; DROP TABLE graph_noesis_pair_bindings; DROP INDEX native_model_candidates_exact_pin;").unwrap();
    db.execute_batch("DROP TRIGGER episodic_memory_audit_no_delete; DROP TRIGGER episodic_memory_audit_no_update; DROP INDEX episodic_memory_audit_record; DROP TABLE episodic_memory_audit; DROP TRIGGER episodic_memory_revocations_no_delete; DROP TRIGGER episodic_memory_revocations_no_update; DROP TABLE episodic_memory_revocations; DROP INDEX episodic_memory_tags_lookup; DROP TRIGGER episodic_memory_tags_no_delete; DROP TRIGGER episodic_memory_tags_no_update; DROP TRIGGER episodic_memory_tags_quota; DROP TABLE episodic_memory_tags; DROP TRIGGER episodic_memory_records_no_delete; DROP TRIGGER episodic_memory_records_no_update; DROP TRIGGER episodic_memory_records_quota; DROP TABLE episodic_memory_records; DROP TRIGGER native_model_candidate_evaluation_events_no_delete; DROP TRIGGER native_model_candidate_evaluation_events_no_update; DROP INDEX native_model_candidate_evaluation_events_record; DROP TRIGGER native_model_selections_no_delete; DROP TRIGGER native_model_selections_no_update; DROP TRIGGER native_model_selections_quota; DROP INDEX native_model_selections_candidate; DROP INDEX native_model_selections_current; DROP TABLE native_model_selections; DROP TABLE native_model_candidate_evaluation_events; DROP TRIGGER native_model_candidate_evaluations_no_delete; DROP TRIGGER native_model_candidate_evaluations_no_update; DROP TRIGGER native_model_candidate_evaluations_quota; DROP INDEX native_model_candidate_evaluations_candidate; DROP TABLE native_model_candidate_evaluations; DROP TABLE native_model_candidate_events; DROP TABLE native_model_candidates; DROP TABLE training_runners; DROP TABLE training_job_events; DROP TABLE training_job_blobs; DROP TABLE training_jobs; DROP TABLE agent_session_calls; DROP TABLE agent_sessions; DROP TRIGGER project_memory_records_no_update; DROP TRIGGER project_memory_records_no_delete; DROP INDEX project_memory_project_revision; DROP TABLE project_memory_records; DROP TABLE project_profiles; DROP INDEX native_task_lifecycle_history; DROP TABLE managed_residency_resolution_members; DROP TABLE managed_residency_resolutions; DROP TABLE managed_residency_receipt_archive; DROP TRIGGER managed_residency_hot_no_archive_duplicate; DROP TABLE managed_residency_receipts; DROP INDEX managed_residency_event_scan; DROP INDEX idx_tasks_status; DROP INDEX event_conversation_task; DROP TABLE retention_audit; DROP TABLE noesis_sessions; DROP TABLE praxis_sessions; PRAGMA user_version=5;").unwrap();
    drop(db);
    let checksum = cogfabric::store::sha256(&std::fs::read(&older).unwrap());
    let migrated = root.join("migrated");
    let output = Command::new(env!("CARGO_BIN_EXE_cogfabric"))
        .arg("--home")
        .arg(root.join("unused-source"))
        .args(["--json", "restore-database"])
        .arg(&older)
        .args(["--checksum", &checksum, "--destination"])
        .arg(&migrated)
        .arg("--migrate-schema")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["source_schema_version"], 5);
    assert_eq!(report["schema_version"], 32);
    let restored_db = rusqlite::Connection::open(migrated.join("fabric.sqlite3")).unwrap();
    let receipts: u32 = restored_db
        .query_row(
            "SELECT count(*) FROM managed_residency_receipts",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(
        receipts, 0,
        "migration must not adopt legacy model instances"
    );
    drop(restored_db);
    assert!(!root.join("unused-source").exists());
    std::fs::remove_dir_all(root).unwrap();
}
