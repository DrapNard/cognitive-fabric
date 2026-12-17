use super::*;

fn database_path() -> std::path::PathBuf {
    std::env::temp_dir().join(format!(
        "cogfabric-document-skill-migration-{}.db",
        Uuid::new_v4()
    ))
}

#[test]
fn schema_fifty_migration_preserves_documents_and_allows_shared_skill_references() {
    let path = database_path();
    let original = Document {
        id: Uuid::new_v4().to_string(),
        skill_id: "rust.runtime".to_owned(),
        title: "Runtime lifecycle".to_owned(),
        body: "A reviewed source describes the runtime lifecycle and checkpoint recovery.".to_owned(),
        source: "fixture repository; original_sha256=aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa".to_owned(),
        license: "CC0".to_owned(),
    };
    {
        let store = Store::open(&path).unwrap();
        store
            .ensure_skill("rust.runtime", "Runtime", &["rust".to_owned()])
            .unwrap();
        assert!(store.add_document(&original).unwrap());
    }

    {
        let db = Connection::open(&path).unwrap();
        db.execute_batch(
            "DROP TRIGGER document_skill_references_no_delete;
             DROP TRIGGER document_skill_references_no_update;
             DROP TRIGGER document_skill_references_quota;
             DROP INDEX document_skill_references_skill;
             DROP TABLE document_skill_references;
             PRAGMA user_version=50;",
        )
        .unwrap();
    }

    let store = Store::open(&path).unwrap();
    let version: i64 = store
        .lock()
        .unwrap()
        .pragma_query_value(None, "user_version", |row| row.get(0))
        .unwrap();
    assert_eq!(version, CURRENT_SCHEMA_VERSION);
    let recovered = store
        .search("checkpoint recovery", Some("rust.runtime"), 10)
        .unwrap();
    assert_eq!(recovered.len(), 1);
    assert_eq!(recovered[0].id, original.id);

    store
        .ensure_skill("rust.docs", "Documentation", &["rust".to_owned()])
        .unwrap();
    let shared = Document {
        id: Uuid::new_v4().to_string(),
        skill_id: "rust.docs".to_owned(),
        title: "Lifecycle documentation".to_owned(),
        body: original.body.clone(),
        source: "fixture documentation; original_sha256=aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa".to_owned(),
        license: "CC0".to_owned(),
    };
    assert!(store.add_document(&shared).unwrap());
    let shared_result = store
        .search("checkpoint recovery", Some("rust.docs"), 10)
        .unwrap();
    assert_eq!(shared_result.len(), 1);
    assert_eq!(shared_result[0].id, original.id);
    assert_eq!(shared_result[0].skill_id, "rust.docs");
    assert_eq!(shared_result[0].title, shared.title);
    assert_eq!(shared_result[0].source, shared.source);
    let db = store.lock().unwrap();
    assert_eq!(
        db.query_row("SELECT count(*) FROM documents", [], |row| row
            .get::<_, u64>(0))
            .unwrap(),
        1
    );
    assert_eq!(
        db.query_row(
            "SELECT count(*) FROM document_skill_references",
            [],
            |row| row.get::<_, u64>(0)
        )
        .unwrap(),
        2
    );

    drop(db);
    drop(store);
    let _ = std::fs::remove_file(&path);
    let _ = std::fs::remove_file(format!("{}-wal", path.display()));
    let _ = std::fs::remove_file(format!("{}-shm", path.display()));
}
