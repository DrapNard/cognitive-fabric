use std::process::Command;

#[test]
fn cli_exposes_empty_graph_pair_registry_and_selection_state() {
    let root = std::env::temp_dir().join(format!(
        "cogfabric-graph-pairs-cli-{}",
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir(&root).unwrap();
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o700)).unwrap();

    let list = Command::new(env!("CARGO_BIN_EXE_cogfabric"))
        .arg("--home")
        .arg(&root)
        .args(["--json", "native-candidate", "graph-pairs"])
        .output()
        .unwrap();
    assert!(
        list.status.success(),
        "{}",
        String::from_utf8_lossy(&list.stderr)
    );
    assert!(serde_json::from_slice::<serde_json::Value>(&list.stdout)
        .unwrap()
        .as_array()
        .unwrap()
        .is_empty());

    let current = Command::new(env!("CARGO_BIN_EXE_cogfabric"))
        .arg("--home")
        .arg(&root)
        .args(["--json", "native-candidate", "current-graph-pair-selection"])
        .output()
        .unwrap();
    assert!(
        current.status.success(),
        "{}",
        String::from_utf8_lossy(&current.stderr)
    );
    assert!(serde_json::from_slice::<serde_json::Value>(&current.stdout)
        .unwrap()
        .is_null());

    std::fs::remove_dir_all(root).unwrap();
}
