use std::process::Command;

fn run(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_cogfabric-server"))
        .env_remove("COGFABRIC_SERVER_API_KEY")
        .args(args)
        .output()
        .unwrap()
}

#[test]
fn native_candidate_startup_requires_pinned_selection_and_explicit_approval() {
    let candidate = "00000000-0000-4000-8000-000000000000@1";
    let missing_approval = run(&["--native-noesis-candidate", candidate]);
    assert!(!missing_approval.status.success());
    assert!(String::from_utf8_lossy(&missing_approval.stderr)
        .contains("approve-native-noesis-candidates"));

    let missing_current_approval =
        run(&["--native-noesis-current-selection", "noesis.solver@solver"]);
    assert!(!missing_current_approval.status.success());
    assert!(String::from_utf8_lossy(&missing_current_approval.stderr)
        .contains("approve-native-noesis-candidates"));

    let missing_selection = run(&["--approve-native-noesis-candidates"]);
    assert!(!missing_selection.status.success());
    assert!(String::from_utf8_lossy(&missing_selection.stderr)
        .contains("Native Noesis loading requires"));
}
