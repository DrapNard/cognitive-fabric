use burn::tensor::Device;
use cogfabric_jev_lab::noesis_maze_snapshot::{
    generate_snapshot, sha256, write_new_snapshot, EVALUATOR_ID,
};
use cogfabric_jev_model::{
    checkpoint_bytes,
    modular_noesis::{
        encode_artifact_bundle, ModularNoesisManifest, ModularNoesisModel, NoesisMechanism,
        MODULAR_NOESIS_ARCHITECTURE_ID,
    },
};
use serde_json::Value;
use std::{fs, path::PathBuf, process::Command};
use uuid::Uuid;

fn scratch() -> PathBuf {
    let path = std::env::temp_dir().join(format!("noesis-eval-{}", Uuid::new_v4()));
    fs::create_dir(&path).unwrap();
    path
}

fn artifact(role: NoesisMechanism) -> Vec<u8> {
    let device = Device::flex();
    device.seed(42);
    let model = ModularNoesisModel::new(role, 6, 2, 24, 12, 5, &device).unwrap();
    let checkpoint = checkpoint_bytes(&model).unwrap();
    let manifest = ModularNoesisManifest::for_model(
        format!("eval-fixture.{}", role.canonical_name()),
        role,
        &model,
        1,
        &checkpoint,
    );
    encode_artifact_bundle(&manifest.to_json_bytes().unwrap(), &checkpoint).unwrap()
}

fn invoke(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_noesis_solver_evaluator"))
        .args(args)
        .output()
        .unwrap()
}

#[test]
fn separate_evaluator_scores_a_real_small_solver_bundle_and_binds_all_hashes() {
    let root = scratch();
    let artifact = artifact(NoesisMechanism::Solver);
    let artifact_path = root.join("solver.artifact");
    fs::write(&artifact_path, &artifact).unwrap();
    let artifact_hash = sha256(&artifact);
    let snapshot = generate_snapshot(991, 4).unwrap();
    let snapshot_path = root.join("heldout.json");
    let (_, snapshot_hash) = write_new_snapshot(&snapshot_path, &snapshot).unwrap();
    let report_path = root.join("report.json");
    let output = invoke(&[
        "evaluate",
        "--artifact-bundle",
        artifact_path.to_str().unwrap(),
        "--artifact-sha256",
        &artifact_hash,
        "--snapshot",
        snapshot_path.to_str().unwrap(),
        "--snapshot-sha256",
        &snapshot_hash,
        "--report",
        report_path.to_str().unwrap(),
    ]);
    assert!(
        output.status.success(),
        "evaluator failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let summary: Value = serde_json::from_slice(&output.stdout).unwrap();
    let report_bytes = fs::read(&report_path).unwrap();
    let report: Value = serde_json::from_slice(&report_bytes).unwrap();
    assert_eq!(report["evaluator_id"], EVALUATOR_ID);
    assert_eq!(report["evaluator_sha256"], summary["evaluator_sha256"]);
    assert_eq!(report["artifact_sha256"], artifact_hash);
    assert_eq!(report["snapshot_sha256"], snapshot_hash);
    assert_eq!(report["architecture_id"], MODULAR_NOESIS_ARCHITECTURE_ID);
    assert_eq!(report["architecture_revision"], "2");
    assert_eq!(report["artifact_format_version"], 2);
    assert_eq!(report["evaluator_execution"], "standalone Rust CLI binary");
    assert_eq!(report["role"], "solver");
    assert_eq!(report["cases"], 4);
    assert_eq!(report["case_scores"].as_array().unwrap().len(), 4);
    assert_eq!(report["metric_name"], "solver_trajectory_success_rate");
    assert_eq!(
        report["metric_value"].as_f64().unwrap(),
        report["successes"].as_u64().unwrap() as f64 / 4.0
    );
    assert_eq!(report["independent_evaluation"], false);
    assert!(report["independence_limit"]
        .as_str()
        .unwrap()
        .contains("semantic"));
    assert_eq!(summary["report_sha256"], sha256(&report_bytes));
    assert_eq!(
        report_path.metadata().unwrap().permissions().mode() & 0o777,
        0o400
    );
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn evaluator_rejects_artifact_or_snapshot_tampering_and_wrong_role() {
    let root = scratch();
    let solver = artifact(NoesisMechanism::Solver);
    let solver_path = root.join("solver.artifact");
    fs::write(&solver_path, &solver).unwrap();
    let snapshot = generate_snapshot(1234, 4).unwrap();
    let snapshot_path = root.join("heldout.json");
    let (_, snapshot_hash) = write_new_snapshot(&snapshot_path, &snapshot).unwrap();
    let report_path = root.join("should-not-exist.json");

    let wrong_artifact_hash = invoke(&[
        "evaluate",
        "--artifact-bundle",
        solver_path.to_str().unwrap(),
        "--artifact-sha256",
        &"0".repeat(64),
        "--snapshot",
        snapshot_path.to_str().unwrap(),
        "--snapshot-sha256",
        &snapshot_hash,
        "--report",
        report_path.to_str().unwrap(),
    ]);
    assert!(!wrong_artifact_hash.status.success());
    assert!(!report_path.exists());

    let wrong_snapshot_hash = invoke(&[
        "evaluate",
        "--artifact-bundle",
        solver_path.to_str().unwrap(),
        "--artifact-sha256",
        &sha256(&solver),
        "--snapshot",
        snapshot_path.to_str().unwrap(),
        "--snapshot-sha256",
        &"0".repeat(64),
        "--report",
        report_path.to_str().unwrap(),
    ]);
    assert!(!wrong_snapshot_hash.status.success());
    assert!(!report_path.exists());

    let critic = artifact(NoesisMechanism::Critic);
    let critic_path = root.join("critic.artifact");
    fs::write(&critic_path, &critic).unwrap();
    let wrong_role = invoke(&[
        "evaluate",
        "--artifact-bundle",
        critic_path.to_str().unwrap(),
        "--artifact-sha256",
        &sha256(&critic),
        "--snapshot",
        snapshot_path.to_str().unwrap(),
        "--snapshot-sha256",
        &snapshot_hash,
        "--report",
        report_path.to_str().unwrap(),
    ]);
    assert!(!wrong_role.status.success());
    assert!(!report_path.exists());

    let tampered_artifact_path = root.join("tampered.artifact");
    let mut tampered_artifact = solver.clone();
    tampered_artifact.push(0);
    fs::write(&tampered_artifact_path, tampered_artifact).unwrap();
    let artifact_tamper = invoke(&[
        "evaluate",
        "--artifact-bundle",
        tampered_artifact_path.to_str().unwrap(),
        "--artifact-sha256",
        &sha256(&solver),
        "--snapshot",
        snapshot_path.to_str().unwrap(),
        "--snapshot-sha256",
        &snapshot_hash,
        "--report",
        report_path.to_str().unwrap(),
    ]);
    assert!(!artifact_tamper.status.success());
    assert!(!report_path.exists());

    let tampered_snapshot_path = root.join("tampered-heldout.json");
    let mut tampered_snapshot = fs::read(&snapshot_path).unwrap();
    tampered_snapshot.push(b' ');
    fs::write(&tampered_snapshot_path, tampered_snapshot).unwrap();
    let snapshot_tamper = invoke(&[
        "evaluate",
        "--artifact-bundle",
        solver_path.to_str().unwrap(),
        "--artifact-sha256",
        &sha256(&solver),
        "--snapshot",
        tampered_snapshot_path.to_str().unwrap(),
        "--snapshot-sha256",
        &snapshot_hash,
        "--report",
        report_path.to_str().unwrap(),
    ]);
    assert!(!snapshot_tamper.status.success());
    assert!(!report_path.exists());

    fs::remove_dir_all(root).unwrap();
}

use std::os::unix::fs::PermissionsExt;
