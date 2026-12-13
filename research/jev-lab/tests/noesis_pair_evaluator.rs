use burn::tensor::Device;
use cogfabric_jev_lab::{noesis_maze_snapshot, noesis_pair_evaluation::EVALUATOR_ID};
use cogfabric_jev_model::{
    checkpoint_bytes,
    modular_noesis::{
        encode_artifact_bundle, ModularNoesisManifest, ModularNoesisModel,
        ModularNoesisPairContract, NoesisMechanism, MODULAR_NOESIS_ARCHITECTURE_ID,
    },
};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{fs, os::unix::fs::PermissionsExt, path::PathBuf, process::Command};
use uuid::Uuid;

fn scratch() -> PathBuf {
    let path = std::env::temp_dir().join(format!("noesis-pair-eval-{}", Uuid::new_v4()));
    fs::create_dir(&path).unwrap();
    path
}

fn hash(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn role_bundle(role: NoesisMechanism, model_id: &str) -> Vec<u8> {
    let device = Device::flex();
    device.seed(42 + role as u64);
    let model = ModularNoesisModel::new(role, 6, 2, 24, 12, 5, &device).unwrap();
    let checkpoint = checkpoint_bytes(&model).unwrap();
    let mut manifest = ModularNoesisManifest::for_model(model_id, role, &model, 1, &checkpoint);
    if role == NoesisMechanism::Solver {
        manifest.task_schema_id = Some(
            cogfabric_jev_model::modular_noesis::MODULAR_NOESIS_MAZE4X4_SOLVER_SCHEMA_ID.into(),
        );
    }
    encode_artifact_bundle(&manifest.to_json_bytes().unwrap(), &checkpoint).unwrap()
}

fn pair_bundle() -> Vec<u8> {
    pair_bundle_version(1)
}

fn pair_bundle_version(format_version: u16) -> Vec<u8> {
    let solver_bytes = role_bundle(NoesisMechanism::Solver, "pair-eval.solver");
    let critic_bytes = role_bundle(NoesisMechanism::Critic, "pair-eval.critic");
    let (solver_manifest_bytes, _) =
        cogfabric_jev_model::modular_noesis::decode_artifact_bundle(&solver_bytes).unwrap();
    let (critic_manifest_bytes, _) =
        cogfabric_jev_model::modular_noesis::decode_artifact_bundle(&critic_bytes).unwrap();
    let solver_manifest: ModularNoesisManifest =
        serde_json::from_slice(&solver_manifest_bytes).unwrap();
    let critic_manifest: ModularNoesisManifest =
        serde_json::from_slice(&critic_manifest_bytes).unwrap();
    let pair_run_sha256 = hash(b"pair-evaluator-test-run");
    let contract = if format_version == 2 {
        ModularNoesisPairContract::solver_critic_bidirectional(
            &solver_manifest,
            &critic_manifest,
            &pair_run_sha256,
        )
    } else {
        ModularNoesisPairContract::solver_to_critic(
            &solver_manifest,
            &critic_manifest,
            &pair_run_sha256,
        )
    }
    .unwrap();
    serde_json::to_vec(&serde_json::json!({
        "format_version":1,
        "pair_run_sha256":pair_run_sha256,
        "solver_artifact_bundle":solver_bytes,
        "critic_artifact_bundle":critic_bytes,
        "pair_contract_json":contract.to_json_bytes().unwrap(),
        "pair_contract_sha256":contract.contract_sha256().unwrap()
    }))
    .unwrap()
}

fn run(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_noesis_pair_evaluator"))
        .args(args)
        .output()
        .unwrap()
}

#[test]
fn standalone_pair_evaluator_binds_pair_snapshot_report_and_message_ablation() {
    let root = scratch();
    let pair = pair_bundle();
    let pair_path = root.join("pair.bundle.json");
    fs::write(&pair_path, &pair).unwrap();
    let pair_hash = hash(&pair);
    let snapshot = noesis_maze_snapshot::generate_snapshot(991, 4).unwrap();
    let snapshot_path = root.join("heldout.json");
    let (_, snapshot_hash) =
        noesis_maze_snapshot::write_new_snapshot(&snapshot_path, &snapshot).unwrap();
    let report_path = root.join("pair-evaluation.json");
    let output = run(&[
        "evaluate",
        "--pair-bundle",
        pair_path.to_str().unwrap(),
        "--pair-bundle-sha256",
        &pair_hash,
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
    assert_eq!(report["pair_bundle_sha256"], pair_hash);
    assert_eq!(report["snapshot_sha256"], snapshot_hash);
    assert_eq!(report["independent_evaluation"], false);
    assert_eq!(report["cases"], 4);
    assert_eq!(report["case_scores"].as_array().unwrap().len(), 4);
    assert_eq!(
        report["learned_verified_route_rate"],
        summary["learned_verified_route_rate"]
    );
    assert_eq!(report["architecture_id"], MODULAR_NOESIS_ARCHITECTURE_ID);
    assert_eq!(report["architecture_revision"], "2");
    assert_eq!(report["evaluator_sha256"], summary["evaluator_sha256"],);
    assert_eq!(summary["report_sha256"], hash(&report_bytes),);
    assert_eq!(
        fs::metadata(report_path).unwrap().permissions().mode() & 0o777,
        0o400
    );
}

#[test]
fn standalone_pair_evaluator_scores_bidirectional_feedback_ablations() {
    let root = scratch();
    let pair = pair_bundle_version(2);
    let pair_path = root.join("pair-v2.bundle.json");
    fs::write(&pair_path, &pair).unwrap();
    let pair_hash = hash(&pair);
    let snapshot = noesis_maze_snapshot::generate_snapshot(992, 4).unwrap();
    let snapshot_path = root.join("heldout.json");
    let (_, snapshot_hash) =
        noesis_maze_snapshot::write_new_snapshot(&snapshot_path, &snapshot).unwrap();
    let report_path = root.join("pair-v2-evaluation.json");
    let output = run(&[
        "evaluate",
        "--pair-bundle",
        pair_path.to_str().unwrap(),
        "--pair-bundle-sha256",
        &pair_hash,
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
    let report_bytes = fs::read(report_path).unwrap();
    let report: Value = serde_json::from_slice(&report_bytes).unwrap();
    assert_eq!(report["format_version"], 2);
    assert_eq!(
        report["pair_contract_schema"],
        cogfabric_jev_model::modular_noesis::MODULAR_NOESIS_BIDIRECTIONAL_PAIR_SCHEMA_ID
    );
    assert_eq!(report["case_scores"].as_array().unwrap().len(), 4);
    assert_eq!(report["inference_calls_by_role"]["solver"], 4);
    assert_eq!(report["inference_calls_by_role"]["critic"], 2);
    assert_eq!(report["feedback_message_shuffle"], "next_case_cyclic");
    let feedback = &report["feedback_summary"];
    assert!(feedback["learned_verified_routes"].as_u64().unwrap() <= 4);
    assert!(feedback["zero_message_verified_routes"].as_u64().unwrap() <= 4);
    assert!(
        feedback["shuffled_message_verified_routes"]
            .as_u64()
            .unwrap()
            <= 4
    );
    assert_eq!(
        summary["feedback_summary"]["learned_verified_route_rate"],
        feedback["learned_verified_route_rate"]
    );
    for score in report["case_scores"].as_array().unwrap() {
        assert!(score["feedback"]["learned_candidate_sha256"].is_string());
        assert!(score["feedback"]["zero_message_candidate_sha256"].is_string());
        assert!(score["feedback"]["shuffled_message_candidate_sha256"].is_string());
    }
}

#[test]
fn standalone_pair_evaluator_rejects_mismatched_hash_before_report_creation() {
    let root = scratch();
    let pair = pair_bundle();
    let pair_path = root.join("pair.bundle.json");
    fs::write(&pair_path, &pair).unwrap();
    let snapshot = noesis_maze_snapshot::generate_snapshot(12, 2).unwrap();
    let snapshot_path = root.join("heldout.json");
    let (_, snapshot_hash) =
        noesis_maze_snapshot::write_new_snapshot(&snapshot_path, &snapshot).unwrap();
    let report_path = root.join("must-not-exist.json");
    let output = run(&[
        "evaluate",
        "--pair-bundle",
        pair_path.to_str().unwrap(),
        "--pair-bundle-sha256",
        &"0".repeat(64),
        "--snapshot",
        snapshot_path.to_str().unwrap(),
        "--snapshot-sha256",
        &snapshot_hash,
        "--report",
        report_path.to_str().unwrap(),
    ]);
    assert!(!output.status.success());
    assert!(!report_path.exists());
}

#[test]
fn standalone_pair_evaluator_rejects_contract_digest_mismatch() {
    let root = scratch();
    let mut pair: Value = serde_json::from_slice(&pair_bundle()).unwrap();
    pair["pair_contract_sha256"] = Value::String("0".repeat(64));
    let pair_bytes = serde_json::to_vec(&pair).unwrap();
    let pair_path = root.join("pair.bundle.json");
    fs::write(&pair_path, &pair_bytes).unwrap();
    let pair_hash = hash(&pair_bytes);
    let snapshot = noesis_maze_snapshot::generate_snapshot(12, 2).unwrap();
    let snapshot_path = root.join("heldout.json");
    let (_, snapshot_hash) =
        noesis_maze_snapshot::write_new_snapshot(&snapshot_path, &snapshot).unwrap();
    let report_path = root.join("must-not-exist.json");
    let output = run(&[
        "evaluate",
        "--pair-bundle",
        pair_path.to_str().unwrap(),
        "--pair-bundle-sha256",
        &pair_hash,
        "--snapshot",
        snapshot_path.to_str().unwrap(),
        "--snapshot-sha256",
        &snapshot_hash,
        "--report",
        report_path.to_str().unwrap(),
    ]);
    assert!(!output.status.success());
    assert!(!report_path.exists());
}
