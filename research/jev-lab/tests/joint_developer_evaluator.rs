use cogfabric_jev_lab::{
    developer_episode::{
        prepare, CompiledVerification, Dataset, Episode, EpisodeOutcome, EpisodeStep,
        RepositoryProvenance, SourceFile, SplitManifest,
    },
    joint_developer_artifact::encode_artifact,
    joint_developer_training::{JointDeveloperModel, JointModelConfig},
};
use cogfabric_jev_model::cpu_device;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
};

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn episode(id: &str, repository_id: &str) -> Episode {
    let target = "fn fixture() {}";
    let source = "fn main() {}";
    Episode {
        episode_id: id.into(),
        repository: RepositoryProvenance {
            repository_id: repository_id.into(),
            url: format!("https://example.test/{repository_id}"),
            commit: "fixture-commit".into(),
            license: "MIT".into(),
            source_sha256: "a".repeat(64),
            dataset_id: "independent-evaluator-fixture".into(),
        },
        objective: "Create the fixture function".into(),
        source_context: vec![SourceFile {
            path: "src/lib.rs".into(),
            language: "rust".into(),
            content: source.into(),
            sha256: sha256(source.as_bytes()),
            provenance: None,
        }],
        steps: vec![EpisodeStep {
            step_id: "turn-1".into(),
            input_text: "Write the function".into(),
            agent_request_messages: vec![],
            agent_trace_provenance: None,
            tool_results: vec![],
            target_text: Some(target.into()),
            target_code: None,
            target_patch: None,
            target_tool_call: None,
            target_tool_calls: vec![],
            praxis_action: Some(0),
            noesis_candidate_features: Some(vec![0.0]),
            noesis_candidate_label: Some(0),
            noesis_control_label: Some(0),
            verification_succeeded: Some(true),
        }],
        verification_outcomes: vec![],
        compiled_verification: Some(CompiledVerification {
            final_step_id: "turn-1".into(),
            final_target_kind: "text".into(),
            checker: "fixture_checker".into(),
            criterion: None,
            result_sha256: sha256(target.as_bytes()),
            verification_event_sha256: "b".repeat(64),
        }),
        outcome: EpisodeOutcome::Success,
    }
}

struct Fixture {
    root: PathBuf,
    artifact: Vec<u8>,
    baseline_artifact: Vec<u8>,
    train_dataset: Vec<u8>,
    validation_dataset: Vec<u8>,
    dataset: Vec<u8>,
    manifest: Vec<u8>,
}

impl Fixture {
    fn new() -> Self {
        Self::with_artifact_split_pins(None)
    }

    fn with_artifact_split_pins(pins: Option<(&str, &str)>) -> Self {
        let root = std::env::temp_dir().join(format!(
            "cgf-joint-dev-evaluator-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));
        fs::create_dir(&root).unwrap();
        let source = serde_json::to_vec(&Dataset {
            schema_version: 3,
            episodes: vec![
                episode("ep-a", "repo-a"),
                episode("ep-b", "repo-b"),
                episode("ep-c", "repo-c"),
            ],
        })
        .unwrap();
        let prepared = prepare(&source, 71, 0.34, 0.33).unwrap();
        let train_dataset = serde_json::to_vec_pretty(&prepared.datasets["train"]).unwrap();
        let validation_dataset =
            serde_json::to_vec_pretty(&prepared.datasets["validation"]).unwrap();
        let test_dataset = &prepared.datasets["test"];
        let dataset = serde_json::to_vec_pretty(test_dataset).unwrap();
        let manifest = serde_json::to_vec_pretty(&SplitManifest {
            format_version: 1,
            seed: 71,
            train_fraction: 0.34,
            validation_fraction: 0.33,
            test_fraction: 0.33,
            source_sha256: sha256(&source),
            train_sha256: prepared.hashes["train"].clone(),
            validation_sha256: prepared.hashes["validation"].clone(),
            test_sha256: prepared.hashes["test"].clone(),
            episode_counts: prepared.episode_counts.clone(),
            repository_counts: prepared.repository_counts.clone(),
            repository_assignments: prepared.repository_assignments.clone(),
        })
        .unwrap();
        let train_pin = pins.map_or(prepared.hashes["train"].as_str(), |pins| pins.0);
        let validation_pin = pins.map_or(prepared.hashes["validation"].as_str(), |pins| pins.1);
        let config = JointModelConfig {
            encoder_width: 8,
            encoder_embedding_width: 2,
            encoder_hidden_width: 4,
            encoder_window: 16,
            praxis_hidden_width: 4,
            praxis_message_width: 2,
            praxis_actions: 2,
            noesis_candidate_width: 1,
            noesis_hidden_width: 4,
            noesis_message_width: 2,
            noesis_candidates: 2,
            decoder_conditioning_width: 16,
            decoder_hidden_width: 4,
            decoder_embedding_width: 2,
        };
        let model = JointDeveloperModel::new(config, &cpu_device()).unwrap();
        let artifact = encode_artifact(
            &model,
            config,
            "test/joint-evaluator-fixture",
            "joint",
            1,
            "jev_lab.developer_agent_train",
            "0.4.0",
            71,
            train_pin,
            validation_pin,
            &sha256(&dataset),
        )
        .unwrap();
        let baseline_model = JointDeveloperModel::new(config, &cpu_device()).unwrap();
        let baseline_artifact = encode_artifact(
            &baseline_model,
            config,
            "test/joint-evaluator-baseline-fixture",
            "joint",
            1,
            "jev_lab.developer_agent_train",
            "0.4.0",
            71,
            train_pin,
            validation_pin,
            &sha256(&dataset),
        )
        .unwrap();
        Self {
            root,
            artifact,
            baseline_artifact,
            train_dataset,
            validation_dataset,
            dataset,
            manifest,
        }
    }

    fn run(&self, dataset_override: Option<&[u8]>) -> Output {
        self.run_with_overrides(None, None, dataset_override, None)
    }

    fn run_with_overrides(
        &self,
        train_override: Option<&[u8]>,
        validation_override: Option<&[u8]>,
        dataset_override: Option<&[u8]>,
        manifest_override: Option<&[u8]>,
    ) -> Output {
        let artifact_path = self.root.join("model.cgf");
        let baseline_artifact_path = self.root.join("baseline.cgf");
        let dataset_path = self.root.join("test.json");
        let train_path = self.root.join("train.json");
        let validation_path = self.root.join("validation.json");
        let manifest_path = self.root.join("split-manifest.json");
        let report_path = self.root.join("report.json");
        fs::write(&artifact_path, &self.artifact).unwrap();
        fs::write(&baseline_artifact_path, &self.baseline_artifact).unwrap();
        let train_dataset = train_override.unwrap_or(&self.train_dataset);
        let validation_dataset = validation_override.unwrap_or(&self.validation_dataset);
        let manifest = manifest_override.unwrap_or(&self.manifest);
        fs::write(&train_path, train_dataset).unwrap();
        fs::write(&validation_path, validation_dataset).unwrap();
        fs::write(&dataset_path, dataset_override.unwrap_or(&self.dataset)).unwrap();
        fs::write(&manifest_path, manifest).unwrap();
        Command::new(env!("CARGO_BIN_EXE_joint_developer_evaluator"))
            .arg("--artifact")
            .arg(&artifact_path)
            .arg("--artifact-sha256")
            .arg(sha256(&self.artifact))
            .arg("--baseline-artifact")
            .arg(&baseline_artifact_path)
            .arg("--baseline-artifact-sha256")
            .arg(sha256(&self.baseline_artifact))
            .arg("--train-split")
            .arg(&train_path)
            .arg("--train-split-sha256")
            .arg(sha256(train_dataset))
            .arg("--validation-split")
            .arg(&validation_path)
            .arg("--validation-split-sha256")
            .arg(sha256(validation_dataset))
            .arg("--test-split")
            .arg(&dataset_path)
            .arg("--test-split-sha256")
            .arg(sha256(dataset_override.unwrap_or(&self.dataset)))
            .arg("--split-manifest")
            .arg(&manifest_path)
            .arg("--split-manifest-sha256")
            .arg(sha256(manifest))
            .arg("--report")
            .arg(&report_path)
            .output()
            .unwrap()
    }

    fn run_external(&self, dataset_bytes: &[u8], manifest_bytes: &[u8]) -> Output {
        let artifact_path = self.root.join("external-model.cgf");
        let baseline_artifact_path = self.root.join("external-baseline.cgf");
        let dataset_path = self.root.join("external-test.json");
        let manifest_path = self.root.join("external-suite.json");
        let report_path = self.root.join("external-report.json");
        fs::write(&artifact_path, &self.artifact).unwrap();
        fs::write(&baseline_artifact_path, &self.baseline_artifact).unwrap();
        fs::write(&dataset_path, dataset_bytes).unwrap();
        fs::write(&manifest_path, manifest_bytes).unwrap();
        Command::new(env!("CARGO_BIN_EXE_joint_developer_external_evaluator"))
            .arg("--artifact")
            .arg(&artifact_path)
            .arg("--artifact-sha256")
            .arg(sha256(&self.artifact))
            .arg("--baseline-artifact")
            .arg(&baseline_artifact_path)
            .arg("--baseline-artifact-sha256")
            .arg(sha256(&self.baseline_artifact))
            .arg("--test-dataset")
            .arg(&dataset_path)
            .arg("--test-dataset-sha256")
            .arg(sha256(dataset_bytes))
            .arg("--suite-manifest")
            .arg(&manifest_path)
            .arg("--suite-manifest-sha256")
            .arg(sha256(manifest_bytes))
            .arg("--report")
            .arg(&report_path)
            .output()
            .unwrap()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

#[test]
fn evaluator_rejects_artifact_with_mismatched_training_split_pins() {
    let fixture = Fixture::with_artifact_split_pins(Some((&"c".repeat(64), &"d".repeat(64))));
    let output = fixture.run(None);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr)
        .contains("artifact train/validation/test dataset hashes do not match split manifest"));
}

#[test]
fn candidate_baseline_evaluator_report_is_bound_to_artifacts_and_test_split() {
    let fixture = Fixture::new();
    let output = fixture.run(None);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let summary: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert!(summary["acceptance_passed"].is_boolean());
    let report_path = summary["report"].as_str().unwrap();
    let report: Value = serde_json::from_slice(&fs::read(report_path).unwrap()).unwrap();
    assert_eq!(
        report["evaluation_kind"],
        "joint_developer_candidate_vs_exact_baseline"
    );
    assert_eq!(report["independent_evaluation"], false);
    assert!(report["acceptance"]["passed"].is_boolean());
    assert!(report["acceptance"]["primary_metric_improved"].is_boolean());
    assert_eq!(report["device"], "cpu");
    assert_eq!(report["candidate"]["execution"], "standalone_rust_binary");
    assert_eq!(
        report["candidate"]["artifact_sha256"],
        sha256(&fixture.artifact)
    );
    assert_eq!(
        report["baseline"]["artifact_sha256"],
        sha256(&fixture.baseline_artifact)
    );
    assert_eq!(
        report["candidate"]["dataset_sha256"],
        sha256(&fixture.dataset)
    );
    assert_eq!(
        report["baseline"]["dataset_sha256"],
        sha256(&fixture.dataset)
    );
    assert_eq!(
        report["candidate"]["split_manifest_sha256"],
        sha256(&fixture.manifest)
    );
    assert_eq!(
        report["candidate"]["artifact_test_dataset_sha256"],
        sha256(&fixture.dataset)
    );
    assert_eq!(report["candidate"]["split"], "test");
    assert_eq!(
        report["candidate"]["train_dataset_sha256"],
        report["candidate"]["artifact_train_dataset_sha256"]
    );
    assert_eq!(
        report["candidate"]["validation_dataset_sha256"],
        report["candidate"]["artifact_validation_dataset_sha256"]
    );
    assert_eq!(
        report["candidate"]["train_dataset_sha256"],
        report["baseline"]["train_dataset_sha256"]
    );
    assert_eq!(
        report["candidate"]["validation_dataset_sha256"],
        report["baseline"]["validation_dataset_sha256"]
    );
    assert_eq!(report["candidate"]["turns"], 1);
    assert_eq!(report["candidate"]["praxis_action"]["total"], 1);
    assert_eq!(report["candidate"]["noesis_candidate"]["total"], 1);
    assert_eq!(report["candidate"]["noesis_control"]["total"], 1);
    assert!(report["candidate"]["evaluation_wall_time_ms"].is_u64());
    assert!(report["baseline"]["evaluation_wall_time_ms"].is_u64());
    assert!(report["candidate"]["generated_byte_tokens"].is_u64());
    assert!(report["baseline"]["generated_byte_tokens"].is_u64());
    assert!(
        report["candidate"]["process_peak_rss_kib"].is_number()
            || report["candidate"]["process_peak_rss_kib"].is_null()
    );
    assert!(
        report["baseline"]["process_peak_rss_kib"].is_number()
            || report["baseline"]["process_peak_rss_kib"].is_null()
    );
    assert!(report["cost_deltas"]["evaluation_wall_time_ms"].is_i64());
    assert!(report["cost_deltas"]["generated_byte_tokens"].is_i64());
    assert!(
        report["cost_deltas"]["process_peak_rss_kib"].is_number()
            || report["cost_deltas"]["process_peak_rss_kib"].is_null()
    );
    assert!(
        report["cost_deltas"]["generated_byte_tokens_per_second"].is_number()
            || report["cost_deltas"]["generated_byte_tokens_per_second"].is_null()
    );
    assert_eq!(
        summary["evaluation_wall_time_ms_delta"],
        report["cost_deltas"]["evaluation_wall_time_ms"]
    );
    let exact = report["candidate"]["generated_target_matches"]
        .as_u64()
        .unwrap() as f64;
    assert_eq!(
        report["candidate"]["exact_target_accuracy"]
            .as_f64()
            .unwrap(),
        exact
    );
    let byte_matches = report["candidate"]["byte_token_matches"].as_u64().unwrap() as f64;
    let byte_tokens = report["candidate"]["byte_token_count"].as_u64().unwrap() as f64;
    assert!(byte_tokens > 0.0);
    assert_eq!(
        report["candidate"]["byte_token_accuracy"].as_f64().unwrap(),
        byte_matches / byte_tokens
    );

    let mut changed_split = fixture.dataset.clone();
    changed_split.push(b' ');
    let mismatch = fixture.run(Some(&changed_split));
    assert!(!mismatch.status.success());
    assert!(String::from_utf8_lossy(&mismatch.stderr)
        .contains("test split bytes do not match split-manifest hash"));
}

#[test]
fn evaluator_recomputes_all_repository_split_memberships() {
    let fixture = Fixture::new();
    let mut train: Value = serde_json::from_slice(&fixture.train_dataset).unwrap();
    let test: Value = serde_json::from_slice(&fixture.dataset).unwrap();
    let test_repository = test["episodes"][0]["repository"]["repository_id"]
        .as_str()
        .unwrap()
        .to_owned();
    train["episodes"][0]["repository"]["repository_id"] = test_repository.into();
    let train = serde_json::to_vec_pretty(&train).unwrap();
    let mut manifest: Value = serde_json::from_slice(&fixture.manifest).unwrap();
    manifest["train_sha256"] = sha256(&train).into();
    let manifest = serde_json::to_vec_pretty(&manifest).unwrap();
    let output = fixture.run_with_overrides(Some(&train), None, None, Some(&manifest));
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr)
        .contains("train repositories do not exactly match repository assignments and counts"));
}

fn external_suite_manifest(dataset: &[u8], episode_count: usize) -> Vec<u8> {
    serde_json::to_vec_pretty(&serde_json::json!({
        "format_version": 1,
        "suite_id": "external.fixture",
        "suite_revision": "2026-12-17",
        "publisher": "separate-evaluation-fixture",
        "source_sha256": "d".repeat(64),
        "license": "CC-BY-4.0",
        "dataset_sha256": sha256(dataset),
        "episode_count": episode_count,
    }))
    .unwrap()
}

#[test]
fn external_evaluator_uses_separately_pinned_suite_without_claiming_independence() {
    let fixture = Fixture::new();
    let mut dataset: Value = serde_json::from_slice(&fixture.dataset).unwrap();
    dataset["episodes"][0]["episode_id"] = "external-suite-episode-1".into();
    let dataset = serde_json::to_vec_pretty(&dataset).unwrap();
    let manifest = external_suite_manifest(&dataset, 1);
    let output = fixture.run_external(&dataset, &manifest);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let summary: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(summary["independent_evaluation"], false);
    assert_eq!(
        summary["suite_input_mode"],
        "separately_supplied_external_dataset_and_manifest"
    );
    assert_eq!(summary["suite_id"], "external.fixture");
    assert_eq!(summary["suite_dataset_sha256"], sha256(&dataset));
    assert_eq!(summary["suite_manifest_sha256"], sha256(&manifest));
    assert!(summary["candidate_inference_wall_time_ms"].is_u64());
    assert!(summary["baseline_inference_wall_time_ms"].is_u64());
    assert!(summary["inference_wall_time_ms_delta"].is_i64());
    assert_eq!(summary["report_sha256"].as_str().unwrap().len(), 64);
    let report_path = summary["report"].as_str().unwrap();
    let report: Value = serde_json::from_slice(&fs::read(report_path).unwrap()).unwrap();
    assert_eq!(report["independent_evaluation"], false);
    assert_eq!(report["suite_dataset_sha256"], sha256(&dataset));
    assert_eq!(report["candidate"]["episodes"], 1);
    assert_eq!(report["candidate"]["turns"], 1);
    assert_ne!(
        report["candidate"]["artifact_declared_test_dataset_sha256"],
        report["suite_dataset_sha256"]
    );
    assert_ne!(
        report["baseline"]["artifact_declared_test_dataset_sha256"],
        report["suite_dataset_sha256"]
    );
    assert_eq!(
        report["candidate"]["generated_target_matches"],
        report["baseline"]["generated_target_matches"]
    );
}

#[test]
fn external_evaluator_rejects_suite_hash_drift_and_artifact_test_overlap() {
    let fixture = Fixture::new();
    let mut changed_dataset = fixture.dataset.clone();
    changed_dataset.push(b' ');
    let bad_manifest = external_suite_manifest(&fixture.dataset, 1);
    let output = fixture.run_external(&changed_dataset, &bad_manifest);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr)
        .contains("manifest is malformed or its dataset hash does not match"));

    let overlapping_manifest = external_suite_manifest(&fixture.dataset, 1);
    let output = fixture.run_external(&fixture.dataset, &overlapping_manifest);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr)
        .contains("external suite must differ from each artifact's declared test split"));
}
