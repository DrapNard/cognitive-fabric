use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{collections::BTreeSet, fs, path::PathBuf, process::Command};

fn sha(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn raw_dataset() -> Value {
    let mut episodes = Vec::new();
    for index in 0..5 {
        let repository_id = format!("repo-{index}");
        let source = format!("fn value_{index}() -> u8 {{ {index} }}");
        let source_hash = sha(source.as_bytes());
        episodes.push(json!({
            "episode_id": format!("episode-{index}"),
            "repository": {
                "repository_id": repository_id,
                "url": format!("https://example.test/repo-{index}"),
                "commit": format!("{index:040x}"),
                "license": "MIT",
                "source_sha256": "a".repeat(64),
                "dataset_id": "tiny-developer-fixture-v1"
            },
            "objective": "Add a checked value helper",
            "source_context": [{
                "path": "src/lib.rs",
                "language": "rust",
                "content": source,
                "sha256": source_hash
            }],
            "steps": [
                {
                    "step_id": "inspect-and-patch",
                    "input_text": "Inspect the function and prepare a patch",
                    "tool_results": [],
                    "target_text": null,
                    "target_code": null,
                    "target_patch": {"path":"src/lib.rs", "unified_diff":"--- a/src/lib.rs\n+++ b/src/lib.rs\n@@ -1 +1 @@\n-// old\n+// reviewed patch\n"},
                    "target_tool_call": null,
                    "praxis_action": 0,
                    "noesis_candidate_features": [0.2, 0.8],
                    "noesis_candidate_label": 1,
                    "noesis_control_label": 0,
                    "verification_succeeded": false
                },
                {
                    "step_id": "run-check",
                    "input_text": "Run focused tests",
                    "tool_results": [],
                    "target_text": null,
                    "target_code": null,
                    "target_patch": null,
                    "target_tool_call": {"call_id":"call-1", "name":"cargo_test", "arguments":{"filter":"tiny"}},
                    "praxis_action": 1,
                    "noesis_candidate_features": [0.4, 0.6],
                    "noesis_candidate_label": 0,
                    "noesis_control_label": 0,
                    "verification_succeeded": false
                },
                {
                    "step_id": "continue-after-feedback",
                    "input_text": "Continue from the test result",
                    "tool_results": [{"call_id":"call-1", "content":{"passed":true}, "is_error":false}],
                    "target_text": "The patch is verified.",
                    "target_code": null,
                    "target_patch": null,
                    "target_tool_call": null,
                    "praxis_action": 2,
                    "noesis_candidate_features": [0.7, 0.3],
                    "noesis_candidate_label": 1,
                    "noesis_control_label": 4,
                    "verification_succeeded": true
                }
            ],
            "verification_outcomes": [{"call_id":"call-1", "checker":"tiny_test", "passed":true, "details":"one focused test passed"}],
            "outcome": "success"
        }));
    }
    json!({"schema_version":1,"episodes":episodes})
}

fn temp_dir() -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "cgf-native-joint-training-{}-{}",
        std::process::id(),
        uuid::Uuid::new_v4()
    ));
    fs::create_dir_all(&path).unwrap();
    path
}

fn checkpoint_header(path: &std::path::Path) -> Value {
    let bytes = fs::read(path).unwrap();
    assert_eq!(&bytes[..8], b"CGFJNT01");
    let header_size = u32::from_be_bytes(bytes[8..12].try_into().unwrap()) as usize;
    serde_json::from_slice(&bytes[12..12 + header_size]).unwrap()
}

#[test]
fn tiny_episode_trains_jointly_and_resumes_full_optimizer_checkpoint() {
    let root = temp_dir();
    let input = root.join("episodes.json");
    fs::write(&input, serde_json::to_vec(&raw_dataset()).unwrap()).unwrap();
    let split = root.join("split");
    let prepare = Command::new(env!("CARGO_BIN_EXE_developer_episode_prepare"))
        .args([
            "--input",
            input.to_str().unwrap(),
            "--output-dir",
            split.to_str().unwrap(),
            "--seed",
            "7",
            "--train-fraction",
            "0.6",
            "--validation-fraction",
            "0.2",
        ])
        .status()
        .unwrap();
    assert!(prepare.success());

    let split_names = ["train", "validation", "test"];
    let mut repository_sets = Vec::new();
    let mut split_episodes = Vec::new();
    for split_name in split_names {
        let split: Value =
            serde_json::from_slice(&fs::read(split.join(format!("{split_name}.json"))).unwrap())
                .unwrap();
        let episodes = split["episodes"].as_array().unwrap();
        assert!(!episodes.is_empty());
        repository_sets.push(
            episodes
                .iter()
                .map(|episode| {
                    episode["repository"]["repository_id"]
                        .as_str()
                        .unwrap()
                        .to_owned()
                })
                .collect::<BTreeSet<_>>(),
        );
        split_episodes.extend(episodes.iter().cloned());
    }
    assert!(repository_sets[0].is_disjoint(&repository_sets[1]));
    assert!(repository_sets[0].is_disjoint(&repository_sets[2]));
    assert!(repository_sets[1].is_disjoint(&repository_sets[2]));
    assert_eq!(split_episodes.len(), 5);
    let recorded = &split_episodes[0];
    assert_eq!(recorded["objective"], "Add a checked value helper");
    assert!(recorded["source_context"][0]["content"]
        .as_str()
        .unwrap()
        .starts_with("fn value_"));
    let call_id = recorded["steps"][1]["target_tool_call"]["call_id"]
        .as_str()
        .unwrap();
    assert_eq!(recorded["steps"][0]["target_patch"]["path"], "src/lib.rs");
    assert_eq!(recorded["steps"][2]["tool_results"][0]["call_id"], call_id);
    assert_eq!(recorded["verification_outcomes"][0]["call_id"], call_id);

    let output = root.join("run");
    let replay_path = root.join("replay.json");
    let mut replay_dataset = raw_dataset();
    let mut replay_episode = replay_dataset["episodes"][0].clone();
    replay_episode["repository"]["repository_id"] = json!("repo-historical-replay");
    replay_episode["repository"]["url"] = json!("https://example.test/replay");
    replay_dataset["episodes"] = json!([replay_episode]);
    fs::write(&replay_path, serde_json::to_vec(&replay_dataset).unwrap()).unwrap();
    let trainer = env!("CARGO_BIN_EXE_developer_agent_train");
    let train_path = split.join("train.json");
    let validation_path = split.join("validation.json");
    let test_path = split.join("test.json");
    let common = [
        "--train",
        train_path.to_str().unwrap(),
        "--validation",
        validation_path.to_str().unwrap(),
        "--test",
        test_path.to_str().unwrap(),
        "--output",
        output.to_str().unwrap(),
        "--stage",
        "joint",
        "--device",
        "cpu",
        "--steps",
        "1",
        "--encoder-width",
        "8",
        "--encoder-embedding-width",
        "2",
        "--encoder-hidden-width",
        "4",
        "--encoder-window",
        "16",
        "--praxis-hidden-width",
        "4",
        "--praxis-message-width",
        "4",
        "--praxis-actions",
        "3",
        "--noesis-candidate-width",
        "2",
        "--noesis-hidden-width",
        "4",
        "--noesis-message-width",
        "4",
        "--noesis-candidates",
        "3",
        "--decoder-conditioning-width",
        "16",
        "--decoder-hidden-width",
        "4",
        "--decoder-embedding-width",
        "2",
        "--gradient-accumulation",
        "2",
        "--micro-batch-size",
        "1",
        "--seed",
        "7",
    ]
    .into_iter()
    .chain([
        "--replay-train",
        replay_path.to_str().unwrap(),
        "--replay-interval",
        "2",
    ])
    .collect::<Vec<_>>();
    let rejected_output = root.join("rejected-by-episode-cap");
    let mut over_limit_args = common.to_vec();
    let output_index = over_limit_args
        .iter()
        .position(|arg| *arg == "--output")
        .unwrap()
        + 1;
    over_limit_args[output_index] = rejected_output.to_str().unwrap();
    over_limit_args.extend(["--max-episode-target-bytes", "1"]);
    let over_limit = Command::new(trainer)
        .args(over_limit_args)
        .output()
        .unwrap();
    assert!(!over_limit.status.success());
    assert!(
        String::from_utf8_lossy(&over_limit.stderr).contains("above configured limit 1"),
        "unexpected cap rejection: {}",
        String::from_utf8_lossy(&over_limit.stderr)
    );
    assert!(
        !rejected_output.exists(),
        "invalid input must be rejected before creating training output"
    );

    let encoder_output = root.join("stage-encoder-decoder");
    let mut encoder_args = common.to_vec();
    let output_index = encoder_args
        .iter()
        .position(|arg| *arg == "--output")
        .unwrap()
        + 1;
    encoder_args[output_index] = encoder_output.to_str().unwrap();
    let stage_index = encoder_args
        .iter()
        .position(|arg| *arg == "--stage")
        .unwrap()
        + 1;
    encoder_args[stage_index] = "encoder-decoder";
    let first = Command::new(env!("CARGO_BIN_EXE_developer_training"))
        .args(["train", "--"])
        .args(encoder_args)
        .status()
        .unwrap();
    assert!(first.success());
    let first_report: Value =
        serde_json::from_slice(&fs::read(encoder_output.join("evaluation-report.json")).unwrap())
            .unwrap();
    assert_eq!(first_report["completed_updates"], 1);
    assert_eq!(first_report["stage"], "encoder_decoder");
    assert_eq!(first_report["learned_competence_claimed"], false);
    assert!(first_report["update_wall_millis"].as_u64().is_some());
    assert!(first_report["updates_per_second"]
        .as_f64()
        .is_some_and(|rate| rate.is_finite() && rate >= 0.0));
    assert!(
        encoder_output
            .join("joint-training.checkpoint")
            .metadata()
            .unwrap()
            .len()
            > 0
    );

    let stage_output = root.join("stage-cognitive");
    let mut stage_args = common.to_vec();
    let output_index = stage_args
        .iter()
        .position(|arg| *arg == "--output")
        .unwrap()
        + 1;
    stage_args[output_index] = stage_output.to_str().unwrap();
    let stage_index = stage_args.iter().position(|arg| *arg == "--stage").unwrap() + 1;
    stage_args[stage_index] = "cognitive";
    let init_checkpoint = encoder_output.join("joint-training.checkpoint");
    stage_args.extend(["--init-from", init_checkpoint.to_str().unwrap()]);
    let staged = Command::new(trainer).args(stage_args).status().unwrap();
    assert!(staged.success());
    assert!(stage_output
        .join("joint-training.checkpoint")
        .metadata()
        .is_ok());

    let cognitive_checkpoint = stage_output.join("joint-training.checkpoint");
    let mut joint_args = common.to_vec();
    joint_args.extend(["--init-from", cognitive_checkpoint.to_str().unwrap()]);
    let joint = Command::new(trainer).args(&joint_args).status().unwrap();
    assert!(joint.success());

    let mut mismatched_job_pin_args = common.to_vec();
    let dataset_pin = "a".repeat(64);
    let trainer_pin = "b".repeat(64);
    mismatched_job_pin_args.extend([
        "--job-dataset-sha256",
        &dataset_pin,
        "--job-trainer-sha256",
        &trainer_pin,
        "--resume",
    ]);
    let mismatched_resume = Command::new(trainer)
        .args(mismatched_job_pin_args)
        .output()
        .unwrap();
    assert!(!mismatched_resume.status.success());
    assert!(
        String::from_utf8_lossy(&mismatched_resume.stderr)
            .contains("joint checkpoint identity does not match"),
        "changing durable pins must reject checkpoint recovery: {}",
        String::from_utf8_lossy(&mismatched_resume.stderr)
    );

    let joint_report: Value =
        serde_json::from_slice(&fs::read(output.join("evaluation-report.json")).unwrap()).unwrap();
    assert_eq!(joint_report["stage"], "joint");
    assert_eq!(joint_report["replay_episodes"], 1);
    assert_eq!(joint_report["replay_interval"], 2);
    assert_eq!(
        joint_report["replay_dataset_sha256"],
        sha(&fs::read(&replay_path).unwrap())
    );

    let mut changed_replay_settings = common.clone();
    let interval_index = changed_replay_settings
        .iter()
        .position(|arg| *arg == "--replay-interval")
        .unwrap()
        + 1;
    changed_replay_settings[interval_index] = "3";
    changed_replay_settings.push("--resume");
    let settings_rejected = Command::new(trainer)
        .args(changed_replay_settings)
        .output()
        .unwrap();
    assert!(!settings_rejected.status.success());
    assert!(String::from_utf8_lossy(&settings_rejected.stderr)
        .contains("joint checkpoint identity does not match"));

    let mut changed_replay_bytes = replay_dataset.clone();
    changed_replay_bytes["episodes"][0]["objective"] = json!("Changed historical objective");
    fs::write(
        &replay_path,
        serde_json::to_vec(&changed_replay_bytes).unwrap(),
    )
    .unwrap();
    let mut changed_replay_args = common.clone();
    changed_replay_args.push("--resume");
    let bytes_rejected = Command::new(trainer)
        .args(changed_replay_args)
        .output()
        .unwrap();
    assert!(!bytes_rejected.status.success());
    assert!(String::from_utf8_lossy(&bytes_rejected.stderr)
        .contains("joint checkpoint identity does not match"));
    fs::write(&replay_path, serde_json::to_vec(&replay_dataset).unwrap()).unwrap();

    let mut resume_args = common.to_vec();
    let steps_index = resume_args.iter().position(|arg| *arg == "1").unwrap();
    resume_args[steps_index] = "2";
    resume_args.push("--resume");
    let resumed = Command::new(trainer)
        .args(resume_args.clone())
        .status()
        .unwrap();
    assert!(resumed.success());
    let resumed_report: Value =
        serde_json::from_slice(&fs::read(output.join("evaluation-report.json")).unwrap()).unwrap();
    assert_eq!(resumed_report["completed_updates"], 2);
    assert!(resumed_report["initial_validation_loss"].is_number());
    assert!(resumed_report["initial_test_loss"].is_number());
    assert!(resumed_report["validation_loss"].is_number());
    assert!(resumed_report["test_loss"].is_number());
    let inference_artifact = output.join("joint-developer-model.cgf");
    let inference_artifact_bytes = fs::read(&inference_artifact).unwrap();
    assert!(!inference_artifact_bytes.is_empty());
    assert_eq!(
        resumed_report["model_artifact_sha256"],
        sha(&inference_artifact_bytes),
        "evaluation metadata must pin the exported model-only inference artifact"
    );
    let runtime_artifact = cogfabric_jev_lab::joint_developer_artifact::load_artifact(
        &inference_artifact_bytes,
        &cogfabric_jev_model::cpu_device(),
    )
    .unwrap();
    assert_eq!(
        runtime_artifact.artifact_sha256,
        resumed_report["model_artifact_sha256"]
    );
    let production_artifact = cogfabric_jev_model::joint_developer::load_artifact(
        &inference_artifact_bytes,
        &cogfabric_jev_model::cpu_device(),
    )
    .unwrap();
    production_artifact.validate_executable_candidate().unwrap();
    assert_eq!(
        production_artifact.artifact_sha256,
        resumed_report["model_artifact_sha256"]
    );
    let generated = runtime_artifact
        .model
        .infer_turn(
            &cogfabric_jev_model::cpu_device(),
            &runtime_artifact.artifact_sha256,
            None,
            b"fn value() -> u8 { 1 }",
            "make a checked value helper",
            br#"{"test_result":"passed"}"#,
            &[0.0, 0.0],
            2,
            |_| Ok(vec![u16::from(b'X')]),
            |_| Ok(()),
        )
        .unwrap();
    assert_eq!(generated.generated_delta, b"XX");
    assert_eq!(
        generated.state.artifact_sha256,
        runtime_artifact.artifact_sha256
    );

    let uninterrupted_output = root.join("uninterrupted");
    let mut uninterrupted_args = joint_args;
    let output_index = uninterrupted_args
        .iter()
        .position(|arg| *arg == "--output")
        .unwrap()
        + 1;
    uninterrupted_args[output_index] = uninterrupted_output.to_str().unwrap();
    let steps_index = uninterrupted_args
        .iter()
        .position(|arg| *arg == "1")
        .unwrap();
    uninterrupted_args[steps_index] = "2";
    let uninterrupted = Command::new(trainer)
        .args(uninterrupted_args)
        .status()
        .unwrap();
    assert!(uninterrupted.success());
    let uninterrupted_report: Value = serde_json::from_slice(
        &fs::read(uninterrupted_output.join("evaluation-report.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(
        resumed_report["validation_loss"],
        uninterrupted_report["validation_loss"]
    );
    assert_eq!(
        resumed_report["test_loss"],
        uninterrupted_report["test_loss"]
    );
    let resumed_checkpoint = output.join("joint-training.checkpoint");
    let uninterrupted_checkpoint = uninterrupted_output.join("joint-training.checkpoint");
    let resumed_header = checkpoint_header(&resumed_checkpoint);
    let uninterrupted_header = checkpoint_header(&uninterrupted_checkpoint);
    assert_eq!(
        resumed_header["model_sha256"], uninterrupted_header["model_sha256"],
        "resume must reproduce the model after the same ordered updates"
    );
    assert_eq!(resumed_header["completed_updates"], 2);
    assert_eq!(resumed_header["seed"], 7);
    assert_eq!(resumed_header["precision"], "f32");
    assert_eq!(resumed_header["gradient_accumulation"], 2);
    assert_eq!(resumed_header["micro_batch_size"], 1);
    assert_eq!(resumed_header["format_version"], 3);
    assert!(resumed_header["trainer_executable_sha256"].is_string());
    assert_eq!(
        resumed_report["trainer_executable_sha256"],
        resumed_header["trainer_executable_sha256"]
    );
    assert!(resumed_header["model_sha256"].is_string());
    assert!(resumed_header["optimizer_sha256"].is_string());
    assert!(uninterrupted_header["optimizer_sha256"].is_string());

    // The full model and optimizer payloads remain valid, but a different
    // executable pin must refuse same-stage recovery.
    let mut mismatched_checkpoint = fs::read(&resumed_checkpoint).unwrap();
    let header_size = u32::from_be_bytes(mismatched_checkpoint[8..12].try_into().unwrap()) as usize;
    let header_end = 12 + header_size;
    let mut header: Value = serde_json::from_slice(&mismatched_checkpoint[12..header_end]).unwrap();
    let trainer_hash = header["trainer_executable_sha256"].as_str().unwrap();
    let replacement_hash = if trainer_hash.starts_with('0') {
        format!("1{}", &trainer_hash[1..])
    } else {
        format!("0{}", &trainer_hash[1..])
    };
    header["trainer_executable_sha256"] = Value::String(replacement_hash);
    let changed_header = serde_json::to_vec(&header).unwrap();
    assert_eq!(changed_header.len(), header_size);
    mismatched_checkpoint[12..header_end].copy_from_slice(&changed_header);
    fs::write(&resumed_checkpoint, mismatched_checkpoint).unwrap();
    let rejected = Command::new(trainer).args(resume_args).output().unwrap();
    assert!(!rejected.status.success());
    assert!(String::from_utf8_lossy(&rejected.stderr).contains("identity does not match"));
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn source_pretraining_stage_consumes_pinned_splits_and_resumes() {
    let root = temp_dir();
    let source_dir = root.join("source-pretraining");
    fs::create_dir(&source_dir).unwrap();
    let write_split = |name: &str, split: &str, family: &str| {
        let value = json!({
            "format_version": 1,
            "objective": "source-continuation/v1",
            "split": split,
            "examples": [{
                "repository_family_id": family,
                "source_id": format!("doc.{split}"),
                "license": "MIT",
                "normalized_source_sha256": "a".repeat(64),
                "prefix_utf8": "fn value() -> u8 {",
                "target_utf8": " 1 }"
            }]
        });
        let path = source_dir.join(name);
        fs::write(path, serde_json::to_vec(&value).unwrap()).unwrap();
    };
    write_split("reference.json", "train", "repo.train");
    write_split("validation.json", "validation", "repo.validation");
    write_split("test.json", "test", "repo.test");

    let output = root.join("source-run");
    let train_path = source_dir.join("reference.json");
    let validation_path = source_dir.join("validation.json");
    let test_path = source_dir.join("test.json");
    let trainer = env!("CARGO_BIN_EXE_developer_agent_train");
    let common = [
        "--train",
        train_path.to_str().unwrap(),
        "--validation",
        validation_path.to_str().unwrap(),
        "--test",
        test_path.to_str().unwrap(),
        "--output",
        output.to_str().unwrap(),
        "--stage",
        "source-pretrain",
        "--device",
        "cpu",
        "--steps",
        "1",
        "--encoder-width",
        "8",
        "--encoder-embedding-width",
        "2",
        "--encoder-hidden-width",
        "4",
        "--encoder-window",
        "16",
        "--praxis-hidden-width",
        "4",
        "--praxis-message-width",
        "1",
        "--praxis-actions",
        "2",
        "--noesis-candidate-width",
        "1",
        "--noesis-hidden-width",
        "4",
        "--noesis-message-width",
        "1",
        "--noesis-candidates",
        "2",
        "--decoder-conditioning-width",
        "16",
        "--decoder-hidden-width",
        "4",
        "--decoder-embedding-width",
        "2",
        "--seed",
        "7",
    ];
    assert!(Command::new(trainer)
        .args(common)
        .status()
        .unwrap()
        .success());
    let first_report: Value =
        serde_json::from_slice(&fs::read(output.join("evaluation-report.json")).unwrap()).unwrap();
    assert_eq!(first_report["stage"], "source_pretrain");
    assert_eq!(first_report["verified_agent_labels_present"], false);
    assert_eq!(first_report["learned_competence_claimed"], false);
    assert_eq!(first_report["dataset_identity"]["role"], "pretraining");
    assert_eq!(first_report["dataset_objective"], "source-continuation/v1");
    assert_eq!(first_report["train_source_examples"], 1);
    assert_eq!(first_report["train_episodes"], 0);
    assert_eq!(first_report["learned_competence_claimed"], false);
    assert!(first_report["update_wall_millis"].as_u64().is_some());
    assert!(first_report["updates_per_second"]
        .as_f64()
        .is_some_and(|rate| rate.is_finite() && rate >= 0.0));

    let mut resume_args = common.to_vec();
    let steps_index = resume_args.iter().position(|arg| *arg == "1").unwrap();
    resume_args[steps_index] = "2";
    resume_args.push("--resume");
    assert!(Command::new(trainer)
        .args(resume_args)
        .status()
        .unwrap()
        .success());
    let resumed_report: Value =
        serde_json::from_slice(&fs::read(output.join("evaluation-report.json")).unwrap()).unwrap();
    assert_eq!(resumed_report["completed_updates"], 2);
    assert_eq!(resumed_report["train_source_examples"], 1);
    fs::remove_dir_all(root).unwrap();
}
