use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{fs, path::PathBuf, process::Command};

use cogfabric::{
    config::Config,
    store::{
        self,
        training_jobs::{
            joint_developer_parameter_count, TrainingJobConfig, TrainingJobSpec,
            JOINT_DEVELOPER_ARCHITECTURE_ID, JOINT_DEVELOPER_ARCHITECTURE_REVISION,
            JOINT_DEVELOPER_TRAINER_ID, JOINT_DEVELOPER_TRAINER_REVISION,
        },
        Store,
    },
};
use cogfabric_jev_model::joint_developer::JointDeveloperDimensions;

fn sha(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn temp_dir() -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "cgf-episode-convert-cli-{}-{}",
        std::process::id(),
        uuid::Uuid::new_v4()
    ));
    fs::create_dir_all(&path).unwrap();
    path
}

fn fixture(root: &std::path::Path) -> (PathBuf, PathBuf, String) {
    let prepared = root.join("prepared");
    fs::create_dir(&prepared).unwrap();
    let body = "A reviewed guidance document for the local test fixture.";
    let artifact = format!("## Source docs\n\n{body}\n\n");
    let artifact_sha = sha(artifact.as_bytes());
    let manifest_sha = sha(b"operator-reviewed source manifest");
    let context = json!({
        "format_version":1,
        "manifest_sha256":manifest_sha,
        "artifact_sha256":artifact_sha,
        "sources":[{
            "id":"docs",
            "path":"docs.txt",
            "body":body,
            "source":"https://docs.example.test/guide",
            "license":"CC0",
            "original_sha256":sha(b"original source bytes"),
            "normalized_sha256":sha(body.as_bytes()),
            "acquisition_url_sha256":null,
            "repository_family_id":"repo-family.docs"
        }]
    });
    let context_bytes = serde_json::to_vec(&context).unwrap();
    fs::write(prepared.join("reference-context.json"), &context_bytes).unwrap();
    fs::write(prepared.join("artifact.md"), artifact.as_bytes()).unwrap();
    let report = json!({
        "format_version":2,
        "manifest_sha256":manifest_sha,
        "reviewer":"operator-fixture",
        "sources_reviewed_by_operator":true,
        "independent_review_proven":false,
        "untrusted_data":true,
        "permissions_granted":false,
        "candidate_created":false,
        "model_promoted":false,
        "artifact_sha256":artifact_sha,
        "artifact_bytes":artifact.len(),
        "held_out_documents":2,
        "held_out_sha256":sha(b"held-out docs"),
        "input_bytes":100,
        "sources":[
            {"id":"docs","path":"docs.txt","source":"https://docs.example.test/guide","license":"CC0","split":"reference","original_sha256":sha(b"original source bytes"),"normalized_sha256":sha(body.as_bytes()),"normalized_bytes":body.len(),"duplicate_of":null,"repository_family_id":"repo-family.docs"},
            {"id":"validation","path":"validation.txt","source":"fixture","license":"CC0","split":"validation","original_sha256":sha(b"validation original"),"normalized_sha256":sha(b"validation normalized"),"normalized_bytes":22,"duplicate_of":null,"repository_family_id":"repo-family.validation"},
            {"id":"test","path":"test.txt","source":"fixture","license":"CC0","split":"test","original_sha256":sha(b"test original"),"normalized_sha256":sha(b"test normalized"),"normalized_bytes":17,"duplicate_of":null,"repository_family_id":"repo-family.test"}
        ],
        "cleaning":"utf8-newlines-trailing-whitespace/v1",
        "deduplication":"normalized-document-sha256/v1",
        "split_overlap_check":"exact-normalized-documents-and-paragraphs-at-least-32-bytes/v1",
        "reference_context_sha256":sha(&context_bytes)
    });
    let report_bytes = serde_json::to_vec(&report).unwrap();
    fs::write(prepared.join("report.json"), &report_bytes).unwrap();

    let result = "The verified result.";
    let objective = "Explain the reviewed behavior.";
    let experiences = (0..3)
        .map(|index| {
            let task_id = format!("task-{index}");
            let call_id = format!("call-{index}");
            let session_id = format!("session-{index}");
            let first = json!({
                "format_version":1,
                "task_id":task_id,
                "session_id":session_id,
                "generation":1,
                "request_messages":[{"role":"user","content":objective,"tool_call_id":null,"provenance":"client_input"}],
                "completion":{"content":"I will inspect the source.","tool_calls":[{"id":call_id,"type":"function","function":{"name":"read_file","arguments":"{\"path\":\"docs.txt\"}"}}],"provenance":"native_agent_completion"},
                "client_tool_results_verified":false
            });
            let second = json!({
                "format_version":1,
                "task_id":task_id,
                "session_id":session_id,
                "generation":2,
                "request_messages":[{"role":"tool","content":"client reports source contents","tool_call_id":call_id,"provenance":"client_reported_tool_result"}],
                "completion":{"content":result,"tool_calls":[],"provenance":"native_agent_completion"},
                "client_tool_results_verified":false
            });
            let trace = |generation: u32, envelope: Value| {
                let bytes = serde_json::to_vec(&envelope).unwrap();
                json!({"generation":generation,"envelope_sha256":sha(&bytes),"envelope":envelope})
            };
            json!({
                "experience":{
                    "format_version":1,
                    "task_id":task_id,
                    "mode":"standard",
                    "objective":objective,
                    "result":result,
                    "checker":"compiled_criterion/v1",
                    "criterion":"reviewed_result/v1",
                    "result_sha256":sha(result.as_bytes()),
                    "evidence_sha256":"a".repeat(64),
                    "episode_record_sha256":"b".repeat(64),
                    "verification_event_sha256":"c".repeat(64),
                    "agent_traces":[trace(1, first),trace(2, second)]
                },
                "binding":{
                    "task_id":task_id,
                    "repository_id":format!("repository-{index}"),
                    "repository_url":format!("https://example.test/repository-{index}"),
                    "commit":"deadbeef",
                    "license":"MIT",
                    "source_sha256":"d".repeat(64),
                    "context_source_ids":["docs"]
                }
            })
        })
        .collect::<Vec<_>>();
    let export = json!({
        "format_version":1,
        "bindings_sha256":"e".repeat(64),
        "reviewer":"operator-fixture",
        "dataset_id":"fixture-v1",
        "experiences":experiences
    });
    let export_path = root.join("experiences.json");
    fs::write(&export_path, serde_json::to_vec(&export).unwrap()).unwrap();
    (prepared, export_path, sha(&report_bytes))
}

#[test]
fn converter_cli_accepts_unlabeled_traces_and_never_binds_compiled_proof_to_tampered_output() {
    let root = temp_dir();
    let (prepared, export, report_sha) = fixture(&root);
    let export_bytes = fs::read(&export).unwrap();
    let output = root.join("converted");
    let result = Command::new(env!("CARGO_BIN_EXE_developer_training"))
        .args([
            "prepare-verified",
            "--prepared-dir",
            prepared.to_str().unwrap(),
            "--prepared-report-sha256",
            &report_sha,
            "--experiences",
            export.to_str().unwrap(),
            "--experiences-sha256",
            &sha(&export_bytes),
            "--output-dir",
            output.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let episodes_path = output.join("episodes.json");
    let episodes: Value = serde_json::from_slice(&fs::read(&episodes_path).unwrap()).unwrap();
    assert_eq!(episodes["schema_version"], 3);
    let episode = &episodes["episodes"][0];
    assert_eq!(episode["steps"][0]["praxis_action"], Value::Null);
    assert_eq!(episode["steps"][0]["noesis_candidate_label"], Value::Null);
    assert_eq!(episode["steps"][0]["verification_succeeded"], Value::Null);
    assert_eq!(episode["steps"][1]["verification_succeeded"], true);
    assert_eq!(
        episode["steps"][1]["tool_results"][0]["provenance"],
        "client_reported_tool_result"
    );
    assert!(episode["verification_outcomes"]
        .as_array()
        .unwrap()
        .is_empty());

    // A trace final target which differs from the Store-verified result stays
    // in the episode but is not labeled verified. The exact Store result gets
    // a separate final target bound to the attestation.
    let mut mismatched_export: Value = serde_json::from_slice(&export_bytes).unwrap();
    let final_envelope =
        &mut mismatched_export["experiences"][0]["experience"]["agent_traces"][1]["envelope"];
    final_envelope["completion"]["content"] = "different captured final answer".into();
    let envelope_bytes = serde_json::to_vec(final_envelope).unwrap();
    mismatched_export["experiences"][0]["experience"]["agent_traces"][1]["envelope_sha256"] =
        sha(&envelope_bytes).into();
    let mismatched_export_path = root.join("mismatched-experiences.json");
    let mismatched_export_bytes = serde_json::to_vec(&mismatched_export).unwrap();
    fs::write(&mismatched_export_path, &mismatched_export_bytes).unwrap();
    let mismatch_output = root.join("mismatched-converted");
    let mismatch_conversion = Command::new(env!("CARGO_BIN_EXE_developer_episode_convert"))
        .args([
            "--prepared-dir",
            prepared.to_str().unwrap(),
            "--prepared-report-sha256",
            &report_sha,
            "--experiences",
            mismatched_export_path.to_str().unwrap(),
            "--experiences-sha256",
            &sha(&mismatched_export_bytes),
            "--output-dir",
            mismatch_output.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        mismatch_conversion.status.success(),
        "{}",
        String::from_utf8_lossy(&mismatch_conversion.stderr)
    );
    let mismatched_episodes_path = mismatch_output.join("episodes.json");
    let mut mismatched_episodes: Value =
        serde_json::from_slice(&fs::read(&mismatched_episodes_path).unwrap()).unwrap();
    let mismatched_episode = &mismatched_episodes["episodes"][0];
    assert_eq!(mismatched_episode["steps"].as_array().unwrap().len(), 3);
    assert_eq!(
        mismatched_episode["steps"][1]["target_text"],
        "different captured final answer"
    );
    assert_eq!(
        mismatched_episode["steps"][1]["verification_succeeded"],
        Value::Null
    );
    assert_eq!(
        mismatched_episode["steps"][2]["target_text"],
        "The verified result."
    );
    assert_eq!(
        mismatched_episode["steps"][2]["verification_succeeded"],
        true
    );

    // Alter the exact compiled-verified target while leaving its attestation
    // pins intact. The standard episode preparer must reject the dataset.
    mismatched_episodes["episodes"][0]["steps"][2]["target_text"] = "forged answer".into();
    mismatched_episodes["episodes"][0]["steps"][2]["verification_succeeded"] = Value::Null;
    let tampered = root.join("tampered.json");
    fs::write(&tampered, serde_json::to_vec(&mismatched_episodes).unwrap()).unwrap();
    let rejected = Command::new(env!("CARGO_BIN_EXE_developer_episode_prepare"))
        .args([
            "--input",
            tampered.to_str().unwrap(),
            "--output-dir",
            root.join("rejected-splits").to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!rejected.status.success());
    assert!(
        String::from_utf8_lossy(&rejected.stderr).contains("attestation"),
        "unexpected rejection reason: {}",
        String::from_utf8_lossy(&rejected.stderr)
    );
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn store_backed_episode_assembler_once_is_idle_without_starting_training() {
    let root = temp_dir();
    let home = root.join("home");
    fs::create_dir(&home).unwrap();
    let cfg = Config {
        home: home.clone(),
        backend: "demo".into(),
        ..Default::default()
    };
    cfg.prepare().unwrap();
    let store_handle = Store::open(&cfg.db()).unwrap();
    store::bootstrap(&store_handle).unwrap();
    let dimensions = JointDeveloperDimensions {
        encoder_width: 4,
        encoder_embedding_width: 2,
        encoder_hidden_width: 4,
        encoder_window: 16,
        praxis_hidden_width: 4,
        praxis_message_width: 1,
        praxis_actions: 2,
        noesis_candidate_width: 1,
        noesis_hidden_width: 4,
        noesis_message_width: 1,
        noesis_candidates: 2,
        decoder_conditioning_width: 4,
        decoder_hidden_width: 4,
        decoder_embedding_width: 2,
    };
    let template = TrainingJobSpec {
        format_version: 2,
        capability: "developer.agent".into(),
        role: "expert".into(),
        architecture_id: JOINT_DEVELOPER_ARCHITECTURE_ID.into(),
        architecture_revision: JOINT_DEVELOPER_ARCHITECTURE_REVISION.into(),
        trainer_id: JOINT_DEVELOPER_TRAINER_ID.into(),
        trainer_revision: JOINT_DEVELOPER_TRAINER_REVISION.into(),
        trainer_config: Some(TrainingJobConfig::JointDeveloperEpisodes {
            train_episodes: 1,
            validation_episodes: 1,
            test_episodes: 1,
            learning_rate_micros: 1_000,
            max_episode_context_bytes: 128,
            max_episode_target_bytes: 64,
            gradient_accumulation: 1,
            micro_batch_size: 1,
            dimensions: dimensions.clone(),
            execution: Default::default(),
            parent_candidates: Vec::new(),
            pretraining_parent: None,
        }),
        dataset_sha256: "d".repeat(64),
        train_split_sha256: "a".repeat(64),
        validation_split_sha256: "b".repeat(64),
        test_split_sha256: "c".repeat(64),
        source: "fixture".into(),
        license: "CC0".into(),
        seed: 7,
        max_epochs: 1,
        max_updates: 1,
        max_trainable_parameters: joint_developer_parameter_count(&dimensions).unwrap() as u32,
        max_wall_seconds: 30,
        max_cuda_vram_bytes: 0,
    };
    template.validate().unwrap();
    let template_path = root.join("reviewed-template.json");
    fs::write(&template_path, serde_json::to_vec(&template).unwrap()).unwrap();

    let output = Command::new(env!("CARGO_BIN_EXE_developer_episode_assemble"))
        .args([
            "--home",
            home.to_str().unwrap(),
            "--store-backed",
            "--once",
            "--training-job-template",
            template_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["status"], "idle");
    assert_eq!(report["local_dataset_files_written"], false);
    assert_eq!(report["permissions_granted"], false);
    assert_eq!(report["candidate_created"], false);
    assert_eq!(report["model_promoted"], false);
    assert!(store_handle.training_jobs(64).unwrap().is_empty());
    drop(store_handle);
    fs::remove_dir_all(root).unwrap();
}
