use cogfabric::{
    engine::Engine,
    store::{
        training_jobs::{
            TrainingJobConfig, TrainingJobSpec, TrainingResult, NOESIS_PAIR_PARAMETER_COUNT,
            NOESIS_ROLE_ARCHITECTURE_ID, NOESIS_ROLE_TRAINER_ID, NOESIS_ROLE_TRAINER_REVISION,
        },
        Store,
    },
};
use cogfabric_jev_model::{
    checkpoint_bytes, cpu_device,
    modular_noesis::{
        encode_artifact_bundle, ModularNoesisManifest, ModularNoesisModel,
        ModularNoesisPairContract, NoesisMechanism,
    },
};
use serde_json::{json, Value};
use std::{
    net::TcpListener,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

const API_KEY: &str = "0123456789abcdef0123456789abcdef";

struct ChildGuard(Child);

impl Drop for ChildGuard {
    fn drop(&mut self) {
        if self.0.try_wait().ok().flatten().is_none() {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
}

fn unique_home() -> PathBuf {
    std::env::temp_dir().join(format!(
        "cgf-registered-pair-startup-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ))
}

fn prepare_selected_pair(
    home: &Path,
    run_tag: &str,
    expected_selection_revision: u32,
) -> (String, Value) {
    std::fs::create_dir_all(home).unwrap();
    let store = Store::open(&home.join("fabric.sqlite3")).unwrap();
    let artifact_root = home.join("training-artifacts");
    let runner_root = home.join("training-runners");
    let runner = store
        .register_training_runner(
            NOESIS_ROLE_TRAINER_ID,
            NOESIS_ROLE_TRAINER_REVISION,
            b"\x7fELF-pair-startup-fixture-runner-v2",
            &runner_root,
        )
        .unwrap();
    let pair_run_sha256 =
        cogfabric::store::sha256(format!("registered-pair-startup-run-{run_tag}").as_bytes());
    let teacher_model_sha256 =
        cogfabric::store::sha256(format!("registered-pair-startup-teacher-{run_tag}").as_bytes());
    let spec = TrainingJobSpec {
        format_version: 2,
        capability: "noesis.solver_critic_pair.maze4x4.v1".into(),
        role: "solver_critic_pair".into(),
        architecture_id: NOESIS_ROLE_ARCHITECTURE_ID.into(),
        architecture_revision: "2".into(),
        trainer_id: NOESIS_ROLE_TRAINER_ID.into(),
        trainer_revision: NOESIS_ROLE_TRAINER_REVISION.into(),
        trainer_config: Some(TrainingJobConfig::NoesisSolverCriticPair {
            train_instances: 8,
            validation_instances: 4,
            test_instances: 4,
            learning_rate_micros: 1_000,
            pair_run_sha256: pair_run_sha256.clone(),
            teacher_model_sha256: teacher_model_sha256.clone(),
        }),
        dataset_sha256: cogfabric::store::sha256(
            format!("registered-pair-dataset-{run_tag}").as_bytes(),
        ),
        train_split_sha256: cogfabric::store::sha256(
            format!("registered-pair-train-{run_tag}").as_bytes(),
        ),
        validation_split_sha256: cogfabric::store::sha256(
            format!("registered-pair-validation-{run_tag}").as_bytes(),
        ),
        test_split_sha256: cogfabric::store::sha256(
            format!("registered-pair-test-{run_tag}").as_bytes(),
        ),
        source: format!("integration fixture {run_tag}"),
        license: "CC0-1.0".into(),
        seed: 7,
        max_epochs: 1,
        max_updates: 24,
        max_trainable_parameters: NOESIS_PAIR_PARAMETER_COUNT,
        max_wall_seconds: 30,
        max_cuda_vram_bytes: 0,
    };
    let job = store.create_training_job(spec.clone()).unwrap();
    let running = store
        .start_training_job_with_runner(&job.id, job.revision, &runner.sha256)
        .unwrap();

    let device = cpu_device();
    let solver =
        ModularNoesisModel::new(NoesisMechanism::Solver, 6, 2, 24, 12, 5, &device).unwrap();
    let critic =
        ModularNoesisModel::new(NoesisMechanism::Critic, 6, 2, 24, 12, 5, &device).unwrap();
    let solver_checkpoint = checkpoint_bytes(&solver).unwrap();
    let critic_checkpoint = checkpoint_bytes(&critic).unwrap();
    let mut solver_manifest = ModularNoesisManifest::for_model(
        "registered-pair.solver.v1",
        NoesisMechanism::Solver,
        &solver,
        1,
        &solver_checkpoint,
    );
    solver_manifest.task_schema_id =
        Some(cogfabric_jev_model::modular_noesis::MODULAR_NOESIS_MAZE4X4_SOLVER_SCHEMA_ID.into());
    let critic_manifest = ModularNoesisManifest::for_model(
        "registered-pair.critic.v1",
        NoesisMechanism::Critic,
        &critic,
        1,
        &critic_checkpoint,
    );
    let pair_contract = ModularNoesisPairContract::solver_critic_bidirectional(
        &solver_manifest,
        &critic_manifest,
        &pair_run_sha256,
    )
    .unwrap();
    let contract_json = pair_contract.to_json_bytes().unwrap();
    let pair_artifact = serde_json::to_vec(&json!({
        "format_version": 1,
        "pair_run_sha256": pair_run_sha256,
        "solver_artifact_bundle": encode_artifact_bundle(
            &solver_manifest.to_json_bytes().unwrap(),
            &solver_checkpoint,
        ).unwrap(),
        "critic_artifact_bundle": encode_artifact_bundle(
            &critic_manifest.to_json_bytes().unwrap(),
            &critic_checkpoint,
        ).unwrap(),
        "pair_contract_json": contract_json,
        "pair_contract_sha256": pair_contract.contract_sha256().unwrap(),
    }))
    .unwrap();
    let evaluation = serde_json::to_vec(&json!({
        "evaluator_id":"noesis_roles.paired_test_ablation.v1",
        "held_out_examples":4,
        "metric_name":"learned_message_selected_success_rate",
        "metric_value":0.25,
        "experiment":"jev_modular_noesis_solver_critic_pair_v1",
        "selected_role":"solver_critic_pair",
        "pair_run_sha256":pair_run_sha256,
        "evaluator_independent":false,
        "trainer_sha256":runner.sha256,
        "optimizer_updates":24,
        "dataset_identity":{
            "role":"solver_critic_pair",
            "seed":7,
            "dataset_sha256":spec.dataset_sha256,
            "train_split_sha256":spec.train_split_sha256,
            "validation_split_sha256":spec.validation_split_sha256,
            "test_split_sha256":spec.test_split_sha256,
            "teacher_model_sha256":teacher_model_sha256
        },
        "pair_communication":[{
            "format_version":2,
            "direction":"solver_critic_bidirectional",
            "message_schema_id":cogfabric_jev_model::modular_noesis::MODULAR_NOESIS_BIDIRECTIONAL_PAIR_SCHEMA_ID,
            "message_width":12,
            "pair_training_run_sha256":pair_run_sha256,
            "train_candidate_pool_sha256":"a".repeat(64),
            "validation_candidate_pool_sha256":"b".repeat(64),
            "test_candidate_pool_sha256":"c".repeat(64),
            "test":[
                {"condition":"learned","cases":4,"selected_success_rate":0.25},
                {"condition":"zero","cases":4,"selected_success_rate":0.25},
                {"condition":"shuffled_next_case","cases":4,"selected_success_rate":0.25},
                {"condition":"feedback_learned","cases":4,"selected_success_rate":0.25},
                {"condition":"feedback_zero","cases":4,"selected_success_rate":0.25},
                {"condition":"feedback_shuffled_next_case","cases":4,"selected_success_rate":0.25}
            ]
        }]
    }))
    .unwrap();
    let result = TrainingResult {
        artifact_sha256: cogfabric::store::sha256(&pair_artifact),
        artifact_bytes: pair_artifact.len() as u64,
        evaluation_sha256: cogfabric::store::sha256(&evaluation),
        evaluation_bytes: evaluation.len() as u64,
        evaluator_id: "noesis_roles.paired_test_ablation.v1".into(),
        held_out_examples: 4,
        metric_name: "learned_message_selected_success_rate".into(),
        metric_value: 0.25,
    };
    store
        .finish_executed_training_job(
            &job.id,
            running.revision,
            result,
            &pair_artifact,
            &evaluation,
            &artifact_root,
        )
        .unwrap();
    let candidate = store
        .register_noesis_pair_candidate(&job.id, &artifact_root)
        .unwrap();
    store
        .select_noesis_pair_candidate(
            &candidate.id,
            candidate.version,
            &candidate.artifact_sha256,
            expected_selection_revision,
            true,
            &artifact_root,
        )
        .unwrap();
    (
        home.to_string_lossy().into_owned(),
        serde_json::from_slice(&contract_json).unwrap(),
    )
}

fn prepare_selected_maze_solver(
    home: &Path,
) -> cogfabric::store::native_candidates::NativeModelSelection {
    use cogfabric::store::training_jobs::{
        TrainingJobConfig, TrainingJobSpec, TrainingResult, NOESIS_ROLE_ARCHITECTURE_ID,
        NOESIS_ROLE_PARAMETER_COUNT, NOESIS_ROLE_TRAINER_ID, NOESIS_ROLE_TRAINER_REVISION,
    };
    use cogfabric_jev_model::modular_noesis::{
        ModularNoesisManifest, ModularNoesisModel, NoesisMechanism,
        MODULAR_NOESIS_MAZE4X4_SOLVER_SCHEMA_ID,
    };

    let store = Store::open(&home.join("fabric.sqlite3")).unwrap();
    let artifact_root = home.join("training-artifacts");
    let runner = store
        .register_training_runner(
            NOESIS_ROLE_TRAINER_ID,
            NOESIS_ROLE_TRAINER_REVISION,
            b"\x7fELF-pair-startup-fixture-runner-v2",
            &home.join("training-runners"),
        )
        .unwrap();
    let job_spec = TrainingJobSpec {
        format_version: 2,
        capability: "maze.solve".into(),
        role: "solver".into(),
        architecture_id: NOESIS_ROLE_ARCHITECTURE_ID.into(),
        architecture_revision: "2".into(),
        trainer_id: NOESIS_ROLE_TRAINER_ID.into(),
        trainer_revision: NOESIS_ROLE_TRAINER_REVISION.into(),
        trainer_config: Some(TrainingJobConfig::NoesisRoles {
            train_instances: 8,
            validation_instances: 4,
            test_instances: 4,
            learning_rate_micros: 1_000,
        }),
        dataset_sha256: cogfabric::store::sha256(b"registered-startup-solver-dataset"),
        train_split_sha256: cogfabric::store::sha256(b"registered-startup-solver-train"),
        validation_split_sha256: cogfabric::store::sha256(b"registered-startup-solver-validation"),
        test_split_sha256: cogfabric::store::sha256(b"registered-startup-solver-test"),
        source: "integration fixture".into(),
        license: "CC0-1.0".into(),
        seed: 881,
        max_epochs: 1,
        max_updates: 8,
        max_trainable_parameters: NOESIS_ROLE_PARAMETER_COUNT,
        max_wall_seconds: 30,
        max_cuda_vram_bytes: 0,
    };
    let job = store.create_training_job(job_spec).unwrap();
    let running = store
        .start_training_job_with_runner(&job.id, job.revision, &runner.sha256)
        .unwrap();
    let device = cpu_device();
    let model = ModularNoesisModel::new(NoesisMechanism::Solver, 6, 2, 24, 12, 5, &device).unwrap();
    let checkpoint = checkpoint_bytes(&model).unwrap();
    let mut manifest = ModularNoesisManifest::for_model(
        "registered-startup.maze-solver.v1",
        NoesisMechanism::Solver,
        &model,
        8,
        &checkpoint,
    );
    manifest.task_schema_id = Some(MODULAR_NOESIS_MAZE4X4_SOLVER_SCHEMA_ID.into());
    let artifact_bundle =
        encode_artifact_bundle(&manifest.to_json_bytes().unwrap(), &checkpoint).unwrap();
    let evaluation = serde_json::to_vec(&json!({
        "evaluator_id":"noesis_roles.same_runner_test_split.v1",
        "evaluator_independent":false,
        "held_out_examples":4,
        "metric_name":"solver_trajectory_success_rate",
        "metric_value":0.0,
        "trainer_sha256":runner.sha256,
        "optimizer_updates":8,
        "dataset_identity":{
            "role":"solver","seed":881,
            "dataset_sha256":job.spec.dataset_sha256,
            "train_split_sha256":job.spec.train_split_sha256,
            "validation_split_sha256":job.spec.validation_split_sha256,
            "test_split_sha256":job.spec.test_split_sha256
        }
    }))
    .unwrap();
    store
        .finish_executed_training_job(
            &job.id,
            running.revision,
            TrainingResult {
                artifact_sha256: cogfabric::store::sha256(&artifact_bundle),
                artifact_bytes: artifact_bundle.len() as u64,
                evaluation_sha256: cogfabric::store::sha256(&evaluation),
                evaluation_bytes: evaluation.len() as u64,
                evaluator_id: "noesis_roles.same_runner_test_split.v1".into(),
                held_out_examples: 4,
                metric_name: "solver_trajectory_success_rate".into(),
                metric_value: 0.0,
            },
            &artifact_bundle,
            &evaluation,
            &artifact_root,
        )
        .unwrap();
    let candidate = store
        .register_native_candidate(&job.id, &artifact_root)
        .unwrap();
    let expected_revision = store
        .native_candidate_selection_current("maze.solve", "solver")
        .unwrap()
        .map_or(0, |selection| selection.revision);
    store
        .select_native_candidate(
            &candidate.id,
            &candidate.capability,
            &candidate.role,
            candidate.version,
            &candidate.artifact_sha256,
            expected_revision,
            true,
            &artifact_root,
        )
        .unwrap()
}

async fn wait_until_ready(child: &mut ChildGuard, base: &str) -> bool {
    let client = reqwest::Client::new();
    for _ in 0..120 {
        if child.0.try_wait().unwrap().is_some() {
            return false;
        }
        if client
            .get(format!("{base}/v1/models"))
            .bearer_auth(API_KEY)
            .send()
            .await
            .is_ok_and(|response| response.status().is_success())
        {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    false
}

#[tokio::test]
async fn selected_pair_starts_server_and_executes_a_contract_bound_session() {
    let home = unique_home();
    let (home_string, contract) = prepare_selected_pair(&home, "initial", 0);
    let store = Store::open(&home.join("fabric.sqlite3")).unwrap();
    let selection = store
        .current_noesis_pair_candidate_selection()
        .unwrap()
        .unwrap();
    let pair_artifacts = store
        .noesis_pair_candidate_artifacts(
            &selection.candidate_id,
            selection.candidate_version,
            &selection.artifact_sha256,
            &home.join("training-artifacts"),
        )
        .unwrap();
    let engine = Engine::new(
        cogfabric::config::Config::default(),
        std::sync::Arc::new(store),
    )
    .with_registered_modular_noesis_pair_candidate(
        &pair_artifacts.candidate,
        pair_artifacts.artifact_bundle,
        true,
    )
    .unwrap();
    let pair_contract =
        ModularNoesisPairContract::from_json_bytes(&serde_json::to_vec(&contract).unwrap())
            .unwrap();
    let entity_ids = vec!["entity-a".into(), "entity-b".into()];
    let solver_state = engine
        .initialize_modular_noesis_state(NoesisMechanism::Solver, entity_ids.clone())
        .unwrap();
    let critic_state = engine
        .initialize_modular_noesis_state(NoesisMechanism::Critic, entity_ids)
        .unwrap();
    let solver_input = cogfabric_jev_model::modular_noesis::ModularNoesisInput::new(
        vec![
            0.1, 0.2, 0.3, 0.4, 0.5, 0.6, -0.1, -0.2, -0.3, -0.4, -0.5, -0.6,
        ],
        vec![0.0, 0.0, 0.0, 0.0],
    );
    let critic_input = cogfabric_jev_model::modular_noesis::ModularNoesisInput::new(
        vec![
            0.1, 0.2, 0.3, 0.4, 0.5, 0.6, -0.1, -0.2, -0.3, -0.4, -0.5, -0.6,
        ],
        vec![0.0, 1.0, 1.0, 0.0],
    )
    .with_candidate(cogfabric_jev_model::modular_noesis::TypedHypothesis {
        id: "candidate.registered.pair".into(),
        values: vec![
            cogfabric_jev_model::modular_noesis::StructuredValue::IntegerVector(vec![0, 1]),
        ],
        confidence: 0.5,
        origin: NoesisMechanism::Solver,
    });
    let direct = engine
        .infer_modular_noesis_solver_critic(
            &pair_contract,
            solver_input,
            critic_input,
            vec![1, 1, 1, 1],
            solver_state,
            critic_state,
            2,
            1.0,
            std::future::pending::<()>(),
        )
        .await
        .unwrap();
    assert!(!direct.verified);
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    drop(listener);
    let mut child = ChildGuard(
        Command::new(env!("CARGO_BIN_EXE_cogfabric-server"))
            .env("COGFABRIC_SERVER_API_KEY", API_KEY)
            .arg("--home")
            .arg(&home_string)
            .arg("--bind")
            .arg(address.to_string())
            .arg("--native-noesis-pair-current-selection")
            .arg("--allow-native-noesis-reload")
            .arg("--approve-native-noesis-candidates")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap(),
    );
    let base = format!("http://{address}");
    assert!(wait_until_ready(&mut child, &base).await);
    let client = reqwest::Client::new();
    let unauthenticated_reload = client
        .post(format!("{base}/v1/jev/noesis-pair/reload"))
        .json(&json!({"schema_version":1,"expected_selection_revision":1}))
        .send()
        .await
        .unwrap();
    assert_eq!(
        unauthenticated_reload.status(),
        reqwest::StatusCode::UNAUTHORIZED
    );
    let split_role_reload = client
        .post(format!("{base}/v1/jev/noesis/reload"))
        .bearer_auth(API_KEY)
        .json(&json!({
            "schema_version":1,
            "capability":"noesis.solver_critic_pair.maze4x4.v1",
            "mechanism":"solver",
            "expected_selection_revision":1
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(split_role_reload.status(), reqwest::StatusCode::CONFLICT);
    let created = client
        .post(format!("{base}/v1/jev/noesis-pair-sessions"))
        .bearer_auth(API_KEY)
        .json(&json!({
            "schema_version":1,
            "contract":contract,
            "entity_ids":["entity-a","entity-b"]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(created.status(), reqwest::StatusCode::CREATED);
    let created: Value = created.json().await.unwrap();
    let session_id = created["session"]["id"].as_str().unwrap();
    let step = client
        .post(format!(
            "{base}/v1/jev/noesis-pair-sessions/{session_id}/step"
        ))
        .bearer_auth(API_KEY)
        .json(&json!({
            "schema_version":1,
            "contract":contract,
            "solver_input":{
                "schema_version":2,
                "observation_features":[0.1,0.2,0.3,0.4,0.5,0.6,-0.1,-0.2,-0.3,-0.4,-0.5,-0.6],
                "candidate_features":[0.0,0.0,0.0,0.0],
                "candidate_hypothesis":null
            },
            "critic_input":{
                "schema_version":2,
                "observation_features":[0.1,0.2,0.3,0.4,0.5,0.6,-0.1,-0.2,-0.3,-0.4,-0.5,-0.6],
                "candidate_features":[0.0,1.0,1.0,0.0],
                "candidate_hypothesis":{
                    "id":"candidate.registered.pair",
                    "values":[{"type":"integer_vector","value":[0,1]}],
                    "confidence":0.5,
                    "origin":"solver"
                }
            },
            "attention_mask":[1,1,1,1],
            "max_steps":2,
            "halt_threshold":1.0
        }))
        .send()
        .await
        .unwrap();
    let status = step.status();
    let body = step.text().await.unwrap();
    assert_eq!(status, reqwest::StatusCode::OK, "{body}");
    let step: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(step["result"]["verified"], false);
    assert_eq!(step["result"]["status"], "unverified");
    assert_eq!(step["result"]["schema_version"], 2);
    assert!(step["result"]["solver_feedback"].is_object());
    assert_eq!(step["session"]["steps"], 1);
    assert!(
        step["session"]["solver_state"]["cycle"].as_u64().unwrap()
            > step["session"]["critic_state"]["cycle"].as_u64().unwrap()
    );
    assert_eq!(
        step["session"]["cycle"],
        step["session"]["critic_state"]["cycle"]
    );
    let (_, replacement_contract) = prepare_selected_pair(&home, "replacement", 1);
    let replacement_selection = Store::open(&home.join("fabric.sqlite3"))
        .unwrap()
        .current_noesis_pair_candidate_selection()
        .unwrap()
        .unwrap();
    assert_eq!(replacement_selection.revision, 2);
    let reload = client
        .post(format!("{base}/v1/jev/noesis-pair/reload"))
        .bearer_auth(API_KEY)
        .json(&json!({"schema_version":1,"expected_selection_revision":2}))
        .send()
        .await
        .unwrap();
    assert_eq!(reload.status(), reqwest::StatusCode::CONFLICT);
    let closed = client
        .post(format!(
            "{base}/v1/jev/noesis-pair-sessions/{session_id}/close"
        ))
        .bearer_auth(API_KEY)
        .send()
        .await
        .unwrap();
    assert_eq!(closed.status(), reqwest::StatusCode::OK);

    let stale_reload = client
        .post(format!("{base}/v1/jev/noesis-pair/reload"))
        .bearer_auth(API_KEY)
        .json(&json!({"schema_version":1,"expected_selection_revision":1}))
        .send()
        .await
        .unwrap();
    assert_eq!(stale_reload.status(), reqwest::StatusCode::CONFLICT);
    let reloaded = client
        .post(format!("{base}/v1/jev/noesis-pair/reload"))
        .bearer_auth(API_KEY)
        .json(&json!({"schema_version":1,"expected_selection_revision":2}))
        .send()
        .await
        .unwrap();
    let reload_status = reloaded.status();
    let reload_body = reloaded.text().await.unwrap();
    assert_eq!(reload_status, reqwest::StatusCode::OK, "{reload_body}");
    let reload_value: Value = serde_json::from_str(&reload_body).unwrap();
    assert_eq!(reload_value["status"], "loaded");
    assert_eq!(
        reload_value["identity"]["candidate_id"],
        replacement_selection.candidate_id
    );
    assert_eq!(
        reload_value["identity"]["native_selection"]["id"],
        replacement_selection.id
    );
    assert_eq!(
        reload_value["identity"]["native_selection"]["revision"],
        replacement_selection.revision
    );
    assert_eq!(
        reload_value["identity"]["native_selection"]["action"],
        replacement_selection.action
    );
    let replacement_contract_sha256 = ModularNoesisPairContract::from_json_bytes(
        &serde_json::to_vec(&replacement_contract).unwrap(),
    )
    .unwrap()
    .contract_sha256()
    .unwrap();
    assert_eq!(
        reload_value["identity"]["pair_contract_sha256"],
        replacement_contract_sha256
    );

    let task = client
        .post(format!("{base}/v1/tasks/maze4x4/solve"))
        .bearer_auth(API_KEY)
        .json(&json!({"schema_version":1,"walls":[],"start":0,"goal":1,"mode":"research"}))
        .send()
        .await
        .unwrap();
    let task_status = task.status();
    let task_body = task.text().await.unwrap();
    assert_eq!(task_status, reqwest::StatusCode::OK, "{task_body}");
    let task: Value = serde_json::from_str(&task_body).unwrap();
    assert!(matches!(
        task["status"].as_str(),
        Some("completed" | "rejected")
    ));
    assert!(task["calls"].as_u64().unwrap() <= 8);
    assert!(task["cycles"].as_u64().unwrap() <= 4);
    assert_eq!(task["verified"], task["status"] == "completed");
    let task_id = task["task_id"].as_str().unwrap();
    let store = Store::open(&home.join("fabric.sqlite3")).unwrap();
    let trace = store.task(task_id).unwrap();
    let events = trace["events"].as_array().unwrap();
    let pin = events
        .iter()
        .find(|event| event["kind"] == "native_pair_task_pin")
        .expect("ordinary task uses the selected registered pair");
    assert_eq!(pin["payload"]["capability"], "maze.solve.pair");
    assert_eq!(
        pin["payload"]["pair_contract_sha256"],
        replacement_contract_sha256
    );
    assert_eq!(
        pin["payload"]["native_candidate_id"],
        replacement_selection.candidate_id
    );
    assert_eq!(
        pin["payload"]["native_candidate_version"],
        replacement_selection.candidate_version
    );
    assert_eq!(
        pin["payload"]["native_selection_id"],
        replacement_selection.id
    );
    assert_eq!(
        pin["payload"]["native_selection_revision"],
        replacement_selection.revision
    );
    assert_eq!(
        pin["payload"]["native_selection_action"],
        replacement_selection.action
    );
    assert!(events.iter().any(|event| {
        event["kind"] == "native_task_capability_grant"
            && event["payload"]["grants"]
                .as_array()
                .unwrap()
                .iter()
                .any(|grant| grant["capability"] == "maze.solve.pair")
    }));
    let proposal = events
        .iter()
        .find(|event| event["kind"] == "native_pair_proposal")
        .expect("the selected Solver and Critic execute as one maze task");
    assert_eq!(
        proposal["payload"]["candidate_task_ids"]
            .as_array()
            .unwrap()
            .len(),
        3
    );
    assert!(events.iter().any(|event| {
        event["kind"] == "native_pair_feedback"
            && event["payload"]["direction"] == "solver_to_critic_to_solver"
    }));
    assert!(events.iter().any(|event| {
        event["kind"] == "verification" && event["payload"]["checker"] == "maze4x4/v1"
    }));

    drop(child);
    let _ = std::fs::remove_dir_all(home);
}

#[tokio::test]
#[ignore = "requires CGF_REAL_PRAXIS_SMOKE_HOME with an operator-selected trained dispatcher candidate"]
async fn selected_trained_praxis_dispatcher_starts_server_and_routes_ordinary_maze_task() {
    let home = PathBuf::from(
        std::env::var("CGF_REAL_PRAXIS_SMOKE_HOME")
            .expect("set CGF_REAL_PRAXIS_SMOKE_HOME to a persistent Praxis candidate home"),
    );
    let store = Store::open(&home.join("fabric.sqlite3")).unwrap();
    let praxis_selection = store
        .native_candidate_selection_current("maze.executor.dispatch.v1", "praxis")
        .unwrap()
        .expect("the real Praxis dispatcher must be explicitly selected");
    let (praxis_candidate, _) = store
        .native_candidate_bundle(
            &praxis_selection.candidate_id,
            &home.join("training-artifacts"),
        )
        .unwrap();
    assert_eq!(praxis_candidate.capability, "maze.executor.dispatch.v1");
    assert_eq!(praxis_candidate.role, "praxis");
    assert_eq!(praxis_candidate.version, praxis_selection.candidate_version);
    assert_eq!(
        praxis_candidate.artifact_sha256,
        praxis_selection.artifact_sha256
    );
    assert_eq!(praxis_candidate.state, "inactive");

    let solver_selection = prepare_selected_maze_solver(&home);

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    drop(listener);
    let mut child = ChildGuard(
        Command::new(env!("CARGO_BIN_EXE_cogfabric-server"))
            .env("COGFABRIC_SERVER_API_KEY", API_KEY)
            .arg("--home")
            .arg(&home)
            .arg("--bind")
            .arg(address.to_string())
            .arg("--native-noesis-current-selection")
            .arg("maze.solve@solver")
            .arg("--approve-native-noesis-candidates")
            .arg("--native-praxis-current-selection")
            .arg("maze.executor.dispatch.v1@praxis")
            .arg("--approve-native-praxis-candidates")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap(),
    );
    let base = format!("http://{address}");
    assert!(wait_until_ready(&mut child, &base).await);

    let response = reqwest::Client::new()
        .post(format!("{base}/v1/tasks/maze4x4/solve"))
        .bearer_auth(API_KEY)
        .json(&json!({"schema_version":1,"walls":[],"start":0,"goal":1,"mode":"research"}))
        .send()
        .await
        .unwrap();
    let status = response.status();
    let body = response.text().await.unwrap();
    assert_eq!(status, reqwest::StatusCode::OK, "{body}");
    let outcome: Value = serde_json::from_str(&body).unwrap();
    assert!(matches!(
        outcome["status"].as_str(),
        Some("completed" | "rejected")
    ));
    assert_eq!(outcome["verified"], outcome["status"] == "completed");
    assert!(outcome["calls"].as_u64().unwrap() <= 8);
    assert!(outcome["cycles"].as_u64().unwrap() <= 4);

    let task_id = outcome["task_id"].as_str().unwrap();
    let store = Store::open(&home.join("fabric.sqlite3")).unwrap();
    let trace = store.task(task_id).unwrap();
    let events = trace["events"].as_array().unwrap();
    let route = events
        .iter()
        .find(|event| event["kind"] == "praxis_maze_route_selected")
        .expect("ordinary task must include the trained Praxis dispatch trace");
    assert_eq!(
        route["payload"]["candidate_id"],
        praxis_selection.candidate_id
    );
    assert_eq!(
        route["payload"]["candidate_version"],
        praxis_selection.candidate_version
    );
    assert_eq!(
        route["payload"]["artifact_sha256"],
        praxis_selection.artifact_sha256
    );
    assert_eq!(route["payload"]["selection_id"], praxis_selection.id);
    assert_eq!(
        route["payload"]["selection_revision"],
        praxis_selection.revision
    );
    assert_eq!(
        route["payload"]["selection_action"],
        praxis_selection.action
    );
    assert_eq!(route["payload"]["action"], "native_solver");
    assert_eq!(route["payload"]["selected_route"]["kind"], "solver");
    assert_eq!(
        route["payload"]["selected_route"]["selection_id"],
        solver_selection.id
    );
    assert_eq!(
        route["payload"]["selected_route"]["selection_revision"],
        solver_selection.revision
    );

    let solver_pin = events
        .iter()
        .find(|event| event["kind"] == "native_solver_task_pin")
        .expect("Praxis-selected Solver must be pinned before Noesis execution");
    assert_eq!(
        solver_pin["payload"]["native_candidate_id"],
        solver_selection.candidate_id
    );
    assert_eq!(
        solver_pin["payload"]["native_candidate_version"],
        solver_selection.candidate_version
    );
    assert_eq!(
        solver_pin["payload"]["native_selection_id"],
        solver_selection.id
    );
    assert_eq!(
        solver_pin["payload"]["native_selection_revision"],
        solver_selection.revision
    );
    assert!(events.iter().any(|event| {
        event["kind"] == "verification" && event["payload"]["checker"] == "maze4x4/v1"
    }));

    drop(child);
}
