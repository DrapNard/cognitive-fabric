use cogfabric::{
    agent::{AgentRuntime, ChatBackend, Completion, Turn},
    config::Config,
    engine::Engine,
    store::{
        training_jobs::{
            TrainingJobConfig, TrainingJobSpec, TrainingResult, JOINT_DEVELOPER_ARCHITECTURE_ID,
            JOINT_DEVELOPER_ARCHITECTURE_REVISION, JOINT_DEVELOPER_TRAINER_ID,
            JOINT_DEVELOPER_TRAINER_REVISION,
        },
        Store,
    },
};
use cogfabric_jev_model::{
    cpu_device,
    joint_developer::{
        JointDeveloperArtifactManifest, JointDeveloperConfig, JointDeveloperDimensions,
        JointDeveloperModel, INPUT_SCHEMA_ID, JOINT_TRAINING_OBJECTIVE, OUTPUT_SCHEMA_ID,
    },
};
use cogfabric_server::{serve_until, Server};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    future::Future,
    os::unix::fs::DirBuilderExt,
    path::{Path, PathBuf},
    pin::Pin,
    sync::Arc,
    time::{SystemTime, UNIX_EPOCH},
};

const API_KEY: &str = "joint-developer-http-lifecycle-fixture-key-2026";

struct UnusedBackend;

impl ChatBackend for UnusedBackend {
    fn complete<'a>(
        &'a self,
        _request: &'a Turn,
        _max_tokens: usize,
    ) -> Pin<Box<dyn Future<Output = anyhow::Result<Completion>> + Send + 'a>> {
        Box::pin(async { anyhow::bail!("provider backend must not be used by lifecycle routes") })
    }
}

fn hash(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn tiny_dimensions() -> JointDeveloperDimensions {
    JointDeveloperDimensions {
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
    }
}

fn complete_candidate(
    store: &Store,
    home: &Path,
    seed: u64,
) -> cogfabric::store::native_candidates::NativeModelCandidate {
    use cogfabric::store::training_jobs::{
        TrainingJobState, JOINT_DEVELOPER_MAX_PARAMETERS, MAX_CHECKPOINT_BYTES,
    };

    let artifact_root = home.join("training-artifacts");
    if !artifact_root.exists() {
        std::fs::DirBuilder::new()
            .mode(0o700)
            .create(&artifact_root)
            .unwrap();
    }
    let runner_root = home.join("training-runners");
    let runner = store
        .register_training_runner(
            JOINT_DEVELOPER_TRAINER_ID,
            JOINT_DEVELOPER_TRAINER_REVISION,
            b"\x7fELF-joint-developer-server-lifecycle-runner",
            &runner_root,
        )
        .unwrap();
    let dimensions = tiny_dimensions();
    let config = JointDeveloperConfig::from(dimensions.clone());
    let device = cpu_device();
    device.seed(seed);
    let model = JointDeveloperModel::new(config, &device).unwrap();
    let parameter_count = model.parameter_count() as u32;
    assert!(usize::try_from(parameter_count).unwrap() <= JOINT_DEVELOPER_MAX_PARAMETERS);
    let train_sha = hash(format!("train-{seed}").as_bytes());
    let validation_sha = hash(format!("validation-{seed}").as_bytes());
    let test_sha = hash(format!("test-{seed}").as_bytes());
    let dataset_sha = hash(format!("dataset-{seed}").as_bytes());
    let spec = TrainingJobSpec {
        format_version: 2,
        capability: "developer.agent".into(),
        role: "expert".into(),
        architecture_id: JOINT_DEVELOPER_ARCHITECTURE_ID.into(),
        architecture_revision: JOINT_DEVELOPER_ARCHITECTURE_REVISION.into(),
        trainer_id: JOINT_DEVELOPER_TRAINER_ID.into(),
        trainer_revision: JOINT_DEVELOPER_TRAINER_REVISION.into(),
        trainer_config: Some(TrainingJobConfig::JointDeveloperEpisodes {
            parent_candidates: Vec::new(),
            train_episodes: 2,
            validation_episodes: 1,
            test_episodes: 1,
            learning_rate_micros: 1_000,
            max_episode_context_bytes: 4096,
            max_episode_target_bytes: 1024,
            gradient_accumulation: 1,
            micro_batch_size: 1,
            dimensions: dimensions.clone(),
            execution: Default::default(),
        }),
        dataset_sha256: dataset_sha.clone(),
        train_split_sha256: train_sha.clone(),
        validation_split_sha256: validation_sha.clone(),
        test_split_sha256: test_sha.clone(),
        source: "server lifecycle fixture".into(),
        license: "CC0-1.0".into(),
        seed,
        max_epochs: 1,
        max_updates: 1,
        max_trainable_parameters: parameter_count,
        max_wall_seconds: 30,
        max_cuda_vram_bytes: 0,
    };
    let job = store.create_training_job(spec).unwrap();
    let running = store
        .start_training_job_with_runner(&job.id, job.revision, &runner.sha256)
        .unwrap();

    let checkpoint = model.checkpoint_bytes().unwrap();
    assert!(checkpoint.len() <= MAX_CHECKPOINT_BYTES);
    let manifest = JointDeveloperArtifactManifest {
        format_version: 1,
        architecture_id: JOINT_DEVELOPER_ARCHITECTURE_ID.into(),
        architecture_revision: JOINT_DEVELOPER_ARCHITECTURE_REVISION.into(),
        model_id: format!("fixture.developer.{seed}"),
        training_stage: "joint".into(),
        training_objective: JOINT_TRAINING_OBJECTIVE.into(),
        training_steps: 1,
        trainer_id: JOINT_DEVELOPER_TRAINER_ID.into(),
        trainer_revision: JOINT_DEVELOPER_TRAINER_REVISION.into(),
        training_seed: seed,
        train_dataset_sha256: train_sha.clone(),
        validation_dataset_sha256: validation_sha.clone(),
        test_dataset_sha256: test_sha.clone(),
        input_schema_id: INPUT_SCHEMA_ID.into(),
        output_schema_id: OUTPUT_SCHEMA_ID.into(),
        dimensions,
        parameter_count: parameter_count as usize,
        checkpoint_sha256: hash(&checkpoint),
    };
    let manifest_bytes = serde_json::to_vec(&manifest).unwrap();
    let mut bundle = b"CGFJDM01".to_vec();
    bundle.extend_from_slice(&(manifest_bytes.len() as u32).to_be_bytes());
    bundle.extend_from_slice(&manifest_bytes);
    bundle.extend_from_slice(&(checkpoint.len() as u64).to_be_bytes());
    bundle.extend_from_slice(&checkpoint);

    let evaluation = serde_json::to_vec(&json!({
        "evaluator_id":"joint_developer.same_runner_held_out.v1",
        "evaluator_independent":false,
        "held_out_examples":1,
        "metric_name":"test_loss",
        "metric_value":0.5,
        "trainer_sha256":runner.sha256,
        "optimizer_updates":1,
        "dataset_identity":{
            "role":"expert",
            "seed":seed,
            "dataset_sha256":dataset_sha,
            "train_split_sha256":train_sha,
            "validation_split_sha256":validation_sha,
            "test_split_sha256":test_sha
        }
    }))
    .unwrap();
    store
        .finish_executed_training_job(
            &job.id,
            running.revision,
            TrainingResult {
                artifact_sha256: hash(&bundle),
                artifact_bytes: bundle.len() as u64,
                evaluation_sha256: hash(&evaluation),
                evaluation_bytes: evaluation.len() as u64,
                evaluator_id: "joint_developer.same_runner_held_out.v1".into(),
                held_out_examples: 1,
                metric_name: "test_loss".into(),
                metric_value: 0.5,
            },
            &bundle,
            &evaluation,
            &artifact_root,
        )
        .unwrap();
    assert_eq!(
        store.training_job(&job.id).unwrap().state,
        TrainingJobState::Completed
    );
    store
        .register_native_candidate(&job.id, &artifact_root)
        .unwrap()
}

fn unique_home() -> PathBuf {
    std::env::temp_dir().join(format!(
        "cgf-joint-dev-http-lifecycle-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ))
}

#[tokio::test]
async fn selected_joint_developer_candidate_reloads_and_unloads_through_http() {
    let home = unique_home();
    std::fs::DirBuilder::new()
        .mode(0o700)
        .create(&home)
        .unwrap();
    let cfg = Config {
        home: home.clone(),
        ..Config::default()
    };
    let store = Arc::new(Store::open(&cfg.db()).unwrap());
    let first = complete_candidate(&store, &home, 501);
    let first_selection = store
        .select_native_candidate(
            &first.id,
            "developer.agent",
            "expert",
            first.version,
            &first.artifact_sha256,
            0,
            true,
            &home.join("training-artifacts"),
        )
        .unwrap();
    let (_, first_bundle) = store
        .native_candidate_bundle(&first.id, &home.join("training-artifacts"))
        .unwrap();
    let engine = Engine::new(cfg.clone(), store.clone())
        .with_registered_joint_developer_candidate_selection(
            first,
            first_bundle,
            Some(first_selection),
            true,
        )
        .unwrap();
    let old_session = engine
        .create_joint_developer_session("developer.agent")
        .unwrap();

    let second = complete_candidate(&store, &home, 777);
    let second_selection = store
        .select_native_candidate(
            &second.id,
            "developer.agent",
            "expert",
            second.version,
            &second.artifact_sha256,
            1,
            true,
            &home.join("training-artifacts"),
        )
        .unwrap();
    let runtime = AgentRuntime::with_backend(cfg, store.clone(), Arc::new(UnusedBackend)).unwrap();
    let server = Server::new(runtime, engine.clone(), API_KEY)
        .unwrap()
        .with_joint_developer_reload(true, true)
        .unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let (stop, shutdown) = tokio::sync::oneshot::channel();
    let handle = tokio::spawn(serve_until(server, listener, async {
        let _ = shutdown.await;
    }));
    let client = reqwest::Client::new();

    let closed = client
        .post(format!(
            "{base}/v1/jev/developer-sessions/{}/close",
            old_session.id
        ))
        .bearer_auth(API_KEY)
        .send()
        .await
        .unwrap();
    assert_eq!(closed.status(), reqwest::StatusCode::OK);

    let (inference_started, wait_started) = std::sync::mpsc::channel();
    let (continue_inference, wait_continue) = std::sync::mpsc::channel();
    let wait_continue = Arc::new(std::sync::Mutex::new(wait_continue));
    let in_flight_engine = engine.clone();
    let inference = tokio::spawn(async move {
        let mut announced = false;
        in_flight_engine
            .infer_joint_developer_turn(
                "developer.agent",
                None,
                b"fixture source".to_vec(),
                "Continue the fixture".into(),
                Vec::new(),
                vec![0.0],
                2,
                tokio::sync::watch::channel(false).1,
                |_| Ok(vec![65]),
                move |_| {
                    if !announced {
                        inference_started.send(()).unwrap();
                        wait_continue.lock().unwrap().recv().unwrap();
                        announced = true;
                    }
                    Ok(())
                },
            )
            .await
    });
    tokio::task::spawn_blocking(move || {
        wait_started
            .recv_timeout(std::time::Duration::from_secs(5))
            .unwrap()
    })
    .await
    .unwrap();

    let blocked = client
        .post(format!("{base}/v1/jev/developer/reload"))
        .bearer_auth(API_KEY)
        .json(&json!({
            "schema_version":1,
            "expected_selection_revision":second_selection.revision
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(blocked.status(), reqwest::StatusCode::CONFLICT);
    continue_inference.send(()).unwrap();
    inference.await.unwrap().unwrap();

    let replaced_after_drain = client
        .post(format!("{base}/v1/jev/developer/reload"))
        .bearer_auth(API_KEY)
        .json(&json!({
            "schema_version":1,
            "expected_selection_revision":second_selection.revision
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(replaced_after_drain.status(), reqwest::StatusCode::OK);

    let old_session = engine
        .create_joint_developer_session("developer.agent")
        .unwrap();
    let blocked_by_session = client
        .post(format!("{base}/v1/jev/developer/reload"))
        .bearer_auth(API_KEY)
        .json(&json!({
            "schema_version":1,
            "expected_selection_revision":second_selection.revision
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(blocked_by_session.status(), reqwest::StatusCode::CONFLICT);
    let closed = client
        .post(format!(
            "{base}/v1/jev/developer-sessions/{}/close",
            old_session.id
        ))
        .bearer_auth(API_KEY)
        .send()
        .await
        .unwrap();
    assert_eq!(closed.status(), reqwest::StatusCode::OK);

    let replaced = client
        .post(format!("{base}/v1/jev/developer/reload"))
        .bearer_auth(API_KEY)
        .json(&json!({
            "schema_version":1,
            "expected_selection_revision":second_selection.revision
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(replaced.status(), reqwest::StatusCode::OK);
    let replaced: Value = replaced.json().await.unwrap();
    assert_eq!(replaced["status"], "loaded");
    assert_eq!(replaced["identity"]["native_candidate"][0], second.id);

    let unloaded = client
        .post(format!("{base}/v1/jev/developer/unload"))
        .bearer_auth(API_KEY)
        .json(&json!({
            "schema_version":1,
            "expected_selection_revision":second_selection.revision
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(unloaded.status(), reqwest::StatusCode::OK);
    assert_eq!(
        engine
            .joint_developer_runtime_identity("developer.agent")
            .is_err(),
        true
    );

    let reloaded = client
        .post(format!("{base}/v1/jev/developer/reload"))
        .bearer_auth(API_KEY)
        .json(&json!({
            "schema_version":1,
            "expected_selection_revision":second_selection.revision
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(reloaded.status(), reqwest::StatusCode::OK);
    let reloaded: Value = reloaded.json().await.unwrap();
    assert_eq!(
        reloaded["identity"]["artifact_sha256"],
        second.artifact_sha256
    );

    let recoverable = engine
        .create_joint_developer_session("developer.agent")
        .unwrap();
    let claimed = store
        .claim_joint_developer_session_step(
            &recoverable.id,
            recoverable.revision,
            &recoverable.identity,
        )
        .unwrap();
    store
        .interrupt_joint_developer_session(&recoverable.id, claimed.revision)
        .unwrap();
    let refused_recovery = client
        .post(format!(
            "{base}/v1/jev/developer-sessions/{}/recover",
            recoverable.id
        ))
        .bearer_auth(API_KEY)
        .json(&json!({
            "schema_version":1,
            "expected_revision":claimed.revision,
            "confirm_no_external_effects":false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(refused_recovery.status(), reqwest::StatusCode::FORBIDDEN);
    let recovered = client
        .post(format!(
            "{base}/v1/jev/developer-sessions/{}/recover",
            recoverable.id
        ))
        .bearer_auth(API_KEY)
        .json(&json!({
            "schema_version":1,
            "expected_revision":claimed.revision,
            "confirm_no_external_effects":true
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(recovered.status(), reqwest::StatusCode::OK);
    let recovered: Value = recovered.json().await.unwrap();
    assert_eq!(recovered["revision"], claimed.revision + 1);
    let closed = client
        .post(format!(
            "{base}/v1/jev/developer-sessions/{}/close",
            recoverable.id
        ))
        .bearer_auth(API_KEY)
        .send()
        .await
        .unwrap();
    assert_eq!(closed.status(), reqwest::StatusCode::OK);

    let _ = stop.send(());
    handle.await.unwrap().unwrap();
    std::fs::remove_dir_all(home).unwrap();
}
