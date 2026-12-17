use cogfabric::{
    agent::{AgentRuntime, ChatBackend, Completion, Turn},
    config::Config,
    engine::Engine,
    store::{
        native_candidates::NativeModelCandidate,
        training_jobs::{
            TrainingJobConfig, TrainingJobSpec, TrainingResult,
            PRAXIS_GRAPH_DISPATCH_PARAMETER_COUNT, PRAXIS_GRAPH_DISPATCH_TRAINER_ID,
            PRAXIS_GRAPH_DISPATCH_TRAINER_REVISION, PRAXIS_ORCHESTRATION_ARCHITECTURE_ID,
        },
        Store,
    },
};
use cogfabric_jev_model::{
    checkpoint_bytes, cpu_device,
    graph_path_schema::GRAPH_PATH_CANDIDATE_WIDTH,
    modular_noesis::{
        encode_artifact_bundle as encode_noesis_bundle, ModularNoesisManifest, ModularNoesisModel,
        NoesisMechanism,
    },
    praxis_graph_dispatch_schema::{
        ACTION_COUNT as GRAPH_DISPATCH_ACTION_COUNT,
        OBSERVATION_WIDTH as GRAPH_DISPATCH_OBSERVATION_WIDTH,
    },
    ArtifactManifest, PraxisModel,
};
use cogfabric_server::{serve_until, Server};
use serde_json::{json, Value};
use std::{future::Future, pin::Pin};
use std::{path::Path, sync::Arc};

const CAPABILITY: &str = "path.executor.dispatch.v1";
const TASK: &str = r#"path:{"nodes":["a","b"],"edges":[["a","b"]],"start":"a","goal":"b"}"#;

struct UnusedBackend;

impl ChatBackend for UnusedBackend {
    fn complete<'a>(
        &'a self,
        _request: &'a Turn,
        _tokens: usize,
    ) -> Pin<Box<dyn Future<Output = anyhow::Result<Completion>> + Send + 'a>> {
        Box::pin(async { anyhow::bail!("chat backend is not part of this test") })
    }
}

fn fixture_dispatch_candidate(
    store: &Store,
    home: &Path,
    seed: u64,
) -> (NativeModelCandidate, Vec<u8>) {
    let runner = store
        .register_training_runner(
            PRAXIS_GRAPH_DISPATCH_TRAINER_ID,
            PRAXIS_GRAPH_DISPATCH_TRAINER_REVISION,
            b"\x7fELF-graph-praxis-lifecycle-fixture-runner",
            &home.join("training-runners"),
        )
        .unwrap();
    let hash = |label: &str| {
        cogfabric::store::sha256(format!("graph-praxis-lifecycle-{seed}-{label}").as_bytes())
    };
    let spec = TrainingJobSpec {
        format_version: 2,
        capability: CAPABILITY.into(),
        role: "praxis".into(),
        architecture_id: PRAXIS_ORCHESTRATION_ARCHITECTURE_ID.into(),
        architecture_revision: "2".into(),
        trainer_id: PRAXIS_GRAPH_DISPATCH_TRAINER_ID.into(),
        trainer_revision: PRAXIS_GRAPH_DISPATCH_TRAINER_REVISION.into(),
        trainer_config: Some(TrainingJobConfig::PraxisGraphDispatch {
            train_examples: 8,
            validation_examples: 4,
            test_examples: 4,
            learning_rate_micros: 1_000,
        }),
        dataset_sha256: hash("dataset"),
        train_split_sha256: hash("train"),
        validation_split_sha256: hash("validation"),
        test_split_sha256: hash("test"),
        source: "fixture artifact for graph dispatcher lifecycle".into(),
        license: "CC0-1.0".into(),
        seed,
        max_epochs: 1,
        max_updates: 8,
        max_trainable_parameters: PRAXIS_GRAPH_DISPATCH_PARAMETER_COUNT,
        max_wall_seconds: 30,
        max_cuda_vram_bytes: 0,
    };
    let job = store.create_training_job(spec.clone()).unwrap();
    let running = store
        .start_training_job_with_runner(&job.id, job.revision, &runner.sha256)
        .unwrap();

    let device = cpu_device();
    device.seed(seed);
    let model = PraxisModel::new(
        GRAPH_DISPATCH_OBSERVATION_WIDTH,
        32,
        8,
        GRAPH_DISPATCH_ACTION_COUNT,
        &device,
    )
    .unwrap();
    let checkpoint = checkpoint_bytes(&model).unwrap();
    let manifest = ArtifactManifest::for_praxis_graph_path_executor_dispatch(
        format!("praxis.graph-dispatch.lifecycle.{seed}"),
        &model,
        8,
        &checkpoint,
    )
    .unwrap();
    let artifact = cogfabric_jev_model::encode_jev_artifact_bundle(
        &manifest.to_json_bytes().unwrap(),
        &checkpoint,
    )
    .unwrap();
    let evaluation = serde_json::to_vec(&json!({
        "evaluator_id":"praxis_graph_path_dispatch.same_runner_test_split.v2",
        "held_out_examples":4,
        "metric_name":"test_dispatch_accuracy",
        "metric_value":0.25,
        "validation_dispatch_accuracy":0.25,
        "train_action_counts":{"native_solver":3,"solver_critic_pair":3,"reject":2},
        "validation_action_metrics":[
            {"action":"native_solver","support":2,"correct":1,"accuracy":0.5},
            {"action":"solver_critic_pair","support":1,"correct":0,"accuracy":0.0},
            {"action":"reject","support":1,"correct":0,"accuracy":0.0}
        ],
        "test_action_metrics":[
            {"action":"native_solver","support":2,"correct":1,"accuracy":0.5},
            {"action":"solver_critic_pair","support":1,"correct":0,"accuracy":0.0},
            {"action":"reject","support":1,"correct":0,"accuracy":0.0}
        ],
        "evaluator_independent":false,
        "trainer_sha256":runner.sha256,
        "optimizer_updates":8,
        "dataset_identity":{
            "role":"praxis",
            "seed":seed,
            "dataset_sha256":spec.dataset_sha256,
            "train_split_sha256":spec.train_split_sha256,
            "validation_split_sha256":spec.validation_split_sha256,
            "test_split_sha256":spec.test_split_sha256
        }
    }))
    .unwrap();
    let result = TrainingResult {
        artifact_sha256: cogfabric::store::sha256(&artifact),
        artifact_bytes: artifact.len() as u64,
        evaluation_sha256: cogfabric::store::sha256(&evaluation),
        evaluation_bytes: evaluation.len() as u64,
        evaluator_id: "praxis_graph_path_dispatch.same_runner_test_split.v2".into(),
        held_out_examples: 4,
        metric_name: "test_dispatch_accuracy".into(),
        metric_value: 0.25,
    };
    store
        .finish_executed_training_job(
            &job.id,
            running.revision,
            result,
            &artifact,
            &evaluation,
            &home.join("training-artifacts"),
        )
        .unwrap();
    let candidate = store
        .register_native_candidate(&job.id, &home.join("training-artifacts"))
        .unwrap();
    (candidate, artifact)
}

fn fixture_graph_solver() -> (NativeModelCandidate, Vec<u8>) {
    let device = cpu_device();
    let model = ModularNoesisModel::new(
        NoesisMechanism::Solver,
        cogfabric_jev_model::graph_path_schema::GRAPH_PATH_OBSERVATION_WIDTH,
        GRAPH_PATH_CANDIDATE_WIDTH,
        cogfabric_jev_model::graph_path_schema::GRAPH_PATH_HIDDEN_WIDTH,
        cogfabric_jev_model::graph_path_schema::GRAPH_PATH_MESSAGE_WIDTH,
        cogfabric_jev_model::graph_path_schema::GRAPH_PATH_OUTPUT_WIDTH,
        &device,
    )
    .unwrap();
    let checkpoint = checkpoint_bytes(&model).unwrap();
    let mut manifest = ModularNoesisManifest::for_model(
        "noesis.graph-solver.dispatch-lifecycle-fixture",
        NoesisMechanism::Solver,
        &model,
        1,
        &checkpoint,
    );
    manifest.task_schema_id =
        Some(cogfabric_jev_model::graph_path_schema::GRAPH_PATH_SCHEMA_ID.into());
    let bundle = encode_noesis_bundle(&manifest.to_json_bytes().unwrap(), &checkpoint).unwrap();
    let candidate = NativeModelCandidate {
        id: "00000000-0000-4000-8000-000000000001".into(),
        capability: "path.solve".into(),
        role: "solver".into(),
        version: 1,
        job_id: "00000000-0000-4000-8000-000000000002".into(),
        spec_sha256: "1".repeat(64),
        trainer_sha256: "2".repeat(64),
        architecture_id: manifest.architecture_id,
        architecture_revision: "2".into(),
        artifact_sha256: cogfabric::store::sha256(&bundle),
        artifact_bytes: bundle.len() as u64,
        evaluation_sha256: "3".repeat(64),
        state: "inactive".into(),
        created: 1.0,
    };
    (candidate, bundle)
}

fn trace_route(store: &Store, task_id: &str) -> Value {
    store.task(task_id).unwrap()["events"]
        .as_array()
        .unwrap()
        .iter()
        .find(|event| event["kind"] == "praxis_graph_route_selected")
        .cloned()
        .expect("a feasible route records the Praxis selection")
}

#[tokio::test]
async fn selected_graph_dispatcher_reload_and_rollback_keep_exact_task_pins() {
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let home = std::env::temp_dir().join(format!(
        "cgf-graph-praxis-lifecycle-{}-{nonce}",
        std::process::id()
    ));
    std::fs::create_dir(&home).unwrap();
    let store = Arc::new(Store::open(&home.join("fabric.sqlite3")).unwrap());
    let artifact_root = home.join("training-artifacts");

    let (first_candidate, first_bundle) = fixture_dispatch_candidate(&store, &home, 31);
    let first_selection = store
        .select_native_candidate(
            &first_candidate.id,
            CAPABILITY,
            "praxis",
            first_candidate.version,
            &first_candidate.artifact_sha256,
            0,
            true,
            &artifact_root,
        )
        .unwrap();
    let (solver_candidate, solver_bundle) = fixture_graph_solver();
    let engine = Engine::new(Config::default(), store.clone())
        .with_registered_praxis_candidate_selection(
            first_candidate.clone(),
            first_bundle,
            Some(first_selection.clone()),
            true,
        )
        .unwrap()
        .with_registered_modular_noesis_candidates(
            [(
                NoesisMechanism::Solver,
                (solver_candidate.clone(), solver_bundle),
            )]
            .into(),
            true,
        )
        .unwrap();

    let first_task = engine.run(TASK, "research").await.unwrap();
    let first_route = trace_route(&store, &first_task.task_id);
    assert_eq!(first_route["payload"]["candidate_id"], first_candidate.id);
    assert_eq!(first_route["payload"]["selection_id"], first_selection.id);
    assert_eq!(first_route["payload"]["selection_revision"], 1);
    assert_eq!(first_route["payload"]["selection_action"], "select");
    assert_eq!(
        first_route["payload"]["selected_route"]["candidate"][0],
        solver_candidate.id
    );

    let (replacement_candidate, _) = fixture_dispatch_candidate(&store, &home, 47);
    let replacement_selection = store
        .select_native_candidate(
            &replacement_candidate.id,
            CAPABILITY,
            "praxis",
            replacement_candidate.version,
            &replacement_candidate.artifact_sha256,
            first_selection.revision,
            true,
            &artifact_root,
        )
        .unwrap();
    let replacement = engine
        .reload_current_native_praxis_candidate(
            CAPABILITY,
            replacement_selection.revision,
            &artifact_root,
            true,
        )
        .unwrap();
    assert_eq!(
        replacement.native_candidate,
        Some((
            replacement_candidate.id.clone(),
            replacement_candidate.version
        ))
    );
    let replacement_task = engine.run(TASK, "research").await.unwrap();
    let replacement_route = trace_route(&store, &replacement_task.task_id);
    assert_eq!(
        replacement_route["payload"]["candidate_id"],
        replacement_candidate.id
    );
    assert_eq!(
        replacement_route["payload"]["selection_id"],
        replacement_selection.id
    );
    assert_eq!(replacement_route["payload"]["selection_revision"], 2);

    let rollback = store
        .rollback_native_candidate_selection(
            CAPABILITY,
            "praxis",
            &first_selection.id,
            replacement_selection.revision,
            true,
            &artifact_root,
        )
        .unwrap();
    assert_eq!(rollback.action, "rollback");
    engine
        .reload_current_native_praxis_candidate(CAPABILITY, rollback.revision, &artifact_root, true)
        .unwrap();
    let rollback_task = engine.run(TASK, "research").await.unwrap();
    let rollback_route = trace_route(&store, &rollback_task.task_id);
    assert_eq!(
        rollback_route["payload"]["candidate_id"],
        first_candidate.id
    );
    assert_eq!(rollback_route["payload"]["selection_id"], rollback.id);
    assert_eq!(rollback_route["payload"]["selection_revision"], 3);
    assert_eq!(rollback_route["payload"]["selection_action"], "rollback");
    assert!(store.task(&rollback_task.task_id).unwrap()["events"]
        .as_array()
        .unwrap()
        .iter()
        .any(|event| event["kind"] == "verification"));

    std::fs::remove_dir_all(home).unwrap();
}

#[tokio::test]
async fn selected_praxis_candidate_reloads_through_authenticated_http_route() {
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let home = std::env::temp_dir().join(format!(
        "cgf-graph-praxis-http-reload-{}-{nonce}",
        std::process::id()
    ));
    std::fs::create_dir(&home).unwrap();
    let cfg = Config {
        home: home.clone(),
        ..Config::default()
    };
    let store = Arc::new(Store::open(&cfg.db()).unwrap());
    let (first, first_bundle) = fixture_dispatch_candidate(&store, &home, 61);
    let first_selection = store
        .select_native_candidate(
            &first.id,
            CAPABILITY,
            "praxis",
            first.version,
            &first.artifact_sha256,
            0,
            true,
            &home.join("training-artifacts"),
        )
        .unwrap();
    let engine = Engine::new(cfg.clone(), store.clone())
        .with_registered_praxis_candidate_selection(
            first.clone(),
            first_bundle,
            Some(first_selection.clone()),
            true,
        )
        .unwrap();
    let runtime = AgentRuntime::with_backend(cfg, store.clone(), Arc::new(UnusedBackend)).unwrap();
    let server = Server::new(runtime, engine, "praxis-reload-http-fixture-key-123456")
        .unwrap()
        .with_native_praxis_reload(true, true)
        .unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let (stop, shutdown) = tokio::sync::oneshot::channel();
    let handle = tokio::spawn(serve_until(server, listener, async {
        let _ = shutdown.await;
    }));

    let client = reqwest::Client::new();
    let session = client
        .post(format!("{base}/v1/jev/praxis-sessions"))
        .bearer_auth("praxis-reload-http-fixture-key-123456")
        .send()
        .await
        .unwrap();
    assert_eq!(session.status(), reqwest::StatusCode::CREATED);
    let session: Value = session.json().await.unwrap();
    let session_id = session["session"]["id"].as_str().unwrap();

    let (replacement, _) = fixture_dispatch_candidate(&store, &home, 73);
    let selection = store
        .select_native_candidate(
            &replacement.id,
            CAPABILITY,
            "praxis",
            replacement.version,
            &replacement.artifact_sha256,
            1,
            true,
            &home.join("training-artifacts"),
        )
        .unwrap();

    let unauthorized = client
        .post(format!("{base}/v1/jev/praxis/reload"))
        .json(&json!({
            "schema_version":1,
            "capability":CAPABILITY,
            "expected_selection_revision":selection.revision
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(unauthorized.status(), reqwest::StatusCode::UNAUTHORIZED);

    let active_session_denial = client
        .post(format!("{base}/v1/jev/praxis/reload"))
        .bearer_auth("praxis-reload-http-fixture-key-123456")
        .json(&json!({
            "schema_version":1,
            "capability":CAPABILITY,
            "expected_selection_revision":selection.revision
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        active_session_denial.status(),
        reqwest::StatusCode::CONFLICT
    );

    let closed = client
        .post(format!("{base}/v1/jev/praxis-sessions/{session_id}/close"))
        .bearer_auth("praxis-reload-http-fixture-key-123456")
        .send()
        .await
        .unwrap();
    assert_eq!(closed.status(), reqwest::StatusCode::OK);

    let stale = client
        .post(format!("{base}/v1/jev/praxis/reload"))
        .bearer_auth("praxis-reload-http-fixture-key-123456")
        .json(&json!({
            "schema_version":1,
            "capability":CAPABILITY,
            "expected_selection_revision":1
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(stale.status(), reqwest::StatusCode::CONFLICT);

    let reload = client
        .post(format!("{base}/v1/jev/praxis/reload"))
        .bearer_auth("praxis-reload-http-fixture-key-123456")
        .json(&json!({
            "schema_version":1,
            "capability":CAPABILITY,
            "expected_selection_revision":selection.revision
        }))
        .send()
        .await
        .unwrap();
    let status = reload.status();
    let body: Value = reload.json().await.unwrap();
    assert_eq!(status, reqwest::StatusCode::OK, "{body}");
    assert_eq!(body["status"], "loaded");
    assert_eq!(body["identity"]["native_candidate"][0], replacement.id);
    assert_eq!(
        body["identity"]["native_selection"]["revision"],
        selection.revision
    );

    let inference = client
        .post(format!("{base}/v1/jev/praxis-step"))
        .bearer_auth("praxis-reload-http-fixture-key-123456")
        .json(&json!({
            "schema_version":1,
            "features":vec![0.1; GRAPH_DISPATCH_OBSERVATION_WIDTH]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(inference.status(), reqwest::StatusCode::OK);
    let inference: Value = inference.json().await.unwrap();
    assert_eq!(inference["result"]["native_candidate"][0], replacement.id);

    let rollback = store
        .rollback_native_candidate_selection(
            CAPABILITY,
            "praxis",
            &first_selection.id,
            selection.revision,
            true,
            &home.join("training-artifacts"),
        )
        .unwrap();
    assert_eq!(rollback.revision, selection.revision + 1);
    assert_eq!(rollback.action, "rollback");
    let rollback_reload = client
        .post(format!("{base}/v1/jev/praxis/reload"))
        .bearer_auth("praxis-reload-http-fixture-key-123456")
        .json(&json!({
            "schema_version":1,
            "capability":CAPABILITY,
            "expected_selection_revision":rollback.revision
        }))
        .send()
        .await
        .unwrap();
    let status = rollback_reload.status();
    let body: Value = rollback_reload.json().await.unwrap();
    assert_eq!(status, reqwest::StatusCode::OK, "{body}");
    assert_eq!(body["status"], "loaded");
    assert_eq!(body["identity"]["native_candidate"][0], first.id);
    assert_eq!(
        body["identity"]["native_selection"]["revision"],
        rollback.revision
    );

    let restored_inference = client
        .post(format!("{base}/v1/jev/praxis-step"))
        .bearer_auth("praxis-reload-http-fixture-key-123456")
        .json(&json!({
            "schema_version":1,
            "features":vec![0.1; GRAPH_DISPATCH_OBSERVATION_WIDTH]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(restored_inference.status(), reqwest::StatusCode::OK);
    let restored_inference: Value = restored_inference.json().await.unwrap();
    assert_eq!(
        restored_inference["result"]["native_candidate"][0],
        first.id
    );

    let _ = stop.send(());
    handle.await.unwrap().unwrap();
    std::fs::remove_dir_all(home).unwrap();
}
