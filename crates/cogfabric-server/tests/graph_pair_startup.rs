use cogfabric::store::{
    training_jobs::{
        TrainingJobConfig, TrainingJobSpec, TrainingResult, NOESIS_GRAPH_CRITIC_PARAMETER_COUNT,
        NOESIS_GRAPH_CRITIC_SCHEMA_ID, NOESIS_GRAPH_CRITIC_TRAINER_ID,
        NOESIS_GRAPH_CRITIC_TRAINER_REVISION, NOESIS_GRAPH_PATH_PARAMETER_COUNT,
        NOESIS_GRAPH_PATH_SCHEMA_ID, NOESIS_GRAPH_PATH_TRAINER_ID,
        NOESIS_GRAPH_PATH_TRAINER_REVISION, NOESIS_ROLE_ARCHITECTURE_ID,
    },
    Store,
};
use cogfabric_jev_model::{
    checkpoint_bytes, cpu_device,
    modular_noesis::{
        encode_artifact_bundle, ModularNoesisManifest, ModularNoesisModel, NoesisMechanism,
    },
};
use serde_json::json;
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
        "cgf-graph-pair-startup-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ))
}

fn register_graph_candidate(store: &Store, home: &Path, role: NoesisMechanism) -> String {
    let (
        capability,
        role_name,
        trainer_id,
        trainer_revision,
        schema_id,
        parameters,
        updates,
        config,
    ) = match role {
        NoesisMechanism::Solver => (
            "path.solve",
            "solver",
            NOESIS_GRAPH_PATH_TRAINER_ID,
            NOESIS_GRAPH_PATH_TRAINER_REVISION,
            NOESIS_GRAPH_PATH_SCHEMA_ID,
            NOESIS_GRAPH_PATH_PARAMETER_COUNT,
            8,
            TrainingJobConfig::NoesisGraphPath {
                train_graphs: 8,
                validation_graphs: 4,
                test_graphs: 4,
                learning_rate_micros: 1_000,
                task_schema_id: NOESIS_GRAPH_PATH_SCHEMA_ID.into(),
            },
        ),
        NoesisMechanism::Critic => (
            "path.critic",
            "critic",
            NOESIS_GRAPH_CRITIC_TRAINER_ID,
            NOESIS_GRAPH_CRITIC_TRAINER_REVISION,
            NOESIS_GRAPH_CRITIC_SCHEMA_ID,
            NOESIS_GRAPH_CRITIC_PARAMETER_COUNT,
            32,
            TrainingJobConfig::NoesisGraphCritic {
                train_graphs: 8,
                validation_graphs: 4,
                test_graphs: 4,
                learning_rate_micros: 1_000,
                task_schema_id: NOESIS_GRAPH_CRITIC_SCHEMA_ID.into(),
            },
        ),
        _ => panic!("unsupported graph fixture role"),
    };
    let runner = store
        .register_training_runner(
            trainer_id,
            trainer_revision,
            format!("\x7fELF-startup-fixture-{role_name}").as_bytes(),
            &home.join("training-runners"),
        )
        .unwrap();
    let seed = if role == NoesisMechanism::Solver {
        7101
    } else {
        7102
    };
    let hash =
        |label: &str| cogfabric::store::sha256(format!("graph-startup-{seed}-{label}").as_bytes());
    let spec = TrainingJobSpec {
        format_version: 2,
        capability: capability.into(),
        role: role_name.into(),
        architecture_id: NOESIS_ROLE_ARCHITECTURE_ID.into(),
        architecture_revision: "2".into(),
        trainer_id: trainer_id.into(),
        trainer_revision: trainer_revision.into(),
        trainer_config: Some(config),
        dataset_sha256: hash("dataset"),
        train_split_sha256: hash("train"),
        validation_split_sha256: hash("validation"),
        test_split_sha256: hash("test"),
        source: "integration fixture".into(),
        license: "CC0-1.0".into(),
        seed,
        max_epochs: 1,
        max_updates: updates,
        max_trainable_parameters: parameters,
        max_wall_seconds: 30,
        max_cuda_vram_bytes: 0,
    };
    let job = store.create_training_job(spec).unwrap();
    let running = store
        .start_training_job_with_runner(&job.id, job.revision, &runner.sha256)
        .unwrap();
    let device = cpu_device();
    let model = ModularNoesisModel::new(
        role,
        cogfabric_jev_model::graph_path_schema::GRAPH_PATH_OBSERVATION_WIDTH,
        match role {
            NoesisMechanism::Solver => {
                cogfabric_jev_model::graph_path_schema::GRAPH_PATH_CANDIDATE_WIDTH
            }
            NoesisMechanism::Critic => {
                cogfabric_jev_model::graph_path_schema::GRAPH_PATH_CRITIC_CANDIDATE_WIDTH
            }
            _ => unreachable!(),
        },
        cogfabric_jev_model::graph_path_schema::GRAPH_PATH_HIDDEN_WIDTH,
        cogfabric_jev_model::graph_path_schema::GRAPH_PATH_MESSAGE_WIDTH,
        cogfabric_jev_model::graph_path_schema::GRAPH_PATH_OUTPUT_WIDTH,
        &device,
    )
    .unwrap();
    let checkpoint = checkpoint_bytes(&model).unwrap();
    let mut manifest = ModularNoesisManifest::for_model(
        format!("graph-startup-{role_name}"),
        role,
        &model,
        u64::from(updates),
        &checkpoint,
    );
    manifest.task_schema_id = Some(schema_id.into());
    let bundle = encode_artifact_bundle(&manifest.to_json_bytes().unwrap(), &checkpoint).unwrap();
    let evaluator_id = if role == NoesisMechanism::Solver {
        "noesis_graph_path.same_runner_bfs.v1"
    } else {
        "noesis_graph_critic.same_runner_critic.v1"
    };
    let metric_name = if role == NoesisMechanism::Solver {
        "same_runner_test_success_rate"
    } else {
        "same_runner_accuracy"
    };
    let held_out_examples = if role == NoesisMechanism::Solver {
        4
    } else {
        16
    };
    let evaluation = serde_json::to_vec(&json!({
        "evaluator_id":evaluator_id,
        "evaluator_independent":false,
        "held_out_examples":held_out_examples,
        "metric_name":metric_name,
        "metric_value":0.25,
        "trainer_sha256":runner.sha256,
        "optimizer_updates":updates,
        "dataset_identity":{
            "role":role_name,"seed":seed,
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
                artifact_sha256: cogfabric::store::sha256(&bundle),
                artifact_bytes: bundle.len() as u64,
                evaluation_sha256: cogfabric::store::sha256(&evaluation),
                evaluation_bytes: evaluation.len() as u64,
                evaluator_id: evaluator_id.into(),
                held_out_examples,
                metric_name: metric_name.into(),
                metric_value: 0.25,
            },
            &bundle,
            &evaluation,
            &home.join("training-artifacts"),
        )
        .unwrap();
    store
        .register_native_candidate(&job.id, &home.join("training-artifacts"))
        .unwrap()
        .id
}

async fn server_ready(child: &mut ChildGuard, base: &str) -> bool {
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
async fn server_startup_loads_the_exact_current_graph_pair_selection() {
    let home = unique_home();
    std::fs::create_dir_all(&home).unwrap();
    let store = Store::open(&home.join("fabric.sqlite3")).unwrap();
    let solver_id = register_graph_candidate(&store, &home, NoesisMechanism::Solver);
    let critic_id = register_graph_candidate(&store, &home, NoesisMechanism::Critic);
    let artifact_root = home.join("training-artifacts");
    let binding = store
        .register_graph_noesis_pair_binding(&solver_id, &critic_id, &artifact_root)
        .unwrap();
    let selection = store
        .select_graph_noesis_pair_binding(&binding.id, 0, true, &artifact_root)
        .unwrap();
    assert_eq!(selection.binding_id, binding.id);
    assert_eq!(selection.binding_version, binding.version);
    assert_eq!(selection.pair_run_sha256, binding.pair_run_sha256);
    assert_eq!(selection.pair_contract_sha256, binding.pair_contract_sha256);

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
            .arg("--native-graph-noesis-pair-current-selection")
            .arg("--approve-native-noesis-candidates")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap(),
    );
    assert!(server_ready(&mut child, &format!("http://{address}")).await);
    assert!(child.0.try_wait().unwrap().is_none());

    drop(child);
    drop(store);
    let _ = std::fs::remove_dir_all(home);
}
