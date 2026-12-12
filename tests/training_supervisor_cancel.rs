use cogfabric::{
    store::training_jobs::{TrainingJobSpec, TrainingJobState},
    store::Store,
    training_supervisor::{supervise_training_runner, SupervisedRunnerOutcome},
};
use std::{fs, path::PathBuf, time::Duration};
use tokio::process::Command;
use uuid::Uuid;

#[tokio::test]
async fn external_cli_cancel_kills_and_reaps_only_the_supervised_runner() {
    let home = std::env::temp_dir().join(format!("cgf-training-cancel-{}", Uuid::new_v4()));
    fs::create_dir(&home).unwrap();
    let database = home.join("fabric.sqlite3");
    let store = Store::open(&database).unwrap();
    let job = store
        .create_training_job(TrainingJobSpec {
            format_version: 1,
            capability: "noesis.solver".into(),
            role: "solver".into(),
            architecture_id: "arche.graph_recurrent".into(),
            architecture_revision: "0.1.0".into(),
            trainer_id: "test.trainer".into(),
            trainer_revision: "0.1.0".into(),
            trainer_config: None,
            dataset_sha256: "a".repeat(64),
            train_split_sha256: "b".repeat(64),
            validation_split_sha256: "c".repeat(64),
            test_split_sha256: "d".repeat(64),
            source: "authored-fixture".into(),
            license: "CC0".into(),
            seed: 1,
            max_epochs: 1,
            max_updates: 1,
            max_trainable_parameters: 10,
            max_wall_seconds: 30,
            max_cuda_vram_bytes: 0,
        })
        .unwrap();
    let running = store
        .start_training_job(&job.id, job.revision, &home.join("artifacts"))
        .unwrap();

    let descendant_ready = home.join("descendant-ready");
    let descendant_marker = home.join("descendant-survived");
    let descendant_script = format!(
        "printf ready > {}; sleep 2; printf survived > {}",
        descendant_ready.display(),
        descendant_marker.display()
    );
    let runner = Command::new("/bin/sh")
        .arg("-c")
        .arg(format!("({descendant_script}) & wait"))
        .process_group(0)
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    for _ in 0..100 {
        if descendant_ready.exists() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(descendant_ready.exists(), "runner descendant did not start");
    let mut wait_cancel = Command::new(env!("CARGO_BIN_EXE_cogfabric"));
    wait_cancel
        .arg("--home")
        .arg(PathBuf::from(&home))
        .arg("--json")
        .args([
            "training-job",
            "cancel",
            &job.id,
            &running.revision.to_string(),
        ]);
    let cancel_process = tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(200)).await;
        wait_cancel.output().await
    });

    let outcome = supervise_training_runner(
        &store,
        &job.id,
        running.revision,
        Duration::from_secs(20),
        runner,
    )
    .await
    .unwrap();
    let cancel_output = cancel_process.await.unwrap().unwrap();
    assert!(
        cancel_output.status.success(),
        "cancel CLI failed: {}",
        String::from_utf8_lossy(&cancel_output.stderr)
    );
    match outcome {
        SupervisedRunnerOutcome::JobStateChanged {
            state: TrainingJobState::Cancelled,
            runner_status,
        } => assert!(!runner_status.success()),
        other => panic!("expected a cancelled and reaped runner, got {other:?}"),
    }
    assert_eq!(
        store.training_job(&job.id).unwrap().state,
        TrainingJobState::Cancelled
    );
    tokio::time::sleep(Duration::from_millis(2_100)).await;
    assert!(
        !descendant_marker.exists(),
        "trainer descendant survived process-group cancellation"
    );
    drop(store);
    fs::remove_dir_all(home).unwrap();
}
