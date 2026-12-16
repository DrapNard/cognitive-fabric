use cogfabric_jev_model::{
    training_checkpoint::decode_noesis_training_checkpoint, training_control::InferenceDemandLease,
};
use std::{
    fs,
    process::{Command, Stdio},
    thread,
    time::{Duration, Instant},
};

#[test]
fn graph_path_trainer_checkpoints_yields_to_inference_and_resumes() {
    let root = std::env::temp_dir().join(format!("jev-pause-run-{}", uuid::Uuid::new_v4()));
    fs::create_dir(&root).unwrap();
    let demand_dir = root.join("inference-demand");
    let lease = InferenceDemandLease::acquire(&demand_dir).unwrap();
    let checkpoint = root.join("optimizer.ckpt");
    let artifacts = root.join("artifacts");
    let report = root.join("report.json");
    let mut child = Command::new(env!("CARGO_BIN_EXE_noesis_graph_path"))
        .args([
            "--seed",
            "20261216",
            "--train-graphs",
            "8",
            "--validation-graphs",
            "4",
            "--test-graphs",
            "4",
            "--epochs",
            "1",
            "--training-pause-dir",
        ])
        .arg(&demand_dir)
        .arg("--checkpoint-state")
        .arg(&checkpoint)
        .arg("--output-dir")
        .arg(&artifacts)
        .arg("--report")
        .arg(&report)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();

    let deadline = Instant::now() + Duration::from_secs(30);
    while !checkpoint.exists() && Instant::now() < deadline {
        assert!(
            child.try_wait().unwrap().is_none(),
            "trainer exited before yielding"
        );
        thread::sleep(Duration::from_millis(10));
    }
    assert!(
        checkpoint.exists(),
        "trainer did not checkpoint at the first update boundary"
    );
    let decoded = decode_noesis_training_checkpoint(&fs::read(&checkpoint).unwrap()).unwrap();
    assert_eq!(decoded.metadata.completed_updates, 1);
    thread::sleep(Duration::from_millis(100));
    assert!(
        child.try_wait().unwrap().is_none(),
        "trainer did not remain paused while inference was active"
    );

    drop(lease);
    let resume_deadline = Instant::now() + Duration::from_secs(30);
    let status = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break status;
        }
        assert!(
            Instant::now() < resume_deadline,
            "trainer failed to resume after inference demand cleared"
        );
        thread::sleep(Duration::from_millis(20));
    };
    assert!(status.success());
    assert!(report.is_file());
    assert!(artifacts.join("graph-path.manifest.json").is_file());
    fs::remove_dir_all(root).unwrap();
}
