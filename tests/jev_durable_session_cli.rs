use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
};

fn write_artifacts(root: &Path) -> (PathBuf, PathBuf) {
    use cogfabric_jev_model::{
        checkpoint_bytes, cpu_device, ArtifactManifest, NoesisModel, PraxisModel,
    };

    let device = cpu_device();
    let praxis = PraxisModel::new(3, 8, 4, 3, &device).unwrap();
    let noesis = NoesisModel::new(2, 8, 4, &device).unwrap();
    let praxis_checkpoint = checkpoint_bytes(&praxis).unwrap();
    let noesis_checkpoint = checkpoint_bytes(&noesis).unwrap();
    let praxis_manifest = ArtifactManifest::for_praxis(
        "praxis.durable-cli-fixture.v1",
        &praxis,
        1,
        &praxis_checkpoint,
    );
    let noesis_manifest = ArtifactManifest::for_noesis(
        "noesis.durable-cli-fixture.v1",
        &noesis,
        1,
        &noesis_checkpoint,
    );
    let praxis_path = root.join("praxis.json");
    let noesis_path = root.join("noesis.json");
    fs::write(&praxis_path, praxis_manifest.to_json_bytes().unwrap()).unwrap();
    fs::write(praxis_path.with_extension("bpk"), praxis_checkpoint).unwrap();
    fs::write(&noesis_path, noesis_manifest.to_json_bytes().unwrap()).unwrap();
    fs::write(noesis_path.with_extension("bpk"), noesis_checkpoint).unwrap();
    (praxis_path, noesis_path)
}

fn invoke(home: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_cogfabric-jev"))
        .arg("--home")
        .arg(home)
        .args(args)
        .output()
        .unwrap()
}

fn output_json(output: Output) -> serde_json::Value {
    assert!(
        output.status.success(),
        "CLI failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

#[test]
fn durable_native_session_cli_creates_steps_inspects_and_closes() {
    let root = std::env::temp_dir().join(format!("jev-durable-cli-{}", uuid::Uuid::new_v4()));
    fs::create_dir(&root).unwrap();
    let home = root.join("home");
    let artifacts = root.join("artifacts");
    fs::create_dir(&artifacts).unwrap();
    let (praxis, noesis) = write_artifacts(&artifacts);

    let refused = invoke(
        &home,
        &[
            "session-create",
            "--praxis-manifest",
            praxis.to_str().unwrap(),
            "--noesis-manifest",
            noesis.to_str().unwrap(),
            "--entity-id",
            "root",
        ],
    );
    assert!(!refused.status.success());

    let created = output_json(invoke(
        &home,
        &[
            "session-create",
            "--praxis-manifest",
            praxis.to_str().unwrap(),
            "--noesis-manifest",
            noesis.to_str().unwrap(),
            "--entity-id",
            "root",
            "--approve",
        ],
    ));
    let id = created["id"].as_str().unwrap();
    assert_eq!(created["status"], "active");
    assert_eq!(created["revision"], 0);

    let praxis_input = root.join("praxis-input.json");
    let noesis_input = root.join("noesis-input.json");
    let attention = root.join("attention.json");
    fs::write(&praxis_input, b"[0.1,0.2,0.3]").unwrap();
    fs::write(&noesis_input, b"[0.2,0.3]").unwrap();
    fs::write(&attention, b"[1]").unwrap();
    let stepped = output_json(invoke(
        &home,
        &[
            "session-step",
            id,
            "--expected-revision",
            "0",
            "--praxis-manifest",
            praxis.to_str().unwrap(),
            "--noesis-manifest",
            noesis.to_str().unwrap(),
            "--praxis-observation",
            praxis_input.to_str().unwrap(),
            "--noesis-observations",
            noesis_input.to_str().unwrap(),
            "--attention-mask",
            attention.to_str().unwrap(),
            "--approve",
        ],
    ));
    assert_eq!(stepped["state"]["cycle"], 1);
    assert_eq!(stepped["session_revision"], 2);

    let inspected = output_json(invoke(&home, &["session-inspect", id]));
    assert_eq!(inspected["status"], "active");
    assert_eq!(inspected["cycle"], 1);
    assert_eq!(inspected["steps"], 1);

    let closed = output_json(invoke(&home, &["session-close", id]));
    assert_eq!(closed["status"], "closed");
    let closed_session = output_json(invoke(&home, &["session-inspect", id]));
    assert_eq!(closed_session["status"], "closed");
    let _ = fs::remove_dir_all(&root);
}
