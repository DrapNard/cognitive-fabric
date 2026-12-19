//! The integrated evolution coordinator requires explicit worker authority.
use serde_json::Value;
use std::{
    fs,
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    process::Command,
};
use uuid::Uuid;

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

fn run(home: &Path, args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_cogfabric"))
        .arg("--home")
        .arg(home)
        .arg("--json")
        .args(args)
        .output()
        .unwrap()
}

#[test]
fn continuous_worker_requires_both_explicit_approvals() {
    let home = std::env::temp_dir().join(format!("cgf-evolution-worker-{}", Uuid::new_v4()));
    fs::create_dir(&home).unwrap();
    let output = run(&home, &["evolution", "continuous-worker", "--once"]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr)
        .contains("requires explicit --approve-acquisition and --approve-training"));
    fs::remove_dir_all(home).unwrap();
}

#[test]
fn episode_assembly_requires_an_explicit_operator_approval() {
    let home = std::env::temp_dir().join(format!("cgf-episode-approval-{}", Uuid::new_v4()));
    fs::create_dir(&home).unwrap();
    let binary = home.join("assembler");
    let template = home.join("template.json");
    fs::write(&binary, b"operator fixture").unwrap();
    fs::write(&template, b"{}").unwrap();
    let output = run(
        &home,
        &[
            "evolution",
            "continuous-worker",
            "--once",
            "--approve-acquisition",
            "--approve-training",
            "--episode-assembler",
            binary.to_str().unwrap(),
            "--episode-assembler-sha256",
            &"0".repeat(64),
            "--episode-training-template",
            template.to_str().unwrap(),
            "--episode-training-template-sha256",
            &"0".repeat(64),
        ],
    );
    assert!(!output.status.success());
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("approve-episode-assembly"),
        "unexpected approval rejection: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    fs::remove_dir_all(home).unwrap();
}

#[test]
fn pinned_episode_assembler_joins_continuous_worker_without_training() {
    let Some(assembler) = std::env::var_os("CGF_EPISODE_ASSEMBLER_BINARY").map(PathBuf::from)
    else {
        eprintln!("skipped: set CGF_EPISODE_ASSEMBLER_BINARY to a built pinned fixture binary");
        return;
    };
    let home = std::env::temp_dir().join(format!("cgf-episode-handoff-{}", Uuid::new_v4()));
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
    let template_path = home.join("reviewed-template.json");
    let template_bytes = serde_json::to_vec(&template).unwrap();
    fs::write(&template_path, &template_bytes).unwrap();
    let assembler_bytes = fs::read(&assembler).unwrap();
    let binary_sha = store::sha256(&assembler_bytes);
    let template_sha = store::sha256(&template_bytes);
    drop(store_handle);

    let output = run(
        &home,
        &[
            "evolution",
            "continuous-worker",
            "--once",
            "--approve-acquisition",
            "--approve-training",
            "--episode-assembler",
            assembler.to_str().unwrap(),
            "--episode-assembler-sha256",
            &binary_sha,
            "--episode-training-template",
            template_path.to_str().unwrap(),
            "--episode-training-template-sha256",
            &template_sha,
            "--approve-episode-assembly",
        ],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["episode_assembly_attempted"], 1);
    assert_eq!(report["episode_assembly_queued"], 0);
    assert_eq!(report["episode_assembly_reports"][0]["status"], "idle");
    assert_eq!(report["training_attempted"], 0);
    let reopened = Store::open(&cfg.db()).unwrap();
    assert!(reopened.training_jobs(64).unwrap().is_empty());
    drop(reopened);
    fs::remove_dir_all(home).unwrap();
}

#[test]
fn continuous_worker_reconciles_empty_queues_without_launching_training() {
    let home = std::env::temp_dir().join(format!("cgf-evolution-worker-{}", Uuid::new_v4()));
    fs::create_dir(&home).unwrap();
    let output = run(
        &home,
        &[
            "evolution",
            "continuous-worker",
            "--once",
            "--approve-acquisition",
            "--approve-training",
        ],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["ticks"], 1);
    assert_eq!(report["acquisition_attempted"], 0);
    assert_eq!(report["training_attempted"], 0);
    assert_eq!(report["candidate_activation_performed"], false);
    fs::remove_dir_all(home).unwrap();
}

#[test]
fn discover_gap_refuses_to_fetch_without_a_current_recorded_gap() {
    let home = std::env::temp_dir().join(format!("cgf-gap-discovery-{}", Uuid::new_v4()));
    fs::create_dir(&home).unwrap();
    let cfg = Config {
        home: home.clone(),
        backend: "demo".into(),
        ..Default::default()
    };
    cfg.prepare().unwrap();
    let store_handle = Store::open(&cfg.db()).unwrap();
    store::bootstrap(&store_handle).unwrap();
    let task = store_handle
        .create_task("Current gap discovery fixture", "standard")
        .unwrap();
    drop(store_handle);
    let output_path = home.join("gap-draft.json");
    let output = run(
        &home,
        &[
            "evolution",
            "discover-gap",
            &task,
            "rust.compiler",
            "--license",
            "MIT",
            "--output",
            output_path.to_str().unwrap(),
        ],
    );
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr)
        .contains("No recorded gap for this task and capability"));
    assert!(!output_path.exists(), "invalid gap must not write a draft");
    fs::remove_dir_all(home).unwrap();
}

#[test]
#[ignore = "requires live access to GitHub's fixed public API"]
fn live_gap_discovery_writes_only_an_untrusted_hash_pinned_preview() {
    let home = std::env::temp_dir().join(format!("cgf-live-gap-discovery-{}", Uuid::new_v4()));
    fs::create_dir(&home).unwrap();
    let cfg = Config {
        home: home.clone(),
        backend: "demo".into(),
        ..Default::default()
    };
    cfg.prepare().unwrap();
    let store_handle = Store::open(&cfg.db()).unwrap();
    store::bootstrap(&store_handle).unwrap();
    let task = store_handle
        .create_task("Live public discovery fixture", "standard")
        .unwrap();
    store_handle
        .event(
            &task,
            "capability_gap",
            "praxis",
            serde_json::json!({"missing":["rust.compiler"]}),
        )
        .unwrap();
    drop(store_handle);
    let output_path = home.join("live-gap-draft.json");
    let output = run(
        &home,
        &[
            "evolution",
            "discover-gap",
            &task,
            "rust.compiler",
            "--license",
            "MIT",
            "--max-results",
            "1",
            "--output",
            output_path.to_str().unwrap(),
        ],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["draft"]["untrusted_data"], true);
    assert_eq!(report["draft"]["acquisition_approved"], false);
    assert_eq!(report["draft"]["catalog_created"], false);
    assert!(!report["draft"]["content_snapshots"]
        .as_array()
        .unwrap()
        .is_empty());
    let metadata = fs::metadata(&output_path).unwrap();
    assert_eq!(metadata.permissions().mode() & 0o777, 0o600);
    fs::remove_dir_all(home).unwrap();
}

#[test]
fn source_pretrain_profile_cli_validates_hash_pin_and_cuda_8gib_bounds_before_loop() {
    use cogfabric::evolution::catalog::SourcePretrainingJobProfile;
    use cogfabric::store::training_jobs::{
        JointDeveloperDevice, JointDeveloperExecutionSettings, JointDeveloperPrecision,
        MAX_CUDA_VRAM_BYTES,
    };

    let home = std::env::temp_dir().join(format!("cgf-source-profile-cli-{}", Uuid::new_v4()));
    fs::create_dir(&home).unwrap();

    let profile = SourcePretrainingJobProfile {
        learning_rate_micros: 400,
        seed: 20261217,
        max_updates: 16,
        max_wall_seconds: 1800,
        max_cuda_vram_bytes: MAX_CUDA_VRAM_BYTES,
        execution: JointDeveloperExecutionSettings {
            device: JointDeveloperDevice::Cuda,
            precision: JointDeveloperPrecision::F16Mixed,
            activation_checkpointing: true,
            gpu_index: 0,
            max_vram_mib: 8192,
            startup_reserve_mib: 2048,
            monitor_interval_seconds: 1,
            loss_scale_millis: 128_000,
            dynamic_loss_scale: true,
            min_loss_scale_millis: 1_000,
            max_loss_scale_millis: 65_536_000,
            loss_scale_growth_interval: 100,
        },
        ..SourcePretrainingJobProfile::default()
    };
    let profile_path = home.join("source-pretrain-profile.json");
    let profile_bytes = serde_json::to_vec(&profile).unwrap();
    fs::write(&profile_path, &profile_bytes).unwrap();
    let profile_sha = store::sha256(&profile_bytes);

    let missing_hash = run(
        &home,
        &[
            "evolution",
            "continuous-worker",
            "--once",
            "--approve-acquisition",
            "--approve-training",
            "--source-pretrain-profile",
            profile_path.to_str().unwrap(),
        ],
    );
    assert!(!missing_hash.status.success());

    let wrong_hash = run(
        &home,
        &[
            "evolution",
            "continuous-worker",
            "--once",
            "--approve-acquisition",
            "--approve-training",
            "--source-pretrain-profile",
            profile_path.to_str().unwrap(),
            "--source-pretrain-profile-sha256",
            &"0".repeat(64),
        ],
    );
    assert!(!wrong_hash.status.success());
    assert!(String::from_utf8_lossy(&wrong_hash.stderr).contains("does not match its SHA-256 pin"));

    let mut invalid_profile = profile;
    invalid_profile.max_cuda_vram_bytes = MAX_CUDA_VRAM_BYTES + 1;
    let invalid_path = home.join("invalid-source-profile.json");
    let invalid_bytes = serde_json::to_vec(&invalid_profile).unwrap();
    fs::write(&invalid_path, &invalid_bytes).unwrap();
    let invalid_sha = store::sha256(&invalid_bytes);
    let rejected_invalid = run(
        &home,
        &[
            "evolution",
            "acquisition-worker",
            "--once",
            "--source-pretrain-profile",
            invalid_path.to_str().unwrap(),
            "--source-pretrain-profile-sha256",
            &invalid_sha,
        ],
    );
    assert!(!rejected_invalid.status.success());

    let valid = run(
        &home,
        &[
            "evolution",
            "continuous-worker",
            "--once",
            "--approve-acquisition",
            "--approve-training",
            "--source-pretrain-profile",
            profile_path.to_str().unwrap(),
            "--source-pretrain-profile-sha256",
            &profile_sha,
        ],
    );
    assert!(
        valid.status.success(),
        "{}",
        String::from_utf8_lossy(&valid.stderr)
    );
    let report: Value = serde_json::from_slice(&valid.stdout).unwrap();
    assert_eq!(report["ticks"], 1);
    assert_eq!(report["permissions_granted"], false);

    fs::remove_dir_all(home).unwrap();
}
