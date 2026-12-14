//! Paired Arche specialization pilot: ordered-goal planning versus
//! candidate-conditioned recovery from failed trajectories.
//!
//! This is an experimental objective study, not evidence of general reasoning.

use anyhow::{ensure, Result};
use burn::{
    module::Module,
    nn::loss::{BinaryCrossEntropyLossConfig, CrossEntropyLossConfig},
    optim::{AdamConfig, GradientsParams},
    store::ModuleRecord,
    tensor::{Bytes, Device, Int, Tensor, TensorData},
};
use clap::Parser;
use cogfabric_jev_model::{
    checkpoint_bytes,
    modular_noesis::{
        encode_artifact_bundle, ModularNoesisManifest, ModularNoesisModel, ModularNoesisTrainInput,
        NoesisMechanism, MODULAR_NOESIS_ARCHITECTURE_ID, MODULAR_NOESIS_ARTIFACT_VERSION,
    },
    training_checkpoint::{
        decode_noesis_training_checkpoint, encode_noesis_training_checkpoint,
        NoesisTrainingCheckpointMetadata, CHECKPOINT_FORMAT_VERSION, MAX_CHECKPOINT_STATE_BYTES,
    },
};
use rand_chacha::ChaCha8Rng;
use rand_core::{RngCore, SeedableRng};
use serde::Serialize;
use std::{
    collections::HashSet,
    fs::{self, OpenOptions},
    io::{Read, Write},
    os::unix::fs::OpenOptionsExt,
    path::{Path, PathBuf},
};

const PLANNER_TRAINER_ID: &str = "jev_lab.noesis_waypoint_planner";
const PLANNER_TRAINER_REVISION: &str = "0.1.0";
const PLANNER_CHECKPOINT_INTERVAL: usize = 8;
const REFLECTOR_TRAINER_ID: &str = "jev_lab.noesis_waypoint_reflector";
const REFLECTOR_TRAINER_REVISION: &str = "0.1.0";

const SIDE: usize = 6;
const CELLS: usize = SIDE * SIDE;
const OBS: usize = 10;
const CANDIDATE: usize = 3;
const HIDDEN: usize = 32;
const MESSAGE: usize = 8;
const ACTIONS: usize = 5; // up, right, down, left, stop
const CONTROL: usize = 5; // continue, revise, explore, backtrack, terminate
const REASON_STEPS: usize = 3;
const HORIZON: usize = 2 * CELLS;

#[derive(Parser)]
#[command(
    about = "Compare distinct Planner and Reflector training objectives on paired waypoint mazes"
)]
struct Args {
    #[arg(long, value_delimiter = ',', default_value = "101,211,307")]
    seeds: Vec<u64>,
    #[arg(long, default_value_t = 64)]
    train_mazes: usize,
    #[arg(long, default_value_t = 16)]
    validation_mazes: usize,
    #[arg(long, default_value_t = 24)]
    test_mazes: usize,
    #[arg(long, default_value_t = 4)]
    epochs: usize,
    #[arg(long, default_value_t = 0.001)]
    learning_rate: f64,
    #[arg(long)]
    checkpoint_state: Option<PathBuf>,
    #[arg(long)]
    resume_state: Option<PathBuf>,
    #[arg(long)]
    expected_dataset_sha256: Option<String>,
    #[arg(long)]
    expected_train_split_sha256: Option<String>,
    #[arg(long)]
    expected_validation_split_sha256: Option<String>,
    #[arg(long)]
    expected_test_split_sha256: Option<String>,
    #[arg(long, default_value = "/tmp/jev-noesis-role-objectives.json")]
    report: PathBuf,
    /// Optional directory for immutable, load-validated Planner/Reflector bundles.
    #[arg(long)]
    artifacts_dir: Option<PathBuf>,
    /// Train and evaluate only the ordered-waypoint Planner role.
    #[arg(long, default_value_t = false)]
    planner_only: bool,
    /// Train and evaluate only the candidate-conditioned waypoint Reflector role.
    #[arg(long, default_value_t = false)]
    reflector_only: bool,
    /// Emit the deterministic Planner split and resource contract without training.
    #[arg(long, default_value_t = false)]
    prepare_only: bool,
    /// Print the pinned durable Planner runner descriptor without initializing a model.
    #[arg(long, default_value_t = false)]
    describe: bool,
    /// Print the pinned durable Reflector runner descriptor.
    #[arg(long, default_value_t = false)]
    describe_reflector: bool,
}

#[derive(Clone, Debug, Serialize)]
struct Maze {
    active: Vec<bool>,
    walls: Vec<bool>,
    start: usize,
    waypoint_a: usize,
    waypoint_b: usize,
    goal: usize,
    route: Vec<usize>,
    adjacency: Vec<f32>,
}

#[derive(Clone, Debug)]
struct ReflectStep {
    position: usize,
    stage: usize,
    visible_prefix: Vec<usize>,
    error_cell: Option<usize>,
    control: usize,
    diagnosis: bool,
}

#[derive(Clone, Debug)]
struct ReflectTrajectory {
    steps: Vec<ReflectStep>,
    success: bool,
    source: &'static str,
}

#[derive(Serialize)]
struct SeedResult {
    seed: u64,
    train_mazes: usize,
    validation_mazes: usize,
    test_mazes: usize,
    parameter_count_each: usize,
    planner_train_loss_start: f64,
    planner_train_loss_end: f64,
    planner_validation_action_accuracy: f64,
    planner_complete_ordered_route_success: f64,
    reflector_train_loss_start: f64,
    reflector_train_loss_end: f64,
    reflector_validation_terminal_action_accuracy: f64,
    reflector_test_step_action_accuracy: f64,
    reflector_test_step_majority_action_baseline: f64,
    reflector_test_step_macro_recall: f64,
    reflector_test_terminal_action_accuracy: f64,
    reflector_test_uniform_random_action_baseline: f64,
    reflector_test_terminal_action_recall: Vec<f64>,
    reflector_test_diagnosis_recall: f64,
    reflector_test_diagnosis_precision: f64,
    reflector_candidate_pool_selection_success: f64,
    shortest_verified_pool_selection_success: f64,
    random_pool_selection_success: f64,
    oracle_pool_ceiling: f64,
    unique_test_proposals: usize,
    proposal_success_rate: f64,
    source_counts: Vec<(String, usize)>,
}

#[derive(Serialize)]
struct Report {
    experiment: &'static str,
    status: &'static str,
    planner_objective: &'static str,
    reflector_objective: &'static str,
    semantics: &'static str,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    artifacts: Vec<ArtifactRecord>,
    results: Vec<SeedResult>,
    limitations: Vec<&'static str>,
}

#[derive(Serialize)]
struct ArtifactRecord {
    seed: u64,
    role: &'static str,
    path: String,
    bundle_sha256: String,
    checkpoint_sha256: String,
    task_schema_id: Option<String>,
    parameter_count: usize,
}

#[derive(Serialize)]
struct PlannerOnlyDatasetIdentity {
    seed: u64,
    train_mazes: usize,
    validation_mazes: usize,
    test_mazes: usize,
    train_sha256: String,
    validation_sha256: String,
    test_sha256: String,
    dataset_sha256: String,
}

struct PlannerOnlySplits {
    train: Vec<Maze>,
    validation: Vec<Maze>,
    test: Vec<Maze>,
    dataset: PlannerOnlyDatasetIdentity,
}

struct PlannerCheckpointContext<'a> {
    args: &'a Args,
    seed: u64,
    dataset: &'a PlannerOnlyDatasetIdentity,
    planned_updates: usize,
}

struct ReflectorCheckpointContext<'a> {
    args: &'a Args,
    seed: u64,
    dataset: &'a PlannerOnlyDatasetIdentity,
    planned_updates: usize,
}

#[derive(Serialize)]
struct PlannerOnlyReport {
    format_version: u16,
    experiment: &'static str,
    status: &'static str,
    trainer_id: &'static str,
    trainer_revision: &'static str,
    architecture_id: &'static str,
    architecture_revision: &'static str,
    task_schema_id: &'static str,
    role: &'static str,
    capability: &'static str,
    seed: u64,
    epochs: usize,
    learning_rate: f64,
    optimizer_updates: usize,
    parameter_count: usize,
    train_loss_start: f64,
    train_loss_end: f64,
    validation_action_accuracy: f64,
    test_complete_ordered_route_success: f64,
    evaluator_independent: bool,
    dataset: PlannerOnlyDatasetIdentity,
    artifact: Option<ArtifactRecord>,
}

#[derive(Serialize)]
struct PlannerPreparationReport {
    format_version: u16,
    experiment: &'static str,
    trainer_id: &'static str,
    trainer_revision: &'static str,
    architecture_id: &'static str,
    architecture_revision: &'static str,
    task_schema_id: &'static str,
    role: &'static str,
    capability: &'static str,
    seed: u64,
    train_mazes: usize,
    validation_mazes: usize,
    test_mazes: usize,
    epochs: usize,
    learning_rate: f64,
    optimizer_updates: usize,
    max_optimizer_updates: usize,
    parameter_count: usize,
    dataset: PlannerOnlyDatasetIdentity,
}

#[derive(Serialize)]
struct ReflectorOnlyReport {
    format_version: u16,
    experiment: &'static str,
    status: &'static str,
    trainer_id: &'static str,
    trainer_revision: &'static str,
    architecture_id: &'static str,
    architecture_revision: &'static str,
    task_schema_id: &'static str,
    role: &'static str,
    capability: &'static str,
    seed: u64,
    epochs: usize,
    learning_rate: f64,
    optimizer_updates: usize,
    parameter_count: usize,
    train_loss_start: f64,
    train_loss_end: f64,
    validation_terminal_action_accuracy: f64,
    test_candidate_pool_selection_success: f64,
    evaluator_independent: bool,
    dataset: PlannerOnlyDatasetIdentity,
    artifact: Option<ArtifactRecord>,
}

#[derive(Serialize)]
struct ReflectorPreparationReport {
    format_version: u16,
    experiment: &'static str,
    trainer_id: &'static str,
    trainer_revision: &'static str,
    architecture_id: &'static str,
    architecture_revision: &'static str,
    task_schema_id: &'static str,
    role: &'static str,
    capability: &'static str,
    seed: u64,
    train_mazes: usize,
    validation_mazes: usize,
    test_mazes: usize,
    epochs: usize,
    learning_rate: f64,
    optimizer_updates: usize,
    max_optimizer_updates: usize,
    parameter_count: usize,
    dataset: PlannerOnlyDatasetIdentity,
}

fn main() -> Result<()> {
    let args = Args::parse();
    if args.describe || args.describe_reflector {
        ensure!(
            !args.planner_only && !args.reflector_only && !args.prepare_only,
            "Runner description cannot be combined with training modes"
        );
        let reflector = args.describe_reflector;
        println!(
            "{}",
            serde_json::json!({
                "format_version":1,
                "trainer_id":if reflector { REFLECTOR_TRAINER_ID } else { PLANNER_TRAINER_ID },
                "trainer_revision":if reflector { REFLECTOR_TRAINER_REVISION } else { PLANNER_TRAINER_REVISION },
                "architecture_id":MODULAR_NOESIS_ARCHITECTURE_ID,
                "architecture_revision":"2",
                "task_schema_id":if reflector { cogfabric_jev_model::waypoint6x6_schema::WAYPOINT6X6_REFLECTOR_SCHEMA_ID } else { cogfabric_jev_model::waypoint6x6_schema::WAYPOINT6X6_PLANNER_SCHEMA_ID },
                "role":if reflector { "reflector" } else { "planner" },
                "capability":if reflector { "waypoint.reflect" } else { "waypoint.plan" },
                "device":"flex-cpu",
                "observation_width":10,
                "candidate_width":3,
                "hidden_width":32,
                "message_width":8,
                "output_width":5,
                "parameter_count":16_564,
                "max_mazes_per_split":512,
                "max_optimizer_updates":20_000,
                "supports_prepare_only":true,
                "supports_checkpoint_resume":true,
                "checkpoint_interval_updates":PLANNER_CHECKPOINT_INTERVAL
            })
        );
        return Ok(());
    }
    ensure!(
        !(args.planner_only && args.reflector_only),
        "Planner-only and Reflector-only modes are mutually exclusive"
    );
    ensure!(
        !args.prepare_only || args.planner_only || args.reflector_only,
        "Dataset preparation requires a single-role mode"
    );
    ensure!(
        args.resume_state.is_none() || args.checkpoint_state.is_some(),
        "Resuming requires a checkpoint output path for the next update"
    );
    ensure!(
        (args.planner_only || args.reflector_only)
            || (args.checkpoint_state.is_none()
                && args.resume_state.is_none()
                && args.expected_dataset_sha256.is_none()
                && args.expected_train_split_sha256.is_none()
                && args.expected_validation_split_sha256.is_none()
                && args.expected_test_split_sha256.is_none()),
        "Checkpoint and expected-hash options are supported only in Planner-only mode"
    );
    ensure!(
        !args.prepare_only || (args.checkpoint_state.is_none() && args.resume_state.is_none()),
        "Preparation mode cannot read or write training checkpoints"
    );
    ensure!(!args.seeds.is_empty(), "at least one seed is required");
    ensure!(
        (16..=1024).contains(&args.train_mazes)
            && (8..=512).contains(&args.validation_mazes)
            && (8..=512).contains(&args.test_mazes)
            && (1..=64).contains(&args.epochs)
            && (0.00001..=0.05).contains(&args.learning_rate),
        "objective experiment exceeds supported bounds"
    );
    ensure!(
        !args.report.exists(),
        "refusing to overwrite an existing report"
    );
    if !args.prepare_only {
        if let Some(directory) = &args.artifacts_dir {
            fs::create_dir_all(directory)?;
        }
    }

    if args.planner_only {
        ensure!(
            args.seeds.len() == 1,
            "Planner-only mode requires exactly one seed"
        );
        if args.prepare_only {
            let report = prepare_planner_only(&args, args.seeds[0])?;
            write_report_new(&args.report, &serde_json::to_vec_pretty(&report)?)?;
        } else {
            let report = run_planner_only(&args, args.seeds[0], &Device::flex())?;
            write_report_new(&args.report, &serde_json::to_vec_pretty(&report)?)?;
        }
        println!("wrote {}", args.report.display());
        return Ok(());
    }
    if args.reflector_only {
        ensure!(
            args.seeds.len() == 1,
            "Reflector-only mode requires exactly one seed"
        );
        if args.prepare_only {
            let report = prepare_reflector_only(&args, args.seeds[0])?;
            write_report_new(&args.report, &serde_json::to_vec_pretty(&report)?)?;
        } else {
            let report = run_reflector_only(&args, args.seeds[0], &Device::flex())?;
            write_report_new(&args.report, &serde_json::to_vec_pretty(&report)?)?;
        }
        println!("wrote {}", args.report.display());
        return Ok(());
    }

    let device = Device::flex();
    let mut results = Vec::new();
    let mut artifacts = Vec::new();
    for seed in args.seeds.iter().copied() {
        let train = make_split(args.train_mazes, seed, 0x0054_5241_494e);
        let validation = make_split(args.validation_mazes, seed, 0x0056_414c_4944);
        let test = make_split(args.test_mazes, seed, 0x5445_5354);
        ensure!(
            splits_disjoint(&train, &validation, &test),
            "split collision"
        );

        let (planner, planner_train) = train_planner(&args, seed, &train, &device)?;
        let planner_validation = planner_action_accuracy(&planner, &validation, &device)?;
        let planner_success = planner_rollout_success(&planner, &test, &device)?;

        let (reflector, reflector_train) = train_reflector(&args, seed, &train, &device)?;
        let reflector_validation = reflector_terminal_accuracy(&reflector, &validation, &device)?;
        let reflector_test = evaluate_reflector(&reflector, &test, &device, seed)?;

        let planner_manifest = manifest(&planner, NoesisMechanism::Planner, seed, args.epochs)?;
        let reflector_manifest =
            manifest(&reflector, NoesisMechanism::Reflector, seed, args.epochs)?;
        ensure!(
            planner_manifest.parameter_count == reflector_manifest.parameter_count
                && planner_manifest.mechanism != reflector_manifest.mechanism,
            "role comparison must use independent same-capacity models"
        );
        if let Some(directory) = &args.artifacts_dir {
            artifacts.push(write_role_artifact(
                directory,
                seed,
                "planner",
                &planner,
                &planner_manifest,
            )?);
            artifacts.push(write_role_artifact(
                directory,
                seed,
                "reflector",
                &reflector,
                &reflector_manifest,
            )?);
        }
        results.push(SeedResult {
            seed,
            train_mazes: train.len(),
            validation_mazes: validation.len(),
            test_mazes: test.len(),
            parameter_count_each: planner_manifest.parameter_count,
            planner_train_loss_start: planner_train.0,
            planner_train_loss_end: planner_train.1,
            planner_validation_action_accuracy: planner_validation,
            planner_complete_ordered_route_success: planner_success,
            reflector_train_loss_start: reflector_train.0,
            reflector_train_loss_end: reflector_train.1,
            reflector_validation_terminal_action_accuracy: reflector_validation,
            reflector_test_step_action_accuracy: reflector_test.step_accuracy,
            reflector_test_step_majority_action_baseline: reflector_test.step_majority_accuracy,
            reflector_test_step_macro_recall: reflector_test.step_macro_recall,
            reflector_test_terminal_action_accuracy: reflector_test.terminal_accuracy,
            reflector_test_uniform_random_action_baseline: reflector_test
                .uniform_random_terminal_accuracy,
            reflector_test_terminal_action_recall: reflector_test.terminal_action_recall,
            reflector_test_diagnosis_recall: reflector_test.diagnosis_recall,
            reflector_test_diagnosis_precision: reflector_test.diagnosis_precision,
            reflector_candidate_pool_selection_success: reflector_test.selection_success,
            shortest_verified_pool_selection_success: reflector_test
                .shortest_verified_selection_success,
            random_pool_selection_success: reflector_test.random_selection_success,
            oracle_pool_ceiling: reflector_test.oracle_ceiling,
            unique_test_proposals: reflector_test.unique_proposals,
            proposal_success_rate: reflector_test.proposal_success_rate,
            source_counts: reflector_test.source_counts,
        });
    }
    let report = Report {
        experiment: "jev_arche_paired_planner_reflector_objectives_v1",
        status: "experimental_not_general_reasoning_evidence",
        planner_objective: "Recurrent action prediction along verifier-constructed routes through two ordered mandatory waypoints and a goal; score complete autonomous ordered-route success.",
        reflector_objective: "Candidate-conditioned recurrent control over generated successful, incomplete, looping, and illegal trajectories; predict continue/revise/explore/backtrack/terminate and localize the observed failure cell.",
        semantics: "Both roles use independent same-capacity Arche models. Planner recurrence carries across one complete route and resets per maze. Reflector recurrence carries within one candidate trajectory and resets for every candidate. Each candidate prefix is evaluated independently.",
        artifacts,
        results,
        limitations: vec![
            "fixed 6x6 padded grid family; no external benchmark dataset",
            "procedural verifier-derived targets; no model-generated self-improvement loop",
            "Reflector candidate pool includes an oracle route; report its selection ceiling and simple verifier-equivalent outcomes",
            "the experiment separates training objectives but does not establish a general-purpose Planner or Reflector",
            "CPU Flex training; no GPU or VRAM performance claim",
        ],
    };
    if let Some(parent) = args.report.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&args.report, serde_json::to_vec_pretty(&report)?)?;
    println!("wrote {}", args.report.display());
    Ok(())
}

fn write_report_new(path: &std::path::Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(())
}

fn validate_expected_hash(label: &str, expected: Option<&str>, actual: &str) -> Result<()> {
    if let Some(expected) = expected {
        ensure!(
            expected.len() == 64
                && expected
                    .bytes()
                    .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase()),
            "Expected {label} hash is malformed"
        );
        ensure!(
            expected == actual,
            "{label} hash does not match the prepared dataset"
        );
    }
    Ok(())
}

fn planner_only_splits(args: &Args, seed: u64) -> Result<PlannerOnlySplits> {
    role_splits(
        args,
        seed,
        cogfabric_jev_model::waypoint6x6_schema::WAYPOINT6X6_PLANNER_SCHEMA_ID,
    )
}

fn role_splits(args: &Args, seed: u64, schema_id: &str) -> Result<PlannerOnlySplits> {
    use sha2::{Digest, Sha256};

    let train = make_split(args.train_mazes, seed, 0x0054_5241_494e);
    let validation = make_split(args.validation_mazes, seed, 0x0056_414c_4944);
    let test = make_split(args.test_mazes, seed, 0x5445_5354);
    ensure!(
        splits_disjoint(&train, &validation, &test),
        "Planner-only train, validation, and test splits overlap"
    );
    let split_hash = |mazes: &[Maze]| -> Result<String> {
        Ok(format!("{:x}", Sha256::digest(serde_json::to_vec(mazes)?)))
    };
    let train_sha256 = split_hash(&train)?;
    let validation_sha256 = split_hash(&validation)?;
    let test_sha256 = split_hash(&test)?;
    let dataset_sha256 = format!(
        "{:x}",
        Sha256::digest(serde_json::to_vec(&(
            schema_id,
            seed,
            &train_sha256,
            &validation_sha256,
            &test_sha256
        ))?)
    );
    let dataset = PlannerOnlyDatasetIdentity {
        seed,
        train_mazes: train.len(),
        validation_mazes: validation.len(),
        test_mazes: test.len(),
        train_sha256,
        validation_sha256,
        test_sha256,
        dataset_sha256,
    };
    validate_expected_hash(
        "dataset",
        args.expected_dataset_sha256.as_deref(),
        &dataset.dataset_sha256,
    )?;
    validate_expected_hash(
        "train split",
        args.expected_train_split_sha256.as_deref(),
        &dataset.train_sha256,
    )?;
    validate_expected_hash(
        "validation split",
        args.expected_validation_split_sha256.as_deref(),
        &dataset.validation_sha256,
    )?;
    validate_expected_hash(
        "test split",
        args.expected_test_split_sha256.as_deref(),
        &dataset.test_sha256,
    )?;
    Ok(PlannerOnlySplits {
        train,
        validation,
        test,
        dataset,
    })
}

fn prepare_planner_only(args: &Args, seed: u64) -> Result<PlannerPreparationReport> {
    let splits = planner_only_splits(args, seed)?;
    let parameter_count = new_model(NoesisMechanism::Planner, &Device::flex())?.parameter_count();
    let optimizer_updates = args
        .epochs
        .checked_mul(splits.train.len())
        .ok_or_else(|| anyhow::anyhow!("Planner-only optimizer update count overflow"))?;
    Ok(PlannerPreparationReport {
        format_version: 1,
        experiment: "jev_noesis_waypoint_planner_dataset_preparation_v1",
        trainer_id: "jev_lab.noesis_waypoint_planner",
        trainer_revision: "0.1.0",
        architecture_id: MODULAR_NOESIS_ARCHITECTURE_ID,
        architecture_revision: "2",
        task_schema_id: cogfabric_jev_model::waypoint6x6_schema::WAYPOINT6X6_PLANNER_SCHEMA_ID,
        role: "planner",
        capability: "waypoint.plan",
        seed,
        train_mazes: splits.train.len(),
        validation_mazes: splits.validation.len(),
        test_mazes: splits.test.len(),
        epochs: args.epochs,
        learning_rate: args.learning_rate,
        optimizer_updates,
        max_optimizer_updates: optimizer_updates,
        parameter_count,
        dataset: splits.dataset,
    })
}

fn reflector_only_splits(args: &Args, seed: u64) -> Result<PlannerOnlySplits> {
    role_splits(
        args,
        seed,
        cogfabric_jev_model::waypoint6x6_schema::WAYPOINT6X6_REFLECTOR_SCHEMA_ID,
    )
}

fn prepare_reflector_only(args: &Args, seed: u64) -> Result<ReflectorPreparationReport> {
    let splits = reflector_only_splits(args, seed)?;
    let parameter_count = new_model(NoesisMechanism::Reflector, &Device::flex())?.parameter_count();
    let optimizer_updates = args
        .epochs
        .checked_mul(splits.train.len())
        .and_then(|updates| updates.checked_mul(4))
        .ok_or_else(|| anyhow::anyhow!("Reflector optimizer update count overflow"))?;
    Ok(ReflectorPreparationReport {
        format_version: 1,
        experiment: "jev_noesis_waypoint_reflector_dataset_preparation_v1",
        trainer_id: REFLECTOR_TRAINER_ID,
        trainer_revision: REFLECTOR_TRAINER_REVISION,
        architecture_id: MODULAR_NOESIS_ARCHITECTURE_ID,
        architecture_revision: "2",
        task_schema_id: cogfabric_jev_model::waypoint6x6_schema::WAYPOINT6X6_REFLECTOR_SCHEMA_ID,
        role: "reflector",
        capability: "waypoint.reflect",
        seed,
        train_mazes: splits.train.len(),
        validation_mazes: splits.validation.len(),
        test_mazes: splits.test.len(),
        epochs: args.epochs,
        learning_rate: args.learning_rate,
        optimizer_updates,
        max_optimizer_updates: optimizer_updates,
        parameter_count,
        dataset: splits.dataset,
    })
}

fn run_reflector_only(args: &Args, seed: u64, device: &Device) -> Result<ReflectorOnlyReport> {
    let splits = reflector_only_splits(args, seed)?;
    let (model, train_loss) =
        train_reflector_with_checkpoint(args, seed, &splits.train, &splits.dataset, device, None)?;
    let validation_terminal_action_accuracy =
        reflector_terminal_accuracy(&model, &splits.validation, device)?;
    let test_candidate_pool_selection_success =
        evaluate_reflector(&model, &splits.test, device, seed)?.selection_success;
    let optimizer_updates = args
        .epochs
        .checked_mul(splits.train.len())
        .and_then(|updates| updates.checked_mul(4))
        .ok_or_else(|| anyhow::anyhow!("Reflector optimizer update count overflow"))?;
    let mut reflector_manifest = manifest(&model, NoesisMechanism::Reflector, seed, args.epochs)?;
    reflector_manifest.training_steps = optimizer_updates as u64;
    let artifact = args
        .artifacts_dir
        .as_ref()
        .map(|directory| {
            write_role_artifact(directory, seed, "reflector", &model, &reflector_manifest)
        })
        .transpose()?;
    Ok(ReflectorOnlyReport {
        format_version: 1,
        experiment: "jev_noesis_waypoint_reflector_single_role_v1",
        status: "experimental_not_general_reasoning_evidence",
        trainer_id: REFLECTOR_TRAINER_ID,
        trainer_revision: REFLECTOR_TRAINER_REVISION,
        architecture_id: MODULAR_NOESIS_ARCHITECTURE_ID,
        architecture_revision: "2",
        task_schema_id: cogfabric_jev_model::waypoint6x6_schema::WAYPOINT6X6_REFLECTOR_SCHEMA_ID,
        role: "reflector",
        capability: "waypoint.reflect",
        seed,
        epochs: args.epochs,
        learning_rate: args.learning_rate,
        optimizer_updates,
        parameter_count: reflector_manifest.parameter_count,
        train_loss_start: train_loss.0,
        train_loss_end: train_loss.1,
        validation_terminal_action_accuracy,
        test_candidate_pool_selection_success,
        evaluator_independent: false,
        dataset: splits.dataset,
        artifact,
    })
}

fn run_planner_only(args: &Args, seed: u64, device: &Device) -> Result<PlannerOnlyReport> {
    let splits = planner_only_splits(args, seed)?;

    let (model, train_loss) = train_planner_with_checkpoint(
        args,
        seed,
        &splits.train,
        Some(&splits.dataset),
        device,
        None,
    )?;
    let validation_action_accuracy = planner_action_accuracy(&model, &splits.validation, device)?;
    let test_complete_ordered_route_success =
        planner_rollout_success(&model, &splits.test, device)?;
    let optimizer_updates = args
        .epochs
        .checked_mul(splits.train.len())
        .ok_or_else(|| anyhow::anyhow!("Planner-only optimizer update count overflow"))?;
    let mut planner_manifest = manifest(&model, NoesisMechanism::Planner, seed, args.epochs)?;
    planner_manifest.training_steps = optimizer_updates as u64;
    let artifact = args
        .artifacts_dir
        .as_ref()
        .map(|directory| write_role_artifact(directory, seed, "planner", &model, &planner_manifest))
        .transpose()?;
    Ok(PlannerOnlyReport {
        format_version: 1,
        experiment: "jev_noesis_waypoint_planner_single_role_v1",
        status: "experimental_not_general_reasoning_evidence",
        trainer_id: "jev_lab.noesis_waypoint_planner",
        trainer_revision: "0.1.0",
        architecture_id: MODULAR_NOESIS_ARCHITECTURE_ID,
        architecture_revision: "2",
        task_schema_id: cogfabric_jev_model::waypoint6x6_schema::WAYPOINT6X6_PLANNER_SCHEMA_ID,
        role: "planner",
        capability: "waypoint.plan",
        seed,
        epochs: args.epochs,
        learning_rate: args.learning_rate,
        optimizer_updates,
        parameter_count: planner_manifest.parameter_count,
        train_loss_start: train_loss.0,
        train_loss_end: train_loss.1,
        validation_action_accuracy,
        test_complete_ordered_route_success,
        evaluator_independent: false,
        dataset: splits.dataset,
        artifact,
    })
}

fn write_role_artifact(
    directory: &std::path::Path,
    seed: u64,
    role: &'static str,
    model: &ModularNoesisModel,
    manifest: &ModularNoesisManifest,
) -> Result<ArtifactRecord> {
    use sha2::{Digest, Sha256};

    ensure!(
        manifest.mechanism.canonical_name() == role,
        "artifact role does not match model manifest"
    );
    let checkpoint = checkpoint_bytes(model)?;
    ensure!(
        manifest.checkpoint_sha256 == format!("{:x}", Sha256::digest(&checkpoint)),
        "artifact checkpoint changed after manifest creation"
    );
    let manifest_bytes = manifest.to_json_bytes()?;
    let bundle = encode_artifact_bundle(&manifest_bytes, &checkpoint)?;
    let bundle_sha256 = format!("{:x}", Sha256::digest(&bundle));
    let path = directory
        .canonicalize()?
        .join(format!("noesis-{role}-seed-{seed}.cgn"));
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)?;
    file.write_all(&bundle)?;
    file.sync_all()?;
    Ok(ArtifactRecord {
        seed,
        role,
        path: path.display().to_string(),
        bundle_sha256,
        checkpoint_sha256: manifest.checkpoint_sha256.clone(),
        task_schema_id: manifest.task_schema_id.clone(),
        parameter_count: manifest.parameter_count,
    })
}

fn new_model(mechanism: NoesisMechanism, device: &Device) -> Result<ModularNoesisModel> {
    ModularNoesisModel::new(mechanism, OBS, CANDIDATE, HIDDEN, MESSAGE, ACTIONS, device)
}

fn train_planner(
    args: &Args,
    seed: u64,
    mazes: &[Maze],
    device: &Device,
) -> Result<(ModularNoesisModel, (f64, f64))> {
    train_planner_with_checkpoint(args, seed, mazes, None, device, None)
}

fn train_planner_with_checkpoint(
    args: &Args,
    seed: u64,
    mazes: &[Maze],
    dataset: Option<&PlannerOnlyDatasetIdentity>,
    device: &Device,
    stop_after_updates: Option<usize>,
) -> Result<(ModularNoesisModel, (f64, f64))> {
    ensure!(!mazes.is_empty(), "Planner training split is empty");
    let planned_updates = args
        .epochs
        .checked_mul(mazes.len())
        .ok_or_else(|| anyhow::anyhow!("Planner optimizer update count overflow"))?;
    let target_updates = stop_after_updates.unwrap_or(planned_updates);
    ensure!(
        target_updates <= planned_updates && planned_updates <= 20_000,
        "Planner training update count exceeds its bound"
    );
    let train_device = device.clone().autodiff();
    train_device.seed(seed ^ 0x0050_4c41_4e4e_4552);
    let mut model = new_model(NoesisMechanism::Planner, &train_device)?;
    let ce = CrossEntropyLossConfig::new().init(&train_device);
    let mut optimizer = AdamConfig::new().init();
    let mut completed_updates = 0usize;
    if let Some(resume_path) = &args.resume_state {
        let dataset = dataset.ok_or_else(|| {
            anyhow::anyhow!("resumable Planner training needs a pinned split identity")
        })?;
        let checkpoint = read_planner_checkpoint(resume_path)?;
        validate_planner_checkpoint(&checkpoint.metadata, args, seed, dataset, planned_updates)?;
        model = model.try_load_record(ModuleRecord::from_bytes(Bytes::from_bytes_vec(
            checkpoint.model_state,
        ))?)?;
        optimizer = optimizer.from_bytes(Bytes::from_bytes_vec(checkpoint.optimizer_state))?;
        completed_updates = checkpoint.metadata.completed_updates as usize;
    }
    ensure!(
        completed_updates <= target_updates,
        "Planner checkpoint is past the requested update limit"
    );
    let start = planner_mean_loss(&model, mazes, &train_device)?;
    for update in completed_updates..target_updates {
        let maze = &mazes[update % mazes.len()];
        let loss = planner_episode_loss(&model, maze, &ce, &train_device)?;
        ensure!(
            loss.clone().into_scalar::<f32>().is_finite(),
            "non-finite Planner training loss"
        );
        let gradients = GradientsParams::from_grads(loss.backward(), &model);
        model = optimizer.step(args.learning_rate, model, gradients);
        let completed = update + 1;
        if args.checkpoint_state.is_some()
            && (completed.is_multiple_of(PLANNER_CHECKPOINT_INTERVAL)
                || completed == target_updates)
        {
            let dataset = dataset.ok_or_else(|| {
                anyhow::anyhow!("Planner checkpoint output needs a pinned split identity")
            })?;
            write_planner_checkpoint(
                args.checkpoint_state.as_deref().unwrap(),
                PlannerCheckpointContext {
                    args,
                    seed,
                    dataset,
                    planned_updates,
                },
                completed,
                &model,
                &optimizer,
            )?;
        }
    }
    let end = planner_mean_loss(&model, mazes, &train_device)?;
    Ok((model.valid(), (start, end)))
}

fn validate_planner_checkpoint(
    metadata: &NoesisTrainingCheckpointMetadata,
    args: &Args,
    seed: u64,
    dataset: &PlannerOnlyDatasetIdentity,
    planned_updates: usize,
) -> Result<()> {
    ensure!(
        metadata.trainer_id == PLANNER_TRAINER_ID
            && metadata.trainer_revision == PLANNER_TRAINER_REVISION
            && metadata.architecture_id == MODULAR_NOESIS_ARCHITECTURE_ID
            && metadata.architecture_revision == MODULAR_NOESIS_ARTIFACT_VERSION.to_string()
            && metadata.role == "planner"
            && metadata.seed == seed
            && metadata.max_epochs == args.epochs as u32
            && metadata.train_instances == dataset.train_mazes as u32
            && metadata.learning_rate_bits == args.learning_rate.to_bits()
            && metadata.dataset_sha256 == dataset.dataset_sha256
            && metadata.train_split_sha256 == dataset.train_sha256
            && metadata.validation_split_sha256 == dataset.validation_sha256
            && metadata.test_split_sha256 == dataset.test_sha256
            && metadata.planned_updates as usize == planned_updates,
        "Planner checkpoint does not match the pinned training job"
    );
    Ok(())
}

fn write_planner_checkpoint(
    path: &Path,
    context: PlannerCheckpointContext<'_>,
    completed_updates: usize,
    model: &ModularNoesisModel,
    optimizer: &burn::optim::ModuleOptimizer,
) -> Result<()> {
    let PlannerCheckpointContext {
        args,
        seed,
        dataset,
        planned_updates,
    } = context;
    let model_state = model.clone().into_record().into_bytes()?.to_vec();
    let optimizer_state = optimizer.clone().into_bytes()?.to_vec();
    let metadata = NoesisTrainingCheckpointMetadata {
        format_version: CHECKPOINT_FORMAT_VERSION,
        trainer_id: PLANNER_TRAINER_ID.into(),
        trainer_revision: PLANNER_TRAINER_REVISION.into(),
        architecture_id: MODULAR_NOESIS_ARCHITECTURE_ID.into(),
        architecture_revision: MODULAR_NOESIS_ARTIFACT_VERSION.to_string(),
        role: "planner".into(),
        seed,
        max_epochs: args.epochs as u32,
        train_instances: dataset.train_mazes as u32,
        learning_rate_bits: args.learning_rate.to_bits(),
        dataset_sha256: dataset.dataset_sha256.clone(),
        train_split_sha256: dataset.train_sha256.clone(),
        validation_split_sha256: dataset.validation_sha256.clone(),
        test_split_sha256: dataset.test_sha256.clone(),
        teacher_model_sha256: None,
        pair_run_sha256: None,
        completed_updates: completed_updates as u32,
        planned_updates: planned_updates as u32,
        model_state_sha256: sha256_hex(&model_state),
        optimizer_state_sha256: sha256_hex(&optimizer_state),
    };
    validate_planner_checkpoint(&metadata, args, seed, dataset, planned_updates)?;
    let bytes = encode_noesis_training_checkpoint(&metadata, &model_state, &optimizer_state)?;
    atomic_write_planner_checkpoint(path, &bytes)
}

fn read_planner_checkpoint(
    path: &Path,
) -> Result<cogfabric_jev_model::training_checkpoint::DecodedNoesisTrainingCheckpoint> {
    let metadata = fs::symlink_metadata(path)?;
    ensure!(
        metadata.is_file()
            && !metadata.file_type().is_symlink()
            && metadata.len() > 0
            && metadata.len() <= MAX_CHECKPOINT_STATE_BYTES as u64,
        "Planner checkpoint file is outside its bounds"
    );
    let mut file = fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW)
        .open(path)?;
    let mut bytes = Vec::with_capacity(metadata.len() as usize);
    file.read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() as u64 == metadata.len(),
        "Planner checkpoint changed while it was read"
    );
    decode_noesis_training_checkpoint(&bytes)
}

fn atomic_write_planner_checkpoint(path: &Path, bytes: &[u8]) -> Result<()> {
    ensure!(
        !bytes.is_empty() && bytes.len() <= MAX_CHECKPOINT_STATE_BYTES,
        "Planner checkpoint exceeds its byte limit"
    );
    let parent = path
        .parent()
        .ok_or_else(|| anyhow::anyhow!("Planner checkpoint path has no parent"))?;
    fs::create_dir_all(parent)?;
    let parent_metadata = fs::symlink_metadata(parent)?;
    ensure!(
        parent_metadata.is_dir() && !parent_metadata.file_type().is_symlink(),
        "Planner checkpoint parent must be a real directory"
    );
    if let Ok(existing) = fs::symlink_metadata(path) {
        ensure!(
            existing.is_file() && !existing.file_type().is_symlink(),
            "Planner checkpoint destination must be a regular file"
        );
    }
    let temporary = path.with_extension(format!("tmp-{}", std::process::id()));
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&temporary)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    fs::rename(&temporary, path)?;
    fs::File::open(parent)?.sync_all()?;
    Ok(())
}

fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    format!("{:x}", Sha256::digest(bytes))
}

fn train_reflector(
    args: &Args,
    seed: u64,
    mazes: &[Maze],
    device: &Device,
) -> Result<(ModularNoesisModel, (f64, f64))> {
    let train_device = device.clone().autodiff();
    train_device.seed(seed ^ 0x0052_4546_4c45_4354);
    let mut model = new_model(NoesisMechanism::Reflector, &train_device)?;
    let start = reflector_mean_loss(&model, mazes, &train_device)?;
    let ce = CrossEntropyLossConfig::new().init(&train_device);
    let bce = BinaryCrossEntropyLossConfig::new()
        .with_logits(true)
        .init(&train_device);
    let mut optimizer = AdamConfig::new().init();
    for _ in 0..args.epochs {
        for maze in mazes {
            for candidate in reflector_candidates(maze) {
                let loss =
                    reflector_episode_loss(&model, maze, &candidate, &ce, &bce, &train_device)?;
                let gradients = GradientsParams::from_grads(loss.backward(), &model);
                model = optimizer.step(args.learning_rate, model, gradients);
            }
        }
    }
    let end = reflector_mean_loss(&model, mazes, &train_device)?;
    ensure!(!mazes.is_empty(), "empty Reflector training split");
    Ok((model.valid(), (start, end)))
}

fn train_reflector_with_checkpoint(
    args: &Args,
    seed: u64,
    mazes: &[Maze],
    dataset: &PlannerOnlyDatasetIdentity,
    device: &Device,
    stop_after_updates: Option<usize>,
) -> Result<(ModularNoesisModel, (f64, f64))> {
    ensure!(!mazes.is_empty(), "Reflector training split is empty");
    let planned_updates = args
        .epochs
        .checked_mul(mazes.len())
        .and_then(|updates| updates.checked_mul(4))
        .ok_or_else(|| anyhow::anyhow!("Reflector optimizer update count overflow"))?;
    let target_updates = stop_after_updates.unwrap_or(planned_updates);
    ensure!(
        target_updates <= planned_updates && planned_updates <= 20_000,
        "Reflector training update count exceeds its bound"
    );
    let train_device = device.clone().autodiff();
    train_device.seed(seed ^ 0x0052_4546_4c45_4354);
    let mut model = new_model(NoesisMechanism::Reflector, &train_device)?;
    let ce = CrossEntropyLossConfig::new().init(&train_device);
    let bce = BinaryCrossEntropyLossConfig::new()
        .with_logits(true)
        .init(&train_device);
    let mut optimizer = AdamConfig::new().init();
    let mut completed_updates = 0usize;
    if let Some(resume_path) = &args.resume_state {
        let checkpoint = read_planner_checkpoint(resume_path)?;
        validate_reflector_checkpoint(&checkpoint.metadata, args, seed, dataset, planned_updates)?;
        model = model.try_load_record(ModuleRecord::from_bytes(Bytes::from_bytes_vec(
            checkpoint.model_state,
        ))?)?;
        optimizer = optimizer.from_bytes(Bytes::from_bytes_vec(checkpoint.optimizer_state))?;
        completed_updates = checkpoint.metadata.completed_updates as usize;
    }
    ensure!(
        completed_updates <= target_updates,
        "Reflector checkpoint is past the requested update limit"
    );
    let start = reflector_mean_loss(&model, mazes, &train_device)?;
    for update in completed_updates..target_updates {
        let maze = &mazes[(update / 4) % mazes.len()];
        let candidates = reflector_candidates(maze);
        let candidate = candidates
            .get(update % 4)
            .ok_or_else(|| anyhow::anyhow!("Reflector candidate schedule is incomplete"))?;
        let loss = reflector_episode_loss(&model, maze, candidate, &ce, &bce, &train_device)?;
        ensure!(
            loss.clone().into_scalar::<f32>().is_finite(),
            "non-finite Reflector training loss"
        );
        let gradients = GradientsParams::from_grads(loss.backward(), &model);
        model = optimizer.step(args.learning_rate, model, gradients);
        let completed = update + 1;
        if args.checkpoint_state.is_some()
            && (completed.is_multiple_of(PLANNER_CHECKPOINT_INTERVAL)
                || completed == target_updates)
        {
            write_reflector_checkpoint(
                args.checkpoint_state.as_deref().unwrap(),
                ReflectorCheckpointContext {
                    args,
                    seed,
                    dataset,
                    planned_updates,
                },
                completed,
                &model,
                &optimizer,
            )?;
        }
    }
    let end = reflector_mean_loss(&model, mazes, &train_device)?;
    Ok((model.valid(), (start, end)))
}

fn validate_reflector_checkpoint(
    metadata: &NoesisTrainingCheckpointMetadata,
    args: &Args,
    seed: u64,
    dataset: &PlannerOnlyDatasetIdentity,
    planned_updates: usize,
) -> Result<()> {
    ensure!(
        metadata.trainer_id == REFLECTOR_TRAINER_ID
            && metadata.trainer_revision == REFLECTOR_TRAINER_REVISION
            && metadata.architecture_id == MODULAR_NOESIS_ARCHITECTURE_ID
            && metadata.architecture_revision == MODULAR_NOESIS_ARTIFACT_VERSION.to_string()
            && metadata.role == "reflector"
            && metadata.seed == seed
            && metadata.max_epochs == args.epochs as u32
            && metadata.train_instances == (dataset.train_mazes * 4) as u32
            && metadata.learning_rate_bits == args.learning_rate.to_bits()
            && metadata.dataset_sha256 == dataset.dataset_sha256
            && metadata.train_split_sha256 == dataset.train_sha256
            && metadata.validation_split_sha256 == dataset.validation_sha256
            && metadata.test_split_sha256 == dataset.test_sha256
            && metadata.planned_updates as usize == planned_updates,
        "Reflector checkpoint does not match the pinned training job"
    );
    Ok(())
}

fn write_reflector_checkpoint(
    path: &Path,
    context: ReflectorCheckpointContext<'_>,
    completed_updates: usize,
    model: &ModularNoesisModel,
    optimizer: &burn::optim::ModuleOptimizer,
) -> Result<()> {
    let ReflectorCheckpointContext {
        args,
        seed,
        dataset,
        planned_updates,
    } = context;
    let model_state = model.clone().into_record().into_bytes()?.to_vec();
    let optimizer_state = optimizer.clone().into_bytes()?.to_vec();
    let metadata = NoesisTrainingCheckpointMetadata {
        format_version: CHECKPOINT_FORMAT_VERSION,
        trainer_id: REFLECTOR_TRAINER_ID.into(),
        trainer_revision: REFLECTOR_TRAINER_REVISION.into(),
        architecture_id: MODULAR_NOESIS_ARCHITECTURE_ID.into(),
        architecture_revision: MODULAR_NOESIS_ARTIFACT_VERSION.to_string(),
        role: "reflector".into(),
        seed,
        max_epochs: args.epochs as u32,
        train_instances: (dataset.train_mazes * 4) as u32,
        learning_rate_bits: args.learning_rate.to_bits(),
        dataset_sha256: dataset.dataset_sha256.clone(),
        train_split_sha256: dataset.train_sha256.clone(),
        validation_split_sha256: dataset.validation_sha256.clone(),
        test_split_sha256: dataset.test_sha256.clone(),
        teacher_model_sha256: None,
        pair_run_sha256: None,
        completed_updates: completed_updates as u32,
        planned_updates: planned_updates as u32,
        model_state_sha256: sha256_hex(&model_state),
        optimizer_state_sha256: sha256_hex(&optimizer_state),
    };
    validate_reflector_checkpoint(&metadata, args, seed, dataset, planned_updates)?;
    let bytes = encode_noesis_training_checkpoint(&metadata, &model_state, &optimizer_state)?;
    atomic_write_planner_checkpoint(path, &bytes)
}

fn planner_episode_loss(
    model: &ModularNoesisModel,
    maze: &Maze,
    ce: &burn::nn::loss::CrossEntropyLoss,
    device: &Device,
) -> Result<Tensor<1>> {
    let mut state = initial_tensors(device);
    let mask = matrix(maze.adjacency.clone(), [CELLS, CELLS], device);
    let peer = Tensor::zeros([CELLS, MESSAGE], device);
    let candidate = Tensor::zeros([CELLS, CANDIDATE], device);
    let mut loss: Option<Tensor<1>> = None;
    for (from, to) in maze
        .route
        .windows(2)
        .map(|w| (w[0], w[1]))
        .chain([(maze.goal, maze.goal)])
    {
        let stage = route_stage(maze, from, &maze.route);
        let observation = matrix(observation(maze, from, stage), [CELLS, OBS], device);
        let out = model.forward_training(ModularNoesisTrainInput {
            observation,
            candidate_features: candidate.clone(),
            attention_mask: mask.clone(),
            peer_message: peer.clone(),
            latent: state.0,
            memory: state.1,
            steps: REASON_STEPS,
        })?;
        state = (out.latent, out.memory);
        let target = if from == to {
            4
        } else {
            direction(from, to).ok_or_else(|| anyhow::anyhow!("route has non-adjacent edge"))?
        };
        let valid = valid_actions(maze, from);
        let logits = mask_action_logits(
            out.candidate_logits.slice([from..from + 1, 0..ACTIONS]),
            &valid,
            device,
        );
        let target = Tensor::<1, Int>::from_data(TensorData::new(vec![target as i32], [1]), device);
        let step_loss = ce.forward(logits, target).mean();
        loss = Some(match loss {
            Some(total) => total + step_loss,
            None => step_loss,
        });
    }
    loss.ok_or_else(|| anyhow::anyhow!("empty Planner route"))
}

fn reflector_episode_loss(
    model: &ModularNoesisModel,
    maze: &Maze,
    candidate: &ReflectTrajectory,
    ce: &burn::nn::loss::CrossEntropyLoss,
    bce: &burn::nn::loss::BinaryCrossEntropyLoss,
    device: &Device,
) -> Result<Tensor<1>> {
    let mut state = initial_tensors(device); // candidates never share state
    let task = waypoint_task(maze);
    let peer = Tensor::zeros([CELLS, MESSAGE], device);
    let mut loss: Option<Tensor<1>> = None;
    for step in &candidate.steps {
        let (input, attention_mask) =
            task.reflector_input(step.position, step.stage, &step.visible_prefix)?;
        let out = model.forward_training(ModularNoesisTrainInput {
            observation: matrix(input.observation_features, [CELLS, OBS], device),
            candidate_features: matrix(input.candidate_features, [CELLS, CANDIDATE], device),
            attention_mask: matrix(
                attention_mask.into_iter().map(f32::from).collect(),
                [CELLS, CELLS],
                device,
            ),
            peer_message: peer.clone(),
            latent: state.0,
            memory: state.1,
            steps: REASON_STEPS,
        })?;
        state = (out.latent, out.memory);
        let control =
            Tensor::<1, Int>::from_data(TensorData::new(vec![step.control as i32], [1]), device);
        let control_loss = ce.forward(out.control_logits, control).mean();
        let mut target = vec![0i32; CELLS];
        if step.diagnosis {
            if let Some(error_cell) = step.error_cell {
                target[error_cell] = 1;
            }
        }
        let diagnosis_target =
            Tensor::<2, Int>::from_data(TensorData::new(target, [CELLS, 1]), device);
        let diagnosis_loss = bce.forward(out.diagnosis_logits, diagnosis_target).mean();
        let step_loss = control_loss + diagnosis_loss * 0.5;
        loss = Some(match loss {
            Some(total) => total + step_loss,
            None => step_loss,
        });
    }
    loss.ok_or_else(|| anyhow::anyhow!("empty Reflector trajectory"))
}

fn planner_mean_loss(model: &ModularNoesisModel, mazes: &[Maze], device: &Device) -> Result<f64> {
    let ce = CrossEntropyLossConfig::new().init(device);
    let total = mazes.iter().try_fold(0.0, |sum, maze| {
        Ok::<_, anyhow::Error>(
            sum + planner_episode_loss(model, maze, &ce, device)?.into_scalar::<f32>() as f64,
        )
    })?;
    Ok(total / mazes.len().max(1) as f64)
}

fn reflector_mean_loss(model: &ModularNoesisModel, mazes: &[Maze], device: &Device) -> Result<f64> {
    let ce = CrossEntropyLossConfig::new().init(device);
    let bce = BinaryCrossEntropyLossConfig::new()
        .with_logits(true)
        .init(device);
    let mut total = 0.0;
    let mut count = 0;
    for maze in mazes {
        for candidate in reflector_candidates(maze) {
            total += reflector_episode_loss(model, maze, &candidate, &ce, &bce, device)?
                .into_scalar::<f32>() as f64;
            count += 1;
        }
    }
    Ok(total / count.max(1) as f64)
}

fn planner_action_accuracy(
    model: &ModularNoesisModel,
    mazes: &[Maze],
    device: &Device,
) -> Result<f64> {
    let mut correct = 0;
    let mut count = 0;
    for maze in mazes {
        let mut state = initial_tensors(device);
        for (from, to) in maze
            .route
            .windows(2)
            .map(|w| (w[0], w[1]))
            .chain([(maze.goal, maze.goal)])
        {
            let logits = planner_step_with_state(
                model,
                maze,
                from,
                route_stage(maze, from, &maze.route),
                &mut state,
                device,
            )?;
            let target = if from == to {
                4
            } else {
                direction(from, to).unwrap()
            };
            correct += usize::from(argmax(&logits) == target);
            count += 1;
        }
    }
    Ok(correct as f64 / count.max(1) as f64)
}

fn planner_rollout_success(
    model: &ModularNoesisModel,
    mazes: &[Maze],
    device: &Device,
) -> Result<f64> {
    let mut solved = 0;
    for maze in mazes {
        let mut state = initial_tensors(device);
        let mut current = maze.start;
        let mut stage = 0;
        let mut visited = HashSet::new();
        visited.insert(current);
        for _ in 0..HORIZON {
            let logits = planner_step_with_state(model, maze, current, stage, &mut state, device)?;
            let action = argmax(&logits);
            if action == 4 {
                break;
            }
            let Some(next) = move_in_direction(current, action) else {
                break;
            };
            if !maze.active[next] || maze.walls[next] || !visited.insert(next) {
                break;
            }
            current = next;
            if stage == 0 && current == maze.waypoint_a {
                stage = 1;
            } else if stage == 1 && current == maze.waypoint_b {
                stage = 2;
            } else if stage == 2 && current == maze.goal {
                stage = 3;
            }
            if stage == 3 {
                break;
            }
        }
        solved += usize::from(current == maze.goal && stage == 3);
    }
    Ok(solved as f64 / mazes.len().max(1) as f64)
}

fn planner_step_with_state(
    model: &ModularNoesisModel,
    maze: &Maze,
    current: usize,
    stage: usize,
    state: &mut (Tensor<2>, Tensor<2>),
    device: &Device,
) -> Result<Vec<f32>> {
    let out = model.forward_training(ModularNoesisTrainInput {
        observation: matrix(observation(maze, current, stage), [CELLS, OBS], device),
        candidate_features: Tensor::zeros([CELLS, CANDIDATE], device),
        attention_mask: matrix(maze.adjacency.clone(), [CELLS, CELLS], device),
        peer_message: Tensor::zeros([CELLS, MESSAGE], device),
        latent: state.0.clone(),
        memory: state.1.clone(),
        steps: REASON_STEPS,
    })?;
    state.0 = out.latent;
    state.1 = out.memory;
    let valid = valid_actions(maze, current);
    let mut logits = out.candidate_logits.into_data().as_slice::<f32>()?
        [current * ACTIONS..(current + 1) * ACTIONS]
        .to_vec();
    for (action, value) in logits.iter_mut().enumerate() {
        if !valid.contains(&action) {
            *value = -10_000.0;
        }
    }
    Ok(logits)
}

struct ReflectMetrics {
    step_accuracy: f64,
    step_majority_accuracy: f64,
    step_macro_recall: f64,
    terminal_accuracy: f64,
    uniform_random_terminal_accuracy: f64,
    terminal_action_recall: Vec<f64>,
    diagnosis_recall: f64,
    diagnosis_precision: f64,
    selection_success: f64,
    shortest_verified_selection_success: f64,
    random_selection_success: f64,
    oracle_ceiling: f64,
    unique_proposals: usize,
    proposal_success_rate: f64,
    source_counts: Vec<(String, usize)>,
}

fn evaluate_reflector(
    model: &ModularNoesisModel,
    mazes: &[Maze],
    device: &Device,
    seed: u64,
) -> Result<ReflectMetrics> {
    let mut correct = 0;
    let mut count = 0;
    let mut action_counts = [0usize; CONTROL];
    let mut action_hits = [0usize; CONTROL];
    let mut terminal_correct = 0;
    let mut terminal_count = 0;
    let mut terminal_counts = [0usize; CONTROL];
    let mut terminal_hits = [0usize; CONTROL];
    let mut diagnosis_tp = 0;
    let mut diagnosis_fp = 0;
    let mut diagnosis_fn = 0;
    let mut selection = 0;
    let mut shortest_verified_selection = 0;
    let mut random_selection = 0;
    let mut oracle = 0;
    let mut proposal_successes = 0;
    let mut unique = HashSet::new();
    let mut sources = std::collections::BTreeMap::<String, usize>::new();
    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0x4556_414c);
    for (task_index, maze) in mazes.iter().enumerate() {
        let candidates = reflector_candidates(maze);
        let task = waypoint_task(maze);
        let mut scores = Vec::new();
        for candidate in &candidates {
            *sources.entry(candidate.source.to_string()).or_default() += 1;
            let proposal = candidate
                .steps
                .last()
                .map(|step| step.visible_prefix.clone())
                .unwrap_or_default();
            unique.insert((task_index, proposal));
            proposal_successes += usize::from(candidate.success);
            let mut state = initial_tensors(device); // reset for each proposal
            let mut last_control_logits = vec![0.0; CONTROL];
            for (step_index, step) in candidate.steps.iter().enumerate() {
                let (encoded, attention_mask) =
                    task.reflector_input(step.position, step.stage, &step.visible_prefix)?;
                let input = ModularNoesisTrainInput {
                    observation: matrix(encoded.observation_features, [CELLS, OBS], device),
                    candidate_features: matrix(
                        encoded.candidate_features,
                        [CELLS, CANDIDATE],
                        device,
                    ),
                    attention_mask: matrix(
                        attention_mask.into_iter().map(f32::from).collect(),
                        [CELLS, CELLS],
                        device,
                    ),
                    peer_message: Tensor::zeros([CELLS, MESSAGE], device),
                    latent: state.0,
                    memory: state.1,
                    steps: REASON_STEPS,
                };
                let out = model.forward_training(input)?;
                state = (out.latent.clone(), out.memory.clone());
                let control = out
                    .control_logits
                    .clone()
                    .into_data()
                    .as_slice::<f32>()?
                    .to_vec();
                let predicted_control = argmax(&control);
                correct += usize::from(predicted_control == step.control);
                count += 1;
                action_counts[step.control] += 1;
                action_hits[step.control] += usize::from(predicted_control == step.control);
                if step_index + 1 == candidate.steps.len() {
                    terminal_correct += usize::from(predicted_control == step.control);
                    terminal_count += 1;
                    terminal_counts[step.control] += 1;
                    terminal_hits[step.control] += usize::from(predicted_control == step.control);
                    last_control_logits = control;
                }
                let diagnosis_data = out.diagnosis_logits.clone().into_data();
                let diagnosis_scores = diagnosis_data.as_slice::<f32>()?;
                let predicted_cells = diagnosis_scores
                    .iter()
                    .enumerate()
                    .filter(|(_, score)| **score >= 0.0)
                    .map(|(cell, _)| cell)
                    .collect::<Vec<_>>();
                if step.diagnosis {
                    if step
                        .error_cell
                        .is_some_and(|cell| predicted_cells.contains(&cell))
                    {
                        diagnosis_tp += 1;
                    } else {
                        diagnosis_fn += 1;
                    }
                    diagnosis_fp += predicted_cells
                        .iter()
                        .filter(|cell| Some(**cell) != step.error_cell)
                        .count();
                } else if !predicted_cells.is_empty() {
                    diagnosis_fp += predicted_cells.len();
                }
            }
            let terminate = softmax_probability(&last_control_logits, 4);
            scores.push((
                terminate,
                candidate.success,
                candidate.source,
                candidate.steps.len(),
            ));
        }
        let best = scores.iter().max_by(|a, b| a.0.total_cmp(&b.0)).unwrap();
        selection += usize::from(best.1);
        shortest_verified_selection += usize::from(
            scores
                .iter()
                .filter(|score| score.1)
                .min_by_key(|score| score.3)
                .is_some(),
        );
        let random = rng.next_u32() as usize % scores.len();
        random_selection += usize::from(scores[random].1);
        oracle += usize::from(scores.iter().any(|score| score.1));
    }
    let candidates_count: usize = sources.values().sum();
    let present_classes = action_counts
        .iter()
        .filter(|count| **count > 0)
        .count()
        .max(1);
    Ok(ReflectMetrics {
        step_accuracy: correct as f64 / count.max(1) as f64,
        step_majority_accuracy: action_counts.iter().copied().max().unwrap_or(0) as f64
            / count.max(1) as f64,
        step_macro_recall: (0..CONTROL)
            .filter(|action| action_counts[*action] > 0)
            .map(|action| action_hits[action] as f64 / action_counts[action] as f64)
            .sum::<f64>()
            / present_classes as f64,
        terminal_accuracy: terminal_correct as f64 / terminal_count.max(1) as f64,
        uniform_random_terminal_accuracy: 0.25,
        terminal_action_recall: (0..CONTROL)
            .map(|action| terminal_hits[action] as f64 / terminal_counts[action].max(1) as f64)
            .collect(),
        diagnosis_recall: diagnosis_tp as f64 / (diagnosis_tp + diagnosis_fn).max(1) as f64,
        diagnosis_precision: diagnosis_tp as f64 / (diagnosis_tp + diagnosis_fp).max(1) as f64,
        selection_success: selection as f64 / mazes.len().max(1) as f64,
        shortest_verified_selection_success: shortest_verified_selection as f64
            / mazes.len().max(1) as f64,
        random_selection_success: random_selection as f64 / mazes.len().max(1) as f64,
        oracle_ceiling: oracle as f64 / mazes.len().max(1) as f64,
        unique_proposals: unique.len(),
        proposal_success_rate: proposal_successes as f64 / candidates_count.max(1) as f64,
        source_counts: sources.into_iter().collect(),
    })
}

fn reflector_terminal_accuracy(
    model: &ModularNoesisModel,
    mazes: &[Maze],
    device: &Device,
) -> Result<f64> {
    let mut correct = 0;
    let mut count = 0;
    for maze in mazes {
        let task = waypoint_task(maze);
        for candidate in reflector_candidates(maze) {
            let lossless = candidate.steps.last().unwrap();
            let mut state = initial_tensors(device);
            let mut last_logits = Vec::new();
            for step in &candidate.steps {
                let (encoded, attention_mask) =
                    task.reflector_input(step.position, step.stage, &step.visible_prefix)?;
                let out = model.forward_training(ModularNoesisTrainInput {
                    observation: matrix(encoded.observation_features, [CELLS, OBS], device),
                    candidate_features: matrix(
                        encoded.candidate_features,
                        [CELLS, CANDIDATE],
                        device,
                    ),
                    attention_mask: matrix(
                        attention_mask.into_iter().map(f32::from).collect(),
                        [CELLS, CELLS],
                        device,
                    ),
                    peer_message: Tensor::zeros([CELLS, MESSAGE], device),
                    latent: state.0,
                    memory: state.1,
                    steps: REASON_STEPS,
                })?;
                state = (out.latent, out.memory);
                last_logits = out.control_logits.into_data().as_slice::<f32>()?.to_vec();
            }
            correct += usize::from(argmax(&last_logits) == lossless.control);
            count += 1;
        }
    }
    Ok(correct as f64 / count.max(1) as f64)
}

fn reflector_candidates(maze: &Maze) -> Vec<ReflectTrajectory> {
    let mut candidates = Vec::new();
    candidates.push(trajectory_for_path(
        maze,
        maze.route.clone(),
        "oracle_success",
        false,
    ));
    let prefix_len = (maze.route.len() / 2).max(2).min(maze.route.len() - 1);
    candidates.push(trajectory_for_path(
        maze,
        maze.route[..=prefix_len].to_vec(),
        "incomplete",
        false,
    ));
    let mut loop_path = maze.route[..=prefix_len].to_vec();
    loop_path.push(maze.route[prefix_len - 1]);
    candidates.push(trajectory_for_path(maze, loop_path, "loop", true));
    let from = maze.route[prefix_len - 1];
    let invalid_to = (0..CELLS)
        .find(|cell| maze.active[*cell] && maze.walls[*cell])
        .unwrap_or(maze.route[0]);
    let mut invalid_path = maze.route[..prefix_len].to_vec();
    invalid_path.push(invalid_to);
    let invalid_index = invalid_path.len() - 1;
    candidates.push(trajectory_for_path_with_invalid(
        maze,
        invalid_path,
        "invalid",
        from,
        invalid_to,
        invalid_index,
    ));
    candidates
}

fn trajectory_for_path(
    maze: &Maze,
    path: Vec<usize>,
    source: &'static str,
    force_loop: bool,
) -> ReflectTrajectory {
    let mut steps = Vec::new();
    let mut seen = HashSet::new();
    let mut stage = 0;
    seen.insert(path[0]);
    for (index, position) in path.iter().copied().enumerate() {
        if index > 0 && !force_loop && position == maze.goal && stage == 2 {
            steps.push(reflect_step(
                position,
                stage,
                &path[..=index],
                None,
                4,
                false,
            ));
            return ReflectTrajectory {
                steps,
                success: true,
                source,
            };
        }
        if index > 0 && force_loop && !seen.insert(position) {
            steps.push(reflect_step(
                position,
                stage,
                &path[..=index],
                Some(position),
                3,
                true,
            ));
            return ReflectTrajectory {
                steps,
                success: false,
                source,
            };
        }
        if stage == 0 && position == maze.waypoint_a {
            stage = 1;
        } else if stage == 1 && position == maze.waypoint_b {
            stage = 2;
        }
        if index + 1 == path.len() {
            steps.push(reflect_step(
                position,
                stage,
                &path[..=index],
                None,
                2,
                false,
            ));
        } else {
            steps.push(reflect_step(
                position,
                stage,
                &path[..=index],
                None,
                0,
                false,
            ));
        }
    }
    ReflectTrajectory {
        steps,
        success: false,
        source,
    }
}

fn trajectory_for_path_with_invalid(
    maze: &Maze,
    path: Vec<usize>,
    source: &'static str,
    _from: usize,
    invalid_to: usize,
    invalid_index: usize,
) -> ReflectTrajectory {
    let mut steps = Vec::new();
    let mut stage = 0;
    for (index, position) in path.iter().copied().enumerate() {
        if stage == 0 && position == maze.waypoint_a {
            stage = 1;
        } else if stage == 1 && position == maze.waypoint_b {
            stage = 2;
        }
        let is_error = index == invalid_index;
        steps.push(reflect_step(
            position,
            stage,
            &path[..=index],
            is_error.then_some(invalid_to),
            usize::from(is_error),
            is_error,
        ));
        if is_error {
            break;
        }
    }
    ReflectTrajectory {
        steps,
        success: false,
        source,
    }
}

fn reflect_step(
    position: usize,
    stage: usize,
    visible_prefix: &[usize],
    error_cell: Option<usize>,
    control: usize,
    diagnosis: bool,
) -> ReflectStep {
    ReflectStep {
        position,
        stage,
        visible_prefix: visible_prefix.to_vec(),
        error_cell,
        control,
        diagnosis,
    }
}

fn waypoint_task(maze: &Maze) -> cogfabric_jev_model::waypoint6x6_schema::Waypoint6x6Task {
    cogfabric_jev_model::waypoint6x6_schema::Waypoint6x6Task {
        walls: maze.walls.clone(),
        start: maze.start,
        waypoint_a: maze.waypoint_a,
        waypoint_b: maze.waypoint_b,
        goal: maze.goal,
    }
}

fn make_split(count: usize, seed: u64, salt: u64) -> Vec<Maze> {
    (0..count)
        .map(|index| make_maze(seed ^ salt, index as u64))
        .collect()
}

fn make_maze(seed: u64, index: u64) -> Maze {
    let mut rng = ChaCha8Rng::seed_from_u64(derive_seed(seed, index));
    loop {
        let mut walls = (0..CELLS)
            .map(|_| rng.next_u32() % 5 == 0)
            .collect::<Vec<_>>();
        let active = vec![true; CELLS];
        let start = rng.next_u32() as usize % CELLS;
        let goal = rng.next_u32() as usize % CELLS;
        if start == goal {
            continue;
        }
        walls[start] = false;
        walls[goal] = false;
        if let Some(route) = shortest_path(&walls, start, goal) {
            if route.len() >= 7 {
                let a = route[route.len() / 3];
                let b = route[2 * route.len() / 3];
                if a != start && b != goal && a != b {
                    let adjacency = adjacency(&walls, &active);
                    let maze = Maze {
                        active,
                        walls,
                        start,
                        waypoint_a: a,
                        waypoint_b: b,
                        goal,
                        route,
                        adjacency,
                    };
                    debug_assert!(maze.route.iter().all(|cell| !maze.walls[*cell]));
                    return maze;
                }
            }
        }
    }
}

fn shortest_path(walls: &[bool], start: usize, goal: usize) -> Option<Vec<usize>> {
    let mut parent = vec![usize::MAX; CELLS];
    let mut queue = std::collections::VecDeque::from([start]);
    parent[start] = start;
    while let Some(node) = queue.pop_front() {
        if node == goal {
            break;
        }
        for (next, _) in neighbors(node) {
            if !walls[next] && parent[next] == usize::MAX {
                parent[next] = node;
                queue.push_back(next);
            }
        }
    }
    if parent[goal] == usize::MAX {
        return None;
    }
    let mut route = vec![goal];
    let mut node = goal;
    while node != start {
        node = parent[node];
        route.push(node);
    }
    route.reverse();
    Some(route)
}

fn observation(maze: &Maze, current: usize, stage: usize) -> Vec<f32> {
    let mut values = vec![0.0; CELLS * OBS];
    for cell in 0..CELLS {
        let base = cell * OBS;
        values[base] = f32::from(maze.active[cell]);
        values[base + 1] = f32::from(maze.walls[cell]);
        values[base + 2] = f32::from(cell == maze.start);
        values[base + 3] = f32::from(cell == maze.waypoint_a);
        values[base + 4] = f32::from(cell == maze.waypoint_b);
        values[base + 5] = f32::from(cell == maze.goal);
        values[base + 6] = f32::from(cell == current);
        values[base + 7] = f32::from(stage == 0);
        values[base + 8] = f32::from(stage == 1);
        values[base + 9] = f32::from(stage == 2);
    }
    values
}

fn route_stage(maze: &Maze, cell: usize, route: &[usize]) -> usize {
    let through = route
        .iter()
        .take_while(|node| **node != cell)
        .copied()
        .collect::<Vec<_>>();
    if through.contains(&maze.waypoint_b) {
        2
    } else if through.contains(&maze.waypoint_a) {
        1
    } else {
        0
    }
}

fn adjacency(walls: &[bool], active: &[bool]) -> Vec<f32> {
    let mut result = vec![0.0; CELLS * CELLS];
    for cell in 0..CELLS {
        result[cell * CELLS + cell] = 1.0;
        if !active[cell] || walls[cell] {
            continue;
        }
        for (next, _) in neighbors(cell) {
            if active[next] && !walls[next] {
                result[cell * CELLS + next] = 1.0;
            }
        }
    }
    result
}

fn neighbors(cell: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let row = cell / SIDE;
    let col = cell % SIDE;
    if row > 0 {
        out.push((cell - SIDE, 0));
    }
    if col + 1 < SIDE {
        out.push((cell + 1, 1));
    }
    if row + 1 < SIDE {
        out.push((cell + SIDE, 2));
    }
    if col > 0 {
        out.push((cell - 1, 3));
    }
    out
}

fn move_in_direction(cell: usize, action: usize) -> Option<usize> {
    neighbors(cell)
        .into_iter()
        .find(|(_, direction)| *direction == action)
        .map(|(next, _)| next)
}

fn direction(from: usize, to: usize) -> Option<usize> {
    neighbors(from)
        .into_iter()
        .find(|(next, _)| *next == to)
        .map(|(_, action)| action)
}

fn valid_actions(maze: &Maze, cell: usize) -> Vec<usize> {
    let mut actions = neighbors(cell)
        .into_iter()
        .filter(|(next, _)| maze.active[*next] && !maze.walls[*next])
        .map(|(_, action)| action)
        .collect::<Vec<_>>();
    if cell == maze.goal {
        actions.push(4);
    }
    if actions.is_empty() {
        actions.push(4);
    }
    actions
}

fn mask_action_logits(logits: Tensor<2>, valid: &[usize], device: &Device) -> Tensor<2> {
    let mask = (0..ACTIONS)
        .map(|action| {
            if valid.contains(&action) {
                0.0
            } else {
                -10_000.0
            }
        })
        .collect::<Vec<_>>();
    logits + Tensor::from_data(TensorData::new(mask, [1, ACTIONS]), device)
}

fn initial_tensors(device: &Device) -> (Tensor<2>, Tensor<2>) {
    (
        Tensor::zeros([CELLS, HIDDEN], device),
        Tensor::zeros([1, HIDDEN], device),
    )
}

fn matrix(values: Vec<f32>, shape: [usize; 2], device: &Device) -> Tensor<2> {
    Tensor::from_data(TensorData::new(values, shape), device)
}

fn argmax(values: &[f32]) -> usize {
    values
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(index, _)| index)
        .unwrap_or(0)
}

fn softmax_probability(values: &[f32], index: usize) -> f32 {
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let denominator = values.iter().map(|value| (*value - max).exp()).sum::<f32>();
    (values[index] - max).exp() / denominator.max(1.0e-8)
}

fn derive_seed(seed: u64, index: u64) -> u64 {
    let mut value = seed ^ index.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    value ^= value >> 30;
    value = value.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value ^= value >> 27;
    value = value.wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

fn splits_disjoint(train: &[Maze], validation: &[Maze], test: &[Maze]) -> bool {
    let key = |maze: &Maze| {
        (
            maze.start,
            maze.waypoint_a,
            maze.waypoint_b,
            maze.goal,
            maze.walls.clone(),
        )
    };
    let train = train.iter().map(key).collect::<HashSet<_>>();
    let validation = validation.iter().map(key).collect::<HashSet<_>>();
    let test = test.iter().map(key).collect::<HashSet<_>>();
    train.is_disjoint(&validation) && train.is_disjoint(&test) && validation.is_disjoint(&test)
}

fn manifest(
    model: &ModularNoesisModel,
    role: NoesisMechanism,
    seed: u64,
    epochs: usize,
) -> Result<ModularNoesisManifest> {
    ensure!(model.parameter_count() > 0, "empty model");
    let bytes = checkpoint_bytes(model)?;
    let mut manifest = ModularNoesisManifest::for_model(
        format!(
            "noesis.role-objectives.{}.seed-{seed}",
            role.canonical_name()
        ),
        role,
        model,
        epochs as u64,
        &bytes,
    );
    if role == NoesisMechanism::Planner {
        manifest.task_schema_id =
            Some(cogfabric_jev_model::waypoint6x6_schema::WAYPOINT6X6_PLANNER_SCHEMA_ID.into());
    } else if role == NoesisMechanism::Reflector {
        manifest.task_schema_id =
            Some(cogfabric_jev_model::waypoint6x6_schema::WAYPOINT6X6_REFLECTOR_SCHEMA_ID.into());
    }
    Ok(manifest)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static FLEX_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn planner_only_mode_emits_one_schema_pinned_artifact_and_split_hashes() {
        let _guard = FLEX_TEST_LOCK.lock().unwrap();
        use cogfabric_jev_model::{
            modular_noesis::{decode_artifact_bundle, LoadedModularNoesis},
            waypoint6x6_schema::WAYPOINT6X6_PLANNER_SCHEMA_ID,
        };

        let directory =
            std::env::temp_dir().join(format!("jev-planner-only-{}", uuid::Uuid::new_v4()));
        fs::create_dir(&directory).unwrap();
        let artifacts_dir = directory.join("artifacts");
        fs::create_dir(&artifacts_dir).unwrap();
        let args = Args {
            seeds: vec![17],
            train_mazes: 16,
            validation_mazes: 8,
            test_mazes: 8,
            epochs: 1,
            learning_rate: 0.001,
            checkpoint_state: None,
            resume_state: None,
            expected_dataset_sha256: None,
            expected_train_split_sha256: None,
            expected_validation_split_sha256: None,
            expected_test_split_sha256: None,
            report: directory.join("report.json"),
            artifacts_dir: Some(artifacts_dir.clone()),
            planner_only: true,
            reflector_only: false,
            prepare_only: false,
            describe: false,
            describe_reflector: false,
        };

        let report = run_planner_only(&args, 17, &Device::flex()).unwrap();
        let artifact = report.artifact.as_ref().unwrap();
        let bundle = fs::read(&artifact.path).unwrap();
        let (manifest_bytes, checkpoint) = decode_artifact_bundle(&bundle).unwrap();
        let loaded =
            LoadedModularNoesis::load_bytes(&manifest_bytes, &checkpoint, Device::flex()).unwrap();

        assert_eq!(
            report.experiment,
            "jev_noesis_waypoint_planner_single_role_v1"
        );
        assert_eq!(report.capability, "waypoint.plan");
        assert_eq!(report.optimizer_updates, 16);
        assert_eq!(report.parameter_count, 16_564);
        assert_eq!(artifact.role, "planner");
        assert_eq!(
            artifact.task_schema_id.as_deref(),
            Some(WAYPOINT6X6_PLANNER_SCHEMA_ID)
        );
        assert_eq!(
            loaded.manifest.task_schema_id.as_deref(),
            Some(WAYPOINT6X6_PLANNER_SCHEMA_ID)
        );
        assert_eq!(loaded.manifest.training_steps, 16);
        assert_eq!(report.dataset.train_mazes, 16);
        assert_eq!(report.dataset.validation_mazes, 8);
        assert_eq!(report.dataset.test_mazes, 8);
        for hash in [
            &report.dataset.train_sha256,
            &report.dataset.validation_sha256,
            &report.dataset.test_sha256,
            &report.dataset.dataset_sha256,
        ] {
            assert_eq!(hash.len(), 64);
        }
        assert!(!report.evaluator_independent);
        assert_eq!(fs::read_dir(&artifacts_dir).unwrap().count(), 1);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn planner_preparation_is_deterministic_and_does_not_train_or_write_artifacts() {
        let _guard = FLEX_TEST_LOCK.lock().unwrap();
        use cogfabric_jev_model::waypoint6x6_schema::WAYPOINT6X6_PLANNER_SCHEMA_ID;

        let directory =
            std::env::temp_dir().join(format!("jev-planner-preparation-{}", uuid::Uuid::new_v4()));
        fs::create_dir(&directory).unwrap();
        let args = Args {
            seeds: vec![17],
            train_mazes: 16,
            validation_mazes: 8,
            test_mazes: 8,
            epochs: 1,
            learning_rate: 0.001,
            checkpoint_state: None,
            resume_state: None,
            expected_dataset_sha256: None,
            expected_train_split_sha256: None,
            expected_validation_split_sha256: None,
            expected_test_split_sha256: None,
            report: directory.join("prepared.json"),
            artifacts_dir: None,
            planner_only: true,
            reflector_only: false,
            prepare_only: true,
            describe: false,
            describe_reflector: false,
        };

        let first = prepare_planner_only(&args, 17).unwrap();
        let second = prepare_planner_only(&args, 17).unwrap();
        assert_eq!(first.task_schema_id, WAYPOINT6X6_PLANNER_SCHEMA_ID);
        assert_eq!(first.capability, "waypoint.plan");
        assert_eq!(first.optimizer_updates, 16);
        assert_eq!(first.max_optimizer_updates, 16);
        assert_eq!(first.parameter_count, 16_564);
        assert_eq!(
            serde_json::to_value(first).unwrap(),
            serde_json::to_value(second).unwrap()
        );
        assert!(!args.report.exists());
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn paired_waypoint_splits_are_disjoint_and_routes_visit_checkpoints_in_order() {
        let train = make_split(24, 11, 0x0054_5241_494e);
        let validation = make_split(12, 11, 0x0056_414c_4944);
        let test = make_split(12, 11, 0x5445_5354);
        assert!(splits_disjoint(&train, &validation, &test));
        for maze in train.iter().chain(&validation).chain(&test) {
            let a = maze
                .route
                .iter()
                .position(|cell| *cell == maze.waypoint_a)
                .unwrap();
            let b = maze
                .route
                .iter()
                .position(|cell| *cell == maze.waypoint_b)
                .unwrap();
            let goal = maze
                .route
                .iter()
                .position(|cell| *cell == maze.goal)
                .unwrap();
            assert!(a < b && b < goal);
            assert!(maze
                .route
                .iter()
                .all(|cell| maze.active[*cell] && !maze.walls[*cell]));
        }
    }

    #[test]
    fn reflector_has_distinct_evidence_derived_continue_revise_explore_backtrack_and_stop_targets()
    {
        let maze = make_maze(31, 0);
        let candidates = reflector_candidates(&maze);
        let terminal_actions = candidates
            .iter()
            .map(|candidate| candidate.steps.last().unwrap().control)
            .collect::<HashSet<_>>();
        assert_eq!(terminal_actions, HashSet::from([1, 2, 3, 4]));
        assert!(candidates
            .iter()
            .any(|candidate| { candidate.steps.iter().any(|step| step.control == 0) }));
        let invalid = candidates
            .iter()
            .find(|candidate| candidate.source == "invalid")
            .unwrap();
        let terminal = invalid.steps.last().unwrap();
        assert_eq!(terminal.control, 1);
        assert!(terminal.diagnosis);
        assert!(terminal.error_cell.is_some());
        let task = waypoint_task(&maze);
        let (encoded, _) = task
            .reflector_input(terminal.position, terminal.stage, &terminal.visible_prefix)
            .unwrap();
        let error_cell = terminal.error_cell.unwrap();
        assert_eq!(encoded.candidate_features[error_cell * CANDIDATE + 1], 1.0);
        assert_eq!(encoded.observation_features[error_cell * OBS + 1], 1.0); // environment says this cell is a wall
        assert_eq!(encoded.candidate_features[error_cell * CANDIDATE + 2], 1.0);
        // current trajectory location
    }

    #[test]
    fn role_objectives_have_independent_parameters_and_different_supervision() {
        let _guard = FLEX_TEST_LOCK.lock().unwrap();
        let device = Device::flex();
        let planner = new_model(NoesisMechanism::Planner, &device).unwrap();
        let reflector = new_model(NoesisMechanism::Reflector, &device).unwrap();
        let planner_manifest = manifest(&planner, NoesisMechanism::Planner, 7, 1).unwrap();
        let reflector_manifest = manifest(&reflector, NoesisMechanism::Reflector, 7, 1).unwrap();
        assert_eq!(
            planner_manifest.parameter_count,
            reflector_manifest.parameter_count
        );
        assert_ne!(
            planner_manifest.checkpoint_sha256,
            reflector_manifest.checkpoint_sha256
        );
        assert_eq!(
            reflector_manifest.task_schema_id.as_deref(),
            Some(cogfabric_jev_model::waypoint6x6_schema::WAYPOINT6X6_REFLECTOR_SCHEMA_ID)
        );
        let maze = make_maze(47, 0);
        let planner_target = direction(maze.route[0], maze.route[1]).unwrap();
        let reflector_targets = reflector_candidates(&maze)
            .iter()
            .map(|candidate| candidate.steps.last().unwrap().control)
            .collect::<HashSet<_>>();
        assert!(planner_target < ACTIONS - 1);
        assert_eq!(reflector_targets, HashSet::from([1, 2, 3, 4]));
    }

    #[test]
    fn role_artifact_export_is_loadable_hash_pinned_and_never_overwrites() {
        let _guard = FLEX_TEST_LOCK.lock().unwrap();
        let directory =
            std::env::temp_dir().join(format!("cgf-role-objectives-{}", uuid::Uuid::new_v4()));
        fs::create_dir(&directory).unwrap();
        let device = Device::flex();
        let model = new_model(NoesisMechanism::Planner, &device).unwrap();
        let planner_manifest = manifest(&model, NoesisMechanism::Planner, 17, 1).unwrap();
        assert_eq!(
            planner_manifest.task_schema_id.as_deref(),
            Some(cogfabric_jev_model::waypoint6x6_schema::WAYPOINT6X6_PLANNER_SCHEMA_ID)
        );
        let record =
            write_role_artifact(&directory, 17, "planner", &model, &planner_manifest).unwrap();
        let bytes = fs::read(&record.path).unwrap();
        use sha2::{Digest, Sha256};
        assert_eq!(
            record.bundle_sha256,
            format!("{:x}", Sha256::digest(&bytes))
        );
        let (manifest_bytes, checkpoint) =
            cogfabric_jev_model::modular_noesis::decode_artifact_bundle(&bytes).unwrap();
        let loaded = cogfabric_jev_model::modular_noesis::LoadedModularNoesis::load_bytes(
            &manifest_bytes,
            &checkpoint,
            device.clone(),
        )
        .unwrap();
        assert_eq!(loaded.manifest.checkpoint_sha256, record.checkpoint_sha256);
        assert_eq!(loaded.manifest.model_id, planner_manifest.model_id);
        assert!(write_role_artifact(&directory, 17, "planner", &model, &planner_manifest).is_err());

        let reflector = new_model(NoesisMechanism::Reflector, &device).unwrap();
        let reflector_manifest = manifest(&reflector, NoesisMechanism::Reflector, 17, 1).unwrap();
        assert_eq!(
            reflector_manifest.task_schema_id.as_deref(),
            Some(cogfabric_jev_model::waypoint6x6_schema::WAYPOINT6X6_REFLECTOR_SCHEMA_ID)
        );
        let reflector_record =
            write_role_artifact(&directory, 17, "reflector", &reflector, &reflector_manifest)
                .unwrap();
        let reflector_bytes = fs::read(&reflector_record.path).unwrap();
        let (reflector_manifest_bytes, reflector_checkpoint) =
            cogfabric_jev_model::modular_noesis::decode_artifact_bundle(&reflector_bytes).unwrap();
        let loaded_reflector =
            cogfabric_jev_model::modular_noesis::LoadedModularNoesis::load_bytes(
                &reflector_manifest_bytes,
                &reflector_checkpoint,
                device,
            )
            .unwrap();
        assert_eq!(loaded_reflector.mechanism(), NoesisMechanism::Reflector);
        assert_eq!(
            loaded_reflector.manifest.task_schema_id.as_deref(),
            Some(cogfabric_jev_model::waypoint6x6_schema::WAYPOINT6X6_REFLECTOR_SCHEMA_ID)
        );
        assert!(
            write_role_artifact(&directory, 17, "reflector", &reflector, &reflector_manifest)
                .is_err()
        );
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn planner_checkpoint_resume_matches_uninterrupted_updates_and_pins_identity() {
        let _guard = FLEX_TEST_LOCK.lock().unwrap();
        use cogfabric_jev_model::training_checkpoint::decode_noesis_training_checkpoint;

        let directory =
            std::env::temp_dir().join(format!("jev-planner-resume-{}", uuid::Uuid::new_v4()));
        fs::create_dir(&directory).unwrap();
        let checkpoint_path = directory.join("planner.checkpoint");
        let mut args = Args {
            seeds: vec![17],
            train_mazes: 16,
            validation_mazes: 8,
            test_mazes: 8,
            epochs: 1,
            learning_rate: 0.001,
            checkpoint_state: None,
            resume_state: None,
            expected_dataset_sha256: None,
            expected_train_split_sha256: None,
            expected_validation_split_sha256: None,
            expected_test_split_sha256: None,
            report: directory.join("report.json"),
            artifacts_dir: None,
            planner_only: true,
            reflector_only: false,
            prepare_only: false,
            describe: false,
            describe_reflector: false,
        };
        let splits = planner_only_splits(&args, 17).unwrap();
        let uninterrupted = train_planner_with_checkpoint(
            &args,
            17,
            &splits.train,
            Some(&splits.dataset),
            &Device::flex(),
            None,
        )
        .unwrap()
        .0;

        args.checkpoint_state = Some(checkpoint_path.clone());
        let (partial, _) = train_planner_with_checkpoint(
            &args,
            17,
            &splits.train,
            Some(&splits.dataset),
            &Device::flex(),
            Some(8),
        )
        .unwrap();
        assert_eq!(partial.parameter_count(), uninterrupted.parameter_count());
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(
            fs::metadata(&checkpoint_path).unwrap().permissions().mode() & 0o777,
            0o600
        );
        let decoded =
            decode_noesis_training_checkpoint(&fs::read(&checkpoint_path).unwrap()).unwrap();
        assert_eq!(decoded.metadata.completed_updates, 8);
        assert_eq!(
            decoded.metadata.dataset_sha256,
            splits.dataset.dataset_sha256
        );

        args.resume_state = Some(checkpoint_path.clone());
        let (resumed, _) = train_planner_with_checkpoint(
            &args,
            17,
            &splits.train,
            Some(&splits.dataset),
            &Device::flex(),
            None,
        )
        .unwrap();
        let uninterrupted_device = Device::flex();
        let resumed_device = Device::flex();
        let uninterrupted_loss =
            planner_mean_loss(&uninterrupted, &splits.validation, &uninterrupted_device).unwrap();
        let resumed_loss =
            planner_mean_loss(&resumed, &splits.validation, &resumed_device).unwrap();
        assert!(
            (uninterrupted_loss - resumed_loss).abs() < 1.0e-6,
            "resumed Planner loss {resumed_loss} differs from uninterrupted {uninterrupted_loss}"
        );

        let mut changed_dataset = splits.dataset;
        changed_dataset.test_sha256 = "f".repeat(64);
        assert!(
            validate_planner_checkpoint(&decoded.metadata, &args, 17, &changed_dataset, 16,)
                .is_err()
        );
        let symlink_path = directory.join("planner-symlink.checkpoint");
        std::os::unix::fs::symlink(&checkpoint_path, &symlink_path).unwrap();
        assert!(read_planner_checkpoint(&symlink_path).is_err());

        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn reflector_checkpoint_resume_matches_uninterrupted_candidate_updates() {
        let _guard = FLEX_TEST_LOCK.lock().unwrap();
        let directory =
            std::env::temp_dir().join(format!("jev-reflector-resume-{}", uuid::Uuid::new_v4()));
        fs::create_dir(&directory).unwrap();
        let checkpoint_path = directory.join("reflector.ckpt");
        let mut args = Args {
            seeds: vec![17],
            train_mazes: 2,
            validation_mazes: 1,
            test_mazes: 1,
            epochs: 1,
            learning_rate: 0.001,
            checkpoint_state: Some(checkpoint_path.clone()),
            resume_state: None,
            expected_dataset_sha256: None,
            expected_train_split_sha256: None,
            expected_validation_split_sha256: None,
            expected_test_split_sha256: None,
            report: directory.join("report.json"),
            artifacts_dir: None,
            planner_only: false,
            reflector_only: true,
            prepare_only: false,
            describe: false,
            describe_reflector: false,
        };
        let train = make_split(args.train_mazes, 17, 0x0054_5241_494e);
        let validation = make_split(args.validation_mazes, 17, 0x0056_414c_4944);
        let test = make_split(args.test_mazes, 17, 0x5445_5354);
        use sha2::{Digest, Sha256};
        let hash =
            |mazes: &[Maze]| format!("{:x}", Sha256::digest(serde_json::to_vec(mazes).unwrap()));
        let dataset = PlannerOnlyDatasetIdentity {
            seed: 17,
            train_mazes: train.len(),
            validation_mazes: validation.len(),
            test_mazes: test.len(),
            train_sha256: hash(&train),
            validation_sha256: hash(&validation),
            test_sha256: hash(&test),
            dataset_sha256: "e".repeat(64),
        };
        let (resumed_prefix, _) =
            train_reflector_with_checkpoint(&args, 17, &train, &dataset, &Device::flex(), Some(4))
                .unwrap();
        assert!(resumed_prefix.parameter_count() > 0);
        args.resume_state = Some(checkpoint_path.clone());
        let (resumed, _) =
            train_reflector_with_checkpoint(&args, 17, &train, &dataset, &Device::flex(), None)
                .unwrap();
        args.resume_state = None;
        let (uninterrupted, _) =
            train_reflector_with_checkpoint(&args, 17, &train, &dataset, &Device::flex(), None)
                .unwrap();
        let resumed_loss = reflector_mean_loss(&resumed, &validation, &Device::flex()).unwrap();
        let uninterrupted_loss =
            reflector_mean_loss(&uninterrupted, &validation, &Device::flex()).unwrap();
        assert!((resumed_loss - uninterrupted_loss).abs() < 1e-6);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn planner_expected_dataset_hash_rejects_split_drift() {
        let _guard = FLEX_TEST_LOCK.lock().unwrap();
        let mut args = Args {
            seeds: vec![17],
            train_mazes: 16,
            validation_mazes: 8,
            test_mazes: 8,
            epochs: 1,
            learning_rate: 0.001,
            checkpoint_state: None,
            resume_state: None,
            expected_dataset_sha256: Some("0".repeat(64)),
            expected_train_split_sha256: None,
            expected_validation_split_sha256: None,
            expected_test_split_sha256: None,
            report: std::env::temp_dir().join("unused-planner-hash-report.json"),
            artifacts_dir: None,
            planner_only: true,
            reflector_only: false,
            prepare_only: true,
            describe: false,
            describe_reflector: false,
        };
        assert!(planner_only_splits(&args, 17).is_err());
        args.expected_dataset_sha256 = None;
        assert!(planner_only_splits(&args, 17).is_ok());
    }
}
