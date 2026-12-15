//! Train independently loadable Noesis role artifacts on maze plans generated
//! by Solver inference and bounded search. Labels come from executing each
//! candidate route in its maze; the exact shortest-path routine is used as a
//! teacher/reference only. This is a small procedural pilot, not broad-reasoning
//! evidence.

use anyhow::{bail, ensure, Context, Result};
use burn::{
    module::{Module, ModuleVisitor, Param},
    nn::loss::{BinaryCrossEntropyLossConfig, CrossEntropyLossConfig},
    optim::{AdamConfig, GradientsParams},
    store::ModuleRecord,
    tensor::{Bytes, Device, Int, Tensor, TensorData},
};
use clap::Parser;
use cogfabric_jev_model::{
    checkpoint_bytes,
    modular_noesis::{
        LoadedModularNoesis, ModularNoesisInput, ModularNoesisManifest, ModularNoesisModel,
        ModularNoesisPairContract, ModularNoesisTrainInput, NoesisMechanism,
        MODULAR_NOESIS_ARCHITECTURE_ID, MODULAR_NOESIS_ARTIFACT_VERSION,
        MODULAR_NOESIS_BIDIRECTIONAL_PAIR_SCHEMA_ID,
    },
    training_checkpoint::{
        decode_noesis_training_checkpoint, encode_noesis_training_checkpoint,
        NoesisTrainingCheckpointMetadata, CHECKPOINT_FORMAT_VERSION, MAX_CHECKPOINT_STATE_BYTES,
    },
};
use rand_chacha::ChaCha8Rng;
use rand_core::{RngCore, SeedableRng};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

const SIDE: usize = 4;
const CELLS: usize = SIDE * SIDE;
const OBS_WIDTH: usize = 6;
const CANDIDATE_WIDTH: usize = 2;
const HIDDEN: usize = 24;
const MESSAGE_WIDTH: usize = 12;
const OUTPUTS: usize = 5; // up, right, down, left, stop
const CONTROL_CLASSES: usize = 5; // continue, revise, explore, backtrack, terminate
const REASON_STEPS: usize = 3;
const LEARNED_PROPOSALS_PER_MAZE: usize = 8;
const MAX_OPTIMIZER_UPDATES: usize = 20_000;
const MAX_TRAIN_INSTANCES: usize = 10_000;
const MAX_EVALUATION_INSTANCES: usize = 10_000;
const CHECKPOINT_INTERVAL_UPDATES: usize = 8;

#[derive(Parser, Debug, Clone)]
#[command(
    about = "Train/evaluate independent Noesis role models on search-generated maze trajectories"
)]
struct Args {
    /// Print the immutable trainer contract without starting a training run.
    #[arg(long)]
    describe: bool,
    /// Emit exact train/validation/test identities without training the selected role.
    #[arg(long)]
    prepare_only: bool,
    #[arg(long, default_value = "/tmp/jev-noesis-role-artifacts")]
    output_dir: PathBuf,
    #[arg(long, default_value = "/tmp/jev-noesis-role-report.json")]
    report: PathBuf,
    #[arg(long, value_delimiter = ',', default_value = "101,211,307")]
    seeds: Vec<u64>,
    #[arg(long, default_value_t = 80)]
    train_instances: usize,
    #[arg(long, default_value_t = 24)]
    validation_instances: usize,
    #[arg(long, default_value_t = 32)]
    test_instances: usize,
    #[arg(long, default_value_t = 8)]
    epochs: usize,
    #[arg(long, default_value_t = 0.001)]
    learning_rate: f64,
    /// Atomically persist versioned model and Adam state at bounded update intervals.
    #[arg(long)]
    checkpoint_state: Option<PathBuf>,
    /// Resume the exact selected role from a previously validated state envelope.
    #[arg(long)]
    resume_state: Option<PathBuf>,
    /// Optional dataset identity pins supplied by the durable job supervisor.
    #[arg(long)]
    expected_dataset_sha256: Option<String>,
    #[arg(long)]
    expected_train_split_sha256: Option<String>,
    #[arg(long)]
    expected_validation_split_sha256: Option<String>,
    #[arg(long)]
    expected_test_split_sha256: Option<String>,
    /// Full paired-run identity pin supplied by a durable pair job.
    #[arg(long)]
    expected_pair_run_sha256: Option<String>,
    /// Train one role, all five roles, or the experimental Solver→Critic pair.
    #[arg(long, default_value = "all", value_parser = ["all", "solver", "critic", "explorer", "planner", "reflector", "solver_critic_pair"])]
    role: String,
}

#[derive(Clone, Debug, Serialize)]
struct Maze {
    start: usize,
    goal: usize,
    walls: Vec<bool>,
    observation: Vec<f32>,
    mask: Vec<f32>,
    shortest: Vec<usize>,
    solver_action_targets: Vec<f32>,
    solver_valid_action_mask: Vec<f32>,
    solver_reachable_mask: Vec<f32>,
}

#[derive(Clone, Debug, Serialize)]
struct Candidate {
    path: Vec<usize>,
    features: Vec<f32>,
    action_targets: Vec<i32>,
    explore_targets: Vec<i32>,
    diagnosis_targets: Vec<i32>,
    solver_confidence: f32,
    control_target: i32,
    success: bool,
    source: &'static str,
}

#[derive(Clone, Debug, Serialize)]
struct Episode {
    maze: Maze,
    candidates: Vec<Candidate>,
}

#[derive(Module, Debug)]
struct SolverCriticPair {
    solver: ModularNoesisModel,
    critic: ModularNoesisModel,
}

#[derive(Clone, Debug, Serialize)]
struct PairAblationMetrics {
    condition: String,
    cases: usize,
    candidates: usize,
    selected_success_rate: f64,
    mean_success_score: f64,
}

#[derive(Clone, Debug, Serialize)]
struct PairCommunicationSummary {
    format_version: u16,
    seed: u64,
    direction: &'static str,
    message_schema_id: &'static str,
    message_width: usize,
    pair_training_run_sha256: String,
    train_candidate_pool_sha256: String,
    validation_candidate_pool_sha256: String,
    test_candidate_pool_sha256: String,
    solver_warm_start_loss_start: f64,
    solver_warm_start_loss_end: f64,
    solver_warm_start_seconds: f64,
    solver_warm_start_updates: usize,
    train_loss_start: f64,
    train_loss_end: f64,
    joint_optimizer_steps: usize,
    paired_model_optimizer_updates: usize,
    total_model_optimizer_updates: usize,
    training_seconds: f64,
    validation: Vec<PairAblationMetrics>,
    test: Vec<PairAblationMetrics>,
    contract_path: String,
    contract_sha256: String,
    contract_id: String,
}

#[derive(Serialize)]
struct PairTrainingRunIdentity<'a> {
    format_version: u16,
    trainer_revision: &'static str,
    direction: &'static str,
    message_schema_id: &'static str,
    message_width: usize,
    ablation_protocol: &'static str,
    seed: u64,
    epochs: usize,
    learning_rate: f64,
    initial_solver_weights_sha256: &'a str,
    train_split_sha256: &'a str,
    validation_split_sha256: &'a str,
    test_split_sha256: &'a str,
    train_candidate_pool_sha256: &'a str,
    validation_candidate_pool_sha256: &'a str,
    test_candidate_pool_sha256: &'a str,
}

struct PairCheckpointIdentity<'a> {
    dataset: &'a RoleDatasetIdentity,
    run_sha256: &'a str,
}

#[derive(Serialize)]
struct RoleResult {
    seed: u64,
    role: String,
    train_loss_start: f64,
    train_loss_end: f64,
    validation_loss: f64,
    parameters: usize,
    optimizer_updates: usize,
    training_seconds: f64,
    test_instances: usize,
    test_candidates: usize,
    test_candidate_success_rate: f64,
    pool_pass_at_k: f64,
    solver_pass_at_1: f64,
    random_selected_success: Option<f64>,
    critic_selected_success: Option<f64>,
    confidence_selected_success: Option<f64>,
    shortest_path_selected_success: Option<f64>,
    oracle_selection_ceiling: Option<f64>,
    learned_only_pass_at_k: Option<f64>,
    learned_only_critic_selected_success: Option<f64>,
    learned_only_random_selected_success: Option<f64>,
    learned_only_shortest_complete_success: Option<f64>,
    all_entity_action_accuracy: f64,
    active_move_accuracy: f64,
    control_accuracy: Option<f64>,
    random_control_accuracy: Option<f64>,
    always_continue_accuracy: Option<f64>,
    majority_control_accuracy: Option<f64>,
    solver_generated_success_rate: f64,
    search_generated_success_rate: f64,
    learned_solver_sample_success_rate: f64,
    solver_per_action_recall: Option<Vec<f64>>,
    solver_majority_action_baseline: Option<f64>,
    solver_trajectory_success_rate: Option<f64>,
    checkpoint_sha256: String,
    manifest_path: String,
    checkpoint_path: String,
}

#[derive(Serialize)]
struct Report {
    experiment: &'static str,
    task: &'static str,
    selected_role: String,
    seeds: Vec<u64>,
    train_instances_per_seed: usize,
    validation_instances_per_seed: usize,
    test_instances_per_seed: usize,
    epochs: usize,
    optimizer_updates: usize,
    learning_rate: f64,
    dataset_identities: Vec<RoleDatasetIdentity>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pair_run_sha256: Option<String>,
    roles: Vec<RoleResult>,
    pair_communication: Vec<PairCommunicationSummary>,
    controls: &'static str,
    limitations: Vec<&'static str>,
}

#[derive(Serialize)]
struct DatasetPreparationReport {
    format_version: u16,
    experiment: &'static str,
    trainer_id: &'static str,
    trainer_revision: &'static str,
    architecture_id: &'static str,
    architecture_revision: String,
    selected_role: String,
    seeds: Vec<u64>,
    train_instances_per_seed: usize,
    validation_instances_per_seed: usize,
    test_instances_per_seed: usize,
    epochs: usize,
    preparation_optimizer_updates: usize,
    learning_rate: f64,
    dataset_identities: Vec<RoleDatasetIdentity>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pair_run_sha256: Option<String>,
}

#[derive(Serialize)]
struct TrainerDescriptor {
    format_version: u16,
    trainer_id: &'static str,
    trainer_revision: &'static str,
    architecture_id: &'static str,
    architecture_revision: String,
    roles: Vec<&'static str>,
    device: &'static str,
    parameter_count: usize,
    max_optimizer_updates: usize,
    max_train_instances: usize,
    max_evaluation_instances: usize,
    pair_parameter_count: usize,
}

#[derive(Clone, Serialize)]
struct RoleDatasetIdentity {
    seed: u64,
    role: String,
    train_split_sha256: String,
    validation_split_sha256: String,
    test_split_sha256: String,
    dataset_sha256: String,
    teacher_model_sha256: Option<String>,
}

struct RoleTrainingData<'a> {
    identity: &'a RoleDatasetIdentity,
    train: &'a [Episode],
    validation: &'a [Episode],
    test: &'a [Episode],
}

fn dataset_identity<T: Serialize>(
    seed: u64,
    role: &str,
    train: &T,
    validation: &T,
    test: &T,
    teacher_model_sha256: Option<String>,
) -> Result<RoleDatasetIdentity> {
    dataset_identity_from_hashes(
        seed,
        role,
        serialized_sha256(train)?,
        serialized_sha256(validation)?,
        serialized_sha256(test)?,
        teacher_model_sha256,
    )
}

fn dataset_identity_from_hashes(
    seed: u64,
    role: &str,
    train_split_sha256: String,
    validation_split_sha256: String,
    test_split_sha256: String,
    teacher_model_sha256: Option<String>,
) -> Result<RoleDatasetIdentity> {
    let dataset_sha256 = serialized_sha256(&(
        "jev_modular_noesis_roles_dataset_v1",
        seed,
        role,
        &train_split_sha256,
        &validation_split_sha256,
        &test_split_sha256,
    ))?;
    Ok(RoleDatasetIdentity {
        seed,
        role: role.to_owned(),
        train_split_sha256,
        validation_split_sha256,
        test_split_sha256,
        dataset_sha256,
        teacher_model_sha256,
    })
}

fn serialized_sha256<T: Serialize>(value: &T) -> Result<String> {
    Ok(format!("{:x}", Sha256::digest(serde_json::to_vec(value)?)))
}

/// Hash canonical Noesis parameter values without Burn's process-local ParamIds.
/// This pins the actual warm-start weights across trainer process restarts.
fn noesis_model_weight_sha256(model: &ModularNoesisModel) -> Result<String> {
    struct WeightHasher {
        hasher: Sha256,
        parameter_count: usize,
        error: Option<String>,
    }

    impl ModuleVisitor for WeightHasher {
        fn visit_float<const D: usize>(&mut self, parameter: &Param<Tensor<D>>) {
            if self.error.is_some() {
                return;
            }
            let tensor = parameter.val();
            let dimensions = tensor.dims();
            let values = match tensor.into_data().try_to_vec::<f32>() {
                Ok(values) => values,
                Err(error) => {
                    self.error = Some(error.to_string());
                    return;
                }
            };
            if !values.iter().all(|value| value.is_finite()) {
                self.error = Some("Noesis model contains a non-finite parameter".into());
                return;
            }
            self.parameter_count = self.parameter_count.saturating_add(1);
            self.hasher.update((D as u64).to_le_bytes());
            for dimension in dimensions {
                self.hasher.update((dimension as u64).to_le_bytes());
            }
            self.hasher.update((values.len() as u64).to_le_bytes());
            for value in values {
                self.hasher.update(value.to_bits().to_le_bytes());
            }
        }
    }

    let mut visitor = WeightHasher {
        hasher: Sha256::new(),
        parameter_count: 0,
        error: None,
    };
    visitor
        .hasher
        .update(MODULAR_NOESIS_ARCHITECTURE_ID.as_bytes());
    visitor
        .hasher
        .update(MODULAR_NOESIS_ARTIFACT_VERSION.to_le_bytes());
    model.visit(&mut visitor);
    if let Some(error) = visitor.error {
        bail!("Could not fingerprint Noesis model weights: {error}");
    }
    ensure!(
        visitor.parameter_count > 0,
        "Noesis model has no hashable parameters"
    );
    Ok(format!("{:x}", visitor.hasher.finalize()))
}

fn role_selected(selection: &str, role: NoesisMechanism) -> bool {
    selection == "all" || selection == role.canonical_name()
}

fn planned_optimizer_updates(args: &Args) -> Result<usize> {
    let models_per_seed = match args.role.as_str() {
        "solver" => 1,
        "critic" | "explorer" | "planner" | "reflector" => 2,
        // The pair mode first trains a Solver teacher, then each joint update
        // changes both Solver and Critic parameter sets.
        "solver_critic_pair" => 3,
        "all" => 5,
        _ => bail!("Unsupported Noesis role selection"),
    };
    let updates = args
        .seeds
        .len()
        .checked_mul(args.train_instances)
        .and_then(|value| value.checked_mul(args.epochs))
        .and_then(|value| value.checked_mul(models_per_seed))
        .ok_or_else(|| anyhow::anyhow!("Noesis optimizer update estimate overflow"))?;
    ensure!(
        updates > 0 && updates <= MAX_OPTIMIZER_UPDATES,
        "Noesis training exceeds the {MAX_OPTIMIZER_UPDATES} optimizer-update limit"
    );
    Ok(updates)
}

fn trainer_descriptor() -> Result<TrainerDescriptor> {
    let model = new_model(NoesisMechanism::Solver, &Device::flex())?;
    Ok(TrainerDescriptor {
        format_version: 1,
        trainer_id: "jev_lab.noesis_roles",
        trainer_revision: env!("CARGO_PKG_VERSION"),
        architecture_id: MODULAR_NOESIS_ARCHITECTURE_ID,
        architecture_revision: MODULAR_NOESIS_ARTIFACT_VERSION.to_string(),
        roles: vec![
            "solver",
            "critic",
            "explorer",
            "planner",
            "reflector",
            "solver_critic_pair",
        ],
        device: "flex-cpu",
        parameter_count: model.parameter_count(),
        max_optimizer_updates: MAX_OPTIMIZER_UPDATES,
        max_train_instances: MAX_TRAIN_INSTANCES,
        max_evaluation_instances: MAX_EVALUATION_INSTANCES,
        pair_parameter_count: model.parameter_count() * 2,
    })
}

fn main() -> Result<()> {
    let args = Args::parse();
    if args.describe {
        println!("{}", serde_json::to_string(&trainer_descriptor()?)?);
        return Ok(());
    }
    ensure!(
        !args.seeds.is_empty()
            && args.seeds.len() <= 8
            && args.train_instances >= 8
            && args.train_instances <= MAX_TRAIN_INSTANCES
            && args.validation_instances >= 4
            && args.validation_instances <= MAX_EVALUATION_INSTANCES
            && args.test_instances >= 4
            && args.test_instances <= MAX_EVALUATION_INSTANCES
            && args.epochs > 0
            && args.epochs <= 1000
            && (0.0..=0.02).contains(&args.learning_rate)
            && args.learning_rate > 0.0,
        "invalid seed/training configuration"
    );
    let expected_hashes = [
        &args.expected_dataset_sha256,
        &args.expected_train_split_sha256,
        &args.expected_validation_split_sha256,
        &args.expected_test_split_sha256,
    ];
    ensure!(
        expected_hashes.iter().all(|hash| hash.is_some())
            || expected_hashes.iter().all(|hash| hash.is_none()),
        "expected dataset pins must be supplied together"
    );
    ensure!(
        !args.prepare_only || args.role != "all",
        "dataset preparation requires one selected role"
    );
    ensure!(
        args.role == "solver_critic_pair" || args.expected_pair_run_sha256.is_none(),
        "pair run identity pin is only valid for paired training"
    );
    ensure!(
        !args.prepare_only || args.role != "solver_critic_pair" || args.seeds.len() == 1,
        "paired dataset preparation requires exactly one seed"
    );
    if let Some(hash) = &args.expected_pair_run_sha256 {
        ensure!(
            hash.len() == 64
                && hash
                    .bytes()
                    .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)),
            "expected pair run pin must be a lowercase SHA-256 value"
        );
    }
    ensure!(
        args.resume_state.is_none() || args.checkpoint_state.is_some(),
        "resuming training requires an output checkpoint path"
    );
    if args.checkpoint_state.is_some() || args.resume_state.is_some() {
        ensure!(
            !args.prepare_only
                && args.seeds.len() == 1
                && args.role != "all"
                && expected_hashes.iter().all(|hash| hash.is_some())
                && (args.role != "solver_critic_pair"
                    || args.expected_pair_run_sha256.is_some()),
            "Noesis checkpoints require one seed and complete dataset pins; paired jobs also require a pair-run pin"
        );
    }
    if expected_hashes.iter().any(|hash| hash.is_some()) {
        ensure!(
            args.seeds.len() == 1 && args.role != "all",
            "dataset pins require one seed and one selected role"
        );
        for hash in expected_hashes.iter().filter_map(|hash| hash.as_ref()) {
            ensure!(
                hash.len() == 64
                    && hash
                        .bytes()
                        .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)),
                "expected dataset pins must be lowercase SHA-256 values"
            );
        }
    }
    let optimizer_updates = planned_optimizer_updates(&args)?;
    if args.report.exists() {
        bail!("refusing to overwrite report {}", args.report.display());
    }
    fs::create_dir_all(&args.output_dir)?;
    let device = Device::flex();
    let mut role_results = Vec::new();
    let mut pair_communication = Vec::new();
    let mut dataset_identities = Vec::new();
    let mut prepared_pair_run_sha256 = None;

    for seed in args.seeds.iter().copied() {
        device.clone().seed(seed);
        let (train_mazes, validation_mazes, test_mazes) = make_distinct_maze_splits(
            args.train_instances,
            args.validation_instances,
            args.test_instances,
            seed,
        )?;

        let solver_dataset_identity = dataset_identity(
            seed,
            NoesisMechanism::Solver.canonical_name(),
            &train_mazes,
            &validation_mazes,
            &test_mazes,
            None,
        )?;
        if args.role == "solver" {
            verify_expected_dataset_identity(&args, &solver_dataset_identity)?;
        }
        dataset_identities.push(solver_dataset_identity.clone());
        if args.prepare_only && args.role == "solver" {
            continue;
        }

        let mut solver_args = args.clone();
        if args.role == "solver_critic_pair" {
            // Pair recovery replays the deterministic teacher warm start, then
            // restores only the joint pair optimizer checkpoint.
            solver_args.checkpoint_state = None;
            solver_args.resume_state = None;
        }
        let (solver, solver_training) = train_solver(
            &solver_args,
            seed,
            &train_mazes,
            &device,
            (args.role == "solver").then_some(&solver_dataset_identity),
        )?;
        let train_episodes = make_episodes(&train_mazes, &solver, seed ^ 0x534f_4c56);
        let validation_episodes =
            make_episodes(&validation_mazes, &solver, seed ^ 0x0056_414c_4944);
        let test_episodes = make_episodes(&test_mazes, &solver, seed ^ 0x5445_5354);
        let teacher_model_sha256 = noesis_model_weight_sha256(&solver)?;
        let role_dataset_splits = dataset_identity(
            seed,
            "role_episodes",
            &train_episodes,
            &validation_episodes,
            &test_episodes,
            Some(teacher_model_sha256.clone()),
        )?;

        if args.role == "solver_critic_pair" {
            let pair_dataset_identity = dataset_identity_from_hashes(
                seed,
                "solver_critic_pair",
                role_dataset_splits.train_split_sha256.clone(),
                role_dataset_splits.validation_split_sha256.clone(),
                role_dataset_splits.test_split_sha256.clone(),
                Some(teacher_model_sha256.clone()),
            )?;
            dataset_identities.push(pair_dataset_identity.clone());
            let train_pool_sha256 = serialized_sha256(&train_episodes)?;
            let validation_pool_sha256 = serialized_sha256(&validation_episodes)?;
            let test_pool_sha256 = serialized_sha256(&test_episodes)?;
            let run_identity = PairTrainingRunIdentity {
                format_version: 2,
                trainer_revision: env!("CARGO_PKG_VERSION"),
                direction: "solver_critic_bidirectional",
                message_schema_id: MODULAR_NOESIS_BIDIRECTIONAL_PAIR_SCHEMA_ID,
                message_width: MESSAGE_WIDTH,
                ablation_protocol: "forward_and_feedback_learned_zero_next_case_shuffled_over_identical_ordered_pools",
                seed,
                epochs: args.epochs,
                learning_rate: args.learning_rate,
                initial_solver_weights_sha256: &teacher_model_sha256,
                train_split_sha256: &role_dataset_splits.train_split_sha256,
                validation_split_sha256: &role_dataset_splits.validation_split_sha256,
                test_split_sha256: &role_dataset_splits.test_split_sha256,
                train_candidate_pool_sha256: &train_pool_sha256,
                validation_candidate_pool_sha256: &validation_pool_sha256,
                test_candidate_pool_sha256: &test_pool_sha256,
            };
            let pair_training_run_sha256 = serialized_sha256(&run_identity)?;
            prepared_pair_run_sha256 = Some(pair_training_run_sha256.clone());
            verify_expected_dataset_identity(&args, &pair_dataset_identity)?;
            if let Some(expected) = &args.expected_pair_run_sha256 {
                ensure!(
                    *expected == pair_training_run_sha256,
                    "pair run SHA-256 does not match the job pin"
                );
            }
            if args.prepare_only {
                continue;
            }
            let pair_checkpoint_identity = PairCheckpointIdentity {
                dataset: &pair_dataset_identity,
                run_sha256: &pair_training_run_sha256,
            };
            let (pair, training) = train_solver_critic_pair(
                &args,
                seed,
                solver.clone(),
                &train_episodes,
                &device,
                &pair_checkpoint_identity,
                None,
            )?;
            let validation_ablation =
                evaluate_pair_ablations(&pair.solver, &pair.critic, &validation_episodes, &device)?;
            let test_ablation =
                evaluate_pair_ablations(&pair.solver, &pair.critic, &test_episodes, &device)?;
            let solver_validation_loss = mean_loss(
                &pair.solver,
                NoesisMechanism::Solver,
                &validation_episodes,
                &device,
            )?;
            let mut solver_result = evaluate_role(
                &args,
                seed,
                NoesisMechanism::Solver,
                pair.solver,
                training,
                solver_validation_loss,
                &test_episodes,
                &device,
                Some(majority_solver_action(&train_mazes)),
            )?;
            let critic_validation_loss = mean_loss(
                &pair.critic,
                NoesisMechanism::Critic,
                &validation_episodes,
                &device,
            )?;
            let critic_result = evaluate_role(
                &args,
                seed,
                NoesisMechanism::Critic,
                pair.critic,
                training,
                critic_validation_loss,
                &test_episodes,
                &device,
                None,
            )?;
            solver_result.optimizer_updates = solver_result
                .optimizer_updates
                .saturating_add(args.epochs * args.train_instances);
            let solver_manifest: ModularNoesisManifest =
                serde_json::from_slice(&fs::read(&solver_result.manifest_path)?)?;
            let critic_manifest: ModularNoesisManifest =
                serde_json::from_slice(&fs::read(&critic_result.manifest_path)?)?;
            let contract = ModularNoesisPairContract::solver_critic_bidirectional(
                &solver_manifest,
                &critic_manifest,
                &pair_training_run_sha256,
            )?;
            contract.validate(&solver_manifest, &critic_manifest)?;
            let contract_sha256 = contract.contract_sha256()?;
            let contract_path = args
                .output_dir
                .join(format!("seed-{seed}"))
                .join("solver-critic.pair.json");
            ensure!(
                !contract_path.exists(),
                "refusing to overwrite paired Noesis contract for seed {seed}"
            );
            fs::write(&contract_path, contract.to_json_bytes()?)?;
            role_results.push(solver_result);
            role_results.push(critic_result);
            pair_communication.push(PairCommunicationSummary {
                format_version: 2,
                seed,
                direction: "solver_critic_bidirectional",
                message_schema_id: MODULAR_NOESIS_BIDIRECTIONAL_PAIR_SCHEMA_ID,
                message_width: MESSAGE_WIDTH,
                pair_training_run_sha256,
                train_candidate_pool_sha256: train_pool_sha256,
                validation_candidate_pool_sha256: validation_pool_sha256,
                test_candidate_pool_sha256: test_pool_sha256,
                solver_warm_start_loss_start: solver_training.0,
                solver_warm_start_loss_end: solver_training.1,
                solver_warm_start_seconds: solver_training.2,
                solver_warm_start_updates: args.epochs * args.train_instances,
                train_loss_start: training.0,
                train_loss_end: training.1,
                joint_optimizer_steps: args.epochs * args.train_instances,
                paired_model_optimizer_updates: 2 * args.epochs * args.train_instances,
                total_model_optimizer_updates: 3 * args.epochs * args.train_instances,
                training_seconds: training.2,
                validation: validation_ablation,
                test: test_ablation,
                contract_path: contract_path.display().to_string(),
                contract_sha256: contract_sha256.clone(),
                contract_id: contract_sha256,
            });
            continue;
        }

        let solver_validation_loss = mean_loss(
            &solver,
            NoesisMechanism::Solver,
            &validation_episodes,
            &device,
        )?;
        let solver_result = evaluate_role(
            &args,
            seed,
            NoesisMechanism::Solver,
            solver,
            solver_training,
            solver_validation_loss,
            &test_episodes,
            &device,
            Some(majority_solver_action(&train_mazes)),
        )?;
        let teacher_model_sha256 = solver_result.checkpoint_sha256.clone();
        role_results.push(solver_result);

        for mechanism in [
            NoesisMechanism::Critic,
            NoesisMechanism::Explorer,
            NoesisMechanism::Planner,
            NoesisMechanism::Reflector,
        ] {
            if !role_selected(&args.role, mechanism) {
                continue;
            }
            let role_dataset_identity = dataset_identity_from_hashes(
                seed,
                mechanism.canonical_name(),
                role_dataset_splits.train_split_sha256.clone(),
                role_dataset_splits.validation_split_sha256.clone(),
                role_dataset_splits.test_split_sha256.clone(),
                Some(teacher_model_sha256.clone()),
            )?;
            if args.role == mechanism.canonical_name() {
                verify_expected_dataset_identity(&args, &role_dataset_identity)?;
            }
            dataset_identities.push(role_dataset_identity.clone());
            if args.prepare_only {
                continue;
            }
            let result = train_and_evaluate_role(
                &args,
                seed,
                mechanism,
                RoleTrainingData {
                    identity: &role_dataset_identity,
                    train: &train_episodes,
                    validation: &validation_episodes,
                    test: &test_episodes,
                },
                &device,
            )?;
            role_results.push(result);
        }
    }

    if args.prepare_only {
        let preparation = DatasetPreparationReport {
            format_version: 1,
            experiment: "jev_modular_noesis_dataset_preparation_v1",
            trainer_id: "jev_lab.noesis_roles",
            trainer_revision: env!("CARGO_PKG_VERSION"),
            architecture_id: MODULAR_NOESIS_ARCHITECTURE_ID,
            architecture_revision: MODULAR_NOESIS_ARTIFACT_VERSION.to_string(),
            selected_role: args.role.clone(),
            seeds: args.seeds.clone(),
            train_instances_per_seed: args.train_instances,
            validation_instances_per_seed: args.validation_instances,
            test_instances_per_seed: args.test_instances,
            epochs: args.epochs,
            preparation_optimizer_updates: if args.role == "solver" {
                0
            } else {
                args.seeds.len() * args.epochs * args.train_instances
            },
            learning_rate: args.learning_rate,
            dataset_identities,
            pair_run_sha256: prepared_pair_run_sha256,
        };
        write_report(&args.report, &preparation)?;
        return Ok(());
    }

    let mut limitations = vec![
        "one fixed-size procedural maze family; no external dataset",
        "short routes and exact search-generated supervision; no claim of general reasoning",
        "each held-out pool contains a BFS solution; the 100% pass@k is a generator ceiling, not Solver performance",
        "success candidates include the goal in their route features; high Critic ranking can use this visible cue and does not establish general reflection",
        "validation instances are generated and measured but not used for early stopping in this pilot",
        "CPU-first Flex backend; no GPU memory or latency claim",
    ];
    if args.role == "solver_critic_pair" {
        limitations.extend([
            "Solver messages contain only the maze observation; labels and candidate features are supplied only to the separate Critic loss",
            "paired held-out ablations use the same fixed pools, which include a BFS oracle candidate and therefore cap useful success-selection evidence",
            "the message protocol is versioned and hash-bound, but the paired trainer report is not an independent evaluator or a capability promotion gate",
        ]);
    }
    let report = Report {
        experiment: if args.role == "solver_critic_pair" {
            "jev_modular_noesis_solver_critic_pair_v1"
        } else {
            "jev_modular_noesis_roles_v1"
        },
        task: if args.role == "solver_critic_pair" {
            "Solver-to-Critic communication on fixed 4x4 maze candidate pools"
        } else {
            "4x4 procedural maze navigation with randomized start/goal, all-reachable-state shortest-action targets, and candidate outcome feedback"
        },
        seeds: args.seeds,
        train_instances_per_seed: args.train_instances,
        validation_instances_per_seed: args.validation_instances,
        test_instances_per_seed: args.test_instances,
        epochs: args.epochs,
        optimizer_updates,
        learning_rate: args.learning_rate,
        selected_role: args.role.clone(),
        pair_run_sha256: prepared_pair_run_sha256,
        dataset_identities,
        roles: role_results,
        pair_communication,
        controls: if args.role == "solver_critic_pair" {
            "learned, zero, and deterministically next-case-permuted messages are compared over identical ordered candidate pools"
        } else {
            "random/majority control baselines and fixed-pool random, Solver-confidence, shortest-complete-route, learned Critic, and oracle selection"
        },
        limitations,
    };
    write_report(&args.report, &report)
}

fn write_report(path: &Path, report: &impl Serialize) -> Result<()> {
    let bytes = serde_json::to_vec_pretty(report)?;
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, bytes)?;
    println!("wrote {}", path.display());
    Ok(())
}

fn verify_expected_dataset_identity(args: &Args, identity: &RoleDatasetIdentity) -> Result<()> {
    if let Some(expected) = &args.expected_dataset_sha256 {
        ensure!(
            identity.dataset_sha256 == *expected,
            "dataset SHA-256 does not match the job pin"
        );
        ensure!(
            identity.train_split_sha256
                == args
                    .expected_train_split_sha256
                    .as_deref()
                    .unwrap_or_default(),
            "train split SHA-256 does not match the job pin"
        );
        ensure!(
            identity.validation_split_sha256
                == args
                    .expected_validation_split_sha256
                    .as_deref()
                    .unwrap_or_default(),
            "validation split SHA-256 does not match the job pin"
        );
        ensure!(
            identity.test_split_sha256
                == args
                    .expected_test_split_sha256
                    .as_deref()
                    .unwrap_or_default(),
            "test split SHA-256 does not match the job pin"
        );
    }
    Ok(())
}

fn train_solver(
    args: &Args,
    seed: u64,
    mazes: &[Maze],
    device: &Device,
    identity: Option<&RoleDatasetIdentity>,
) -> Result<(ModularNoesisModel, (f64, f64, f64))> {
    let train_device = device.clone().autodiff();
    train_device.seed(seed ^ 0x534f_4c56_4552);
    let mut model = new_model(NoesisMechanism::Solver, &train_device)?;
    let episodes = mazes
        .iter()
        .map(|maze| {
            let mut teacher = candidate_from_path(
                maze,
                maze.shortest.clone(),
                "search_bfs",
                &maze.shortest,
                0.0,
            );
            // Solver learns to act from the maze state. It must not receive
            // its teacher route in the candidate conditioning channel.
            teacher.features.fill(0.0);
            Episode {
                maze: maze.clone(),
                candidates: vec![teacher],
            }
        })
        .collect::<Vec<_>>();
    let metrics = train_model(
        args,
        NoesisMechanism::Solver,
        &mut model,
        &episodes,
        &train_device,
        identity,
    )?;
    Ok((model.valid(), metrics))
}

fn train_and_evaluate_role(
    args: &Args,
    seed: u64,
    mechanism: NoesisMechanism,
    data: RoleTrainingData<'_>,
    device: &Device,
) -> Result<RoleResult> {
    let train_device = device.clone().autodiff();
    train_device.seed(seed ^ role_salt(mechanism));
    let mut model = new_model(mechanism, &train_device)?;
    let metrics = train_model(
        args,
        mechanism,
        &mut model,
        data.train,
        &train_device,
        Some(data.identity),
    )?;
    let validation_loss = mean_loss(&model, mechanism, data.validation, &train_device)?;
    let model = model.valid();
    evaluate_role(
        args,
        seed,
        mechanism,
        model,
        metrics,
        validation_loss,
        data.test,
        device,
        None,
    )
}

fn train_model(
    args: &Args,
    mechanism: NoesisMechanism,
    model: &mut ModularNoesisModel,
    episodes: &[Episode],
    device: &Device,
    identity: Option<&RoleDatasetIdentity>,
) -> Result<(f64, f64, f64)> {
    train_model_until(args, mechanism, model, episodes, device, identity, None)
}

fn train_model_until(
    args: &Args,
    mechanism: NoesisMechanism,
    model: &mut ModularNoesisModel,
    episodes: &[Episode],
    device: &Device,
    identity: Option<&RoleDatasetIdentity>,
    stop_after_updates: Option<usize>,
) -> Result<(f64, f64, f64)> {
    let ce = CrossEntropyLossConfig::new().init(device);
    let bce = BinaryCrossEntropyLossConfig::new()
        .with_logits(true)
        .init(device);
    let mut optimizer = AdamConfig::new().init();
    let planned_updates = args
        .epochs
        .checked_mul(episodes.len())
        .ok_or_else(|| anyhow::anyhow!("Noesis training update count overflow"))?;
    let target_updates = stop_after_updates.unwrap_or(planned_updates);
    ensure!(
        target_updates <= planned_updates,
        "Noesis training stop point exceeds its pinned update count"
    );
    let mut completed_updates = 0;
    if let Some(resume_path) = &args.resume_state {
        let identity = identity.context("resumable training needs a pinned dataset identity")?;
        let checkpoint = decode_noesis_training_checkpoint(&read_checkpoint_state(resume_path)?)?;
        validate_checkpoint_identity(
            &checkpoint.metadata,
            args,
            mechanism,
            identity,
            planned_updates,
        )?;
        *model =
            model
                .clone()
                .try_load_record(ModuleRecord::from_bytes(Bytes::from_bytes_vec(
                    checkpoint.model_state,
                ))?)?;
        optimizer = optimizer.from_bytes(Bytes::from_bytes_vec(checkpoint.optimizer_state))?;
        completed_updates = checkpoint.metadata.completed_updates as usize;
    }
    let start_loss = mean_loss(model, mechanism, episodes, device)?;
    let started = Instant::now();
    ensure!(
        completed_updates <= target_updates,
        "Noesis training checkpoint is past the requested stop point"
    );
    for update in completed_updates..target_updates {
        let episode = &episodes[update % episodes.len()];
        let auxiliary = (mechanism != NoesisMechanism::Solver).then_some(&bce);
        let loss = episode_loss(model, episode, mechanism, &ce, auxiliary, device)?;
        ensure!(
            loss.clone().into_scalar::<f32>().is_finite(),
            "non-finite training loss for {}",
            mechanism.canonical_name()
        );
        let gradients = GradientsParams::from_grads(loss.backward(), model);
        *model = optimizer.step(args.learning_rate, model.clone(), gradients);
        let completed = update + 1;
        if args.checkpoint_state.is_some()
            && (completed % CHECKPOINT_INTERVAL_UPDATES == 0 || completed == target_updates)
        {
            let identity = identity.context("checkpoint output needs a pinned dataset identity")?;
            write_training_checkpoint(
                args.checkpoint_state.as_deref().unwrap(),
                args,
                mechanism,
                identity,
                completed,
                model,
                &optimizer,
            )?;
        }
    }
    let final_loss = episodes
        .iter()
        .map(|episode| {
            episode_loss(
                model,
                episode,
                mechanism,
                &ce,
                (mechanism != NoesisMechanism::Solver).then_some(&bce),
                device,
            )
            .map(|loss| loss.into_scalar::<f32>() as f64)
        })
        .collect::<Result<Vec<_>>>()?
        .iter()
        .sum::<f64>()
        / episodes.len() as f64;
    Ok((start_loss, final_loss, started.elapsed().as_secs_f64()))
}

fn validate_checkpoint_identity(
    metadata: &NoesisTrainingCheckpointMetadata,
    args: &Args,
    mechanism: NoesisMechanism,
    identity: &RoleDatasetIdentity,
    planned_updates: usize,
) -> Result<()> {
    ensure!(
        metadata.trainer_id == "jev_lab.noesis_roles"
            && metadata.trainer_revision == env!("CARGO_PKG_VERSION")
            && metadata.architecture_id == MODULAR_NOESIS_ARCHITECTURE_ID
            && metadata.architecture_revision == MODULAR_NOESIS_ARTIFACT_VERSION.to_string()
            && metadata.role == mechanism.canonical_name()
            && metadata.seed == identity.seed
            && metadata.max_epochs == args.epochs as u32
            && metadata.train_instances == args.train_instances as u32
            && metadata.learning_rate_bits == args.learning_rate.to_bits()
            && metadata.dataset_sha256 == identity.dataset_sha256
            && metadata.train_split_sha256 == identity.train_split_sha256
            && metadata.validation_split_sha256 == identity.validation_split_sha256
            && metadata.test_split_sha256 == identity.test_split_sha256
            && metadata.teacher_model_sha256 == identity.teacher_model_sha256
            && metadata.planned_updates as usize == planned_updates,
        "Noesis training checkpoint does not match this pinned run"
    );
    Ok(())
}

fn write_training_checkpoint(
    path: &Path,
    args: &Args,
    mechanism: NoesisMechanism,
    identity: &RoleDatasetIdentity,
    completed_updates: usize,
    model: &ModularNoesisModel,
    optimizer: &burn::optim::ModuleOptimizer,
) -> Result<()> {
    let model_state = model.clone().into_record().into_bytes()?.to_vec();
    let optimizer_state = optimizer.clone().into_bytes()?.to_vec();
    let planned_updates = args
        .epochs
        .checked_mul(args.train_instances)
        .ok_or_else(|| anyhow::anyhow!("Noesis training update count overflow"))?;
    let metadata = NoesisTrainingCheckpointMetadata {
        format_version: CHECKPOINT_FORMAT_VERSION,
        trainer_id: "jev_lab.noesis_roles".into(),
        trainer_revision: env!("CARGO_PKG_VERSION").into(),
        architecture_id: MODULAR_NOESIS_ARCHITECTURE_ID.into(),
        architecture_revision: MODULAR_NOESIS_ARTIFACT_VERSION.to_string(),
        role: mechanism.canonical_name().into(),
        seed: identity.seed,
        max_epochs: args.epochs as u32,
        train_instances: args.train_instances as u32,
        learning_rate_bits: args.learning_rate.to_bits(),
        dataset_sha256: identity.dataset_sha256.clone(),
        train_split_sha256: identity.train_split_sha256.clone(),
        validation_split_sha256: identity.validation_split_sha256.clone(),
        test_split_sha256: identity.test_split_sha256.clone(),
        teacher_model_sha256: identity.teacher_model_sha256.clone(),
        pair_run_sha256: None,
        completed_updates: completed_updates as u32,
        planned_updates: planned_updates as u32,
        model_state_sha256: format!("{:x}", Sha256::digest(&model_state)),
        optimizer_state_sha256: format!("{:x}", Sha256::digest(&optimizer_state)),
    };
    let bytes = encode_noesis_training_checkpoint(&metadata, &model_state, &optimizer_state)?;
    atomic_write_checkpoint(path, &bytes)
}

fn read_checkpoint_state(path: &Path) -> Result<Vec<u8>> {
    use std::{io::Read, os::unix::fs::OpenOptionsExt};
    let metadata = fs::symlink_metadata(path)?;
    ensure!(
        metadata.is_file()
            && !metadata.file_type().is_symlink()
            && metadata.len() > 0
            && metadata.len() <= MAX_CHECKPOINT_STATE_BYTES as u64,
        "Noesis training checkpoint file is outside its bounds"
    );
    let mut file = fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW)
        .open(path)?;
    let mut bytes = Vec::with_capacity(metadata.len() as usize);
    file.read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() as u64 == metadata.len(),
        "Noesis training checkpoint changed while it was read"
    );
    Ok(bytes)
}

fn atomic_write_checkpoint(path: &Path, bytes: &[u8]) -> Result<()> {
    use std::{
        io::Write,
        os::unix::fs::{OpenOptionsExt, PermissionsExt},
    };
    ensure!(
        !bytes.is_empty() && bytes.len() <= MAX_CHECKPOINT_STATE_BYTES,
        "Noesis training checkpoint exceeds its byte limit"
    );
    let parent = path
        .parent()
        .ok_or_else(|| anyhow::anyhow!("Noesis checkpoint path has no parent"))?;
    fs::create_dir_all(parent)?;
    let parent_metadata = fs::symlink_metadata(parent)?;
    ensure!(
        parent_metadata.is_dir() && !parent_metadata.file_type().is_symlink(),
        "Noesis checkpoint parent must be a real directory"
    );
    if let Ok(existing) = fs::symlink_metadata(path) {
        ensure!(
            existing.is_file() && !existing.file_type().is_symlink(),
            "Noesis checkpoint destination must be a regular file"
        );
    }
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| anyhow::anyhow!("Noesis checkpoint filename is invalid"))?;
    let temporary = parent.join(format!(".{name}-{}.tmp", uuid::Uuid::new_v4()));
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&temporary)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    drop(file);
    fs::set_permissions(&temporary, fs::Permissions::from_mode(0o600))?;
    if let Err(error) = fs::rename(&temporary, path) {
        let _ = fs::remove_file(&temporary);
        return Err(error.into());
    }
    Ok(())
}

fn train_solver_critic_pair(
    args: &Args,
    seed: u64,
    initial_solver: ModularNoesisModel,
    episodes: &[Episode],
    device: &Device,
    identity: &PairCheckpointIdentity<'_>,
    stop_after_updates: Option<usize>,
) -> Result<(SolverCriticPair, (f64, f64, f64))> {
    let train_device = device.clone().autodiff();
    train_device.seed(seed ^ 0x5041_4952);
    let mut pair = SolverCriticPair {
        solver: initial_solver.fork(&train_device),
        critic: new_model(NoesisMechanism::Critic, &train_device)?,
    };
    let ce = CrossEntropyLossConfig::new().init(&train_device);
    let bce = BinaryCrossEntropyLossConfig::new()
        .with_logits(true)
        .init(&train_device);
    let mut optimizer = AdamConfig::new().init();
    let planned_updates = args
        .epochs
        .checked_mul(episodes.len())
        .ok_or_else(|| anyhow::anyhow!("paired Noesis update count overflow"))?;
    ensure!(
        episodes.len() == args.train_instances,
        "paired checkpoint train count does not match the dataset"
    );
    let target_updates = stop_after_updates.unwrap_or(planned_updates);
    ensure!(
        target_updates <= planned_updates,
        "paired training stop point exceeds its pinned update count"
    );
    let mut completed_updates = 0;
    if let Some(resume_path) = &args.resume_state {
        let checkpoint = decode_noesis_training_checkpoint(&read_checkpoint_state(resume_path)?)?;
        validate_pair_checkpoint_identity(
            &checkpoint.metadata,
            args,
            seed,
            identity,
            planned_updates,
        )?;
        pair = pair.try_load_record(ModuleRecord::from_bytes(Bytes::from_bytes_vec(
            checkpoint.model_state,
        ))?)?;
        optimizer = optimizer.from_bytes(Bytes::from_bytes_vec(checkpoint.optimizer_state))?;
        completed_updates = checkpoint.metadata.completed_updates as usize;
    }
    let start_loss = pair_mean_loss(&pair, episodes, &ce, &bce, &train_device)?;
    let started = Instant::now();
    ensure!(
        completed_updates <= target_updates,
        "paired checkpoint is past the requested stop point"
    );
    for update in completed_updates..target_updates {
        let episode = &episodes[update % episodes.len()];
        let loss = pair_episode_loss(&pair, episode, &ce, &bce, &train_device)?;
        ensure!(
            loss.clone().into_scalar::<f32>().is_finite(),
            "non-finite Solver-Critic pair loss"
        );
        let gradients = GradientsParams::from_grads(loss.backward(), &pair);
        pair = optimizer.step(args.learning_rate, pair, gradients);
        let completed = update + 1;
        if args.checkpoint_state.is_some()
            && (completed % CHECKPOINT_INTERVAL_UPDATES == 0 || completed == target_updates)
        {
            write_pair_training_checkpoint(
                args.checkpoint_state.as_deref().unwrap(),
                args,
                seed,
                identity,
                completed,
                &pair,
                &optimizer,
            )?;
        }
    }
    let final_loss = pair_mean_loss(&pair, episodes, &ce, &bce, &train_device)?;
    Ok((
        pair.valid(),
        (start_loss, final_loss, started.elapsed().as_secs_f64()),
    ))
}

fn validate_pair_checkpoint_identity(
    metadata: &NoesisTrainingCheckpointMetadata,
    args: &Args,
    seed: u64,
    identity: &PairCheckpointIdentity<'_>,
    planned_updates: usize,
) -> Result<()> {
    ensure!(
        identity.dataset.role == "solver_critic_pair"
            && metadata.trainer_id == "jev_lab.noesis_roles"
            && metadata.trainer_revision == env!("CARGO_PKG_VERSION")
            && metadata.architecture_id == MODULAR_NOESIS_ARCHITECTURE_ID
            && metadata.architecture_revision == MODULAR_NOESIS_ARTIFACT_VERSION.to_string()
            && metadata.role == "solver_critic_pair"
            && metadata.seed == seed
            && metadata.max_epochs == args.epochs as u32
            && metadata.train_instances == args.train_instances as u32
            && metadata.learning_rate_bits == args.learning_rate.to_bits()
            && metadata.dataset_sha256 == identity.dataset.dataset_sha256
            && metadata.pair_run_sha256.as_deref() == Some(identity.run_sha256)
            && metadata.train_split_sha256 == identity.dataset.train_split_sha256
            && metadata.validation_split_sha256 == identity.dataset.validation_split_sha256
            && metadata.test_split_sha256 == identity.dataset.test_split_sha256
            && metadata.teacher_model_sha256 == identity.dataset.teacher_model_sha256
            && metadata.planned_updates as usize == planned_updates,
        "paired Noesis checkpoint does not match this run, pair contract, or dataset"
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn write_pair_training_checkpoint(
    path: &Path,
    args: &Args,
    seed: u64,
    identity: &PairCheckpointIdentity<'_>,
    completed_updates: usize,
    pair: &SolverCriticPair,
    optimizer: &burn::optim::ModuleOptimizer,
) -> Result<()> {
    ensure!(
        identity.dataset.role == "solver_critic_pair",
        "paired checkpoint dataset identity has the wrong role"
    );
    let model_state = pair.clone().into_record().into_bytes()?.to_vec();
    let optimizer_state = optimizer.clone().into_bytes()?.to_vec();
    let planned_updates = args
        .epochs
        .checked_mul(args.train_instances)
        .ok_or_else(|| anyhow::anyhow!("paired Noesis update count overflow"))?;
    let metadata = NoesisTrainingCheckpointMetadata {
        format_version: CHECKPOINT_FORMAT_VERSION,
        trainer_id: "jev_lab.noesis_roles".into(),
        trainer_revision: env!("CARGO_PKG_VERSION").into(),
        architecture_id: MODULAR_NOESIS_ARCHITECTURE_ID.into(),
        architecture_revision: MODULAR_NOESIS_ARTIFACT_VERSION.to_string(),
        role: "solver_critic_pair".into(),
        seed,
        max_epochs: args.epochs as u32,
        train_instances: args.train_instances as u32,
        learning_rate_bits: args.learning_rate.to_bits(),
        dataset_sha256: identity.dataset.dataset_sha256.clone(),
        train_split_sha256: identity.dataset.train_split_sha256.clone(),
        validation_split_sha256: identity.dataset.validation_split_sha256.clone(),
        test_split_sha256: identity.dataset.test_split_sha256.clone(),
        teacher_model_sha256: identity.dataset.teacher_model_sha256.clone(),
        pair_run_sha256: Some(identity.run_sha256.to_owned()),
        completed_updates: completed_updates as u32,
        planned_updates: planned_updates as u32,
        model_state_sha256: format!("{:x}", Sha256::digest(&model_state)),
        optimizer_state_sha256: format!("{:x}", Sha256::digest(&optimizer_state)),
    };
    let bytes = encode_noesis_training_checkpoint(&metadata, &model_state, &optimizer_state)?;
    atomic_write_checkpoint(path, &bytes)
}

fn pair_episode_loss(
    pair: &SolverCriticPair,
    episode: &Episode,
    ce: &burn::nn::loss::CrossEntropyLoss,
    bce: &burn::nn::loss::BinaryCrossEntropyLoss,
    device: &Device,
) -> Result<Tensor<1>> {
    let first = episode
        .candidates
        .first()
        .ok_or_else(|| anyhow::anyhow!("empty Solver-Critic candidate pool"))?;
    let sender = pair.solver.forward_training(ModularNoesisTrainInput {
        observation: tensor2(episode.maze.observation.clone(), [CELLS, OBS_WIDTH], device),
        candidate_features: Tensor::zeros([CELLS, CANDIDATE_WIDTH], device),
        attention_mask: tensor2(episode.maze.mask.clone(), [CELLS, CELLS], device),
        peer_message: Tensor::zeros([CELLS, MESSAGE_WIDTH], device),
        latent: Tensor::zeros([CELLS, HIDDEN], device),
        memory: Tensor::zeros([1, HIDDEN], device),
        steps: REASON_STEPS,
    })?;
    let received_message = sender.peer_message.clone().repeat_dim(0, CELLS);
    let solver_loss = candidate_loss(
        &pair.solver,
        &episode.maze,
        first,
        NoesisMechanism::Solver,
        ce,
        None,
        device,
    )?;
    let mut critic_loss: Option<Tensor<1>> = None;
    let mut solver_feedback_loss: Option<Tensor<1>> = None;
    for candidate in &episode.candidates {
        // The Critic's learned reply is consumed by a second Solver pass.
        // Candidate features remain on the Critic side; the Solver receives
        // only its original observation and the bounded peer message.
        let critic_output = pair.critic.forward_training(ModularNoesisTrainInput {
            observation: tensor2(episode.maze.observation.clone(), [CELLS, OBS_WIDTH], device),
            candidate_features: tensor2(
                candidate.features.clone(),
                [CELLS, CANDIDATE_WIDTH],
                device,
            ),
            attention_mask: tensor2(episode.maze.mask.clone(), [CELLS, CELLS], device),
            peer_message: received_message.clone(),
            latent: Tensor::zeros([CELLS, HIDDEN], device),
            memory: Tensor::zeros([1, HIDDEN], device),
            steps: REASON_STEPS,
        })?;
        let feedback = critic_output.peer_message.repeat_dim(0, CELLS);
        let solver_feedback = candidate_loss_with_context(
            &pair.solver,
            &episode.maze,
            candidate,
            NoesisMechanism::Solver,
            ce,
            None,
            feedback,
            sender.latent.clone(),
            sender.memory.clone(),
            device,
        )?;
        solver_feedback_loss = Some(match solver_feedback_loss {
            Some(total) => total + solver_feedback,
            None => solver_feedback,
        });
        let loss = candidate_loss_with_peer(
            &pair.critic,
            &episode.maze,
            candidate,
            NoesisMechanism::Critic,
            ce,
            Some(bce),
            received_message.clone(),
            device,
        )?;
        critic_loss = Some(match critic_loss {
            Some(total) => total + loss,
            None => loss,
        });
    }
    Ok(
        critic_loss.ok_or_else(|| anyhow::anyhow!("empty Solver-Critic candidate pool"))?
            / episode.candidates.len() as f32
            + solver_loss * 0.25
            + solver_feedback_loss
                .ok_or_else(|| anyhow::anyhow!("empty Solver feedback candidate pool"))?
                / episode.candidates.len() as f32
                * 0.25,
    )
}

fn pair_mean_loss(
    pair: &SolverCriticPair,
    episodes: &[Episode],
    ce: &burn::nn::loss::CrossEntropyLoss,
    bce: &burn::nn::loss::BinaryCrossEntropyLoss,
    device: &Device,
) -> Result<f64> {
    ensure!(!episodes.is_empty(), "empty Solver-Critic episode set");
    let losses = episodes
        .iter()
        .map(|episode| pair_episode_loss(pair, episode, ce, bce, device))
        .collect::<Result<Vec<_>>>()?;
    Ok(losses
        .iter()
        .map(|loss| loss.clone().into_scalar::<f32>() as f64)
        .sum::<f64>()
        / losses.len() as f64)
}

fn pair_message_for_maze(
    solver: &ModularNoesisModel,
    maze: &Maze,
    device: &Device,
) -> Result<Vec<f32>> {
    let output = solver.forward_training(ModularNoesisTrainInput {
        observation: tensor2(maze.observation.clone(), [CELLS, OBS_WIDTH], device),
        candidate_features: Tensor::zeros([CELLS, CANDIDATE_WIDTH], device),
        attention_mask: tensor2(maze.mask.clone(), [CELLS, CELLS], device),
        peer_message: Tensor::zeros([CELLS, MESSAGE_WIDTH], device),
        latent: Tensor::zeros([CELLS, HIDDEN], device),
        memory: Tensor::zeros([1, HIDDEN], device),
        steps: REASON_STEPS,
    })?;
    let message = output.peer_message.into_data().try_to_vec::<f32>()?;
    ensure!(
        message.len() == MESSAGE_WIDTH && message.iter().all(|value| value.is_finite()),
        "Solver produced an invalid paired message"
    );
    Ok(message)
}

fn pair_messages(
    solver: &ModularNoesisModel,
    episodes: &[Episode],
    device: &Device,
) -> Result<Vec<Vec<f32>>> {
    episodes
        .iter()
        .map(|episode| pair_message_for_maze(solver, &episode.maze, device))
        .collect()
}

fn evaluate_pair_messages(
    critic: &ModularNoesisModel,
    episodes: &[Episode],
    messages: &[Vec<f32>],
    condition: &str,
    device: &Device,
) -> Result<PairAblationMetrics> {
    ensure!(
        !episodes.is_empty() && episodes.len() == messages.len(),
        "paired message count does not match evaluation cases"
    );
    let mut selected_success = 0usize;
    let mut candidate_count = 0usize;
    let mut total_score = 0.0f64;
    for (episode, message) in episodes.iter().zip(messages) {
        ensure!(
            message.len() == MESSAGE_WIDTH && message.iter().all(|value| value.is_finite()),
            "paired evaluation message has the wrong width or a non-finite value"
        );
        ensure!(
            !episode.candidates.is_empty(),
            "empty held-out candidate pool"
        );
        let peer = tensor2(message.clone(), [1, MESSAGE_WIDTH], device).repeat_dim(0, CELLS);
        let mut scores = Vec::with_capacity(episode.candidates.len());
        for candidate in &episode.candidates {
            let output = critic.forward_training(ModularNoesisTrainInput {
                observation: tensor2(episode.maze.observation.clone(), [CELLS, OBS_WIDTH], device),
                candidate_features: tensor2(
                    candidate.features.clone(),
                    [CELLS, CANDIDATE_WIDTH],
                    device,
                ),
                attention_mask: tensor2(episode.maze.mask.clone(), [CELLS, CELLS], device),
                peer_message: peer.clone(),
                latent: Tensor::zeros([CELLS, HIDDEN], device),
                memory: Tensor::zeros([1, HIDDEN], device),
                steps: REASON_STEPS,
            })?;
            let control_logits = output.control_logits.into_data().try_to_vec::<f32>()?;
            let score = softmax_at(&control_logits, 4) as f64;
            total_score += score;
            candidate_count += 1;
            scores.push((score, candidate.success));
        }
        let selected = scores
            .iter()
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .ok_or_else(|| anyhow::anyhow!("empty held-out candidate pool"))?;
        selected_success += usize::from(selected.1);
    }
    Ok(PairAblationMetrics {
        condition: condition.to_owned(),
        cases: episodes.len(),
        candidates: candidate_count,
        selected_success_rate: selected_success as f64 / episodes.len() as f64,
        mean_success_score: total_score / candidate_count.max(1) as f64,
    })
}

fn evaluate_pair_ablations(
    solver: &ModularNoesisModel,
    critic: &ModularNoesisModel,
    episodes: &[Episode],
    device: &Device,
) -> Result<Vec<PairAblationMetrics>> {
    let learned = pair_messages(solver, episodes, device)?;
    let zero = vec![vec![0.0; MESSAGE_WIDTH]; episodes.len()];
    let shuffled = if learned.len() > 1 {
        (0..learned.len())
            .map(|index| learned[(index + 1) % learned.len()].clone())
            .collect()
    } else {
        learned.clone()
    };
    let mut metrics = vec![
        evaluate_pair_messages(critic, episodes, &learned, "learned", device)?,
        evaluate_pair_messages(critic, episodes, &zero, "zero", device)?,
        evaluate_pair_messages(critic, episodes, &shuffled, "shuffled_next_case", device)?,
    ];
    metrics.extend(evaluate_solver_feedback_ablations(
        solver, critic, episodes, device,
    )?);
    Ok(metrics)
}

fn evaluate_solver_feedback_ablations(
    solver: &ModularNoesisModel,
    critic: &ModularNoesisModel,
    episodes: &[Episode],
    device: &Device,
) -> Result<Vec<PairAblationMetrics>> {
    ensure!(!episodes.is_empty(), "empty Solver feedback evaluation set");
    let mut feedbacks = Vec::with_capacity(episodes.len());
    for episode in episodes {
        let sender = solver.forward_training(ModularNoesisTrainInput {
            observation: tensor2(episode.maze.observation.clone(), [CELLS, OBS_WIDTH], device),
            candidate_features: Tensor::zeros([CELLS, CANDIDATE_WIDTH], device),
            attention_mask: tensor2(episode.maze.mask.clone(), [CELLS, CELLS], device),
            peer_message: Tensor::zeros([CELLS, MESSAGE_WIDTH], device),
            latent: Tensor::zeros([CELLS, HIDDEN], device),
            memory: Tensor::zeros([1, HIDDEN], device),
            steps: REASON_STEPS,
        })?;
        let solver_message = sender.peer_message.clone().repeat_dim(0, CELLS);
        let mut selected: Option<(f32, Vec<f32>)> = None;
        for candidate in &episode.candidates {
            let output = critic.forward_training(ModularNoesisTrainInput {
                observation: tensor2(episode.maze.observation.clone(), [CELLS, OBS_WIDTH], device),
                candidate_features: tensor2(
                    candidate.features.clone(),
                    [CELLS, CANDIDATE_WIDTH],
                    device,
                ),
                attention_mask: tensor2(episode.maze.mask.clone(), [CELLS, CELLS], device),
                peer_message: solver_message.clone(),
                latent: Tensor::zeros([CELLS, HIDDEN], device),
                memory: Tensor::zeros([1, HIDDEN], device),
                steps: REASON_STEPS,
            })?;
            let score = softmax_at(&output.control_logits.into_data().try_to_vec::<f32>()?, 4);
            let reply = output.peer_message.into_data().try_to_vec::<f32>()?;
            ensure!(
                reply.len() == MESSAGE_WIDTH && reply.iter().all(|value| value.is_finite()),
                "Critic produced an invalid feedback message"
            );
            if selected.as_ref().is_none_or(|(best, _)| score > *best) {
                selected = Some((score, reply));
            }
        }
        feedbacks.push(
            selected
                .ok_or_else(|| anyhow::anyhow!("empty held-out candidate pool"))?
                .1,
        );
    }
    let zero = vec![vec![0.0; MESSAGE_WIDTH]; episodes.len()];
    let shuffled = if feedbacks.len() > 1 {
        (0..feedbacks.len())
            .map(|index| feedbacks[(index + 1) % feedbacks.len()].clone())
            .collect()
    } else {
        feedbacks.clone()
    };
    let learned_metrics = evaluate_solver_feedback_condition(
        solver,
        episodes,
        &feedbacks,
        "feedback_learned",
        device,
    )?;
    let zero_metrics =
        evaluate_solver_feedback_condition(solver, episodes, &zero, "feedback_zero", device)?;
    let shuffled_metrics = evaluate_solver_feedback_condition(
        solver,
        episodes,
        &shuffled,
        "feedback_shuffled_next_case",
        device,
    )?;
    Ok(vec![learned_metrics, zero_metrics, shuffled_metrics])
}

fn evaluate_solver_feedback_condition(
    solver: &ModularNoesisModel,
    episodes: &[Episode],
    feedbacks: &[Vec<f32>],
    condition: &str,
    device: &Device,
) -> Result<PairAblationMetrics> {
    ensure!(
        episodes.len() == feedbacks.len(),
        "Solver feedback count does not match evaluation cases"
    );
    let mut successes = 0usize;
    let mut candidate_count = 0usize;
    let mut total_score = 0.0f64;
    for (episode, feedback) in episodes.iter().zip(feedbacks) {
        ensure!(
            feedback.len() == MESSAGE_WIDTH && feedback.iter().all(|value| value.is_finite()),
            "Solver feedback message has the wrong width or a non-finite value"
        );
        let sender = solver.forward_training(ModularNoesisTrainInput {
            observation: tensor2(episode.maze.observation.clone(), [CELLS, OBS_WIDTH], device),
            candidate_features: Tensor::zeros([CELLS, CANDIDATE_WIDTH], device),
            attention_mask: tensor2(episode.maze.mask.clone(), [CELLS, CELLS], device),
            peer_message: Tensor::zeros([CELLS, MESSAGE_WIDTH], device),
            latent: Tensor::zeros([CELLS, HIDDEN], device),
            memory: Tensor::zeros([1, HIDDEN], device),
            steps: REASON_STEPS,
        })?;
        let output = solver.forward_training(ModularNoesisTrainInput {
            observation: tensor2(episode.maze.observation.clone(), [CELLS, OBS_WIDTH], device),
            candidate_features: Tensor::zeros([CELLS, CANDIDATE_WIDTH], device),
            attention_mask: tensor2(episode.maze.mask.clone(), [CELLS, CELLS], device),
            peer_message: tensor2(feedback.clone(), [1, MESSAGE_WIDTH], device)
                .repeat_dim(0, CELLS),
            latent: sender.latent,
            memory: sender.memory,
            steps: REASON_STEPS,
        })?;
        let logits = output.candidate_logits.into_data().try_to_vec::<f32>()?;
        let route = rollout_from_logits(&episode.maze, &logits);
        successes += usize::from(route_is_success(&episode.maze, &route));
        total_score += route.len() as f64;
        candidate_count += episode.candidates.len();
    }
    Ok(PairAblationMetrics {
        condition: condition.to_owned(),
        cases: episodes.len(),
        candidates: candidate_count,
        selected_success_rate: successes as f64 / episodes.len() as f64,
        mean_success_score: total_score / episodes.len().max(1) as f64,
    })
}

fn episode_loss(
    model: &ModularNoesisModel,
    episode: &Episode,
    mechanism: NoesisMechanism,
    ce: &burn::nn::loss::CrossEntropyLoss,
    bce: Option<&burn::nn::loss::BinaryCrossEntropyLoss>,
    device: &Device,
) -> Result<Tensor<1>> {
    let mut total: Option<Tensor<1>> = None;
    for candidate in &episode.candidates {
        // A candidate is one independent reasoning episode. Reset its external
        // latent state and workspace to the same pristine values used by the
        // Engine's `initialize_state`; recurrence continues for REASON_STEPS
        // inside `forward_training` only. In particular, candidate order must
        // not leak state or memory into another candidate's score.
        let loss = candidate_loss(model, &episode.maze, candidate, mechanism, ce, bce, device)?;
        total = Some(match total {
            Some(accumulated) => accumulated + loss,
            None => loss,
        });
    }
    total.ok_or_else(|| anyhow::anyhow!("empty Noesis episode"))
}

fn candidate_loss(
    model: &ModularNoesisModel,
    maze: &Maze,
    candidate: &Candidate,
    mechanism: NoesisMechanism,
    ce: &burn::nn::loss::CrossEntropyLoss,
    bce: Option<&burn::nn::loss::BinaryCrossEntropyLoss>,
    device: &Device,
) -> Result<Tensor<1>> {
    candidate_loss_with_peer(
        model,
        maze,
        candidate,
        mechanism,
        ce,
        bce,
        Tensor::zeros([CELLS, MESSAGE_WIDTH], device),
        device,
    )
}

#[allow(clippy::too_many_arguments)]
fn candidate_loss_with_peer(
    model: &ModularNoesisModel,
    maze: &Maze,
    candidate: &Candidate,
    mechanism: NoesisMechanism,
    ce: &burn::nn::loss::CrossEntropyLoss,
    bce: Option<&burn::nn::loss::BinaryCrossEntropyLoss>,
    peer_message: Tensor<2>,
    device: &Device,
) -> Result<Tensor<1>> {
    candidate_loss_with_context(
        model,
        maze,
        candidate,
        mechanism,
        ce,
        bce,
        peer_message,
        Tensor::zeros([CELLS, HIDDEN], device),
        Tensor::zeros([1, HIDDEN], device),
        device,
    )
}

#[allow(clippy::too_many_arguments)]
fn candidate_loss_with_context(
    model: &ModularNoesisModel,
    maze: &Maze,
    candidate: &Candidate,
    mechanism: NoesisMechanism,
    ce: &burn::nn::loss::CrossEntropyLoss,
    bce: Option<&burn::nn::loss::BinaryCrossEntropyLoss>,
    peer_message: Tensor<2>,
    initial_latent: Tensor<2>,
    initial_memory: Tensor<2>,
    device: &Device,
) -> Result<Tensor<1>> {
    let candidate_features = if mechanism == NoesisMechanism::Solver {
        vec![0.0; CELLS * CANDIDATE_WIDTH]
    } else {
        candidate.features.clone()
    };
    let out = model.forward_training(ModularNoesisTrainInput {
        observation: tensor2(maze.observation.clone(), [CELLS, OBS_WIDTH], device),
        candidate_features: tensor2(candidate_features, [CELLS, CANDIDATE_WIDTH], device),
        attention_mask: tensor2(maze.mask.clone(), [CELLS, CELLS], device),
        peer_message,
        latent: initial_latent,
        memory: initial_memory,
        steps: REASON_STEPS,
    })?;
    let action_targets = if mechanism == NoesisMechanism::Explorer {
        candidate.explore_targets.clone()
    } else {
        candidate.action_targets.clone()
    };
    let mut action_loss = if mechanism == NoesisMechanism::Solver {
        let valid_action_logits = tensor2(
            maze.solver_valid_action_mask.clone(),
            [CELLS, OUTPUTS],
            device,
        );
        let masked_probabilities = burn::tensor::activation::softmax(
            // Masking is applied before softmax so illegal moves cannot
            // absorb probability mass during Solver training.
            out.candidate_logits + (valid_action_logits.clone().neg() + 1.0) * -10_000.0,
            1,
        );
        let valid_actions = tensor2(maze.solver_action_targets.clone(), [CELLS, OUTPUTS], device);
        let reachable = tensor2(maze.solver_reachable_mask.to_vec(), [CELLS, 1], device);
        let reachable_count = maze.solver_reachable_mask.iter().sum::<f32>().max(1.0);
        let valid_probability = (masked_probabilities * valid_actions)
            .sum_dim(1)
            .clamp_min(1.0e-8)
            .log();
        ((valid_probability * reachable).sum().mean() * -1.0) / reachable_count
    } else {
        let targets = Tensor::<1, Int>::from_data(TensorData::new(action_targets, [CELLS]), device);
        ce.forward(out.candidate_logits, targets)
    };
    if mechanism == NoesisMechanism::Critic {
        action_loss = action_loss * 0.1;
    }
    Ok(match bce {
        Some(bce) => {
            let control = Tensor::<1, Int>::from_data(
                TensorData::new(vec![candidate.control_target], [1]),
                device,
            );
            let diagnosis = Tensor::<2, Int>::from_data(
                TensorData::new(candidate.diagnosis_targets.clone(), [CELLS, 1]),
                device,
            );
            let control_loss = ce.forward(out.control_logits, control);
            let diagnosis_loss = bce.forward(out.diagnosis_logits, diagnosis);
            action_loss + control_loss + diagnosis_loss
        }
        None => action_loss,
    })
}

fn mean_loss(
    model: &ModularNoesisModel,
    mechanism: NoesisMechanism,
    episodes: &[Episode],
    device: &Device,
) -> Result<f64> {
    let ce = CrossEntropyLossConfig::new().init(device);
    let bce = BinaryCrossEntropyLossConfig::new()
        .with_logits(true)
        .init(device);
    let losses = episodes
        .iter()
        .map(|episode| {
            episode_loss(
                model,
                episode,
                mechanism,
                &ce,
                (mechanism != NoesisMechanism::Solver).then_some(&bce),
                device,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(losses
        .iter()
        .map(|loss| loss.clone().into_scalar::<f32>() as f64)
        .sum::<f64>()
        / episodes.len().max(1) as f64)
}

// Keeping the run context explicit makes it clear that each role uses the
// same fixed train/validation/test protocol and backend.
#[allow(clippy::too_many_arguments)]
fn evaluate_role(
    args: &Args,
    seed: u64,
    mechanism: NoesisMechanism,
    model: ModularNoesisModel,
    training: (f64, f64, f64),
    validation_loss: f64,
    test: &[Episode],
    device: &Device,
    solver_majority_action: Option<usize>,
) -> Result<RoleResult> {
    let mut action_correct = 0usize;
    let mut action_total = 0usize;
    let mut active_action_correct = 0usize;
    let mut active_action_total = 0usize;
    let mut control_correct = 0usize;
    let mut random_correct = 0usize;
    let mut continue_correct = 0usize;
    let mut controls_total = 0usize;
    let mut control_counts = [0usize; CONTROL_CLASSES];
    let mut test_success = 0usize;
    let mut candidates_total = 0usize;
    let mut solver_success = 0usize;
    let mut solver_total = 0usize;
    let mut search_success = 0usize;
    let mut search_total = 0usize;
    let mut learned_solver_sample_success = 0usize;
    let mut learned_solver_sample_total = 0usize;
    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ role_salt(mechanism) ^ 0x4556_414c);
    let mut pool_success_count = 0usize;
    let mut random_selected_success_count = 0usize;
    let mut model_selected_success_count = 0usize;
    let mut confidence_selected_success_count = 0usize;
    let mut shortest_selected_success_count = 0usize;
    let mut learned_pool_count = 0usize;
    let mut learned_pool_pass_count = 0usize;
    let mut learned_critic_success_count = 0usize;
    let mut learned_random_success_count = 0usize;
    let mut learned_shortest_success_count = 0usize;
    let mut solver_action_target_counts = [0usize; OUTPUTS];
    let mut solver_action_target_hits = [0usize; OUTPUTS];
    let mut solver_majority_hits = 0usize;
    let mut solver_reachable_states = 0usize;
    let mut solver_trajectory_successes = 0usize;
    let checkpoint = checkpoint_bytes(&model)?;
    let mut manifest = ModularNoesisManifest::for_model(
        format!("noesis.{}.maze.seed-{seed}", mechanism.canonical_name()),
        mechanism,
        &model,
        args.epochs as u64,
        &checkpoint,
    );
    if mechanism == NoesisMechanism::Solver {
        manifest.task_schema_id = Some(
            cogfabric_jev_model::modular_noesis::MODULAR_NOESIS_MAZE4X4_SOLVER_SCHEMA_ID.into(),
        );
    }
    let manifest_bytes = manifest.to_json_bytes()?;
    let loaded = LoadedModularNoesis::load_bytes(&manifest_bytes, &checkpoint, device.clone())?;

    for episode in test {
        if mechanism == NoesisMechanism::Solver {
            let solver_logits = solver_action_logits(&episode.maze, &model);
            for cell in 0..CELLS {
                if episode.maze.solver_reachable_mask[cell] == 0.0 {
                    continue;
                }
                solver_reachable_states += 1;
                let predicted = argmax(&solver_logits[cell * OUTPUTS..(cell + 1) * OUTPUTS]);
                if let Some(action) = solver_majority_action {
                    solver_majority_hits += usize::from(
                        episode.maze.solver_action_targets[cell * OUTPUTS + action] > 0.0,
                    );
                }
                for action in 0..OUTPUTS {
                    if episode.maze.solver_action_targets[cell * OUTPUTS + action] > 0.0 {
                        solver_action_target_counts[action] += 1;
                        solver_action_target_hits[action] += usize::from(predicted == action);
                    }
                }
            }
            let path = rollout_from_logits(&episode.maze, &solver_logits);
            solver_trajectory_successes += usize::from(route_is_success(&episode.maze, &path));
        }
        let mut pool_scores = Vec::new();
        for candidate in &episode.candidates {
            // Fixed-pool selection compares candidates from the same pristine
            // per-task cognitive state; a prior candidate's message/state
            // must not bias the next candidate's score by iteration order.
            let state =
                loaded.initialize_state((0..CELLS).map(|idx| format!("cell-{idx}")).collect())?;
            let candidate_features = if mechanism == NoesisMechanism::Solver {
                vec![0.0; CELLS * CANDIDATE_WIDTH]
            } else {
                candidate.features.clone()
            };
            let mut input =
                ModularNoesisInput::new(episode.maze.observation.clone(), candidate_features);
            if mechanism == NoesisMechanism::Critic {
                input =
                    input.with_candidate(cogfabric_jev_model::modular_noesis::TypedHypothesis {
                        id: format!("candidate-{candidates_total}"),
                        values: vec![
                            cogfabric_jev_model::modular_noesis::StructuredValue::IntegerVector(
                                candidate.path.iter().map(|value| *value as i64).collect(),
                            ),
                        ],
                        confidence: candidate.solver_confidence,
                        origin: NoesisMechanism::Solver,
                    });
            }
            let loaded_output = inference_from_model(&loaded, &input, state, episode)?;
            let control = argmax(&loaded_output.control_logits);
            control_correct += usize::from(control == candidate.control_target as usize);
            control_counts[candidate.control_target as usize] += 1;
            random_correct += usize::from(
                (rng.next_u32() as usize % CONTROL_CLASSES) == candidate.control_target as usize,
            );
            continue_correct += usize::from(candidate.control_target == 0);
            controls_total += 1;
            for (idx, target) in candidate.action_targets.iter().enumerate() {
                let logits = &loaded_output.candidate_logits[idx * OUTPUTS..(idx + 1) * OUTPUTS];
                let expected = if mechanism == NoesisMechanism::Explorer {
                    candidate.explore_targets[idx]
                } else {
                    *target
                };
                if mechanism != NoesisMechanism::Solver {
                    let correct = argmax(logits) == expected as usize;
                    action_correct += usize::from(correct);
                    action_total += 1;
                    if expected < 4 {
                        active_action_correct += usize::from(correct);
                        active_action_total += 1;
                    }
                }
            }
            test_success += usize::from(candidate.success);
            candidates_total += 1;
            if candidate.source == "solver" {
                solver_success += usize::from(candidate.success);
                solver_total += 1;
            } else if candidate.source == "solver_sampled" {
                learned_solver_sample_success += usize::from(candidate.success);
                learned_solver_sample_total += 1;
            } else {
                search_success += usize::from(candidate.success);
                search_total += 1;
            }
            pool_scores.push((
                softmax_at(&loaded_output.control_logits, 4),
                candidate.solver_confidence,
                candidate.path.len(),
                candidate.success,
                candidate.path.last() == Some(&episode.maze.goal),
                candidate.source == "solver_sampled",
            ));
        }
        pool_success_count += usize::from(pool_scores.iter().any(|entry| entry.3));
        let random_index = rng.next_u32() as usize % pool_scores.len();
        random_selected_success_count += usize::from(pool_scores[random_index].3);
        let model_index = pool_scores
            .iter()
            .enumerate()
            .max_by(|a, b| a.1 .0.total_cmp(&b.1 .0))
            .map(|pair| pair.0)
            .unwrap_or(0);
        model_selected_success_count += usize::from(pool_scores[model_index].3);
        let confidence_index = pool_scores
            .iter()
            .enumerate()
            .max_by(|a, b| a.1 .1.total_cmp(&b.1 .1))
            .map(|pair| pair.0)
            .unwrap_or(0);
        confidence_selected_success_count += usize::from(pool_scores[confidence_index].3);
        let shortest_index = pool_scores
            .iter()
            .enumerate()
            .filter(|pair| pair.1 .4)
            .min_by_key(|pair| pair.1 .2)
            .map(|pair| pair.0)
            .unwrap_or(0);
        shortest_selected_success_count += usize::from(pool_scores[shortest_index].3);

        if mechanism == NoesisMechanism::Critic {
            let learned_pool = pool_scores
                .iter()
                .filter(|entry| entry.5)
                .collect::<Vec<_>>();
            if !learned_pool.is_empty() {
                learned_pool_count += 1;
                learned_pool_pass_count += usize::from(learned_pool.iter().any(|entry| entry.3));
                let random = rng.next_u32() as usize % learned_pool.len();
                learned_random_success_count += usize::from(learned_pool[random].3);
                let critic = learned_pool
                    .iter()
                    .max_by(|a, b| a.0.total_cmp(&b.0))
                    .copied()
                    .unwrap();
                learned_critic_success_count += usize::from(critic.3);
                let shortest = learned_pool
                    .iter()
                    .filter(|entry| entry.4)
                    .min_by_key(|entry| entry.2)
                    .copied()
                    .unwrap_or(learned_pool[0]);
                learned_shortest_success_count += usize::from(shortest.3);
            }
        }
    }

    let (train_loss_start, train_loss_end, training_seconds) = training;
    let majority_control_correct = control_counts.iter().copied().max().unwrap_or(0);
    let role_dir = args.output_dir.join(format!("seed-{seed}"));
    fs::create_dir_all(&role_dir)?;
    let manifest_path = role_dir.join(format!("{}.manifest.json", mechanism.canonical_name()));
    let checkpoint_path = role_dir.join(format!("{}.manifest.bpk", mechanism.canonical_name()));
    if manifest_path.exists() || checkpoint_path.exists() {
        bail!("refusing to overwrite existing role artifact for seed {seed}");
    }
    fs::write(&manifest_path, &manifest_bytes)?;
    fs::write(&checkpoint_path, &checkpoint)?;
    // Verify the exact standard Engine loader path before reporting success.
    let reloaded = LoadedModularNoesis::load_bytes(
        &fs::read(&manifest_path)?,
        &fs::read(&checkpoint_path)?,
        device.clone(),
    )?;
    ensure!(
        reloaded.mechanism() == mechanism,
        "artifact role roundtrip mismatch"
    );
    Ok(RoleResult {
        seed,
        role: mechanism.canonical_name().into(),
        train_loss_start,
        train_loss_end,
        validation_loss,
        parameters: model.parameter_count(),
        optimizer_updates: args.epochs * args.train_instances,
        training_seconds,
        test_instances: args.test_instances,
        test_candidates: candidates_total,
        test_candidate_success_rate: test_success as f64 / candidates_total.max(1) as f64,
        pool_pass_at_k: pool_success_count as f64 / test.len().max(1) as f64,
        solver_pass_at_1: solver_success as f64 / solver_total.max(1) as f64,
        random_selected_success: (mechanism == NoesisMechanism::Critic)
            .then_some(random_selected_success_count as f64 / test.len().max(1) as f64),
        critic_selected_success: (mechanism == NoesisMechanism::Critic)
            .then_some(model_selected_success_count as f64 / test.len().max(1) as f64),
        confidence_selected_success: (mechanism == NoesisMechanism::Critic)
            .then_some(confidence_selected_success_count as f64 / test.len().max(1) as f64),
        shortest_path_selected_success: (mechanism == NoesisMechanism::Critic)
            .then_some(shortest_selected_success_count as f64 / test.len().max(1) as f64),
        oracle_selection_ceiling: (mechanism == NoesisMechanism::Critic)
            .then_some(pool_success_count as f64 / test.len().max(1) as f64),
        learned_only_pass_at_k: (mechanism == NoesisMechanism::Critic)
            .then_some(learned_pool_pass_count as f64 / learned_pool_count.max(1) as f64),
        learned_only_critic_selected_success: (mechanism == NoesisMechanism::Critic)
            .then_some(learned_critic_success_count as f64 / learned_pool_count.max(1) as f64),
        learned_only_random_selected_success: (mechanism == NoesisMechanism::Critic)
            .then_some(learned_random_success_count as f64 / learned_pool_count.max(1) as f64),
        learned_only_shortest_complete_success: (mechanism == NoesisMechanism::Critic)
            .then_some(learned_shortest_success_count as f64 / learned_pool_count.max(1) as f64),
        all_entity_action_accuracy: if mechanism == NoesisMechanism::Solver {
            solver_action_target_hits.iter().sum::<usize>() as f64
                / solver_action_target_counts.iter().sum::<usize>().max(1) as f64
        } else {
            action_correct as f64 / action_total.max(1) as f64
        },
        active_move_accuracy: if mechanism == NoesisMechanism::Solver {
            solver_action_target_hits[..4].iter().sum::<usize>() as f64
                / solver_action_target_counts[..4]
                    .iter()
                    .sum::<usize>()
                    .max(1) as f64
        } else {
            active_action_correct as f64 / active_action_total.max(1) as f64
        },
        control_accuracy: (mechanism != NoesisMechanism::Solver)
            .then_some(control_correct as f64 / controls_total.max(1) as f64),
        random_control_accuracy: (mechanism != NoesisMechanism::Solver)
            .then_some(random_correct as f64 / controls_total.max(1) as f64),
        always_continue_accuracy: (mechanism != NoesisMechanism::Solver)
            .then_some(continue_correct as f64 / controls_total.max(1) as f64),
        majority_control_accuracy: (mechanism != NoesisMechanism::Solver)
            .then_some(majority_control_correct as f64 / controls_total.max(1) as f64),
        solver_generated_success_rate: solver_success as f64 / solver_total.max(1) as f64,
        search_generated_success_rate: search_success as f64 / search_total.max(1) as f64,
        learned_solver_sample_success_rate: learned_solver_sample_success as f64
            / learned_solver_sample_total.max(1) as f64,
        solver_per_action_recall: (mechanism == NoesisMechanism::Solver).then(|| {
            (0..OUTPUTS)
                .map(|action| {
                    solver_action_target_hits[action] as f64
                        / solver_action_target_counts[action].max(1) as f64
                })
                .collect()
        }),
        solver_majority_action_baseline: (mechanism == NoesisMechanism::Solver)
            .then_some(solver_majority_hits as f64 / solver_reachable_states.max(1) as f64),
        solver_trajectory_success_rate: (mechanism == NoesisMechanism::Solver)
            .then_some(solver_trajectory_successes as f64 / test.len().max(1) as f64),
        checkpoint_sha256: manifest.checkpoint_sha256,
        manifest_path: manifest_path.display().to_string(),
        checkpoint_path: checkpoint_path.display().to_string(),
    })
}

fn inference_from_model(
    model: &LoadedModularNoesis,
    input: &ModularNoesisInput,
    state: cogfabric_jev_model::modular_noesis::ModularNoesisState,
    episode: &Episode,
) -> Result<InferOutput> {
    let output = model.infer_bounded(
        &episode
            .maze
            .mask
            .iter()
            .map(|value| *value as u8)
            .collect::<Vec<_>>(),
        &[0.0; MESSAGE_WIDTH],
        input,
        state,
        REASON_STEPS,
        1.0,
    )?;
    Ok(InferOutput {
        candidate_logits: output.candidate_logits,
        control_logits: output.control_logits,
    })
}

struct InferOutput {
    candidate_logits: Vec<f32>,
    control_logits: Vec<f32>,
}

fn artifact_manifest_for_eval(
    model: &ModularNoesisModel,
    mechanism: NoesisMechanism,
    seed: u64,
) -> Result<ModularNoesisManifest> {
    let bytes = checkpoint_bytes(model)?;
    let mut manifest = ModularNoesisManifest::for_model(
        format!("eval.{}.seed-{seed}", mechanism.canonical_name()),
        mechanism,
        model,
        1,
        &bytes,
    );
    if mechanism == NoesisMechanism::Solver {
        manifest.task_schema_id = Some(
            cogfabric_jev_model::modular_noesis::MODULAR_NOESIS_MAZE4X4_SOLVER_SCHEMA_ID.into(),
        );
    }
    Ok(manifest)
}

fn argmax(values: &[f32]) -> usize {
    values
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(index, _)| index)
        .unwrap_or(0)
}

fn softmax_at(values: &[f32], index: usize) -> f32 {
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let denominator = values.iter().map(|value| (*value - max).exp()).sum::<f32>();
    (values[index] - max).exp() / denominator.max(f32::MIN_POSITIVE)
}

fn new_model(mechanism: NoesisMechanism, device: &Device) -> Result<ModularNoesisModel> {
    ModularNoesisModel::new(
        mechanism,
        OBS_WIDTH,
        CANDIDATE_WIDTH,
        HIDDEN,
        MESSAGE_WIDTH,
        OUTPUTS,
        device,
    )
}

fn role_salt(mechanism: NoesisMechanism) -> u64 {
    match mechanism {
        NoesisMechanism::Solver => 0x51,
        NoesisMechanism::Critic => 0x52,
        NoesisMechanism::Explorer => 0x53,
        NoesisMechanism::Planner => 0x54,
        NoesisMechanism::Reflector => 0x55,
        NoesisMechanism::Verifier => 0x56,
    }
}

fn make_mazes(count: usize, seed: u64) -> Vec<Maze> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    (0..count)
        .map(|_| {
            let start = rng.next_u32() as usize % CELLS;
            let mut goal = rng.next_u32() as usize % CELLS;
            while goal == start {
                goal = rng.next_u32() as usize % CELLS;
            }
            let mut walls = (0..CELLS)
                .map(|_| rng.next_u32() % 100 < 25)
                .collect::<Vec<_>>();
            walls[start] = false;
            walls[goal] = false;
            if let Some(shortest) = shortest_path(&walls, start, goal, None) {
                return make_maze(walls, shortest, start, goal);
            }
            // Bounded fallback preserves the sampled endpoints and guarantees
            // that every generated instance has a valid route.
            walls.fill(false);
            let shortest =
                shortest_path(&walls, start, goal, None).expect("open grid is connected");
            make_maze(walls, shortest, start, goal)
        })
        .collect()
}

fn make_distinct_maze_splits(
    train_count: usize,
    validation_count: usize,
    test_count: usize,
    seed: u64,
) -> Result<(Vec<Maze>, Vec<Maze>, Vec<Maze>)> {
    let mut seen = std::collections::HashSet::new();
    let mut splits = Vec::with_capacity(3);
    for (split_index, count) in [train_count, validation_count, test_count]
        .into_iter()
        .enumerate()
    {
        let split_seed = seed ^ [0x0054_5241_494e, 0x0056_414c_4944, 0x0000_5445_5354][split_index];
        let mut mazes = Vec::with_capacity(count);
        for index in 0..count {
            let mut selected = None;
            for attempt in 0..10_000 {
                let candidate = make_mazes(1, maze_seed(split_seed, index, attempt))
                    .pop()
                    .expect("one maze was requested");
                let key = (candidate.start, candidate.goal, candidate.walls.clone());
                if seen.insert(key) {
                    selected = Some(candidate);
                    break;
                }
            }
            mazes.push(selected.ok_or_else(|| {
                anyhow::anyhow!("could not create a disjoint procedural maze split")
            })?);
        }
        splits.push(mazes);
    }
    let mut iter = splits.into_iter();
    Ok((
        iter.next().expect("three splits created"),
        iter.next().expect("three splits created"),
        iter.next().expect("three splits created"),
    ))
}

fn maze_seed(seed: u64, index: usize, attempt: usize) -> u64 {
    let mut value = seed
        ^ (index as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (attempt as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value ^= value >> 30;
    value = value.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value ^= value >> 27;
    value = value.wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

fn make_maze(walls: Vec<bool>, shortest: Vec<usize>, start: usize, goal: usize) -> Maze {
    let mut observation = Vec::with_capacity(CELLS * OBS_WIDTH);
    let mut mask = vec![0.0; CELLS * CELLS];
    for cell in 0..CELLS {
        let row = cell / SIDE;
        let col = cell % SIDE;
        let open_neighbors = neighbors(cell)
            .into_iter()
            .filter(|neighbor| !walls[*neighbor])
            .collect::<Vec<_>>();
        observation.extend([
            row as f32 / (SIDE - 1) as f32,
            col as f32 / (SIDE - 1) as f32,
            f32::from(!walls[cell]),
            f32::from(cell == start),
            f32::from(cell == goal),
            open_neighbors.len() as f32 / 4.0,
        ]);
        mask[cell * CELLS + cell] = 1.0;
        if !walls[cell] {
            for neighbor in open_neighbors {
                mask[cell * CELLS + neighbor] = 1.0;
            }
        }
    }
    let (solver_action_targets, solver_valid_action_mask, solver_reachable_mask) =
        all_state_shortest_action_targets(&walls, goal);
    Maze {
        start,
        goal,
        walls,
        observation,
        mask,
        shortest,
        solver_action_targets,
        solver_valid_action_mask,
        solver_reachable_mask,
    }
}

fn all_state_shortest_action_targets(
    walls: &[bool],
    goal: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut distances = vec![None; CELLS];
    let mut queue = std::collections::VecDeque::from([goal]);
    distances[goal] = Some(0usize);
    while let Some(cell) = queue.pop_front() {
        let next_distance = distances[cell].expect("queued cells have distances") + 1;
        for neighbor in neighbors(cell) {
            if !walls[neighbor] && distances[neighbor].is_none() {
                distances[neighbor] = Some(next_distance);
                queue.push_back(neighbor);
            }
        }
    }

    let mut targets = vec![0.0; CELLS * OUTPUTS];
    let mut valid_actions = vec![0.0; CELLS * OUTPUTS];
    let mut reachable = vec![0.0; CELLS];
    for cell in 0..CELLS {
        let Some(distance) = distances[cell] else {
            continue;
        };
        if walls[cell] {
            continue;
        }
        reachable[cell] = 1.0;
        if distance == 0 {
            targets[cell * OUTPUTS + 4] = 1.0;
            valid_actions[cell * OUTPUTS + 4] = 1.0;
            continue;
        }
        for neighbor in neighbors(cell) {
            if walls[neighbor] {
                continue;
            }
            if let Some(action) = direction(cell, neighbor) {
                valid_actions[cell * OUTPUTS + action] = 1.0;
                if distances[neighbor] == Some(distance - 1) {
                    targets[cell * OUTPUTS + action] = 1.0;
                }
            }
        }
    }
    (targets, valid_actions, reachable)
}

fn make_episodes(mazes: &[Maze], solver: &ModularNoesisModel, seed: u64) -> Vec<Episode> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    mazes
        .iter()
        .map(|maze| make_episode_with_solver(maze, solver, &mut rng))
        .collect()
}

fn make_episode_with_solver(
    maze: &Maze,
    solver: &ModularNoesisModel,
    rng: &mut ChaCha8Rng,
) -> Episode {
    let mut paths = vec![(maze.shortest.clone(), "search_bfs")];
    if let Some(path) = shortest_path(maze.walls.as_slice(), maze.start, maze.goal, Some(rng)) {
        paths.push((path, "search_randomized_bfs"));
    }
    paths.push((random_walk(maze, rng, 12), "search_random_walk"));
    paths.push((insert_loop(&maze.shortest, rng), "search_corrupted_loop"));
    let solver_logits = solver_action_logits(maze, solver);
    paths.push((rollout_from_logits(maze, &solver_logits), "solver"));
    for path in sampled_model_paths(maze, &solver_logits, rng, LEARNED_PROPOSALS_PER_MAZE) {
        paths.push((path, "solver_sampled"));
    }
    let candidates = paths
        .iter()
        .enumerate()
        .map(|(idx, (path, source))| {
            let alternative = paths
                .iter()
                .enumerate()
                .find(|(other_idx, (other, _))| {
                    *other_idx != idx && other.last() == Some(&maze.goal)
                })
                .map(|(_, (other, _))| other.as_slice())
                .unwrap_or(&maze.shortest);
            candidate_from_path(
                maze,
                path.clone(),
                source,
                alternative,
                route_confidence(&solver_logits, path),
            )
        })
        .collect::<Vec<_>>();
    Episode {
        maze: maze.clone(),
        candidates,
    }
}

fn candidate_from_path(
    maze: &Maze,
    path: Vec<usize>,
    source: &'static str,
    alternative_path: &[usize],
    solver_confidence: f32,
) -> Candidate {
    let mut features = vec![0.0; CELLS * CANDIDATE_WIDTH];
    let mut visited = [false; CELLS];
    let mut duplicate = None;
    for (step, cell) in path.iter().copied().enumerate() {
        if cell >= CELLS {
            continue;
        }
        if visited[cell] {
            duplicate = Some(cell);
            features[cell * CANDIDATE_WIDTH + 1] = 1.0;
        }
        visited[cell] = true;
        features[cell * CANDIDATE_WIDTH] = (step + 1) as f32 / path.len().max(1) as f32;
    }
    let mut invalid_step = None;
    for (step, edge) in path.windows(2).enumerate() {
        let (from, to) = (edge[0], edge[1]);
        if from >= CELLS || to >= CELLS || maze.walls[to] || direction(from, to).is_none() {
            invalid_step = Some((step, to.min(CELLS - 1)));
            break;
        }
    }
    let success = invalid_step.is_none() && duplicate.is_none() && path.last() == Some(&maze.goal);
    let control_target = if success {
        4
    } else if invalid_step.is_some() {
        1
    } else if duplicate.is_some() {
        3
    } else {
        0
    };
    let mut diagnosis_targets = vec![0i32; CELLS];
    if let Some((_, cell)) = invalid_step {
        diagnosis_targets[cell] = 1;
    }
    if let Some(cell) = duplicate {
        diagnosis_targets[cell] = 1;
    }
    let explore_targets = action_targets(alternative_path);
    let action_targets = action_targets(&maze.shortest);
    Candidate {
        path,
        features,
        action_targets,
        explore_targets,
        diagnosis_targets,
        solver_confidence,
        control_target,
        success,
        source,
    }
}

fn action_targets(path: &[usize]) -> Vec<i32> {
    let mut targets = vec![4i32; CELLS];
    for edge in path.windows(2) {
        if let Some(direction) = direction(edge[0], edge[1]) {
            targets[edge[0]] = direction as i32;
        }
    }
    targets
}

fn solver_action_logits(maze: &Maze, model: &ModularNoesisModel) -> Vec<f32> {
    let device = Device::flex();
    let manifest = artifact_manifest_for_eval(model, NoesisMechanism::Solver, 1)
        .expect("manifest creation is bounded");
    let state = model
        .initial_state(
            &manifest,
            (0..CELLS).map(|idx| format!("cell-{idx}")).collect(),
        )
        .expect("valid solver state");
    let input =
        ModularNoesisInput::new(maze.observation.clone(), vec![0.0; CELLS * CANDIDATE_WIDTH]);
    let out = model
        .infer_bounded(
            &manifest,
            &maze
                .mask
                .iter()
                .map(|value| *value as u8)
                .collect::<Vec<_>>(),
            &[0.0; MESSAGE_WIDTH],
            &input,
            state,
            REASON_STEPS,
            1.0,
            &device,
        )
        .expect("bounded solver rollout");
    out.candidate_logits
}

fn rollout_from_logits(maze: &Maze, logits: &[f32]) -> Vec<usize> {
    let mut path = vec![maze.start];
    let mut current = maze.start;
    for _ in 0..CELLS {
        let valid = &maze.solver_valid_action_mask[current * OUTPUTS..(current + 1) * OUTPUTS];
        let action = (0..OUTPUTS)
            .filter(|action| valid[*action] > 0.0)
            .max_by(|left, right| {
                logits[current * OUTPUTS + *left].total_cmp(&logits[current * OUTPUTS + *right])
            })
            .unwrap_or(4);
        if action == 4 {
            break;
        }
        let Some(next) = move_in_direction(current, action) else {
            break;
        };
        if maze.walls[next] {
            path.push(next);
            break;
        }
        if path.contains(&next) {
            path.push(next);
            break;
        }
        path.push(next);
        current = next;
        if current == maze.goal {
            break;
        }
    }
    path
}

fn sampled_model_paths(
    maze: &Maze,
    logits: &[f32],
    rng: &mut ChaCha8Rng,
    count: usize,
) -> Vec<Vec<usize>> {
    let mut routes = Vec::new();
    for _ in 0..count {
        let mut path = vec![maze.start];
        let mut current = maze.start;
        for _ in 0..CELLS {
            if current == maze.goal {
                break;
            }
            let row = &logits[current * OUTPUTS..(current + 1) * OUTPUTS];
            let valid = &maze.solver_valid_action_mask[current * OUTPUTS..(current + 1) * OUTPUTS];
            let action = sample_logits_masked(row, valid, rng);
            let Some(next) = move_in_direction(current, action) else {
                break;
            };
            path.push(next);
            current = next;
        }
        if !routes.contains(&path) {
            routes.push(path);
        }
    }
    routes
}

fn sample_logits_masked(logits: &[f32], valid: &[f32], rng: &mut ChaCha8Rng) -> usize {
    let max = (0..OUTPUTS)
        .filter(|action| valid[*action] > 0.0)
        .map(|action| logits[action])
        .fold(f32::NEG_INFINITY, f32::max);
    let weights = (0..OUTPUTS)
        .filter(|action| valid[*action] > 0.0)
        .map(|action| (action, (logits[action] - max).exp()))
        .collect::<Vec<_>>();
    let total = weights.iter().map(|(_, weight)| *weight).sum::<f32>();
    let mut target = (rng.next_u32() as f64 / u32::MAX as f64) as f32 * total;
    for (action, weight) in weights.iter().copied() {
        target -= weight;
        if target <= 0.0 {
            return action;
        }
    }
    weights.last().map_or(4, |entry| entry.0)
}

fn route_is_success(maze: &Maze, path: &[usize]) -> bool {
    path.first() == Some(&maze.start)
        && path.last() == Some(&maze.goal)
        && path.iter().all(|cell| *cell < CELLS && !maze.walls[*cell])
        && path
            .windows(2)
            .all(|edge| direction(edge[0], edge[1]).is_some())
        && path.iter().collect::<std::collections::HashSet<_>>().len() == path.len()
}

fn majority_solver_action(mazes: &[Maze]) -> usize {
    let mut counts = [0usize; OUTPUTS];
    for maze in mazes {
        for (index, target) in maze.solver_action_targets.iter().enumerate() {
            if *target > 0.0 {
                counts[index % OUTPUTS] += 1;
            }
        }
    }
    counts
        .iter()
        .enumerate()
        .max_by_key(|(_, count)| *count)
        .map_or(4, |(action, _)| action)
}

fn route_confidence(logits: &[f32], path: &[usize]) -> f32 {
    let mut log_probability = 0.0f32;
    let mut count = 0usize;
    for edge in path.windows(2) {
        if edge[0] >= CELLS {
            continue;
        }
        let Some(action) = direction(edge[0], edge[1]) else {
            return 0.0;
        };
        let row = &logits[edge[0] * OUTPUTS..(edge[0] + 1) * OUTPUTS];
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let normalizer = row.iter().map(|value| (*value - max).exp()).sum::<f32>();
        let probability = (row[action] - max).exp() / normalizer.max(f32::MIN_POSITIVE);
        log_probability += probability.max(f32::MIN_POSITIVE).ln();
        count += 1;
    }
    if count == 0 {
        0.0
    } else {
        (log_probability / count as f32).exp().clamp(0.0, 1.0)
    }
}

fn random_walk(maze: &Maze, rng: &mut ChaCha8Rng, steps: usize) -> Vec<usize> {
    let mut path = vec![maze.start];
    let mut current = maze.start;
    for _ in 0..steps {
        let direction = (rng.next_u32() % 4) as usize;
        let Some(next) = move_in_direction(current, direction) else {
            break;
        };
        path.push(next);
        if maze.walls[next] || next == maze.goal {
            break;
        }
        current = next;
    }
    path
}

fn insert_loop(path: &[usize], rng: &mut ChaCha8Rng) -> Vec<usize> {
    if path.len() < 3 {
        return path.to_vec();
    }
    let position = 1 + rng.next_u32() as usize % (path.len() - 2);
    let mut corrupted = path[..=position].to_vec();
    corrupted.push(path[position]);
    corrupted.extend_from_slice(&path[position + 1..]);
    corrupted
}

fn shortest_path(
    walls: &[bool],
    start: usize,
    goal: usize,
    mut rng: Option<&mut ChaCha8Rng>,
) -> Option<Vec<usize>> {
    let mut parent = [usize::MAX; CELLS];
    let mut queue = std::collections::VecDeque::from([start]);
    parent[start] = start;
    while let Some(cell) = queue.pop_front() {
        if cell == goal {
            let mut path = vec![goal];
            let mut current = goal;
            while current != start {
                current = parent[current];
                path.push(current);
            }
            path.reverse();
            return Some(path);
        }
        let mut next = neighbors(cell);
        if let Some(rng) = rng.as_deref_mut() {
            for i in (1..next.len()).rev() {
                let j = rng.next_u32() as usize % (i + 1);
                next.swap(i, j);
            }
        }
        for neighbor in next {
            if !walls[neighbor] && parent[neighbor] == usize::MAX {
                parent[neighbor] = cell;
                queue.push_back(neighbor);
            }
        }
    }
    None
}

fn neighbors(cell: usize) -> Vec<usize> {
    let mut result = Vec::with_capacity(4);
    for direction in 0..4 {
        if let Some(next) = move_in_direction(cell, direction) {
            result.push(next);
        }
    }
    result
}

fn move_in_direction(cell: usize, direction: usize) -> Option<usize> {
    let row = cell / SIDE;
    let col = cell % SIDE;
    match direction {
        0 if row > 0 => Some(cell - SIDE),
        1 if col + 1 < SIDE => Some(cell + 1),
        2 if row + 1 < SIDE => Some(cell + SIDE),
        3 if col > 0 => Some(cell - 1),
        _ => None,
    }
}

fn direction(from: usize, to: usize) -> Option<usize> {
    (0..4).find(|direction| move_in_direction(from, *direction) == Some(to))
}

fn tensor2(values: Vec<f32>, shape: [usize; 2], device: &Device) -> Tensor<2> {
    Tensor::from_data(TensorData::new(values, shape), device)
}

#[cfg(test)]
mod tests {
    use super::*;

    static MODEL_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn lock_model_tests() -> std::sync::MutexGuard<'static, ()> {
        MODEL_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    const START: usize = 0;
    const GOAL: usize = CELLS - 1;

    fn open_maze() -> Maze {
        let walls = vec![false; CELLS];
        let shortest = shortest_path(&walls, START, GOAL, None).unwrap();
        make_maze(walls, shortest, START, GOAL)
    }

    #[test]
    fn role_dataset_identity_binds_serialized_splits_and_teacher() {
        let (train, validation, test) = make_distinct_maze_splits(8, 4, 4, 17).unwrap();
        let first = dataset_identity(17, "solver", &train, &validation, &test, None).unwrap();
        let repeated = dataset_identity(17, "solver", &train, &validation, &test, None).unwrap();
        assert_eq!(first.train_split_sha256, repeated.train_split_sha256);
        assert_eq!(
            first.validation_split_sha256,
            repeated.validation_split_sha256
        );
        assert_eq!(first.test_split_sha256, repeated.test_split_sha256);
        assert_eq!(first.dataset_sha256, repeated.dataset_sha256);

        let mut changed_train = train.clone();
        changed_train[0].observation[0] += 1.0;
        let changed =
            dataset_identity(17, "solver", &changed_train, &validation, &test, None).unwrap();
        assert_ne!(first.train_split_sha256, changed.train_split_sha256);
        assert_ne!(first.dataset_sha256, changed.dataset_sha256);

        let teacher_bound = dataset_identity(
            17,
            "critic",
            &train,
            &validation,
            &test,
            Some("a".repeat(64)),
        )
        .unwrap();
        let other_teacher = dataset_identity(
            17,
            "critic",
            &train,
            &validation,
            &test,
            Some("b".repeat(64)),
        )
        .unwrap();
        assert_eq!(teacher_bound.dataset_sha256, other_teacher.dataset_sha256);
        assert_ne!(
            teacher_bound.teacher_model_sha256,
            other_teacher.teacher_model_sha256
        );
    }

    #[test]
    fn role_selection_supports_independent_training_without_changing_all_mode() {
        assert!(role_selected("all", NoesisMechanism::Solver));
        assert!(role_selected("all", NoesisMechanism::Critic));
        assert!(role_selected("solver", NoesisMechanism::Solver));
        assert!(!role_selected("solver", NoesisMechanism::Critic));
        assert!(role_selected("reflector", NoesisMechanism::Reflector));
        assert!(!role_selected("reflector", NoesisMechanism::Planner));
    }

    #[test]
    fn update_preflight_counts_teacher_and_selected_role() {
        let args = |role: &str, seeds: usize, train: usize, epochs: usize| Args {
            describe: false,
            prepare_only: false,
            output_dir: PathBuf::from("/tmp/noesis-role-budget-artifacts"),
            report: PathBuf::from("/tmp/noesis-role-budget-report.json"),
            seeds: (0..seeds as u64).collect(),
            train_instances: train,
            validation_instances: 4,
            test_instances: 4,
            epochs,
            learning_rate: 0.001,
            checkpoint_state: None,
            resume_state: None,
            expected_dataset_sha256: None,
            expected_train_split_sha256: None,
            expected_validation_split_sha256: None,
            expected_test_split_sha256: None,
            expected_pair_run_sha256: None,
            role: role.to_owned(),
        };
        assert_eq!(
            planned_optimizer_updates(&args("solver", 1, 8, 2)).unwrap(),
            16
        );
        assert_eq!(
            planned_optimizer_updates(&args("critic", 1, 8, 2)).unwrap(),
            32
        );
        assert_eq!(
            planned_optimizer_updates(&args("all", 1, 8, 2)).unwrap(),
            80
        );
        assert_eq!(
            planned_optimizer_updates(&args("solver_critic_pair", 1, 8, 2)).unwrap(),
            48
        );
        assert!(planned_optimizer_updates(&args("all", 8, 10_000, 1000)).is_err());
    }

    #[test]
    fn interrupted_role_training_restores_model_adam_and_exact_update_position() {
        let _model_guard = lock_model_tests();
        let seed = 620;
        let (train, validation, test) = make_distinct_maze_splits(8, 4, 4, seed).unwrap();
        let identity = dataset_identity(seed, "solver", &train, &validation, &test, None).unwrap();
        let episodes = train
            .iter()
            .map(|maze| {
                let mut teacher = candidate_from_path(
                    maze,
                    maze.shortest.clone(),
                    "search_bfs",
                    &maze.shortest,
                    0.0,
                );
                teacher.features.fill(0.0);
                Episode {
                    maze: maze.clone(),
                    candidates: vec![teacher],
                }
            })
            .collect::<Vec<_>>();
        let root = std::env::temp_dir().join(format!("noesis-resume-{}", uuid::Uuid::new_v4()));
        fs::create_dir(&root).unwrap();
        let checkpoint_path = root.join("resume.state");
        let mut args = Args {
            describe: false,
            prepare_only: false,
            output_dir: root.join("artifacts"),
            report: root.join("report.json"),
            seeds: vec![seed],
            train_instances: 8,
            validation_instances: 4,
            test_instances: 4,
            epochs: 2,
            learning_rate: 0.001,
            checkpoint_state: None,
            resume_state: None,
            expected_dataset_sha256: Some(identity.dataset_sha256.clone()),
            expected_train_split_sha256: Some(identity.train_split_sha256.clone()),
            expected_validation_split_sha256: Some(identity.validation_split_sha256.clone()),
            expected_test_split_sha256: Some(identity.test_split_sha256.clone()),
            expected_pair_run_sha256: None,
            role: "solver".into(),
        };
        let device = Device::flex().autodiff();
        device.seed(seed ^ role_salt(NoesisMechanism::Solver));
        let mut uninterrupted = new_model(NoesisMechanism::Solver, &device).unwrap();
        let initial_model_record = uninterrupted
            .clone()
            .into_record()
            .into_bytes()
            .unwrap()
            .to_vec();
        let initial_uninterrupted =
            mean_loss(&uninterrupted, NoesisMechanism::Solver, &episodes, &device).unwrap();
        train_model(
            &args,
            NoesisMechanism::Solver,
            &mut uninterrupted,
            &episodes,
            &device,
            Some(&identity),
        )
        .unwrap();

        args.checkpoint_state = Some(checkpoint_path.clone());
        let interrupted_device = Device::flex().autodiff();
        interrupted_device.seed(seed ^ role_salt(NoesisMechanism::Solver));
        let mut interrupted = new_model(NoesisMechanism::Solver, &interrupted_device)
            .unwrap()
            .try_load_record(
                ModuleRecord::from_bytes(Bytes::from_bytes_vec(initial_model_record)).unwrap(),
            )
            .unwrap();
        let initial_interrupted = mean_loss(
            &interrupted,
            NoesisMechanism::Solver,
            &episodes,
            &interrupted_device,
        )
        .unwrap();
        assert!((initial_uninterrupted - initial_interrupted).abs() < 1e-8);
        train_model_until(
            &args,
            NoesisMechanism::Solver,
            &mut interrupted,
            &episodes,
            &interrupted_device,
            Some(&identity),
            Some(4),
        )
        .unwrap();
        let saved =
            decode_noesis_training_checkpoint(&read_checkpoint_state(&checkpoint_path).unwrap())
                .unwrap();
        assert_eq!(saved.metadata.completed_updates, 4);

        args.resume_state = Some(checkpoint_path.clone());
        let resumed_device = Device::flex().autodiff();
        resumed_device.seed(seed ^ role_salt(NoesisMechanism::Solver));
        let mut resumed = new_model(NoesisMechanism::Solver, &resumed_device).unwrap();
        train_model(
            &args,
            NoesisMechanism::Solver,
            &mut resumed,
            &episodes,
            &resumed_device,
            Some(&identity),
        )
        .unwrap();
        let uninterrupted_loss =
            mean_loss(&uninterrupted, NoesisMechanism::Solver, &episodes, &device).unwrap();
        let resumed_loss = mean_loss(
            &resumed,
            NoesisMechanism::Solver,
            &episodes,
            &resumed_device,
        )
        .unwrap();
        assert!(
            (uninterrupted_loss - resumed_loss).abs() < 1e-8,
            "resumed training loss {resumed_loss} differs from uninterrupted {uninterrupted_loss}"
        );

        args.epochs = 3;
        let incompatible_device = Device::flex().autodiff();
        incompatible_device.seed(seed ^ role_salt(NoesisMechanism::Solver));
        let mut incompatible = new_model(NoesisMechanism::Solver, &incompatible_device).unwrap();
        assert!(train_model(
            &args,
            NoesisMechanism::Solver,
            &mut incompatible,
            &episodes,
            &incompatible_device,
            Some(&identity),
        )
        .is_err());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn interrupted_pair_training_restores_both_models_and_adam_state() {
        let _model_guard = lock_model_tests();
        let seed = 620;
        let (train, validation, test) = make_distinct_maze_splits(8, 4, 4, seed).unwrap();
        let root =
            std::env::temp_dir().join(format!("noesis-pair-resume-{}", uuid::Uuid::new_v4()));
        fs::create_dir(&root).unwrap();
        let checkpoint_path = root.join("pair.state");
        let mut args = Args {
            describe: false,
            prepare_only: false,
            output_dir: root.join("artifacts"),
            report: root.join("report.json"),
            seeds: vec![seed],
            train_instances: 8,
            validation_instances: 4,
            test_instances: 4,
            epochs: 2,
            learning_rate: 0.001,
            checkpoint_state: None,
            resume_state: None,
            expected_dataset_sha256: None,
            expected_train_split_sha256: None,
            expected_validation_split_sha256: None,
            expected_test_split_sha256: None,
            expected_pair_run_sha256: None,
            role: "solver_critic_pair".into(),
        };
        let warm_device = Device::flex();
        let (warm_solver, _) = train_solver(&args, seed, &train, &warm_device, None).unwrap();
        let teacher_sha256 = noesis_model_weight_sha256(&warm_solver).unwrap();
        let train_episodes = make_episodes(&train, &warm_solver, seed ^ 0x534f_4c56);
        let validation_episodes = make_episodes(&validation, &warm_solver, seed ^ 0x0056_414c_4944);
        let test_episodes = make_episodes(&test, &warm_solver, seed ^ 0x5445_5354);
        let role_splits = dataset_identity(
            seed,
            "role_episodes",
            &train_episodes,
            &validation_episodes,
            &test_episodes,
            Some(teacher_sha256.clone()),
        )
        .unwrap();
        let pair_dataset = dataset_identity_from_hashes(
            seed,
            "solver_critic_pair",
            role_splits.train_split_sha256.clone(),
            role_splits.validation_split_sha256.clone(),
            role_splits.test_split_sha256.clone(),
            Some(teacher_sha256.clone()),
        )
        .unwrap();
        let run_identity = PairTrainingRunIdentity {
            format_version: 2,
            trainer_revision: env!("CARGO_PKG_VERSION"),
            direction: "solver_critic_bidirectional",
            message_schema_id: MODULAR_NOESIS_BIDIRECTIONAL_PAIR_SCHEMA_ID,
            message_width: MESSAGE_WIDTH,
            ablation_protocol: "learned_zero_next_case_shuffled_over_identical_ordered_pools",
            seed,
            epochs: args.epochs,
            learning_rate: args.learning_rate,
            initial_solver_weights_sha256: &teacher_sha256,
            train_split_sha256: &role_splits.train_split_sha256,
            validation_split_sha256: &role_splits.validation_split_sha256,
            test_split_sha256: &role_splits.test_split_sha256,
            train_candidate_pool_sha256: &serialized_sha256(&train_episodes).unwrap(),
            validation_candidate_pool_sha256: &serialized_sha256(&validation_episodes).unwrap(),
            test_candidate_pool_sha256: &serialized_sha256(&test_episodes).unwrap(),
        };
        let run_sha256 = serialized_sha256(&run_identity).unwrap();
        let identity = PairCheckpointIdentity {
            dataset: &pair_dataset,
            run_sha256: &run_sha256,
        };

        let uninterrupted_device = Device::flex();
        let (uninterrupted, uninterrupted_metrics) = train_solver_critic_pair(
            &args,
            seed,
            warm_solver.clone(),
            &train_episodes,
            &uninterrupted_device,
            &identity,
            None,
        )
        .unwrap();

        args.checkpoint_state = Some(checkpoint_path.clone());
        let interrupted_device = Device::flex();
        train_solver_critic_pair(
            &args,
            seed,
            warm_solver.clone(),
            &train_episodes,
            &interrupted_device,
            &identity,
            Some(8),
        )
        .unwrap();
        let saved =
            decode_noesis_training_checkpoint(&read_checkpoint_state(&checkpoint_path).unwrap())
                .unwrap();
        assert_eq!(saved.metadata.role, "solver_critic_pair");
        assert_eq!(saved.metadata.completed_updates, 8);
        assert_eq!(saved.metadata.planned_updates, 16);
        assert_eq!(saved.metadata.dataset_sha256, pair_dataset.dataset_sha256);
        assert_eq!(
            saved.metadata.pair_run_sha256.as_deref(),
            Some(run_sha256.as_str())
        );
        assert_eq!(saved.metadata.teacher_model_sha256, Some(teacher_sha256));

        args.resume_state = Some(checkpoint_path.clone());
        let resumed_device = Device::flex();
        let (resumed, resumed_metrics) = train_solver_critic_pair(
            &args,
            seed,
            warm_solver.clone(),
            &train_episodes,
            &resumed_device,
            &identity,
            None,
        )
        .unwrap();
        assert!(
            (uninterrupted_metrics.1 - resumed_metrics.1).abs() < 1e-8,
            "resumed pair loss {} differs from uninterrupted {}",
            resumed_metrics.1,
            uninterrupted_metrics.1
        );
        for mechanism in [NoesisMechanism::Solver, NoesisMechanism::Critic] {
            let uninterrupted_loss = mean_loss(
                match mechanism {
                    NoesisMechanism::Solver => &uninterrupted.solver,
                    NoesisMechanism::Critic => &uninterrupted.critic,
                    _ => unreachable!(),
                },
                mechanism,
                &train_episodes,
                &Device::flex(),
            )
            .unwrap();
            let resumed_loss = mean_loss(
                match mechanism {
                    NoesisMechanism::Solver => &resumed.solver,
                    NoesisMechanism::Critic => &resumed.critic,
                    _ => unreachable!(),
                },
                mechanism,
                &train_episodes,
                &Device::flex(),
            )
            .unwrap();
            assert!(
                (uninterrupted_loss - resumed_loss).abs() < 1e-8,
                "resumed {:?} loss {} differs from uninterrupted {}",
                mechanism,
                resumed_loss,
                uninterrupted_loss
            );
        }

        let changed_run = PairCheckpointIdentity {
            dataset: &pair_dataset,
            run_sha256: &"0".repeat(64),
        };
        assert!(train_solver_critic_pair(
            &args,
            seed,
            warm_solver.clone(),
            &train_episodes,
            &Device::flex(),
            &changed_run,
            None,
        )
        .is_err());

        let mut tampered = fs::read(&checkpoint_path).unwrap();
        let last = tampered.len() - 1;
        tampered[last] ^= 1;
        fs::write(&checkpoint_path, tampered).unwrap();
        assert!(train_solver_critic_pair(
            &args,
            seed,
            warm_solver,
            &train_episodes,
            &Device::flex(),
            &identity,
            None,
        )
        .is_err());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn job_dataset_pins_are_checked_before_the_selected_role_training_step() {
        let identity = RoleDatasetIdentity {
            seed: 991,
            role: "solver".into(),
            train_split_sha256: "b".repeat(64),
            validation_split_sha256: "c".repeat(64),
            test_split_sha256: "d".repeat(64),
            dataset_sha256: "a".repeat(64),
            teacher_model_sha256: None,
        };
        let args = Args {
            describe: false,
            prepare_only: false,
            output_dir: PathBuf::from("/tmp/noesis-role-budget-artifacts"),
            report: PathBuf::from("/tmp/noesis-role-budget-report.json"),
            seeds: vec![991],
            train_instances: 8,
            validation_instances: 4,
            test_instances: 4,
            epochs: 1,
            learning_rate: 0.001,
            checkpoint_state: None,
            resume_state: None,
            expected_dataset_sha256: Some("a".repeat(64)),
            expected_train_split_sha256: Some("b".repeat(64)),
            expected_validation_split_sha256: Some("c".repeat(64)),
            expected_test_split_sha256: Some("d".repeat(64)),
            expected_pair_run_sha256: None,
            role: "solver".into(),
        };
        verify_expected_dataset_identity(&args, &identity).unwrap();
        let mut mismatched = identity;
        mismatched.test_split_sha256 = "e".repeat(64);
        assert!(verify_expected_dataset_identity(&args, &mismatched).is_err());
    }

    #[test]
    fn trainer_descriptor_pins_cpu_architecture_roles_and_parameter_bound() {
        let descriptor = trainer_descriptor().unwrap();
        assert_eq!(descriptor.trainer_id, "jev_lab.noesis_roles");
        assert_eq!(descriptor.trainer_revision, env!("CARGO_PKG_VERSION"));
        assert_eq!(descriptor.architecture_id, MODULAR_NOESIS_ARCHITECTURE_ID);
        assert_eq!(descriptor.architecture_revision, "2");
        assert_eq!(descriptor.device, "flex-cpu");
        assert_eq!(descriptor.parameter_count, 9_912);
        assert_eq!(descriptor.max_optimizer_updates, 20_000);
        assert_eq!(descriptor.roles.len(), 6);
        assert_eq!(descriptor.pair_parameter_count, 19_824);
    }

    #[test]
    fn solver_targets_cover_reachable_cells_and_only_stop_at_goal() {
        let maze = open_maze();
        assert!(maze.solver_reachable_mask.iter().all(|value| *value == 1.0));
        let start = &maze.solver_action_targets[START * OUTPUTS..(START + 1) * OUTPUTS];
        assert_eq!(start.iter().filter(|value| **value > 0.0).count(), 2);
        let goal = &maze.solver_action_targets[GOAL * OUTPUTS..(GOAL + 1) * OUTPUTS];
        assert_eq!(goal, &[0.0, 0.0, 0.0, 0.0, 1.0]);
        for cell in 0..GOAL {
            assert_eq!(maze.solver_action_targets[cell * OUTPUTS + 4], 0.0);
        }
        for cell in 0..CELLS {
            for action in 0..OUTPUTS {
                assert!(
                    maze.solver_action_targets[cell * OUTPUTS + action]
                        <= maze.solver_valid_action_mask[cell * OUTPUTS + action]
                );
            }
        }
    }

    #[test]
    fn unreachable_cells_are_ignored_and_illegal_actions_are_masked() {
        let mut walls = vec![true; CELLS];
        for cell in [0, 1, 2, 3, 7, 11, 15] {
            walls[cell] = false;
        }
        let shortest = shortest_path(&walls, START, GOAL, None).unwrap();
        let maze = make_maze(walls, shortest, START, GOAL);
        assert_eq!(maze.solver_reachable_mask[5], 0.0);
        assert!(maze.solver_action_targets[5 * OUTPUTS..(5 + 1) * OUTPUTS]
            .iter()
            .all(|value| *value == 0.0));
        for cell in 0..CELLS {
            if maze.solver_reachable_mask[cell] == 1.0 {
                assert!(
                    maze.solver_valid_action_mask[cell * OUTPUTS..(cell + 1) * OUTPUTS]
                        .iter()
                        .any(|value| *value > 0.0)
                );
            }
        }
    }

    #[test]
    fn solver_overfits_a_small_maze_and_executes_a_complete_route() {
        let _model_guard = lock_model_tests();
        let maze = open_maze();
        let mut teacher = candidate_from_path(
            &maze,
            maze.shortest.clone(),
            "search_bfs",
            &maze.shortest,
            0.0,
        );
        teacher.features.fill(0.0);
        let episode = Episode {
            maze: maze.clone(),
            candidates: vec![teacher],
        };
        let args = Args {
            describe: false,
            prepare_only: false,
            output_dir: PathBuf::from("/tmp/jev-noesis-test-artifacts"),
            report: PathBuf::from("/tmp/jev-noesis-test-report.json"),
            seeds: vec![3],
            train_instances: 8,
            validation_instances: 4,
            test_instances: 4,
            epochs: 80,
            learning_rate: 0.003,
            checkpoint_state: None,
            resume_state: None,
            expected_dataset_sha256: None,
            expected_train_split_sha256: None,
            expected_validation_split_sha256: None,
            expected_test_split_sha256: None,
            expected_pair_run_sha256: None,
            role: "all".to_owned(),
        };
        let device = Device::flex();
        let (solver, (start_loss, end_loss, _)) =
            train_solver(&args, 3, std::slice::from_ref(&maze), &device, None).unwrap();
        assert!(
            end_loss < start_loss * 0.5,
            "loss did not overfit: {start_loss} -> {end_loss}"
        );
        let logits = solver_action_logits(&maze, &solver);
        let path = rollout_from_logits(&maze, &logits);
        assert!(route_is_success(&maze, &path), "incomplete route: {path:?}");
        assert_eq!(episode.candidates[0].features.iter().sum::<f32>(), 0.0);
    }

    #[test]
    fn receiver_loss_updates_the_senders_communication_projection() {
        let _model_guard = lock_model_tests();
        let device = Device::flex().autodiff();
        device.seed(79);
        let sender = new_model(NoesisMechanism::Solver, &device).unwrap();
        let receiver = new_model(NoesisMechanism::Critic, &device).unwrap();
        let before = checkpoint_bytes(&sender).unwrap();
        let zeros = || Tensor::zeros([CELLS, MESSAGE_WIDTH], &device);
        let sender_output = sender
            .forward_training(ModularNoesisTrainInput {
                observation: Tensor::zeros([CELLS, OBS_WIDTH], &device),
                candidate_features: Tensor::zeros([CELLS, CANDIDATE_WIDTH], &device),
                attention_mask: Tensor::eye(CELLS, &device),
                peer_message: zeros(),
                latent: Tensor::zeros([CELLS, HIDDEN], &device),
                memory: Tensor::zeros([1, HIDDEN], &device),
                steps: 1,
            })
            .unwrap();
        assert_eq!(sender_output.peer_message.dims(), [1, MESSAGE_WIDTH]);
        let receiver_output = receiver
            .forward_training(ModularNoesisTrainInput {
                observation: Tensor::zeros([CELLS, OBS_WIDTH], &device),
                candidate_features: Tensor::zeros([CELLS, CANDIDATE_WIDTH], &device),
                attention_mask: Tensor::eye(CELLS, &device),
                peer_message: sender_output.peer_message.repeat_dim(0, CELLS),
                latent: Tensor::zeros([CELLS, HIDDEN], &device),
                memory: Tensor::zeros([1, HIDDEN], &device),
                steps: 1,
            })
            .unwrap();
        let targets = Tensor::<1, Int>::zeros([CELLS], &device);
        let loss = CrossEntropyLossConfig::new()
            .init(&device)
            .forward(receiver_output.candidate_logits, targets);
        let gradients = GradientsParams::from_grads(loss.backward(), &sender);
        let updated = AdamConfig::new().init().step(0.001, sender, gradients);
        assert_ne!(before, checkpoint_bytes(&updated).unwrap());
    }

    #[test]
    fn paired_ablation_uses_identical_pools_and_sender_message_ignores_labels() {
        let _model_guard = lock_model_tests();
        let device = Device::flex();
        let solver = new_model(NoesisMechanism::Solver, &device).unwrap();
        let critic = new_model(NoesisMechanism::Critic, &device).unwrap();
        let mazes = make_mazes(4, 619);
        let episodes = make_episodes(&mazes, &solver, 620);
        let pool_sha256 = serialized_sha256(&episodes).unwrap();
        let messages = pair_messages(&solver, &episodes, &device).unwrap();
        let metrics = evaluate_pair_ablations(&solver, &critic, &episodes, &device).unwrap();
        assert_eq!(metrics.len(), 6);
        assert!(metrics.iter().all(|metric| metric.cases == episodes.len()));
        assert!(metrics.iter().all(|metric| metric.candidates
            == episodes.iter().map(|e| e.candidates.len()).sum::<usize>()));
        assert_eq!(
            metrics
                .iter()
                .map(|m| m.condition.as_str())
                .collect::<Vec<_>>(),
            [
                "learned",
                "zero",
                "shuffled_next_case",
                "feedback_learned",
                "feedback_zero",
                "feedback_shuffled_next_case"
            ]
        );

        let mut changed_labels = episodes.clone();
        for episode in &mut changed_labels {
            for candidate in &mut episode.candidates {
                candidate.success = !candidate.success;
                candidate.control_target = (candidate.control_target + 1) % CONTROL_CLASSES as i32;
            }
        }
        assert_eq!(
            messages,
            pair_messages(&solver, &changed_labels, &device).unwrap(),
            "sender input must be independent of candidate outcome labels"
        );
        assert_eq!(pool_sha256, serialized_sha256(&episodes).unwrap());
    }

    #[test]
    fn paired_training_step_updates_solver_and_critic_artifacts() {
        let _model_guard = lock_model_tests();
        let device = Device::flex().autodiff();
        device.seed(621);
        let maze = open_maze();
        let episode = Episode {
            candidates: vec![
                candidate_from_path(
                    &maze,
                    maze.shortest.clone(),
                    "search_bfs",
                    &maze.shortest,
                    0.0,
                ),
                candidate_from_path(
                    &maze,
                    random_walk(&maze, &mut ChaCha8Rng::seed_from_u64(622), 8),
                    "search_random_walk",
                    &maze.shortest,
                    0.0,
                ),
            ],
            maze,
        };
        let pair = SolverCriticPair {
            solver: new_model(NoesisMechanism::Solver, &device).unwrap(),
            critic: new_model(NoesisMechanism::Critic, &device).unwrap(),
        };
        let sender_before = checkpoint_bytes(&pair.solver).unwrap();
        let receiver_before = checkpoint_bytes(&pair.critic).unwrap();
        let ce = CrossEntropyLossConfig::new().init(&device);
        let bce = BinaryCrossEntropyLossConfig::new()
            .with_logits(true)
            .init(&device);
        let loss = pair_episode_loss(&pair, &episode, &ce, &bce, &device).unwrap();
        let gradients = GradientsParams::from_grads(loss.backward(), &pair);
        let updated = AdamConfig::new().init().step(0.001, pair, gradients);
        assert_ne!(sender_before, checkpoint_bytes(&updated.solver).unwrap());
        assert_ne!(receiver_before, checkpoint_bytes(&updated.critic).unwrap());
    }

    #[test]
    fn randomized_endpoint_splits_are_disjoint_and_include_longer_routes() {
        let (train, validation, test) = make_distinct_maze_splits(48, 24, 24, 101).unwrap();
        let key = |maze: &Maze| (maze.start, maze.goal, maze.walls.clone());
        let train_keys = train
            .iter()
            .map(key)
            .collect::<std::collections::HashSet<_>>();
        let validation_keys = validation
            .iter()
            .map(key)
            .collect::<std::collections::HashSet<_>>();
        let test_keys = test
            .iter()
            .map(key)
            .collect::<std::collections::HashSet<_>>();
        assert!(train_keys.is_disjoint(&validation_keys));
        assert!(train_keys.is_disjoint(&test_keys));
        assert!(validation_keys.is_disjoint(&test_keys));
        assert!(
            train
                .iter()
                .map(|maze| (maze.start, maze.goal))
                .collect::<std::collections::HashSet<_>>()
                .len()
                > 16
        );
        assert!(train.iter().map(|maze| maze.shortest.len()).max().unwrap() > 5);
    }

    #[test]
    fn solver_validation_ignores_candidate_features_like_training_and_inference() {
        let _model_guard = lock_model_tests();
        let device = Device::flex();
        let maze = open_maze();
        let mut candidate = candidate_from_path(
            &maze,
            maze.shortest.clone(),
            "search_bfs",
            &maze.shortest,
            0.0,
        );
        let conditioned = candidate.clone();
        candidate.features.fill(0.0);
        let episode_zero = Episode {
            maze: maze.clone(),
            candidates: vec![candidate],
        };
        let episode_conditioned = Episode {
            maze,
            candidates: vec![conditioned],
        };
        let model = new_model(NoesisMechanism::Solver, &device).unwrap();
        let ce = CrossEntropyLossConfig::new().init(&device);
        let loss_zero = episode_loss(
            &model,
            &episode_zero,
            NoesisMechanism::Solver,
            &ce,
            None,
            &device,
        )
        .unwrap()
        .into_scalar::<f32>();
        let loss_conditioned = episode_loss(
            &model,
            &episode_conditioned,
            NoesisMechanism::Solver,
            &ce,
            None,
            &device,
        )
        .unwrap()
        .into_scalar::<f32>();
        assert_eq!(loss_zero, loss_conditioned);
    }

    #[test]
    fn candidate_loss_is_invariant_to_candidate_order_for_every_role() {
        let _model_guard = lock_model_tests();
        let device = Device::flex();
        let maze = open_maze();
        let route_a = maze.shortest.clone();
        let route_b = vec![START, 4, 8, 12, 13, 14, GOAL];
        let candidate_a = candidate_from_path(&maze, route_a.clone(), "test_a", &route_b, 0.8);
        let candidate_b = candidate_from_path(&maze, route_b.clone(), "test_b", &route_a, 0.6);
        let forward = Episode {
            maze: maze.clone(),
            candidates: vec![candidate_a.clone(), candidate_b.clone()],
        };
        let reversed = Episode {
            maze: maze.clone(),
            candidates: vec![candidate_b, candidate_a],
        };
        let ce = CrossEntropyLossConfig::new().init(&device);
        let bce = BinaryCrossEntropyLossConfig::new()
            .with_logits(true)
            .init(&device);

        for mechanism in [
            NoesisMechanism::Solver,
            NoesisMechanism::Critic,
            NoesisMechanism::Explorer,
            NoesisMechanism::Planner,
            NoesisMechanism::Reflector,
        ] {
            let model = new_model(mechanism, &device).unwrap();
            let loss_forward = episode_loss(
                &model,
                &forward,
                mechanism,
                &ce,
                (mechanism != NoesisMechanism::Solver).then_some(&bce),
                &device,
            )
            .unwrap()
            .into_scalar::<f32>();
            let loss_reversed = episode_loss(
                &model,
                &reversed,
                mechanism,
                &ce,
                (mechanism != NoesisMechanism::Solver).then_some(&bce),
                &device,
            )
            .unwrap()
            .into_scalar::<f32>();
            assert!(
                (loss_forward - loss_reversed).abs() < 1.0e-6,
                "{} candidate order changed loss: {loss_forward} vs {loss_reversed}",
                mechanism.canonical_name()
            );
        }
    }

    #[test]
    fn candidate_training_matches_pristine_engine_inference_for_every_role() {
        let _model_guard = lock_model_tests();
        let device = Device::flex();
        let maze = open_maze();
        let route = maze.shortest.clone();
        let candidate = candidate_from_path(&maze, route.clone(), "test", &route, 0.7);
        for mechanism in [
            NoesisMechanism::Solver,
            NoesisMechanism::Critic,
            NoesisMechanism::Explorer,
            NoesisMechanism::Planner,
            NoesisMechanism::Reflector,
        ] {
            let model = new_model(mechanism, &device).unwrap();
            let checkpoint = checkpoint_bytes(&model).unwrap();
            let manifest = ModularNoesisManifest::for_model(
                format!("candidate-semantics.{}.test", mechanism.canonical_name()),
                mechanism,
                &model,
                1,
                &checkpoint,
            );
            let manifest_bytes = manifest.to_json_bytes().unwrap();
            let loaded =
                LoadedModularNoesis::load_bytes(&manifest_bytes, &checkpoint, device.clone())
                    .unwrap();
            let candidate_features = if mechanism == NoesisMechanism::Solver {
                vec![0.0; CELLS * CANDIDATE_WIDTH]
            } else {
                candidate.features.clone()
            };
            let mut input =
                ModularNoesisInput::new(maze.observation.clone(), candidate_features.clone());
            if mechanism == NoesisMechanism::Critic {
                input =
                    input.with_candidate(cogfabric_jev_model::modular_noesis::TypedHypothesis {
                        id: "candidate-semantics.test".into(),
                        values: vec![
                            cogfabric_jev_model::modular_noesis::StructuredValue::IntegerVector(
                                candidate.path.iter().map(|value| *value as i64).collect(),
                            ),
                        ],
                        confidence: candidate.solver_confidence,
                        origin: NoesisMechanism::Solver,
                    });
            }
            let initial_state = loaded
                .initialize_state((0..CELLS).map(|id| format!("cell-{id}")).collect())
                .unwrap();
            assert!(initial_state.latent.iter().all(|value| *value == 0.0));
            assert!(initial_state.memory.iter().all(|value| *value == 0.0));
            let inferred = loaded
                .infer_bounded(
                    &maze
                        .mask
                        .iter()
                        .map(|value| *value as u8)
                        .collect::<Vec<_>>(),
                    &[0.0; MESSAGE_WIDTH],
                    &input,
                    initial_state,
                    REASON_STEPS,
                    1.0,
                )
                .unwrap();

            let trained = model
                .forward_training(ModularNoesisTrainInput {
                    observation: tensor2(maze.observation.clone(), [CELLS, OBS_WIDTH], &device),
                    candidate_features: tensor2(
                        candidate_features,
                        [CELLS, CANDIDATE_WIDTH],
                        &device,
                    ),
                    attention_mask: tensor2(maze.mask.clone(), [CELLS, CELLS], &device),
                    peer_message: Tensor::zeros([CELLS, MESSAGE_WIDTH], &device),
                    latent: Tensor::zeros([CELLS, HIDDEN], &device),
                    memory: Tensor::zeros([1, HIDDEN], &device),
                    steps: REASON_STEPS,
                })
                .unwrap();
            let trained_logits = trained
                .candidate_logits
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            assert_eq!(trained_logits, inferred.candidate_logits);
        }
    }

    #[test]
    fn learned_candidate_pool_contains_only_solver_sampled_paths() {
        let _model_guard = lock_model_tests();
        let maze = open_maze();
        let device = Device::flex();
        let model = new_model(NoesisMechanism::Solver, &device).unwrap();
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let episode = make_episode_with_solver(&maze, &model, &mut rng);
        let learned = episode
            .candidates
            .iter()
            .filter(|candidate| candidate.source == "solver_sampled")
            .collect::<Vec<_>>();
        assert!(!learned.is_empty());
        assert!(learned.iter().all(|candidate| {
            let path = &candidate.path;
            path.first() == Some(&maze.start)
                && path.windows(2).all(|edge| {
                    direction(edge[0], edge[1]).is_some()
                        && !maze.walls[edge[1]]
                        && maze.solver_valid_action_mask
                            [edge[0] * OUTPUTS + direction(edge[0], edge[1]).unwrap()]
                            > 0.0
                })
        }));
        assert!(episode
            .candidates
            .iter()
            .any(|candidate| candidate.source == "search_bfs"));
    }
}
