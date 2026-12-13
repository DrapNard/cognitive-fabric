//! Outcome-supervise a task-specific Praxis maze-executor dispatcher.
//!
//! The deterministic teacher labels a bounded choice between available native
//! executors. The trained model still has no authority: Engine-side capability,
//! candidate, call-budget and maze-verifier checks remain mandatory.

use anyhow::{bail, ensure, Context, Result};
use burn::{
    module::Module,
    nn::loss::CrossEntropyLossConfig,
    optim::{AdamConfig, GradientsParams},
    tensor::{Device, Int, Tensor, TensorData},
};
use clap::Parser;
use cogfabric_jev_model::{
    checkpoint_bytes, cpu_device,
    praxis_task_schema::{
        action_from_logits, MazeExecutorAction, MazeExecutorObservation, ACTION_COUNT,
        ACTION_SCHEMA_ID, OBSERVATION_SCHEMA_ID, OBSERVATION_WIDTH,
    },
    ArtifactManifest, CognitiveRole, LoadedJevArtifact, PraxisModel, ARTIFACT_ARCHITECTURE_ID,
};
use rand_chacha::ChaCha8Rng;
use rand_core::{RngCore, SeedableRng};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs,
    os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt},
    path::PathBuf,
};

const TRAINER_ID: &str = "jev_lab.praxis_maze_dispatch";
const TRAINER_REVISION: &str = "0.1.0";
const EXPERIMENT: &str = "jev_praxis_maze_executor_dispatch_v1";
const HIDDEN_WIDTH: usize = 32;
const MESSAGE_WIDTH: usize = 8;
const PARAMETER_COUNT: usize = 6_764;
const MAX_EXAMPLES: usize = 10_000;
const MAX_UPDATES: usize = 20_000;

#[derive(Parser)]
#[command(about = "Train a bounded native Praxis maze executor dispatcher")]
struct Args {
    #[arg(long, default_value_t = 64)]
    train_examples: usize,
    #[arg(long, default_value_t = 32)]
    validation_examples: usize,
    #[arg(long, default_value_t = 32)]
    test_examples: usize,
    #[arg(long, default_value_t = 5)]
    epochs: usize,
    #[arg(long, default_value_t = 0.001)]
    learning_rate: f64,
    #[arg(long, default_value_t = 827)]
    seed: u64,
    #[arg(long)]
    output_dir: Option<PathBuf>,
    #[arg(long)]
    prepare_only: bool,
    /// Permit a pre-created empty private output directory used by a supervisor.
    #[arg(long)]
    allow_existing_output: bool,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
struct DatasetIdentity {
    generator_id: String,
    generator_revision: String,
    train_split_sha256: String,
    validation_split_sha256: String,
    test_split_sha256: String,
    dataset_sha256: String,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
struct TrainingExample {
    observation: MazeExecutorObservation,
    label: u8,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct PreparationReport {
    format_version: u16,
    experiment: String,
    trainer_id: String,
    trainer_revision: String,
    architecture_id: String,
    architecture_revision: String,
    observation_schema_id: String,
    action_schema_id: String,
    role: String,
    seed: u64,
    train_examples: u32,
    validation_examples: u32,
    test_examples: u32,
    epochs: u32,
    learning_rate_micros: u32,
    max_optimizer_updates: u32,
    parameter_count: u32,
    dataset_identities: DatasetIdentity,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct TrainingReport {
    format_version: u16,
    experiment: String,
    status: String,
    trainer_id: String,
    trainer_revision: String,
    architecture_id: String,
    architecture_revision: String,
    observation_schema_id: String,
    action_schema_id: String,
    role: String,
    seed: u64,
    train_examples: u32,
    validation_examples: u32,
    test_examples: u32,
    epochs: u32,
    optimizer_updates: u32,
    parameter_count: u32,
    learning_rate_micros: u32,
    validation_dispatch_accuracy: f64,
    test_dispatch_accuracy: f64,
    evaluator_id: String,
    evaluator_independent: bool,
    dataset_identities: DatasetIdentity,
    caveat: String,
}

fn learning_rate_micros(value: f64) -> Result<u32> {
    let scaled = value * 1_000_000.0;
    ensure!(
        scaled.is_finite() && (10.0..=50_000.0).contains(&scaled),
        "Learning rate is outside the task trainer bounds"
    );
    let rounded = scaled.round();
    ensure!(
        (scaled - rounded).abs() < 0.001,
        "Learning rate must have at most six decimal places"
    );
    Ok(rounded as u32)
}

fn validate_args(args: &Args) -> Result<(u32, u32)> {
    ensure!(
        (8..=MAX_EXAMPLES).contains(&args.train_examples)
            && (4..=MAX_EXAMPLES).contains(&args.validation_examples)
            && (4..=MAX_EXAMPLES).contains(&args.test_examples)
            && (1..=100).contains(&args.epochs),
        "Praxis maze-dispatch data or epoch count exceeds bounds"
    );
    let updates = args
        .train_examples
        .checked_mul(args.epochs)
        .filter(|updates| *updates <= MAX_UPDATES)
        .context("Praxis maze-dispatch update budget exceeds its limit")?;
    let rate = learning_rate_micros(args.learning_rate)?;
    Ok((u32::try_from(updates)?, rate))
}

fn mix_seed(seed: u64, domain: u64, index: usize) -> u64 {
    let mut value = seed ^ domain ^ (index as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    value ^= value >> 30;
    value = value.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value ^= value >> 27;
    value = value.wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

fn shortest_distance(walls: u16, start: u8, goal: u8) -> Option<usize> {
    use std::collections::VecDeque;
    let mut distances = [usize::MAX; 16];
    let mut queue = VecDeque::from([start as usize]);
    distances[start as usize] = 0;
    while let Some(cell) = queue.pop_front() {
        if cell == goal as usize {
            return Some(distances[cell]);
        }
        let row = cell / 4;
        let column = cell % 4;
        for next in [
            row.checked_sub(1).map(|r| r * 4 + column),
            (row < 3).then_some((row + 1) * 4 + column),
            column.checked_sub(1).map(|c| row * 4 + c),
            (column < 3).then_some(row * 4 + column + 1),
        ]
        .into_iter()
        .flatten()
        {
            if walls & (1 << next) == 0 && distances[next] == usize::MAX {
                distances[next] = distances[cell] + 1;
                queue.push_back(next);
            }
        }
    }
    None
}

fn teacher_action(observation: MazeExecutorObservation, distance: usize) -> MazeExecutorAction {
    match (observation.solver_available, observation.pair_available) {
        (false, false) => MazeExecutorAction::Reject,
        (false, true) => MazeExecutorAction::SolverCriticPair,
        (true, false) => MazeExecutorAction::NativeSolver,
        (true, true) if distance >= 6 => MazeExecutorAction::SolverCriticPair,
        (true, true) => MazeExecutorAction::NativeSolver,
    }
}

fn example(seed: u64) -> Result<TrainingExample> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    for _ in 0..64 {
        let start = (rng.next_u32() % 16) as u8;
        let mut goal = (rng.next_u32() % 15) as u8;
        if goal >= start {
            goal += 1;
        }
        let mut walls = 0_u16;
        for cell in 0..16 {
            if cell as u8 != start && cell as u8 != goal && rng.next_u32() % 5 == 0 {
                walls |= 1 << cell;
            }
        }
        let Some(distance) = shortest_distance(walls, start, goal) else {
            continue;
        };
        let call_limit = [1_u8, 2, 3, 4, 8][(rng.next_u32() % 5) as usize];
        let remaining_calls = (rng.next_u32() % (u32::from(call_limit) + 1)) as u8;
        let solver_available = remaining_calls >= 1 && rng.next_u32() % 4 != 0;
        let pair_available = call_limit >= 3 && remaining_calls >= 3 && rng.next_u32() % 3 != 0;
        let observation = MazeExecutorObservation {
            walls,
            start,
            goal,
            solver_available,
            pair_available,
            remaining_calls,
            call_limit,
        };
        let label = teacher_action(observation, distance) as u8;
        observation.encode()?;
        observation.validate_action(MazeExecutorAction::try_from(label as usize)?)?;
        return Ok(TrainingExample { observation, label });
    }
    bail!("Could not generate a reachable bounded maze example")
}

fn split(seed: u64, domain: u64, count: usize) -> Result<Vec<TrainingExample>> {
    (0..count)
        .map(|index| example(mix_seed(seed, domain, index)))
        .collect()
}

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn identities(args: &Args) -> Result<DatasetIdentity> {
    let train = split(args.seed, 0x0054_5241_494e, args.train_examples)?;
    let validation = split(args.seed, 0x0056_414c_4944, args.validation_examples)?;
    let test = split(args.seed, 0x5445_5354, args.test_examples)?;
    let train_split_sha256 = sha256(&serde_json::to_vec(&train)?);
    let validation_split_sha256 = sha256(&serde_json::to_vec(&validation)?);
    let test_split_sha256 = sha256(&serde_json::to_vec(&test)?);
    let mut dataset = Sha256::new();
    dataset.update(b"jev-praxis-maze-dispatch-dataset-v1\0");
    for hash in [
        &train_split_sha256,
        &validation_split_sha256,
        &test_split_sha256,
    ] {
        dataset.update(hash.as_bytes());
    }
    Ok(DatasetIdentity {
        generator_id: "jev_lab.praxis_maze_dispatch".into(),
        generator_revision: "1".into(),
        train_split_sha256,
        validation_split_sha256,
        test_split_sha256,
        dataset_sha256: format!("{:x}", dataset.finalize()),
    })
}

fn preparation(args: &Args, updates: u32, rate: u32) -> Result<PreparationReport> {
    Ok(PreparationReport {
        format_version: 1,
        experiment: "jev_praxis_maze_dispatch_dataset_preparation_v1".into(),
        trainer_id: TRAINER_ID.into(),
        trainer_revision: TRAINER_REVISION.into(),
        architecture_id: ARTIFACT_ARCHITECTURE_ID.into(),
        architecture_revision: "2".into(),
        observation_schema_id: OBSERVATION_SCHEMA_ID.into(),
        action_schema_id: ACTION_SCHEMA_ID.into(),
        role: "praxis".into(),
        seed: args.seed,
        train_examples: u32::try_from(args.train_examples)?,
        validation_examples: u32::try_from(args.validation_examples)?,
        test_examples: u32::try_from(args.test_examples)?,
        epochs: u32::try_from(args.epochs)?,
        learning_rate_micros: rate,
        max_optimizer_updates: updates,
        parameter_count: PARAMETER_COUNT as u32,
        dataset_identities: identities(args)?,
    })
}

fn accuracy(model: &PraxisModel, device: &Device, examples: &[TrainingExample]) -> Result<f64> {
    let mut correct = 0_usize;
    for example in examples {
        let features = example.observation.encode()?;
        let output = model.forward(
            Tensor::from_data(
                TensorData::new(features.to_vec(), [1, OBSERVATION_WIDTH]),
                device,
            ),
            model.core.initial_state(1, device)?,
            Tensor::zeros([1, MESSAGE_WIDTH], device),
        )?;
        let logits = output.action_logits.into_data().try_to_vec::<f32>()?;
        let predicted = action_from_logits(&logits)? as usize;
        correct += usize::from(predicted == example.label as usize);
    }
    Ok(correct as f64 / examples.len() as f64)
}

fn output_directory(path: &std::path::Path, allow_existing: bool) -> Result<()> {
    if path.exists() {
        let metadata = fs::symlink_metadata(path)?;
        ensure!(
            allow_existing && metadata.is_dir() && !metadata.file_type().is_symlink(),
            "Output path must be a new directory or an approved existing directory"
        );
        ensure!(
            metadata.permissions().mode() & 0o077 == 0,
            "Existing output directory must not grant group or other access"
        );
        ensure!(
            fs::read_dir(path)?.next().is_none(),
            "Praxis output directory must be empty"
        );
    } else {
        let mut builder = fs::DirBuilder::new();
        builder.mode(0o700).create(path)?;
    }
    Ok(())
}

fn write_private(path: &std::path::Path, bytes: &[u8]) -> Result<()> {
    use std::io::Write;
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW)
        .open(path)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(())
}

fn run() -> Result<()> {
    let args = Args::parse();
    let (updates, rate) = validate_args(&args)?;
    let prepared = preparation(&args, updates, rate)?;
    if args.prepare_only {
        println!("{}", serde_json::to_string_pretty(&prepared)?);
        return Ok(());
    }
    let train = split(args.seed, 0x0054_5241_494e, args.train_examples)?;
    let validation = split(args.seed, 0x0056_414c_4944, args.validation_examples)?;
    let test = split(args.seed, 0x5445_5354, args.test_examples)?;
    let device = cpu_device();
    device.seed(args.seed);
    let autodiff = device.clone().autodiff();
    let mut model = PraxisModel::new(
        OBSERVATION_WIDTH,
        HIDDEN_WIDTH,
        MESSAGE_WIDTH,
        ACTION_COUNT,
        &autodiff,
    )?;
    ensure!(
        model.parameter_count() == PARAMETER_COUNT,
        "Praxis maze-dispatch parameter contract changed"
    );
    let mut optimizer = AdamConfig::new().init();
    let cross_entropy = CrossEntropyLossConfig::new().init(&autodiff);
    for _epoch in 0..args.epochs {
        for example in &train {
            let features = example.observation.encode()?;
            let output = model.forward(
                Tensor::from_data(
                    TensorData::new(features.to_vec(), [1, OBSERVATION_WIDTH]),
                    &autodiff,
                ),
                model.core.initial_state(1, &autodiff)?,
                Tensor::zeros([1, MESSAGE_WIDTH], &autodiff),
            )?;
            let target = Tensor::<1, Int>::from_data(
                TensorData::new(vec![i32::from(example.label)], [1]),
                &autodiff,
            );
            let loss = cross_entropy.forward(output.action_logits, target).mean();
            let gradients = GradientsParams::from_grads(loss.backward(), &model);
            model = optimizer.step(args.learning_rate, model, gradients);
        }
    }
    let model = model.valid();
    let validation_accuracy = accuracy(&model, &device, &validation)?;
    let test_accuracy = accuracy(&model, &device, &test)?;
    let report = TrainingReport {
        format_version: 1,
        experiment: EXPERIMENT.into(),
        status: "experimental_not_engine_integrated".into(),
        trainer_id: TRAINER_ID.into(),
        trainer_revision: TRAINER_REVISION.into(),
        architecture_id: ARTIFACT_ARCHITECTURE_ID.into(),
        architecture_revision: "2".into(),
        observation_schema_id: OBSERVATION_SCHEMA_ID.into(),
        action_schema_id: ACTION_SCHEMA_ID.into(),
        role: "praxis".into(),
        seed: args.seed,
        train_examples: prepared.train_examples,
        validation_examples: prepared.validation_examples,
        test_examples: prepared.test_examples,
        epochs: prepared.epochs,
        optimizer_updates: updates,
        parameter_count: model.parameter_count() as u32,
        learning_rate_micros: rate,
        validation_dispatch_accuracy: validation_accuracy,
        test_dispatch_accuracy: test_accuracy,
        evaluator_id: "praxis_maze_dispatch.same_runner_test_split.v1".into(),
        evaluator_independent: false,
        dataset_identities: prepared.dataset_identities.clone(),
        caveat: "Procedural synthetic maze routing-choice labels. Same-runner held-out accuracy measures agreement with the deterministic teacher, not executor quality, independent capability, neural safety, or general reasoning.".into(),
    };
    if let Some(directory) = &args.output_dir {
        output_directory(directory, args.allow_existing_output)?;
        let checkpoint = checkpoint_bytes(&model)?;
        let manifest = ArtifactManifest::for_praxis_maze_executor_dispatch(
            "praxis.maze-executor-dispatch.v1",
            &model,
            u64::from(updates),
            &checkpoint,
        )?;
        let manifest_bytes = manifest.to_json_bytes()?;
        LoadedJevArtifact::load_bytes(
            &manifest_bytes,
            &checkpoint,
            CognitiveRole::Praxis,
            cpu_device(),
        )?;
        write_private(&directory.join("praxis-maze-dispatch.bpk"), &checkpoint)?;
        write_private(&directory.join("praxis.manifest.json"), &manifest_bytes)?;
        write_private(
            &directory.join("report.json"),
            &serde_json::to_vec_pretty(&report)?,
        )?;
    }
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("{error:#}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_splits_are_deterministic_and_disjoint() {
        let args = Args::try_parse_from([
            "praxis_maze_dispatch",
            "--train-examples",
            "8",
            "--validation-examples",
            "4",
            "--test-examples",
            "4",
        ])
        .unwrap();
        let first = preparation(&args, 40, 1000).unwrap();
        let second = preparation(&args, 40, 1000).unwrap();
        assert_eq!(first.dataset_identities, second.dataset_identities);
        assert_ne!(
            first.dataset_identities.train_split_sha256,
            first.dataset_identities.validation_split_sha256
        );
        assert_ne!(
            first.dataset_identities.train_split_sha256,
            first.dataset_identities.test_split_sha256
        );
    }

    #[test]
    fn teacher_respects_executor_availability_and_complexity() {
        let obs = MazeExecutorObservation {
            walls: 0,
            start: 0,
            goal: 15,
            solver_available: false,
            pair_available: false,
            remaining_calls: 2,
            call_limit: 2,
        };
        assert_eq!(teacher_action(obs, 6), MazeExecutorAction::Reject);
        let pair_only = MazeExecutorObservation {
            pair_available: true,
            remaining_calls: 3,
            call_limit: 3,
            ..obs
        };
        assert_eq!(
            teacher_action(pair_only, 6),
            MazeExecutorAction::SolverCriticPair
        );
        let both = MazeExecutorObservation {
            solver_available: true,
            ..pair_only
        };
        assert_eq!(
            teacher_action(both, 6),
            MazeExecutorAction::SolverCriticPair
        );
        assert_eq!(teacher_action(both, 2), MazeExecutorAction::NativeSolver);
    }

    #[test]
    fn trainer_enforces_update_and_example_caps() {
        let mut args = Args::try_parse_from([
            "praxis_maze_dispatch",
            "--train-examples",
            "10000",
            "--epochs",
            "3",
        ])
        .unwrap();
        assert!(validate_args(&args).is_err());
        args.epochs = 2;
        assert!(validate_args(&args).is_ok());
    }

    #[test]
    fn existing_output_directory_must_be_private_and_empty() {
        use std::os::unix::fs::PermissionsExt;

        let directory =
            std::env::temp_dir().join(format!("praxis-dispatch-{}", uuid::Uuid::new_v4()));
        fs::create_dir(&directory).unwrap();
        fs::set_permissions(&directory, fs::Permissions::from_mode(0o755)).unwrap();
        assert!(output_directory(&directory, true).is_err());
        fs::set_permissions(&directory, fs::Permissions::from_mode(0o700)).unwrap();
        assert!(output_directory(&directory, true).is_ok());
        fs::write(directory.join("unexpected"), b"content").unwrap();
        assert!(output_directory(&directory, true).is_err());
        fs::remove_file(directory.join("unexpected")).unwrap();
        fs::remove_dir(directory).unwrap();
    }
}
