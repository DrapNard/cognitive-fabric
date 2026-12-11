//! Train independently loadable Noesis role artifacts on maze plans generated
//! by Solver inference and bounded search. Labels come from executing each
//! candidate route in its maze; the exact shortest-path routine is used as a
//! teacher/reference only. This is a small procedural pilot, not broad-reasoning
//! evidence.

use anyhow::{bail, ensure, Result};
use burn::{
    module::Module,
    nn::loss::{BinaryCrossEntropyLossConfig, CrossEntropyLossConfig},
    optim::{AdamConfig, GradientsParams},
    tensor::{Device, Int, Tensor, TensorData},
};
use clap::Parser;
use cogfabric_jev_model::{
    checkpoint_bytes,
    modular_noesis::{
        LoadedModularNoesis, ModularNoesisInput, ModularNoesisManifest, ModularNoesisModel,
        ModularNoesisTrainInput, NoesisMechanism,
    },
};
use rand_chacha::ChaCha8Rng;
use rand_core::{RngCore, SeedableRng};
use serde::Serialize;
use std::{fs, path::PathBuf, time::Instant};

const SIDE: usize = 4;
const CELLS: usize = SIDE * SIDE;
const OBS_WIDTH: usize = 6;
const CANDIDATE_WIDTH: usize = 2;
const HIDDEN: usize = 24;
const MESSAGE_WIDTH: usize = 12;
const OUTPUTS: usize = 5; // up, right, down, left, stop
const CONTROL_CLASSES: usize = 5; // continue, revise, explore, backtrack, terminate
const REASON_STEPS: usize = 3;
const START: usize = 0;
const GOAL: usize = CELLS - 1;

#[derive(Parser, Debug)]
#[command(
    about = "Train/evaluate independent Noesis role models on search-generated maze trajectories"
)]
struct Args {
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
}

#[derive(Clone, Debug)]
struct Maze {
    walls: Vec<bool>,
    observation: Vec<f32>,
    mask: Vec<f32>,
    shortest: Vec<usize>,
}

#[derive(Clone, Debug)]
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

#[derive(Clone, Debug)]
struct Episode {
    maze: Maze,
    candidates: Vec<Candidate>,
}

#[derive(Serialize)]
struct RoleResult {
    seed: u64,
    role: String,
    train_loss_start: f64,
    train_loss_end: f64,
    validation_loss: f64,
    parameters: usize,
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
    all_entity_action_accuracy: f64,
    active_move_accuracy: f64,
    control_accuracy: Option<f64>,
    random_control_accuracy: Option<f64>,
    always_continue_accuracy: Option<f64>,
    majority_control_accuracy: Option<f64>,
    solver_generated_success_rate: f64,
    search_generated_success_rate: f64,
    checkpoint_sha256: String,
    manifest_path: String,
    checkpoint_path: String,
}

#[derive(Serialize)]
struct Report {
    experiment: &'static str,
    task: &'static str,
    seeds: Vec<u64>,
    train_instances_per_seed: usize,
    validation_instances_per_seed: usize,
    test_instances_per_seed: usize,
    epochs: usize,
    learning_rate: f64,
    roles: Vec<RoleResult>,
    controls: &'static str,
    limitations: Vec<&'static str>,
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        !args.seeds.is_empty()
            && args.seeds.len() <= 8
            && args.train_instances >= 8
            && args.validation_instances >= 4
            && args.test_instances >= 4
            && args.epochs > 0
            && (0.0..=0.02).contains(&args.learning_rate)
            && args.learning_rate > 0.0,
        "invalid seed/training configuration"
    );
    if args.report.exists() {
        bail!("refusing to overwrite report {}", args.report.display());
    }
    fs::create_dir_all(&args.output_dir)?;
    let device = Device::flex();
    let mut role_results = Vec::new();

    for seed in args.seeds.iter().copied() {
        device.clone().seed(seed);
        let train_mazes = make_mazes(args.train_instances, seed ^ 0x0074_7261_696e);
        let validation_mazes = make_mazes(args.validation_instances, seed ^ 0x7661_6c69_0064);
        let test_mazes = make_mazes(args.test_instances, seed ^ 0x7465_7374);

        let (solver, solver_training) = train_solver(&args, seed, &train_mazes, &device)?;
        let train_episodes = make_episodes(&train_mazes, &solver, seed ^ 0x534f_4c56);
        let validation_episodes =
            make_episodes(&validation_mazes, &solver, seed ^ 0x0056_414c_4944);
        let test_episodes = make_episodes(&test_mazes, &solver, seed ^ 0x5445_5354);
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
        )?;
        role_results.push(solver_result);

        for mechanism in [
            NoesisMechanism::Critic,
            NoesisMechanism::Explorer,
            NoesisMechanism::Planner,
            NoesisMechanism::Reflector,
        ] {
            let result = train_and_evaluate_role(
                &args,
                seed,
                mechanism,
                &train_episodes,
                &validation_episodes,
                &test_episodes,
                &device,
            )?;
            role_results.push(result);
        }
    }

    let report = Report {
        experiment: "jev_modular_noesis_roles_v1",
        task: "4x4 procedural maze route planning with candidate outcome feedback",
        seeds: args.seeds,
        train_instances_per_seed: args.train_instances,
        validation_instances_per_seed: args.validation_instances,
        test_instances_per_seed: args.test_instances,
        epochs: args.epochs,
        learning_rate: args.learning_rate,
        roles: role_results,
        controls: "random/majority control baselines and fixed-pool random, Solver-confidence, shortest-complete-route, learned Critic, and oracle selection",
        limitations: vec![
            "one fixed-size procedural maze family; no external dataset",
            "short routes and exact search-generated supervision; no claim of general reasoning",
            "each held-out pool contains a BFS solution; the 100% pass@k is a generator ceiling, not Solver performance",
            "success candidates include the goal in their route features; high Critic ranking can use this visible cue and does not establish general reflection",
            "validation instances are generated and measured but not used for early stopping in this pilot",
            "CPU-first Flex backend; no GPU memory or latency claim",
        ],
    };
    let bytes = serde_json::to_vec_pretty(&report)?;
    if let Some(parent) = args.report.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&args.report, bytes)?;
    println!("wrote {}", args.report.display());
    Ok(())
}

fn train_solver(
    args: &Args,
    seed: u64,
    mazes: &[Maze],
    device: &Device,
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
    )?;
    Ok((model.valid(), metrics))
}

fn train_and_evaluate_role(
    args: &Args,
    seed: u64,
    mechanism: NoesisMechanism,
    train: &[Episode],
    validation: &[Episode],
    test: &[Episode],
    device: &Device,
) -> Result<RoleResult> {
    let train_device = device.clone().autodiff();
    train_device.seed(seed ^ role_salt(mechanism));
    let mut model = new_model(mechanism, &train_device)?;
    let metrics = train_model(args, mechanism, &mut model, train, &train_device)?;
    let validation_loss = mean_loss(&model, mechanism, validation, &train_device)?;
    let model = model.valid();
    evaluate_role(
        args,
        seed,
        mechanism,
        model,
        metrics,
        validation_loss,
        test,
        device,
    )
}

fn train_model(
    args: &Args,
    mechanism: NoesisMechanism,
    model: &mut ModularNoesisModel,
    episodes: &[Episode],
    device: &Device,
) -> Result<(f64, f64, f64)> {
    let ce = CrossEntropyLossConfig::new().init(device);
    let bce = BinaryCrossEntropyLossConfig::new()
        .with_logits(true)
        .init(device);
    let mut optimizer = AdamConfig::new().init();
    let start_loss = mean_loss(model, mechanism, episodes, device)?;
    let started = Instant::now();
    for _epoch in 0..args.epochs {
        let mut sum = 0.0;
        for episode in episodes {
            let auxiliary = (mechanism != NoesisMechanism::Solver).then_some(&bce);
            let loss = episode_loss(model, episode, mechanism, &ce, auxiliary, device)?;
            let scalar = loss.clone().into_scalar::<f32>() as f64;
            sum += scalar;
            let gradients = GradientsParams::from_grads(loss.backward(), model);
            *model = optimizer.step(args.learning_rate, model.clone(), gradients);
        }
        if !sum.is_finite() {
            bail!(
                "non-finite training loss for {}",
                mechanism.canonical_name()
            );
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

fn episode_loss(
    model: &ModularNoesisModel,
    episode: &Episode,
    mechanism: NoesisMechanism,
    ce: &burn::nn::loss::CrossEntropyLoss,
    bce: Option<&burn::nn::loss::BinaryCrossEntropyLoss>,
    device: &Device,
) -> Result<Tensor<1>> {
    let mut latent = Tensor::zeros([CELLS, HIDDEN], device);
    let mut memory = Tensor::zeros([1, HIDDEN], device);
    let obs = tensor2(episode.maze.observation.clone(), [CELLS, OBS_WIDTH], device);
    let mask = tensor2(episode.maze.mask.clone(), [CELLS, CELLS], device);
    let peer = Tensor::zeros([CELLS, MESSAGE_WIDTH], device);
    let mut total: Option<Tensor<1>> = None;
    for candidate in &episode.candidates {
        let out = model.forward_training(ModularNoesisTrainInput {
            observation: obs.clone(),
            candidate_features: tensor2(
                candidate.features.clone(),
                [CELLS, CANDIDATE_WIDTH],
                device,
            ),
            attention_mask: mask.clone(),
            peer_message: peer.clone(),
            latent,
            memory,
            steps: REASON_STEPS,
        })?;
        latent = out.latent;
        memory = out.memory;
        let action_targets = if mechanism == NoesisMechanism::Explorer {
            candidate.explore_targets.clone()
        } else {
            candidate.action_targets.clone()
        };
        let targets = Tensor::<1, Int>::from_data(TensorData::new(action_targets, [CELLS]), device);
        let mut action_loss = ce.forward(out.candidate_logits, targets);
        if mechanism == NoesisMechanism::Critic {
            action_loss = action_loss * 0.1;
        }
        let loss = match bce {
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
        };
        total = Some(match total {
            Some(accumulated) => accumulated + loss,
            None => loss,
        });
    }
    total.ok_or_else(|| anyhow::anyhow!("empty Noesis episode"))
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
    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ role_salt(mechanism) ^ 0x4556_414c);
    let mut pool_success_count = 0usize;
    let mut random_selected_success_count = 0usize;
    let mut model_selected_success_count = 0usize;
    let mut confidence_selected_success_count = 0usize;
    let mut shortest_selected_success_count = 0usize;
    let checkpoint = checkpoint_bytes(&model)?;
    let manifest = ModularNoesisManifest::for_model(
        format!("noesis.{}.maze.seed-{seed}", mechanism.canonical_name()),
        mechanism,
        &model,
        args.epochs as u64,
        &checkpoint,
    );
    let manifest_bytes = manifest.to_json_bytes()?;
    let loaded = LoadedModularNoesis::load_bytes(&manifest_bytes, &checkpoint, device.clone())?;

    for episode in test {
        let mut state =
            loaded.initialize_state((0..CELLS).map(|idx| format!("cell-{idx}")).collect())?;
        let mut pool_scores = Vec::new();
        for candidate in &episode.candidates {
            let mut input = ModularNoesisInput::new(
                episode.maze.observation.clone(),
                candidate.features.clone(),
            );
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
            state = loaded_output.state;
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
                let correct = argmax(logits) == expected as usize;
                action_correct += usize::from(correct);
                action_total += 1;
                if expected < 4 {
                    active_action_correct += usize::from(correct);
                    active_action_total += 1;
                }
            }
            test_success += usize::from(candidate.success);
            candidates_total += 1;
            if candidate.source == "solver" {
                solver_success += usize::from(candidate.success);
                solver_total += 1;
            } else {
                search_success += usize::from(candidate.success);
                search_total += 1;
            }
            pool_scores.push((
                softmax_at(&loaded_output.control_logits, 4),
                candidate.solver_confidence,
                candidate.path.len(),
                candidate.success,
                candidate.path.last() == Some(&GOAL),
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
        all_entity_action_accuracy: action_correct as f64 / action_total.max(1) as f64,
        active_move_accuracy: active_action_correct as f64 / active_action_total.max(1) as f64,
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
        state: output.state,
        candidate_logits: output.candidate_logits,
        control_logits: output.control_logits,
    })
}

struct InferOutput {
    state: cogfabric_jev_model::modular_noesis::ModularNoesisState,
    candidate_logits: Vec<f32>,
    control_logits: Vec<f32>,
}

fn artifact_manifest_for_eval(
    model: &ModularNoesisModel,
    mechanism: NoesisMechanism,
    seed: u64,
) -> Result<ModularNoesisManifest> {
    let bytes = checkpoint_bytes(model)?;
    Ok(ModularNoesisManifest::for_model(
        format!("eval.{}.seed-{seed}", mechanism.canonical_name()),
        mechanism,
        model,
        1,
        &bytes,
    ))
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
    }
}

fn make_mazes(count: usize, seed: u64) -> Vec<Maze> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    (0..count)
        .map(|_| loop {
            let mut walls = (0..CELLS)
                .map(|_| rng.next_u32() % 100 < 25)
                .collect::<Vec<_>>();
            walls[START] = false;
            walls[GOAL] = false;
            if let Some(shortest) = shortest_path(&walls, START, GOAL, None) {
                break make_maze(walls, shortest);
            }
            // Bounded fallback ensures dataset construction always terminates.
            for row in 0..SIDE {
                walls[row * SIDE + row] = false;
            }
            if let Some(shortest) = shortest_path(&walls, START, GOAL, None) {
                break make_maze(walls, shortest);
            }
        })
        .collect()
}

fn make_maze(walls: Vec<bool>, shortest: Vec<usize>) -> Maze {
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
            f32::from(cell == START),
            f32::from(cell == GOAL),
            open_neighbors.len() as f32 / 4.0,
        ]);
        mask[cell * CELLS + cell] = 1.0;
        if !walls[cell] {
            for neighbor in open_neighbors {
                mask[cell * CELLS + neighbor] = 1.0;
            }
        }
    }
    Maze {
        walls,
        observation,
        mask,
        shortest,
    }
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
    if let Some(path) = shortest_path(maze.walls.as_slice(), START, GOAL, Some(rng)) {
        paths.push((path, "search_randomized_bfs"));
    }
    paths.push((random_walk(maze, rng, 12), "search_random_walk"));
    paths.push((insert_loop(&maze.shortest, rng), "search_corrupted_loop"));
    let solver_logits = solver_action_logits(maze, solver);
    paths.push((rollout_from_logits(maze, &solver_logits), "solver"));
    let candidates = paths
        .iter()
        .enumerate()
        .map(|(idx, (path, source))| {
            let alternative = paths
                .iter()
                .enumerate()
                .find(|(other_idx, (other, _))| *other_idx != idx && other.last() == Some(&GOAL))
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
    let success = invalid_step.is_none() && duplicate.is_none() && path.last() == Some(&GOAL);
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
    let mut path = vec![START];
    let mut current = START;
    for _ in 0..CELLS {
        let action = argmax(&logits[current * OUTPUTS..(current + 1) * OUTPUTS]);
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
        if current == GOAL {
            break;
        }
    }
    path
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
    let mut path = vec![START];
    let mut current = START;
    for _ in 0..steps {
        let direction = (rng.next_u32() % 4) as usize;
        let Some(next) = move_in_direction(current, direction) else {
            break;
        };
        path.push(next);
        if maze.walls[next] || next == GOAL {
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
