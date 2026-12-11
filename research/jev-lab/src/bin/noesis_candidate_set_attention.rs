//! Controlled comparison of per-candidate independent scoring against a
//! genuinely candidate-interacting, permutation-equivariant set-attention
//! ranker. Both models use the shared Arche recurrence to encode route
//! trajectories and train on identical held-out candidate pools. This is a
//! versioned research architecture, not a ModularNoesis/Engine artifact.

use anyhow::{ensure, Result};
use burn::{
    module::Module,
    nn::{loss::BinaryCrossEntropyLossConfig, Linear, LinearConfig},
    optim::{AdamConfig, GradientsParams},
    tensor::{activation, Device, Int, Tensor, TensorData},
};
use clap::Parser;
use cogfabric_jev_model::Arche;
use rand_chacha::ChaCha8Rng;
use rand_core::{RngCore, SeedableRng};
use serde::Serialize;
use std::{collections::VecDeque, fs, path::PathBuf, time::Instant};

const EXPERIMENT: &str = "jev.arche.noesis_candidate_set_attention/v1";
const CANDIDATE_SCHEMA_VERSION: u16 = 1;
const SIDE: usize = 4;
const CELLS: usize = SIDE * SIDE;
const CANDIDATES: usize = 8;
const WALL_FEATURES: usize = CELLS;
const FEATURE_WIDTH: usize = WALL_FEATURES + 6;
const MESSAGE_WIDTH: usize = 8;
const INDEPENDENT_WIDTH: usize = 12;
const SET_WIDTH: usize = 10;

#[derive(Parser, Debug)]
#[command(about = "Compare independent and set-attention Arche candidate ranking")]
struct Args {
    #[arg(long, default_value = "/tmp/jev-candidate-set-attention.json")]
    report: PathBuf,
    #[arg(long, value_delimiter = ',', default_value = "101,211,307")]
    seeds: Vec<u64>,
    #[arg(long, default_value_t = 96)]
    train_pools: usize,
    #[arg(long, default_value_t = 24)]
    validation_pools: usize,
    #[arg(long, default_value_t = 32)]
    test_pools: usize,
    #[arg(long, default_value_t = 10)]
    epochs: usize,
    #[arg(long, default_value_t = 0.001)]
    learning_rate: f64,
}

#[derive(Clone, Debug)]
struct Candidate {
    path: Vec<usize>,
    step_features: Vec<Vec<f32>>,
    valid: bool,
}

#[derive(Clone, Debug)]
struct CandidatePool {
    maze: Maze,
    candidates: Vec<Candidate>,
}

#[derive(Clone, Debug)]
struct Maze {
    start: usize,
    goal: usize,
    walls: Vec<bool>,
}

#[derive(Module, Debug)]
struct IndependentRanker {
    core: Arche,
    scorer: Linear,
}

#[derive(Module, Debug)]
struct SetAttentionRanker {
    core: Arche,
    query: Linear,
    key: Linear,
    value: Linear,
    scorer: Linear,
}

#[derive(Serialize)]
struct Report {
    experiment: &'static str,
    schema_version: u16,
    status: &'static str,
    task: &'static str,
    seeds: Vec<u64>,
    train_pools_per_seed: usize,
    validation_pools_per_seed: usize,
    test_pools_per_seed: usize,
    candidates_per_pool: usize,
    optimizer_updates_per_model_seed: usize,
    epochs: usize,
    learning_rate: f64,
    independent_parameters: usize,
    set_attention_parameters: usize,
    parameter_delta_fraction: f64,
    results: Vec<SeedResult>,
    limitations: Vec<&'static str>,
}

#[derive(Serialize)]
struct SeedResult {
    seed: u64,
    independent_train_loss_start: f64,
    independent_train_loss_end: f64,
    set_train_loss_start: f64,
    set_train_loss_end: f64,
    independent_train_seconds: f64,
    set_train_seconds: f64,
    independent_latency_ms_per_pool: f64,
    set_latency_ms_per_pool: f64,
    unique_proposals_per_pool: f64,
    independent_pass_at_k: f64,
    set_pass_at_k: f64,
    independent_selection_success: f64,
    set_selection_success: f64,
    random_selection_success: f64,
    shortest_valid_selection_success: f64,
    verifier_candidate_accuracy: f64,
    independent_candidate_accuracy: f64,
    set_candidate_accuracy: f64,
    independent_max_permutation_error: f64,
    set_max_permutation_error: f64,
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        !args.seeds.is_empty()
            && args.seeds.len() <= 8
            && args.train_pools >= 8
            && args.validation_pools >= 4
            && args.test_pools >= 4
            && (1..=100).contains(&args.epochs)
            && (0.00001..=0.02).contains(&args.learning_rate),
        "invalid candidate-set training configuration"
    );
    ensure!(!args.report.exists(), "refusing to overwrite report");

    let device = Device::flex();
    let independent_probe = IndependentRanker::new(INDEPENDENT_WIDTH, &device)?;
    let set_probe = SetAttentionRanker::new(SET_WIDTH, &device)?;
    let independent_parameters = independent_probe.num_params();
    let set_attention_parameters = set_probe.num_params();
    let parameter_delta_fraction = independent_parameters.abs_diff(set_attention_parameters) as f64
        / independent_parameters.max(set_attention_parameters) as f64;
    ensure!(
        parameter_delta_fraction <= 0.20,
        "parameter budgets differ by more than 20%: independent={independent_parameters}, set={set_attention_parameters}"
    );

    let mut results = Vec::new();
    for seed in args.seeds.iter().copied() {
        let train_device = device.clone().autodiff();
        train_device.seed(seed);
        let train = make_pools(args.train_pools, seed, 0x0054_5241_494e);
        let validation = make_pools(args.validation_pools, seed, 0x0056_414c_4944);
        let test = make_pools(args.test_pools, seed, 0x5445_5354);
        assert_splits_disjoint(&train, &validation, &test)?;

        let mut independent = IndependentRanker::new(INDEPENDENT_WIDTH, &train_device)?;
        let mut set_model = SetAttentionRanker::new(SET_WIDTH, &train_device)?;
        let mut independent_optimizer = AdamConfig::new().init();
        let mut set_optimizer = AdamConfig::new().init();
        let bce = BinaryCrossEntropyLossConfig::new()
            .with_logits(true)
            .init(&train_device);
        let independent_train_loss_start =
            mean_independent_loss(&independent, &train, &bce, &train_device)?;
        let set_train_loss_start = mean_set_loss(&set_model, &train, &bce, &train_device)?;
        let mut independent_updates = 0;
        let mut set_updates = 0;

        let independent_started = Instant::now();
        for epoch in 0..args.epochs {
            let mut order = (0..train.len()).collect::<Vec<_>>();
            shuffle(
                &mut order,
                &mut ChaCha8Rng::seed_from_u64(derive_seed(
                    seed ^ 0x494e_4445_5045_4e44,
                    epoch as u64,
                )),
            );
            for pool_idx in &order {
                let loss =
                    independent_pool_loss(&independent, &train[*pool_idx], &bce, &train_device)?;
                let gradients = GradientsParams::from_grads(loss.backward(), &independent);
                independent =
                    independent_optimizer.step(args.learning_rate, independent, gradients);
                independent_updates += 1;
            }
        }
        let independent_train_seconds = independent_started.elapsed().as_secs_f64();
        let independent_train_loss_end =
            mean_independent_loss(&independent, &train, &bce, &train_device)?;

        let set_started = Instant::now();
        for epoch in 0..args.epochs {
            let mut order = (0..train.len()).collect::<Vec<_>>();
            shuffle(
                &mut order,
                &mut ChaCha8Rng::seed_from_u64(derive_seed(
                    seed ^ 0x5345_545f_4154_544e,
                    epoch as u64,
                )),
            );
            for pool_idx in &order {
                let loss = set_pool_loss(&set_model, &train[*pool_idx], &bce, &train_device)?;
                let gradients = GradientsParams::from_grads(loss.backward(), &set_model);
                set_model = set_optimizer.step(args.learning_rate, set_model, gradients);
                set_updates += 1;
            }
        }
        let set_train_seconds = set_started.elapsed().as_secs_f64();
        let set_train_loss_end = mean_set_loss(&set_model, &train, &bce, &train_device)?;
        ensure!(
            independent_updates == args.epochs * args.train_pools
                && set_updates == independent_updates,
            "model update budgets diverged"
        );

        let (independent_metrics, independent_latency_ms_per_pool) =
            evaluate_independent(&independent, &test, &train_device)?;
        let (set_metrics, set_latency_ms_per_pool) =
            evaluate_set(&set_model, &test, &train_device)?;
        let (random_success, shortest_success, unique_proposals, verifier_accuracy) =
            evaluate_controls(&test, seed)?;
        results.push(SeedResult {
            seed,
            independent_train_loss_start,
            independent_train_loss_end,
            set_train_loss_start,
            set_train_loss_end,
            independent_train_seconds,
            set_train_seconds,
            independent_latency_ms_per_pool,
            set_latency_ms_per_pool,
            unique_proposals_per_pool: unique_proposals,
            independent_pass_at_k: independent_metrics.pass_at_k,
            set_pass_at_k: set_metrics.pass_at_k,
            independent_selection_success: independent_metrics.selection_success,
            set_selection_success: set_metrics.selection_success,
            random_selection_success: random_success,
            shortest_valid_selection_success: shortest_success,
            verifier_candidate_accuracy: verifier_accuracy,
            independent_candidate_accuracy: independent_metrics.candidate_accuracy,
            set_candidate_accuracy: set_metrics.candidate_accuracy,
            independent_max_permutation_error: independent_metrics.max_permutation_error,
            set_max_permutation_error: set_metrics.max_permutation_error,
        });
        eprintln!(
            "seed={seed} independent pass@k={:.3} select={:.3}; set-attn pass@k={:.3} select={:.3}",
            independent_metrics.pass_at_k,
            independent_metrics.selection_success,
            set_metrics.pass_at_k,
            set_metrics.selection_success
        );
        let _ = validation; // fixed independent split; reserved for model selection.
    }

    let report = Report {
        experiment: EXPERIMENT,
        schema_version: CANDIDATE_SCHEMA_VERSION,
        status: "experimental_not_engine_compatible",
        task: "4x4 maze candidate verification/ranking from ordered route features; all candidate pools are shared across both models",
        seeds: args.seeds,
        train_pools_per_seed: args.train_pools,
        validation_pools_per_seed: args.validation_pools,
        test_pools_per_seed: args.test_pools,
        candidates_per_pool: CANDIDATES,
        optimizer_updates_per_model_seed: args.epochs * args.train_pools,
        epochs: args.epochs,
        learning_rate: args.learning_rate,
        independent_parameters,
        set_attention_parameters,
        parameter_delta_fraction,
        results,
        limitations: vec![
            "procedural 4x4 maze family only; no independent external benchmark",
            "pool utility is candidate validity; deterministic verification is a strong ceiling and may solve this task directly",
            "candidate-set model adds contextual attention but does not establish reflection or general reasoning",
            "the set-attention architecture has its own research version and is not loadable as a ModularNoesis or Engine artifact",
            "CPU Flex timings are local measurements, not GPU or deployment latency",
        ],
    };
    if let Some(parent) = args.report.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&args.report, serde_json::to_vec_pretty(&report)?)?;
    println!("wrote {}", args.report.display());
    Ok(())
}

impl IndependentRanker {
    fn new(hidden: usize, device: &Device) -> Result<Self> {
        Ok(Self {
            core: Arche::new(FEATURE_WIDTH, hidden, MESSAGE_WIDTH, device)?,
            scorer: LinearConfig::new(hidden, 1).init(device),
        })
    }

    fn forward(&self, pool: &CandidatePool, device: &Device) -> Result<Tensor<2>> {
        let encoded = encode_candidates(&self.core, pool, device)?;
        Ok(self.scorer.forward(encoded))
    }
}

impl SetAttentionRanker {
    fn new(hidden: usize, device: &Device) -> Result<Self> {
        Ok(Self {
            core: Arche::new(FEATURE_WIDTH, hidden, MESSAGE_WIDTH, device)?,
            query: LinearConfig::new(hidden, hidden).init(device),
            key: LinearConfig::new(hidden, hidden).init(device),
            value: LinearConfig::new(hidden, hidden).init(device),
            scorer: LinearConfig::new(hidden, 1).init(device),
        })
    }

    fn forward(&self, pool: &CandidatePool, device: &Device) -> Result<Tensor<2>> {
        let candidates = encode_candidates(&self.core, pool, device)?;
        let query = self.query.forward(candidates.clone());
        let key = self.key.forward(candidates.clone());
        let value = self.value.forward(candidates.clone());
        let scores = query.matmul(key.transpose()) / (SET_WIDTH as f32).sqrt();
        let context = activation::softmax(scores, 1).matmul(value);
        let contextual = activation::tanh(candidates + context);
        Ok(self.scorer.forward(contextual))
    }
}

fn encode_candidates(core: &Arche, pool: &CandidatePool, device: &Device) -> Result<Tensor<2>> {
    let mut encodings = Vec::with_capacity(pool.candidates.len());
    for candidate in &pool.candidates {
        let mut state = core.initial_state(1, device)?;
        for step in &candidate.step_features {
            state = core.step(
                tensor2(step.clone(), [1, FEATURE_WIDTH], device),
                state,
                Tensor::zeros([1, MESSAGE_WIDTH], device),
            )?;
        }
        encodings.push(state);
    }
    Ok(Tensor::cat(encodings, 0))
}

fn independent_pool_loss(
    model: &IndependentRanker,
    pool: &CandidatePool,
    bce: &burn::nn::loss::BinaryCrossEntropyLoss,
    device: &Device,
) -> Result<Tensor<1>> {
    Ok(bce
        .forward(model.forward(pool, device)?, targets(pool, device))
        .mean())
}

fn set_pool_loss(
    model: &SetAttentionRanker,
    pool: &CandidatePool,
    bce: &burn::nn::loss::BinaryCrossEntropyLoss,
    device: &Device,
) -> Result<Tensor<1>> {
    Ok(bce
        .forward(model.forward(pool, device)?, targets(pool, device))
        .mean())
}

fn mean_independent_loss(
    model: &IndependentRanker,
    pools: &[CandidatePool],
    bce: &burn::nn::loss::BinaryCrossEntropyLoss,
    device: &Device,
) -> Result<f64> {
    Ok(pools
        .iter()
        .map(|pool| {
            independent_pool_loss(model, pool, bce, device)
                .map(|loss| loss.into_scalar::<f32>() as f64)
        })
        .collect::<Result<Vec<_>>>()?
        .iter()
        .sum::<f64>()
        / pools.len() as f64)
}

fn mean_set_loss(
    model: &SetAttentionRanker,
    pools: &[CandidatePool],
    bce: &burn::nn::loss::BinaryCrossEntropyLoss,
    device: &Device,
) -> Result<f64> {
    Ok(pools
        .iter()
        .map(|pool| {
            set_pool_loss(model, pool, bce, device).map(|loss| loss.into_scalar::<f32>() as f64)
        })
        .collect::<Result<Vec<_>>>()?
        .iter()
        .sum::<f64>()
        / pools.len() as f64)
}

#[derive(Default)]
struct ModelMetrics {
    pass_at_k: f64,
    selection_success: f64,
    candidate_accuracy: f64,
    max_permutation_error: f64,
}

fn evaluate_independent(
    model: &IndependentRanker,
    pools: &[CandidatePool],
    device: &Device,
) -> Result<(ModelMetrics, f64)> {
    evaluate_scores(
        pools,
        |pool| model.forward(pool, device),
        |pool| model.forward(pool, device),
    )
}

fn evaluate_set(
    model: &SetAttentionRanker,
    pools: &[CandidatePool],
    device: &Device,
) -> Result<(ModelMetrics, f64)> {
    evaluate_scores(
        pools,
        |pool| model.forward(pool, device),
        |pool| model.forward(pool, device),
    )
}

fn evaluate_scores<F, P>(
    pools: &[CandidatePool],
    mut forward: F,
    mut permuted_forward: P,
) -> Result<(ModelMetrics, f64)>
where
    F: FnMut(&CandidatePool) -> Result<Tensor<2>>,
    P: FnMut(&CandidatePool) -> Result<Tensor<2>>,
{
    let started = Instant::now();
    let mut metrics = ModelMetrics::default();
    let mut success_pools = 0usize;
    let mut selected_success = 0usize;
    let mut candidate_correct = 0usize;
    let mut candidate_total = 0usize;
    let mut max_error = 0.0_f32;
    for pool in pools {
        let scores = forward(pool)?.into_data().try_to_vec::<f32>()?;
        let mut reversed = pool.clone();
        reversed.candidates.reverse();
        let permuted_scores = permuted_forward(&reversed)?
            .into_data()
            .try_to_vec::<f32>()?;
        for index in 0..pool.candidates.len() {
            max_error =
                max_error.max((scores[index] - permuted_scores[CANDIDATES - 1 - index]).abs());
        }
        if pool.candidates.iter().any(|candidate| candidate.valid) {
            success_pools += 1;
        }
        let selected = argmax(&scores);
        selected_success += usize::from(pool.candidates[selected].valid);
        for (score, candidate) in scores.iter().zip(&pool.candidates) {
            candidate_correct += usize::from((*score >= 0.0) == candidate.valid);
            candidate_total += 1;
        }
    }
    let latency = started.elapsed().as_secs_f64() * 1000.0 / pools.len() as f64;
    metrics.pass_at_k = success_pools as f64 / pools.len() as f64;
    metrics.selection_success = selected_success as f64 / pools.len() as f64;
    metrics.candidate_accuracy = candidate_correct as f64 / candidate_total.max(1) as f64;
    metrics.max_permutation_error = f64::from(max_error);
    Ok((metrics, latency))
}

fn evaluate_controls(pools: &[CandidatePool], seed: u64) -> Result<(f64, f64, f64, f64)> {
    let mut random_rng = ChaCha8Rng::seed_from_u64(derive_seed(seed ^ 0x5241_4e44_4f4d, 0));
    let mut random_success = 0usize;
    let mut shortest_success = 0usize;
    let mut unique_total = 0usize;
    let mut verified = 0usize;
    let mut total = 0usize;
    for pool in pools {
        let index = random_rng.next_u32() as usize % pool.candidates.len();
        random_success += usize::from(pool.candidates[index].valid);
        let shortest = pool
            .candidates
            .iter()
            .enumerate()
            .filter(|(_, candidate)| candidate.valid)
            .min_by_key(|(_, candidate)| candidate.path.len())
            .map(|(index, _)| index)
            .unwrap_or(0);
        shortest_success += usize::from(pool.candidates[shortest].valid);
        unique_total += pool.candidates.len();
        for candidate in &pool.candidates {
            let independently_verified = verify_path(&pool.maze, &candidate.path);
            verified += usize::from(independently_verified == candidate.valid);
            total += 1;
        }
    }
    let denom = pools.len().max(1) as f64;
    Ok((
        random_success as f64 / denom,
        shortest_success as f64 / denom,
        unique_total as f64 / denom,
        verified as f64 / total.max(1) as f64,
    ))
}

fn make_pools(count: usize, seed: u64, split_salt: u64) -> Vec<CandidatePool> {
    let mut pools = Vec::with_capacity(count);
    for index in 0..count {
        let maze = make_maze(derive_seed(seed ^ split_salt, index as u64));
        let candidates = make_candidates(
            &maze,
            derive_seed(seed ^ split_salt.rotate_left(17), index as u64),
        );
        pools.push(CandidatePool { maze, candidates });
    }
    pools
}

fn make_maze(seed: u64) -> Maze {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    for _ in 0..256 {
        let start = rng.next_u32() as usize % CELLS;
        let mut goal = rng.next_u32() as usize % CELLS;
        while goal == start {
            goal = rng.next_u32() as usize % CELLS;
        }
        let mut walls = (0..CELLS)
            .map(|_| rng.next_u32() % 100 < 20)
            .collect::<Vec<_>>();
        walls[start] = false;
        walls[goal] = false;
        let maze = Maze { start, goal, walls };
        if shortest_path(&maze).is_some() {
            return maze;
        }
    }
    Maze {
        start: 0,
        goal: CELLS - 1,
        walls: vec![false; CELLS],
    }
}

fn make_candidates(maze: &Maze, seed: u64) -> Vec<Candidate> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut paths = Vec::<Vec<usize>>::new();
    if let Some(path) = shortest_path(maze) {
        push_unique(&mut paths, path.clone());
        for _ in 0..4 {
            if let Some(path) = randomized_shortest_path(maze, &mut rng) {
                push_unique(&mut paths, path);
            }
        }
        push_unique(&mut paths, corrupt_with_loop(&path));
        push_unique(&mut paths, corrupt_with_jump(&path, &mut rng));
        push_unique(&mut paths, corrupt_with_wall_step(&path, maze, &mut rng));
    }
    for attempt in 0..512 {
        if paths.len() >= CANDIDATES {
            break;
        }
        let path = if attempt % 2 == 0 {
            random_walk_to_goal(maze, &mut rng)
        } else {
            shortest_path(maze).map(|path| corrupt_with_loop(&path))
        };
        if let Some(path) = path {
            push_unique(&mut paths, path);
        }
    }
    while paths.len() < CANDIDATES {
        let repeats = paths.len() + 1;
        let mut path = vec![maze.start];
        path.extend(std::iter::repeat_n(maze.start, repeats));
        path.push(maze.goal);
        if !paths.contains(&path) {
            paths.push(path);
        }
    }
    paths.truncate(CANDIDATES);
    paths
        .into_iter()
        .map(|path| {
            let step_features = encode_path(maze, &path);
            let valid = verify_path(maze, &path);
            Candidate {
                path,
                step_features,
                valid,
            }
        })
        .collect()
}

fn encode_path(maze: &Maze, path: &[usize]) -> Vec<Vec<f32>> {
    path.windows(2)
        .enumerate()
        .map(|(step, edge)| {
            let mut features = Vec::with_capacity(FEATURE_WIDTH);
            features.extend(maze.walls.iter().map(|wall| f32::from(*wall)));
            features.push(maze.start as f32 / (CELLS - 1) as f32);
            features.push(maze.goal as f32 / (CELLS - 1) as f32);
            features.push(edge[0] as f32 / (CELLS - 1) as f32);
            features.push(edge[1] as f32 / (CELLS - 1) as f32);
            features.push(step as f32 / path.len().max(1) as f32);
            features.push(path.len() as f32 / CELLS as f32);
            features
        })
        .collect()
}

fn verify_path(maze: &Maze, path: &[usize]) -> bool {
    if path.first() != Some(&maze.start) || path.last() != Some(&maze.goal) {
        return false;
    }
    let mut seen = [false; CELLS];
    for &cell in path {
        if cell >= CELLS || maze.walls[cell] || seen[cell] {
            return false;
        }
        seen[cell] = true;
    }
    path.windows(2).all(|edge| manhattan(edge[0], edge[1]) == 1)
}

fn shortest_path(maze: &Maze) -> Option<Vec<usize>> {
    let mut parent = [usize::MAX; CELLS];
    let mut queue = VecDeque::from([maze.start]);
    parent[maze.start] = maze.start;
    while let Some(current) = queue.pop_front() {
        if current == maze.goal {
            break;
        }
        for next in neighbors(current) {
            if !maze.walls[next] && parent[next] == usize::MAX {
                parent[next] = current;
                queue.push_back(next);
            }
        }
    }
    if parent[maze.goal] == usize::MAX {
        return None;
    }
    let mut path = vec![maze.goal];
    let mut current = maze.goal;
    while current != maze.start {
        current = parent[current];
        path.push(current);
    }
    path.reverse();
    Some(path)
}

fn randomized_shortest_path(maze: &Maze, rng: &mut ChaCha8Rng) -> Option<Vec<usize>> {
    let mut parent = [usize::MAX; CELLS];
    let mut queue = VecDeque::from([maze.start]);
    parent[maze.start] = maze.start;
    while let Some(current) = queue.pop_front() {
        if current == maze.goal {
            break;
        }
        let mut next = neighbors(current);
        shuffle(&mut next, rng);
        for cell in next {
            if !maze.walls[cell] && parent[cell] == usize::MAX {
                parent[cell] = current;
                queue.push_back(cell);
            }
        }
    }
    if parent[maze.goal] == usize::MAX {
        return None;
    }
    let mut path = vec![maze.goal];
    let mut current = maze.goal;
    while current != maze.start {
        current = parent[current];
        path.push(current);
    }
    path.reverse();
    Some(path)
}

fn random_walk_to_goal(maze: &Maze, rng: &mut ChaCha8Rng) -> Option<Vec<usize>> {
    let mut path = vec![maze.start];
    let mut current = maze.start;
    for _ in 0..CELLS * 2 {
        if current == maze.goal {
            return Some(path);
        }
        let mut next = neighbors(current)
            .into_iter()
            .filter(|cell| !maze.walls[*cell])
            .collect::<Vec<_>>();
        shuffle(&mut next, rng);
        let candidate = next
            .iter()
            .copied()
            .find(|cell| !path.contains(cell))
            .or_else(|| next.first().copied())?;
        path.push(candidate);
        current = candidate;
    }
    path.push(maze.goal);
    Some(path)
}

fn corrupt_with_loop(path: &[usize]) -> Vec<usize> {
    let mut result = path.to_vec();
    if path.len() >= 3 {
        let index = path.len() / 2;
        result.insert(index, path[index - 1]);
    }
    result
}

fn corrupt_with_jump(path: &[usize], rng: &mut ChaCha8Rng) -> Vec<usize> {
    let mut result = path.to_vec();
    if result.len() >= 3 {
        let index = 1 + rng.next_u32() as usize % (result.len() - 2);
        let previous = result[index - 1];
        let replacement = (0..CELLS)
            .find(|cell| manhattan(previous, *cell) > 1 && *cell != result[index])
            .unwrap_or((result[index] + 8) % CELLS);
        result[index] = replacement;
    }
    result
}

fn corrupt_with_wall_step(path: &[usize], maze: &Maze, rng: &mut ChaCha8Rng) -> Vec<usize> {
    let mut result = path.to_vec();
    if result.len() >= 3 {
        let walls = maze
            .walls
            .iter()
            .enumerate()
            .filter_map(|(cell, wall)| wall.then_some(cell))
            .collect::<Vec<_>>();
        if !walls.is_empty() {
            let index = 1 + rng.next_u32() as usize % (result.len() - 2);
            result[index] = walls[rng.next_u32() as usize % walls.len()];
        } else {
            result = corrupt_with_loop(path);
        }
    }
    result
}

fn push_unique(paths: &mut Vec<Vec<usize>>, path: Vec<usize>) {
    if !paths.contains(&path) {
        paths.push(path);
    }
}

fn assert_splits_disjoint(
    train: &[CandidatePool],
    validation: &[CandidatePool],
    test: &[CandidatePool],
) -> Result<()> {
    let key = |pool: &CandidatePool| (pool.maze.start, pool.maze.goal, pool.maze.walls.clone());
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
    ensure!(
        train_keys.is_disjoint(&validation_keys)
            && train_keys.is_disjoint(&test_keys)
            && validation_keys.is_disjoint(&test_keys),
        "candidate-set data splits overlap"
    );
    Ok(())
}

fn tensor2(values: Vec<f32>, shape: [usize; 2], device: &Device) -> Tensor<2> {
    Tensor::from_data(TensorData::new(values, shape), device)
}

fn targets(pool: &CandidatePool, device: &Device) -> Tensor<2, Int> {
    Tensor::from_data(
        TensorData::new(
            pool.candidates
                .iter()
                .map(|candidate| i32::from(candidate.valid))
                .collect(),
            [pool.candidates.len(), 1],
        ),
        device,
    )
}

fn argmax(values: &[f32]) -> usize {
    values
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(index, _)| index)
        .unwrap_or(0)
}

fn neighbors(cell: usize) -> Vec<usize> {
    let row = cell / SIDE;
    let col = cell % SIDE;
    let mut out = Vec::with_capacity(4);
    if row > 0 {
        out.push(cell - SIDE);
    }
    if col + 1 < SIDE {
        out.push(cell + 1);
    }
    if row + 1 < SIDE {
        out.push(cell + SIDE);
    }
    if col > 0 {
        out.push(cell - 1);
    }
    out
}

fn manhattan(a: usize, b: usize) -> usize {
    (a / SIDE).abs_diff(b / SIDE) + (a % SIDE).abs_diff(b % SIDE)
}

fn shuffle<T>(values: &mut [T], rng: &mut ChaCha8Rng) {
    for index in (1..values.len()).rev() {
        let next = rng.next_u32() as usize % (index + 1);
        values.swap(index, next);
    }
}

fn derive_seed(seed: u64, index: u64) -> u64 {
    seed.wrapping_add(index.wrapping_mul(0x9e37_79b9_7f4a_7c15))
        .rotate_left((index % 63 + 1) as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_attention_outputs_are_permutation_equivariant() {
        let device = Device::flex();
        device.seed(41);
        let model = SetAttentionRanker::new(SET_WIDTH, &device).unwrap();
        let mut pool = make_pools(1, 41, 0x5445_5354).remove(0);
        let original = model
            .forward(&pool, &device)
            .unwrap()
            .into_data()
            .as_slice::<f32>()
            .unwrap()
            .to_vec();
        pool.candidates.reverse();
        let reversed = model
            .forward(&pool, &device)
            .unwrap()
            .into_data()
            .as_slice::<f32>()
            .unwrap()
            .to_vec();
        for index in 0..CANDIDATES {
            assert!((original[index] - reversed[CANDIDATES - 1 - index]).abs() < 1.0e-6);
        }
    }

    #[test]
    fn independent_outputs_follow_candidate_permutations() {
        let device = Device::flex();
        device.seed(411);
        let model = IndependentRanker::new(INDEPENDENT_WIDTH, &device).unwrap();
        let mut pool = make_pools(1, 411, 0x5445_5354).remove(0);
        let original = model
            .forward(&pool, &device)
            .unwrap()
            .into_data()
            .as_slice::<f32>()
            .unwrap()
            .to_vec();
        pool.candidates.reverse();
        let reversed = model
            .forward(&pool, &device)
            .unwrap()
            .into_data()
            .as_slice::<f32>()
            .unwrap()
            .to_vec();
        for index in 0..CANDIDATES {
            assert!((original[index] - reversed[CANDIDATES - 1 - index]).abs() < 1.0e-6);
        }
    }

    #[test]
    fn set_attention_score_depends_on_other_candidates() {
        let device = Device::flex();
        device.seed(42);
        let model = SetAttentionRanker::new(SET_WIDTH, &device).unwrap();
        let mut pool = make_pools(1, 42, 0x5445_5354).remove(0);
        let original = model
            .forward(&pool, &device)
            .unwrap()
            .into_data()
            .as_slice::<f32>()
            .unwrap()
            .to_vec();
        let selected = pool.candidates[1].clone();
        pool.candidates[1] = pool.candidates[2].clone();
        let changed = model
            .forward(&pool, &device)
            .unwrap()
            .into_data()
            .as_slice::<f32>()
            .unwrap()
            .to_vec();
        assert_ne!(selected.path, pool.candidates[1].path);
        assert!((original[0] - changed[0]).abs() > 1.0e-7);
    }

    #[test]
    fn independent_and_set_architectures_have_close_parameter_budgets() {
        let device = Device::flex();
        let independent = IndependentRanker::new(INDEPENDENT_WIDTH, &device).unwrap();
        let set = SetAttentionRanker::new(SET_WIDTH, &device).unwrap();
        let independent_count = independent.num_params();
        let set_count = set.num_params();
        let delta =
            independent_count.abs_diff(set_count) as f64 / independent_count.max(set_count) as f64;
        assert!(delta <= 0.20, "parameter delta too large: {delta}");
    }

    #[test]
    fn generated_pools_have_unique_candidates_and_verifiable_labels() {
        let pools = make_pools(24, 43, 0x0054_5241_494e);
        assert!(pools.iter().all(|pool| pool.candidates.len() == CANDIDATES));
        for pool in pools {
            let unique = pool
                .candidates
                .iter()
                .map(|candidate| candidate.path.clone())
                .collect::<std::collections::HashSet<_>>();
            assert_eq!(unique.len(), CANDIDATES);
            for candidate in pool.candidates {
                assert_eq!(candidate.valid, verify_path(&pool.maze, &candidate.path));
            }
            assert!(shortest_path(&pool.maze).is_some());
        }
    }
}
