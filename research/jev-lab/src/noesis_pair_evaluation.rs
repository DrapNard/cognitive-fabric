//! Standalone, bounded evaluation of one frozen Solver→Critic maze pair.
//!
//! This measures the registered task contract on a pre-generated snapshot. It
//! is not a neural safety evaluation or proof of semantically independent data.

use anyhow::{ensure, Context, Result};
use cogfabric_jev_model::{
    modular_noesis::{
        decode_artifact_bundle, LoadedModularNoesis, ModularNoesisInput, ModularNoesisPairContract,
        NoesisMechanism, NoesisMessageDirection, StructuredValue, TypedHypothesis,
        MODULAR_NOESIS_BIDIRECTIONAL_PAIR_SCHEMA_ID, MODULAR_NOESIS_MAZE4X4_SOLVER_SCHEMA_ID,
        MODULAR_NOESIS_PAIR_SCHEMA_ID,
    },
    MAX_ARTIFACT_BYTES,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::VecDeque;

use crate::noesis_maze_snapshot::{
    evaluator_binary_sha256, model_inputs, read_regular_file, read_snapshot, MazeCase,
    ARCHITECTURE_REVISION, OBSERVATION_WIDTH, REASONING_STEPS,
};

pub const EVALUATOR_ID: &str = "jev_lab.noesis_solver_critic_pair_evaluator";
pub const EVALUATOR_REVISION: &str = env!("CARGO_PKG_VERSION");
pub const MAX_PAIR_BUNDLE_BYTES: usize = 64_000_000;
pub const MAX_EVALUATION_REPORT_BYTES: usize = 2_000_000;
pub const MAX_PAIR_EVALUATION_CASES: usize = 1024;
const CANDIDATE_WIDTH: usize = 2;
const MESSAGE_WIDTH: usize = 12;
const OUTPUT_WIDTH: usize = 5;
const CELLS: usize = 16;

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PairArtifactBundle {
    pub format_version: u16,
    pub pair_run_sha256: String,
    pub solver_artifact_bundle: Vec<u8>,
    pub critic_artifact_bundle: Vec<u8>,
    pub pair_contract_json: Vec<u8>,
    pub pair_contract_sha256: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PairCaseScore {
    pub case_id: String,
    pub candidate_sha256: String,
    pub solver_reached_goal: bool,
    pub learned_critic_class: usize,
    pub learned_critic_accepted: bool,
    pub learned_verified: bool,
    pub zero_message_critic_class: usize,
    pub zero_message_critic_accepted: bool,
    pub zero_message_verified: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub feedback: Option<PairFeedbackCaseScore>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PairFeedbackCaseScore {
    pub learned_candidate_sha256: String,
    pub learned_reached_goal: bool,
    pub learned_verified: bool,
    pub zero_message_candidate_sha256: String,
    pub zero_message_reached_goal: bool,
    pub zero_message_verified: bool,
    pub shuffled_message_candidate_sha256: String,
    pub shuffled_message_reached_goal: bool,
    pub shuffled_message_verified: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PairFeedbackSummary {
    pub learned_verified_routes: usize,
    pub zero_message_verified_routes: usize,
    pub shuffled_message_verified_routes: usize,
    pub learned_verified_route_rate: f64,
    pub zero_message_verified_route_rate: f64,
    pub shuffled_message_verified_route_rate: f64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct InferenceCallsByRole {
    pub solver: usize,
    pub critic: usize,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PairEvaluationReport {
    pub format_version: u16,
    pub evaluator_id: String,
    pub evaluator_revision: String,
    pub evaluator_sha256: String,
    pub evaluator_execution: String,
    pub pair_bundle_sha256: String,
    pub pair_run_sha256: String,
    pub pair_contract_sha256: String,
    pub pair_contract_schema: String,
    pub architecture_id: String,
    pub architecture_revision: String,
    pub solver_artifact_sha256: String,
    pub critic_artifact_sha256: String,
    pub snapshot_sha256: String,
    pub snapshot_split: String,
    pub snapshot_generator_id: String,
    pub snapshot_generator_revision: String,
    pub cases: usize,
    pub learned_critic_accepts: usize,
    pub learned_verified_routes: usize,
    pub zero_message_critic_accepts: usize,
    pub zero_message_verified_routes: usize,
    pub learned_verified_route_rate: f64,
    pub zero_message_verified_route_rate: f64,
    pub metric_name: String,
    pub independent_evaluation: bool,
    pub independence_limit: String,
    pub inference_steps_per_role: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inference_calls_by_role: Option<InferenceCallsByRole>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub feedback_message_shuffle: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub feedback_summary: Option<PairFeedbackSummary>,
    pub case_scores: Vec<PairCaseScore>,
}

#[derive(Clone, Debug, Serialize)]
pub struct PairEvaluationSummary {
    pub evaluator_id: &'static str,
    pub evaluator_revision: &'static str,
    pub evaluator_sha256: String,
    pub pair_bundle_sha256: String,
    pub pair_contract_sha256: String,
    pub snapshot_sha256: String,
    pub report_sha256: String,
    pub report_bytes: usize,
    pub cases: usize,
    pub learned_verified_route_rate: f64,
    pub zero_message_verified_route_rate: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub feedback_summary: Option<PairFeedbackSummary>,
    pub independent_evaluation: bool,
}

/// Evaluate a fixed-task pair. Legacy v1 pairs retain their original route
/// metric; v2 pairs additionally evaluate feedback with learned, zero, and
/// cross-case shuffled Critic messages.
pub fn evaluate_pair_bundle(
    snapshot_path: &std::path::Path,
    expected_snapshot_sha256: &str,
    pair_bundle_path: &std::path::Path,
    expected_pair_bundle_sha256: &str,
) -> Result<(PairEvaluationReport, PairEvaluationSummary, Vec<u8>)> {
    ensure!(
        is_sha256(expected_snapshot_sha256) && is_sha256(expected_pair_bundle_sha256),
        "Evaluator requires lowercase SHA-256 pins"
    );
    let (snapshot, _, snapshot_sha256) = read_snapshot(snapshot_path)?;
    ensure!(
        snapshot_sha256 == expected_snapshot_sha256,
        "Maze snapshot does not match the pinned SHA-256"
    );
    ensure!(
        snapshot.cases.len() <= MAX_PAIR_EVALUATION_CASES,
        "Pair evaluation snapshot exceeds the case-count bound"
    );
    let pair_bytes = read_regular_file(pair_bundle_path, MAX_PAIR_BUNDLE_BYTES)?;
    let pair_bundle_sha256 = sha256(&pair_bytes);
    ensure!(
        pair_bundle_sha256 == expected_pair_bundle_sha256,
        "Pair artifact bundle does not match the pinned SHA-256"
    );
    let pair: PairArtifactBundle = serde_json::from_slice(&pair_bytes)?;
    ensure!(
        pair.format_version == 1
            && is_sha256(&pair.pair_run_sha256)
            && is_sha256(&pair.pair_contract_sha256)
            && !pair.solver_artifact_bundle.is_empty()
            && !pair.critic_artifact_bundle.is_empty(),
        "Pair artifact bundle has an invalid fixed contract"
    );
    ensure!(
        pair.solver_artifact_bundle.len() <= MAX_ARTIFACT_BYTES + 32 * 1024
            && pair.critic_artifact_bundle.len() <= MAX_ARTIFACT_BYTES + 32 * 1024,
        "Pair role artifact exceeds its bound"
    );
    let (solver_manifest_bytes, solver_checkpoint_bytes) =
        decode_artifact_bundle(&pair.solver_artifact_bundle)?;
    let (critic_manifest_bytes, critic_checkpoint_bytes) =
        decode_artifact_bundle(&pair.critic_artifact_bundle)?;
    let solver =
        LoadedModularNoesis::load_bytes_flex(&solver_manifest_bytes, &solver_checkpoint_bytes)?;
    let critic =
        LoadedModularNoesis::load_bytes_flex(&critic_manifest_bytes, &critic_checkpoint_bytes)?;
    let contract = ModularNoesisPairContract::from_json_bytes(&pair.pair_contract_json)?;
    contract.validate(&solver.manifest, &critic.manifest)?;
    let pair_contract_sha256 = contract.contract_sha256()?;
    ensure!(
        contract.pair_training_run_sha256 == pair.pair_run_sha256
            && pair_contract_sha256 == pair.pair_contract_sha256,
        "Pair contract does not match the pinned pair bundle"
    );
    let bidirectional = match contract.direction {
        NoesisMessageDirection::SolverToCritic => false,
        NoesisMessageDirection::SolverCriticBidirectional => true,
    };
    ensure!(
        !bidirectional || snapshot.cases.len() >= 2,
        "Bidirectional feedback ablations require at least two held-out cases"
    );
    ensure!(
        contract.schema_id
            == if bidirectional {
                MODULAR_NOESIS_BIDIRECTIONAL_PAIR_SCHEMA_ID
            } else {
                MODULAR_NOESIS_PAIR_SCHEMA_ID
            },
        "Pair bundle uses an unsupported communication schema"
    );
    validate_role(&solver, NoesisMechanism::Solver)?;
    validate_role(&critic, NoesisMechanism::Critic)?;
    ensure!(
        solver.manifest.task_schema_id.as_deref() == Some(MODULAR_NOESIS_MAZE4X4_SOLVER_SCHEMA_ID),
        "Pair Solver does not declare the fixed maze4x4 task schema"
    );

    let evaluator_sha256 = evaluator_binary_sha256()?;
    let mut intermediates = Vec::with_capacity(snapshot.cases.len());
    for case in &snapshot.cases {
        intermediates.push(score_case(case, &solver, &critic)?);
    }
    if bidirectional {
        for index in 0..intermediates.len() {
            let shuffled_index = (index + 1) % intermediates.len();
            let case = &snapshot.cases[index];
            let feedback = score_feedback(
                case,
                &solver,
                intermediates[index].solver_state.clone(),
                &intermediates[index].critic_message,
                &intermediates[shuffled_index].critic_message,
            )?;
            intermediates[index].score.feedback = Some(feedback);
        }
    }
    let scores = intermediates
        .into_iter()
        .map(|intermediate| intermediate.score)
        .collect::<Vec<_>>();
    let cases = scores.len();
    ensure!(cases > 0, "Maze snapshot contains no cases");
    let learned_critic_accepts = scores
        .iter()
        .filter(|score| score.learned_critic_accepted)
        .count();
    let learned_verified_routes = scores.iter().filter(|score| score.learned_verified).count();
    let zero_message_critic_accepts = scores
        .iter()
        .filter(|score| score.zero_message_critic_accepted)
        .count();
    let zero_message_verified_routes = scores
        .iter()
        .filter(|score| score.zero_message_verified)
        .count();
    let feedback_summary = if bidirectional {
        let feedback = scores
            .iter()
            .filter_map(|score| score.feedback.as_ref())
            .collect::<Vec<_>>();
        ensure!(
            feedback.len() == cases,
            "Bidirectional pair evaluation omitted feedback cases"
        );
        let learned = feedback.iter().filter(|case| case.learned_verified).count();
        let zero = feedback
            .iter()
            .filter(|case| case.zero_message_verified)
            .count();
        let shuffled = feedback
            .iter()
            .filter(|case| case.shuffled_message_verified)
            .count();
        Some(PairFeedbackSummary {
            learned_verified_routes: learned,
            zero_message_verified_routes: zero,
            shuffled_message_verified_routes: shuffled,
            learned_verified_route_rate: learned as f64 / cases as f64,
            zero_message_verified_route_rate: zero as f64 / cases as f64,
            shuffled_message_verified_route_rate: shuffled as f64 / cases as f64,
        })
    } else {
        None
    };
    let report = PairEvaluationReport {
        format_version: if bidirectional { 2 } else { 1 },
        evaluator_id: EVALUATOR_ID.into(),
        evaluator_revision: EVALUATOR_REVISION.into(),
        evaluator_sha256: evaluator_sha256.clone(),
        evaluator_execution: "standalone Rust CLI binary".into(),
        pair_bundle_sha256: pair_bundle_sha256.clone(),
        pair_run_sha256: pair.pair_run_sha256,
        pair_contract_sha256: pair_contract_sha256.clone(),
        pair_contract_schema: contract.schema_id,
        architecture_id: solver.manifest.architecture_id.clone(),
        architecture_revision: ARCHITECTURE_REVISION.into(),
        solver_artifact_sha256: solver.artifact_id().to_owned(),
        critic_artifact_sha256: critic.artifact_id().to_owned(),
        snapshot_sha256: snapshot_sha256.clone(),
        snapshot_split: snapshot.split,
        snapshot_generator_id: snapshot.generator_id,
        snapshot_generator_revision: snapshot.generator_revision,
        cases,
        learned_critic_accepts,
        learned_verified_routes,
        zero_message_critic_accepts,
        zero_message_verified_routes,
        learned_verified_route_rate: learned_verified_routes as f64 / cases as f64,
        zero_message_verified_route_rate: zero_message_verified_routes as f64 / cases as f64,
        metric_name: "verified_shortest_route_rate_after_critic_acceptance".into(),
        // A separate executable and held-out snapshot are useful reproducibility
        // boundaries; neither proves semantic or external-source independence.
        independent_evaluation: false,
        independence_limit: "Separate process and pre-generated procedural snapshot do not establish semantic or external-source independence from training; this is not a neural safety evaluation.".into(),
        inference_steps_per_role: REASONING_STEPS,
        inference_calls_by_role: bidirectional.then_some(InferenceCallsByRole {
            solver: 4,
            critic: 2,
        }),
        feedback_message_shuffle: bidirectional.then(|| "next_case_cyclic".into()),
        feedback_summary: feedback_summary.clone(),
        case_scores: scores,
    };
    let report_bytes = serde_json::to_vec_pretty(&report)?;
    ensure!(
        report_bytes.len() <= MAX_EVALUATION_REPORT_BYTES,
        "Pair evaluation report exceeds its byte limit"
    );
    let summary = PairEvaluationSummary {
        evaluator_id: EVALUATOR_ID,
        evaluator_revision: EVALUATOR_REVISION,
        evaluator_sha256,
        pair_bundle_sha256,
        pair_contract_sha256,
        snapshot_sha256,
        report_sha256: sha256(&report_bytes),
        report_bytes: report_bytes.len(),
        cases,
        learned_verified_route_rate: report.learned_verified_route_rate,
        zero_message_verified_route_rate: report.zero_message_verified_route_rate,
        feedback_summary,
        independent_evaluation: false,
    };
    Ok((report, summary, report_bytes))
}

fn validate_role(model: &LoadedModularNoesis, mechanism: NoesisMechanism) -> Result<()> {
    ensure!(
        model.mechanism() == mechanism
            && model.manifest.observation_width == OBSERVATION_WIDTH
            && model.manifest.candidate_width == CANDIDATE_WIDTH
            && model.manifest.hidden_width == 24
            && model.manifest.message_width == MESSAGE_WIDTH
            && model.manifest.output_width == OUTPUT_WIDTH,
        "Pair role does not match the fixed maze4x4/v1 dimensions"
    );
    Ok(())
}

fn score_case(
    case: &MazeCase,
    solver: &LoadedModularNoesis,
    critic: &LoadedModularNoesis,
) -> Result<PairCaseIntermediate> {
    let (observation, attention_mask) = model_inputs(case);
    let solver_input =
        ModularNoesisInput::new(observation.clone(), vec![0.0; CELLS * CANDIDATE_WIDTH]);
    let solver_state =
        solver.initialize_state((0..CELLS).map(|cell| format!("cell-{cell}")).collect())?;
    let solver_output = solver.infer_bounded(
        &attention_mask,
        &[0.0; MESSAGE_WIDTH],
        &solver_input,
        solver_state,
        REASONING_STEPS,
        1.0,
    )?;
    ensure!(
        solver_output.candidate_logits.len() == CELLS * OUTPUT_WIDTH
            && solver_output
                .candidate_logits
                .iter()
                .all(|value| value.is_finite())
            && solver_output.next_peer_message.len() == MESSAGE_WIDTH
            && solver_output
                .next_peer_message
                .iter()
                .all(|value| value.is_finite() && value.abs() <= 1.0),
        "Solver returned invalid maze logits or a peer message"
    );
    let (route, solver_reached_goal) = decode_route(case, &solver_output.candidate_logits);
    let candidate_features = route_features(&route)?;
    let confidence = route_confidence(&solver_output.candidate_logits, &route)?;
    let hypothesis = TypedHypothesis {
        id: "maze4x4.solver-proposal.v1".into(),
        values: vec![StructuredValue::IntegerVector(
            route.iter().map(|cell| *cell as i64).collect(),
        )],
        confidence,
        origin: NoesisMechanism::Solver,
    };
    let critic_input =
        ModularNoesisInput::new(observation, candidate_features).with_candidate(hypothesis);
    let learned_output = infer_critic(
        critic,
        &attention_mask,
        &critic_input,
        &solver_output.next_peer_message,
    )?;
    let zero_output = infer_critic(
        critic,
        &attention_mask,
        &critic_input,
        &[0.0; MESSAGE_WIDTH],
    )?;
    ensure!(
        learned_output.next_peer_message.len() == MESSAGE_WIDTH
            && learned_output
                .next_peer_message
                .iter()
                .all(|value| value.is_finite() && value.abs() <= 1.0),
        "Critic returned an invalid feedback message"
    );
    let learned_class = control_class(&learned_output.control_logits)?;
    let zero_class = control_class(&zero_output.control_logits)?;
    let candidate_sha256 = sha256(&serde_json::to_vec(&route)?);
    let score = PairCaseScore {
        case_id: case.case_id.clone(),
        candidate_sha256,
        solver_reached_goal,
        learned_critic_class: learned_class,
        learned_critic_accepted: learned_class == 4,
        learned_verified: learned_class == 4 && shortest_route(case, &route),
        zero_message_critic_class: zero_class,
        zero_message_critic_accepted: zero_class == 4,
        zero_message_verified: zero_class == 4 && shortest_route(case, &route),
        feedback: None,
    };
    Ok(PairCaseIntermediate {
        score,
        solver_state: solver_output.state,
        critic_message: learned_output.next_peer_message,
    })
}

struct PairCaseIntermediate {
    score: PairCaseScore,
    solver_state: cogfabric_jev_model::modular_noesis::ModularNoesisState,
    critic_message: Vec<f32>,
}

fn score_feedback(
    case: &MazeCase,
    solver: &LoadedModularNoesis,
    solver_state: cogfabric_jev_model::modular_noesis::ModularNoesisState,
    learned_message: &[f32],
    shuffled_message: &[f32],
) -> Result<PairFeedbackCaseScore> {
    let (observation, attention_mask) = model_inputs(case);
    let input = ModularNoesisInput::new(observation, vec![0.0; CELLS * CANDIDATE_WIDTH]);
    let learned = infer_feedback_solver(
        solver,
        &attention_mask,
        &input,
        learned_message,
        solver_state.clone(),
    )?;
    let zero = infer_feedback_solver(
        solver,
        &attention_mask,
        &input,
        &[0.0; MESSAGE_WIDTH],
        solver_state.clone(),
    )?;
    let shuffled = infer_feedback_solver(
        solver,
        &attention_mask,
        &input,
        shuffled_message,
        solver_state,
    )?;
    for (condition, output) in [
        ("learned", &learned),
        ("zero", &zero),
        ("shuffled", &shuffled),
    ] {
        ensure!(
            output.candidate_logits.len() == CELLS * OUTPUT_WIDTH
                && output
                    .candidate_logits
                    .iter()
                    .all(|value| value.is_finite()),
            "Feedback Solver returned invalid {condition} maze logits"
        );
    }
    let (learned_route, learned_reached_goal) = decode_route(case, &learned.candidate_logits);
    let (zero_route, zero_reached_goal) = decode_route(case, &zero.candidate_logits);
    let (shuffled_route, shuffled_reached_goal) = decode_route(case, &shuffled.candidate_logits);
    let learned_verified = learned_reached_goal && shortest_route(case, &learned_route);
    let zero_verified = zero_reached_goal && shortest_route(case, &zero_route);
    let shuffled_verified = shuffled_reached_goal && shortest_route(case, &shuffled_route);
    Ok(PairFeedbackCaseScore {
        learned_candidate_sha256: sha256(&serde_json::to_vec(&learned_route)?),
        learned_reached_goal,
        learned_verified,
        zero_message_candidate_sha256: sha256(&serde_json::to_vec(&zero_route)?),
        zero_message_reached_goal: zero_reached_goal,
        zero_message_verified: zero_verified,
        shuffled_message_candidate_sha256: sha256(&serde_json::to_vec(&shuffled_route)?),
        shuffled_message_reached_goal: shuffled_reached_goal,
        shuffled_message_verified: shuffled_verified,
    })
}

fn infer_feedback_solver(
    solver: &LoadedModularNoesis,
    attention_mask: &[u8],
    input: &ModularNoesisInput,
    peer_message: &[f32],
    state: cogfabric_jev_model::modular_noesis::ModularNoesisState,
) -> Result<cogfabric_jev_model::modular_noesis::ModularNoesisOutput> {
    solver
        .infer_bounded(
            attention_mask,
            peer_message,
            input,
            state,
            REASONING_STEPS,
            1.0,
        )
        .context("Feedback Solver inference failed on fixed maze4x4/v1 input")
}

fn infer_critic(
    critic: &LoadedModularNoesis,
    attention_mask: &[u8],
    input: &ModularNoesisInput,
    peer_message: &[f32],
) -> Result<cogfabric_jev_model::modular_noesis::ModularNoesisOutput> {
    let state = critic.initialize_state((0..CELLS).map(|cell| format!("cell-{cell}")).collect())?;
    critic
        .infer_bounded(
            attention_mask,
            peer_message,
            input,
            state,
            REASONING_STEPS,
            1.0,
        )
        .context("Critic inference failed on fixed maze4x4/v1 input")
}

fn control_class(logits: &[f32]) -> Result<usize> {
    ensure!(
        logits.len() == 5 && logits.iter().all(|value| value.is_finite()),
        "Critic returned invalid control logits"
    );
    logits
        .iter()
        .enumerate()
        .max_by(|left, right| left.1.total_cmp(right.1))
        .map(|(index, _)| index)
        .context("Critic returned no control decision")
}

fn decode_route(case: &MazeCase, logits: &[f32]) -> (Vec<usize>, bool) {
    let mut route = vec![case.start];
    let mut current = case.start;
    for _ in 0..CELLS {
        if current == case.goal {
            return (route, true);
        }
        let row = &logits[current * OUTPUT_WIDTH..(current + 1) * OUTPUT_WIDTH];
        let action = row
            .iter()
            .enumerate()
            .max_by(|left, right| left.1.total_cmp(right.1))
            .map(|(index, _)| index)
            .unwrap_or(4);
        let Some(next) = move_in_direction(current, action) else {
            return (route, false);
        };
        if case.walls[next] || route.contains(&next) {
            return (route, false);
        }
        route.push(next);
        current = next;
    }
    (route, current == case.goal)
}

fn route_features(route: &[usize]) -> Result<Vec<f32>> {
    ensure!(
        !route.is_empty() && route.len() <= CELLS && route.iter().all(|cell| *cell < CELLS),
        "Solver route prefix is outside the bounded maze schema"
    );
    let mut features = vec![0.0; CELLS * CANDIDATE_WIDTH];
    let mut visited = [false; CELLS];
    for (step, cell) in route.iter().copied().enumerate() {
        if visited[cell] {
            features[cell * CANDIDATE_WIDTH + 1] = 1.0;
        }
        visited[cell] = true;
        features[cell * CANDIDATE_WIDTH] = (step + 1) as f32 / route.len() as f32;
    }
    Ok(features)
}

fn route_confidence(logits: &[f32], route: &[usize]) -> Result<f32> {
    ensure!(
        logits.len() == CELLS * OUTPUT_WIDTH && !route.is_empty() && route.len() <= CELLS,
        "Solver route confidence inputs are malformed"
    );
    if route.len() == 1 {
        return Ok(0.0);
    }
    let mut confidence = 0.0;
    for edge in route.windows(2) {
        let action = (0..4)
            .find(|direction| move_in_direction(edge[0], *direction) == Some(edge[1]))
            .context("Solver proposal contains a non-adjacent move")?;
        let row = &logits[edge[0] * OUTPUT_WIDTH..(edge[0] + 1) * OUTPUT_WIDTH];
        let maximum = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let denominator = row
            .iter()
            .map(|value| (*value - maximum).exp())
            .sum::<f32>();
        ensure!(
            denominator.is_finite() && denominator > 0.0,
            "Invalid Solver logits"
        );
        confidence += (row[action] - maximum).exp() / denominator;
    }
    Ok((confidence / (route.len() - 1) as f32).clamp(0.0, 1.0))
}

fn shortest_route(case: &MazeCase, route: &[usize]) -> bool {
    if route.first() != Some(&case.start)
        || route.last() != Some(&case.goal)
        || route.iter().any(|cell| *cell >= CELLS || case.walls[*cell])
        || route.windows(2).any(|edge| {
            move_in_direction(edge[0], 0) != Some(edge[1])
                && move_in_direction(edge[0], 1) != Some(edge[1])
                && move_in_direction(edge[0], 2) != Some(edge[1])
                && move_in_direction(edge[0], 3) != Some(edge[1])
        })
    {
        return false;
    }
    let mut distances = [usize::MAX; CELLS];
    distances[case.goal] = 0;
    let mut queue = VecDeque::from([case.goal]);
    while let Some(cell) = queue.pop_front() {
        for direction in 0..4 {
            let Some(next) = move_in_direction(cell, direction) else {
                continue;
            };
            if !case.walls[next] && distances[next] == usize::MAX {
                distances[next] = distances[cell] + 1;
                queue.push_back(next);
            }
        }
    }
    distances[case.start] != usize::MAX && route.len() == distances[case.start] + 1
}

fn move_in_direction(cell: usize, direction: usize) -> Option<usize> {
    let row = cell / 4;
    let col = cell % 4;
    match direction {
        0 if row > 0 => Some(cell - 4),
        1 if col < 3 => Some(cell + 1),
        2 if row < 3 => Some(cell + 4),
        3 if col > 0 => Some(cell - 1),
        _ => None,
    }
}

fn is_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
