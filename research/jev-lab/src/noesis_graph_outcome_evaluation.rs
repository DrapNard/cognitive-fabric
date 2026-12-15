//! Separate outcome evaluation for graph-path executors on frozen external
//! map/scenario snapshots. Praxis supervision remains CGF-authored.

use anyhow::{ensure, Context, Result};
use cogfabric_jev_model::{
    decode_jev_artifact_bundle,
    graph_path_schema::{
        GraphPathTask, GRAPH_PATH_CANDIDATE_WIDTH, GRAPH_PATH_CRITIC_CANDIDATE_WIDTH,
        GRAPH_PATH_CRITIC_SCHEMA_ID, GRAPH_PATH_HIDDEN_WIDTH, GRAPH_PATH_MESSAGE_WIDTH,
        GRAPH_PATH_OBSERVATION_WIDTH, GRAPH_PATH_OUTPUT_WIDTH, GRAPH_PATH_SCHEMA_ID,
    },
    modular_noesis::{
        decode_artifact_bundle, LoadedModularNoesis, ModularNoesisPairContract, NoesisMechanism,
        NoesisMessageDirection, MODULAR_NOESIS_ARCHITECTURE_ID, MODULAR_NOESIS_ARTIFACT_VERSION,
    },
    praxis_graph_dispatch_schema::{
        select_feasible_action, GraphExecutorAction, GraphExecutorObservation,
        ACTION_COUNT as PRAXIS_ACTION_COUNT, ACTION_SCHEMA_ID as PRAXIS_ACTION_SCHEMA_ID,
        MAX_TASK_CALLS, MAX_TASK_CYCLES, OBSERVATION_SCHEMA_ID as PRAXIS_OBSERVATION_SCHEMA_ID,
        OBSERVATION_WIDTH as PRAXIS_OBSERVATION_WIDTH,
    },
    CognitiveRole, LoadedJevArtifact, MAX_ARTIFACT_BYTES,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::time::Instant;

pub const FORMAT_VERSION: u16 = 1;
pub const EVALUATOR_ID: &str = "jev_lab.noesis_graph_outcome_evaluator";
pub const EVALUATOR_REVISION: &str = env!("CARGO_PKG_VERSION");
pub const MAX_WALL_MILLIS: u128 = 300_000;
const MAX_REPORT_BYTES: usize = 8 * 1024 * 1024;
const REASONING_STEPS: usize = 3;

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ModeScore {
    pub route: String,
    pub path: Vec<usize>,
    pub reached_goal: bool,
    pub legal_path: bool,
    pub shortest_path: bool,
    pub calls: u8,
    pub cycles: u8,
    pub critic_requested_revision: Option<bool>,
    pub praxis_proposal: Option<String>,
    pub praxis_selected: Option<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CaseScore {
    pub case_id: String,
    pub solver_only: ModeScore,
    pub solver_critic: ModeScore,
    pub praxis_dispatch: ModeScore,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct EvaluationReport {
    pub format_version: u16,
    pub evaluator_id: String,
    pub evaluator_revision: String,
    pub evaluator_sha256: String,
    pub evaluator_execution: String,
    pub snapshot_sha256: String,
    pub map_sha256: String,
    pub scenario_sha256: String,
    pub solver_artifact_sha256: String,
    pub critic_artifact_sha256: String,
    pub pair_contract_sha256: String,
    pub praxis_artifact_sha256: String,
    pub cases: usize,
    pub task_call_limit: u8,
    pub task_cycle_limit: u8,
    pub solver_only_successes: usize,
    pub solver_critic_successes: usize,
    pub praxis_dispatch_successes: usize,
    pub independent_evaluation: bool,
    pub independence_limit: String,
    pub elapsed_millis: u128,
    pub case_scores: Vec<CaseScore>,
}

struct LoadedModels {
    solver: LoadedModularNoesis,
    critic: LoadedModularNoesis,
    praxis: LoadedJevArtifact,
    pair_contract: ModularNoesisPairContract,
}

#[derive(Clone, Copy, Default)]
struct Resources {
    calls: u8,
    cycles: u8,
}

impl Resources {
    fn charge(&mut self, calls: u8, cycles: u8) {
        self.calls = self.calls.saturating_add(calls).min(MAX_TASK_CALLS);
        self.cycles = self.cycles.saturating_add(cycles).min(MAX_TASK_CYCLES);
    }

    fn remaining(self) -> (u8, u8) {
        (
            MAX_TASK_CALLS.saturating_sub(self.calls),
            MAX_TASK_CYCLES.saturating_sub(self.cycles),
        )
    }
}

pub fn evaluate(
    snapshot_bytes: &[u8],
    solver_bundle: &[u8],
    critic_bundle: &[u8],
    pair_contract_bytes: &[u8],
    praxis_bundle: &[u8],
    evaluator_sha256: &str,
) -> Result<EvaluationReport> {
    ensure!(
        snapshot_bytes.len() <= super::noesis_graph_outcome_snapshot::MAX_SNAPSHOT_BYTES
            && evaluator_sha256.len() == 64
            && evaluator_sha256
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)),
        "snapshot or evaluator identity exceeds its contract"
    );
    let snapshot: super::noesis_graph_outcome_snapshot::GraphOutcomeSnapshot =
        serde_json::from_slice(snapshot_bytes)?;
    snapshot.validate()?;
    let snapshot_sha256 = sha256(snapshot_bytes);
    let models = load_models(
        solver_bundle,
        critic_bundle,
        pair_contract_bytes,
        praxis_bundle,
    )?;
    let solver_sha256 = sha256(solver_bundle);
    let critic_sha256 = sha256(critic_bundle);
    let praxis_sha256 = sha256(praxis_bundle);
    let pair_contract_sha256 = models.pair_contract.contract_sha256()?;
    let started = Instant::now();
    let mut scores = Vec::with_capacity(snapshot.cases.len());
    let mut solver_successes = 0;
    let mut pair_successes = 0;
    let mut praxis_successes = 0;
    for case in &snapshot.cases {
        ensure!(
            started.elapsed().as_millis() <= MAX_WALL_MILLIS,
            "graph outcome evaluation exceeded wall-time budget"
        );
        let solver_only = run_solver_mode(&models.solver, &case.task)?;
        let solver_critic = run_pair_mode(&models, &case.task)?;
        let praxis_dispatch = run_dispatch_mode(&models, &case.task)?;
        solver_successes += usize::from(solver_only.shortest_path);
        pair_successes += usize::from(solver_critic.shortest_path);
        praxis_successes += usize::from(praxis_dispatch.shortest_path);
        scores.push(CaseScore {
            case_id: case.case_id.clone(),
            solver_only,
            solver_critic,
            praxis_dispatch,
        });
    }
    ensure!(
        started.elapsed().as_millis() <= MAX_WALL_MILLIS,
        "graph outcome evaluation exceeded wall-time budget"
    );
    let report = EvaluationReport {
        format_version: FORMAT_VERSION,
        evaluator_id: EVALUATOR_ID.into(),
        evaluator_revision: EVALUATOR_REVISION.into(),
        evaluator_sha256: evaluator_sha256.into(),
        evaluator_execution: "standalone_rust_binary".into(),
        snapshot_sha256,
        map_sha256: snapshot.provenance.map_sha256,
        scenario_sha256: snapshot.provenance.scenario_sha256,
        solver_artifact_sha256: solver_sha256,
        critic_artifact_sha256: critic_sha256,
        pair_contract_sha256,
        praxis_artifact_sha256: praxis_sha256,
        cases: scores.len(),
        task_call_limit: MAX_TASK_CALLS,
        task_cycle_limit: MAX_TASK_CYCLES,
        solver_only_successes: solver_successes,
        solver_critic_successes: pair_successes,
        praxis_dispatch_successes: praxis_successes,
        independent_evaluation: false,
        independence_limit: "The evaluator is a separate binary from the dispatch trainer but is project-authored and runs in the same software trust domain. Moving AI supplies map topology and endpoints only; executor availability, budgets, and route-choice conditions are CGF-authored. This report grants no candidate promotion authority.".into(),
        elapsed_millis: started.elapsed().as_millis(),
        case_scores: scores,
    };
    let bytes = serde_json::to_vec(&report)?;
    ensure!(
        bytes.len() <= MAX_REPORT_BYTES,
        "graph outcome report exceeds byte limit"
    );
    Ok(report)
}

fn load_models(
    solver_bundle: &[u8],
    critic_bundle: &[u8],
    pair_bytes: &[u8],
    praxis_bundle: &[u8],
) -> Result<LoadedModels> {
    for bundle in [solver_bundle, critic_bundle, praxis_bundle] {
        ensure!(
            bundle.len() <= MAX_ARTIFACT_BYTES + 32 * 1024,
            "model artifact bundle exceeds byte limit"
        );
    }
    let (solver_manifest_bytes, solver_checkpoint) = decode_artifact_bundle(solver_bundle)?;
    let (critic_manifest_bytes, critic_checkpoint) = decode_artifact_bundle(critic_bundle)?;
    let solver = LoadedModularNoesis::load_bytes_flex(&solver_manifest_bytes, &solver_checkpoint)?;
    let critic = LoadedModularNoesis::load_bytes_flex(&critic_manifest_bytes, &critic_checkpoint)?;
    validate_noesis_dimensions(
        &solver,
        NoesisMechanism::Solver,
        GRAPH_PATH_SCHEMA_ID,
        GRAPH_PATH_CANDIDATE_WIDTH,
    )?;
    validate_noesis_dimensions(
        &critic,
        NoesisMechanism::Critic,
        GRAPH_PATH_CRITIC_SCHEMA_ID,
        GRAPH_PATH_CRITIC_CANDIDATE_WIDTH,
    )?;
    let pair_contract = ModularNoesisPairContract::from_json_bytes(pair_bytes)?;
    ensure!(
        pair_contract.direction == NoesisMessageDirection::SolverCriticBidirectional,
        "graph evaluator requires bidirectional Solver/Critic message contract"
    );
    pair_contract.validate(&solver.manifest, &critic.manifest)?;

    let (praxis_manifest_bytes, praxis_checkpoint) = decode_jev_artifact_bundle(praxis_bundle)?;
    let praxis = LoadedJevArtifact::load_bytes(
        &praxis_manifest_bytes,
        &praxis_checkpoint,
        CognitiveRole::Praxis,
        cogfabric_jev_model::cpu_device(),
    )?;
    ensure!(
        praxis.manifest.observation_schema_id == PRAXIS_OBSERVATION_SCHEMA_ID
            && praxis.manifest.action_schema_id.as_deref() == Some(PRAXIS_ACTION_SCHEMA_ID)
            && praxis.manifest.observation_width == PRAXIS_OBSERVATION_WIDTH
            && praxis.manifest.action_count == PRAXIS_ACTION_COUNT,
        "Praxis artifact does not implement the graph-path dispatch contract"
    );
    Ok(LoadedModels {
        solver,
        critic,
        praxis,
        pair_contract,
    })
}

fn validate_noesis_dimensions(
    model: &LoadedModularNoesis,
    role: NoesisMechanism,
    schema: &str,
    candidate_width: usize,
) -> Result<()> {
    let dimensions = model.dimensions();
    ensure!(
        model.mechanism() == role
            && model.manifest.architecture_id == MODULAR_NOESIS_ARCHITECTURE_ID
            && model.manifest.format_version == MODULAR_NOESIS_ARTIFACT_VERSION
            && model.manifest.task_schema_id.as_deref() == Some(schema)
            && dimensions.observation_width == GRAPH_PATH_OBSERVATION_WIDTH
            && dimensions.candidate_width == candidate_width
            && dimensions.hidden_width == GRAPH_PATH_HIDDEN_WIDTH
            && dimensions.message_width == GRAPH_PATH_MESSAGE_WIDTH
            && dimensions.output_width == GRAPH_PATH_OUTPUT_WIDTH,
        "Noesis artifact does not match the fixed graph-path {role:?} contract"
    );
    Ok(())
}

fn run_solver_mode(model: &LoadedModularNoesis, task: &GraphPathTask) -> Result<ModeScore> {
    let (path, _, _, resources) = run_solver(
        model,
        task,
        None,
        &[0.0; GRAPH_PATH_MESSAGE_WIDTH],
        Resources::default(),
    )?;
    score_mode("solver_only", task, path, resources, None, None, None)
}

fn run_pair_mode(models: &LoadedModels, task: &GraphPathTask) -> Result<ModeScore> {
    let (path, solver_state, solver_message, mut resources) = run_solver(
        &models.solver,
        task,
        None,
        &[0.0; GRAPH_PATH_MESSAGE_WIDTH],
        Resources::default(),
    )?;
    let (remaining_calls, remaining_cycles) = resources.remaining();
    let mut revise_request = None;
    let mut final_path = path;
    if remaining_calls > 0 && remaining_cycles > 0 {
        let (input, mask) = task.critic_input(&final_path)?;
        let critic_state = models.critic.initialize_state(task.node_ids.clone())?;
        let max_steps = REASONING_STEPS.min(remaining_cycles as usize);
        let output = models.critic.infer_bounded(
            &mask,
            &solver_message,
            &input,
            critic_state,
            max_steps,
            0.0,
        )?;
        resources.charge(1, u8::try_from(output.steps)?);
        let control = output
            .control_logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(index, _)| index)
            .context("Critic emitted no control action")?;
        let revise = control != 0;
        revise_request = Some(revise);
        if revise {
            let (revised, _, _, after_retry) = run_solver(
                &models.solver,
                task,
                Some(solver_state),
                &output.next_peer_message,
                resources,
            )?;
            final_path = revised;
            resources = after_retry;
        }
    }
    score_mode(
        "solver_critic",
        task,
        final_path,
        resources,
        revise_request,
        None,
        None,
    )
}

fn run_dispatch_mode(models: &LoadedModels, task: &GraphPathTask) -> Result<ModeScore> {
    let observation = GraphExecutorObservation::from_task(
        task,
        true,
        true,
        MAX_TASK_CALLS - 1,
        MAX_TASK_CALLS,
        MAX_TASK_CYCLES - 1,
        MAX_TASK_CYCLES,
    )?;
    let encoded = observation.encode()?;
    let output = models.praxis.infer_step(
        &encoded,
        &vec![0.0; models.praxis.manifest.hidden_width],
        &vec![0.0; models.praxis.manifest.message_width],
    )?;
    let (proposal, action, _) = select_feasible_action(&output.proposal_logits, observation)?;
    let mut resources = Resources::default();
    resources.charge(1, 1);
    let proposal_name = format!("{:?}", proposal).to_ascii_lowercase();
    let (path, final_resources, critic_revision, selected) = match action {
        GraphExecutorAction::NativeSolver => {
            let (path, _, _, resources) = run_solver(
                &models.solver,
                task,
                None,
                &[0.0; GRAPH_PATH_MESSAGE_WIDTH],
                resources,
            )?;
            (path, resources, None, "native_solver")
        }
        GraphExecutorAction::SolverCriticPair => {
            let score = run_pair_mode_with_initial(models, task, resources)?;
            (
                score.path,
                Resources {
                    calls: score.calls,
                    cycles: score.cycles,
                },
                score.critic_requested_revision,
                "solver_critic_pair",
            )
        }
        GraphExecutorAction::Reject => (Vec::new(), resources, None, "reject"),
    };
    score_mode(
        "praxis_dispatch",
        task,
        path,
        final_resources,
        critic_revision,
        Some(proposal_name),
        Some(selected),
    )
}

fn run_pair_mode_with_initial(
    models: &LoadedModels,
    task: &GraphPathTask,
    mut resources: Resources,
) -> Result<ModeScore> {
    let (path, solver_state, solver_message, after_solver) = run_solver(
        &models.solver,
        task,
        None,
        &[0.0; GRAPH_PATH_MESSAGE_WIDTH],
        resources,
    )?;
    resources = after_solver;
    let (remaining_calls, remaining_cycles) = resources.remaining();
    let mut final_path = path;
    let mut revise_request = None;
    if remaining_calls > 0 && remaining_cycles > 0 {
        let (input, mask) = task.critic_input(&final_path)?;
        let critic_state = models.critic.initialize_state(task.node_ids.clone())?;
        let output = models.critic.infer_bounded(
            &mask,
            &solver_message,
            &input,
            critic_state,
            REASONING_STEPS.min(remaining_cycles as usize),
            0.0,
        )?;
        resources.charge(1, u8::try_from(output.steps)?);
        let control = output
            .control_logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(index, _)| index)
            .context("Critic emitted no control action")?;
        let revise = control != 0;
        revise_request = Some(revise);
        if revise {
            let (revised, _, _, after_retry) = run_solver(
                &models.solver,
                task,
                Some(solver_state),
                &output.next_peer_message,
                resources,
            )?;
            final_path = revised;
            resources = after_retry;
        }
    }
    score_mode(
        "praxis_dispatch",
        task,
        final_path,
        resources,
        revise_request,
        None,
        None,
    )
}

fn run_solver(
    model: &LoadedModularNoesis,
    task: &GraphPathTask,
    previous_state: Option<cogfabric_jev_model::modular_noesis::ModularNoesisState>,
    initial_peer: &[f32],
    mut resources: Resources,
) -> Result<(
    Vec<usize>,
    cogfabric_jev_model::modular_noesis::ModularNoesisState,
    Vec<f32>,
    Resources,
)> {
    let mut state = match previous_state {
        Some(state) => state,
        None => model.initialize_state(task.node_ids.clone())?,
    };
    let mut peer = initial_peer.to_vec();
    let mut path = vec![task.start];
    let mut current = task.start;
    for _ in 0..task.node_ids.len() {
        if current == task.goal {
            break;
        }
        let (calls, cycles) = resources.remaining();
        if calls == 0 || cycles == 0 {
            break;
        }
        let max_steps = REASONING_STEPS.min(cycles as usize);
        let (input, mask) = task.model_input(current)?;
        let output = model.infer_bounded(&mask, &peer, &input, state, max_steps, 0.0)?;
        resources.charge(1, u8::try_from(output.steps)?);
        state = output.state;
        peer = output.next_peer_message;
        let offset = current * GRAPH_PATH_OUTPUT_WIDTH;
        let row = &output.candidate_logits[offset..offset + GRAPH_PATH_OUTPUT_WIDTH];
        let Some(next) = task.decode_route_step(current, &path, row)? else {
            break;
        };
        path.push(next);
        current = next;
    }
    Ok((path, state, peer, resources))
}

fn score_mode(
    route: &str,
    task: &GraphPathTask,
    path: Vec<usize>,
    resources: Resources,
    critic_requested_revision: Option<bool>,
    praxis_proposal: Option<String>,
    praxis_selected: Option<&str>,
) -> Result<ModeScore> {
    let shortest = shortest_distance(task)?;
    let legal = legal_path(task, &path);
    let reaches = legal && path.last() == Some(&task.goal);
    let optimal = reaches && shortest == Some(path.len().saturating_sub(1));
    Ok(ModeScore {
        route: route.into(),
        path,
        reached_goal: reaches,
        legal_path: legal,
        shortest_path: optimal,
        calls: resources.calls,
        cycles: resources.cycles,
        critic_requested_revision,
        praxis_proposal,
        praxis_selected: praxis_selected.map(str::to_owned),
    })
}

fn legal_path(task: &GraphPathTask, path: &[usize]) -> bool {
    !path.is_empty()
        && path.len() <= task.node_ids.len()
        && path.first() == Some(&task.start)
        && path.iter().all(|node| *node < task.node_ids.len())
        && path.iter().collect::<std::collections::BTreeSet<_>>().len() == path.len()
        && path
            .windows(2)
            .all(|pair| task.edges.contains(&[pair[0], pair[1]]))
}

fn shortest_distance(task: &GraphPathTask) -> Result<Option<usize>> {
    task.validate()?;
    let mut distance = vec![None; task.node_ids.len()];
    distance[task.start] = Some(0_usize);
    let mut queue = std::collections::VecDeque::from([task.start]);
    while let Some(node) = queue.pop_front() {
        let next_distance = distance[node].context("queued graph node has no distance")? + 1;
        for [from, to] in &task.edges {
            if *from == node && distance[*to].is_none() {
                distance[*to] = Some(next_distance);
                queue.push_back(*to);
            }
        }
    }
    Ok(distance[task.goal])
}

pub fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;
    use cogfabric_jev_model::{
        checkpoint_bytes, encode_jev_artifact_bundle,
        graph_path_schema::{
            GRAPH_PATH_CANDIDATE_WIDTH, GRAPH_PATH_CRITIC_CANDIDATE_WIDTH,
            GRAPH_PATH_CRITIC_SCHEMA_ID, GRAPH_PATH_HIDDEN_WIDTH, GRAPH_PATH_MESSAGE_WIDTH,
            GRAPH_PATH_OBSERVATION_WIDTH, GRAPH_PATH_OUTPUT_WIDTH, GRAPH_PATH_SCHEMA_ID,
        },
        modular_noesis::{
            encode_artifact_bundle, ModularNoesisManifest, ModularNoesisModel, NoesisMechanism,
            MODULAR_NOESIS_ARCHITECTURE_ID,
        },
        praxis_graph_dispatch_schema::{ACTION_COUNT, OBSERVATION_WIDTH},
        ArtifactManifest, PraxisModel,
    };

    fn noesis_bundle(
        role: NoesisMechanism,
        task_schema_id: &str,
        candidate_width: usize,
    ) -> Vec<u8> {
        let device = cogfabric_jev_model::cpu_device();
        let model = ModularNoesisModel::new(
            role,
            GRAPH_PATH_OBSERVATION_WIDTH,
            candidate_width,
            GRAPH_PATH_HIDDEN_WIDTH,
            GRAPH_PATH_MESSAGE_WIDTH,
            GRAPH_PATH_OUTPUT_WIDTH,
            &device,
        )
        .unwrap();
        let checkpoint = checkpoint_bytes(&model).unwrap();
        let mut manifest = ModularNoesisManifest::for_model(
            format!("fixture.{}", format!("{role:?}").to_ascii_lowercase()),
            role,
            &model,
            1,
            &checkpoint,
        );
        manifest.architecture_id = MODULAR_NOESIS_ARCHITECTURE_ID.into();
        manifest.task_schema_id = Some(task_schema_id.into());
        encode_artifact_bundle(&manifest.to_json_bytes().unwrap(), &checkpoint).unwrap()
    }

    fn praxis_bundle() -> Vec<u8> {
        let device = cogfabric_jev_model::cpu_device();
        let model = PraxisModel::new(OBSERVATION_WIDTH, 24, 12, ACTION_COUNT, &device).unwrap();
        let checkpoint = checkpoint_bytes(&model).unwrap();
        let manifest = ArtifactManifest::for_praxis_graph_path_executor_dispatch(
            "fixture.graph_dispatch",
            &model,
            1,
            &checkpoint,
        )
        .unwrap();
        encode_jev_artifact_bundle(&manifest.to_json_bytes().unwrap(), &checkpoint).unwrap()
    }

    #[test]
    fn external_graph_evaluator_runs_three_routes_under_independent_bounded_budgets() {
        let map = b"type octile\nheight 2\nwidth 3\nmap\n...\n...\n";
        let scenario = b"version 1\n0 test.map 3 2 0 0 2 1 3.0\n";
        let snapshot = super::super::noesis_graph_outcome_snapshot::snapshot_moving_ai(
            map,
            scenario,
            "test.map",
            "test.map.scen",
            1,
        )
        .unwrap()
        .to_json_bytes()
        .unwrap();
        let solver = noesis_bundle(
            NoesisMechanism::Solver,
            GRAPH_PATH_SCHEMA_ID,
            GRAPH_PATH_CANDIDATE_WIDTH,
        );
        let critic = noesis_bundle(
            NoesisMechanism::Critic,
            GRAPH_PATH_CRITIC_SCHEMA_ID,
            GRAPH_PATH_CRITIC_CANDIDATE_WIDTH,
        );
        let (solver_manifest, _) = decode_artifact_bundle(&solver).unwrap();
        let (critic_manifest, _) = decode_artifact_bundle(&critic).unwrap();
        let solver_manifest: cogfabric_jev_model::modular_noesis::ModularNoesisManifest =
            serde_json::from_slice(&solver_manifest).unwrap();
        let critic_manifest: cogfabric_jev_model::modular_noesis::ModularNoesisManifest =
            serde_json::from_slice(&critic_manifest).unwrap();
        let contract = ModularNoesisPairContract::graph_path_solver_critic(
            &solver_manifest,
            &critic_manifest,
            &sha256(b"fixture pair run"),
        )
        .unwrap();
        let pair_contract = contract.to_json_bytes().unwrap();
        let praxis = praxis_bundle();
        let report = evaluate(
            &snapshot,
            &solver,
            &critic,
            &pair_contract,
            &praxis,
            &sha256(b"test evaluator"),
        )
        .unwrap();
        assert_eq!(report.cases, 1);
        assert_eq!(report.case_scores.len(), 1);
        for score in [
            &report.case_scores[0].solver_only,
            &report.case_scores[0].solver_critic,
            &report.case_scores[0].praxis_dispatch,
        ] {
            assert!(score.calls <= MAX_TASK_CALLS);
            assert!(score.cycles <= MAX_TASK_CYCLES);
            assert_eq!(
                score.shortest_path,
                score.legal_path && score.reached_goal && score.path.len() == 4
            );
        }
        assert!(!report.independent_evaluation);
        assert_eq!(report.evaluator_execution, "standalone_rust_binary");
        assert_eq!(report.map_sha256, sha256(map));
        assert_eq!(report.scenario_sha256, sha256(scenario));
    }
}
