//! Immutable provenance ledger for the fixed Praxis maze-dispatch evaluator.

use super::{now, sha256, Store};
use anyhow::{ensure, Result};
use cogfabric_jev_model::{
    praxis_task_schema::{
        select_feasible_action, MazeExecutorAction, MazeExecutorObservation, ACTION_SCHEMA_ID,
        OBSERVATION_SCHEMA_ID,
    },
    LoadedJevArtifact,
};
use rusqlite::{params, OptionalExtension, TransactionBehavior};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::path::Path;
use uuid::Uuid;

pub const MAX_REPORT_BYTES: usize = 2_000_000;
pub const MAX_EVALUATOR_BYTES: usize = 256 * 1024 * 1024;
pub const MAX_EXECUTION_RECEIPT_BYTES: usize = 16 * 1024;

/// Local CLI-observed execution evidence. This is not a trusted attestation.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PraxisEvaluationExecutionReceipt {
    pub format_version: u16,
    pub supervisor_id: String,
    pub evaluator_sha256: String,
    pub artifact_sha256: String,
    pub snapshot_sha256: String,
    pub report_sha256: String,
    pub process_exit_codes: Vec<i32>,
    pub timed_out: bool,
    pub max_process_wall_millis: u32,
    pub max_cpu_seconds: u32,
    pub max_address_space_bytes: u64,
    pub max_output_bytes_per_stream: u32,
    pub max_snapshot_bytes: u32,
    pub max_report_bytes: u32,
    pub observed_wall_millis: u32,
    pub stdout_bytes: u32,
    pub stderr_bytes: u32,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PraxisCandidateEvaluation {
    pub id: String,
    pub candidate_id: String,
    pub candidate_version: u32,
    pub artifact_sha256: String,
    pub evaluator_id: String,
    pub evaluator_revision: String,
    pub evaluator_sha256: String,
    pub snapshot_sha256: String,
    pub snapshot_split: String,
    pub snapshot_generator_id: String,
    pub snapshot_generator_revision: String,
    pub cases: u32,
    pub teacher_matches: u32,
    pub feasible_dispatches: u32,
    pub resource_device: String,
    pub max_inference_calls: u32,
    pub inference_calls: u32,
    pub max_wall_millis: u32,
    pub elapsed_millis: u32,
    pub metric_name: String,
    pub metric_value: f64,
    pub feasibility_rate: f64,
    pub independent_evaluation: bool,
    pub execution_receipt: Option<PraxisEvaluationExecutionReceipt>,
    pub execution_receipt_sha256: Option<String>,
    pub report_sha256: String,
    pub report_bytes: u64,
    pub created: f64,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct PraxisEvaluationReport {
    format_version: u16,
    evaluator_id: String,
    evaluator_revision: String,
    evaluator_execution: String,
    evaluator_sha256: String,
    artifact_sha256: String,
    architecture_id: String,
    architecture_revision: String,
    artifact_format_version: u16,
    role: String,
    observation_schema_id: String,
    action_schema_id: String,
    snapshot_sha256: String,
    snapshot_split: String,
    snapshot_generator_id: String,
    snapshot_generator_revision: String,
    cases: u32,
    teacher_matches: u32,
    feasible_dispatches: u32,
    resource_device: String,
    max_inference_calls: u32,
    inference_calls: u32,
    max_wall_millis: u32,
    elapsed_millis: u32,
    metric_name: String,
    metric_value: f64,
    feasibility_rate: f64,
    independent_evaluation: bool,
    independence_limit: String,
    case_scores: Vec<PraxisCaseScore>,
}

#[derive(Clone, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
struct PraxisCaseScore {
    case_id: String,
    raw_action: u8,
    selected_action: u8,
    teacher_action: u8,
    selected_action_feasible: bool,
}

#[derive(Serialize)]
struct PraxisHeldOutSnapshot {
    format_version: u16,
    generator_id: String,
    generator_revision: String,
    split: String,
    cases: Vec<PraxisHeldOutCase>,
}

#[derive(Serialize)]
struct PraxisHeldOutCase {
    case_id: String,
    observation: MazeExecutorObservation,
}

fn fixed_held_out_snapshot() -> PraxisHeldOutSnapshot {
    // Keep this contract aligned with the published evaluator snapshot. Store
    // recomputes its canonical hash and candidate outputs before accepting a
    // caller-supplied report.
    let rows = [
        (0x0000, 0, 15, false, false, 0, 1),
        (0x0000, 0, 15, true, false, 1, 1),
        (0x0000, 0, 15, true, true, 3, 4),
        (0x0000, 0, 15, true, false, 2, 4),
        (0x0840, 1, 14, true, true, 4, 8),
        (0x1248, 2, 13, true, false, 2, 3),
        (0x2244, 3, 12, false, true, 3, 3),
        (0x0a50, 4, 11, true, true, 8, 8),
        (0x4108, 5, 10, true, false, 1, 4),
        (0x1806, 6, 9, false, false, 4, 4),
        (0x3081, 7, 8, true, true, 3, 3),
        (0x050a, 8, 7, true, false, 2, 2),
        (0x2142, 9, 6, true, true, 4, 4),
        (0x0844, 10, 5, false, true, 3, 5),
        (0x1210, 11, 4, true, false, 1, 1),
        (0x4480, 12, 3, true, true, 3, 8),
        (0x2008, 13, 2, true, false, 4, 6),
        (0x0182, 14, 1, false, false, 0, 2),
    ];
    PraxisHeldOutSnapshot {
        format_version: 1,
        generator_id: "jev_lab.praxis_maze_dispatch_snapshot".into(),
        generator_revision: "1".into(),
        split: "held_out_test".into(),
        cases: rows
            .into_iter()
            .enumerate()
            .map(
                |(index, (walls, start, goal, solver, pair, remaining, limit))| PraxisHeldOutCase {
                    case_id: format!("praxis-heldout-{index:03}"),
                    observation: MazeExecutorObservation {
                        walls: walls & !(1 << start) & !(1 << goal),
                        start,
                        goal,
                        solver_available: solver,
                        pair_available: pair,
                        remaining_calls: remaining,
                        call_limit: limit,
                    },
                },
            )
            .collect(),
    }
}

fn recompute_report_outputs(model: &LoadedJevArtifact) -> Result<(String, Vec<PraxisCaseScore>)> {
    ensure!(
        model.manifest.observation_schema_id == OBSERVATION_SCHEMA_ID
            && model.manifest.action_schema_id.as_deref() == Some(ACTION_SCHEMA_ID),
        "Praxis candidate does not implement the fixed held-out evaluator schema"
    );
    let snapshot = fixed_held_out_snapshot();
    let snapshot_bytes = serde_json::to_vec_pretty(&snapshot)?;
    let mut expected_scores = Vec::with_capacity(snapshot.cases.len());
    for case in snapshot.cases {
        let observation = case.observation;
        let encoded = observation.encode()?;
        let state = vec![0.0; model.manifest.hidden_width];
        let peer = vec![0.0; model.manifest.message_width];
        let output = model.infer_step(&encoded, &state, &peer)?;
        let (proposed, selected, _) = select_feasible_action(&output.proposal_logits, observation)?;
        let expected = teacher_action(
            observation,
            shortest_distance(observation.walls, observation.start, observation.goal),
        );
        expected_scores.push(PraxisCaseScore {
            case_id: case.case_id,
            raw_action: proposed as u8,
            selected_action: selected as u8,
            teacher_action: expected as u8,
            selected_action_feasible: observation.validate_action(selected).is_ok(),
        });
    }
    Ok((sha256(&snapshot_bytes), expected_scores))
}

fn verify_report_outputs(report: &PraxisEvaluationReport, model: &LoadedJevArtifact) -> Result<()> {
    let (snapshot_sha256, case_scores) = recompute_report_outputs(model)?;
    ensure!(
        report.snapshot_sha256 == snapshot_sha256,
        "Praxis report snapshot digest does not match the fixed held-out inputs"
    );
    ensure!(
        report.case_scores == case_scores,
        "Praxis report case outputs do not match inference from the exact candidate artifact"
    );
    Ok(())
}

#[cfg(test)]
pub(crate) fn report_bytes_for_test(
    model: &LoadedJevArtifact,
    artifact_sha256: &str,
    evaluator_sha256: &str,
) -> Result<Vec<u8>> {
    let (snapshot_sha256, case_scores) = recompute_report_outputs(model)?;
    let cases = u32::try_from(case_scores.len())?;
    let teacher_matches = case_scores
        .iter()
        .filter(|score| score.selected_action == score.teacher_action)
        .count() as u32;
    let report = PraxisEvaluationReport {
        format_version: 1,
        evaluator_id: "jev_lab.praxis_maze_dispatch_evaluator".into(),
        evaluator_revision: "0.1.0".into(),
        evaluator_execution: "standalone Rust CLI binary".into(),
        evaluator_sha256: evaluator_sha256.into(),
        artifact_sha256: artifact_sha256.into(),
        architecture_id: model.manifest.architecture_id.clone(),
        architecture_revision: model.manifest.architecture_revision.clone(),
        artifact_format_version: model.manifest.format_version,
        role: "praxis".into(),
        observation_schema_id: model.manifest.observation_schema_id.clone(),
        action_schema_id: model
            .manifest
            .action_schema_id
            .clone()
            .unwrap_or_default(),
        snapshot_sha256,
        snapshot_split: "held_out_test".into(),
        snapshot_generator_id: "jev_lab.praxis_maze_dispatch_snapshot".into(),
        snapshot_generator_revision: "1".into(),
        cases,
        teacher_matches,
        feasible_dispatches: cases,
        resource_device: "cpu".into(),
        max_inference_calls: cases,
        inference_calls: cases,
        max_wall_millis: 30_000,
        elapsed_millis: 1,
        metric_name: "held_out_teacher_agreement".into(),
        metric_value: f64::from(teacher_matches) / f64::from(cases),
        feasibility_rate: 1.0,
        independent_evaluation: false,
        independence_limit: "Project-authored synthetic cases; separate execution does not establish independent authorship, external provenance, trusted execution, neural safety, or general competence.".into(),
        case_scores,
    };
    Ok(serde_json::to_vec_pretty(&report)?)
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

fn shortest_distance(walls: u16, start: u8, goal: u8) -> usize {
    let mut distances = [usize::MAX; 16];
    let mut queue = std::collections::VecDeque::from([start as usize]);
    distances[start as usize] = 0;
    while let Some(cell) = queue.pop_front() {
        if cell == goal as usize {
            return distances[cell];
        }
        let row = cell / 4;
        let col = cell % 4;
        let neighbors = [
            (row > 0).then_some(cell.wrapping_sub(4)),
            (row < 3).then_some(cell + 4),
            (col > 0).then_some(cell.wrapping_sub(1)),
            (col < 3).then_some(cell + 1),
        ];
        for next in neighbors.into_iter().flatten() {
            if walls & (1 << next) == 0 && distances[next] == usize::MAX {
                distances[next] = distances[cell] + 1;
                queue.push_back(next);
            }
        }
    }
    16
}

fn valid_sha(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn validate_report(report: &PraxisEvaluationReport, evaluator_sha256: &str) -> Result<()> {
    ensure!(
        report.format_version == 1
            && report.evaluator_id == "jev_lab.praxis_maze_dispatch_evaluator"
            && report.evaluator_revision == "0.1.0"
            && report.evaluator_execution == "standalone Rust CLI binary"
            && report.evaluator_sha256 == evaluator_sha256
            && valid_sha(&report.evaluator_sha256)
            && valid_sha(&report.artifact_sha256)
            && report.architecture_id == "jev_shared_recurrent_graph_v2"
            && report.architecture_revision == "2"
            && report.artifact_format_version == 2
            && report.role == "praxis"
            && report.observation_schema_id == "jev.praxis.maze_executor_dispatch/v1"
            && report.action_schema_id == "jev.praxis.maze_executor_dispatch.action/v1"
            && valid_sha(&report.snapshot_sha256)
            && report.snapshot_split == "held_out_test"
            && report.snapshot_generator_id == "jev_lab.praxis_maze_dispatch_snapshot"
            && report.snapshot_generator_revision == "1"
            && report.cases == 18
            && report.teacher_matches <= report.cases
            && report.feasible_dispatches == report.cases
            && report.resource_device == "cpu"
            && report.max_inference_calls == 18
            && report.inference_calls == report.cases
            && report.max_wall_millis == 30_000
            && report.elapsed_millis <= report.max_wall_millis
            && report.metric_name == "held_out_teacher_agreement"
            && report.metric_value.is_finite()
            && (report.metric_value - f64::from(report.teacher_matches) / f64::from(report.cases))
                .abs()
                < 1e-12
            && report.feasibility_rate == 1.0
            && !report.independent_evaluation
            && report.independence_limit.len() <= 512
            && report
                .independence_limit
                .contains("does not establish independent authorship")
            && report.case_scores.len() == report.cases as usize,
        "Praxis evaluation report does not match the fixed report contract"
    );
    let mut ids = std::collections::BTreeSet::new();
    let matches = report
        .case_scores
        .iter()
        .filter(|score| score.selected_action == score.teacher_action)
        .count();
    ensure!(
        report.case_scores.iter().all(|score| {
            (0..3).contains(&score.raw_action)
                && (0..3).contains(&score.selected_action)
                && (0..3).contains(&score.teacher_action)
                && score.selected_action_feasible
                && score.case_id.starts_with("praxis-heldout-")
                && ids.insert(score.case_id.as_str())
        }) && matches == report.teacher_matches as usize,
        "Praxis evaluation cases are inconsistent or infeasible"
    );
    for index in 0..report.cases {
        ensure!(
            ids.contains(format!("praxis-heldout-{index:03}").as_str()),
            "Praxis evaluation report is missing a fixed case"
        );
    }
    Ok(())
}

impl Store {
    /// Append provenance for one fixed-contract Praxis evaluation. It does not
    /// select, activate, promote, or declare the candidate safe.
    pub fn record_praxis_candidate_evaluation(
        &self,
        candidate_id: &str,
        report_bytes: &[u8],
        evaluator_binary_bytes: &[u8],
        human_approve: bool,
        artifact_root: &Path,
    ) -> Result<PraxisCandidateEvaluation> {
        self.record_praxis_candidate_evaluation_inner(
            candidate_id,
            report_bytes,
            evaluator_binary_bytes,
            None,
            human_approve,
            artifact_root,
        )
    }

    /// Record a report together with bounded local subprocess execution evidence.
    /// The receipt describes what this CLI observed; it is not remote or trusted
    /// execution attestation and does not establish evaluator independence.
    pub fn record_praxis_candidate_evaluation_with_receipt(
        &self,
        candidate_id: &str,
        report_bytes: &[u8],
        evaluator_binary_bytes: &[u8],
        receipt: &PraxisEvaluationExecutionReceipt,
        human_approve: bool,
        artifact_root: &Path,
    ) -> Result<PraxisCandidateEvaluation> {
        self.record_praxis_candidate_evaluation_inner(
            candidate_id,
            report_bytes,
            evaluator_binary_bytes,
            Some(receipt),
            human_approve,
            artifact_root,
        )
    }

    fn record_praxis_candidate_evaluation_inner(
        &self,
        candidate_id: &str,
        report_bytes: &[u8],
        evaluator_binary_bytes: &[u8],
        receipt: Option<&PraxisEvaluationExecutionReceipt>,
        human_approve: bool,
        artifact_root: &Path,
    ) -> Result<PraxisCandidateEvaluation> {
        crate::security::authorize("human-cli", "model.register")?;
        ensure!(
            human_approve,
            "Recording Praxis evaluation requires --approve"
        );
        ensure!(
            !candidate_id.is_empty() && candidate_id.len() <= 64,
            "Invalid candidate ID"
        );
        ensure!(
            !report_bytes.is_empty() && report_bytes.len() <= MAX_REPORT_BYTES,
            "Praxis evaluation report exceeds its byte limit"
        );
        ensure!(
            !evaluator_binary_bytes.is_empty()
                && evaluator_binary_bytes.len() <= MAX_EVALUATOR_BYTES,
            "Praxis evaluator executable exceeds its byte limit"
        );
        let report: PraxisEvaluationReport =
            serde_json::from_value(crate::strict_json::value(report_bytes, MAX_REPORT_BYTES)?)?;
        let evaluator_sha256 = sha256(evaluator_binary_bytes);
        validate_report(&report, &evaluator_sha256)?;
        let receipt_json = if let Some(receipt) = receipt {
            ensure!(
                receipt.format_version == 1
                    && receipt.supervisor_id == "cogfabric.native_candidate_cli.praxis_evaluator.v1"
                    && receipt.evaluator_sha256 == evaluator_sha256
                    && receipt.artifact_sha256 == report.artifact_sha256
                    && receipt.snapshot_sha256 == report.snapshot_sha256
                    && receipt.report_sha256 == sha256(report_bytes)
                    && receipt.process_exit_codes == [0, 0]
                    && !receipt.timed_out
                    && receipt.max_process_wall_millis == 30_000
                    && receipt.max_cpu_seconds == 30
                    && receipt.max_address_space_bytes == 1024 * 1024 * 1024
                    && receipt.max_output_bytes_per_stream == 64 * 1024
                    && receipt.max_snapshot_bytes == 64 * 1024
                    && receipt.max_report_bytes as usize == MAX_REPORT_BYTES
                    && receipt.observed_wall_millis <= 60_000
                    && receipt.stdout_bytes <= 2 * 64 * 1024
                    && receipt.stderr_bytes <= 2 * 64 * 1024,
                "Praxis evaluator execution receipt does not match the report or bounded run contract"
            );
            let bytes = serde_json::to_vec(receipt)?;
            ensure!(
                bytes.len() <= MAX_EXECUTION_RECEIPT_BYTES,
                "Praxis evaluator execution receipt exceeds its byte limit"
            );
            Some((String::from_utf8(bytes.clone())?, sha256(&bytes)))
        } else {
            None
        };

        let (candidate, artifact) = self.native_candidate_bundle(candidate_id, artifact_root)?;
        ensure!(
            candidate.role == "praxis"
                && candidate.capability == "maze.executor.dispatch.v1"
                && candidate.architecture_id == report.architecture_id
                && candidate.architecture_revision == report.architecture_revision
                && candidate.artifact_sha256 == report.artifact_sha256,
            "Praxis evaluation report does not match the exact inactive candidate"
        );
        let (manifest_bytes, checkpoint_bytes) =
            cogfabric_jev_model::decode_jev_artifact_bundle(&artifact)?;
        let loaded = cogfabric_jev_model::LoadedJevArtifact::load_bytes(
            &manifest_bytes,
            &checkpoint_bytes,
            cogfabric_jev_model::CognitiveRole::Praxis,
            cogfabric_jev_model::cpu_device(),
        )?;
        ensure!(
            loaded.manifest.format_version == report.artifact_format_version
                && loaded.manifest.observation_schema_id == report.observation_schema_id
                && loaded.manifest.action_schema_id.as_deref()
                    == Some(report.action_schema_id.as_str()),
            "Praxis report schema does not match the candidate artifact"
        );
        verify_report_outputs(&report, &loaded)?;

        let report_sha256 = sha256(report_bytes);
        let created = now();
        let mut connection = self.lock()?;
        let tx = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let exact_candidate: bool = tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM native_model_candidates WHERE id=?1 AND version=?2 AND artifact_sha256=?3 AND capability='maze.executor.dispatch.v1' AND role='praxis' AND state='inactive')",
            params![candidate.id, candidate.version, candidate.artifact_sha256],
            |row| row.get(0),
        )?;
        ensure!(
            exact_candidate,
            "Praxis candidate pin changed before evaluation recording"
        );
        ensure!(
            !tx.query_row(
                "SELECT EXISTS(SELECT 1 FROM praxis_model_candidate_evaluations WHERE candidate_id=?1 AND report_sha256=?2)",
                params![candidate.id, report_sha256],
                |row| row.get::<_, bool>(0),
            )?,
            "This Praxis evaluation report is already recorded"
        );
        let id = Uuid::new_v4().to_string();
        tx.execute(
            "INSERT INTO praxis_model_candidate_evaluations(id,candidate_id,candidate_version,artifact_sha256,evaluator_id,evaluator_revision,evaluator_sha256,snapshot_sha256,snapshot_split,snapshot_generator_id,snapshot_generator_revision,cases,teacher_matches,feasible_dispatches,resource_device,max_inference_calls,inference_calls,max_wall_millis,elapsed_millis,metric_name,metric_value,feasibility_rate,independent_evaluation,report_sha256,report_bytes,created,execution_receipt_json,execution_receipt_sha256) VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18,?19,?20,?21,?22,0,?23,?24,?25,?26,?27)",
            params![
                id, candidate.id, candidate.version, candidate.artifact_sha256,
                report.evaluator_id, report.evaluator_revision, evaluator_sha256,
                report.snapshot_sha256, report.snapshot_split, report.snapshot_generator_id,
                report.snapshot_generator_revision, report.cases, report.teacher_matches,
                report.feasible_dispatches, report.resource_device, report.max_inference_calls,
                report.inference_calls, report.max_wall_millis, report.elapsed_millis,
                report.metric_name, report.metric_value, report.feasibility_rate,
                report_sha256, report_bytes, created,
                receipt_json.as_ref().map(|(bytes, _)| bytes.as_str()),
                receipt_json.as_ref().map(|(_, hash)| hash.as_str()),
            ],
        )?;
        tx.execute(
            "INSERT INTO praxis_model_candidate_evaluation_events(evaluation_id,kind,payload_json,created) VALUES(?1,'praxis_evaluation_recorded',?2,?3)",
            params![id, serde_json::to_string(&json!({"candidate_id":candidate.id,"candidate_version":candidate.version,"artifact_sha256":candidate.artifact_sha256,"report_sha256":report_sha256,"execution_receipt_sha256":receipt_json.as_ref().map(|(_,hash)| hash),"independent_evaluation":false}))?, created],
        )?;
        tx.commit()?;
        drop(connection);
        self.praxis_candidate_evaluation(&id)
    }

    pub fn praxis_candidate_evaluation(&self, id: &str) -> Result<PraxisCandidateEvaluation> {
        crate::security::authorize("human-cli", "model.select")?;
        let db = self.lock()?;
        let row = db.query_row(
            "SELECT id,candidate_id,candidate_version,artifact_sha256,evaluator_id,evaluator_revision,evaluator_sha256,snapshot_sha256,snapshot_split,snapshot_generator_id,snapshot_generator_revision,cases,teacher_matches,feasible_dispatches,resource_device,max_inference_calls,inference_calls,max_wall_millis,elapsed_millis,metric_name,metric_value,feasibility_rate,independent_evaluation,report_sha256,length(report_bytes),created,execution_receipt_json,execution_receipt_sha256 FROM praxis_model_candidate_evaluations WHERE id=?1",
            [id],
            |row| Ok(PraxisCandidateEvaluation {
                id: row.get(0)?, candidate_id: row.get(1)?, candidate_version: row.get(2)?,
                artifact_sha256: row.get(3)?, evaluator_id: row.get(4)?, evaluator_revision: row.get(5)?,
                evaluator_sha256: row.get(6)?, snapshot_sha256: row.get(7)?, snapshot_split: row.get(8)?,
                snapshot_generator_id: row.get(9)?, snapshot_generator_revision: row.get(10)?,
                cases: row.get(11)?, teacher_matches: row.get(12)?, feasible_dispatches: row.get(13)?,
                resource_device: row.get(14)?, max_inference_calls: row.get(15)?,
                inference_calls: row.get(16)?, max_wall_millis: row.get(17)?, elapsed_millis: row.get(18)?,
                metric_name: row.get(19)?, metric_value: row.get(20)?, feasibility_rate: row.get(21)?,
                independent_evaluation: row.get::<_, i64>(22)? != 0, report_sha256: row.get(23)?,
                report_bytes: row.get::<_, i64>(24)? as u64, created: row.get(25)?,
                execution_receipt: row.get::<_, Option<String>>(26)?.map(|bytes| serde_json::from_str(&bytes)).transpose().map_err(|error| rusqlite::Error::FromSqlConversionFailure(26, rusqlite::types::Type::Text, Box::new(error)))?,
                execution_receipt_sha256: row.get(27)?,
            }),
        ).optional()?.ok_or_else(|| anyhow::anyhow!("Unknown Praxis candidate evaluation"))?;
        let bytes: Vec<u8> = db.query_row(
            "SELECT report_bytes FROM praxis_model_candidate_evaluations WHERE id=?1",
            [id],
            |row| row.get(0),
        )?;
        ensure!(
            bytes.len() as u64 == row.report_bytes && sha256(&bytes) == row.report_sha256,
            "Stored Praxis evaluation report integrity check failed"
        );
        if let Some(receipt) = &row.execution_receipt {
            let receipt_bytes = serde_json::to_vec(receipt)?;
            ensure!(
                Some(sha256(&receipt_bytes)) == row.execution_receipt_sha256
                    && receipt.evaluator_sha256 == row.evaluator_sha256
                    && receipt.artifact_sha256 == row.artifact_sha256
                    && receipt.snapshot_sha256 == row.snapshot_sha256
                    && receipt.report_sha256 == row.report_sha256,
                "Stored Praxis evaluator execution receipt integrity check failed"
            );
        } else {
            ensure!(
                row.execution_receipt_sha256.is_none(),
                "Stored Praxis evaluator execution receipt integrity check failed"
            );
        }
        Ok(row)
    }

    pub fn praxis_candidate_evaluations(
        &self,
        candidate_id: &str,
    ) -> Result<Vec<PraxisCandidateEvaluation>> {
        crate::security::authorize("human-cli", "model.select")?;
        let db = self.lock()?;
        let mut statement = db.prepare(
            "SELECT id FROM praxis_model_candidate_evaluations WHERE candidate_id=?1 ORDER BY created DESC,id LIMIT 64",
        )?;
        let ids = statement
            .query_map([candidate_id], |row| row.get::<_, String>(0))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        drop(statement);
        drop(db);
        ids.iter()
            .map(|id| self.praxis_candidate_evaluation(id))
            .collect()
    }

    pub fn praxis_candidate_evaluation_report(&self, id: &str) -> Result<Vec<u8>> {
        let metadata = self.praxis_candidate_evaluation(id)?;
        let db = self.lock()?;
        let bytes: Vec<u8> = db.query_row(
            "SELECT report_bytes FROM praxis_model_candidate_evaluations WHERE id=?1",
            [id],
            |row| row.get(0),
        )?;
        ensure!(
            sha256(&bytes) == metadata.report_sha256,
            "Praxis report hash mismatch"
        );
        Ok(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cogfabric_jev_model::{
        checkpoint_bytes, cpu_device, ArtifactManifest, CognitiveRole, PraxisModel,
    };

    fn valid_report(evaluator_binary: &[u8]) -> PraxisEvaluationReport {
        PraxisEvaluationReport {
            format_version: 1,
            evaluator_id: "jev_lab.praxis_maze_dispatch_evaluator".into(),
            evaluator_revision: "0.1.0".into(),
            evaluator_execution: "standalone Rust CLI binary".into(),
            evaluator_sha256: sha256(evaluator_binary),
            artifact_sha256: "a".repeat(64),
            architecture_id: "jev_shared_recurrent_graph_v2".into(),
            architecture_revision: "2".into(),
            artifact_format_version: 2,
            role: "praxis".into(),
            observation_schema_id: "jev.praxis.maze_executor_dispatch/v1".into(),
            action_schema_id: "jev.praxis.maze_executor_dispatch.action/v1".into(),
            snapshot_sha256: "b".repeat(64),
            snapshot_split: "held_out_test".into(),
            snapshot_generator_id: "jev_lab.praxis_maze_dispatch_snapshot".into(),
            snapshot_generator_revision: "1".into(),
            cases: 18,
            teacher_matches: 18,
            feasible_dispatches: 18,
            resource_device: "cpu".into(),
            max_inference_calls: 18,
            inference_calls: 18,
            max_wall_millis: 30_000,
            elapsed_millis: 3,
            metric_name: "held_out_teacher_agreement".into(),
            metric_value: 1.0,
            feasibility_rate: 1.0,
            independent_evaluation: false,
            independence_limit: "Project-authored cases; separate execution does not establish independent authorship, external provenance, trusted execution, neural safety, or general competence.".into(),
            case_scores: (0..18)
                .map(|index| PraxisCaseScore {
                    case_id: format!("praxis-heldout-{index:03}"),
                    raw_action: 0,
                    selected_action: 0,
                    teacher_action: 0,
                    selected_action_feasible: true,
                })
                .collect(),
        }
    }

    #[test]
    fn fixed_praxis_report_contract_rejects_malformed_and_inconsistent_records() {
        let binary = b"evaluator";
        let report = valid_report(binary);
        validate_report(&report, &sha256(binary)).unwrap();

        let mut false_independence = report.clone();
        false_independence.independent_evaluation = true;
        assert!(validate_report(&false_independence, &sha256(binary)).is_err());

        let mut inconsistent_metric = report.clone();
        inconsistent_metric.metric_value = 0.5;
        assert!(validate_report(&inconsistent_metric, &sha256(binary)).is_err());

        let mut infeasible = report.clone();
        infeasible.case_scores[0].selected_action_feasible = false;
        assert!(validate_report(&infeasible, &sha256(binary)).is_err());

        let mut duplicate_case = report.clone();
        duplicate_case.case_scores[1].case_id = duplicate_case.case_scores[0].case_id.clone();
        assert!(validate_report(&duplicate_case, &sha256(binary)).is_err());

        assert!(validate_report(&report, &sha256(b"different binary")).is_err());
    }

    #[test]
    fn praxis_report_outputs_are_recomputed_from_the_exact_candidate() {
        let device = cpu_device();
        let model = PraxisModel::new(
            cogfabric_jev_model::praxis_task_schema::OBSERVATION_WIDTH,
            16,
            8,
            cogfabric_jev_model::praxis_task_schema::ACTION_COUNT,
            &device,
        )
        .unwrap();
        let checkpoint = checkpoint_bytes(&model).unwrap();
        let manifest = ArtifactManifest::for_praxis_maze_executor_dispatch(
            "praxis.evaluation-recompute-test",
            &model,
            1,
            &checkpoint,
        )
        .unwrap();
        let loaded = LoadedJevArtifact::load_bytes(
            &manifest.to_json_bytes().unwrap(),
            &checkpoint,
            CognitiveRole::Praxis,
            device,
        )
        .unwrap();

        let (snapshot_sha256, case_scores) = recompute_report_outputs(&loaded).unwrap();
        assert_eq!(
            snapshot_sha256,
            "28f2640c79be62f67d9eae4185f098824c58aecccdfc6867e74902974abf263e"
        );
        let mut report = valid_report(b"evaluator");
        report.snapshot_sha256 = snapshot_sha256;
        report.teacher_matches = case_scores
            .iter()
            .filter(|score| score.selected_action == score.teacher_action)
            .count() as u32;
        report.metric_value = f64::from(report.teacher_matches) / f64::from(report.cases);
        report.case_scores = case_scores;
        validate_report(&report, &sha256(b"evaluator")).unwrap();
        verify_report_outputs(&report, &loaded).unwrap();

        report.case_scores[0].raw_action = (report.case_scores[0].raw_action + 1) % 3;
        assert!(verify_report_outputs(&report, &loaded).is_err());
    }
}
