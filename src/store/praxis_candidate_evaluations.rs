//! Immutable provenance ledger for the fixed Praxis maze-dispatch evaluator.

use super::{now, sha256, Store};
use anyhow::{ensure, Result};
use rusqlite::{params, OptionalExtension, TransactionBehavior};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::path::Path;
use uuid::Uuid;

pub const MAX_REPORT_BYTES: usize = 2_000_000;
pub const MAX_EVALUATOR_BYTES: usize = 256 * 1024 * 1024;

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
    pub report_sha256: String,
    pub report_bytes: u64,
    pub created: f64,
}

#[derive(Clone, Deserialize)]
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

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct PraxisCaseScore {
    case_id: String,
    raw_action: u8,
    selected_action: u8,
    teacher_action: u8,
    selected_action_feasible: bool,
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
            "INSERT INTO praxis_model_candidate_evaluations(id,candidate_id,candidate_version,artifact_sha256,evaluator_id,evaluator_revision,evaluator_sha256,snapshot_sha256,snapshot_split,snapshot_generator_id,snapshot_generator_revision,cases,teacher_matches,feasible_dispatches,resource_device,max_inference_calls,inference_calls,max_wall_millis,elapsed_millis,metric_name,metric_value,feasibility_rate,independent_evaluation,report_sha256,report_bytes,created) VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18,?19,?20,?21,?22,0,?23,?24,?25)",
            params![
                id, candidate.id, candidate.version, candidate.artifact_sha256,
                report.evaluator_id, report.evaluator_revision, evaluator_sha256,
                report.snapshot_sha256, report.snapshot_split, report.snapshot_generator_id,
                report.snapshot_generator_revision, report.cases, report.teacher_matches,
                report.feasible_dispatches, report.resource_device, report.max_inference_calls,
                report.inference_calls, report.max_wall_millis, report.elapsed_millis,
                report.metric_name, report.metric_value, report.feasibility_rate,
                report_sha256, report_bytes, created,
            ],
        )?;
        tx.execute(
            "INSERT INTO praxis_model_candidate_evaluation_events(evaluation_id,kind,payload_json,created) VALUES(?1,'praxis_evaluation_recorded',?2,?3)",
            params![id, serde_json::to_string(&json!({"candidate_id":candidate.id,"candidate_version":candidate.version,"artifact_sha256":candidate.artifact_sha256,"report_sha256":report_sha256,"independent_evaluation":false}))?, created],
        )?;
        tx.commit()?;
        drop(connection);
        self.praxis_candidate_evaluation(&id)
    }

    pub fn praxis_candidate_evaluation(&self, id: &str) -> Result<PraxisCandidateEvaluation> {
        crate::security::authorize("human-cli", "model.select")?;
        let db = self.lock()?;
        let row = db.query_row(
            "SELECT id,candidate_id,candidate_version,artifact_sha256,evaluator_id,evaluator_revision,evaluator_sha256,snapshot_sha256,snapshot_split,snapshot_generator_id,snapshot_generator_revision,cases,teacher_matches,feasible_dispatches,resource_device,max_inference_calls,inference_calls,max_wall_millis,elapsed_millis,metric_name,metric_value,feasibility_rate,independent_evaluation,report_sha256,length(report_bytes),created FROM praxis_model_candidate_evaluations WHERE id=?1",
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
}
