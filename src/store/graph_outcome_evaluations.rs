//! Immutable provenance ledger for composite external graph-path evaluations.

use super::{native_candidates::NativeEvaluationExecutionReceipt, now, sha256, Store};
use anyhow::{ensure, Context, Result};
use cogfabric_jev_model::{
    decode_jev_artifact_bundle,
    graph_path_schema::{
        GraphPathTask, GRAPH_PATH_CANDIDATE_WIDTH, GRAPH_PATH_CRITIC_CANDIDATE_WIDTH,
        GRAPH_PATH_CRITIC_SCHEMA_ID, GRAPH_PATH_HIDDEN_WIDTH, GRAPH_PATH_MESSAGE_WIDTH,
        GRAPH_PATH_OBSERVATION_WIDTH, GRAPH_PATH_OUTPUT_WIDTH, GRAPH_PATH_SCHEMA_ID,
    },
    modular_noesis::{
        decode_artifact_bundle, LoadedModularNoesis, ModularNoesisManifest,
        ModularNoesisPairContract, NoesisMechanism, MODULAR_NOESIS_ARCHITECTURE_ID,
        MODULAR_NOESIS_ARTIFACT_VERSION,
    },
    praxis_graph_dispatch_schema::{ACTION_SCHEMA_ID, OBSERVATION_SCHEMA_ID},
    CognitiveRole, LoadedJevArtifact,
};
use rusqlite::{params, OptionalExtension};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use uuid::Uuid;

pub const MAX_REPORT_BYTES: usize = 8 * 1024 * 1024;
pub const MAX_SNAPSHOT_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_SOURCE_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_PAIR_CONTRACT_BYTES: usize = 4096;
/// Bound the caller-supplied evaluator binary; debug builds include large
/// embedded Burn artifacts and can exceed 256 MiB.
pub const MAX_EVALUATOR_BYTES: usize = 384 * 1024 * 1024;
pub const MAX_RETAINED_MODEL_BUNDLE_BYTES: usize = 4 * 1024 * 1024;
const MAX_CASES: usize = 2_000;
pub const MAX_BUNDLE_BYTES: usize = MAX_RETAINED_MODEL_BUNDLE_BYTES;
const TASK_CALL_LIMIT: u8 = 32;
const TASK_CYCLE_LIMIT: u8 = 64;

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct GraphOutcomeEvaluation {
    pub id: String,
    pub evaluator_id: String,
    pub evaluator_revision: String,
    pub evaluator_execution: String,
    pub evaluator_sha256: String,
    pub snapshot_sha256: String,
    pub map_sha256: String,
    pub scenario_sha256: String,
    pub standalone_solver_artifact_sha256: String,
    pub pair_solver_artifact_sha256: String,
    pub critic_artifact_sha256: String,
    pub pair_contract_sha256: String,
    pub praxis_artifact_sha256: String,
    pub cases: u32,
    pub solver_only_successes: u32,
    pub solver_critic_successes: u32,
    pub praxis_dispatch_successes: u32,
    pub independent_evaluation: bool,
    pub report_sha256: String,
    #[serde(skip_serializing)]
    pub report_bytes: Vec<u8>,
    #[serde(skip_serializing)]
    pub snapshot_bytes: Vec<u8>,
    #[serde(skip_serializing)]
    pub map_bytes: Vec<u8>,
    #[serde(skip_serializing)]
    pub scenario_bytes: Vec<u8>,
    #[serde(skip_serializing)]
    pub pair_contract_bytes: Vec<u8>,
    #[serde(skip_serializing)]
    pub standalone_solver_bundle: Vec<u8>,
    #[serde(skip_serializing)]
    pub pair_solver_bundle: Vec<u8>,
    #[serde(skip_serializing)]
    pub critic_bundle: Vec<u8>,
    #[serde(skip_serializing)]
    pub praxis_bundle: Vec<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution_receipt: Option<NativeEvaluationExecutionReceipt>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution_receipt_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_pins: Option<GraphOutcomeCandidatePins>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_pins_sha256: Option<String>,
    pub created: f64,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct GraphOutcomeCandidatePin {
    pub candidate_id: String,
    pub candidate_version: u32,
    pub role: String,
    pub capability: String,
    pub artifact_sha256: String,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct GraphOutcomeCandidatePins {
    pub standalone_solver: Option<GraphOutcomeCandidatePin>,
    pub pair_solver: Option<GraphOutcomeCandidatePin>,
    pub critic: Option<GraphOutcomeCandidatePin>,
    pub praxis: Option<GraphOutcomeCandidatePin>,
}

impl GraphOutcomeCandidatePins {
    fn count(&self) -> u8 {
        [
            &self.standalone_solver,
            &self.pair_solver,
            &self.critic,
            &self.praxis,
        ]
        .into_iter()
        .filter(|pin| pin.is_some())
        .count() as u8
    }
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct GraphOutcomeEvaluationSummary {
    pub id: String,
    pub evaluator_sha256: String,
    pub snapshot_sha256: String,
    pub standalone_solver_artifact_sha256: String,
    pub pair_solver_artifact_sha256: String,
    pub critic_artifact_sha256: String,
    pub praxis_artifact_sha256: String,
    pub cases: u32,
    pub solver_only_successes: u32,
    pub solver_critic_successes: u32,
    pub praxis_dispatch_successes: u32,
    pub independent_evaluation: bool,
    pub report_sha256: String,
    pub supervised_execution: bool,
    pub candidate_pins: Option<GraphOutcomeCandidatePins>,
    pub created: f64,
}

pub struct GraphOutcomeEvaluationRecord<'a> {
    pub report_bytes: &'a [u8],
    pub snapshot_bytes: &'a [u8],
    pub map_bytes: &'a [u8],
    pub scenario_bytes: &'a [u8],
    pub standalone_solver_bundle: &'a [u8],
    pub pair_solver_bundle: &'a [u8],
    pub critic_bundle: &'a [u8],
    pub pair_contract_bytes: &'a [u8],
    pub praxis_bundle: &'a [u8],
    pub evaluator_binary_bytes: &'a [u8],
    pub execution_receipt: Option<&'a NativeEvaluationExecutionReceipt>,
}

type ExistingEvaluation = (
    String,
    Vec<u8>,
    Option<String>,
    Option<String>,
    Option<String>,
    Option<String>,
);

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct EvaluationReport {
    format_version: u16,
    evaluator_id: String,
    evaluator_revision: String,
    evaluator_sha256: String,
    evaluator_execution: String,
    snapshot_sha256: String,
    map_sha256: String,
    scenario_sha256: String,
    standalone_solver_artifact_sha256: String,
    pair_solver_artifact_sha256: String,
    critic_artifact_sha256: String,
    pair_contract_sha256: String,
    praxis_artifact_sha256: String,
    cases: usize,
    task_call_limit: u8,
    task_cycle_limit: u8,
    solver_only_successes: usize,
    solver_critic_successes: usize,
    praxis_dispatch_successes: usize,
    independent_evaluation: bool,
    independence_limit: String,
    elapsed_millis: u128,
    case_scores: Vec<CaseScore>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct CaseScore {
    case_id: String,
    solver_only: ModeScore,
    solver_critic: ModeScore,
    praxis_dispatch: ModeScore,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ModeScore {
    route: String,
    path: Vec<usize>,
    reached_goal: bool,
    legal_path: bool,
    shortest_path: bool,
    calls: u8,
    cycles: u8,
    critic_requested_revision: Option<bool>,
    praxis_proposal: Option<String>,
    praxis_selected: Option<String>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct GraphOutcomeSnapshot {
    format_version: u16,
    generator_id: String,
    generator_revision: String,
    split: String,
    provenance: SnapshotProvenance,
    cases: Vec<SnapshotCase>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct SnapshotProvenance {
    map_filename: String,
    scenario_filename: String,
    map_url: String,
    scenario_url: String,
    map_sha256: String,
    scenario_sha256: String,
    license: String,
    attribution: String,
    citation: String,
    transformation: String,
    labels: String,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct SnapshotCase {
    case_id: String,
    scenario_line: u32,
    task: GraphPathTask,
}

impl Store {
    /// Record immutable composite evaluation provenance. The exact report,
    /// snapshot, source bytes, contract, and artifact bundles are retained;
    /// the evaluator binary is checked against the report but not stored.
    pub fn record_graph_outcome_evaluation(
        &self,
        record: GraphOutcomeEvaluationRecord<'_>,
    ) -> Result<GraphOutcomeEvaluation> {
        crate::security::authorize("human-cli", "model.register")?;
        validate_record(&record)?;
        let report: EvaluationReport = serde_json::from_value(crate::strict_json::value(
            record.report_bytes,
            MAX_REPORT_BYTES,
        )?)?;
        let report_sha256 = sha256(record.report_bytes);
        let execution_receipt_json = record
            .execution_receipt
            .map(serde_json::to_string)
            .transpose()?;
        let execution_receipt_sha256 = record
            .execution_receipt
            .map(|receipt| serde_json::to_vec(receipt).map(|bytes| sha256(&bytes)))
            .transpose()?;
        let created = now();
        let id = Uuid::new_v4().to_string();
        let mut connection = self.lock()?;
        let tx = connection.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let candidate_pins = resolve_candidate_pins(&tx, &report)?;
        let candidate_pins_json = candidate_pins
            .as_ref()
            .map(serde_json::to_string)
            .transpose()?;
        let candidate_pins_sha256 = candidate_pins
            .as_ref()
            .map(|pins| serde_json::to_vec(pins).map(|bytes| sha256(&bytes)))
            .transpose()?;
        let existing: Option<ExistingEvaluation> = tx
            .query_row(
                "SELECT id,report_bytes,execution_receipt_json,execution_receipt_sha256,candidate_pins_json,candidate_pins_sha256 FROM noesis_graph_outcome_evaluations WHERE report_sha256=?1",
                [&report_sha256],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?, row.get(4)?, row.get(5)?)),
            )
            .optional()?;
        if let Some((
            existing_id,
            existing_bytes,
            existing_receipt,
            existing_receipt_sha256,
            existing_candidate_pins,
            existing_candidate_pins_sha256,
        )) = existing
        {
            ensure!(
                existing_bytes.as_slice() == record.report_bytes,
                "Stored graph outcome report bytes do not match the retry"
            );
            ensure!(
                existing_receipt == execution_receipt_json
                    && existing_receipt_sha256 == execution_receipt_sha256,
                "Stored graph outcome report already has different execution provenance"
            );
            ensure!(
                existing_candidate_pins == candidate_pins_json
                    && existing_candidate_pins_sha256 == candidate_pins_sha256,
                "Stored graph outcome report already has different candidate registry links"
            );
            tx.commit()?;
            drop(connection);
            return self.graph_outcome_evaluation(&existing_id);
        }
        tx.execute(
                "INSERT INTO noesis_graph_outcome_evaluations(id,evaluator_id,evaluator_revision,evaluator_execution,evaluator_sha256,snapshot_sha256,map_sha256,scenario_sha256,standalone_solver_artifact_sha256,pair_solver_artifact_sha256,critic_artifact_sha256,pair_contract_sha256,praxis_artifact_sha256,cases,solver_only_successes,solver_critic_successes,praxis_dispatch_successes,task_call_limit,task_cycle_limit,independent_evaluation,report_sha256,report_bytes,snapshot_bytes,map_bytes,scenario_bytes,pair_contract_bytes,standalone_solver_bundle,pair_solver_bundle,critic_bundle,praxis_bundle,created,execution_receipt_json,execution_receipt_sha256,candidate_pins_json,candidate_pins_sha256) VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18,?19,0,?20,?21,?22,?23,?24,?25,?26,?27,?28,?29,?30,?31,?32,?33,?34)",
            params![
                id,
                report.evaluator_id,
                report.evaluator_revision,
                report.evaluator_execution,
                report.evaluator_sha256,
                report.snapshot_sha256,
                report.map_sha256,
                report.scenario_sha256,
                report.standalone_solver_artifact_sha256,
                report.pair_solver_artifact_sha256,
                report.critic_artifact_sha256,
                report.pair_contract_sha256,
                report.praxis_artifact_sha256,
                report.cases,
                report.solver_only_successes,
                report.solver_critic_successes,
                report.praxis_dispatch_successes,
                report.task_call_limit,
                report.task_cycle_limit,
                report_sha256,
                record.report_bytes,
                record.snapshot_bytes,
                record.map_bytes,
                record.scenario_bytes,
                record.pair_contract_bytes,
                record.standalone_solver_bundle,
                record.pair_solver_bundle,
                record.critic_bundle,
                record.praxis_bundle,
                created,
                execution_receipt_json,
                execution_receipt_sha256,
                candidate_pins_json,
                candidate_pins_sha256,
            ],
        )?;
        tx.execute(
            "INSERT INTO noesis_graph_outcome_evaluation_events(evaluation_id,kind,payload_json,created) VALUES(?1,'graph_outcome_evaluation_recorded',?2,?3)",
            params![
                id,
                serde_json::to_string(&json!({
                    "report_sha256": report_sha256,
                    "snapshot_sha256": report.snapshot_sha256,
                    "independent_evaluation": false,
                    "promotion_authority": false,
                    "supervised_execution": record.execution_receipt.is_some(),
                    "execution_receipt_sha256": execution_receipt_sha256.as_deref(),
                    "linked_candidate_count": candidate_pins.as_ref().map_or(0, |pins| pins.count()),
                }))?,
                created,
            ],
        )?;
        tx.commit()?;
        drop(connection);
        self.graph_outcome_evaluation(&id)
    }

    pub fn graph_outcome_evaluation(&self, id: &str) -> Result<GraphOutcomeEvaluation> {
        let connection = self.lock()?;
        let evaluation = connection
            .query_row(
                "SELECT id,evaluator_id,evaluator_revision,evaluator_execution,evaluator_sha256,snapshot_sha256,map_sha256,scenario_sha256,standalone_solver_artifact_sha256,pair_solver_artifact_sha256,critic_artifact_sha256,pair_contract_sha256,praxis_artifact_sha256,cases,solver_only_successes,solver_critic_successes,praxis_dispatch_successes,independent_evaluation,report_sha256,report_bytes,snapshot_bytes,map_bytes,scenario_bytes,pair_contract_bytes,standalone_solver_bundle,pair_solver_bundle,critic_bundle,praxis_bundle,execution_receipt_json,execution_receipt_sha256,candidate_pins_json,candidate_pins_sha256,created FROM noesis_graph_outcome_evaluations WHERE id=?1",
                [id],
                |row| {
                    let receipt_json: Option<String> = row.get(28)?;
                    let receipt = receipt_json
                        .as_deref()
                        .map(serde_json::from_str)
                        .transpose()
                        .map_err(|error| rusqlite::Error::FromSqlConversionFailure(
                            28,
                            rusqlite::types::Type::Text,
                            Box::new(error),
                        ))?;
                    let candidate_pins_json: Option<String> = row.get(30)?;
                    let candidate_pins = candidate_pins_json
                        .as_deref()
                        .map(|value| parse_candidate_pins(value.as_bytes()))
                        .transpose()
                        .map_err(|error| sql_text_conversion_error(30, error))?;
                    Ok(GraphOutcomeEvaluation {
                        id: row.get(0)?,
                        evaluator_id: row.get(1)?,
                        evaluator_revision: row.get(2)?,
                        evaluator_execution: row.get(3)?,
                        evaluator_sha256: row.get(4)?,
                        snapshot_sha256: row.get(5)?,
                        map_sha256: row.get(6)?,
                        scenario_sha256: row.get(7)?,
                        standalone_solver_artifact_sha256: row.get(8)?,
                        pair_solver_artifact_sha256: row.get(9)?,
                        critic_artifact_sha256: row.get(10)?,
                        pair_contract_sha256: row.get(11)?,
                        praxis_artifact_sha256: row.get(12)?,
                        cases: row.get(13)?,
                        solver_only_successes: row.get(14)?,
                        solver_critic_successes: row.get(15)?,
                        praxis_dispatch_successes: row.get(16)?,
                        independent_evaluation: row.get(17)?,
                        report_sha256: row.get(18)?,
                        report_bytes: row.get(19)?,
                        snapshot_bytes: row.get(20)?,
                        map_bytes: row.get(21)?,
                        scenario_bytes: row.get(22)?,
                        pair_contract_bytes: row.get(23)?,
                        standalone_solver_bundle: row.get(24)?,
                        pair_solver_bundle: row.get(25)?,
                        critic_bundle: row.get(26)?,
                        praxis_bundle: row.get(27)?,
                        execution_receipt: receipt,
                        execution_receipt_sha256: row.get(29)?,
                        candidate_pins,
                        candidate_pins_sha256: row.get(31)?,
                        created: row.get(32)?,
                    })
                },
            )
            .context("Unknown graph outcome evaluation")?;
        validate_stored_evaluation(&evaluation)?;
        validate_candidate_pin_registry(&connection, &evaluation)?;
        Ok(evaluation)
    }

    pub fn graph_outcome_evaluations(
        &self,
        limit: usize,
    ) -> Result<Vec<GraphOutcomeEvaluationSummary>> {
        ensure!(
            limit > 0 && limit <= 256,
            "Graph outcome list limit is out of bounds"
        );
        let connection = self.lock()?;
        let mut statement = connection.prepare(
            "SELECT id,evaluator_sha256,snapshot_sha256,standalone_solver_artifact_sha256,pair_solver_artifact_sha256,critic_artifact_sha256,praxis_artifact_sha256,cases,solver_only_successes,solver_critic_successes,praxis_dispatch_successes,independent_evaluation,report_sha256,execution_receipt_json IS NOT NULL,candidate_pins_json,candidate_pins_sha256,created FROM noesis_graph_outcome_evaluations ORDER BY created DESC,id LIMIT ?1",
        )?;
        let summaries = statement
            .query_map([limit], |row| {
                let candidate_pins_json: Option<String> = row.get(14)?;
                let candidate_pins_sha256: Option<String> = row.get(15)?;
                let candidate_pins = candidate_pins_json
                    .as_deref()
                    .map(|value| parse_candidate_pins(value.as_bytes()))
                    .transpose()
                    .map_err(|error| sql_text_conversion_error(14, error))?;
                if candidate_pins.is_some() != candidate_pins_sha256.is_some() {
                    return Err(rusqlite::Error::InvalidQuery);
                }
                if let Some(pins) = &candidate_pins {
                    if sha256(&serde_json::to_vec(pins).map_err(|error| {
                        rusqlite::Error::FromSqlConversionFailure(
                            14,
                            rusqlite::types::Type::Text,
                            Box::new(error),
                        )
                    })?) != candidate_pins_sha256.as_deref().unwrap_or_default()
                    {
                        return Err(rusqlite::Error::InvalidQuery);
                    }
                    validate_candidate_pin_values(
                        pins,
                        &row.get::<_, String>(3)?,
                        &row.get::<_, String>(4)?,
                        &row.get::<_, String>(5)?,
                        &row.get::<_, String>(6)?,
                    )
                    .map_err(|error| sql_text_conversion_error(14, error))?;
                }
                Ok(GraphOutcomeEvaluationSummary {
                    id: row.get(0)?,
                    evaluator_sha256: row.get(1)?,
                    snapshot_sha256: row.get(2)?,
                    standalone_solver_artifact_sha256: row.get(3)?,
                    pair_solver_artifact_sha256: row.get(4)?,
                    critic_artifact_sha256: row.get(5)?,
                    praxis_artifact_sha256: row.get(6)?,
                    cases: row.get(7)?,
                    solver_only_successes: row.get(8)?,
                    solver_critic_successes: row.get(9)?,
                    praxis_dispatch_successes: row.get(10)?,
                    independent_evaluation: row.get(11)?,
                    report_sha256: row.get(12)?,
                    supervised_execution: row.get(13)?,
                    candidate_pins,
                    created: row.get(16)?,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        drop(statement);
        for summary in &summaries {
            if let Some(pins) = &summary.candidate_pins {
                validate_candidate_pin_registry_rows(&connection, pins)?;
            }
        }
        Ok(summaries)
    }
}

fn validate_record(record: &GraphOutcomeEvaluationRecord<'_>) -> Result<()> {
    ensure!(
        !record.report_bytes.is_empty()
            && record.report_bytes.len() <= MAX_REPORT_BYTES
            && (2..=MAX_SNAPSHOT_BYTES).contains(&record.snapshot_bytes.len())
            && (1..=MAX_SOURCE_BYTES).contains(&record.map_bytes.len())
            && (1..=MAX_SOURCE_BYTES).contains(&record.scenario_bytes.len())
            && (2..=MAX_PAIR_CONTRACT_BYTES).contains(&record.pair_contract_bytes.len())
            && (1..=MAX_EVALUATOR_BYTES).contains(&record.evaluator_binary_bytes.len()),
        "Graph outcome evaluation evidence exceeds its byte bounds"
    );
    for bundle in [
        record.standalone_solver_bundle,
        record.pair_solver_bundle,
        record.critic_bundle,
        record.praxis_bundle,
    ] {
        ensure!(
            !bundle.is_empty() && bundle.len() <= MAX_RETAINED_MODEL_BUNDLE_BYTES,
            "Graph outcome model bundle exceeds its byte bound"
        );
    }

    let report: EvaluationReport = serde_json::from_value(crate::strict_json::value(
        record.report_bytes,
        MAX_REPORT_BYTES,
    )?)?;
    validate_report(&report, record)?;
    validate_snapshot(&report, record)?;
    validate_artifacts(&report, record)?;
    if let Some(receipt) = record.execution_receipt {
        validate_execution_receipt(&report, record.report_bytes, record.snapshot_bytes, receipt)?;
    }
    Ok(())
}

#[derive(Serialize)]
struct CompositeArtifactPins<'a> {
    standalone_solver_artifact_sha256: &'a str,
    pair_solver_artifact_sha256: &'a str,
    critic_artifact_sha256: &'a str,
    pair_contract_sha256: &'a str,
    praxis_artifact_sha256: &'a str,
}

/// Hash the canonical ordered artifact-pin record used by a supervised receipt.
pub fn composite_artifact_sha256(report_bytes: &[u8]) -> Result<String> {
    let report: EvaluationReport =
        serde_json::from_value(crate::strict_json::value(report_bytes, MAX_REPORT_BYTES)?)?;
    let pins = CompositeArtifactPins {
        standalone_solver_artifact_sha256: &report.standalone_solver_artifact_sha256,
        pair_solver_artifact_sha256: &report.pair_solver_artifact_sha256,
        critic_artifact_sha256: &report.critic_artifact_sha256,
        pair_contract_sha256: &report.pair_contract_sha256,
        praxis_artifact_sha256: &report.praxis_artifact_sha256,
    };
    Ok(sha256(&serde_json::to_vec(&pins)?))
}

fn validate_execution_receipt(
    report: &EvaluationReport,
    report_bytes: &[u8],
    snapshot_bytes: &[u8],
    receipt: &NativeEvaluationExecutionReceipt,
) -> Result<()> {
    ensure!(
        receipt.format_version == 1
            && receipt.supervisor_id == "cogfabric.native_candidate_cli.graph_outcome_evaluator.v1"
            && receipt.evaluator_sha256 == report.evaluator_sha256
            && receipt.artifact_sha256 == composite_artifact_sha256(report_bytes)?
            && receipt.snapshot_sha256 == sha256(snapshot_bytes)
            && receipt.report_sha256 == sha256(report_bytes)
            && receipt.process_exit_codes == [0]
            && !receipt.timed_out
            && receipt.max_process_wall_millis == 30_000
            && receipt.max_cpu_seconds == 30
            && receipt.max_address_space_bytes == 1024 * 1024 * 1024
            && receipt.max_output_bytes_per_stream == 64 * 1024
            && receipt.max_snapshot_bytes == MAX_SNAPSHOT_BYTES as u32
            && receipt.max_report_bytes == MAX_REPORT_BYTES as u32
            && receipt.observed_wall_millis <= receipt.max_process_wall_millis
            && receipt.stdout_bytes <= receipt.max_output_bytes_per_stream
            && receipt.stderr_bytes <= receipt.max_output_bytes_per_stream,
        "Graph outcome evaluator execution receipt does not match the fixed supervisor contract"
    );
    Ok(())
}

fn validate_report(
    report: &EvaluationReport,
    record: &GraphOutcomeEvaluationRecord<'_>,
) -> Result<()> {
    ensure!(
        report.format_version == 1
            && report.evaluator_id == "jev_lab.noesis_graph_outcome_evaluator"
            && report.evaluator_revision == "0.1.6"
            && report.evaluator_execution == "standalone_rust_binary"
            && report.evaluator_sha256 == sha256(record.evaluator_binary_bytes)
            && report.snapshot_sha256 == sha256(record.snapshot_bytes)
            && report.map_sha256 == sha256(record.map_bytes)
            && report.scenario_sha256 == sha256(record.scenario_bytes)
            && report.pair_contract_sha256
                == ModularNoesisPairContract::from_json_bytes(record.pair_contract_bytes)?
                    .contract_sha256()?
            && report.task_call_limit == TASK_CALL_LIMIT
            && report.task_cycle_limit == TASK_CYCLE_LIMIT
            && !report.independent_evaluation
            && report.independence_limit.len() <= 2048
            && report.independence_limit.contains("project-authored")
            && report
                .independence_limit
                .contains("no candidate promotion authority")
            && report.elapsed_millis <= 300_000
            && (1..=MAX_CASES).contains(&report.cases)
            && report.case_scores.len() == report.cases,
        "Graph outcome report does not match the fixed provenance contract"
    );
    let mut ids = BTreeSet::new();
    let mut totals = [0usize; 3];
    for case in &report.case_scores {
        ensure!(
            !case.case_id.is_empty() && case.case_id.len() <= 96 && ids.insert(&case.case_id),
            "Graph outcome report contains an invalid or duplicate case ID"
        );
        validate_mode(
            &case.solver_only,
            "solver_only",
            None,
            None,
            TASK_CALL_LIMIT,
            TASK_CYCLE_LIMIT,
        )?;
        validate_mode(
            &case.solver_critic,
            "solver_critic",
            Some("revision"),
            None,
            TASK_CALL_LIMIT,
            TASK_CYCLE_LIMIT,
        )?;
        validate_mode(
            &case.praxis_dispatch,
            "praxis_dispatch",
            None,
            Some("selected"),
            TASK_CALL_LIMIT,
            TASK_CYCLE_LIMIT,
        )?;
        totals[0] += usize::from(case.solver_only.shortest_path);
        totals[1] += usize::from(case.solver_critic.shortest_path);
        totals[2] += usize::from(case.praxis_dispatch.shortest_path);
    }
    ensure!(
        totals
            == [
                report.solver_only_successes,
                report.solver_critic_successes,
                report.praxis_dispatch_successes,
            ],
        "Graph outcome aggregate scores do not match the cases"
    );
    Ok(())
}

fn resolve_candidate_pin(
    db: &rusqlite::Connection,
    role: &str,
    capability: &str,
    artifact_sha256: &str,
) -> Result<Option<GraphOutcomeCandidatePin>> {
    let mut statement = db.prepare(
        "SELECT id,version FROM native_model_candidates WHERE role=?1 AND capability=?2 AND artifact_sha256=?3 ORDER BY id LIMIT 2",
    )?;
    let candidates = statement
        .query_map(params![role, capability, artifact_sha256], |row| {
            Ok(GraphOutcomeCandidatePin {
                candidate_id: row.get(0)?,
                candidate_version: row.get(1)?,
                role: role.to_owned(),
                capability: capability.to_owned(),
                artifact_sha256: artifact_sha256.to_owned(),
            })
        })?
        .collect::<std::result::Result<Vec<_>, _>>()?;
    if candidates.len() == 1 {
        Ok(candidates.into_iter().next())
    } else {
        Ok(None)
    }
}

fn resolve_candidate_pins(
    db: &rusqlite::Connection,
    report: &EvaluationReport,
) -> Result<Option<GraphOutcomeCandidatePins>> {
    let pins = GraphOutcomeCandidatePins {
        standalone_solver: resolve_candidate_pin(
            db,
            "solver",
            "path.solve",
            &report.standalone_solver_artifact_sha256,
        )?,
        pair_solver: resolve_candidate_pin(
            db,
            "solver",
            "path.solve",
            &report.pair_solver_artifact_sha256,
        )?,
        critic: resolve_candidate_pin(db, "critic", "path.critic", &report.critic_artifact_sha256)?,
        praxis: resolve_candidate_pin(
            db,
            "praxis",
            "path.executor.dispatch.v1",
            &report.praxis_artifact_sha256,
        )?,
    };
    Ok((pins.count() > 0).then_some(pins))
}

fn validate_candidate_pin_values(
    pins: &GraphOutcomeCandidatePins,
    standalone_solver_sha256: &str,
    pair_solver_sha256: &str,
    critic_sha256: &str,
    praxis_sha256: &str,
) -> Result<()> {
    for (pin, expected_role, expected_capability, expected_sha256) in [
        (
            pins.standalone_solver.as_ref(),
            "solver",
            "path.solve",
            standalone_solver_sha256,
        ),
        (
            pins.pair_solver.as_ref(),
            "solver",
            "path.solve",
            pair_solver_sha256,
        ),
        (pins.critic.as_ref(), "critic", "path.critic", critic_sha256),
        (
            pins.praxis.as_ref(),
            "praxis",
            "path.executor.dispatch.v1",
            praxis_sha256,
        ),
    ] {
        if let Some(pin) = pin {
            ensure!(
                Uuid::parse_str(&pin.candidate_id).is_ok()
                    && pin.candidate_version > 0
                    && pin.role == expected_role
                    && pin.capability == expected_capability
                    && pin.artifact_sha256 == expected_sha256,
                "Graph outcome candidate registry link does not match the evaluated artifact"
            );
        }
    }
    ensure!(
        pins.count() > 0,
        "Graph outcome candidate registry links are empty"
    );
    Ok(())
}

fn validate_candidate_pin_registry(
    db: &rusqlite::Connection,
    evaluation: &GraphOutcomeEvaluation,
) -> Result<()> {
    ensure!(
        evaluation.candidate_pins.is_some() == evaluation.candidate_pins_sha256.is_some(),
        "Stored graph outcome candidate registry pin hash is incomplete"
    );
    if let Some(pins) = &evaluation.candidate_pins {
        let report: EvaluationReport = serde_json::from_value(crate::strict_json::value(
            &evaluation.report_bytes,
            MAX_REPORT_BYTES,
        )?)?;
        validate_candidate_pin_values(
            pins,
            &report.standalone_solver_artifact_sha256,
            &report.pair_solver_artifact_sha256,
            &report.critic_artifact_sha256,
            &report.praxis_artifact_sha256,
        )?;
        let pins_sha256 = sha256(&serde_json::to_vec(pins)?);
        ensure!(
            evaluation.candidate_pins_sha256.as_deref() == Some(pins_sha256.as_str()),
            "Stored graph outcome candidate registry pin checksum mismatch"
        );
        validate_candidate_pin_registry_rows(db, pins)?;
    }
    Ok(())
}

fn validate_candidate_pin_registry_rows(
    db: &rusqlite::Connection,
    pins: &GraphOutcomeCandidatePins,
) -> Result<()> {
    for pin in [
        pins.standalone_solver.as_ref(),
        pins.pair_solver.as_ref(),
        pins.critic.as_ref(),
        pins.praxis.as_ref(),
    ]
    .into_iter()
    .flatten()
    {
        let exists: bool = db.query_row(
            "SELECT EXISTS(SELECT 1 FROM native_model_candidates WHERE id=?1 AND version=?2 AND role=?3 AND capability=?4 AND artifact_sha256=?5)",
            params![pin.candidate_id,pin.candidate_version,pin.role,pin.capability,pin.artifact_sha256],
            |row| row.get(0),
        )?;
        ensure!(
            exists,
            "Linked graph outcome candidate no longer matches the immutable registry"
        );
    }
    Ok(())
}

fn parse_candidate_pins(json_bytes: &[u8]) -> Result<GraphOutcomeCandidatePins> {
    let value = crate::strict_json::value(json_bytes, 8192)?;
    Ok(serde_json::from_value(value)?)
}

fn sql_text_conversion_error(index: usize, error: anyhow::Error) -> rusqlite::Error {
    rusqlite::Error::FromSqlConversionFailure(
        index,
        rusqlite::types::Type::Text,
        Box::new(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            error.to_string(),
        )),
    )
}

fn validate_mode(
    score: &ModeScore,
    route: &str,
    critic_mode: Option<&str>,
    praxis_mode: Option<&str>,
    call_limit: u8,
    cycle_limit: u8,
) -> Result<()> {
    ensure!(
        score.route == route
            && !score.path.is_empty()
            && score.path.len() <= 64
            && (1..=call_limit).contains(&score.calls)
            && (1..=cycle_limit).contains(&score.cycles)
            && match critic_mode {
                Some(_) => score.critic_requested_revision.is_some(),
                None => score.critic_requested_revision.is_none(),
            }
            && match praxis_mode {
                Some(_) =>
                    score
                        .praxis_proposal
                        .as_ref()
                        .is_some_and(|s| !s.is_empty())
                        && score
                            .praxis_selected
                            .as_ref()
                            .is_some_and(|s| !s.is_empty()),
                None => score.praxis_proposal.is_none() && score.praxis_selected.is_none(),
            },
        "Graph outcome route score is outside the fixed resource/schema contract"
    );
    Ok(())
}

fn validate_snapshot(
    report: &EvaluationReport,
    record: &GraphOutcomeEvaluationRecord<'_>,
) -> Result<()> {
    let snapshot: GraphOutcomeSnapshot = serde_json::from_slice(record.snapshot_bytes)?;
    ensure!(
        snapshot.format_version == 1
            && snapshot.generator_id == "jev_lab.noesis_graph_outcome_snapshot"
            && snapshot.generator_revision == "1"
            && snapshot.split == "external_map_scenarios"
            && snapshot.cases.len() == report.cases
            && snapshot.provenance.map_sha256 == sha256(record.map_bytes)
            && snapshot.provenance.scenario_sha256 == sha256(record.scenario_bytes)
            && snapshot.provenance.map_sha256 == report.map_sha256
            && snapshot.provenance.scenario_sha256 == report.scenario_sha256
            && snapshot
                .provenance
                .labels
                .contains("No executor availability")
            && snapshot
                .provenance
                .map_url
                .starts_with("https://www.movingai.com/benchmarks/room/")
            && snapshot
                .provenance
                .scenario_url
                .starts_with("https://www.movingai.com/benchmarks/room/")
            && snapshot.provenance.license == "ODbL-1.0 (Moving AI benchmark page attribution)"
            && !snapshot.provenance.attribution.is_empty()
            && !snapshot.provenance.citation.is_empty()
            && snapshot.provenance.transformation.len() <= 4096
            && snapshot.provenance.map_filename.ends_with(".map")
            && snapshot.provenance.scenario_filename.ends_with(".scen"),
        "Graph outcome snapshot or external source bytes do not match the report"
    );
    let mut ids = BTreeMap::new();
    for case in &snapshot.cases {
        case.task.validate()?;
        ensure!(
            case.scenario_line > 0,
            "Snapshot scenario line must be positive"
        );
        ensure!(
            ids.insert(case.case_id.as_str(), &case.task).is_none(),
            "Snapshot has duplicate case IDs"
        );
    }
    for score in &report.case_scores {
        let task = ids
            .get(score.case_id.as_str())
            .context("Report case is absent from snapshot")?;
        validate_route_score(task, &score.solver_only)?;
        validate_route_score(task, &score.solver_critic)?;
        validate_route_score(task, &score.praxis_dispatch)?;
    }
    Ok(())
}

fn validate_route_score(task: &GraphPathTask, score: &ModeScore) -> Result<()> {
    let distance = shortest_distance(task);
    let legal = score.path.first() == Some(&task.start)
        && score.path.iter().all(|node| *node < task.node_ids.len())
        && score
            .path
            .windows(2)
            .all(|pair| task.edges.contains(&[pair[0], pair[1]]))
        && score.path.iter().collect::<BTreeSet<_>>().len() == score.path.len();
    let reached = score.path.last() == Some(&task.goal);
    let shortest = legal && reached && score.path.len().saturating_sub(1) == distance;
    ensure!(
        score.legal_path == legal
            && score.reached_goal == reached
            && score.shortest_path == shortest,
        "Graph outcome route flags do not match the frozen task graph"
    );
    Ok(())
}

fn shortest_distance(task: &GraphPathTask) -> usize {
    let mut distances = vec![usize::MAX; task.node_ids.len()];
    let mut queue = VecDeque::from([task.start]);
    distances[task.start] = 0;
    while let Some(node) = queue.pop_front() {
        if node == task.goal {
            return distances[node];
        }
        for [from, to] in &task.edges {
            if *from == node && distances[*to] == usize::MAX {
                distances[*to] = distances[node] + 1;
                queue.push_back(*to);
            }
        }
    }
    usize::MAX
}

fn validate_artifacts(
    report: &EvaluationReport,
    record: &GraphOutcomeEvaluationRecord<'_>,
) -> Result<()> {
    ensure!(
        report.standalone_solver_artifact_sha256 == sha256(record.standalone_solver_bundle)
            && report.pair_solver_artifact_sha256 == sha256(record.pair_solver_bundle)
            && report.critic_artifact_sha256 == sha256(record.critic_bundle)
            && report.praxis_artifact_sha256 == sha256(record.praxis_bundle),
        "Graph outcome artifact bytes do not match their report hashes"
    );
    let (standalone_manifest, standalone_checkpoint) =
        decode_artifact_bundle(record.standalone_solver_bundle)?;
    let (pair_manifest, pair_checkpoint) = decode_artifact_bundle(record.pair_solver_bundle)?;
    let (critic_manifest, critic_checkpoint) = decode_artifact_bundle(record.critic_bundle)?;
    let standalone_manifest: ModularNoesisManifest = serde_json::from_slice(&standalone_manifest)?;
    let pair_manifest: ModularNoesisManifest = serde_json::from_slice(&pair_manifest)?;
    let critic_manifest: ModularNoesisManifest = serde_json::from_slice(&critic_manifest)?;
    for (manifest, checkpoint, mechanism, schema, candidate_width) in [
        (
            &standalone_manifest,
            standalone_checkpoint.as_slice(),
            NoesisMechanism::Solver,
            GRAPH_PATH_SCHEMA_ID,
            GRAPH_PATH_CANDIDATE_WIDTH,
        ),
        (
            &pair_manifest,
            pair_checkpoint.as_slice(),
            NoesisMechanism::Solver,
            GRAPH_PATH_SCHEMA_ID,
            GRAPH_PATH_CANDIDATE_WIDTH,
        ),
        (
            &critic_manifest,
            critic_checkpoint.as_slice(),
            NoesisMechanism::Critic,
            GRAPH_PATH_CRITIC_SCHEMA_ID,
            GRAPH_PATH_CRITIC_CANDIDATE_WIDTH,
        ),
    ] {
        ensure!(
            manifest.architecture_id == MODULAR_NOESIS_ARCHITECTURE_ID
                && manifest.format_version == MODULAR_NOESIS_ARTIFACT_VERSION
                && manifest.mechanism == mechanism
                && manifest.task_schema_id.as_deref() == Some(schema)
                && manifest.observation_width == GRAPH_PATH_OBSERVATION_WIDTH
                && manifest.candidate_width == candidate_width
                && manifest.hidden_width == GRAPH_PATH_HIDDEN_WIDTH
                && manifest.message_width == GRAPH_PATH_MESSAGE_WIDTH
                && manifest.output_width == GRAPH_PATH_OUTPUT_WIDTH,
            "Graph outcome Noesis artifact schema does not match the evaluator contract"
        );
        LoadedModularNoesis::load_bytes_flex(&serde_json::to_vec(manifest)?, checkpoint)?;
    }
    let contract = ModularNoesisPairContract::from_json_bytes(record.pair_contract_bytes)?;
    contract.validate(&pair_manifest, &critic_manifest)?;
    ensure!(
        contract.sender_artifact_sha256 == pair_manifest.checkpoint_sha256
            && contract.receiver_artifact_sha256 == critic_manifest.checkpoint_sha256,
        "Graph outcome pair contract does not pin the evaluated pair artifacts"
    );

    let (praxis_manifest_bytes, praxis_checkpoint) =
        decode_jev_artifact_bundle(record.praxis_bundle)?;
    let praxis = LoadedJevArtifact::load_bytes(
        &praxis_manifest_bytes,
        &praxis_checkpoint,
        CognitiveRole::Praxis,
        cogfabric_jev_model::cpu_device(),
    )?;
    ensure!(
        praxis.manifest.observation_schema_id == OBSERVATION_SCHEMA_ID
            && praxis.manifest.action_schema_id.as_deref() == Some(ACTION_SCHEMA_ID),
        "Graph outcome Praxis artifact does not use the graph dispatch schema"
    );
    Ok(())
}

pub fn validate_stored_evaluation(evaluation: &GraphOutcomeEvaluation) -> Result<()> {
    let report: EvaluationReport = serde_json::from_value(crate::strict_json::value(
        &evaluation.report_bytes,
        MAX_REPORT_BYTES,
    )?)?;
    ensure!(
        !evaluation.independent_evaluation
            && sha256(&evaluation.report_bytes) == evaluation.report_sha256
            && sha256(&evaluation.snapshot_bytes) == evaluation.snapshot_sha256
            && sha256(&evaluation.map_bytes) == evaluation.map_sha256
            && sha256(&evaluation.scenario_bytes) == evaluation.scenario_sha256
            && report.evaluator_id == evaluation.evaluator_id
            && report.evaluator_revision == evaluation.evaluator_revision
            && report.evaluator_execution == evaluation.evaluator_execution
            && report.evaluator_sha256 == evaluation.evaluator_sha256
            && report.snapshot_sha256 == evaluation.snapshot_sha256
            && report.map_sha256 == evaluation.map_sha256
            && report.scenario_sha256 == evaluation.scenario_sha256
            && report.standalone_solver_artifact_sha256
                == evaluation.standalone_solver_artifact_sha256
            && report.pair_solver_artifact_sha256 == evaluation.pair_solver_artifact_sha256
            && report.critic_artifact_sha256 == evaluation.critic_artifact_sha256
            && report.pair_contract_sha256 == evaluation.pair_contract_sha256
            && report.praxis_artifact_sha256 == evaluation.praxis_artifact_sha256
            && report.cases == evaluation.cases as usize
            && report.solver_only_successes == evaluation.solver_only_successes as usize
            && report.solver_critic_successes == evaluation.solver_critic_successes as usize
            && report.praxis_dispatch_successes == evaluation.praxis_dispatch_successes as usize
            && ModularNoesisPairContract::from_json_bytes(&evaluation.pair_contract_bytes)?
                .contract_sha256()?
                == evaluation.pair_contract_sha256,
        "Stored graph outcome evaluation failed integrity verification"
    );
    let record = GraphOutcomeEvaluationRecord {
        report_bytes: &evaluation.report_bytes,
        snapshot_bytes: &evaluation.snapshot_bytes,
        map_bytes: &evaluation.map_bytes,
        scenario_bytes: &evaluation.scenario_bytes,
        standalone_solver_bundle: &evaluation.standalone_solver_bundle,
        pair_solver_bundle: &evaluation.pair_solver_bundle,
        critic_bundle: &evaluation.critic_bundle,
        pair_contract_bytes: &evaluation.pair_contract_bytes,
        praxis_bundle: &evaluation.praxis_bundle,
        evaluator_binary_bytes: &[],
        execution_receipt: evaluation.execution_receipt.as_ref(),
    };
    validate_snapshot(&report, &record)?;
    validate_artifacts(&report, &record)?;
    ensure!(
        evaluation.execution_receipt.is_some() == evaluation.execution_receipt_sha256.is_some(),
        "Stored graph outcome execution receipt hash is incomplete"
    );
    if let (Some(receipt), Some(receipt_sha256)) = (
        &evaluation.execution_receipt,
        &evaluation.execution_receipt_sha256,
    ) {
        ensure!(
            sha256(&serde_json::to_vec(receipt)?) == *receipt_sha256,
            "Stored graph outcome execution receipt checksum mismatch"
        );
        validate_execution_receipt(
            &report,
            &evaluation.report_bytes,
            &evaluation.snapshot_bytes,
            receipt,
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn execution_report_fixture() -> Vec<u8> {
        serde_json::to_vec(&json!({
            "format_version": 1,
            "evaluator_id": "jev_lab.noesis_graph_outcome_evaluator",
            "evaluator_revision": "0.1.6",
            "evaluator_sha256": "1".repeat(64),
            "evaluator_execution": "standalone_rust_binary",
            "snapshot_sha256": "2".repeat(64),
            "map_sha256": "3".repeat(64),
            "scenario_sha256": "4".repeat(64),
            "standalone_solver_artifact_sha256": "5".repeat(64),
            "pair_solver_artifact_sha256": "6".repeat(64),
            "critic_artifact_sha256": "7".repeat(64),
            "pair_contract_sha256": "8".repeat(64),
            "praxis_artifact_sha256": "9".repeat(64),
            "cases": 1,
            "task_call_limit": 32,
            "task_cycle_limit": 64,
            "solver_only_successes": 0,
            "solver_critic_successes": 0,
            "praxis_dispatch_successes": 0,
            "independent_evaluation": false,
            "independence_limit": "project-authored; no candidate promotion authority",
            "elapsed_millis": 1,
            "case_scores": [],
        }))
        .unwrap()
    }

    fn insert_candidate_fixture(
        db: &rusqlite::Connection,
        role: &str,
        capability: &str,
        version: u32,
        artifact_sha256: &str,
    ) -> String {
        let id = Uuid::new_v4().to_string();
        db.execute(
            "INSERT INTO native_model_candidates(id,capability,role,version,job_id,spec_sha256,trainer_sha256,architecture_id,architecture_revision,artifact_sha256,artifact_bytes,evaluation_sha256,state,created) VALUES(?1,?2,?3,?4,?5,?6,?6,'jev.test','1',?7,1,?6,'inactive',0)",
            params![
                id,
                capability,
                role,
                version,
                Uuid::new_v4().to_string(),
                "a".repeat(64),
                artifact_sha256,
            ],
        )
        .unwrap();
        id
    }

    fn invalid_record<'a>(report_bytes: &'a [u8]) -> GraphOutcomeEvaluationRecord<'a> {
        GraphOutcomeEvaluationRecord {
            report_bytes,
            snapshot_bytes: b"{}",
            map_bytes: b"map",
            scenario_bytes: b"scenarios",
            standalone_solver_bundle: b"solver",
            pair_solver_bundle: b"pair-solver",
            critic_bundle: b"critic",
            pair_contract_bytes: b"{}",
            praxis_bundle: b"praxis",
            evaluator_binary_bytes: b"evaluator",
            execution_receipt: None,
        }
    }

    #[test]
    fn graph_outcome_record_rejects_duplicate_json_before_persisting() {
        let store = Store::in_memory().unwrap();
        let error = store
            .record_graph_outcome_evaluation(invalid_record(
                br#"{"format_version":1,"format_version":1}"#,
            ))
            .unwrap_err();
        assert!(
            error.to_string().contains("Duplicate JSON object key"),
            "{error}"
        );
        let count: u64 = store
            .lock()
            .unwrap()
            .query_row(
                "SELECT count(*) FROM noesis_graph_outcome_evaluations",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(count, 0);
    }

    #[test]
    fn execution_receipt_binds_the_exact_report_snapshot_artifacts_and_exit() {
        let report_bytes = execution_report_fixture();
        let report: EvaluationReport = serde_json::from_slice(&report_bytes).unwrap();
        let snapshot_bytes = b"frozen snapshot";
        let receipt = NativeEvaluationExecutionReceipt {
            format_version: 1,
            supervisor_id: "cogfabric.native_candidate_cli.graph_outcome_evaluator.v1".into(),
            evaluator_sha256: report.evaluator_sha256.clone(),
            artifact_sha256: composite_artifact_sha256(&report_bytes).unwrap(),
            snapshot_sha256: sha256(snapshot_bytes),
            report_sha256: sha256(&report_bytes),
            process_exit_codes: vec![0],
            timed_out: false,
            max_process_wall_millis: 30_000,
            max_cpu_seconds: 30,
            max_address_space_bytes: 1024 * 1024 * 1024,
            max_output_bytes_per_stream: 64 * 1024,
            max_snapshot_bytes: MAX_SNAPSHOT_BYTES as u32,
            max_report_bytes: MAX_REPORT_BYTES as u32,
            observed_wall_millis: 10,
            stdout_bytes: 1,
            stderr_bytes: 0,
        };
        assert!(
            validate_execution_receipt(&report, &report_bytes, snapshot_bytes, &receipt,).is_ok()
        );

        let mut tampered = receipt.clone();
        tampered.process_exit_codes = vec![1];
        assert!(
            validate_execution_receipt(&report, &report_bytes, snapshot_bytes, &tampered,).is_err()
        );

        let mut tampered = receipt;
        tampered.artifact_sha256 = "a".repeat(64);
        assert!(
            validate_execution_receipt(&report, &report_bytes, snapshot_bytes, &tampered,).is_err()
        );
    }

    #[test]
    fn candidate_registry_links_require_one_exact_role_capability_and_digest_match() {
        let store = Store::in_memory().unwrap();
        let db = store.lock().unwrap();
        db.pragma_update(None, "foreign_keys", false).unwrap();
        let report: EvaluationReport = serde_json::from_slice(&execution_report_fixture()).unwrap();
        let standalone_id = insert_candidate_fixture(
            &db,
            "solver",
            "path.solve",
            1,
            &report.standalone_solver_artifact_sha256,
        );
        let pair_solver_id = insert_candidate_fixture(
            &db,
            "solver",
            "path.solve",
            2,
            &report.pair_solver_artifact_sha256,
        );
        let critic_id = insert_candidate_fixture(
            &db,
            "critic",
            "path.critic",
            1,
            &report.critic_artifact_sha256,
        );
        let praxis_id = insert_candidate_fixture(
            &db,
            "praxis",
            "path.executor.dispatch.v1",
            1,
            &report.praxis_artifact_sha256,
        );

        let pins = resolve_candidate_pins(&db, &report).unwrap().unwrap();
        assert_eq!(pins.count(), 4);
        assert_eq!(pins.standalone_solver.unwrap().candidate_id, standalone_id);
        assert_eq!(pins.pair_solver.unwrap().candidate_id, pair_solver_id);
        assert_eq!(pins.critic.unwrap().candidate_id, critic_id);
        assert_eq!(pins.praxis.unwrap().candidate_id, praxis_id);

        let legacy_praxis_id = insert_candidate_fixture(
            &db,
            "praxis",
            "maze.executor.dispatch.v1",
            1,
            &report.praxis_artifact_sha256,
        );
        assert_ne!(legacy_praxis_id, praxis_id);
        let pins = resolve_candidate_pins(&db, &report).unwrap().unwrap();
        assert_eq!(pins.praxis.unwrap().candidate_id, praxis_id);

        let ambiguous_id = insert_candidate_fixture(
            &db,
            "solver",
            "path.solve",
            3,
            &report.standalone_solver_artifact_sha256,
        );
        assert_ne!(ambiguous_id, standalone_id);
        let pins = resolve_candidate_pins(&db, &report).unwrap().unwrap();
        assert_eq!(pins.count(), 3);
        assert!(pins.standalone_solver.is_none());
        assert_eq!(pins.pair_solver.unwrap().candidate_id, pair_solver_id);
    }

    #[test]
    fn graph_dispatch_registry_link_uses_the_graph_path_capability() {
        let store = Store::in_memory().unwrap();
        let db = store.lock().unwrap();
        db.pragma_update(None, "foreign_keys", false).unwrap();
        let report: EvaluationReport = serde_json::from_slice(&execution_report_fixture()).unwrap();
        insert_candidate_fixture(
            &db,
            "praxis",
            "maze.executor.dispatch.v1",
            1,
            &report.praxis_artifact_sha256,
        );

        let pins = resolve_candidate_pins(&db, &report).unwrap();
        assert!(pins.is_none());
    }

    #[test]
    fn graph_outcome_ledger_migrates_from_schema_35() {
        let root = std::env::temp_dir().join(format!("graph-outcome-ledger-{}", Uuid::new_v4()));
        std::fs::create_dir(&root).unwrap();
        let path = root.join("store.db");
        {
            let store = Store::open(&path).unwrap();
            let db = store.lock().unwrap();
            db.execute_batch(
                "DROP TRIGGER noesis_graph_outcome_evaluation_events_no_delete;
                 DROP TRIGGER noesis_graph_outcome_evaluation_events_no_update;
                 DROP TRIGGER noesis_graph_outcome_evaluations_no_delete;
                 DROP TRIGGER noesis_graph_outcome_evaluations_no_update;
                 DROP TRIGGER noesis_graph_outcome_evaluations_quota;
                 DROP INDEX noesis_graph_outcome_evaluation_events_record;
                 DROP TABLE noesis_graph_outcome_evaluation_events;
                 DROP INDEX noesis_graph_outcome_evaluations_created;
                 DROP TABLE noesis_graph_outcome_evaluations;
                 PRAGMA user_version=35;",
            )
            .unwrap();
        }
        drop(Store::open(&path).unwrap());
        let store = Store::open(&path).unwrap();
        let db = store.lock().unwrap();
        let version: i64 = db
            .pragma_query_value(None, "user_version", |row| row.get(0))
            .unwrap();
        assert_eq!(version, super::super::CURRENT_SCHEMA_VERSION);
        let triggers: u64 = db
            .query_row(
                "SELECT count(*) FROM sqlite_schema WHERE type='trigger' AND name IN ('noesis_graph_outcome_evaluations_receipt_pair','noesis_graph_outcome_evaluations_receipt_quota','noesis_graph_outcome_evaluations_candidate_pin_pair','noesis_graph_outcome_evaluations_candidate_pin_quota','noesis_graph_outcome_evaluations_no_update','noesis_graph_outcome_evaluations_no_delete','noesis_graph_outcome_evaluation_events_no_update','noesis_graph_outcome_evaluation_events_no_delete')",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(triggers, 8);
        db.execute(
                "INSERT INTO noesis_graph_outcome_evaluations(id,evaluator_id,evaluator_revision,evaluator_execution,evaluator_sha256,snapshot_sha256,map_sha256,scenario_sha256,standalone_solver_artifact_sha256,pair_solver_artifact_sha256,critic_artifact_sha256,pair_contract_sha256,praxis_artifact_sha256,cases,solver_only_successes,solver_critic_successes,praxis_dispatch_successes,task_call_limit,task_cycle_limit,independent_evaluation,report_sha256,report_bytes,snapshot_bytes,map_bytes,scenario_bytes,pair_contract_bytes,standalone_solver_bundle,pair_solver_bundle,critic_bundle,praxis_bundle,created) VALUES(?1,'jev_lab.noesis_graph_outcome_evaluator','0.1.6','standalone_rust_binary',?2,?2,?2,?2,?2,?2,?2,?2,?2,1,0,0,0,32,64,0,?2,x'7b7d',x'7b7d',x'78',x'78',x'7b7d',x'78',x'78',x'78',x'78',0)",
            params![Uuid::new_v4().to_string(), "0".repeat(64)],
        )
        .unwrap();
        assert!(db
            .execute("UPDATE noesis_graph_outcome_evaluations SET cases=2", [],)
            .is_err());
        assert!(db
            .execute("DELETE FROM noesis_graph_outcome_evaluations", [])
            .is_err());
        drop(db);
        drop(store);
        std::fs::remove_dir_all(root).unwrap();
    }
}
