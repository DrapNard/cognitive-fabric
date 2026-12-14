//! Atomic inactive registry entries for paired Solver→Critic artifacts.
use super::Store;
use crate::store::training_jobs::{
    self, TrainingJob, TrainingJobConfig, TrainingJobState, TrainingResult,
    NOESIS_ROLE_ARCHITECTURE_ID, NOESIS_ROLE_TRAINER_ID, NOESIS_ROLE_TRAINER_REVISION,
};
use anyhow::{ensure, Result};
use cogfabric_jev_model::modular_noesis::{
    decode_artifact_bundle, LoadedModularNoesis, ModularNoesisPairContract, NoesisMechanism,
};
use rusqlite::{params, OptionalExtension};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::Path;
use uuid::Uuid;

pub const NOESIS_PAIR_CAPABILITY: &str = "noesis.solver_critic_pair.maze4x4.v1";
pub const MAX_NOESIS_PAIR_EVALUATION_REPORT_BYTES: usize = 2_000_000;
pub const MAX_NOESIS_PAIR_EVALUATOR_BINARY_BYTES: usize = 256 * 1024 * 1024;
const MAX_NOESIS_PAIR_EVALUATIONS_PER_CANDIDATE: usize = 64;
const MAX_PAIR_CANDIDATES: usize = 256;

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct PairEvaluationCaseScore {
    case_id: String,
    candidate_sha256: String,
    solver_reached_goal: bool,
    learned_critic_class: usize,
    learned_critic_accepted: bool,
    learned_verified: bool,
    zero_message_critic_class: usize,
    zero_message_critic_accepted: bool,
    zero_message_verified: bool,
    #[serde(default)]
    feedback: Option<PairFeedbackCaseScore>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct PairFeedbackCaseScore {
    learned_candidate_sha256: String,
    learned_reached_goal: bool,
    learned_verified: bool,
    zero_message_candidate_sha256: String,
    zero_message_reached_goal: bool,
    zero_message_verified: bool,
    shuffled_message_candidate_sha256: String,
    shuffled_message_reached_goal: bool,
    shuffled_message_verified: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct PairFeedbackSummary {
    learned_verified_routes: usize,
    zero_message_verified_routes: usize,
    shuffled_message_verified_routes: usize,
    learned_verified_route_rate: f64,
    zero_message_verified_route_rate: f64,
    shuffled_message_verified_route_rate: f64,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct PairEvaluationReport {
    format_version: u16,
    evaluator_id: String,
    evaluator_revision: String,
    evaluator_sha256: String,
    evaluator_execution: String,
    pair_bundle_sha256: String,
    pair_run_sha256: String,
    pair_contract_sha256: String,
    pair_contract_schema: String,
    architecture_id: String,
    architecture_revision: String,
    solver_artifact_sha256: String,
    critic_artifact_sha256: String,
    snapshot_sha256: String,
    snapshot_split: String,
    snapshot_generator_id: String,
    snapshot_generator_revision: String,
    cases: usize,
    learned_critic_accepts: usize,
    learned_verified_routes: usize,
    zero_message_critic_accepts: usize,
    zero_message_verified_routes: usize,
    learned_verified_route_rate: f64,
    zero_message_verified_route_rate: f64,
    metric_name: String,
    independent_evaluation: bool,
    independence_limit: String,
    inference_steps_per_role: usize,
    #[serde(default)]
    inference_calls_by_role: Option<InferenceCallsByRole>,
    #[serde(default)]
    feedback_message_shuffle: Option<String>,
    #[serde(default)]
    feedback_summary: Option<PairFeedbackSummary>,
    case_scores: Vec<PairEvaluationCaseScore>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct InferenceCallsByRole {
    solver: usize,
    critic: usize,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct NoesisPairCandidateEvaluation {
    pub id: String,
    pub candidate_id: String,
    pub candidate_version: u32,
    pub artifact_sha256: String,
    pub pair_run_sha256: String,
    pub pair_contract_sha256: String,
    pub solver_artifact_sha256: String,
    pub critic_artifact_sha256: String,
    pub evaluator_id: String,
    pub evaluator_revision: String,
    pub evaluator_sha256: String,
    pub snapshot_sha256: String,
    pub snapshot_split: String,
    pub snapshot_generator_id: String,
    pub snapshot_generator_revision: String,
    pub cases: u32,
    pub learned_critic_accepts: u32,
    pub learned_verified_routes: u32,
    pub learned_verified_route_rate: f64,
    pub zero_message_critic_accepts: u32,
    pub zero_message_verified_routes: u32,
    pub zero_message_verified_route_rate: f64,
    pub metric_name: String,
    pub independent_evaluation: bool,
    pub report_sha256: String,
    pub report_bytes: u64,
    pub created: f64,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(crate) struct PairArtifactBundle {
    pub(crate) format_version: u16,
    pub(crate) pair_run_sha256: String,
    pub(crate) solver_artifact_bundle: Vec<u8>,
    pub(crate) critic_artifact_bundle: Vec<u8>,
    pub(crate) pair_contract_json: Vec<u8>,
    pub(crate) pair_contract_sha256: String,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct NoesisPairCandidate {
    pub id: String,
    pub version: u32,
    pub job_id: String,
    pub spec_sha256: String,
    pub trainer_sha256: String,
    pub artifact_sha256: String,
    pub artifact_bytes: u64,
    pub pair_run_sha256: String,
    pub pair_contract_sha256: String,
    pub state: String,
    pub created: f64,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct NoesisPairCandidateSelection {
    pub id: String,
    pub revision: u32,
    pub action: String,
    pub candidate_id: String,
    pub candidate_version: u32,
    pub artifact_sha256: String,
    pub previous_selection_id: Option<String>,
    pub rollback_target_selection_id: Option<String>,
    pub created: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct NoesisPairCandidateArtifacts {
    pub candidate: NoesisPairCandidate,
    pub artifact_bundle: Vec<u8>,
}

fn validate_bundle(bytes: &[u8], expected_pair_run_sha256: &str) -> Result<PairArtifactBundle> {
    ensure!(
        !bytes.is_empty() && bytes.len() <= training_jobs::MAX_CHECKPOINT_BYTES,
        "Noesis pair artifact bundle is empty or oversized"
    );
    let value = crate::strict_json::value(bytes, training_jobs::MAX_CHECKPOINT_BYTES)?;
    let bundle: PairArtifactBundle = serde_json::from_value(value)?;
    ensure!(
        bundle.format_version == 1 && bundle.pair_run_sha256 == expected_pair_run_sha256,
        "Noesis pair artifact bundle does not match the pinned training run"
    );
    let (solver_manifest_bytes, solver_checkpoint_bytes) =
        decode_artifact_bundle(&bundle.solver_artifact_bundle)?;
    let (critic_manifest_bytes, critic_checkpoint_bytes) =
        decode_artifact_bundle(&bundle.critic_artifact_bundle)?;
    let solver =
        LoadedModularNoesis::load_bytes_flex(&solver_manifest_bytes, &solver_checkpoint_bytes)?;
    let critic =
        LoadedModularNoesis::load_bytes_flex(&critic_manifest_bytes, &critic_checkpoint_bytes)?;
    ensure!(
        solver.manifest.mechanism == NoesisMechanism::Solver
            && critic.manifest.mechanism == NoesisMechanism::Critic
            && solver.manifest.training_steps > 0
            && critic.manifest.training_steps > 0,
        "Noesis pair bundle requires trained Solver and Critic roles"
    );
    // This registry capability names one fixed task contract. Refuse pair
    // artifacts with merely compatible message widths but incompatible task
    // inputs or outputs; otherwise selection could succeed while execution
    // fails later or silently adapts the wrong schema.
    let task_schema = cogfabric_jev_model::modular_noesis::MODULAR_NOESIS_MAZE4X4_SOLVER_SCHEMA_ID;
    for (role, manifest) in [("Solver", &solver.manifest), ("Critic", &critic.manifest)] {
        ensure!(
            manifest.observation_width == crate::verification::maze4x4::OBSERVATION_WIDTH
                && manifest.candidate_width == crate::verification::maze4x4::CANDIDATE_WIDTH
                && manifest.hidden_width == 24
                && manifest.message_width == 12
                && manifest.output_width == crate::verification::maze4x4::OUTPUT_WIDTH,
            "Noesis pair {role} dimensions do not match the maze4x4/v1 trainer contract"
        );
    }
    ensure!(
        solver.manifest.task_schema_id.as_deref() == Some(task_schema),
        "Noesis pair Solver is missing the maze4x4/v1 task schema"
    );
    let contract = ModularNoesisPairContract::from_json_bytes(&bundle.pair_contract_json)?;
    contract.validate(&solver.manifest, &critic.manifest)?;
    ensure!(
        contract.pair_training_run_sha256 == expected_pair_run_sha256
            && contract.contract_sha256()? == bundle.pair_contract_sha256,
        "Noesis pair contract identity does not match the pinned artifacts"
    );
    Ok(bundle)
}

pub(crate) fn validate_candidate_artifact_bundle(
    candidate: &NoesisPairCandidate,
    bytes: &[u8],
) -> Result<PairArtifactBundle> {
    ensure!(
        candidate.state == "inactive"
            && candidate.version > 0
            && super::sha256(bytes) == candidate.artifact_sha256,
        "Noesis pair artifact bytes do not match the inactive candidate"
    );
    let bundle = validate_bundle(bytes, &candidate.pair_run_sha256)?;
    ensure!(
        bundle.pair_contract_sha256 == candidate.pair_contract_sha256,
        "Noesis pair contract digest differs from the candidate registry"
    );
    Ok(bundle)
}

fn pair_job_details(
    store: &Store,
    job_id: &str,
    artifact_root: &Path,
) -> Result<(TrainingJob, String, String, String, u64)> {
    let job = store.training_job(job_id)?;
    ensure!(
        job.state == TrainingJobState::Completed
            && job.spec.format_version == 2
            && job.spec.capability == NOESIS_PAIR_CAPABILITY
            && job.spec.role == "solver_critic_pair"
            && job.spec.trainer_id == NOESIS_ROLE_TRAINER_ID
            && training_jobs::supports_noesis_pair_revision(&job.spec.trainer_revision)
            && job.spec.architecture_id == NOESIS_ROLE_ARCHITECTURE_ID
            && job.spec.architecture_revision == "2",
        "Only a completed pinned Solver→Critic pair job can register"
    );
    ensure!(
        matches!(
            job.spec.trainer_config.as_ref(),
            Some(TrainingJobConfig::NoesisSolverCriticPair { .. })
        ),
        "Training job does not contain a pair configuration"
    );
    let (pair_run_sha256, teacher_sha256) = match job.spec.trainer_config.as_ref().unwrap() {
        TrainingJobConfig::NoesisSolverCriticPair {
            pair_run_sha256,
            teacher_model_sha256,
            ..
        } => (pair_run_sha256.clone(), teacher_model_sha256.as_str()),
        _ => unreachable!(),
    };
    let trainer_sha256 = job
        .trainer_sha256
        .clone()
        .ok_or_else(|| anyhow::anyhow!("Pair job has no pinned trainer binary"))?;
    let result: TrainingResult = serde_json::from_value(crate::strict_json::value(
        job.result_json
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("Completed pair job has no result"))?
            .as_bytes(),
        training_jobs::MAX_JOB_RESULT_BYTES,
    )?)?;
    ensure!(
        result.evaluator_id == "noesis_roles.paired_test_ablation.v1"
            && result.metric_name == "learned_message_selected_success_rate"
            && result.held_out_examples > 0,
        "Pair job result does not match the paired evaluator contract"
    );
    let artifact = store.read_training_job_blob(&job, "artifact", artifact_root)?;
    ensure!(
        artifact.len() as u64 == result.artifact_bytes,
        "Pair artifact size differs from the completed job result"
    );
    let evaluation = store.read_training_job_blob(&job, "evaluation", artifact_root)?;
    let report: Value =
        crate::strict_json::value(&evaluation, training_jobs::MAX_JOB_RESULT_BYTES)?;
    let identity = report.get("dataset_identity");
    let (train_instances, test_instances) = match job.spec.trainer_config.as_ref().unwrap() {
        TrainingJobConfig::NoesisSolverCriticPair {
            train_instances,
            test_instances,
            ..
        } => (*train_instances, *test_instances),
        _ => unreachable!(),
    };
    let expected_updates = u64::from(job.spec.max_epochs)
        .checked_mul(u64::from(train_instances))
        .and_then(|updates| updates.checked_mul(3))
        .ok_or_else(|| anyhow::anyhow!("Pair update count overflow"))?;
    ensure!(
        report.get("experiment").and_then(Value::as_str)
            == Some("jev_modular_noesis_solver_critic_pair_v1")
            && report.get("selected_role").and_then(Value::as_str) == Some("solver_critic_pair")
            && report.get("pair_run_sha256").and_then(Value::as_str)
                == Some(pair_run_sha256.as_str())
            && report.get("evaluator_independent").and_then(Value::as_bool) == Some(false)
            && report.get("trainer_sha256").and_then(Value::as_str)
                == Some(trainer_sha256.as_str())
            && report.get("optimizer_updates").and_then(Value::as_u64) == Some(expected_updates)
            && identity
                .and_then(|value| value.get("role"))
                .and_then(Value::as_str)
                == Some("solver_critic_pair")
            && identity
                .and_then(|value| value.get("seed"))
                .and_then(Value::as_u64)
                == Some(job.spec.seed)
            && identity
                .and_then(|value| value.get("dataset_sha256"))
                .and_then(Value::as_str)
                == Some(job.spec.dataset_sha256.as_str())
            && identity
                .and_then(|value| value.get("train_split_sha256"))
                .and_then(Value::as_str)
                == Some(job.spec.train_split_sha256.as_str())
            && identity
                .and_then(|value| value.get("validation_split_sha256"))
                .and_then(Value::as_str)
                == Some(job.spec.validation_split_sha256.as_str())
            && identity
                .and_then(|value| value.get("test_split_sha256"))
                .and_then(Value::as_str)
                == Some(job.spec.test_split_sha256.as_str())
            && identity
                .and_then(|value| value.get("teacher_model_sha256"))
                .and_then(Value::as_str)
                == Some(teacher_sha256),
        "Pair evaluation report does not match its durable training-job pins"
    );
    let bidirectional = job.spec.trainer_revision == NOESIS_ROLE_TRAINER_REVISION;
    let required_conditions: std::collections::BTreeSet<String> = if bidirectional {
        [
            "learned",
            "zero",
            "shuffled_next_case",
            "feedback_learned",
            "feedback_zero",
            "feedback_shuffled_next_case",
        ]
    } else {
        ["learned", "zero", "shuffled_next_case", "", "", ""]
    }
    .into_iter()
    .filter(|condition| !condition.is_empty())
    .map(str::to_owned)
    .collect();
    let summary = if bidirectional {
        let pair_runs = report
            .get("pair_communication")
            .and_then(Value::as_array)
            .filter(|runs| runs.len() == 1)
            .ok_or_else(|| {
                anyhow::anyhow!("Bidirectional pair report must contain one communication summary")
            })?;
        Some(&pair_runs[0])
    } else {
        None
    };
    let ablation_value = if bidirectional {
        summary.and_then(|value| value.get("test"))
    } else {
        report.get("message_ablations")
    };
    let reported_conditions = ablation_value
        .and_then(Value::as_array)
        .filter(|ablations| ablations.len() == required_conditions.len())
        .ok_or_else(|| anyhow::anyhow!("Pair report has an incomplete held-out ablation set"))?
        .iter()
        .map(|ablation| {
            ensure!(
                ablation.get("cases").and_then(Value::as_u64) == Some(u64::from(test_instances))
                    && ablation
                        .get("selected_success_rate")
                        .and_then(Value::as_f64)
                        .is_some_and(|value| value.is_finite() && (0.0..=1.0).contains(&value)),
                "Pair report has an invalid held-out feedback metric"
            );
            ablation
                .get("condition")
                .and_then(Value::as_str)
                .map(str::to_owned)
                .ok_or_else(|| anyhow::anyhow!("Pair report contains an unnamed ablation"))
        })
        .collect::<Result<std::collections::BTreeSet<_>>>()?;
    let valid_sha = |value: &str| {
        value.len() == 64
            && value
                .bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    };
    if bidirectional {
        let pair_run = summary.expect("bidirectional summary was validated above");
        ensure!(
            pair_run.get("format_version").and_then(Value::as_u64) == Some(2)
                && pair_run.get("direction").and_then(Value::as_str)
                    == Some("solver_critic_bidirectional")
                && pair_run.get("message_schema_id").and_then(Value::as_str)
                    == Some(cogfabric_jev_model::modular_noesis::MODULAR_NOESIS_BIDIRECTIONAL_PAIR_SCHEMA_ID)
                && pair_run.get("message_width").and_then(Value::as_u64) == Some(12)
                && pair_run
                    .get("pair_training_run_sha256")
                    .and_then(Value::as_str)
                    == Some(pair_run_sha256.as_str())
                && [
                "train_candidate_pool_sha256",
                "validation_candidate_pool_sha256",
                "test_candidate_pool_sha256",
            ]
            .into_iter()
            .all(|field| {
                pair_run
                    .get(field)
                    .and_then(Value::as_str)
                    .is_some_and(valid_sha)
            })
                && reported_conditions == required_conditions,
            "Pair communication report does not match its pinned direction or ablation protocol"
        );
    } else {
        ensure!(
            reported_conditions == required_conditions,
            "Legacy pair report is missing a required Solver→Critic ablation"
        );
    }
    let bundle = validate_bundle(&artifact, &pair_run_sha256)?;
    let contract = ModularNoesisPairContract::from_json_bytes(&bundle.pair_contract_json)?;
    let bidirectional = job.spec.trainer_revision == NOESIS_ROLE_TRAINER_REVISION;
    ensure!(
        contract.direction
            == if bidirectional {
                cogfabric_jev_model::modular_noesis::NoesisMessageDirection::SolverCriticBidirectional
            } else {
                cogfabric_jev_model::modular_noesis::NoesisMessageDirection::SolverToCritic
            },
        "Pair artifact direction does not match the reviewed trainer revision"
    );
    ensure!(
        bundle.pair_contract_sha256.len() == 64,
        "Pair contract digest is malformed"
    );
    Ok((
        job,
        trainer_sha256,
        result.artifact_sha256,
        bundle.pair_contract_sha256,
        artifact.len() as u64,
    ))
}

fn candidate_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<NoesisPairCandidate> {
    Ok(NoesisPairCandidate {
        id: row.get(0)?,
        version: row.get(1)?,
        job_id: row.get(2)?,
        spec_sha256: row.get(3)?,
        trainer_sha256: row.get(4)?,
        artifact_sha256: row.get(5)?,
        artifact_bytes: row.get(6)?,
        pair_run_sha256: row.get(7)?,
        pair_contract_sha256: row.get(8)?,
        state: row.get(9)?,
        created: row.get(10)?,
    })
}

fn selection_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<NoesisPairCandidateSelection> {
    Ok(NoesisPairCandidateSelection {
        id: row.get(0)?,
        revision: row.get(1)?,
        action: row.get(2)?,
        candidate_id: row.get(3)?,
        candidate_version: row.get(4)?,
        artifact_sha256: row.get(5)?,
        previous_selection_id: row.get(6)?,
        rollback_target_selection_id: row.get(7)?,
        created: row.get(8)?,
    })
}

fn evaluation_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<NoesisPairCandidateEvaluation> {
    Ok(NoesisPairCandidateEvaluation {
        id: row.get(0)?,
        candidate_id: row.get(1)?,
        candidate_version: row.get(2)?,
        artifact_sha256: row.get(3)?,
        pair_run_sha256: row.get(4)?,
        pair_contract_sha256: row.get(5)?,
        solver_artifact_sha256: row.get(6)?,
        critic_artifact_sha256: row.get(7)?,
        evaluator_id: row.get(8)?,
        evaluator_revision: row.get(9)?,
        evaluator_sha256: row.get(10)?,
        snapshot_sha256: row.get(11)?,
        snapshot_split: row.get(12)?,
        snapshot_generator_id: row.get(13)?,
        snapshot_generator_revision: row.get(14)?,
        cases: row.get(15)?,
        learned_critic_accepts: row.get(16)?,
        learned_verified_routes: row.get(17)?,
        learned_verified_route_rate: row.get(18)?,
        zero_message_critic_accepts: row.get(19)?,
        zero_message_verified_routes: row.get(20)?,
        zero_message_verified_route_rate: row.get(21)?,
        metric_name: row.get(22)?,
        independent_evaluation: row.get::<_, i64>(23)? != 0,
        report_sha256: row.get(24)?,
        report_bytes: row.get(25)?,
        created: row.get(26)?,
    })
}

const SELECTION_COLUMNS: &str = "id,revision,action,candidate_id,candidate_version,artifact_sha256,previous_selection_id,rollback_target_selection_id,created";
const EVALUATION_COLUMNS: &str = "id,candidate_id,candidate_version,artifact_sha256,pair_run_sha256,pair_contract_sha256,solver_artifact_sha256,critic_artifact_sha256,evaluator_id,evaluator_revision,evaluator_sha256,snapshot_sha256,snapshot_split,snapshot_generator_id,snapshot_generator_revision,cases,learned_critic_accepts,learned_verified_routes,learned_verified_route_rate,zero_message_critic_accepts,zero_message_verified_routes,zero_message_verified_route_rate,metric_name,independent_evaluation,report_sha256,length(report_bytes),created";

fn validate_pair_evaluation_report(
    report: &PairEvaluationReport,
    candidate: &NoesisPairCandidate,
    bundle: &PairArtifactBundle,
    evaluator_sha256: &str,
) -> Result<()> {
    use cogfabric_jev_model::modular_noesis::{
        MODULAR_NOESIS_ARCHITECTURE_ID, MODULAR_NOESIS_PAIR_SCHEMA_ID,
    };

    let valid_sha = |value: &str| {
        value.len() == 64
            && value
                .bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    };
    let contract = ModularNoesisPairContract::from_json_bytes(&bundle.pair_contract_json)?;
    let bidirectional = contract.direction
        == cogfabric_jev_model::modular_noesis::NoesisMessageDirection::SolverCriticBidirectional;
    ensure!(
        bundle.format_version == 1
            && report.format_version == if bidirectional { 2 } else { 1 }
            && report.evaluator_id == "jev_lab.noesis_solver_critic_pair_evaluator"
            && matches!(report.evaluator_revision.as_str(), "0.1.5" | "0.1.6")
            && report.evaluator_execution == "standalone Rust CLI binary"
            && report.evaluator_sha256 == evaluator_sha256
            && report.pair_bundle_sha256 == candidate.artifact_sha256
            && report.pair_run_sha256 == candidate.pair_run_sha256
            && report.pair_contract_sha256 == candidate.pair_contract_sha256
            && report.pair_contract_sha256 == bundle.pair_contract_sha256
            && report.pair_contract_schema
                == if bidirectional {
                    cogfabric_jev_model::modular_noesis::MODULAR_NOESIS_BIDIRECTIONAL_PAIR_SCHEMA_ID
                } else {
                    MODULAR_NOESIS_PAIR_SCHEMA_ID
                }
            && report.architecture_id == MODULAR_NOESIS_ARCHITECTURE_ID
            && report.architecture_revision == "2"
            && report.snapshot_split == "held_out_test"
            && report.snapshot_generator_id == "jev_lab.noesis_solver_snapshot"
            && report.snapshot_generator_revision == "1"
            && report.metric_name == "verified_shortest_route_rate_after_critic_acceptance"
            && !report.independent_evaluation
            && report.inference_steps_per_role == 3
            && report.feedback_summary.is_some() == bidirectional
            && report.inference_calls_by_role.is_some() == bidirectional
            && report.feedback_message_shuffle.as_deref().is_some() == bidirectional
            && report
                .feedback_message_shuffle
                .as_deref()
                .is_none_or(|shuffle| shuffle == "next_case_cyclic")
            && report
                .inference_calls_by_role
                .as_ref()
                .is_none_or(|calls| calls.solver == 4 && calls.critic == 2)
            && (1..=1024).contains(&report.cases)
            && (!bidirectional || report.cases >= 2)
            && report.case_scores.len() == report.cases
            && valid_sha(&report.evaluator_sha256)
            && valid_sha(&report.pair_bundle_sha256)
            && valid_sha(&report.pair_run_sha256)
            && valid_sha(&report.pair_contract_sha256)
            && valid_sha(&report.solver_artifact_sha256)
            && valid_sha(&report.critic_artifact_sha256)
            && valid_sha(&report.snapshot_sha256)
            && !report.independence_limit.is_empty()
            && report.independence_limit.len() <= 512,
        "Pair evaluator report does not match the fixed report contract or candidate"
    );

    let (solver_manifest_bytes, solver_checkpoint_bytes) =
        decode_artifact_bundle(&bundle.solver_artifact_bundle)?;
    let (critic_manifest_bytes, critic_checkpoint_bytes) =
        decode_artifact_bundle(&bundle.critic_artifact_bundle)?;
    let solver =
        LoadedModularNoesis::load_bytes_flex(&solver_manifest_bytes, &solver_checkpoint_bytes)?;
    let critic =
        LoadedModularNoesis::load_bytes_flex(&critic_manifest_bytes, &critic_checkpoint_bytes)?;
    ensure!(
        report.solver_artifact_sha256 == solver.artifact_id()
            && report.critic_artifact_sha256 == critic.artifact_id(),
        "Pair evaluator report role checkpoint hashes do not match the candidate"
    );

    let mut case_ids = std::collections::BTreeSet::new();
    let mut learned_accepts = 0usize;
    let mut learned_verified = 0usize;
    let mut zero_accepts = 0usize;
    let mut zero_verified = 0usize;
    let mut feedback_learned = 0usize;
    let mut feedback_zero = 0usize;
    let mut feedback_shuffled = 0usize;
    for score in &report.case_scores {
        ensure!(
            !score.case_id.is_empty()
                && score.case_id.len() <= 64
                && score
                    .case_id
                    .bytes()
                    .all(|byte| { byte.is_ascii_alphanumeric() || b"._-".contains(&byte) })
                && case_ids.insert(score.case_id.as_str())
                && valid_sha(&score.candidate_sha256)
                && score.learned_critic_class < 5
                && score.zero_message_critic_class < 5
                && score.learned_critic_accepted == (score.learned_critic_class == 4)
                && score.zero_message_critic_accepted == (score.zero_message_critic_class == 4)
                && (!score.learned_verified
                    || (score.learned_critic_accepted && score.solver_reached_goal))
                && (!score.zero_message_verified
                    || (score.zero_message_critic_accepted && score.solver_reached_goal))
                && score.feedback.is_some() == bidirectional,
            "Pair evaluator report has an invalid or duplicate case score"
        );
        learned_accepts += usize::from(score.learned_critic_accepted);
        learned_verified += usize::from(score.learned_verified);
        zero_accepts += usize::from(score.zero_message_critic_accepted);
        zero_verified += usize::from(score.zero_message_verified);
        if let Some(feedback) = &score.feedback {
            for (hash, reached_goal, verified) in [
                (
                    &feedback.learned_candidate_sha256,
                    feedback.learned_reached_goal,
                    feedback.learned_verified,
                ),
                (
                    &feedback.zero_message_candidate_sha256,
                    feedback.zero_message_reached_goal,
                    feedback.zero_message_verified,
                ),
                (
                    &feedback.shuffled_message_candidate_sha256,
                    feedback.shuffled_message_reached_goal,
                    feedback.shuffled_message_verified,
                ),
            ] {
                ensure!(
                    valid_sha(hash) && (!verified || reached_goal),
                    "Pair feedback report contains an invalid candidate or verification state"
                );
            }
            feedback_learned += usize::from(feedback.learned_verified);
            feedback_zero += usize::from(feedback.zero_message_verified);
            feedback_shuffled += usize::from(feedback.shuffled_message_verified);
        }
    }
    ensure!(
        learned_accepts == report.learned_critic_accepts
            && learned_verified == report.learned_verified_routes
            && zero_accepts == report.zero_message_critic_accepts
            && zero_verified == report.zero_message_verified_routes
            && report.learned_verified_routes <= report.learned_critic_accepts
            && report.zero_message_verified_routes <= report.zero_message_critic_accepts
            && report.learned_verified_route_rate.is_finite()
            && report.zero_message_verified_route_rate.is_finite()
            && (report.learned_verified_route_rate
                - report.learned_verified_routes as f64 / report.cases as f64)
                .abs()
                < 1e-12
            && (report.zero_message_verified_route_rate
                - report.zero_message_verified_routes as f64 / report.cases as f64)
                .abs()
                < 1e-12,
        "Pair evaluator report aggregates do not match its case scores"
    );
    if let Some(summary) = &report.feedback_summary {
        ensure!(
            summary.learned_verified_routes == feedback_learned
                && summary.zero_message_verified_routes == feedback_zero
                && summary.shuffled_message_verified_routes == feedback_shuffled
                && summary.learned_verified_route_rate.is_finite()
                && summary.zero_message_verified_route_rate.is_finite()
                && summary.shuffled_message_verified_route_rate.is_finite()
                && (summary.learned_verified_route_rate
                    - feedback_learned as f64 / report.cases as f64)
                    .abs()
                    < 1e-12
                && (summary.zero_message_verified_route_rate
                    - feedback_zero as f64 / report.cases as f64)
                    .abs()
                    < 1e-12
                && (summary.shuffled_message_verified_route_rate
                    - feedback_shuffled as f64 / report.cases as f64)
                    .abs()
                    < 1e-12,
            "Pair feedback report aggregates do not match its case scores"
        );
    }
    Ok(())
}

impl Store {
    /// Validate a completed paired job and record its two roles plus contract
    /// as one immutable inactive object. This never selects or loads it.
    pub fn register_noesis_pair_candidate(
        &self,
        job_id: &str,
        artifact_root: &Path,
    ) -> Result<NoesisPairCandidate> {
        crate::security::authorize("human-cli", "model.register")?;
        let (job, trainer_sha256, artifact_sha256, pair_contract_sha256, artifact_bytes) =
            pair_job_details(self, job_id, artifact_root)?;
        let pair_run_sha256 = match job.spec.trainer_config.as_ref().unwrap() {
            TrainingJobConfig::NoesisSolverCriticPair {
                pair_run_sha256, ..
            } => pair_run_sha256.clone(),
            _ => unreachable!(),
        };
        let mut connection = self.lock()?;
        let tx = connection.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let existing = tx
            .query_row(
                "SELECT id,version,job_id,spec_sha256,trainer_sha256,artifact_sha256,artifact_bytes,pair_run_sha256,pair_contract_sha256,state,created FROM noesis_pair_candidates WHERE job_id=?1",
                [&job.id],
                candidate_from_row,
            )
            .optional()?;
        if let Some(existing) = existing {
            ensure!(
                existing.job_id == job.id
                    && existing.spec_sha256 == job.spec_sha256
                    && existing.trainer_sha256 == trainer_sha256
                    && existing.artifact_sha256 == artifact_sha256
                    && existing.artifact_bytes == artifact_bytes
                    && existing.pair_run_sha256 == pair_run_sha256
                    && existing.pair_contract_sha256 == pair_contract_sha256
                    && existing.state == "inactive",
                "Existing Noesis pair candidate does not match the completed job pins"
            );
            tx.commit()?;
            return Ok(existing);
        }
        let count: u64 =
            tx.query_row("SELECT count(*) FROM noesis_pair_candidates", [], |row| {
                row.get(0)
            })?;
        ensure!(
            count < MAX_PAIR_CANDIDATES as u64,
            "Noesis pair candidate capacity exhausted"
        );
        let version: u32 = tx.query_row(
            "SELECT coalesce(max(version),0)+1 FROM noesis_pair_candidates",
            [],
            |row| row.get(0),
        )?;
        ensure!(
            version <= 1_000_000,
            "Noesis pair candidate version limit reached"
        );
        let candidate = NoesisPairCandidate {
            id: Uuid::new_v4().to_string(),
            version,
            job_id: job.id,
            spec_sha256: job.spec_sha256,
            trainer_sha256,
            artifact_sha256,
            artifact_bytes,
            pair_run_sha256,
            pair_contract_sha256,
            state: "inactive".into(),
            created: super::now(),
        };
        tx.execute(
            "INSERT INTO noesis_pair_candidates(id,version,job_id,spec_sha256,trainer_sha256,artifact_kind,artifact_sha256,artifact_bytes,pair_run_sha256,pair_contract_sha256,state,created) VALUES(?1,?2,?3,?4,?5,'artifact',?6,?7,?8,?9,'inactive',?10)",
            params![candidate.id,candidate.version,candidate.job_id,candidate.spec_sha256,candidate.trainer_sha256,candidate.artifact_sha256,candidate.artifact_bytes,candidate.pair_run_sha256,candidate.pair_contract_sha256,candidate.created],
        )?;
        tx.execute(
            "INSERT INTO noesis_pair_candidate_events(candidate_id,kind,payload_json,created) VALUES(?1,'registered_inactive',?2,?3)",
            params![candidate.id,serde_json::to_string(&json!({"job_id":candidate.job_id,"state":"inactive","pair_run_sha256":candidate.pair_run_sha256,"pair_contract_sha256":candidate.pair_contract_sha256,"artifact_sha256":candidate.artifact_sha256}))?,candidate.created],
        )?;
        tx.commit()?;
        #[cfg(test)]
        noesis_pair_registration_commit_test_barrier()?;
        Ok(candidate)
    }

    pub fn noesis_pair_candidate(&self, id: &str) -> Result<NoesisPairCandidate> {
        crate::security::authorize("human-cli", "model.select")?;
        Uuid::parse_str(id)?;
        let db = self.lock()?;
        db.query_row(
            "SELECT id,version,job_id,spec_sha256,trainer_sha256,artifact_sha256,artifact_bytes,pair_run_sha256,pair_contract_sha256,state,created FROM noesis_pair_candidates WHERE id=?1",
            [id], candidate_from_row,
        )
        .optional()?
        .ok_or_else(|| anyhow::anyhow!("Unknown Noesis pair candidate"))
    }

    /// Resolve an exact pair candidate back to its validated role bundles and
    /// contract. The immutable registry row remains inactive; callers still
    /// need an explicit host-side approval before loading it into an Engine.
    pub fn noesis_pair_candidate_artifacts(
        &self,
        id: &str,
        expected_version: u32,
        expected_artifact_sha256: &str,
        artifact_root: &Path,
    ) -> Result<NoesisPairCandidateArtifacts> {
        crate::security::authorize("human-cli", "model.select")?;
        let candidate = self.noesis_pair_candidate(id)?;
        ensure!(
            candidate.state == "inactive"
                && candidate.version == expected_version
                && candidate.artifact_sha256 == expected_artifact_sha256,
            "Noesis pair selection pin does not match an inactive candidate"
        );
        let (job, trainer_sha256, checked_artifact_sha256, contract_sha256, artifact_bytes) =
            pair_job_details(self, &candidate.job_id, artifact_root)?;
        ensure!(
            candidate.spec_sha256 == job.spec_sha256
                && candidate.trainer_sha256 == trainer_sha256
                && candidate.artifact_sha256 == checked_artifact_sha256
                && candidate.pair_contract_sha256 == contract_sha256
                && candidate.artifact_bytes == artifact_bytes,
            "Noesis pair candidate no longer matches its validated training artifact"
        );
        let bytes = self.read_training_job_blob(&job, "artifact", artifact_root)?;
        validate_candidate_artifact_bundle(&candidate, &bytes)?;
        Ok(NoesisPairCandidateArtifacts {
            candidate,
            artifact_bundle: bytes,
        })
    }

    pub fn noesis_pair_candidates(&self) -> Result<Vec<NoesisPairCandidate>> {
        crate::security::authorize("human-cli", "model.select")?;
        let db = self.lock()?;
        let mut statement = db.prepare(
            "SELECT id,version,job_id,spec_sha256,trainer_sha256,artifact_sha256,artifact_bytes,pair_run_sha256,pair_contract_sha256,state,created FROM noesis_pair_candidates ORDER BY version DESC LIMIT 256",
        )?;
        let rows = statement
            .query_map([], candidate_from_row)?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    /// Record immutable evaluator provenance for one exact inactive pair. The
    /// report cannot select, activate, or promote the candidate.
    pub fn record_noesis_pair_candidate_evaluation(
        &self,
        candidate_id: &str,
        report_bytes: &[u8],
        evaluator_binary_bytes: &[u8],
        human_approve: bool,
        artifact_root: &Path,
    ) -> Result<NoesisPairCandidateEvaluation> {
        crate::security::authorize("human-cli", "model.register")?;
        ensure!(
            human_approve,
            "Recording pair evaluation requires --approve"
        );
        ensure!(
            !candidate_id.is_empty() && candidate_id.len() <= 64,
            "Invalid pair candidate ID"
        );
        ensure!(
            !report_bytes.is_empty()
                && report_bytes.len() <= MAX_NOESIS_PAIR_EVALUATION_REPORT_BYTES,
            "Pair evaluation report exceeds its byte limit"
        );
        ensure!(
            !evaluator_binary_bytes.is_empty()
                && evaluator_binary_bytes.len() <= MAX_NOESIS_PAIR_EVALUATOR_BINARY_BYTES,
            "Pair evaluator binary exceeds its byte limit"
        );
        let report: PairEvaluationReport = serde_json::from_value(crate::strict_json::value(
            report_bytes,
            MAX_NOESIS_PAIR_EVALUATION_REPORT_BYTES,
        )?)?;
        let evaluator_sha256 = super::sha256(evaluator_binary_bytes);
        ensure!(
            report.evaluator_sha256 == evaluator_sha256,
            "Pair evaluation report does not match the supplied evaluator binary"
        );

        let candidate = self.noesis_pair_candidate(candidate_id)?;
        let (job, trainer_sha256, checked_artifact_sha256, checked_contract_sha256, artifact_bytes) =
            pair_job_details(self, &candidate.job_id, artifact_root)?;
        ensure!(
            candidate.state == "inactive"
                && candidate.version > 0
                && candidate.spec_sha256 == job.spec_sha256
                && candidate.trainer_sha256 == trainer_sha256
                && candidate.artifact_sha256 == checked_artifact_sha256
                && candidate.pair_contract_sha256 == checked_contract_sha256
                && candidate.artifact_bytes == artifact_bytes,
            "Pair candidate no longer matches its validated training artifact"
        );
        let artifact_bundle = self.read_training_job_blob(&job, "artifact", artifact_root)?;
        let pair_bundle = validate_candidate_artifact_bundle(&candidate, &artifact_bundle)?;
        validate_pair_evaluation_report(&report, &candidate, &pair_bundle, &evaluator_sha256)?;

        let report_sha256 = super::sha256(report_bytes);
        let created = super::now();
        let cases = i64::try_from(report.cases)?;
        let learned_accepts = i64::try_from(report.learned_critic_accepts)?;
        let learned_verified = i64::try_from(report.learned_verified_routes)?;
        let zero_accepts = i64::try_from(report.zero_message_critic_accepts)?;
        let zero_verified = i64::try_from(report.zero_message_verified_routes)?;
        let mut connection = self.lock()?;
        let tx = connection.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let exact_candidate: bool = tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM noesis_pair_candidates WHERE id=?1 AND version=?2 AND artifact_sha256=?3 AND pair_run_sha256=?4 AND pair_contract_sha256=?5 AND state='inactive')",
            params![candidate.id,candidate.version,candidate.artifact_sha256,candidate.pair_run_sha256,candidate.pair_contract_sha256],
            |row| row.get(0),
        )?;
        ensure!(
            exact_candidate,
            "Pair candidate pin changed before report recording"
        );
        let existing_id: Option<String> = tx
            .query_row(
                "SELECT id FROM noesis_pair_candidate_evaluations WHERE candidate_id=?1 AND report_sha256=?2",
                params![candidate.id, report_sha256],
                |row| row.get(0),
            )
            .optional()?;
        if let Some(existing_id) = existing_id {
            tx.commit()?;
            drop(connection);
            return self.noesis_pair_candidate_evaluation(&existing_id);
        }
        let id = Uuid::new_v4().to_string();
        tx.execute(
            "INSERT INTO noesis_pair_candidate_evaluations(id,candidate_id,candidate_version,artifact_sha256,pair_run_sha256,pair_contract_sha256,solver_artifact_sha256,critic_artifact_sha256,evaluator_id,evaluator_revision,evaluator_sha256,snapshot_sha256,snapshot_split,snapshot_generator_id,snapshot_generator_revision,cases,learned_critic_accepts,learned_verified_routes,learned_verified_route_rate,zero_message_critic_accepts,zero_message_verified_routes,zero_message_verified_route_rate,metric_name,independent_evaluation,report_sha256,report_bytes,created) VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18,?19,?20,?21,?22,?23,0,?24,?25,?26)",
            params![
                id,
                candidate.id,
                candidate.version,
                candidate.artifact_sha256,
                candidate.pair_run_sha256,
                candidate.pair_contract_sha256,
                report.solver_artifact_sha256,
                report.critic_artifact_sha256,
                report.evaluator_id,
                report.evaluator_revision,
                report.evaluator_sha256,
                report.snapshot_sha256,
                report.snapshot_split,
                report.snapshot_generator_id,
                report.snapshot_generator_revision,
                cases,
                learned_accepts,
                learned_verified,
                report.learned_verified_route_rate,
                zero_accepts,
                zero_verified,
                report.zero_message_verified_route_rate,
                report.metric_name,
                report_sha256,
                report_bytes,
                created,
            ],
        )?;
        tx.execute(
            "INSERT INTO noesis_pair_candidate_evaluation_events(evaluation_id,kind,payload_json,created) VALUES(?1,'pair_evaluation_recorded',?2,?3)",
            params![
                id,
                serde_json::to_string(&json!({
                    "candidate_id":candidate.id,
                    "candidate_version":candidate.version,
                    "artifact_sha256":candidate.artifact_sha256,
                    "report_sha256":report_sha256,
                    "evaluator_sha256":evaluator_sha256,
                    "independent_evaluation":false
                }))?,
                created,
            ],
        )?;
        tx.commit()?;
        #[cfg(test)]
        noesis_pair_evaluation_commit_test_barrier()?;
        drop(connection);
        self.noesis_pair_candidate_evaluation(&id)
    }

    pub fn noesis_pair_candidate_evaluation(
        &self,
        evaluation_id: &str,
    ) -> Result<NoesisPairCandidateEvaluation> {
        crate::security::authorize("human-cli", "model.select")?;
        Uuid::parse_str(evaluation_id)?;
        let db = self.lock()?;
        let row: NoesisPairCandidateEvaluation = db
            .query_row(
                &format!(
                    "SELECT {EVALUATION_COLUMNS} FROM noesis_pair_candidate_evaluations WHERE id=?1"
                ),
                [evaluation_id],
                evaluation_from_row,
            )
            .optional()?
            .ok_or_else(|| anyhow::anyhow!("Unknown Noesis pair candidate evaluation"))?;
        let bytes: Vec<u8> = db.query_row(
            "SELECT report_bytes FROM noesis_pair_candidate_evaluations WHERE id=?1",
            [evaluation_id],
            |row| row.get(0),
        )?;
        ensure!(
            bytes.len() as u64 == row.report_bytes && super::sha256(&bytes) == row.report_sha256,
            "Stored Noesis pair evaluation report integrity check failed"
        );
        Ok(row)
    }

    pub fn noesis_pair_candidate_evaluations(
        &self,
        candidate_id: &str,
    ) -> Result<Vec<NoesisPairCandidateEvaluation>> {
        crate::security::authorize("human-cli", "model.select")?;
        Uuid::parse_str(candidate_id)?;
        let rows = {
            let db = self.lock()?;
            let mut statement = db.prepare(&format!(
                "SELECT {EVALUATION_COLUMNS} FROM noesis_pair_candidate_evaluations WHERE candidate_id=?1 ORDER BY created DESC,id DESC LIMIT {MAX_NOESIS_PAIR_EVALUATIONS_PER_CANDIDATE}"
            ))?;
            let rows = statement
                .query_map([candidate_id], evaluation_from_row)?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            rows
        };
        for row in &rows {
            self.noesis_pair_candidate_evaluation(&row.id)?;
        }
        Ok(rows)
    }

    pub fn noesis_pair_candidate_evaluation_report(&self, evaluation_id: &str) -> Result<Vec<u8>> {
        crate::security::authorize("human-cli", "model.select")?;
        Uuid::parse_str(evaluation_id)?;
        let db = self.lock()?;
        let row: (Vec<u8>, String) = db
            .query_row(
                "SELECT report_bytes,report_sha256 FROM noesis_pair_candidate_evaluations WHERE id=?1",
                [evaluation_id],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()?
            .ok_or_else(|| anyhow::anyhow!("Unknown Noesis pair candidate evaluation"))?;
        ensure!(
            !row.0.is_empty()
                && row.0.len() <= MAX_NOESIS_PAIR_EVALUATION_REPORT_BYTES
                && super::sha256(&row.0) == row.1,
            "Stored Noesis pair evaluation report integrity check failed"
        );
        Ok(row.0)
    }

    /// Append an operator-approved current pair pin. Selection is a durable
    /// startup choice; the candidate remains immutable and inactive.
    pub fn select_noesis_pair_candidate(
        &self,
        candidate_id: &str,
        candidate_version: u32,
        artifact_sha256: &str,
        expected_revision: u32,
        human_approve: bool,
        artifact_root: &Path,
    ) -> Result<NoesisPairCandidateSelection> {
        self.select_noesis_pair_candidate_with_gap(
            candidate_id,
            candidate_version,
            artifact_sha256,
            expected_revision,
            human_approve,
            artifact_root,
            None,
        )
    }

    /// Select the exact inactive pair offered for one recorded capability gap.
    #[allow(clippy::too_many_arguments)]
    pub fn select_noesis_pair_candidate_from_gap(
        &self,
        candidate_id: &str,
        candidate_version: u32,
        artifact_sha256: &str,
        expected_revision: u32,
        human_approve: bool,
        artifact_root: &Path,
        task_id: &str,
        gap_event_id: i64,
        gap_checksum: &str,
    ) -> Result<NoesisPairCandidateSelection> {
        crate::security::authorize("human-cli", "candidate.prepare")?;
        Uuid::parse_str(task_id)?;
        ensure!(
            gap_event_id > 0
                && gap_checksum.len() == 64
                && gap_checksum.bytes().all(|byte| byte.is_ascii_hexdigit()),
            "Gap provenance reference is malformed"
        );
        self.select_noesis_pair_candidate_with_gap(
            candidate_id,
            candidate_version,
            artifact_sha256,
            expected_revision,
            human_approve,
            artifact_root,
            Some((task_id, gap_event_id, gap_checksum)),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn select_noesis_pair_candidate_with_gap(
        &self,
        candidate_id: &str,
        candidate_version: u32,
        artifact_sha256: &str,
        expected_revision: u32,
        human_approve: bool,
        artifact_root: &Path,
        gap_reference: Option<(&str, i64, &str)>,
    ) -> Result<NoesisPairCandidateSelection> {
        crate::security::authorize("human-cli", "model.select")?;
        ensure!(human_approve, "Noesis pair selection requires --approve");
        Uuid::parse_str(candidate_id)?;
        let candidate = self.noesis_pair_candidate(candidate_id)?;
        let (job, trainer_sha256, checked_artifact_sha256, contract_sha256, artifact_bytes) =
            pair_job_details(self, &candidate.job_id, artifact_root)?;
        ensure!(
            candidate.state == "inactive"
                && candidate.version == candidate_version
                && candidate.artifact_sha256 == artifact_sha256
                && candidate.spec_sha256 == job.spec_sha256
                && candidate.trainer_sha256 == trainer_sha256
                && candidate.artifact_sha256 == checked_artifact_sha256
                && candidate.pair_contract_sha256 == contract_sha256
                && candidate.artifact_bytes == artifact_bytes,
            "Noesis pair candidate no longer matches its validated training artifact"
        );
        let created = super::now();
        let mut connection = self.lock()?;
        let tx = connection.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        if let Some((task_id, gap_event_id, gap_checksum)) = gap_reference {
            let raw: String = tx.query_row(
                "SELECT e.payload FROM events e JOIN tasks t ON t.id=e.task_id WHERE e.id=?1 AND e.task_id=?2 AND e.kind='capability_gap' AND e.source='praxis'",
                params![gap_event_id, task_id],
                |row| row.get(0),
            )?;
            ensure!(
                super::sha256(raw.as_bytes()) == gap_checksum,
                "Recorded capability gap changed before pair selection"
            );
            let payload = crate::strict_json::value(raw.as_bytes(), 16_000)?;
            let missing = payload["missing"]
                .as_array()
                .ok_or_else(|| anyhow::anyhow!("Recorded capability gap is malformed"))?;
            ensure!(
                missing
                    .iter()
                    .any(|entry| { entry.as_str() == Some(NOESIS_PAIR_CAPABILITY) }),
                "Recorded capability gap does not contain the Solver/Critic pair capability"
            );
        }
        let current: Option<(String, u32)> = tx
            .query_row(
                "SELECT id,revision FROM noesis_pair_candidate_selections ORDER BY revision DESC LIMIT 1",
                [],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()?;
        let (previous_selection_id, current_revision) = match current {
            Some((id, revision)) => (Some(id), revision),
            None => (None, 0),
        };
        ensure!(
            expected_revision == current_revision,
            "Noesis pair selection revision changed"
        );
        let exact_candidate: bool = tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM noesis_pair_candidates WHERE id=?1 AND version=?2 AND artifact_sha256=?3 AND state='inactive')",
            params![candidate.id, candidate.version, candidate.artifact_sha256],
            |row| row.get(0),
        )?;
        ensure!(
            exact_candidate,
            "Noesis pair candidate changed before selection"
        );
        let selection = NoesisPairCandidateSelection {
            id: Uuid::new_v4().to_string(),
            revision: current_revision
                .checked_add(1)
                .filter(|revision| *revision <= 1_000_000)
                .ok_or_else(|| anyhow::anyhow!("Noesis pair selection revision exhausted"))?,
            action: "select".into(),
            candidate_id: candidate.id,
            candidate_version: candidate.version,
            artifact_sha256: candidate.artifact_sha256,
            previous_selection_id,
            rollback_target_selection_id: None,
            created,
        };
        insert_pair_selection(&tx, &selection)?;
        if let Some((task_id, gap_event_id, gap_checksum)) = gap_reference {
            let payload = json!({
                "format_version":1,
                "capability":NOESIS_PAIR_CAPABILITY,
                "gap_event_id":gap_event_id,
                "gap_checksum":gap_checksum,
                "candidate_id":selection.candidate_id,
                "candidate_version":selection.candidate_version,
                "artifact_sha256":selection.artifact_sha256,
                "selection_id":selection.id,
                "selection_revision":selection.revision,
                "verified":false,
                "permissions_granted":false,
                "requires_operator_load":true
            });
            let raw = payload.to_string();
            ensure!(
                raw.len() <= 16_000,
                "Gap selection audit exceeds its byte limit"
            );
            tx.execute(
                "INSERT INTO events(task_id,kind,source,payload,created) VALUES(?1,'noesis_pair_candidate_selected_from_gap','human-cli',?2,?3)",
                params![task_id, raw, created],
            )?;
        }
        tx.commit()?;
        #[cfg(test)]
        noesis_pair_selection_commit_test_barrier()?;
        drop(connection);
        self.noesis_pair_candidate_selection(&selection.id)
    }

    /// Append a new current pin to an earlier exact pair selection.
    pub fn rollback_noesis_pair_candidate_selection(
        &self,
        target_selection_id: &str,
        expected_revision: u32,
        human_approve: bool,
        artifact_root: &Path,
    ) -> Result<NoesisPairCandidateSelection> {
        crate::security::authorize("human-cli", "model.select")?;
        ensure!(human_approve, "Noesis pair rollback requires --approve");
        Uuid::parse_str(target_selection_id)?;
        let target = self.noesis_pair_candidate_selection(target_selection_id)?;
        let candidate = self.noesis_pair_candidate(&target.candidate_id)?;
        let (job, trainer_sha256, checked_artifact_sha256, contract_sha256, artifact_bytes) =
            pair_job_details(self, &candidate.job_id, artifact_root)?;
        ensure!(
            candidate.state == "inactive"
                && candidate.version == target.candidate_version
                && candidate.artifact_sha256 == target.artifact_sha256
                && candidate.spec_sha256 == job.spec_sha256
                && candidate.trainer_sha256 == trainer_sha256
                && candidate.artifact_sha256 == checked_artifact_sha256
                && candidate.pair_contract_sha256 == contract_sha256
                && candidate.artifact_bytes == artifact_bytes,
            "Noesis pair rollback target no longer matches its validated artifact"
        );
        let created = super::now();
        let mut connection = self.lock()?;
        let tx = connection.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let current: Option<(String, u32)> = tx
            .query_row(
                "SELECT id,revision FROM noesis_pair_candidate_selections ORDER BY revision DESC LIMIT 1",
                [],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()?;
        let (previous_selection_id, current_revision) = match current {
            Some((id, revision)) => (Some(id), revision),
            None => (None, 0),
        };
        ensure!(
            expected_revision == current_revision,
            "Noesis pair selection revision changed"
        );
        ensure!(
            target.revision < current_revision,
            "Noesis pair rollback target is not an earlier selection"
        );
        let selection = NoesisPairCandidateSelection {
            id: Uuid::new_v4().to_string(),
            revision: current_revision
                .checked_add(1)
                .filter(|revision| *revision <= 1_000_000)
                .ok_or_else(|| anyhow::anyhow!("Noesis pair selection revision exhausted"))?,
            action: "rollback".into(),
            candidate_id: target.candidate_id,
            candidate_version: target.candidate_version,
            artifact_sha256: target.artifact_sha256,
            previous_selection_id,
            rollback_target_selection_id: Some(target.id),
            created,
        };
        insert_pair_selection(&tx, &selection)?;
        tx.commit()?;
        #[cfg(test)]
        noesis_pair_selection_commit_test_barrier()?;
        drop(connection);
        self.noesis_pair_candidate_selection(&selection.id)
    }

    pub fn current_noesis_pair_candidate_selection(
        &self,
    ) -> Result<Option<NoesisPairCandidateSelection>> {
        crate::security::authorize("human-cli", "model.select")?;
        let db = self.lock()?;
        db.query_row(
            &format!("SELECT {SELECTION_COLUMNS} FROM noesis_pair_candidate_selections ORDER BY revision DESC LIMIT 1"),
            [], selection_from_row,
        ).optional().map_err(Into::into)
    }

    pub fn noesis_pair_candidate_selection_history(
        &self,
    ) -> Result<Vec<NoesisPairCandidateSelection>> {
        crate::security::authorize("human-cli", "model.select")?;
        let db = self.lock()?;
        let mut statement = db.prepare(&format!(
            "SELECT {SELECTION_COLUMNS} FROM noesis_pair_candidate_selections ORDER BY revision LIMIT 1024"
        ))?;
        let rows = statement
            .query_map([], selection_from_row)?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    pub fn noesis_pair_candidate_selection(
        &self,
        selection_id: &str,
    ) -> Result<NoesisPairCandidateSelection> {
        crate::security::authorize("human-cli", "model.select")?;
        Uuid::parse_str(selection_id)?;
        let db = self.lock()?;
        db.query_row(
            &format!(
                "SELECT {SELECTION_COLUMNS} FROM noesis_pair_candidate_selections WHERE id=?1"
            ),
            [selection_id],
            selection_from_row,
        )
        .optional()?
        .ok_or_else(|| anyhow::anyhow!("Unknown Noesis pair selection"))
    }
}

fn insert_pair_selection(
    tx: &rusqlite::Transaction<'_>,
    selection: &NoesisPairCandidateSelection,
) -> Result<()> {
    tx.execute(
        "INSERT INTO noesis_pair_candidate_selections(id,revision,action,candidate_id,candidate_version,artifact_sha256,previous_selection_id,rollback_target_selection_id,created) VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9)",
        params![selection.id, selection.revision, selection.action, selection.candidate_id, selection.candidate_version, selection.artifact_sha256, selection.previous_selection_id, selection.rollback_target_selection_id, selection.created],
    )?;
    Ok(())
}

#[cfg(test)]
fn noesis_pair_registration_commit_test_barrier() -> Result<()> {
    use std::os::unix::fs::OpenOptionsExt;

    let Some(marker) = std::env::var_os("CGF_TEST_NOESIS_PAIR_COMMIT_BARRIER") else {
        return Ok(());
    };
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(marker)?;
    use std::io::Write;
    file.write_all(b"Noesis pair registration committed")?;
    file.sync_all()?;
    loop {
        std::thread::sleep(std::time::Duration::from_secs(60));
    }
}

#[cfg(test)]
fn noesis_pair_evaluation_commit_test_barrier() -> Result<()> {
    use std::os::unix::fs::OpenOptionsExt;

    let Some(marker) = std::env::var_os("CGF_TEST_NOESIS_PAIR_EVALUATION_COMMIT_BARRIER") else {
        return Ok(());
    };
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(marker)?;
    use std::io::Write;
    file.write_all(b"Noesis pair evaluation committed")?;
    file.sync_all()?;
    loop {
        std::thread::sleep(std::time::Duration::from_secs(60));
    }
}

#[cfg(test)]
fn noesis_pair_selection_commit_test_barrier() -> Result<()> {
    use std::os::unix::fs::OpenOptionsExt;

    let Some(marker) = std::env::var_os("CGF_TEST_NOESIS_PAIR_SELECTION_COMMIT_BARRIER") else {
        return Ok(());
    };
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(marker)?;
    use std::io::Write;
    file.write_all(b"Noesis pair selection committed")?;
    file.sync_all()?;
    loop {
        std::thread::sleep(std::time::Duration::from_secs(60));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::sha256;
    use crate::store::training_jobs::{
        TrainingJobSpec, TrainingResult, NOESIS_PAIR_PARAMETER_COUNT,
        NOESIS_PREVIOUS_ROLE_TRAINER_REVISION,
    };
    use cogfabric_jev_model::modular_noesis::{
        encode_artifact_bundle, ModularNoesisManifest, ModularNoesisModel,
    };
    use cogfabric_jev_model::{checkpoint_bytes, cpu_device};
    use std::process::{Command, Stdio};

    fn pair_artifact(
        pair_run_sha256: &str,
        wrong_critic_role: bool,
        wrong_solver_schema: bool,
        bidirectional: bool,
    ) -> Vec<u8> {
        let device = cpu_device();
        let solver = ModularNoesisModel::new(
            NoesisMechanism::Solver,
            crate::verification::maze4x4::OBSERVATION_WIDTH,
            crate::verification::maze4x4::CANDIDATE_WIDTH,
            24,
            12,
            crate::verification::maze4x4::OUTPUT_WIDTH,
            &device,
        )
        .unwrap();
        let critic_mechanism = if wrong_critic_role {
            NoesisMechanism::Explorer
        } else {
            NoesisMechanism::Critic
        };
        let critic = ModularNoesisModel::new(
            critic_mechanism,
            crate::verification::maze4x4::OBSERVATION_WIDTH,
            crate::verification::maze4x4::CANDIDATE_WIDTH,
            24,
            12,
            crate::verification::maze4x4::OUTPUT_WIDTH,
            &device,
        )
        .unwrap();
        let solver_checkpoint = checkpoint_bytes(&solver).unwrap();
        let critic_checkpoint = checkpoint_bytes(&critic).unwrap();
        let mut solver_manifest = ModularNoesisManifest::for_model(
            "pair-test-solver",
            NoesisMechanism::Solver,
            &solver,
            1,
            &solver_checkpoint,
        );
        solver_manifest.task_schema_id = (!wrong_solver_schema).then(|| {
            cogfabric_jev_model::modular_noesis::MODULAR_NOESIS_MAZE4X4_SOLVER_SCHEMA_ID.into()
        });
        let critic_manifest = ModularNoesisManifest::for_model(
            "pair-test-critic",
            critic_mechanism,
            &critic,
            1,
            &critic_checkpoint,
        );
        let contract = if bidirectional {
            ModularNoesisPairContract::solver_critic_bidirectional(
                &solver_manifest,
                &critic_manifest,
                pair_run_sha256,
            )
        } else {
            ModularNoesisPairContract::solver_to_critic(
                &solver_manifest,
                &critic_manifest,
                pair_run_sha256,
            )
        };
        let (contract_json, contract_sha256) = match contract {
            Ok(contract) => (
                contract.to_json_bytes().unwrap(),
                contract.contract_sha256().unwrap(),
            ),
            Err(_) => (b"{}".to_vec(), "0".repeat(64)),
        };
        serde_json::to_vec(&PairArtifactBundle {
            format_version: 1,
            pair_run_sha256: pair_run_sha256.into(),
            solver_artifact_bundle: encode_artifact_bundle(
                &solver_manifest.to_json_bytes().unwrap(),
                &solver_checkpoint,
            )
            .unwrap(),
            critic_artifact_bundle: encode_artifact_bundle(
                &critic_manifest.to_json_bytes().unwrap(),
                &critic_checkpoint,
            )
            .unwrap(),
            pair_contract_json: contract_json,
            pair_contract_sha256: contract_sha256,
        })
        .unwrap()
    }

    fn completed_pair_job(
        wrong_critic_role: bool,
        wrong_solver_schema: bool,
        legacy: bool,
    ) -> (Store, TrainingJob, std::path::PathBuf) {
        completed_pair_job_with_storage(wrong_critic_role, wrong_solver_schema, legacy, false)
    }

    fn completed_pair_job_on_disk(
        wrong_critic_role: bool,
        wrong_solver_schema: bool,
        legacy: bool,
    ) -> (Store, TrainingJob, std::path::PathBuf) {
        completed_pair_job_with_storage(wrong_critic_role, wrong_solver_schema, legacy, true)
    }

    fn completed_pair_job_with_storage(
        wrong_critic_role: bool,
        wrong_solver_schema: bool,
        legacy: bool,
        on_disk: bool,
    ) -> (Store, TrainingJob, std::path::PathBuf) {
        let root = std::env::temp_dir().join(format!("cgf-pair-candidate-{}", Uuid::new_v4()));
        use std::os::unix::fs::DirBuilderExt;
        std::fs::DirBuilder::new()
            .mode(0o700)
            .recursive(true)
            .create(&root)
            .unwrap();
        let store = if on_disk {
            Store::open(&root.join("fabric.sqlite3")).unwrap()
        } else {
            Store::in_memory().unwrap()
        };
        let runner_root = root.join("runners");
        let artifact_root = root.join("artifacts");
        std::fs::DirBuilder::new()
            .mode(0o700)
            .recursive(true)
            .create(&runner_root)
            .unwrap();
        std::fs::DirBuilder::new()
            .mode(0o700)
            .recursive(true)
            .create(&artifact_root)
            .unwrap();
        let runner = store
            .register_training_runner(
                NOESIS_ROLE_TRAINER_ID,
                if legacy {
                    NOESIS_PREVIOUS_ROLE_TRAINER_REVISION
                } else {
                    NOESIS_ROLE_TRAINER_REVISION
                },
                b"\x7fELF-reviewed-pair-runner",
                &runner_root,
            )
            .unwrap();
        let pair_run_sha256 = sha256(b"pair-run");
        let teacher_sha256 = sha256(b"teacher");
        let trainer_revision = if legacy {
            NOESIS_PREVIOUS_ROLE_TRAINER_REVISION
        } else {
            NOESIS_ROLE_TRAINER_REVISION
        };
        let job = store
            .create_training_job(TrainingJobSpec {
                format_version: 2,
                capability: NOESIS_PAIR_CAPABILITY.into(),
                role: "solver_critic_pair".into(),
                architecture_id: NOESIS_ROLE_ARCHITECTURE_ID.into(),
                architecture_revision: "2".into(),
                trainer_id: NOESIS_ROLE_TRAINER_ID.into(),
                trainer_revision: trainer_revision.into(),
                trainer_config: Some(TrainingJobConfig::NoesisSolverCriticPair {
                    train_instances: 8,
                    validation_instances: 4,
                    test_instances: 4,
                    learning_rate_micros: 1_000,
                    pair_run_sha256: pair_run_sha256.clone(),
                    teacher_model_sha256: teacher_sha256.clone(),
                }),
                dataset_sha256: sha256(b"dataset"),
                train_split_sha256: sha256(b"train"),
                validation_split_sha256: sha256(b"validation"),
                test_split_sha256: sha256(b"test"),
                source: "fixture".into(),
                license: "CC0".into(),
                seed: 7,
                max_epochs: 1,
                max_updates: 24,
                max_trainable_parameters: NOESIS_PAIR_PARAMETER_COUNT,
                max_wall_seconds: 30,
                max_cuda_vram_bytes: 0,
            })
            .unwrap();
        let running = store
            .start_training_job_with_runner(&job.id, job.revision, &runner.sha256)
            .unwrap();
        let artifact = pair_artifact(
            &pair_run_sha256,
            wrong_critic_role,
            wrong_solver_schema,
            !legacy,
        );
        let pair_communication = json!({
            "format_version":if legacy { 1 } else { 2 },
            "direction":if legacy { "solver_to_critic" } else { "solver_critic_bidirectional" },
            "message_schema_id":if legacy {
                cogfabric_jev_model::modular_noesis::MODULAR_NOESIS_PAIR_SCHEMA_ID
            } else {
                cogfabric_jev_model::modular_noesis::MODULAR_NOESIS_BIDIRECTIONAL_PAIR_SCHEMA_ID
            },
            "message_width":12,
            "pair_training_run_sha256":pair_run_sha256,
            "train_candidate_pool_sha256":sha256(b"train-pool"),
            "validation_candidate_pool_sha256":sha256(b"validation-pool"),
            "test_candidate_pool_sha256":sha256(b"test-pool"),
            "test":[
                {"condition":"learned","cases":4,"selected_success_rate":0.25},
                {"condition":"zero","cases":4,"selected_success_rate":0.25},
                {"condition":"shuffled_next_case","cases":4,"selected_success_rate":0.25},
                {"condition":"feedback_learned","cases":4,"selected_success_rate":0.25},
                {"condition":"feedback_zero","cases":4,"selected_success_rate":0.25},
                {"condition":"feedback_shuffled_next_case","cases":4,"selected_success_rate":0.25}
            ]
        });
        let legacy_ablations = Value::Array(
            pair_communication["test"]
                .as_array()
                .unwrap()
                .iter()
                .take(3)
                .cloned()
                .collect(),
        );
        let evaluation = if legacy {
            json!({
                "evaluator_id":"noesis_roles.paired_test_ablation.v1",
                "held_out_examples":4,
                "metric_name":"learned_message_selected_success_rate",
                "metric_value":0.25,
                "experiment":"jev_modular_noesis_solver_critic_pair_v1",
                "selected_role":"solver_critic_pair",
                "pair_run_sha256":pair_run_sha256,
                "evaluator_independent":false,
                "trainer_sha256":runner.sha256,
                "optimizer_updates":24,
                "dataset_identity":{
                    "role":"solver_critic_pair","seed":7,"dataset_sha256":sha256(b"dataset"),
                    "train_split_sha256":sha256(b"train"),
                    "validation_split_sha256":sha256(b"validation"),
                    "test_split_sha256":sha256(b"test"),"teacher_model_sha256":teacher_sha256
                },
                "message_ablations":legacy_ablations
            })
        } else {
            json!({
                "evaluator_id":"noesis_roles.paired_test_ablation.v1",
                "held_out_examples":4,
                "metric_name":"learned_message_selected_success_rate",
                "metric_value":0.25,
                "experiment":"jev_modular_noesis_solver_critic_pair_v1",
                "selected_role":"solver_critic_pair",
                "pair_run_sha256":pair_run_sha256,
                "evaluator_independent":false,
                "trainer_sha256":runner.sha256,
                "optimizer_updates":24,
                "dataset_identity":{
                    "role":"solver_critic_pair","seed":7,"dataset_sha256":sha256(b"dataset"),
                    "train_split_sha256":sha256(b"train"),
                    "validation_split_sha256":sha256(b"validation"),
                    "test_split_sha256":sha256(b"test"),"teacher_model_sha256":teacher_sha256
                },
                "pair_communication":[pair_communication]
            })
        };
        let evaluation = serde_json::to_vec(&evaluation).unwrap();
        let result = TrainingResult {
            artifact_sha256: sha256(&artifact),
            artifact_bytes: artifact.len() as u64,
            evaluation_sha256: sha256(&evaluation),
            evaluation_bytes: evaluation.len() as u64,
            evaluator_id: "noesis_roles.paired_test_ablation.v1".into(),
            held_out_examples: 4,
            metric_name: "learned_message_selected_success_rate".into(),
            metric_value: 0.25,
        };
        let completed = store
            .finish_executed_training_job(
                &job.id,
                running.revision,
                result,
                &artifact,
                &evaluation,
                &artifact_root,
            )
            .unwrap();
        (store, completed, artifact_root)
    }

    fn pair_evaluation_report(
        store: &Store,
        candidate: &NoesisPairCandidate,
        artifact_root: &Path,
        evaluator_bytes: &[u8],
    ) -> Vec<u8> {
        let artifacts = store
            .noesis_pair_candidate_artifacts(
                &candidate.id,
                candidate.version,
                &candidate.artifact_sha256,
                artifact_root,
            )
            .unwrap();
        let bundle =
            validate_candidate_artifact_bundle(candidate, &artifacts.artifact_bundle).unwrap();
        let bidirectional = ModularNoesisPairContract::from_json_bytes(&bundle.pair_contract_json)
            .unwrap()
            .direction
            == cogfabric_jev_model::modular_noesis::NoesisMessageDirection::SolverCriticBidirectional;
        let (solver_manifest_bytes, solver_checkpoint_bytes) =
            decode_artifact_bundle(&bundle.solver_artifact_bundle).unwrap();
        let (critic_manifest_bytes, critic_checkpoint_bytes) =
            decode_artifact_bundle(&bundle.critic_artifact_bundle).unwrap();
        let solver =
            LoadedModularNoesis::load_bytes_flex(&solver_manifest_bytes, &solver_checkpoint_bytes)
                .unwrap();
        let critic =
            LoadedModularNoesis::load_bytes_flex(&critic_manifest_bytes, &critic_checkpoint_bytes)
                .unwrap();
        let report = PairEvaluationReport {
            format_version: if bidirectional { 2 } else { 1 },
            evaluator_id: "jev_lab.noesis_solver_critic_pair_evaluator".into(),
            evaluator_revision: if bidirectional { "0.1.6" } else { "0.1.5" }.into(),
            evaluator_sha256: sha256(evaluator_bytes),
            evaluator_execution: "standalone Rust CLI binary".into(),
            pair_bundle_sha256: candidate.artifact_sha256.clone(),
            pair_run_sha256: candidate.pair_run_sha256.clone(),
            pair_contract_sha256: candidate.pair_contract_sha256.clone(),
            pair_contract_schema: if bidirectional {
                cogfabric_jev_model::modular_noesis::MODULAR_NOESIS_BIDIRECTIONAL_PAIR_SCHEMA_ID
                    .into()
            } else {
                cogfabric_jev_model::modular_noesis::MODULAR_NOESIS_PAIR_SCHEMA_ID.into()
            },
            architecture_id: cogfabric_jev_model::modular_noesis::MODULAR_NOESIS_ARCHITECTURE_ID
                .into(),
            architecture_revision: "2".into(),
            solver_artifact_sha256: solver.artifact_id().into(),
            critic_artifact_sha256: critic.artifact_id().into(),
            snapshot_sha256: sha256(b"pair-eval-snapshot"),
            snapshot_split: "held_out_test".into(),
            snapshot_generator_id: "jev_lab.noesis_solver_snapshot".into(),
            snapshot_generator_revision: "1".into(),
            cases: 2,
            learned_critic_accepts: 1,
            learned_verified_routes: 1,
            zero_message_critic_accepts: 2,
            zero_message_verified_routes: 1,
            learned_verified_route_rate: 0.5,
            zero_message_verified_route_rate: 0.5,
            metric_name: "verified_shortest_route_rate_after_critic_acceptance".into(),
            independent_evaluation: false,
            independence_limit: "Separate process; semantic independence is unproven.".into(),
            inference_steps_per_role: 3,
            inference_calls_by_role: bidirectional.then_some(InferenceCallsByRole {
                solver: 4,
                critic: 2,
            }),
            feedback_message_shuffle: bidirectional.then(|| "next_case_cyclic".into()),
            feedback_summary: bidirectional.then_some(PairFeedbackSummary {
                learned_verified_routes: 1,
                zero_message_verified_routes: 1,
                shuffled_message_verified_routes: 0,
                learned_verified_route_rate: 0.5,
                zero_message_verified_route_rate: 0.5,
                shuffled_message_verified_route_rate: 0.0,
            }),
            case_scores: vec![
                PairEvaluationCaseScore {
                    case_id: "heldout-1".into(),
                    candidate_sha256: sha256(b"route-1"),
                    solver_reached_goal: true,
                    learned_critic_class: 4,
                    learned_critic_accepted: true,
                    learned_verified: true,
                    zero_message_critic_class: 4,
                    zero_message_critic_accepted: true,
                    zero_message_verified: true,
                    feedback: bidirectional.then_some(PairFeedbackCaseScore {
                        learned_candidate_sha256: sha256(b"feedback-learned-1"),
                        learned_reached_goal: true,
                        learned_verified: true,
                        zero_message_candidate_sha256: sha256(b"feedback-zero-1"),
                        zero_message_reached_goal: true,
                        zero_message_verified: true,
                        shuffled_message_candidate_sha256: sha256(b"feedback-shuffled-1"),
                        shuffled_message_reached_goal: false,
                        shuffled_message_verified: false,
                    }),
                },
                PairEvaluationCaseScore {
                    case_id: "heldout-2".into(),
                    candidate_sha256: sha256(b"route-2"),
                    solver_reached_goal: false,
                    learned_critic_class: 2,
                    learned_critic_accepted: false,
                    learned_verified: false,
                    zero_message_critic_class: 4,
                    zero_message_critic_accepted: true,
                    zero_message_verified: false,
                    feedback: bidirectional.then_some(PairFeedbackCaseScore {
                        learned_candidate_sha256: sha256(b"feedback-learned-2"),
                        learned_reached_goal: false,
                        learned_verified: false,
                        zero_message_candidate_sha256: sha256(b"feedback-zero-2"),
                        zero_message_reached_goal: false,
                        zero_message_verified: false,
                        shuffled_message_candidate_sha256: sha256(b"feedback-shuffled-2"),
                        shuffled_message_reached_goal: false,
                        shuffled_message_verified: false,
                    }),
                },
            ],
        };
        serde_json::to_vec(&report).unwrap()
    }

    #[test]
    fn legacy_one_way_pair_job_and_message_ablations_remain_registerable() {
        let (store, job, artifact_root) = completed_pair_job(false, false, true);
        let candidate = store
            .register_noesis_pair_candidate(&job.id, &artifact_root)
            .unwrap();
        assert_eq!(
            job.spec.trainer_revision,
            NOESIS_PREVIOUS_ROLE_TRAINER_REVISION
        );
        assert_eq!(candidate.state, "inactive");
        assert_eq!(
            ModularNoesisPairContract::from_json_bytes(
                &validate_bundle(
                    &store
                        .read_training_job_blob(&job, "artifact", &artifact_root)
                        .unwrap(),
                    &candidate.pair_run_sha256,
                )
                .unwrap()
                .pair_contract_json
            )
            .unwrap()
            .direction,
            cogfabric_jev_model::modular_noesis::NoesisMessageDirection::SolverToCritic
        );
    }

    #[test]
    fn pair_candidate_registration_is_atomic_inactive_and_pinned_to_one_completed_job() {
        const CHILD_DB: &str = "CGF_TEST_NOESIS_PAIR_CHILD_DB";
        const CHILD_JOB: &str = "CGF_TEST_NOESIS_PAIR_CHILD_JOB";
        const CHILD_ROOT: &str = "CGF_TEST_NOESIS_PAIR_CHILD_ROOT";
        const BARRIER: &str = "CGF_TEST_NOESIS_PAIR_COMMIT_BARRIER";

        if let Some(database) = std::env::var_os(CHILD_DB) {
            let job_id = std::env::var(CHILD_JOB).unwrap();
            let artifact_root = std::path::PathBuf::from(std::env::var_os(CHILD_ROOT).unwrap());
            let store = Store::open(&std::path::PathBuf::from(database)).unwrap();
            store
                .register_noesis_pair_candidate(&job_id, &artifact_root)
                .unwrap();
            panic!("Noesis pair registration commit barrier did not stop the child");
        }

        let (store, job, artifact_root) = completed_pair_job_on_disk(false, false, false);
        let database = artifact_root.parent().unwrap().join("fabric.sqlite3");
        drop(store);
        let marker = artifact_root
            .parent()
            .unwrap()
            .join("pair-registration-committed");
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args([
                "pair_candidate_registration_is_atomic_inactive_and_pinned_to_one_completed_job",
                "--nocapture",
            ])
            .env(CHILD_DB, &database)
            .env(CHILD_JOB, &job.id)
            .env(CHILD_ROOT, &artifact_root)
            .env(BARRIER, &marker)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        loop {
            match child.try_wait() {
                Ok(None) if marker.exists() => break,
                Ok(None) if std::time::Instant::now() < deadline => {
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                Ok(None) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    panic!("timed out waiting for committed pair registration");
                }
                Ok(Some(status)) => {
                    panic!("pair candidate child exited before commit barrier: {status}")
                }
                Err(error) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    panic!("failed to inspect pair candidate child: {error}");
                }
            }
        }
        child.kill().unwrap();
        assert!(!child.wait().unwrap().success());

        let store = Store::open(&database).unwrap();
        let committed = store.noesis_pair_candidates().unwrap();
        assert_eq!(committed.len(), 1);
        assert_eq!(committed[0].state, "inactive");
        let registration_events: u64 = store
            .lock()
            .unwrap()
            .query_row(
                "SELECT count(*) FROM noesis_pair_candidate_events WHERE candidate_id=?1 AND kind='registered_inactive'",
                [&committed[0].id],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(registration_events, 1);
        let candidate = store
            .register_noesis_pair_candidate(&job.id, &artifact_root)
            .unwrap();
        assert_eq!(candidate.id, committed[0].id);
        assert_eq!(candidate.state, "inactive");
        assert_eq!(candidate.version, 1);
        assert_eq!(candidate.job_id, job.id);
        assert_eq!(
            candidate.artifact_sha256,
            sha256(
                &store
                    .read_training_job_blob(&job, "artifact", &artifact_root)
                    .unwrap()
            )
        );
        assert_eq!(
            candidate.pair_run_sha256,
            match job.spec.trainer_config.as_ref().unwrap() {
                TrainingJobConfig::NoesisSolverCriticPair {
                    pair_run_sha256, ..
                } => pair_run_sha256.clone(),
                _ => unreachable!(),
            }
        );
        assert_eq!(
            store.noesis_pair_candidates().unwrap(),
            vec![candidate.clone()]
        );
        assert!(store
            .lock()
            .unwrap()
            .execute(
                "UPDATE noesis_pair_candidates SET state='active' WHERE id=?1",
                [&candidate.id],
            )
            .is_err());
        assert!(store
            .lock()
            .unwrap()
            .execute(
                "DELETE FROM noesis_pair_candidates WHERE id=?1",
                [&candidate.id],
            )
            .is_err());
        let retried = store
            .register_noesis_pair_candidate(&job.id, &artifact_root)
            .unwrap();
        assert_eq!(retried, candidate);
        let registration_events: u64 = store
            .lock()
            .unwrap()
            .query_row(
                "SELECT count(*) FROM noesis_pair_candidate_events WHERE candidate_id=?1 AND kind='registered_inactive'",
                [&candidate.id],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(registration_events, 1);
        std::fs::remove_dir_all(artifact_root.parent().unwrap()).unwrap();
    }

    fn kill_after_pair_selection_commit(
        database: &Path,
        candidate: &NoesisPairCandidate,
        artifact_root: &Path,
        action: &str,
        rollback_target: Option<&str>,
        marker: &Path,
    ) {
        const CHILD_DB: &str = "CGF_TEST_PAIR_SELECTION_CHILD_DB";
        const CHILD_ID: &str = "CGF_TEST_PAIR_SELECTION_CHILD_ID";
        const CHILD_VERSION: &str = "CGF_TEST_PAIR_SELECTION_CHILD_VERSION";
        const CHILD_ARTIFACT: &str = "CGF_TEST_PAIR_SELECTION_CHILD_ARTIFACT";
        const CHILD_ROOT: &str = "CGF_TEST_PAIR_SELECTION_CHILD_ROOT";
        const CHILD_ACTION: &str = "CGF_TEST_PAIR_SELECTION_CHILD_ACTION";
        const CHILD_TARGET: &str = "CGF_TEST_PAIR_SELECTION_CHILD_TARGET";
        const BARRIER: &str = "CGF_TEST_NOESIS_PAIR_SELECTION_COMMIT_BARRIER";

        let mut command = Command::new(std::env::current_exe().unwrap());
        command
            .args([
                "pair_selection_and_rollback_survive_process_death",
                "--nocapture",
            ])
            .env(CHILD_DB, database)
            .env(CHILD_ID, &candidate.id)
            .env(CHILD_VERSION, candidate.version.to_string())
            .env(CHILD_ARTIFACT, &candidate.artifact_sha256)
            .env(CHILD_ROOT, artifact_root)
            .env(CHILD_ACTION, action)
            .env(BARRIER, marker)
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        if let Some(target) = rollback_target {
            command.env(CHILD_TARGET, target);
        }
        let mut child = command.spawn().unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        loop {
            match child.try_wait() {
                Ok(None) if marker.exists() => break,
                Ok(None) if std::time::Instant::now() < deadline => {
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                Ok(None) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    panic!("timed out waiting for committed pair {action}");
                }
                Ok(Some(status)) => {
                    panic!("pair {action} child exited before commit barrier: {status}")
                }
                Err(error) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    panic!("failed to inspect pair {action} child: {error}");
                }
            }
        }
        child.kill().unwrap();
        assert!(!child.wait().unwrap().success());
    }

    #[test]
    fn pair_selection_and_rollback_survive_process_death() {
        const CHILD_DB: &str = "CGF_TEST_PAIR_SELECTION_CHILD_DB";
        const CHILD_ID: &str = "CGF_TEST_PAIR_SELECTION_CHILD_ID";
        const CHILD_VERSION: &str = "CGF_TEST_PAIR_SELECTION_CHILD_VERSION";
        const CHILD_ARTIFACT: &str = "CGF_TEST_PAIR_SELECTION_CHILD_ARTIFACT";
        const CHILD_ROOT: &str = "CGF_TEST_PAIR_SELECTION_CHILD_ROOT";
        const CHILD_ACTION: &str = "CGF_TEST_PAIR_SELECTION_CHILD_ACTION";
        const CHILD_TARGET: &str = "CGF_TEST_PAIR_SELECTION_CHILD_TARGET";

        if let Some(database) = std::env::var_os(CHILD_DB) {
            let candidate_id = std::env::var(CHILD_ID).unwrap();
            let version = std::env::var(CHILD_VERSION).unwrap().parse().unwrap();
            let artifact_sha256 = std::env::var(CHILD_ARTIFACT).unwrap();
            let artifact_root = std::path::PathBuf::from(std::env::var_os(CHILD_ROOT).unwrap());
            let store = Store::open(&std::path::PathBuf::from(database)).unwrap();
            match std::env::var(CHILD_ACTION).unwrap().as_str() {
                "select" => {
                    store
                        .select_noesis_pair_candidate(
                            &candidate_id,
                            version,
                            &artifact_sha256,
                            0,
                            true,
                            &artifact_root,
                        )
                        .unwrap();
                }
                "rollback" => {
                    let target = std::env::var(CHILD_TARGET).unwrap();
                    store
                        .rollback_noesis_pair_candidate_selection(&target, 2, true, &artifact_root)
                        .unwrap();
                }
                other => panic!("unknown pair selection child action: {other}"),
            }
            panic!("pair selection commit barrier did not stop the child");
        }

        let (store, job, artifact_root) = completed_pair_job_on_disk(false, false, false);
        let candidate = store
            .register_noesis_pair_candidate(&job.id, &artifact_root)
            .unwrap();
        let database = artifact_root.parent().unwrap().join("fabric.sqlite3");
        drop(store);

        let select_marker = artifact_root
            .parent()
            .unwrap()
            .join("pair-selection-committed");
        kill_after_pair_selection_commit(
            &database,
            &candidate,
            &artifact_root,
            "select",
            None,
            &select_marker,
        );
        let store = Store::open(&database).unwrap();
        let first = store
            .current_noesis_pair_candidate_selection()
            .unwrap()
            .unwrap();
        assert_eq!(first.revision, 1);
        assert_eq!(first.action, "select");
        assert!(store
            .select_noesis_pair_candidate(
                &candidate.id,
                candidate.version,
                &candidate.artifact_sha256,
                0,
                true,
                &artifact_root,
            )
            .is_err());
        assert_eq!(
            store
                .noesis_pair_candidate_selection_history()
                .unwrap()
                .len(),
            1
        );
        let second = store
            .select_noesis_pair_candidate(
                &candidate.id,
                candidate.version,
                &candidate.artifact_sha256,
                1,
                true,
                &artifact_root,
            )
            .unwrap();
        assert_eq!(second.revision, 2);
        drop(store);

        let rollback_marker = artifact_root
            .parent()
            .unwrap()
            .join("pair-rollback-committed");
        kill_after_pair_selection_commit(
            &database,
            &candidate,
            &artifact_root,
            "rollback",
            Some(&first.id),
            &rollback_marker,
        );
        let store = Store::open(&database).unwrap();
        let history = store.noesis_pair_candidate_selection_history().unwrap();
        assert_eq!(history.len(), 3);
        let rollback = history.last().unwrap();
        assert_eq!(rollback.revision, 3);
        assert_eq!(rollback.action, "rollback");
        assert_eq!(
            rollback.rollback_target_selection_id.as_deref(),
            Some(first.id.as_str())
        );
        assert!(store
            .rollback_noesis_pair_candidate_selection(&first.id, 2, true, &artifact_root)
            .is_err());
        assert_eq!(
            store
                .noesis_pair_candidate_selection_history()
                .unwrap()
                .len(),
            3
        );
        drop(store);
        std::fs::remove_dir_all(artifact_root.parent().unwrap()).unwrap();
    }

    #[test]
    fn pair_evaluation_ledger_binds_report_and_is_provenance_only() {
        const CHILD_DB: &str = "CGF_TEST_NOESIS_PAIR_EVAL_CHILD_DB";
        const CHILD_ID: &str = "CGF_TEST_NOESIS_PAIR_EVAL_CHILD_ID";
        const CHILD_ROOT: &str = "CGF_TEST_NOESIS_PAIR_EVAL_CHILD_ROOT";
        const CHILD_REPORT: &str = "CGF_TEST_NOESIS_PAIR_EVAL_CHILD_REPORT";
        const BARRIER: &str = "CGF_TEST_NOESIS_PAIR_EVALUATION_COMMIT_BARRIER";
        let evaluator_bytes = b"reviewed-pair-evaluator-executable";

        if let Some(database) = std::env::var_os(CHILD_DB) {
            let candidate_id = std::env::var(CHILD_ID).unwrap();
            let artifact_root = std::path::PathBuf::from(std::env::var_os(CHILD_ROOT).unwrap());
            let report_bytes = std::fs::read(std::env::var_os(CHILD_REPORT).unwrap()).unwrap();
            let store = Store::open(&std::path::PathBuf::from(database)).unwrap();
            store
                .record_noesis_pair_candidate_evaluation(
                    &candidate_id,
                    &report_bytes,
                    evaluator_bytes,
                    true,
                    &artifact_root,
                )
                .unwrap();
            panic!("Noesis pair evaluation commit barrier did not stop the child");
        }

        let (store, job, artifact_root) = completed_pair_job_on_disk(false, false, false);
        let candidate = store
            .register_noesis_pair_candidate(&job.id, &artifact_root)
            .unwrap();
        let report_bytes =
            pair_evaluation_report(&store, &candidate, &artifact_root, evaluator_bytes);
        let report_path = artifact_root
            .parent()
            .unwrap()
            .join("pair-evaluation-report.json");
        std::fs::write(&report_path, &report_bytes).unwrap();
        let database = artifact_root.parent().unwrap().join("fabric.sqlite3");
        drop(store);
        let marker = artifact_root
            .parent()
            .unwrap()
            .join("pair-evaluation-committed");
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args([
                "pair_evaluation_ledger_binds_report_and_is_provenance_only",
                "--nocapture",
            ])
            .env(CHILD_DB, &database)
            .env(CHILD_ID, &candidate.id)
            .env(CHILD_ROOT, &artifact_root)
            .env(CHILD_REPORT, &report_path)
            .env(BARRIER, &marker)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        loop {
            match child.try_wait() {
                Ok(None) if marker.exists() => break,
                Ok(None) if std::time::Instant::now() < deadline => {
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                Ok(None) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    panic!("timed out waiting for committed pair evaluation");
                }
                Ok(Some(status)) => {
                    panic!("pair evaluation child exited before commit barrier: {status}")
                }
                Err(error) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    panic!("failed to inspect pair evaluation child: {error}");
                }
            }
        }
        child.kill().unwrap();
        assert!(!child.wait().unwrap().success());

        let store = Store::open(&database).unwrap();
        let committed = store
            .noesis_pair_candidate_evaluations(&candidate.id)
            .unwrap();
        assert_eq!(committed.len(), 1);
        let event_count: u64 = store
            .lock()
            .unwrap()
            .query_row(
                "SELECT count(*) FROM noesis_pair_candidate_evaluation_events WHERE evaluation_id=?1 AND kind='pair_evaluation_recorded'",
                [&committed[0].id],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(event_count, 1);
        let evaluation = store
            .record_noesis_pair_candidate_evaluation(
                &candidate.id,
                &report_bytes,
                evaluator_bytes,
                true,
                &artifact_root,
            )
            .unwrap();
        assert_eq!(evaluation.id, committed[0].id);
        assert_eq!(
            store
                .noesis_pair_candidate_evaluations(&candidate.id)
                .unwrap()
                .len(),
            1
        );
        assert_eq!(evaluation.candidate_id, candidate.id);
        assert_eq!(evaluation.candidate_version, candidate.version);
        assert_eq!(evaluation.artifact_sha256, candidate.artifact_sha256);
        assert_eq!(
            evaluation.pair_contract_sha256,
            candidate.pair_contract_sha256
        );
        assert_eq!(evaluation.learned_verified_routes, 1);
        assert_eq!(evaluation.zero_message_critic_accepts, 2);
        assert!(!evaluation.independent_evaluation);
        assert_eq!(evaluation.report_sha256, sha256(&report_bytes));
        assert_eq!(
            store
                .noesis_pair_candidate_evaluation_report(&evaluation.id)
                .unwrap(),
            report_bytes
        );
        assert_eq!(
            store
                .noesis_pair_candidate_evaluations(&candidate.id)
                .unwrap(),
            vec![evaluation.clone()]
        );
        let replayed = store
            .record_noesis_pair_candidate_evaluation(
                &candidate.id,
                &report_bytes,
                evaluator_bytes,
                true,
                &artifact_root,
            )
            .unwrap();
        assert_eq!(replayed, evaluation);
        assert!(store
            .lock()
            .unwrap()
            .execute(
                "UPDATE noesis_pair_candidate_evaluations SET independent_evaluation=1 WHERE id=?1",
                [&evaluation.id],
            )
            .is_err());
        assert!(store
            .lock()
            .unwrap()
            .execute(
                "DELETE FROM noesis_pair_candidate_evaluations WHERE id=?1",
                [&evaluation.id],
            )
            .is_err());
        assert!(store
            .lock()
            .unwrap()
            .execute(
                "UPDATE noesis_pair_candidate_evaluation_events SET kind='other' WHERE evaluation_id=?1",
                [&evaluation.id],
            )
            .is_err());
        assert!(store
            .lock()
            .unwrap()
            .execute(
                "DELETE FROM noesis_pair_candidate_evaluation_events WHERE evaluation_id=?1",
                [&evaluation.id],
            )
            .is_err());
        let selected = store
            .select_noesis_pair_candidate(
                &candidate.id,
                candidate.version,
                &candidate.artifact_sha256,
                0,
                true,
                &artifact_root,
            )
            .unwrap();
        assert_eq!(selected.candidate_id, candidate.id);
        store
            .lock()
            .unwrap()
            .execute_batch("DROP TRIGGER noesis_pair_candidate_evaluations_no_update")
            .unwrap();
        store
            .lock()
            .unwrap()
            .execute(
                "UPDATE noesis_pair_candidate_evaluations SET report_bytes=x'7b7d' WHERE id=?1",
                [&evaluation.id],
            )
            .unwrap();
        assert!(store
            .noesis_pair_candidate_evaluation(&evaluation.id)
            .is_err());
        assert!(store
            .noesis_pair_candidate_evaluation_report(&evaluation.id)
            .is_err());
        std::fs::remove_dir_all(artifact_root.parent().unwrap()).unwrap();
    }

    #[test]
    fn legacy_one_way_pair_evaluation_report_remains_recordable() {
        let (store, job, artifact_root) = completed_pair_job(false, false, true);
        let candidate = store
            .register_noesis_pair_candidate(&job.id, &artifact_root)
            .unwrap();
        let evaluator_bytes = b"legacy-pair-evaluator-executable";
        let report = pair_evaluation_report(&store, &candidate, &artifact_root, evaluator_bytes);
        let evaluation = store
            .record_noesis_pair_candidate_evaluation(
                &candidate.id,
                &report,
                evaluator_bytes,
                true,
                &artifact_root,
            )
            .unwrap();
        assert_eq!(evaluation.evaluator_revision, "0.1.5");
        assert!(!evaluation.independent_evaluation);
        assert_eq!(evaluation.report_sha256, sha256(&report));
        std::fs::remove_dir_all(artifact_root.parent().unwrap()).unwrap();
    }

    #[test]
    fn pair_evaluation_ledger_rejects_unapproved_mismatched_and_malformed_reports() {
        let (store, job, artifact_root) = completed_pair_job(false, false, false);
        let candidate = store
            .register_noesis_pair_candidate(&job.id, &artifact_root)
            .unwrap();
        let evaluator_bytes = b"reviewed-pair-evaluator-executable";
        let valid_report =
            pair_evaluation_report(&store, &candidate, &artifact_root, evaluator_bytes);
        assert!(store
            .record_noesis_pair_candidate_evaluation(
                &candidate.id,
                &valid_report,
                b"different-evaluator",
                true,
                &artifact_root,
            )
            .is_err());
        assert!(store
            .record_noesis_pair_candidate_evaluation(
                &candidate.id,
                &valid_report,
                evaluator_bytes,
                false,
                &artifact_root,
            )
            .is_err());

        let mut wrong_candidate = serde_json::from_slice::<Value>(&valid_report).unwrap();
        wrong_candidate["pair_contract_sha256"] = json!(sha256(b"wrong-contract"));
        let wrong_candidate = serde_json::to_vec(&wrong_candidate).unwrap();
        assert!(store
            .record_noesis_pair_candidate_evaluation(
                &candidate.id,
                &wrong_candidate,
                evaluator_bytes,
                true,
                &artifact_root,
            )
            .is_err());

        let mut inconsistent = serde_json::from_slice::<Value>(&valid_report).unwrap();
        inconsistent["learned_verified_route_rate"] = json!(1.0);
        let inconsistent = serde_json::to_vec(&inconsistent).unwrap();
        assert!(store
            .record_noesis_pair_candidate_evaluation(
                &candidate.id,
                &inconsistent,
                evaluator_bytes,
                true,
                &artifact_root,
            )
            .is_err());

        let mut inconsistent_feedback = serde_json::from_slice::<Value>(&valid_report).unwrap();
        inconsistent_feedback["feedback_summary"]["learned_verified_routes"] = json!(2);
        let inconsistent_feedback = serde_json::to_vec(&inconsistent_feedback).unwrap();
        assert!(store
            .record_noesis_pair_candidate_evaluation(
                &candidate.id,
                &inconsistent_feedback,
                evaluator_bytes,
                true,
                &artifact_root,
            )
            .is_err());

        let mut invalid_feedback_case = serde_json::from_slice::<Value>(&valid_report).unwrap();
        invalid_feedback_case["case_scores"][0]["feedback"]["learned_verified"] = json!(true);
        invalid_feedback_case["case_scores"][0]["feedback"]["learned_reached_goal"] = json!(false);
        let invalid_feedback_case = serde_json::to_vec(&invalid_feedback_case).unwrap();
        assert!(store
            .record_noesis_pair_candidate_evaluation(
                &candidate.id,
                &invalid_feedback_case,
                evaluator_bytes,
                true,
                &artifact_root,
            )
            .is_err());

        let mut unknown = serde_json::from_slice::<Value>(&valid_report).unwrap();
        unknown["approved"] = json!(true);
        let unknown = serde_json::to_vec(&unknown).unwrap();
        assert!(store
            .record_noesis_pair_candidate_evaluation(
                &candidate.id,
                &unknown,
                evaluator_bytes,
                true,
                &artifact_root,
            )
            .is_err());
        assert!(store
            .noesis_pair_candidate_evaluations(&candidate.id)
            .unwrap()
            .is_empty());
        std::fs::remove_dir_all(artifact_root.parent().unwrap()).unwrap();
    }

    #[test]
    fn pair_candidate_registration_rejects_mixed_role_bundle_without_writing_a_row() {
        let (store, job, artifact_root) = completed_pair_job(true, false, false);
        assert!(store
            .register_noesis_pair_candidate(&job.id, &artifact_root)
            .is_err());
        assert!(store.noesis_pair_candidates().unwrap().is_empty());
        std::fs::remove_dir_all(artifact_root.parent().unwrap()).unwrap();
    }

    #[test]
    fn pair_candidate_registration_rejects_wrong_solver_task_schema() {
        let (store, job, artifact_root) = completed_pair_job(false, true, false);
        assert!(store
            .register_noesis_pair_candidate(&job.id, &artifact_root)
            .is_err());
        assert!(store.noesis_pair_candidates().unwrap().is_empty());
        std::fs::remove_dir_all(artifact_root.parent().unwrap()).unwrap();
    }

    #[test]
    fn pair_selection_is_versioned_immutable_and_supports_authorized_rollback() {
        let (store, job, artifact_root) = completed_pair_job(false, false, false);
        let candidate = store
            .register_noesis_pair_candidate(&job.id, &artifact_root)
            .unwrap();
        let first = store
            .select_noesis_pair_candidate(
                &candidate.id,
                candidate.version,
                &candidate.artifact_sha256,
                0,
                true,
                &artifact_root,
            )
            .unwrap();
        assert_eq!(first.revision, 1);
        assert!(store
            .select_noesis_pair_candidate(
                &candidate.id,
                candidate.version,
                &candidate.artifact_sha256,
                0,
                true,
                &artifact_root,
            )
            .is_err());
        let second = store
            .select_noesis_pair_candidate(
                &candidate.id,
                candidate.version,
                &candidate.artifact_sha256,
                1,
                true,
                &artifact_root,
            )
            .unwrap();
        assert_eq!(
            second.previous_selection_id.as_deref(),
            Some(first.id.as_str())
        );
        let rollback = store
            .rollback_noesis_pair_candidate_selection(&first.id, 2, true, &artifact_root)
            .unwrap();
        assert_eq!(rollback.revision, 3);
        assert_eq!(rollback.action, "rollback");
        assert_eq!(
            rollback.rollback_target_selection_id.as_deref(),
            Some(first.id.as_str())
        );
        assert_eq!(
            store.current_noesis_pair_candidate_selection().unwrap(),
            Some(rollback.clone())
        );
        assert_eq!(
            store
                .noesis_pair_candidate_selection_history()
                .unwrap()
                .len(),
            3
        );
        assert!(store
            .lock()
            .unwrap()
            .execute(
                "UPDATE noesis_pair_candidate_selections SET action='select' WHERE id=?1",
                [&rollback.id],
            )
            .is_err());
        std::fs::remove_dir_all(artifact_root.parent().unwrap()).unwrap();
    }

    #[tokio::test]
    async fn pair_gap_selection_requires_exact_recorded_gap_and_operator_approval() {
        let (store, job, artifact_root) = completed_pair_job(false, false, false);
        let candidate = store
            .register_noesis_pair_candidate(&job.id, &artifact_root)
            .unwrap();
        let task = store
            .create_task("Recorded Solver/Critic pair gap", "standard")
            .unwrap();
        store
            .event(
                &task,
                "capability_gap",
                "praxis",
                json!({"missing":[NOESIS_PAIR_CAPABILITY]}),
            )
            .unwrap();
        let prepared = crate::gaps::prepare(&store, &task, NOESIS_PAIR_CAPABILITY).unwrap();
        assert_eq!(prepared.inactive_noesis_pair_candidates.len(), 1);
        let option = &prepared.inactive_noesis_pair_candidates[0];
        assert_eq!(option.candidate_id, candidate.id);
        assert_eq!(option.artifact_sha256, candidate.artifact_sha256);
        assert!(!option.verified);
        assert!(option.requires_operator_load);
        assert!(crate::gaps::select_noesis_pair_candidate_from_gap(
            &store,
            &task,
            &candidate.id,
            0,
            false,
            &artifact_root,
        )
        .is_err());
        assert!(store
            .current_noesis_pair_candidate_selection()
            .unwrap()
            .is_none());

        let result = crate::gaps::select_noesis_pair_candidate_from_gap(
            &store,
            &task,
            &candidate.id,
            0,
            true,
            &artifact_root,
        )
        .unwrap();
        assert_eq!(result.gap_event_id, prepared.gap_event_id);
        assert_eq!(result.selection.candidate_id, candidate.id);
        assert_eq!(result.selection.revision, 1);
        assert!(!result.verified);
        assert!(!result.permissions_granted);
        assert!(result.requires_operator_load);
        assert_eq!(
            store.noesis_pair_candidate(&candidate.id).unwrap().state,
            "inactive"
        );
        let artifacts = store
            .noesis_pair_candidate_artifacts(
                &candidate.id,
                candidate.version,
                &candidate.artifact_sha256,
                &artifact_root,
            )
            .unwrap();
        let engine = crate::engine::Engine::new(
            crate::config::Config::default(),
            std::sync::Arc::new(store),
        )
        .with_registered_modular_noesis_pair_candidate(
            &artifacts.candidate,
            artifacts.artifact_bundle,
            true,
        )
        .unwrap();
        let outcome = engine
            .run(r#"maze4x4:{"walls":[],"start":0,"goal":1}"#, "research")
            .await
            .unwrap();
        assert!(matches!(outcome.status.as_str(), "completed" | "rejected"));
        let execution_trace = engine.store.task(&outcome.task_id).unwrap();
        let execution_events = execution_trace["events"].as_array().unwrap();
        let task_pin = execution_events
            .iter()
            .find(|event| event["kind"] == "native_pair_task_pin")
            .expect("subsequent maze task uses the gap-selected pair");
        assert_eq!(task_pin["payload"]["native_candidate_id"], candidate.id);
        assert_eq!(
            task_pin["payload"]["native_candidate_version"],
            candidate.version
        );
        assert_eq!(
            task_pin["payload"]["pair_contract_sha256"],
            candidate.pair_contract_sha256
        );
        assert!(execution_events.iter().any(|event| {
            event["kind"] == "verification" && event["payload"]["checker"] == "maze4x4/v1"
        }));
        assert!(engine.store.task(&task).unwrap()["events"]
            .as_array()
            .unwrap()
            .iter()
            .any(|event| {
                event["kind"] == "noesis_pair_candidate_selected_from_gap"
                    && event["payload"]["gap_event_id"] == prepared.gap_event_id
                    && event["payload"]["candidate_id"] == candidate.id
                    && event["payload"]["verified"] == false
                    && event["payload"]["permissions_granted"] == false
            }));
        std::fs::remove_dir_all(artifact_root.parent().unwrap()).unwrap();
    }

    #[test]
    fn selected_pair_loads_both_roles_and_rejects_a_different_contract() {
        let (store, job, artifact_root) = completed_pair_job(false, false, false);
        let candidate = store
            .register_noesis_pair_candidate(&job.id, &artifact_root)
            .unwrap();
        let stale_selection = store
            .select_noesis_pair_candidate(
                &candidate.id,
                candidate.version,
                &candidate.artifact_sha256,
                0,
                true,
                &artifact_root,
            )
            .unwrap();
        let current_selection = store
            .select_noesis_pair_candidate(
                &candidate.id,
                candidate.version,
                &candidate.artifact_sha256,
                stale_selection.revision,
                true,
                &artifact_root,
            )
            .unwrap();
        let artifacts = store
            .noesis_pair_candidate_artifacts(
                &candidate.id,
                candidate.version,
                &candidate.artifact_sha256,
                &artifact_root,
            )
            .unwrap();
        let candidate = artifacts.candidate;
        let pair_bundle =
            validate_candidate_artifact_bundle(&candidate, &artifacts.artifact_bundle).unwrap();
        let contract =
            ModularNoesisPairContract::from_json_bytes(&pair_bundle.pair_contract_json).unwrap();
        let store = std::sync::Arc::new(store);
        assert!(
            crate::engine::Engine::new(crate::config::Config::default(), store.clone())
                .with_registered_modular_noesis_pair_candidate_and_selection(
                    &candidate,
                    artifacts.artifact_bundle.clone(),
                    Some(stale_selection),
                    true,
                )
                .is_err()
        );
        let engine = crate::engine::Engine::new(crate::config::Config::default(), store.clone())
            .with_registered_modular_noesis_pair_candidate_and_selection(
                &candidate,
                artifacts.artifact_bundle.clone(),
                Some(current_selection.clone()),
                true,
            )
            .unwrap();
        let identity = engine.modular_noesis_pair_identity().unwrap();
        assert_eq!(
            identity.native_selection,
            Some(crate::engine::NativeSelectionIdentity::from(
                &current_selection
            ))
        );
        assert_eq!(
            engine
                .validate_modular_noesis_pair_contract(&contract)
                .unwrap(),
            candidate.pair_contract_sha256
        );

        let mut mismatched = contract;
        mismatched.pair_training_run_sha256 = sha256(b"different-run");
        assert!(engine
            .validate_modular_noesis_pair_contract(&mismatched)
            .is_err());
        assert!(
            crate::engine::Engine::new(
                crate::config::Config::default(),
                std::sync::Arc::new(Store::in_memory().unwrap()),
            )
            .with_registered_modular_noesis_pair_candidate(
                &candidate,
                artifacts.artifact_bundle,
                false,
            )
            .is_err()
        );
        std::fs::remove_dir_all(artifact_root.parent().unwrap()).unwrap();
    }

    #[test]
    fn schema_twenty_migrates_pair_candidate_tables_and_selections_transactionally() {
        let root = std::env::temp_dir().join(format!("cgf-pair-migration-{}", Uuid::new_v4()));
        use std::os::unix::fs::DirBuilderExt;
        std::fs::DirBuilder::new()
            .mode(0o700)
            .create(&root)
            .unwrap();
        let path = root.join("fabric.sqlite3");
        drop(Store::open(&path).unwrap());
        let db = rusqlite::Connection::open(&path).unwrap();
        crate::store::drop_pair_candidate_schema_for_migration_fixture(&db).unwrap();
        db.execute_batch("PRAGMA user_version=20;").unwrap();
        drop(db);
        drop(Store::open(&path).unwrap());
        let db = rusqlite::Connection::open(&path).unwrap();
        assert_eq!(
            db.pragma_query_value(None, "user_version", |row| row.get::<_, i64>(0))
                .unwrap(),
            crate::store::CURRENT_SCHEMA_VERSION
        );
        let table_exists: bool = db.query_row(
            "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type='table' AND name='noesis_pair_candidates')",
            [],
            |row| row.get(0),
        ).unwrap();
        assert!(table_exists);
        let selection_table_exists: bool = db.query_row(
            "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type='table' AND name='noesis_pair_candidate_selections')",
            [],
            |row| row.get(0),
        ).unwrap();
        assert!(selection_table_exists);
        let evaluation_table_exists: bool = db.query_row(
            "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type='table' AND name='noesis_pair_candidate_evaluations')",
            [],
            |row| row.get(0),
        ).unwrap();
        assert!(evaluation_table_exists);
        drop(db);
        std::fs::remove_dir_all(root).unwrap();
    }
}
