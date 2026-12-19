//! Immutable registry for trained native Jev artifacts.
//!
//! Registration records provenance only. Every candidate remains inactive and
//! this module exposes no activation or dispatch path.

use super::{
    now, training_jobs,
    training_jobs::{TrainingJobState, TrainingResult},
    Store,
};
use anyhow::{anyhow, ensure, Context, Result};
use rusqlite::{params, OptionalExtension, TransactionBehavior};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::path::Path;
use uuid::Uuid;

fn noesis_training_metric_name(role: &str) -> Option<&'static str> {
    match role {
        "solver" => Some("solver_trajectory_success_rate"),
        "critic" | "explorer" | "planner" | "reflector" => Some("test_candidate_success_rate"),
        _ => None,
    }
}

fn valid_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn joint_developer_candidate_pin(
    db: &rusqlite::Connection,
    candidate_id: &str,
) -> Result<(u32, String)> {
    let pin = db
        .query_row(
            "SELECT version,artifact_sha256 FROM native_model_candidates WHERE id=?1 AND capability='developer.agent' AND role='expert'",
            [candidate_id],
            |row| Ok((row.get::<_, u32>(0)?, row.get::<_, String>(1)?)),
        )
        .optional()?
        .ok_or_else(|| anyhow!("Unknown joint developer candidate"))?;
    ensure!(
        valid_sha256(&pin.1),
        "Registered artifact digest is malformed"
    );
    Ok(pin)
}

fn validate_joint_developer_comparison_report(
    report: &serde_json::Value,
) -> Result<(String, String, String, String, String, String, bool)> {
    if report
        .get("evaluation_kind")
        .and_then(serde_json::Value::as_str)
        == Some("joint_developer_external_suite_candidate_vs_baseline")
    {
        return validate_joint_developer_external_comparison_report(report);
    }
    let get_str = |value: &serde_json::Value, key: &str| -> Result<String> {
        value
            .get(key)
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned)
            .ok_or_else(|| anyhow!("Comparison report is missing string field {key}"))
    };
    let candidate = report
        .get("candidate")
        .context("Comparison report has no candidate metrics")?;
    let baseline = report
        .get("baseline")
        .context("Comparison report has no baseline metrics")?;
    ensure!(
        report
            .get("format_version")
            .and_then(serde_json::Value::as_u64)
            == Some(1)
            && report
                .get("evaluation_kind")
                .and_then(serde_json::Value::as_str)
                == Some("joint_developer_candidate_vs_exact_baseline")
            && report
                .get("independent_evaluation")
                .and_then(serde_json::Value::as_bool)
                == Some(false)
            && report.get("device").and_then(serde_json::Value::as_str) == Some("cpu"),
        "Comparison report metadata is unsupported"
    );
    let candidate_artifact = get_str(candidate, "artifact_sha256")?;
    let baseline_artifact = get_str(baseline, "artifact_sha256")?;
    let dataset_sha = get_str(candidate, "dataset_sha256")?;
    let split_sha = get_str(candidate, "split_manifest_sha256")?;
    let evaluator_sha = get_str(candidate, "evaluator_sha256")?;
    for digest in [
        &candidate_artifact,
        &baseline_artifact,
        &dataset_sha,
        &split_sha,
        &evaluator_sha,
    ] {
        ensure!(
            valid_sha256(digest),
            "Comparison report contains an invalid digest"
        );
    }
    ensure!(
        candidate_artifact != baseline_artifact,
        "Candidate and baseline artifacts must differ"
    );
    ensure!(
        get_str(candidate, "evaluator_id")? == "joint_developer.runtime_generation.v1"
            && get_str(baseline, "evaluator_id")? == "joint_developer.runtime_generation.v1"
            && get_str(candidate, "evaluator_revision")? == "1"
            && get_str(baseline, "evaluator_revision")? == "1"
            && get_str(candidate, "evaluator_sha256")? == get_str(baseline, "evaluator_sha256")?
            && get_str(candidate, "dataset_sha256")? == get_str(baseline, "dataset_sha256")?
            && get_str(candidate, "split_manifest_sha256")?
                == get_str(baseline, "split_manifest_sha256")?
            && get_str(candidate, "split")? == "test"
            && get_str(baseline, "split")? == "test"
            && get_str(candidate, "artifact_test_dataset_sha256")? == dataset_sha
            && get_str(baseline, "artifact_test_dataset_sha256")? == dataset_sha
            && get_str(candidate, "device")? == "cpu"
            && get_str(baseline, "device")? == "cpu",
        "Candidate and baseline report pins differ or are unsupported"
    );
    for field in [
        "turns",
        "episodes",
        "repository_groups",
        "tool_call_targets",
    ] {
        ensure!(
            candidate.get(field).and_then(serde_json::Value::as_u64)
                == baseline.get(field).and_then(serde_json::Value::as_u64),
            "Candidate and baseline case counts differ"
        );
    }
    for metric_report in [candidate, baseline] {
        let turns = metric_report["turns"].as_u64().unwrap_or(0);
        let byte_count = metric_report["byte_token_count"].as_u64().unwrap_or(0);
        let exact_matches = metric_report["generated_target_matches"]
            .as_u64()
            .unwrap_or(u64::MAX);
        let byte_matches = metric_report["byte_token_matches"]
            .as_u64()
            .unwrap_or(u64::MAX);
        let tool_targets = metric_report["tool_call_targets"].as_u64().unwrap_or(0);
        let tool_matches = metric_report["tool_call_target_matches"]
            .as_u64()
            .unwrap_or(u64::MAX);
        ensure!(
            turns > 0
                && exact_matches <= turns
                && byte_count > 0
                && byte_matches <= byte_count
                && tool_matches <= tool_targets
                && metric_report["evaluation_wall_time_ms"].as_u64().is_some(),
            "Comparison report contains invalid metric counts"
        );
        ensure!(
            (metric_report["exact_target_accuracy"]
                .as_f64()
                .unwrap_or(-1.0)
                - exact_matches as f64 / turns as f64)
                .abs()
                < 1e-12
                && (metric_report["byte_token_accuracy"]
                    .as_f64()
                    .unwrap_or(-1.0)
                    - byte_matches as f64 / byte_count as f64)
                    .abs()
                    < 1e-12,
            "Comparison report aggregate metrics do not match their counts"
        );
        ensure!(
            metric_report["tool_call_target_accuracy"].is_null() == (tool_targets == 0)
                && (tool_targets == 0
                    || (metric_report["tool_call_target_accuracy"]
                        .as_f64()
                        .unwrap_or(-1.0)
                        - tool_matches as f64 / tool_targets as f64)
                        .abs()
                        < 1e-12),
            "Comparison report tool-call metric does not match its counts"
        );
        for label in ["praxis_action", "noesis_candidate", "noesis_control"] {
            let total = metric_report[label]["total"].as_u64().unwrap_or(0);
            let correct = metric_report[label]["correct"].as_u64().unwrap_or(u64::MAX);
            ensure!(
                correct <= total
                    && (if total == 0 {
                        metric_report[label]["accuracy"].is_null()
                    } else {
                        (metric_report[label]["accuracy"].as_f64().unwrap_or(-1.0)
                            - correct as f64 / total as f64)
                            .abs()
                            < 1e-12
                    }),
                "Comparison report {label} metric does not match its counts"
            );
        }
    }
    let candidate_pin = candidate_artifact;
    let baseline_pin = baseline_artifact;
    let candidate_accuracy = metric(candidate, "exact_target_accuracy")?
        .context("Candidate exact-target accuracy is missing")?;
    let baseline_accuracy = metric(baseline, "exact_target_accuracy")?
        .context("Baseline exact-target accuracy is missing")?;
    let candidate_bytes = metric(candidate, "byte_token_accuracy")?
        .context("Candidate byte-token accuracy is missing")?;
    let baseline_bytes = metric(baseline, "byte_token_accuracy")?
        .context("Baseline byte-token accuracy is missing")?;
    let compare = |left: Option<f64>, right: Option<f64>| match (left, right) {
        (Some(left), Some(right)) => left >= right,
        (None, None) => true,
        _ => false,
    };
    let rules = report
        .get("no_regression")
        .context("Comparison report has no no-regression rules")?;
    let checks = [
        compare(Some(candidate_accuracy), Some(baseline_accuracy)),
        compare(Some(candidate_bytes), Some(baseline_bytes)),
        compare(
            metric(candidate, "tool_call_target_accuracy")?,
            metric(baseline, "tool_call_target_accuracy")?,
        ),
        compare(
            accuracy(candidate, "praxis_action")?,
            accuracy(baseline, "praxis_action")?,
        ),
        compare(
            accuracy(candidate, "noesis_candidate")?,
            accuracy(baseline, "noesis_candidate")?,
        ),
        compare(
            accuracy(candidate, "noesis_control")?,
            accuracy(baseline, "noesis_control")?,
        ),
    ];
    let expected_pass = checks.into_iter().all(|result| result);
    ensure!(
        rules.get("passed").and_then(serde_json::Value::as_bool) == Some(expected_pass),
        "Comparison report no-regression result does not match recomputed metrics"
    );
    for (name, expected) in [
        ("exact_target_accuracy_not_decreased", checks[0]),
        ("byte_token_accuracy_not_decreased", checks[1]),
        ("tool_call_accuracy_not_decreased_when_scored", checks[2]),
        (
            "praxis_action_accuracy_not_decreased_when_scored",
            checks[3],
        ),
        (
            "noesis_candidate_accuracy_not_decreased_when_scored",
            checks[4],
        ),
        (
            "noesis_control_accuracy_not_decreased_when_scored",
            checks[5],
        ),
    ] {
        ensure!(
            rules.get(name).and_then(serde_json::Value::as_bool) == Some(expected),
            "Comparison report rule {name} is inconsistent"
        );
    }
    let deltas = report
        .get("deltas")
        .context("Comparison report has no deltas")?;
    for (name, left, right) in [
        (
            "exact_target_accuracy",
            Some(candidate_accuracy),
            Some(baseline_accuracy),
        ),
        (
            "byte_token_accuracy",
            Some(candidate_bytes),
            Some(baseline_bytes),
        ),
        (
            "tool_call_target_accuracy",
            metric(candidate, "tool_call_target_accuracy")?,
            metric(baseline, "tool_call_target_accuracy")?,
        ),
        (
            "praxis_action_accuracy",
            accuracy(candidate, "praxis_action")?,
            accuracy(baseline, "praxis_action")?,
        ),
        (
            "noesis_candidate_accuracy",
            accuracy(candidate, "noesis_candidate")?,
            accuracy(baseline, "noesis_candidate")?,
        ),
        (
            "noesis_control_accuracy",
            accuracy(candidate, "noesis_control")?,
            accuracy(baseline, "noesis_control")?,
        ),
    ] {
        let reported_value = deltas
            .get(name)
            .ok_or_else(|| anyhow!("Comparison report is missing metric delta {name}"))?;
        let reported = if reported_value.is_null() {
            None
        } else {
            let value = reported_value
                .as_f64()
                .ok_or_else(|| anyhow!("Comparison report metric delta {name} is not numeric"))?;
            ensure!(
                value.is_finite() && (-1.0..=1.0).contains(&value),
                "Comparison report metric delta {name} is outside [-1,1]"
            );
            Some(value)
        };
        let expected = match (left, right) {
            (Some(left), Some(right)) => Some(left - right),
            _ => None,
        };
        ensure!(
            match (reported, expected) {
                (Some(reported), Some(expected)) => (reported - expected).abs() < 1e-12,
                (None, None) => true,
                _ => false,
            },
            "Comparison report metric delta {name} is inconsistent"
        );
    }
    let primary_improved =
        candidate_accuracy > baseline_accuracy || candidate_bytes > baseline_bytes;
    let acceptance = report
        .get("acceptance")
        .context("Comparison report has no candidate improvement outcome")?;
    ensure!(
        acceptance
            .get("primary_metric_improved")
            .and_then(serde_json::Value::as_bool)
            == Some(primary_improved)
            && acceptance
                .get("passed")
                .and_then(serde_json::Value::as_bool)
                == Some(expected_pass && primary_improved),
        "Comparison report improvement outcome does not match recomputed metrics"
    );
    Ok((
        candidate_pin,
        baseline_pin,
        dataset_sha,
        split_sha,
        evaluator_sha,
        "cpu".into(),
        expected_pass && primary_improved,
    ))
}

fn validate_joint_developer_external_comparison_report(
    report: &serde_json::Value,
) -> Result<(String, String, String, String, String, String, bool)> {
    let get_str = |value: &serde_json::Value, key: &str| -> Result<String> {
        value
            .get(key)
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned)
            .ok_or_else(|| anyhow!("External comparison report is missing string field {key}"))
    };
    ensure!(
        report["format_version"].as_u64() == Some(1)
            && report["independent_evaluation"].as_bool() == Some(false)
            && report["device"].as_str() == Some("cpu")
            && report["suite_input_mode"].as_str()
                == Some("separately_supplied_external_dataset_and_manifest"),
        "External comparison report metadata is unsupported"
    );
    let candidate = report
        .get("candidate")
        .context("External comparison report has no candidate metrics")?;
    let baseline = report
        .get("baseline")
        .context("External comparison report has no baseline metrics")?;
    let candidate_artifact = get_str(candidate, "artifact_sha256")?;
    let baseline_artifact = get_str(baseline, "artifact_sha256")?;
    let dataset_sha = get_str(report, "suite_dataset_sha256")?;
    let split_sha = get_str(report, "suite_manifest_sha256")?;
    let evaluator_sha = get_str(report, "evaluator_sha256")?;
    let suite_source_sha = get_str(report, "suite_source_sha256")?;
    for digest in [
        &candidate_artifact,
        &baseline_artifact,
        &dataset_sha,
        &split_sha,
        &evaluator_sha,
        &suite_source_sha,
    ] {
        ensure!(
            valid_sha256(digest),
            "External comparison report contains an invalid digest"
        );
    }
    ensure!(
        candidate_artifact != baseline_artifact
            && get_str(candidate, "artifact_declared_test_dataset_sha256")? != dataset_sha
            && get_str(baseline, "artifact_declared_test_dataset_sha256")? != dataset_sha,
        "External comparison artifacts or dataset overlap pins are invalid"
    );
    ensure!(
        (1..=100_000).contains(&report["suite_episodes"].as_u64().unwrap_or(0))
            && report["suite_repository_groups"].as_u64().unwrap_or(0) > 0
            && report["suite_episodes"].as_u64()
                == candidate
                    .get("episodes")
                    .and_then(serde_json::Value::as_u64)
            && report["suite_repository_groups"].as_u64()
                == candidate
                    .get("repository_groups")
                    .and_then(serde_json::Value::as_u64)
            && report["suite_episodes"].as_u64()
                == baseline.get("episodes").and_then(serde_json::Value::as_u64)
            && report["suite_repository_groups"].as_u64()
                == baseline
                    .get("repository_groups")
                    .and_then(serde_json::Value::as_u64)
            && !get_str(report, "suite_id")?.trim().is_empty()
            && !get_str(report, "suite_revision")?.trim().is_empty()
            && !get_str(report, "suite_publisher")?.trim().is_empty()
            && !get_str(report, "suite_license")?.trim().is_empty(),
        "External comparison suite metadata is incomplete"
    );
    for field in [
        "episodes",
        "repository_groups",
        "turns",
        "tool_call_targets",
    ] {
        ensure!(
            candidate.get(field).and_then(serde_json::Value::as_u64)
                == baseline.get(field).and_then(serde_json::Value::as_u64),
            "External candidate and baseline case counts differ"
        );
    }
    let metric = |metrics: &serde_json::Value, key: &str| -> Result<f64> {
        let value = metrics
            .get(key)
            .and_then(serde_json::Value::as_f64)
            .ok_or_else(|| anyhow!("External comparison metric {key} is missing"))?;
        ensure!(
            value.is_finite() && (0.0..=1.0).contains(&value),
            "External comparison metric {key} is out of range"
        );
        Ok(value)
    };
    let optional_metric = |metrics: &serde_json::Value, key: &str| -> Result<Option<f64>> {
        let field = metrics
            .get(key)
            .ok_or_else(|| anyhow!("External comparison metric {key} is missing"))?;
        if field.is_null() {
            return Ok(None);
        }
        let value = field
            .as_f64()
            .ok_or_else(|| anyhow!("External comparison metric {key} is not numeric"))?;
        ensure!(
            value.is_finite() && (0.0..=1.0).contains(&value),
            "External comparison metric {key} is out of range"
        );
        Ok(Some(value))
    };
    for side in [candidate, baseline] {
        ensure!(
            side["episodes"].as_u64().unwrap_or(0) > 0
                && side["repository_groups"].as_u64().unwrap_or(0) > 0
                && side["turns"].as_u64().unwrap_or(0) > 0
                && side["generated_target_matches"]
                    .as_u64()
                    .unwrap_or(u64::MAX)
                    <= side["turns"].as_u64().unwrap_or(0)
                && side["byte_token_count"].as_u64().unwrap_or(0) > 0
                && side["byte_token_matches"].as_u64().unwrap_or(u64::MAX)
                    <= side["byte_token_count"].as_u64().unwrap_or(0)
                && side["tool_call_target_matches"]
                    .as_u64()
                    .unwrap_or(u64::MAX)
                    <= side["tool_call_targets"].as_u64().unwrap_or(0),
            "External comparison report contains invalid metric counts"
        );
        let turns = side["turns"].as_u64().unwrap_or(0) as f64;
        let byte_count = side["byte_token_count"].as_u64().unwrap_or(0) as f64;
        ensure!(
            (metric(side, "exact_target_accuracy")?
                - side["generated_target_matches"].as_u64().unwrap_or(0) as f64 / turns)
                .abs()
                < 1e-12
                && (metric(side, "byte_token_accuracy")?
                    - side["byte_token_matches"].as_u64().unwrap_or(0) as f64 / byte_count)
                    .abs()
                    < 1e-12,
            "External comparison aggregate metrics do not match their counts"
        );
        let targets = side["tool_call_targets"].as_u64().unwrap_or(0);
        let tool_accuracy = optional_metric(side, "tool_call_target_accuracy")?;
        ensure!(
            tool_accuracy.is_none() == (targets == 0)
                && tool_accuracy.is_none_or(|accuracy| {
                    (accuracy
                        - side["tool_call_target_matches"].as_u64().unwrap_or(0) as f64
                            / targets as f64)
                        .abs()
                        < 1e-12
                }),
            "External comparison tool metric does not match its counts"
        );
        for label in ["praxis_action", "noesis_candidate", "noesis_control"] {
            let total = side[label]["total"].as_u64().unwrap_or(0);
            let correct = side[label]["correct"].as_u64().unwrap_or(u64::MAX);
            let accuracy = side[label]["accuracy"].as_f64();
            ensure!(
                correct <= total
                    && (if total == 0 {
                        accuracy.is_none()
                    } else {
                        accuracy.is_some_and(|value| {
                            value.is_finite()
                                && (value - correct as f64 / total as f64).abs() < 1e-12
                        })
                    }),
                "External comparison {label} metric does not match its counts"
            );
        }
    }
    let compare = |left: Option<f64>, right: Option<f64>| match (left, right) {
        (Some(left), Some(right)) => left >= right,
        (None, None) => true,
        _ => false,
    };
    let no_regression = metric(candidate, "exact_target_accuracy")?
        >= metric(baseline, "exact_target_accuracy")?
        && metric(candidate, "byte_token_accuracy")? >= metric(baseline, "byte_token_accuracy")?
        && compare(
            optional_metric(candidate, "tool_call_target_accuracy")?,
            optional_metric(baseline, "tool_call_target_accuracy")?,
        )
        && ["praxis_action", "noesis_candidate", "noesis_control"]
            .into_iter()
            .all(|label| {
                compare(
                    candidate[label]["accuracy"].as_f64(),
                    baseline[label]["accuracy"].as_f64(),
                )
            });
    let improved = metric(candidate, "exact_target_accuracy")?
        > metric(baseline, "exact_target_accuracy")?
        || metric(candidate, "byte_token_accuracy")? > metric(baseline, "byte_token_accuracy")?;
    ensure!(
        report["no_regression_passed"].as_bool() == Some(no_regression)
            && report["improvement_passed"].as_bool() == Some(no_regression && improved),
        "External comparison outcome does not match recomputed metrics"
    );
    let verify_delta = |field: &str, left: Option<f64>, right: Option<f64>| -> Result<()> {
        let reported_value = report
            .get(field)
            .ok_or_else(|| anyhow!("External comparison delta {field} is missing"))?;
        let expected = left.zip(right).map(|(left, right)| left - right);
        let reported = if reported_value.is_null() {
            None
        } else {
            Some(
                reported_value
                    .as_f64()
                    .ok_or_else(|| anyhow!("External comparison delta {field} is not numeric"))?,
            )
        };
        ensure!(
            match (reported, expected) {
                (Some(reported), Some(expected)) => {
                    reported.is_finite() && (reported - expected).abs() < 1e-12
                }
                (None, None) => true,
                _ => false,
            },
            "External comparison delta {field} does not match candidate metrics"
        );
        Ok(())
    };
    verify_delta(
        "exact_target_accuracy_delta",
        Some(metric(candidate, "exact_target_accuracy")?),
        Some(metric(baseline, "exact_target_accuracy")?),
    )?;
    verify_delta(
        "byte_token_accuracy_delta",
        Some(metric(candidate, "byte_token_accuracy")?),
        Some(metric(baseline, "byte_token_accuracy")?),
    )?;
    verify_delta(
        "tool_call_accuracy_delta",
        optional_metric(candidate, "tool_call_target_accuracy")?,
        optional_metric(baseline, "tool_call_target_accuracy")?,
    )?;
    Ok((
        candidate_artifact,
        baseline_artifact,
        dataset_sha,
        split_sha,
        evaluator_sha,
        "cpu".into(),
        no_regression && improved,
    ))
}

fn metric(value: &serde_json::Value, name: &str) -> Result<Option<f64>> {
    let field = value
        .get(name)
        .ok_or_else(|| anyhow!("Report is missing metric {name}"))?;
    if field.is_null() {
        return Ok(None);
    }
    let metric = field
        .as_f64()
        .ok_or_else(|| anyhow!("Report metric {name} is not numeric"))?;
    ensure!(
        metric.is_finite() && (0.0..=1.0).contains(&metric),
        "Report metric {name} is outside [0,1]"
    );
    Ok(Some(metric))
}

fn accuracy(value: &serde_json::Value, name: &str) -> Result<Option<f64>> {
    let metrics = value
        .get(name)
        .ok_or_else(|| anyhow!("Report is missing label metrics {name}"))?;
    metric(metrics, "accuracy")
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct NativeModelCandidate {
    pub id: String,
    pub capability: String,
    pub role: String,
    pub version: u32,
    pub job_id: String,
    pub spec_sha256: String,
    pub trainer_sha256: String,
    pub architecture_id: String,
    pub architecture_revision: String,
    pub artifact_sha256: String,
    pub artifact_bytes: u64,
    pub evaluation_sha256: String,
    pub state: String,
    pub created: f64,
}

/// Immutable operator disposition for a candidate that must no longer load.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct NativeModelCandidateDisposition {
    pub candidate_id: String,
    pub disposition: String,
    pub reason: String,
    pub authorized_by: String,
    pub created: f64,
}

/// Exact identity of a retained native candidate used to derive a child.
#[derive(Clone, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(deny_unknown_fields)]
pub struct NativeModelParentPin {
    pub id: String,
    pub version: u32,
    pub artifact_sha256: String,
}

/// Immutable edge from a child candidate to one of its exact parent artifacts.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct NativeModelCandidateLineage {
    pub child_id: String,
    pub parent: NativeModelParentPin,
    pub derivation_kind: String,
    pub created: f64,
}

fn native_candidate_lineage_for_child(
    db: &rusqlite::Connection,
    child_id: &str,
) -> Result<Vec<NativeModelCandidateLineage>> {
    let mut statement = db.prepare(
        "SELECT child_id,parent_id,parent_version,parent_artifact_sha256,derivation_kind,created FROM native_model_candidate_lineage WHERE child_id=?1 ORDER BY parent_id,parent_version,parent_artifact_sha256",
    )?;
    let rows = statement.query_map([child_id], |row| {
        Ok(NativeModelCandidateLineage {
            child_id: row.get(0)?,
            parent: NativeModelParentPin {
                id: row.get(1)?,
                version: row.get(2)?,
                artifact_sha256: row.get(3)?,
            },
            derivation_kind: row.get(4)?,
            created: row.get(5)?,
        })
    })?;
    Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct NativeCandidateEvaluation {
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
    pub successes: u32,
    pub metric_name: String,
    pub metric_value: f64,
    pub independent_evaluation: bool,
    pub report_sha256: String,
    pub report_bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution_receipt: Option<NativeEvaluationExecutionReceipt>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution_receipt_sha256: Option<String>,
    pub created: f64,
}

/// Durable exact candidate-vs-baseline receipt for the joint developer runtime.
/// `passed` is a no-regression screen only and grants no model authority.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct JointDeveloperEvaluationReceipt {
    pub id: String,
    pub candidate_id: String,
    pub candidate_version: u32,
    pub candidate_artifact_sha256: String,
    pub baseline_candidate_id: String,
    pub baseline_candidate_version: u32,
    pub baseline_artifact_sha256: String,
    pub evaluator_sha256: String,
    pub dataset_sha256: String,
    pub split_manifest_sha256: String,
    pub report_sha256: String,
    pub report_bytes: u64,
    pub device: String,
    /// `bootstrap` compares to a registered seed before an incumbent exists;
    /// `incumbent` compares to the exact currently selected candidate.
    pub comparison_mode: String,
    pub passed: bool,
    pub independent_evaluation: bool,
    pub created: f64,
}

/// Host-observed limits and hashes for one supervised local evaluator run.
/// This is provenance, not a sandbox or an independent attestation.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct NativeEvaluationExecutionReceipt {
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

/// Durable operator pin for an inactive native candidate. This is a startup
/// selection record, not candidate activation or a safety approval.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct NativeModelSelection {
    pub id: String,
    pub capability: String,
    pub role: String,
    pub revision: u32,
    pub action: String,
    pub candidate_id: String,
    pub candidate_version: u32,
    pub artifact_sha256: String,
    pub previous_selection_id: Option<String>,
    pub rollback_target_selection_id: Option<String>,
    pub created: f64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SolverEvaluationReport {
    format_version: u16,
    evaluator_id: String,
    evaluator_revision: String,
    evaluator_sha256: String,
    evaluator_execution: String,
    artifact_sha256: String,
    architecture_id: String,
    architecture_revision: String,
    artifact_format_version: u16,
    role: String,
    snapshot_sha256: String,
    snapshot_split: String,
    snapshot_generator_id: String,
    snapshot_generator_revision: String,
    cases: u32,
    successes: u32,
    metric_name: String,
    metric_value: f64,
    inference_steps: u8,
    halt_threshold: f32,
    max_route_moves: u8,
    independent_evaluation: bool,
    independence_limit: String,
    case_scores: Vec<SolverCaseScore>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SolverCaseScore {
    case_id: String,
    reached_goal_with_legal_simple_route: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GraphExplorerEvaluationReport {
    format_version: u16,
    evaluator_id: String,
    evaluator_revision: String,
    evaluator_sha256: String,
    evaluator_execution: String,
    artifact_sha256: String,
    architecture_id: String,
    architecture_revision: String,
    artifact_format_version: u16,
    role: String,
    snapshot_sha256: String,
    snapshot_split: String,
    snapshot_generator_id: String,
    snapshot_generator_revision: String,
    cases: u32,
    successes: u32,
    metric_name: String,
    metric_value: f64,
    inference_steps: u8,
    independent_evaluation: bool,
    independence_limit: String,
    case_scores: Vec<GraphExplorerCaseScore>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GraphExplorerCaseScore {
    case_id: String,
    found_distinct_shortest_route: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GraphVerifierEvaluationReport {
    format_version: u16,
    evaluator_id: String,
    evaluator_revision: String,
    evaluator_sha256: String,
    evaluator_execution: String,
    artifact_sha256: String,
    architecture_id: String,
    architecture_revision: String,
    artifact_format_version: u16,
    role: String,
    snapshot_sha256: String,
    snapshot_split: String,
    snapshot_generator_id: String,
    snapshot_generator_revision: String,
    cases: u32,
    successes: u32,
    metric_name: String,
    metric_value: f64,
    inference_steps: u8,
    independent_evaluation: bool,
    independence_limit: String,
    case_scores: Vec<GraphVerifierCaseScore>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GraphVerifierCaseScore {
    case_id: String,
    expected_class: String,
    predicted_class: String,
    correct: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WaypointPlannerEvaluationReport {
    format_version: u16,
    evaluator_id: String,
    evaluator_revision: String,
    evaluator_sha256: String,
    evaluator_execution: String,
    artifact_sha256: String,
    architecture_id: String,
    architecture_revision: String,
    artifact_format_version: u16,
    role: String,
    snapshot_sha256: String,
    snapshot_split: String,
    snapshot_generator_id: String,
    snapshot_generator_revision: String,
    cases: u32,
    successes: u32,
    metric_name: String,
    metric_value: f64,
    inference_steps: u8,
    independent_evaluation: bool,
    independence_limit: String,
    case_scores: Vec<WaypointPlannerCaseScore>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WaypointPlannerCaseScore {
    case_id: String,
    completed_ordered_route: bool,
}

pub const MAX_NATIVE_EVALUATION_REPORT_BYTES: usize = 2_000_000;
pub const MAX_JOINT_EXTERNAL_EVALUATION_DATASET_BYTES: usize = 64_000_000;
pub const MAX_JOINT_EXTERNAL_EVALUATION_MANIFEST_BYTES: usize = 16_000_000;
/// Bound the separately supervised evaluator executable while allowing the
/// debug-built graph Verifier evaluator used by reproducible lifecycle tests.
pub const MAX_NATIVE_EVALUATOR_BINARY_BYTES: usize = 384 * 1024 * 1024;

fn validate_solver_evaluation_report(report: &SolverEvaluationReport) -> Result<()> {
    let sha256 = |value: &str| {
        value.len() == 64
            && value
                .bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    };
    ensure!(
        report.format_version == 1
            && report.evaluator_id == "jev_lab.noesis_solver_evaluator"
            && report.evaluator_revision == "0.1.1"
            && report.evaluator_execution == "standalone Rust CLI binary"
            && sha256(&report.evaluator_sha256)
            && report.architecture_id == "jev.arche.modular_noesis/v2"
            && report.architecture_revision == "2"
            && report.artifact_format_version == 2
            && report.role == "solver"
            && sha256(&report.artifact_sha256)
            && sha256(&report.snapshot_sha256)
            && report.snapshot_split == "held_out_test"
            && report.snapshot_generator_id == "jev_lab.noesis_solver_snapshot"
            && report.snapshot_generator_revision == "1"
            && (1..=10_000).contains(&report.cases)
            && report.successes <= report.cases
            && report.metric_name == "solver_trajectory_success_rate"
            && report.metric_value.is_finite()
            && (report.metric_value - report.successes as f64 / report.cases as f64).abs() < 1e-12
            && report.inference_steps == 3
            && report.halt_threshold == 1.0
            && report.max_route_moves == 16
            && !report.independent_evaluation
            && report.independence_limit.len() <= 1024
            && report
                .independence_limit
                .to_ascii_lowercase()
                .contains("not a neural safety evaluation")
            && report.case_scores.len() == report.cases as usize,
        "Report does not match the fixed Noesis Solver evaluator contract"
    );
    let mut ids = std::collections::BTreeSet::new();
    let score_count = report
        .case_scores
        .iter()
        .filter(|score| score.reached_goal_with_legal_simple_route)
        .count();
    ensure!(
        report.case_scores.iter().all(|score| {
            !score.case_id.is_empty()
                && score.case_id.len() <= 96
                && ids.insert(score.case_id.as_str())
        }) && score_count == report.successes as usize,
        "Report case scores are inconsistent or contain duplicate IDs"
    );
    Ok(())
}

fn validate_graph_explorer_evaluation_report(report: &GraphExplorerEvaluationReport) -> Result<()> {
    ensure!(
        report.format_version == 1
            && report.evaluator_id == "jev_lab.noesis_graph_explorer_evaluator"
            && report.evaluator_revision == "0.1.6"
            && report.evaluator_execution == "standalone Rust CLI binary"
            && valid_sha256(&report.evaluator_sha256)
            && report.architecture_id == "jev.arche.modular_noesis/v2"
            && report.architecture_revision == "2"
            && report.artifact_format_version == 2
            && report.role == "explorer"
            && valid_sha256(&report.artifact_sha256)
            && valid_sha256(&report.snapshot_sha256)
            && report.snapshot_split == "held_out_test"
            && report.snapshot_generator_id == "jev_lab.noesis_graph_explorer_snapshot"
            && report.snapshot_generator_revision == "1"
            && (1..=2_000).contains(&report.cases)
            && report.successes <= report.cases
            && report.metric_name == "explorer_distinct_shortest_route_rate"
            && report.metric_value.is_finite()
            && (report.metric_value - report.successes as f64 / report.cases as f64).abs() < 1e-12
            && report.inference_steps == 3
            && !report.independent_evaluation
            && report.independence_limit.len() <= 1024
            && report
                .independence_limit
                .to_ascii_lowercase()
                .contains("not a neural safety evaluation")
            && report.case_scores.len() == report.cases as usize,
        "Report does not match the fixed graph Explorer evaluator contract"
    );
    let mut ids = std::collections::BTreeSet::new();
    let score_count = report
        .case_scores
        .iter()
        .filter(|score| score.found_distinct_shortest_route)
        .count();
    ensure!(
        report.case_scores.iter().all(|score| {
            !score.case_id.is_empty()
                && score.case_id.len() <= 96
                && ids.insert(score.case_id.as_str())
        }) && score_count == report.successes as usize,
        "Explorer report case scores are inconsistent or contain duplicate IDs"
    );
    Ok(())
}

fn validate_graph_verifier_evaluation_report(report: &GraphVerifierEvaluationReport) -> Result<()> {
    ensure!(
        report.format_version == 1
            && report.evaluator_id == "jev_lab.noesis_graph_verifier_evaluator"
            && report.evaluator_revision == "0.1.6"
            && report.evaluator_execution == "standalone Rust CLI binary"
            && valid_sha256(&report.evaluator_sha256)
            && report.architecture_id == "jev.arche.modular_noesis/v2"
            && report.architecture_revision == "2"
            && report.artifact_format_version == 2
            && report.role == "verifier"
            && valid_sha256(&report.artifact_sha256)
            && valid_sha256(&report.snapshot_sha256)
            && report.snapshot_split == "held_out_test"
            && report.snapshot_generator_id == "jev_lab.noesis_graph_verifier_snapshot"
            && report.snapshot_generator_revision == "1"
            && (3..=2_000).contains(&report.cases)
            && report.cases.is_multiple_of(3)
            && report.successes <= report.cases
            && report.metric_name == "verifier_route_assessment_accuracy"
            && report.metric_value.is_finite()
            && (report.metric_value - report.successes as f64 / report.cases as f64).abs() < 1e-12
            && report.inference_steps == 3
            && !report.independent_evaluation
            && report.independence_limit.len() <= 1024
            && report
                .independence_limit
                .to_ascii_lowercase()
                .contains("not a neural safety evaluation")
            && report.case_scores.len() == report.cases as usize,
        "Report does not match the fixed graph Verifier evaluator contract"
    );
    let mut ids = std::collections::BTreeSet::new();
    let mut expected_classes = std::collections::BTreeSet::new();
    let score_count = report
        .case_scores
        .iter()
        .filter(|score| {
            expected_classes.insert(score.expected_class.as_str());
            score.correct
        })
        .count();
    ensure!(
        report.case_scores.iter().all(|score| {
            !score.case_id.is_empty()
                && score.case_id.len() <= 96
                && ids.insert(score.case_id.as_str())
                && matches!(
                    score.expected_class.as_str(),
                    "invalid" | "valid_nonshortest" | "valid_shortest"
                )
                && matches!(
                    score.predicted_class.as_str(),
                    "invalid" | "valid_nonshortest" | "valid_shortest"
                )
                && score.correct == (score.expected_class == score.predicted_class)
        }) && expected_classes.len() == 3
            && score_count == report.successes as usize,
        "Verifier report scores are inconsistent, unbalanced, or contain duplicate IDs"
    );
    Ok(())
}

fn validate_waypoint_planner_evaluation_report(
    report: &WaypointPlannerEvaluationReport,
) -> Result<()> {
    ensure!(
        report.format_version == 1
            && report.evaluator_id == "jev_lab.noesis_waypoint_planner_evaluator"
            && report.evaluator_revision == "0.1.6"
            && report.evaluator_execution == "standalone Rust CLI binary"
            && valid_sha256(&report.evaluator_sha256)
            && report.architecture_id == "jev.arche.modular_noesis/v2"
            && report.architecture_revision == "2"
            && report.artifact_format_version == 2
            && report.role == "planner"
            && valid_sha256(&report.artifact_sha256)
            && valid_sha256(&report.snapshot_sha256)
            && report.snapshot_split == "held_out_test"
            && report.snapshot_generator_id == "jev_lab.noesis_waypoint_planner_snapshot"
            && report.snapshot_generator_revision == "1"
            && (3..=2_000).contains(&report.cases)
            && report.successes <= report.cases
            && report.metric_name == "planner_complete_ordered_route_rate"
            && report.metric_value.is_finite()
            && (report.metric_value - report.successes as f64 / report.cases as f64).abs() < 1e-12
            && report.inference_steps == 3
            && !report.independent_evaluation
            && report.independence_limit.len() <= 1024
            && report
                .independence_limit
                .to_ascii_lowercase()
                .contains("not a neural safety evaluation")
            && report.case_scores.len() == report.cases as usize,
        "Report does not match the fixed waypoint Planner evaluator contract"
    );
    let mut ids = std::collections::BTreeSet::new();
    let successes = report
        .case_scores
        .iter()
        .filter(|score| score.completed_ordered_route)
        .count();
    ensure!(
        report.case_scores.iter().all(|score| {
            !score.case_id.is_empty()
                && score.case_id.len() <= 96
                && ids.insert(score.case_id.as_str())
        }) && successes == report.successes as usize,
        "Planner report scores are inconsistent or contain duplicate IDs"
    );
    Ok(())
}

fn validate_native_evaluation_receipt(
    receipt: &NativeEvaluationExecutionReceipt,
    report: &GraphExplorerEvaluationReport,
    report_bytes: &[u8],
) -> Result<()> {
    ensure!(
        receipt.format_version == 1
            && receipt.supervisor_id
                == "cogfabric.native_candidate_cli.graph_explorer_evaluator.v1"
            && receipt.evaluator_sha256 == report.evaluator_sha256
            && receipt.artifact_sha256 == report.artifact_sha256
            && receipt.snapshot_sha256 == report.snapshot_sha256
            && receipt.report_sha256 == super::sha256(report_bytes)
            && receipt.process_exit_codes == [0]
            && !receipt.timed_out
            && receipt.max_process_wall_millis == 30_000
            && receipt.max_cpu_seconds == 30
            && receipt.max_address_space_bytes == 1024 * 1024 * 1024
            && receipt.max_output_bytes_per_stream == 64 * 1024
            && receipt.max_snapshot_bytes == 64 * 1024
            && receipt.max_report_bytes == MAX_NATIVE_EVALUATION_REPORT_BYTES as u32
            && receipt.observed_wall_millis <= receipt.max_process_wall_millis
            && receipt.stdout_bytes <= receipt.max_output_bytes_per_stream
            && receipt.stderr_bytes <= receipt.max_output_bytes_per_stream,
        "Execution receipt does not match the fixed graph Explorer supervisor contract"
    );
    Ok(())
}

fn validate_graph_verifier_evaluation_receipt(
    receipt: &NativeEvaluationExecutionReceipt,
    report: &GraphVerifierEvaluationReport,
    report_bytes: &[u8],
) -> Result<()> {
    ensure!(
        receipt.format_version == 1
            && receipt.supervisor_id
                == "cogfabric.native_candidate_cli.graph_verifier_evaluator.v1"
            && receipt.evaluator_sha256 == report.evaluator_sha256
            && receipt.artifact_sha256 == report.artifact_sha256
            && receipt.snapshot_sha256 == report.snapshot_sha256
            && receipt.report_sha256 == super::sha256(report_bytes)
            && receipt.process_exit_codes == [0]
            && !receipt.timed_out
            && receipt.max_process_wall_millis == 30_000
            && receipt.max_cpu_seconds == 30
            && receipt.max_address_space_bytes == 1024 * 1024 * 1024
            && receipt.max_output_bytes_per_stream == 64 * 1024
            && receipt.max_snapshot_bytes == 16_000_000
            && receipt.max_report_bytes == MAX_NATIVE_EVALUATION_REPORT_BYTES as u32
            && receipt.observed_wall_millis <= receipt.max_process_wall_millis
            && receipt.stdout_bytes <= receipt.max_output_bytes_per_stream
            && receipt.stderr_bytes <= receipt.max_output_bytes_per_stream,
        "Execution receipt does not match the fixed graph Verifier supervisor contract"
    );
    Ok(())
}

fn validate_waypoint_planner_evaluation_receipt(
    receipt: &NativeEvaluationExecutionReceipt,
    report: &WaypointPlannerEvaluationReport,
    report_bytes: &[u8],
) -> Result<()> {
    ensure!(
        receipt.format_version == 1
            && receipt.supervisor_id
                == "cogfabric.native_candidate_cli.waypoint_planner_evaluator.v1"
            && receipt.evaluator_sha256 == report.evaluator_sha256
            && receipt.artifact_sha256 == report.artifact_sha256
            && receipt.snapshot_sha256 == report.snapshot_sha256
            && receipt.report_sha256 == super::sha256(report_bytes)
            && receipt.process_exit_codes == [0]
            && !receipt.timed_out
            && receipt.max_process_wall_millis == 30_000
            && receipt.max_cpu_seconds == 30
            && receipt.max_address_space_bytes == 1024 * 1024 * 1024
            && receipt.max_output_bytes_per_stream == 64 * 1024
            && receipt.max_snapshot_bytes == 4_000_000
            && receipt.max_report_bytes == MAX_NATIVE_EVALUATION_REPORT_BYTES as u32
            && receipt.observed_wall_millis <= receipt.max_process_wall_millis
            && receipt.stdout_bytes <= receipt.max_output_bytes_per_stream
            && receipt.stderr_bytes <= receipt.max_output_bytes_per_stream,
        "Execution receipt does not match the fixed waypoint Planner supervisor contract"
    );
    Ok(())
}

fn validate_selection_key(capability: &str, role: &str) -> Result<()> {
    ensure!(
        crate::registry::identifier(capability)
            && matches!(
                role,
                "praxis"
                    | "planner"
                    | "solver"
                    | "explorer"
                    | "critic"
                    | "verifier"
                    | "reflector"
                    | "expert"
            ),
        "Invalid native candidate capability or role"
    );
    Ok(())
}

fn selection_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<NativeModelSelection> {
    Ok(NativeModelSelection {
        id: row.get(0)?,
        capability: row.get(1)?,
        role: row.get(2)?,
        revision: row.get(3)?,
        action: row.get(4)?,
        candidate_id: row.get(5)?,
        candidate_version: row.get(6)?,
        artifact_sha256: row.get(7)?,
        previous_selection_id: row.get(8)?,
        rollback_target_selection_id: row.get(9)?,
        created: row.get(10)?,
    })
}

fn insert_native_model_selection(
    tx: &rusqlite::Transaction<'_>,
    selection: &NativeModelSelection,
) -> Result<()> {
    tx.execute(
        "INSERT INTO native_model_selections(id,capability,role,revision,action,candidate_id,candidate_version,artifact_sha256,previous_selection_id,rollback_target_selection_id,created) VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11)",
        params![
            selection.id,
            selection.capability,
            selection.role,
            selection.revision,
            selection.action,
            selection.candidate_id,
            selection.candidate_version,
            selection.artifact_sha256,
            selection.previous_selection_id,
            selection.rollback_target_selection_id,
            selection.created,
        ],
    )?;
    Ok(())
}

fn native_candidate_disposed(db: &rusqlite::Connection, candidate_id: &str) -> Result<bool> {
    Ok(db.query_row(
        "SELECT EXISTS(SELECT 1 FROM native_model_candidate_dispositions WHERE candidate_id=?1)",
        [candidate_id],
        |row| row.get(0),
    )?)
}

impl Store {
    /// Runtime-only read used to keep already-loaded candidate bytes from
    /// entering newly started tasks after an immutable reject/retire action.
    /// This grants no load or inference authority.
    pub(crate) fn native_candidate_disposed_for_runtime(&self, candidate_id: &str) -> Result<bool> {
        Uuid::parse_str(candidate_id)?;
        let db = self.lock()?;
        native_candidate_disposed(&db, candidate_id)
    }
}

impl Store {
    /// Record one explicit, irreversible disposition for a retained candidate.
    /// Rejected candidates must never have been selected; retirement is allowed
    /// only after the current selection has moved to another candidate.
    pub fn dispose_native_candidate(
        &self,
        candidate_id: &str,
        disposition: &str,
        reason: &str,
        human_approve: bool,
    ) -> Result<NativeModelCandidateDisposition> {
        crate::security::authorize("human-cli", "model.select")?;
        ensure!(
            human_approve,
            "Native candidate disposition requires --approve"
        );
        Uuid::parse_str(candidate_id)?;
        ensure!(
            matches!(disposition, "rejected" | "retired"),
            "Native candidate disposition must be rejected or retired"
        );
        let reason = reason.trim();
        ensure!(
            !reason.is_empty() && reason.len() <= 512,
            "Native candidate disposition reason must be 1..512 UTF-8 bytes"
        );

        let created = now();
        let mut connection = self.lock()?;
        let tx = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let exists: bool = tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM native_model_candidates WHERE id=?1)",
            [candidate_id],
            |row| row.get(0),
        )?;
        ensure!(exists, "Unknown native model candidate");
        let already_disposed: bool = tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM native_model_candidate_dispositions WHERE candidate_id=?1)",
            [candidate_id],
            |row| row.get(0),
        )?;
        ensure!(
            !already_disposed,
            "Native candidate already has a disposition"
        );
        let was_ever_selected: bool = tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM native_model_selections WHERE candidate_id=?1)",
            [candidate_id],
            |row| row.get(0),
        )?;
        if disposition == "rejected" {
            ensure!(
                !was_ever_selected,
                "A selected candidate cannot be rejected; retire it after moving the current selection"
            );
        } else {
            let current: bool = tx.query_row(
                "SELECT EXISTS(SELECT 1 FROM native_model_selections s WHERE s.candidate_id=?1 AND s.id=(SELECT id FROM native_model_selections WHERE capability=s.capability AND role=s.role ORDER BY revision DESC LIMIT 1))",
                [candidate_id],
                |row| row.get(0),
            )?;
            ensure!(
                !current,
                "A currently selected candidate cannot be retired; select a replacement first"
            );
        }
        tx.execute(
            "INSERT INTO native_model_candidate_dispositions(candidate_id,disposition,reason,authorized_by,created) VALUES(?1,?2,?3,'human-cli',?4)",
            params![candidate_id, disposition, reason, created],
        )?;
        tx.commit()?;
        Ok(NativeModelCandidateDisposition {
            candidate_id: candidate_id.to_owned(),
            disposition: disposition.to_owned(),
            reason: reason.to_owned(),
            authorized_by: "human-cli".into(),
            created,
        })
    }

    /// Return the immutable disposition for a candidate, when present.
    pub fn native_candidate_disposition(
        &self,
        candidate_id: &str,
    ) -> Result<Option<NativeModelCandidateDisposition>> {
        crate::security::authorize("human-cli", "model.select")?;
        Uuid::parse_str(candidate_id)?;
        let db = self.lock()?;
        let row = db
            .query_row(
                "SELECT candidate_id,disposition,reason,authorized_by,created FROM native_model_candidate_dispositions WHERE candidate_id=?1",
                [candidate_id],
                |row| Ok(NativeModelCandidateDisposition {
                    candidate_id: row.get(0)?,
                    disposition: row.get(1)?,
                    reason: row.get(2)?,
                    authorized_by: row.get(3)?,
                    created: row.get(4)?,
                }),
            )
            .optional()?;
        Ok(row)
    }

    /// Return whether a candidate has ever appeared in the immutable selection ledger.
    pub fn native_candidate_was_ever_selected(&self, candidate_id: &str) -> Result<bool> {
        crate::security::authorize("human-cli", "model.select")?;
        Uuid::parse_str(candidate_id)?;
        let db = self.lock()?;
        db.query_row(
            "SELECT EXISTS(SELECT 1 FROM native_model_selections WHERE candidate_id=?1)",
            [candidate_id],
            |row| row.get(0),
        )
        .map_err(Into::into)
    }

    /// Record a same-runtime or external-suite joint developer comparison
    /// against an exact registered baseline. The receipt never approves promotion.
    pub fn record_joint_developer_evaluation(
        &self,
        candidate_id: &str,
        baseline_candidate_id: &str,
        report_bytes: &[u8],
    ) -> Result<JointDeveloperEvaluationReceipt> {
        crate::security::authorize("human-cli", "model.register")?;
        ensure!(
            !report_bytes.is_empty() && report_bytes.len() <= MAX_NATIVE_EVALUATION_REPORT_BYTES,
            "Joint developer comparison report exceeds its byte limit"
        );
        let report = crate::strict_json::value(report_bytes, MAX_NATIVE_EVALUATION_REPORT_BYTES)?;
        let (
            candidate_pin,
            baseline_pin,
            dataset_sha,
            split_sha,
            evaluator_sha,
            device,
            reported_pass,
        ) = validate_joint_developer_comparison_report(&report)?;
        ensure!(
            candidate_id != baseline_candidate_id,
            "Candidate cannot be its own baseline"
        );
        let report_sha256 = super::sha256(report_bytes);
        let created = now();
        let mut connection = self.lock()?;
        let tx = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let candidate = joint_developer_candidate_pin(&tx, candidate_id)?;
        let baseline = joint_developer_candidate_pin(&tx, baseline_candidate_id)?;
        ensure!(
            candidate.1 == candidate_pin,
            "Comparison report candidate pin does not match the registered candidate"
        );
        ensure!(
            baseline.1 == baseline_pin,
            "Comparison report baseline pin does not match the registered baseline"
        );
        let existing: Option<(String, Vec<u8>)> = tx.query_row(
            "SELECT id,report_bytes FROM joint_developer_candidate_evaluation_receipts WHERE candidate_id=?1 AND baseline_candidate_id=?2 AND report_sha256=?3",
            params![candidate_id, baseline_candidate_id, report_sha256],
            |row| Ok((row.get(0)?, row.get(1)?)),
        ).optional()?;
        if let Some((id, existing_bytes)) = existing {
            ensure!(
                existing_bytes == report_bytes,
                "Stored evaluation receipt does not match retry bytes"
            );
            tx.commit()?;
            drop(connection);
            return self.joint_developer_evaluation_receipt(&id);
        }
        let incumbent: Option<(String, u32, String)> = tx
            .query_row(
                "SELECT candidate_id,candidate_version,artifact_sha256 FROM native_model_selections WHERE capability='developer.agent' AND role='expert' ORDER BY revision DESC LIMIT 1",
                [],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .optional()?;
        let comparison_mode = match incumbent {
            Some((incumbent_id, incumbent_version, incumbent_sha)) => {
                ensure!(
                    baseline_candidate_id == incumbent_id
                        && baseline.0 == incumbent_version
                        && baseline.1 == incumbent_sha,
                    "With an incumbent selected, comparison baseline must be that exact selected artifact"
                );
                "incumbent"
            }
            None => "bootstrap",
        };
        let id = Uuid::new_v4().to_string();
        tx.execute(
            "INSERT INTO joint_developer_candidate_evaluation_receipts(id,candidate_id,candidate_version,candidate_artifact_sha256,baseline_candidate_id,baseline_candidate_version,baseline_artifact_sha256,evaluator_sha256,dataset_sha256,split_manifest_sha256,report_sha256,report_bytes,device,comparison_mode,passed,independent_evaluation,created) VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,0,?16)",
            params![id,candidate_id,candidate.0,candidate.1,baseline_candidate_id,baseline.0,baseline.1,evaluator_sha,dataset_sha,split_sha,report_sha256,report_bytes,device,comparison_mode,reported_pass,created],
        )?;
        tx.execute(
            "INSERT INTO joint_developer_candidate_evaluation_events(evaluation_id,kind,payload_json,created) VALUES(?1,'evaluation_recorded',?2,?3)",
            params![id,serde_json::to_string(&json!({"candidate_id":candidate_id,"candidate_version":candidate.0,"candidate_artifact_sha256":candidate.1,"baseline_candidate_id":baseline_candidate_id,"baseline_candidate_version":baseline.0,"baseline_artifact_sha256":baseline.1,"comparison_mode":comparison_mode,"report_sha256":report_sha256,"passed":reported_pass,"independent_evaluation":false}))?,created],
        )?;
        tx.commit()?;
        drop(connection);
        self.joint_developer_evaluation_receipt(&id)
    }

    pub fn joint_developer_evaluation_receipt(
        &self,
        evaluation_id: &str,
    ) -> Result<JointDeveloperEvaluationReceipt> {
        crate::security::authorize("human-cli", "model.select")?;
        Uuid::parse_str(evaluation_id)?;
        let db = self.lock()?;
        let receipt = db.query_row(
            "SELECT id,candidate_id,candidate_version,candidate_artifact_sha256,baseline_candidate_id,baseline_candidate_version,baseline_artifact_sha256,evaluator_sha256,dataset_sha256,split_manifest_sha256,report_sha256,length(report_bytes),device,comparison_mode,passed,independent_evaluation,created FROM joint_developer_candidate_evaluation_receipts WHERE id=?1",
            [evaluation_id],
            |row| Ok(JointDeveloperEvaluationReceipt {
                id: row.get(0)?, candidate_id: row.get(1)?, candidate_version: row.get(2)?,
                candidate_artifact_sha256: row.get(3)?, baseline_candidate_id: row.get(4)?, baseline_candidate_version: row.get(5)?,
                baseline_artifact_sha256: row.get(6)?, evaluator_sha256: row.get(7)?, dataset_sha256: row.get(8)?,
                split_manifest_sha256: row.get(9)?, report_sha256: row.get(10)?, report_bytes: row.get::<_, i64>(11)? as u64,
                device: row.get(12)?, comparison_mode: row.get(13)?, passed: row.get(14)?, independent_evaluation: row.get(15)?, created: row.get(16)?,
            }),
        ).optional()?.ok_or_else(|| anyhow!("Unknown joint developer evaluation receipt"))?;
        let bytes: Vec<u8> = db.query_row(
            "SELECT report_bytes FROM joint_developer_candidate_evaluation_receipts WHERE id=?1",
            [evaluation_id],
            |row| row.get(0),
        )?;
        ensure!(
            bytes.len() as u64 == receipt.report_bytes
                && super::sha256(&bytes) == receipt.report_sha256,
            "Stored joint developer evaluation report integrity check failed"
        );
        Ok(receipt)
    }

    /// Return an immutable comparison for exact candidate/baseline and
    /// evaluator/suite pins so background retries do not repeat completed work.
    pub fn joint_developer_evaluation_for_pins(
        &self,
        candidate_id: &str,
        baseline_candidate_id: &str,
        evaluator_sha256: &str,
        dataset_sha256: &str,
        suite_manifest_sha256: &str,
    ) -> Result<Option<JointDeveloperEvaluationReceipt>> {
        crate::security::authorize("human-cli", "model.select")?;
        Uuid::parse_str(candidate_id)?;
        Uuid::parse_str(baseline_candidate_id)?;
        let db = self.lock()?;
        let evaluation_id: Option<String> = db
            .query_row(
                "SELECT id FROM joint_developer_candidate_evaluation_receipts WHERE candidate_id=?1 AND baseline_candidate_id=?2 AND evaluator_sha256=?3 AND dataset_sha256=?4 AND split_manifest_sha256=?5 ORDER BY created DESC,id DESC LIMIT 1",
                params![candidate_id, baseline_candidate_id, evaluator_sha256, dataset_sha256, suite_manifest_sha256],
                |row| row.get(0),
            )
            .optional()?;
        drop(db);
        evaluation_id
            .map(|id| self.joint_developer_evaluation_receipt(&id))
            .transpose()
    }

    pub fn joint_developer_evaluation_report(&self, evaluation_id: &str) -> Result<Vec<u8>> {
        let receipt = self.joint_developer_evaluation_receipt(evaluation_id)?;
        let db = self.lock()?;
        let bytes: Vec<u8> = db.query_row(
            "SELECT report_bytes FROM joint_developer_candidate_evaluation_receipts WHERE id=?1",
            [evaluation_id],
            |row| row.get(0),
        )?;
        ensure!(
            super::sha256(&bytes) == receipt.report_sha256,
            "Joint developer report hash mismatch"
        );
        Ok(bytes)
    }

    /// Retain the exact externally evaluated dataset and manifest as
    /// content-addressed, immutable objects linked to the comparison receipt.
    pub fn retain_joint_developer_external_evaluation_inputs(
        &self,
        evaluation_id: &str,
        dataset_bytes: &[u8],
        manifest_bytes: &[u8],
    ) -> Result<()> {
        crate::security::authorize("human-cli", "model.register")?;
        let receipt = self.joint_developer_evaluation_receipt(evaluation_id)?;
        ensure!(
            !dataset_bytes.is_empty()
                && dataset_bytes.len() <= MAX_JOINT_EXTERNAL_EVALUATION_DATASET_BYTES
                && !manifest_bytes.is_empty()
                && manifest_bytes.len() <= MAX_JOINT_EXTERNAL_EVALUATION_MANIFEST_BYTES,
            "External evaluation inputs exceed their retention limits"
        );
        let report = crate::strict_json::value(
            &self.joint_developer_evaluation_report(evaluation_id)?,
            MAX_NATIVE_EVALUATION_REPORT_BYTES,
        )?;
        ensure!(
            report["evaluation_kind"].as_str()
                == Some("joint_developer_external_suite_candidate_vs_baseline")
                && super::sha256(dataset_bytes) == receipt.dataset_sha256
                && super::sha256(manifest_bytes) == receipt.split_manifest_sha256,
            "External evaluation input bytes do not match the retained report pins"
        );

        let mut connection = self.lock()?;
        let tx = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        for (kind, digest, bytes) in [
            ("dataset", receipt.dataset_sha256.as_str(), dataset_bytes),
            (
                "manifest",
                receipt.split_manifest_sha256.as_str(),
                manifest_bytes,
            ),
        ] {
            tx.execute(
                "INSERT OR IGNORE INTO joint_developer_evaluation_snapshot_objects(kind,sha256,bytes) VALUES(?1,?2,?3)",
                params![kind, digest, bytes],
            )?;
            let stored: Vec<u8> = tx.query_row(
                "SELECT bytes FROM joint_developer_evaluation_snapshot_objects WHERE kind=?1 AND sha256=?2",
                params![kind, digest],
                |row| row.get(0),
            )?;
            ensure!(
                stored.as_slice() == bytes,
                "Content-addressed evaluation input bytes conflict with their digest"
            );
        }
        tx.execute(
            "INSERT OR IGNORE INTO joint_developer_evaluation_inputs(evaluation_id,dataset_sha256,manifest_sha256,created) VALUES(?1,?2,?3,?4)",
            params![evaluation_id, receipt.dataset_sha256, receipt.split_manifest_sha256, now()],
        )?;
        let stored_pins: (String, String) = tx.query_row(
            "SELECT dataset_sha256,manifest_sha256 FROM joint_developer_evaluation_inputs WHERE evaluation_id=?1",
            [evaluation_id],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )?;
        ensure!(
            stored_pins.0 == receipt.dataset_sha256
                && stored_pins.1 == receipt.split_manifest_sha256,
            "Evaluation receipt is already bound to different suite input pins"
        );
        tx.commit()?;
        Ok(())
    }

    /// Retrieve retained external suite bytes after verifying their receipt pins.
    pub fn joint_developer_external_evaluation_inputs(
        &self,
        evaluation_id: &str,
    ) -> Result<Option<(Vec<u8>, Vec<u8>)>> {
        let receipt = self.joint_developer_evaluation_receipt(evaluation_id)?;
        let db = self.lock()?;
        let hashes: Option<(String, String)> = db
            .query_row(
                "SELECT dataset_sha256,manifest_sha256 FROM joint_developer_evaluation_inputs WHERE evaluation_id=?1",
                [evaluation_id],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()?;
        let Some((dataset_sha256, manifest_sha256)) = hashes else {
            return Ok(None);
        };
        ensure!(
            dataset_sha256 == receipt.dataset_sha256
                && manifest_sha256 == receipt.split_manifest_sha256,
            "Stored external evaluation input pins differ from the receipt"
        );
        let dataset_bytes: Vec<u8> = db.query_row(
            "SELECT bytes FROM joint_developer_evaluation_snapshot_objects WHERE kind='dataset' AND sha256=?1",
            [&dataset_sha256],
            |row| row.get(0),
        )?;
        let manifest_bytes: Vec<u8> = db.query_row(
            "SELECT bytes FROM joint_developer_evaluation_snapshot_objects WHERE kind='manifest' AND sha256=?1",
            [&manifest_sha256],
            |row| row.get(0),
        )?;
        ensure!(
            dataset_bytes.len() <= MAX_JOINT_EXTERNAL_EVALUATION_DATASET_BYTES
                && manifest_bytes.len() <= MAX_JOINT_EXTERNAL_EVALUATION_MANIFEST_BYTES
                && super::sha256(&dataset_bytes) == receipt.dataset_sha256
                && super::sha256(&manifest_bytes) == receipt.split_manifest_sha256,
            "Stored external evaluation suite content failed integrity validation"
        );
        Ok(Some((dataset_bytes, manifest_bytes)))
    }

    fn validate_joint_developer_evaluation_pin(
        &self,
        evaluation_id: &str,
        candidate_id: &str,
        candidate_version: u32,
        artifact_sha256: &str,
    ) -> Result<JointDeveloperEvaluationReceipt> {
        let receipt = self.joint_developer_evaluation_receipt(evaluation_id)?;
        ensure!(
            receipt.id == evaluation_id
                && receipt.candidate_id == candidate_id
                && receipt.candidate_version == candidate_version
                && receipt.candidate_artifact_sha256 == artifact_sha256
                && receipt.passed
                && !receipt.independent_evaluation,
            "Joint developer selection requires a matching passing no-regression receipt"
        );
        Ok(receipt)
    }

    fn validate_joint_developer_selection_receipt(
        &self,
        selection: &NativeModelSelection,
    ) -> Result<()> {
        if selection.capability != "developer.agent" || selection.role != "expert" {
            return Ok(());
        }
        let (evaluation_id, legacy) = {
            let db = self.lock()?;
            let evaluation_id: Option<String> = db
                .query_row(
                "SELECT evaluation_id FROM joint_developer_candidate_selection_evaluations WHERE selection_id=?1",
                [&selection.id],
                |row| row.get::<_, String>(0),
            )
                .optional()?;
            let legacy = db.query_row(
                "SELECT EXISTS(SELECT 1 FROM joint_developer_candidate_selection_legacy WHERE selection_id=?1)",
                [&selection.id],
                |row| row.get::<_, bool>(0),
            )?;
            (evaluation_id, legacy)
        };
        match evaluation_id {
            Some(evaluation_id) => {
                self.validate_joint_developer_evaluation_pin(
                    &evaluation_id,
                    &selection.candidate_id,
                    selection.candidate_version,
                    &selection.artifact_sha256,
                )?;
                Ok(())
            }
            None if legacy => Ok(()),
            None => Err(anyhow!(
                "Joint developer selection has no matching evaluation receipt; pre-v48 selections are grandfathered only for pinned reload compatibility"
            )),
        }
    }

    /// Record a separate evaluator report as immutable operator-reviewed
    /// provenance. An exact report retry returns its original record after an
    /// unknown commit result. This does not attest evaluator identity or
    /// approve a model.
    pub fn record_native_candidate_evaluation(
        &self,
        candidate_id: &str,
        report_bytes: &[u8],
    ) -> Result<NativeCandidateEvaluation> {
        crate::security::authorize("human-cli", "model.register")?;
        ensure!(
            !candidate_id.is_empty() && candidate_id.len() <= 64,
            "Invalid candidate ID"
        );
        ensure!(
            !report_bytes.is_empty() && report_bytes.len() <= MAX_NATIVE_EVALUATION_REPORT_BYTES,
            "Evaluation report exceeds its byte limit"
        );
        let value = crate::strict_json::value(report_bytes, MAX_NATIVE_EVALUATION_REPORT_BYTES)?;
        if value.get("role").and_then(serde_json::Value::as_str) == Some("explorer") {
            let report: GraphExplorerEvaluationReport = serde_json::from_value(value)?;
            validate_graph_explorer_evaluation_report(&report)?;
            return self.record_graph_explorer_candidate_evaluation(
                candidate_id,
                report_bytes,
                report,
                None,
            );
        }
        if value.get("role").and_then(serde_json::Value::as_str) == Some("verifier") {
            return Err(anyhow!(
                "Graph Verifier evaluations require a supervised execution receipt"
            ));
        }
        if value.get("role").and_then(serde_json::Value::as_str) == Some("planner") {
            return Err(anyhow!(
                "Waypoint Planner evaluations require a supervised execution receipt"
            ));
        }
        let report: SolverEvaluationReport = serde_json::from_value(value)?;
        validate_solver_evaluation_report(&report)?;
        let report_sha256 = super::sha256(report_bytes);
        let created = now();
        let mut connection = self.lock()?;
        let tx = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let candidate: (u32, String, String, String) = tx
            .query_row(
                "SELECT version,artifact_sha256,architecture_id,architecture_revision FROM native_model_candidates WHERE id=?1 AND state='inactive' AND role='solver'",
                [candidate_id],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
            )
            .optional()?
            .ok_or_else(|| anyhow!("Unknown or non-inactive Solver candidate"))?;
        ensure!(
            report.artifact_sha256 == candidate.1
                && report.architecture_id == candidate.2
                && report.architecture_revision == candidate.3,
            "Evaluation report does not match the candidate artifact"
        );
        let existing: Option<(String, Vec<u8>)> = tx
            .query_row(
                "SELECT id,report_bytes FROM native_model_candidate_evaluations WHERE candidate_id=?1 AND report_sha256=?2",
                params![candidate_id, report_sha256],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()?;
        if let Some((id, existing_bytes)) = existing {
            ensure!(
                existing_bytes.as_slice() == report_bytes,
                "Stored report bytes do not match the retry"
            );
            tx.commit()?;
            drop(connection);
            return self.native_candidate_evaluation(&id);
        }
        let id = Uuid::new_v4().to_string();
        tx.execute(
            "INSERT INTO native_model_candidate_evaluations(id,candidate_id,candidate_version,artifact_sha256,evaluator_id,evaluator_revision,evaluator_sha256,snapshot_sha256,snapshot_split,snapshot_generator_id,snapshot_generator_revision,cases,successes,metric_name,metric_value,independent_evaluation,report_sha256,report_bytes,created) VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,0,?16,?17,?18)",
            params![id,candidate_id,candidate.0,candidate.1,report.evaluator_id,report.evaluator_revision,report.evaluator_sha256,report.snapshot_sha256,report.snapshot_split,report.snapshot_generator_id,report.snapshot_generator_revision,report.cases,report.successes,report.metric_name,report.metric_value,report_sha256,report_bytes,created],
        )?;
        tx.execute(
            "INSERT INTO native_model_candidate_evaluation_events(evaluation_id,kind,payload_json,created) VALUES(?1,'evaluation_recorded',?2,?3)",
            params![id,serde_json::to_string(&json!({"candidate_id":candidate_id,"candidate_version":candidate.0,"report_sha256":report_sha256,"independent_evaluation":false}))?,created],
        )?;
        tx.commit()?;
        #[cfg(test)]
        drop(connection);
        #[cfg(test)]
        native_candidate_evaluation_commit_test_barrier()?;
        #[cfg(not(test))]
        drop(connection);
        self.native_candidate_evaluation(&id)
    }

    /// Record a graph Explorer report together with the local supervisor's
    /// bounded-process receipt. The receipt is provenance only and does not
    /// establish sandboxing, evaluator independence, or model quality.
    pub fn record_native_candidate_evaluation_with_receipt(
        &self,
        candidate_id: &str,
        report_bytes: &[u8],
        receipt: &NativeEvaluationExecutionReceipt,
    ) -> Result<NativeCandidateEvaluation> {
        crate::security::authorize("human-cli", "model.register")?;
        ensure!(
            !candidate_id.is_empty() && candidate_id.len() <= 64,
            "Invalid candidate ID"
        );
        ensure!(
            !report_bytes.is_empty() && report_bytes.len() <= MAX_NATIVE_EVALUATION_REPORT_BYTES,
            "Evaluation report exceeds its byte limit"
        );
        let report_value =
            crate::strict_json::value(report_bytes, MAX_NATIVE_EVALUATION_REPORT_BYTES)?;
        match report_value.get("role").and_then(serde_json::Value::as_str) {
            Some("explorer") => {
                let report: GraphExplorerEvaluationReport = serde_json::from_value(report_value)?;
                validate_graph_explorer_evaluation_report(&report)?;
                validate_native_evaluation_receipt(receipt, &report, report_bytes)?;
                self.record_graph_explorer_candidate_evaluation(
                    candidate_id,
                    report_bytes,
                    report,
                    Some(receipt),
                )
            }
            Some("verifier") => {
                let report: GraphVerifierEvaluationReport = serde_json::from_value(report_value)?;
                validate_graph_verifier_evaluation_report(&report)?;
                validate_graph_verifier_evaluation_receipt(receipt, &report, report_bytes)?;
                self.record_graph_verifier_candidate_evaluation(
                    candidate_id,
                    report_bytes,
                    report,
                    receipt,
                )
            }
            Some("planner") => {
                let report: WaypointPlannerEvaluationReport =
                    serde_json::from_value(report_value)?;
                validate_waypoint_planner_evaluation_report(&report)?;
                validate_waypoint_planner_evaluation_receipt(receipt, &report, report_bytes)?;
                self.record_waypoint_planner_candidate_evaluation(
                    candidate_id,
                    report_bytes,
                    report,
                    receipt,
                )
            }
            _ => Err(anyhow!(
                "Execution receipts are supported only for graph Explorer, graph Verifier, and waypoint Planner reports"
            )),
        }
    }

    fn record_waypoint_planner_candidate_evaluation(
        &self,
        candidate_id: &str,
        report_bytes: &[u8],
        report: WaypointPlannerEvaluationReport,
        receipt: &NativeEvaluationExecutionReceipt,
    ) -> Result<NativeCandidateEvaluation> {
        let report_sha256 = super::sha256(report_bytes);
        let created = now();
        let mut connection = self.lock()?;
        let tx = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let candidate: (u32, String, String, String, String) = tx
            .query_row(
                "SELECT version,artifact_sha256,architecture_id,architecture_revision,capability FROM native_model_candidates WHERE id=?1 AND state='inactive' AND role='planner'",
                [candidate_id],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?, row.get(4)?)),
            )
            .optional()?
            .ok_or_else(|| anyhow!("Unknown or non-inactive Planner candidate"))?;
        ensure!(
            report.artifact_sha256 == candidate.1
                && report.architecture_id == candidate.2
                && report.architecture_revision == candidate.3
                && candidate.4 == "waypoint.plan",
            "Evaluation report does not match the candidate artifact"
        );
        let existing: Option<(String, Vec<u8>, Option<String>)> = tx
            .query_row(
                "SELECT id,report_bytes,execution_receipt_json FROM native_waypoint_planner_candidate_evaluations WHERE candidate_id=?1 AND report_sha256=?2",
                params![candidate_id, report_sha256],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .optional()?;
        if let Some((id, existing_bytes, existing_receipt)) = existing {
            ensure!(
                existing_bytes.as_slice() == report_bytes,
                "Stored report bytes do not match the retry"
            );
            let expected_receipt = serde_json::to_string(receipt)?;
            ensure!(
                existing_receipt.as_deref() == Some(expected_receipt.as_str()),
                "Stored evaluation receipt does not match the retry"
            );
            tx.commit()?;
            drop(connection);
            return self.native_candidate_evaluation(&id);
        }
        let id = Uuid::new_v4().to_string();
        let receipt_json = serde_json::to_string(receipt)?;
        let receipt_sha256 = super::sha256(receipt_json.as_bytes());
        tx.execute(
            "INSERT INTO native_waypoint_planner_candidate_evaluations(id,candidate_id,candidate_version,artifact_sha256,evaluator_id,evaluator_revision,evaluator_sha256,snapshot_sha256,snapshot_split,snapshot_generator_id,snapshot_generator_revision,cases,successes,metric_name,metric_value,independent_evaluation,report_sha256,report_bytes,created,execution_receipt_json,execution_receipt_sha256) VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,0,?16,?17,?18,?19,?20)",
            params![id,candidate_id,candidate.0,candidate.1,report.evaluator_id,report.evaluator_revision,report.evaluator_sha256,report.snapshot_sha256,report.snapshot_split,report.snapshot_generator_id,report.snapshot_generator_revision,report.cases,report.successes,report.metric_name,report.metric_value,report_sha256,report_bytes,created,receipt_json,receipt_sha256],
        )?;
        tx.execute(
            "INSERT INTO native_waypoint_planner_candidate_evaluation_events(evaluation_id,kind,payload_json,created) VALUES(?1,'evaluation_recorded',?2,?3)",
            params![id,serde_json::to_string(&json!({"candidate_id":candidate_id,"candidate_version":candidate.0,"report_sha256":report_sha256,"independent_evaluation":false}))?,created],
        )?;
        tx.commit()?;
        drop(connection);
        self.native_candidate_evaluation(&id)
    }

    fn record_graph_verifier_candidate_evaluation(
        &self,
        candidate_id: &str,
        report_bytes: &[u8],
        report: GraphVerifierEvaluationReport,
        receipt: &NativeEvaluationExecutionReceipt,
    ) -> Result<NativeCandidateEvaluation> {
        let report_sha256 = super::sha256(report_bytes);
        let created = now();
        let mut connection = self.lock()?;
        let tx = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let candidate: (u32, String, String, String, String) = tx
            .query_row(
                "SELECT version,artifact_sha256,architecture_id,architecture_revision,capability FROM native_model_candidates WHERE id=?1 AND state='inactive' AND role='verifier'",
                [candidate_id],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?, row.get(4)?)),
            )
            .optional()?
            .ok_or_else(|| anyhow!("Unknown or non-inactive Verifier candidate"))?;
        ensure!(
            report.artifact_sha256 == candidate.1
                && report.architecture_id == candidate.2
                && report.architecture_revision == candidate.3
                && candidate.4 == "path.assess",
            "Evaluation report does not match the candidate artifact"
        );
        let existing: Option<(String, Vec<u8>, Option<String>)> = tx
            .query_row(
                "SELECT id,report_bytes,execution_receipt_json FROM native_graph_verifier_candidate_evaluations WHERE candidate_id=?1 AND report_sha256=?2",
                params![candidate_id, report_sha256],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .optional()?;
        if let Some((id, existing_bytes, existing_receipt)) = existing {
            ensure!(
                existing_bytes.as_slice() == report_bytes,
                "Stored report bytes do not match the retry"
            );
            let expected_receipt = serde_json::to_string(receipt)?;
            ensure!(
                existing_receipt.as_deref() == Some(expected_receipt.as_str()),
                "Stored evaluation receipt does not match the retry"
            );
            tx.commit()?;
            drop(connection);
            return self.native_candidate_evaluation(&id);
        }
        let id = Uuid::new_v4().to_string();
        let receipt_json = serde_json::to_string(receipt)?;
        let receipt_sha256 = super::sha256(receipt_json.as_bytes());
        tx.execute(
            "INSERT INTO native_graph_verifier_candidate_evaluations(id,candidate_id,candidate_version,artifact_sha256,evaluator_id,evaluator_revision,evaluator_sha256,snapshot_sha256,snapshot_split,snapshot_generator_id,snapshot_generator_revision,cases,successes,metric_name,metric_value,independent_evaluation,report_sha256,report_bytes,created,execution_receipt_json,execution_receipt_sha256) VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,0,?16,?17,?18,?19,?20)",
            params![id,candidate_id,candidate.0,candidate.1,report.evaluator_id,report.evaluator_revision,report.evaluator_sha256,report.snapshot_sha256,report.snapshot_split,report.snapshot_generator_id,report.snapshot_generator_revision,report.cases,report.successes,report.metric_name,report.metric_value,report_sha256,report_bytes,created,receipt_json,receipt_sha256],
        )?;
        tx.execute(
            "INSERT INTO native_graph_verifier_candidate_evaluation_events(evaluation_id,kind,payload_json,created) VALUES(?1,'evaluation_recorded',?2,?3)",
            params![id,serde_json::to_string(&json!({"candidate_id":candidate_id,"candidate_version":candidate.0,"report_sha256":report_sha256,"independent_evaluation":false}))?,created],
        )?;
        tx.commit()?;
        drop(connection);
        self.native_candidate_evaluation(&id)
    }

    fn record_graph_explorer_candidate_evaluation(
        &self,
        candidate_id: &str,
        report_bytes: &[u8],
        report: GraphExplorerEvaluationReport,
        receipt: Option<&NativeEvaluationExecutionReceipt>,
    ) -> Result<NativeCandidateEvaluation> {
        let report_sha256 = super::sha256(report_bytes);
        let created = now();
        let mut connection = self.lock()?;
        let tx = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let candidate: (u32, String, String, String, String) = tx
            .query_row(
                "SELECT version,artifact_sha256,architecture_id,architecture_revision,capability FROM native_model_candidates WHERE id=?1 AND state='inactive' AND role='explorer'",
                [candidate_id],
                |row| {
                    Ok((
                        row.get(0)?,
                        row.get(1)?,
                        row.get(2)?,
                        row.get(3)?,
                        row.get(4)?,
                    ))
                },
            )
            .optional()?
            .ok_or_else(|| anyhow!("Unknown or non-inactive Explorer candidate"))?;
        ensure!(
            report.artifact_sha256 == candidate.1
                && report.architecture_id == candidate.2
                && report.architecture_revision == candidate.3
                && candidate.4 == "path.explore",
            "Evaluation report does not match the candidate artifact"
        );
        let existing: Option<(String, Vec<u8>, Option<String>)> = tx
            .query_row(
                "SELECT id,report_bytes,execution_receipt_json FROM native_graph_explorer_candidate_evaluations WHERE candidate_id=?1 AND report_sha256=?2",
                params![candidate_id, report_sha256],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .optional()?;
        if let Some((id, existing_bytes, existing_receipt)) = existing {
            ensure!(
                existing_bytes.as_slice() == report_bytes,
                "Stored report bytes do not match the retry"
            );
            if let Some(receipt) = receipt {
                let expected_receipt = serde_json::to_string(receipt)?;
                ensure!(
                    existing_receipt.as_deref() == Some(expected_receipt.as_str()),
                    "Stored evaluation receipt does not match the retry"
                );
            }
            tx.commit()?;
            drop(connection);
            return self.native_candidate_evaluation(&id);
        }
        let id = Uuid::new_v4().to_string();
        let receipt_json = receipt.map(serde_json::to_string).transpose()?;
        let receipt_sha256 = receipt_json
            .as_deref()
            .map(|value| super::sha256(value.as_bytes()));
        tx.execute(
            "INSERT INTO native_graph_explorer_candidate_evaluations(id,candidate_id,candidate_version,artifact_sha256,evaluator_id,evaluator_revision,evaluator_sha256,snapshot_sha256,snapshot_split,snapshot_generator_id,snapshot_generator_revision,cases,successes,metric_name,metric_value,independent_evaluation,report_sha256,report_bytes,created,execution_receipt_json,execution_receipt_sha256) VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,0,?16,?17,?18,?19,?20)",
            params![id,candidate_id,candidate.0,candidate.1,report.evaluator_id,report.evaluator_revision,report.evaluator_sha256,report.snapshot_sha256,report.snapshot_split,report.snapshot_generator_id,report.snapshot_generator_revision,report.cases,report.successes,report.metric_name,report.metric_value,report_sha256,report_bytes,created,receipt_json,receipt_sha256],
        )?;
        tx.execute(
            "INSERT INTO native_graph_explorer_candidate_evaluation_events(evaluation_id,kind,payload_json,created) VALUES(?1,'evaluation_recorded',?2,?3)",
            params![id,serde_json::to_string(&json!({"candidate_id":candidate_id,"candidate_version":candidate.0,"report_sha256":report_sha256,"independent_evaluation":false}))?,created],
        )?;
        tx.commit()?;
        drop(connection);
        self.native_candidate_evaluation(&id)
    }

    pub fn native_candidate_evaluation(
        &self,
        evaluation_id: &str,
    ) -> Result<NativeCandidateEvaluation> {
        crate::security::authorize("human-cli", "model.select")?;
        let db = self.lock()?;
        let row: NativeCandidateEvaluation = db.query_row(
            "SELECT id,candidate_id,candidate_version,artifact_sha256,evaluator_id,evaluator_revision,evaluator_sha256,snapshot_sha256,snapshot_split,snapshot_generator_id,snapshot_generator_revision,cases,successes,metric_name,metric_value,independent_evaluation,report_sha256,length(report_bytes),execution_receipt_json,execution_receipt_sha256,created FROM native_model_candidate_evaluations WHERE id=?1 UNION ALL SELECT id,candidate_id,candidate_version,artifact_sha256,evaluator_id,evaluator_revision,evaluator_sha256,snapshot_sha256,snapshot_split,snapshot_generator_id,snapshot_generator_revision,cases,successes,metric_name,metric_value,independent_evaluation,report_sha256,length(report_bytes),execution_receipt_json,execution_receipt_sha256,created FROM native_graph_explorer_candidate_evaluations WHERE id=?1 UNION ALL SELECT id,candidate_id,candidate_version,artifact_sha256,evaluator_id,evaluator_revision,evaluator_sha256,snapshot_sha256,snapshot_split,snapshot_generator_id,snapshot_generator_revision,cases,successes,metric_name,metric_value,independent_evaluation,report_sha256,length(report_bytes),execution_receipt_json,execution_receipt_sha256,created FROM native_graph_verifier_candidate_evaluations WHERE id=?1 UNION ALL SELECT id,candidate_id,candidate_version,artifact_sha256,evaluator_id,evaluator_revision,evaluator_sha256,snapshot_sha256,snapshot_split,snapshot_generator_id,snapshot_generator_revision,cases,successes,metric_name,metric_value,independent_evaluation,report_sha256,length(report_bytes),execution_receipt_json,execution_receipt_sha256,created FROM native_waypoint_planner_candidate_evaluations WHERE id=?1 LIMIT 1",
            [evaluation_id],
            |row| {
                let receipt_json: Option<String> = row.get(18)?;
                let execution_receipt = receipt_json
                    .as_deref()
                    .map(serde_json::from_str)
                    .transpose()
                    .map_err(|error| rusqlite::Error::FromSqlConversionFailure(
                        18,
                        rusqlite::types::Type::Text,
                        Box::new(error),
                    ))?;
                Ok(NativeCandidateEvaluation {
                    id: row.get(0)?, candidate_id: row.get(1)?, candidate_version: row.get(2)?,
                    artifact_sha256: row.get(3)?, evaluator_id: row.get(4)?, evaluator_revision: row.get(5)?,
                    evaluator_sha256: row.get(6)?, snapshot_sha256: row.get(7)?, snapshot_split: row.get(8)?,
                    snapshot_generator_id: row.get(9)?, snapshot_generator_revision: row.get(10)?,
                    cases: row.get(11)?, successes: row.get(12)?, metric_name: row.get(13)?,
                    metric_value: row.get(14)?, independent_evaluation: row.get(15)?, report_sha256: row.get(16)?,
                    report_bytes: row.get::<_, i64>(17)? as u64, execution_receipt,
                    execution_receipt_sha256: row.get(19)?, created: row.get(20)?,
                })
            },
        ).optional()?.ok_or_else(|| anyhow!("Unknown candidate evaluation"))?;
        ensure!(
            row.execution_receipt.is_some() == row.execution_receipt_sha256.is_some(),
            "Stored evaluator receipt hash is incomplete"
        );
        if let (Some(receipt), Some(receipt_sha256)) =
            (&row.execution_receipt, &row.execution_receipt_sha256)
        {
            ensure!(
                super::sha256(&serde_json::to_vec(receipt)?) == *receipt_sha256,
                "Stored evaluator receipt checksum mismatch"
            );
        }
        let bytes: Vec<u8> = db.query_row(
            "SELECT report_bytes FROM (SELECT id,report_bytes FROM native_model_candidate_evaluations UNION ALL SELECT id,report_bytes FROM native_graph_explorer_candidate_evaluations UNION ALL SELECT id,report_bytes FROM native_graph_verifier_candidate_evaluations UNION ALL SELECT id,report_bytes FROM native_waypoint_planner_candidate_evaluations) WHERE id=?1",
            [evaluation_id],
            |row| row.get(0),
        )?;
        ensure!(
            bytes.len() as u64 == row.report_bytes && super::sha256(&bytes) == row.report_sha256,
            "Stored evaluation report integrity check failed"
        );
        Ok(row)
    }

    pub fn native_candidate_evaluations(
        &self,
        candidate_id: &str,
    ) -> Result<Vec<NativeCandidateEvaluation>> {
        crate::security::authorize("human-cli", "model.select")?;
        let ids = {
            let db = self.lock()?;
            let mut statement = db.prepare(
                "SELECT id FROM (SELECT id,candidate_id,created FROM native_model_candidate_evaluations UNION ALL SELECT id,candidate_id,created FROM native_graph_explorer_candidate_evaluations UNION ALL SELECT id,candidate_id,created FROM native_graph_verifier_candidate_evaluations UNION ALL SELECT id,candidate_id,created FROM native_waypoint_planner_candidate_evaluations) WHERE candidate_id=?1 ORDER BY created,id LIMIT 4096",
            )?;
            let rows = statement
                .query_map([candidate_id], |row| row.get::<_, String>(0))?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            rows
        };
        ids.iter()
            .map(|evaluation_id| self.native_candidate_evaluation(evaluation_id))
            .collect()
    }

    pub fn native_candidate_evaluation_report(&self, evaluation_id: &str) -> Result<Vec<u8>> {
        let metadata = self.native_candidate_evaluation(evaluation_id)?;
        let db = self.lock()?;
        let bytes: Vec<u8> = db.query_row(
            "SELECT report_bytes FROM (SELECT id,report_bytes FROM native_model_candidate_evaluations UNION ALL SELECT id,report_bytes FROM native_graph_explorer_candidate_evaluations UNION ALL SELECT id,report_bytes FROM native_graph_verifier_candidate_evaluations UNION ALL SELECT id,report_bytes FROM native_waypoint_planner_candidate_evaluations) WHERE id=?1",
            [evaluation_id],
            |row| row.get(0),
        )?;
        ensure!(
            super::sha256(&bytes) == metadata.report_sha256,
            "Stored report hash mismatch"
        );
        Ok(bytes)
    }

    /// Append an operator-approved selection pin for one exact inactive
    /// candidate. The history does not change candidate state or prove safety.
    #[allow(clippy::too_many_arguments)]
    pub fn select_native_candidate(
        &self,
        candidate_id: &str,
        capability: &str,
        role: &str,
        candidate_version: u32,
        artifact_sha256: &str,
        expected_revision: u32,
        human_approve: bool,
        artifact_root: &Path,
    ) -> Result<NativeModelSelection> {
        self.select_native_candidate_with_gap(
            candidate_id,
            capability,
            role,
            candidate_version,
            artifact_sha256,
            expected_revision,
            human_approve,
            artifact_root,
            None,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn select_joint_developer_candidate(
        &self,
        candidate_id: &str,
        candidate_version: u32,
        artifact_sha256: &str,
        evaluation_id: &str,
        expected_revision: u32,
        human_approve: bool,
        artifact_root: &Path,
    ) -> Result<NativeModelSelection> {
        self.select_native_candidate_with_gap(
            candidate_id,
            "developer.agent",
            "expert",
            candidate_version,
            artifact_sha256,
            expected_revision,
            human_approve,
            artifact_root,
            None,
            Some(evaluation_id),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn select_native_candidate_from_gap(
        &self,
        candidate_id: &str,
        capability: &str,
        role: &str,
        candidate_version: u32,
        artifact_sha256: &str,
        expected_revision: u32,
        human_approve: bool,
        artifact_root: &Path,
        task_id: &str,
        gap_event_id: i64,
        gap_checksum: &str,
    ) -> Result<NativeModelSelection> {
        crate::security::authorize("human-cli", "candidate.prepare")?;
        Uuid::parse_str(task_id)?;
        ensure!(
            gap_event_id > 0 && valid_sha256(gap_checksum),
            "Gap provenance reference is malformed"
        );
        self.select_native_candidate_with_gap(
            candidate_id,
            capability,
            role,
            candidate_version,
            artifact_sha256,
            expected_revision,
            human_approve,
            artifact_root,
            Some((task_id, gap_event_id, gap_checksum)),
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn select_native_candidate_with_gap(
        &self,
        candidate_id: &str,
        capability: &str,
        role: &str,
        candidate_version: u32,
        artifact_sha256: &str,
        expected_revision: u32,
        human_approve: bool,
        artifact_root: &Path,
        gap_reference: Option<(&str, i64, &str)>,
        joint_evaluation_id: Option<&str>,
    ) -> Result<NativeModelSelection> {
        crate::security::authorize("human-cli", "model.select")?;
        ensure!(human_approve, "Native model selection requires --approve");
        validate_selection_key(capability, role)?;

        // Verify the exact candidate, its completed job provenance and its
        // content-addressed artifact before making a durable selection record.
        let (candidate, _) = self.native_candidate_bundle(candidate_id, artifact_root)?;
        ensure!(
            candidate.capability == capability
                && candidate.role == role
                && candidate.version == candidate_version
                && candidate.artifact_sha256 == artifact_sha256,
            "Native candidate does not match the requested capability, role, version and artifact"
        );
        if capability == "developer.agent" && role == "expert" {
            let evaluation_id = joint_evaluation_id.context(
                "Selecting a joint developer candidate requires an exact evaluation receipt",
            )?;
            self.validate_joint_developer_evaluation_pin(
                evaluation_id,
                candidate_id,
                candidate_version,
                artifact_sha256,
            )?;
        } else {
            ensure!(
                joint_evaluation_id.is_none(),
                "Evaluation receipt is only valid for a joint developer candidate"
            );
        }
        let created = now();
        let mut connection = self.lock()?;
        let tx = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        if let Some((task_id, gap_event_id, gap_checksum)) = gap_reference {
            let raw: String = tx.query_row(
                "SELECT e.payload FROM events e JOIN tasks t ON t.id=e.task_id WHERE e.id=?1 AND e.task_id=?2 AND e.kind='capability_gap' AND e.source='praxis'",
                params![gap_event_id, task_id],
                |row| row.get(0),
            )?;
            ensure!(
                super::sha256(raw.as_bytes()) == gap_checksum,
                "Recorded capability gap changed before candidate selection"
            );
            let payload = crate::strict_json::value(raw.as_bytes(), 16_000)?;
            let missing = payload["missing"]
                .as_array()
                .ok_or_else(|| anyhow!("Recorded capability gap is malformed"))?;
            ensure!(
                missing
                    .iter()
                    .any(|entry| entry.as_str() == Some(capability)),
                "Recorded capability gap does not contain the selected capability"
            );
        }
        let current: Option<(String, u32)> = tx
            .query_row(
                "SELECT id,revision FROM native_model_selections WHERE capability=?1 AND role=?2 ORDER BY revision DESC LIMIT 1",
                params![capability, role],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()?;
        let (previous_selection_id, current_revision) = match current {
            Some((id, revision)) => (Some(id), revision),
            None => (None, 0),
        };
        ensure!(
            expected_revision == current_revision,
            "Native model selection revision changed"
        );
        let candidate_matches: bool = tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM native_model_candidates WHERE id=?1 AND capability=?2 AND role=?3 AND version=?4 AND artifact_sha256=?5 AND state='inactive')",
            params![candidate.id, capability, role, candidate_version, artifact_sha256],
            |row| row.get(0),
        )?;
        ensure!(
            candidate_matches,
            "Native candidate changed before selection"
        );
        ensure!(
            !native_candidate_disposed(&tx, candidate_id)?,
            "Disposed native candidates cannot be selected"
        );
        let revision = current_revision
            .checked_add(1)
            .filter(|revision| *revision <= 1_000_000)
            .ok_or_else(|| anyhow!("Native model selection revision exhausted"))?;
        let selection = NativeModelSelection {
            id: Uuid::new_v4().to_string(),
            capability: capability.to_owned(),
            role: role.to_owned(),
            revision,
            action: "select".into(),
            candidate_id: candidate.id,
            candidate_version: candidate.version,
            artifact_sha256: candidate.artifact_sha256,
            previous_selection_id,
            rollback_target_selection_id: None,
            created,
        };
        insert_native_model_selection(&tx, &selection)?;
        if let Some(evaluation_id) = joint_evaluation_id {
            tx.execute(
                "INSERT INTO joint_developer_candidate_selection_evaluations(selection_id,evaluation_id,created) VALUES(?1,?2,?3)",
                params![selection.id, evaluation_id, created],
            )?;
        }
        if let Some((task_id, gap_event_id, gap_checksum)) = gap_reference {
            let payload = json!({
                "format_version":1,
                "capability":capability,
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
                "INSERT INTO events(task_id,kind,source,payload,created) VALUES(?1,'native_candidate_selected_from_gap','human-cli',?2,?3)",
                params![task_id, raw, created],
            )?;
        }
        tx.commit()?;
        #[cfg(test)]
        drop(connection);
        #[cfg(test)]
        native_candidate_selection_commit_test_barrier()?;
        #[cfg(not(test))]
        drop(connection);
        self.native_candidate_selection(&selection.id)
    }

    /// Append a new pin to a prior selection for the same capability and role.
    /// The target bundle is revalidated before the transaction is committed.
    pub fn rollback_native_candidate_selection(
        &self,
        capability: &str,
        role: &str,
        target_selection_id: &str,
        expected_revision: u32,
        human_approve: bool,
        artifact_root: &Path,
    ) -> Result<NativeModelSelection> {
        crate::security::authorize("human-cli", "model.select")?;
        ensure!(human_approve, "Native model rollback requires --approve");
        validate_selection_key(capability, role)?;
        Uuid::parse_str(target_selection_id)?;
        let target = self.native_candidate_selection(target_selection_id)?;
        ensure!(
            target.capability == capability && target.role == role,
            "Rollback target belongs to another capability or role"
        );
        let (candidate, _) = self.native_candidate_bundle(&target.candidate_id, artifact_root)?;
        ensure!(
            candidate.capability == target.capability
                && candidate.role == target.role
                && candidate.version == target.candidate_version
                && candidate.artifact_sha256 == target.artifact_sha256,
            "Rollback target candidate no longer matches its pinned artifact"
        );
        let created = now();
        let mut connection = self.lock()?;
        let tx = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let current: Option<(String, u32)> = tx
            .query_row(
                "SELECT id,revision FROM native_model_selections WHERE capability=?1 AND role=?2 ORDER BY revision DESC LIMIT 1",
                params![capability, role],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()?;
        let (previous_selection_id, current_revision) = current
            .map(|(id, revision)| (Some(id), revision))
            .unwrap_or((None, 0));
        ensure!(
            expected_revision == current_revision,
            "Native model selection revision changed"
        );
        let target_revision: Option<u32> = tx
            .query_row(
                "SELECT revision FROM native_model_selections WHERE id=?1 AND capability=?2 AND role=?3 AND candidate_id=?4 AND candidate_version=?5 AND artifact_sha256=?6",
                params![target.id, capability, role, target.candidate_id, target.candidate_version, target.artifact_sha256],
                |row| row.get(0),
            )
            .optional()?;
        ensure!(
            target_revision.is_some_and(|revision| revision < current_revision),
            "Rollback target must be an earlier selection for the same capability and role"
        );
        ensure!(
            !native_candidate_disposed(&tx, &target.candidate_id)?,
            "Disposed native candidates cannot be restored by rollback"
        );
        let revision = current_revision
            .checked_add(1)
            .filter(|revision| *revision <= 1_000_000)
            .ok_or_else(|| anyhow!("Native model selection revision exhausted"))?;
        let selection = NativeModelSelection {
            id: Uuid::new_v4().to_string(),
            capability: capability.to_owned(),
            role: role.to_owned(),
            revision,
            action: "rollback".into(),
            candidate_id: target.candidate_id,
            candidate_version: target.candidate_version,
            artifact_sha256: target.artifact_sha256,
            previous_selection_id,
            rollback_target_selection_id: Some(target.id.clone()),
            created,
        };
        insert_native_model_selection(&tx, &selection)?;
        if capability == "developer.agent" && role == "expert" {
            let evaluation_id: Option<String> = tx.query_row(
                "SELECT evaluation_id FROM joint_developer_candidate_selection_evaluations WHERE selection_id=?1",
                [&target.id],
                |row| row.get(0),
            ).optional()?;
            let evaluation_id = evaluation_id.context(
                "A pre-v48 joint developer selection can continue loading its exact pin but cannot be rolled back to without a new passing evaluation receipt",
            )?;
            tx.execute(
                "INSERT INTO joint_developer_candidate_selection_evaluations(selection_id,evaluation_id,created) VALUES(?1,?2,?3)",
                params![selection.id, evaluation_id, created],
            )?;
        }
        tx.commit()?;
        #[cfg(test)]
        drop(connection);
        #[cfg(test)]
        native_candidate_selection_commit_test_barrier()?;
        #[cfg(not(test))]
        drop(connection);
        self.native_candidate_selection(&selection.id)
    }

    pub fn native_candidate_selection_current(
        &self,
        capability: &str,
        role: &str,
    ) -> Result<Option<NativeModelSelection>> {
        crate::security::authorize("human-cli", "model.select")?;
        self.native_candidate_selection_current_for_runtime(capability, role)
    }

    /// Read the exact current selection for runtime identity checks. This
    /// exposes metadata only; it neither loads nor authorizes candidate use.
    /// The caller must still enforce task capability, artifact and policy
    /// checks before inference.
    pub(crate) fn native_candidate_selection_current_for_runtime(
        &self,
        capability: &str,
        role: &str,
    ) -> Result<Option<NativeModelSelection>> {
        validate_selection_key(capability, role)?;
        let db = self.lock()?;
        let selection = db
            .query_row(
                "SELECT id,capability,role,revision,action,candidate_id,candidate_version,artifact_sha256,previous_selection_id,rollback_target_selection_id,created FROM native_model_selections WHERE capability=?1 AND role=?2 ORDER BY revision DESC LIMIT 1",
                params![capability, role],
                selection_from_row,
            )
            .optional()?;
        drop(db);
        if let Some(selection) = &selection {
            self.validate_joint_developer_selection_receipt(selection)?;
        }
        Ok(selection)
    }

    pub fn native_candidate_selection_history(
        &self,
        capability: &str,
        role: &str,
    ) -> Result<Vec<NativeModelSelection>> {
        crate::security::authorize("human-cli", "model.select")?;
        validate_selection_key(capability, role)?;
        let db = self.lock()?;
        let mut statement = db.prepare(
            "SELECT id,capability,role,revision,action,candidate_id,candidate_version,artifact_sha256,previous_selection_id,rollback_target_selection_id,created FROM native_model_selections WHERE capability=?1 AND role=?2 ORDER BY revision LIMIT 1024",
        )?;
        let rows = statement.query_map(params![capability, role], selection_from_row)?;
        let selections = rows.collect::<rusqlite::Result<Vec<_>>>()?;
        drop(statement);
        drop(db);
        for selection in &selections {
            self.validate_joint_developer_selection_receipt(selection)?;
        }
        Ok(selections)
    }

    pub fn native_candidate_selection(&self, selection_id: &str) -> Result<NativeModelSelection> {
        crate::security::authorize("human-cli", "model.select")?;
        Uuid::parse_str(selection_id)?;
        let db = self.lock()?;
        let selection = db.query_row(
            "SELECT id,capability,role,revision,action,candidate_id,candidate_version,artifact_sha256,previous_selection_id,rollback_target_selection_id,created FROM native_model_selections WHERE id=?1",
            [selection_id],
            selection_from_row,
        )
        .optional()?
        .ok_or_else(|| anyhow!("Unknown native model selection"))?;
        drop(db);
        self.validate_joint_developer_selection_receipt(&selection)?;
        Ok(selection)
    }

    /// Validate a completed job artifact and record it as an inactive native
    /// candidate. The job's evaluator is retained as provenance, not approval.
    pub fn register_native_candidate(
        &self,
        job_id: &str,
        artifact_root: &Path,
    ) -> Result<NativeModelCandidate> {
        let job = self.training_job(job_id)?;
        let parents = match job.spec.trainer_config.as_ref() {
            Some(training_jobs::TrainingJobConfig::JointDeveloperEpisodes {
                parent_candidates,
                ..
            }) => parent_candidates.as_slice(),
            _ => &[],
        };
        self.register_native_candidate_with_lineage(
            job_id,
            artifact_root,
            parents,
            if parents.is_empty() {
                "independent"
            } else {
                "fine_tuning"
            },
        )
    }

    /// Register a completed artifact as an inactive descendant of retained,
    /// exact parent candidates. Parent pins and the child candidate are stored
    /// in one transaction; this records derivation provenance only and does not
    /// select or activate either model.
    pub fn register_native_candidate_from_parents(
        &self,
        job_id: &str,
        artifact_root: &Path,
        parents: &[NativeModelParentPin],
        derivation_kind: &str,
    ) -> Result<NativeModelCandidate> {
        ensure!(
            !parents.is_empty(),
            "Derived candidate registration requires at least one parent pin"
        );
        let job = self.training_job(job_id)?;
        let spec_parents = match job.spec.trainer_config.as_ref() {
            Some(training_jobs::TrainingJobConfig::JointDeveloperEpisodes {
                parent_candidates,
                ..
            }) => parent_candidates.as_slice(),
            _ => &[],
        };
        let is_joint_developer_job =
            job.spec.trainer_id == training_jobs::JOINT_DEVELOPER_TRAINER_ID;
        ensure!(
            if is_joint_developer_job {
                spec_parents == parents
            } else {
                spec_parents.is_empty() || spec_parents == parents
            },
            "Registration parent pins differ from the immutable training job"
        );
        self.register_native_candidate_with_lineage(job_id, artifact_root, parents, derivation_kind)
    }

    fn register_native_candidate_with_lineage(
        &self,
        job_id: &str,
        artifact_root: &Path,
        parents: &[NativeModelParentPin],
        derivation_kind: &str,
    ) -> Result<NativeModelCandidate> {
        crate::security::authorize("human-cli", "model.register")?;
        ensure!(
            parents.len() <= 4,
            "A native candidate may pin at most four parent artifacts"
        );
        ensure!(
            if parents.is_empty() {
                derivation_kind == "independent"
            } else {
                matches!(
                    derivation_kind,
                    "specialization" | "fine_tuning" | "distillation" | "merge"
                )
            },
            "Native candidate derivation kind is invalid"
        );
        let mut parent_pins = parents.to_vec();
        parent_pins.sort();
        ensure!(
            parent_pins.windows(2).all(|pair| pair[0].id != pair[1].id),
            "Native candidate parent pins must be unique"
        );
        for parent in &parent_pins {
            ensure!(
                Uuid::parse_str(&parent.id).is_ok_and(|parsed| parsed.to_string() == parent.id)
                    && (1..=1_000_000).contains(&parent.version)
                    && valid_sha256(&parent.artifact_sha256),
                "Native candidate parent identity is malformed"
            );
        }
        let job = self.training_job(job_id)?;
        ensure!(
            job.state == TrainingJobState::Completed,
            "Only completed training jobs can register candidates"
        );
        let praxis_maze_dispatch_candidate =
            job.spec.trainer_id == training_jobs::PRAXIS_MAZE_DISPATCH_TRAINER_ID;
        let praxis_graph_dispatch_candidate =
            job.spec.trainer_id == training_jobs::PRAXIS_GRAPH_DISPATCH_TRAINER_ID;
        let noesis_graph_path_candidate =
            job.spec.trainer_id == training_jobs::NOESIS_GRAPH_PATH_TRAINER_ID;
        let noesis_graph_explorer_candidate =
            job.spec.trainer_id == training_jobs::NOESIS_GRAPH_EXPLORER_TRAINER_ID;
        let noesis_graph_verifier_candidate =
            job.spec.trainer_id == training_jobs::NOESIS_GRAPH_VERIFIER_TRAINER_ID;
        let noesis_graph_critic_candidate =
            job.spec.trainer_id == training_jobs::NOESIS_GRAPH_CRITIC_TRAINER_ID;
        let noesis_waypoint_planner_candidate =
            job.spec.trainer_id == training_jobs::NOESIS_WAYPOINT_PLANNER_TRAINER_ID;
        let noesis_waypoint_reflector_candidate =
            job.spec.trainer_id == training_jobs::NOESIS_WAYPOINT_REFLECTOR_TRAINER_ID;
        let joint_developer_candidate =
            job.spec.trainer_id == training_jobs::JOINT_DEVELOPER_TRAINER_ID;
        let praxis_candidate = job.spec.trainer_id
            == training_jobs::PRAXIS_ORCHESTRATION_TRAINER_ID
            || praxis_maze_dispatch_candidate
            || praxis_graph_dispatch_candidate;
        ensure!(
            job.spec.format_version == 2
                && if joint_developer_candidate {
                    job.spec.trainer_revision == training_jobs::JOINT_DEVELOPER_TRAINER_REVISION
                        && job.spec.role == "expert"
                        && job.spec.capability == "developer.agent"
                        && job.spec.architecture_id
                            == training_jobs::JOINT_DEVELOPER_ARCHITECTURE_ID
                        && job.spec.architecture_revision
                            == training_jobs::JOINT_DEVELOPER_ARCHITECTURE_REVISION
                        && matches!(
                            job.spec.trainer_config.as_ref(),
                            Some(training_jobs::TrainingJobConfig::JointDeveloperEpisodes { .. })
                        )
                } else if praxis_candidate {
                    if praxis_graph_dispatch_candidate {
                        training_jobs::supports_praxis_graph_dispatch_revision(
                            &job.spec.trainer_revision,
                        ) && job.spec.role == "praxis"
                            && job.spec.capability == "path.executor.dispatch.v1"
                            && job.spec.architecture_id
                                == training_jobs::PRAXIS_ORCHESTRATION_ARCHITECTURE_ID
                            && job.spec.trainer_config.as_ref().is_some_and(|config| {
                                matches!(
                                    config,
                                    training_jobs::TrainingJobConfig::PraxisGraphDispatch { .. }
                                )
                            })
                    } else if praxis_maze_dispatch_candidate {
                        job.spec.trainer_revision
                            == training_jobs::PRAXIS_MAZE_DISPATCH_TRAINER_REVISION
                            && job.spec.role == "praxis"
                            && job.spec.capability == "maze.executor.dispatch.v1"
                            && job.spec.architecture_id
                                == training_jobs::PRAXIS_ORCHESTRATION_ARCHITECTURE_ID
                            && job.spec.trainer_config.as_ref().is_some_and(|config| {
                                matches!(
                                    config,
                                    training_jobs::TrainingJobConfig::PraxisMazeDispatch { .. }
                                )
                            })
                    } else {
                        job.spec.trainer_revision
                            == training_jobs::PRAXIS_ORCHESTRATION_TRAINER_REVISION
                            && job.spec.role == "praxis"
                            && job.spec.architecture_id
                                == training_jobs::PRAXIS_ORCHESTRATION_ARCHITECTURE_ID
                            && job.spec.trainer_config.as_ref().is_some_and(|config| {
                                matches!(
                                    config,
                                    training_jobs::TrainingJobConfig::PraxisOrchestration { .. }
                                )
                            })
                    }
                } else {
                    if noesis_graph_path_candidate {
                        job.spec.trainer_revision
                            == training_jobs::NOESIS_GRAPH_PATH_TRAINER_REVISION
                            && job.spec.role == "solver"
                            && job.spec.capability == "path.solve"
                            && job.spec.architecture_id
                                == training_jobs::NOESIS_ROLE_ARCHITECTURE_ID
                            && matches!(
                                job.spec.trainer_config.as_ref(),
                                Some(training_jobs::TrainingJobConfig::NoesisGraphPath {
                                    task_schema_id,
                                    ..
                                }) if task_schema_id == training_jobs::NOESIS_GRAPH_PATH_SCHEMA_ID
                            )
                    } else if noesis_graph_explorer_candidate {
                        job.spec.trainer_revision
                            == training_jobs::NOESIS_GRAPH_EXPLORER_TRAINER_REVISION
                            && job.spec.role == "explorer"
                            && job.spec.capability == "path.explore"
                            && job.spec.architecture_id
                                == training_jobs::NOESIS_ROLE_ARCHITECTURE_ID
                            && matches!(
                                job.spec.trainer_config.as_ref(),
                                Some(training_jobs::TrainingJobConfig::NoesisGraphPath {
                                    task_schema_id,
                                    ..
                                }) if task_schema_id == training_jobs::NOESIS_GRAPH_EXPLORER_SCHEMA_ID
                            )
                    } else if noesis_graph_verifier_candidate {
                        job.spec.trainer_revision
                            == training_jobs::NOESIS_GRAPH_VERIFIER_TRAINER_REVISION
                            && job.spec.role == "verifier"
                            && job.spec.capability == "path.assess"
                            && job.spec.architecture_id
                                == training_jobs::NOESIS_ROLE_ARCHITECTURE_ID
                            && matches!(
                                job.spec.trainer_config.as_ref(),
                                Some(training_jobs::TrainingJobConfig::NoesisGraphPath {
                                    task_schema_id,
                                    ..
                                }) if task_schema_id == training_jobs::NOESIS_GRAPH_VERIFIER_SCHEMA_ID
                            )
                    } else if noesis_graph_critic_candidate {
                        job.spec.trainer_revision
                            == training_jobs::NOESIS_GRAPH_CRITIC_TRAINER_REVISION
                            && job.spec.role == "critic"
                            && job.spec.capability == "path.critic"
                            && job.spec.architecture_id
                                == training_jobs::NOESIS_ROLE_ARCHITECTURE_ID
                            && matches!(
                                job.spec.trainer_config.as_ref(),
                                Some(training_jobs::TrainingJobConfig::NoesisGraphCritic {
                                    task_schema_id,
                                    ..
                                }) if task_schema_id == training_jobs::NOESIS_GRAPH_CRITIC_SCHEMA_ID
                            )
                    } else if noesis_waypoint_planner_candidate {
                        job.spec.trainer_revision
                            == training_jobs::NOESIS_WAYPOINT_PLANNER_TRAINER_REVISION
                            && job.spec.role == "planner"
                            && job.spec.capability == "waypoint.plan"
                            && job.spec.architecture_id
                                == training_jobs::NOESIS_ROLE_ARCHITECTURE_ID
                            && matches!(
                                job.spec.trainer_config.as_ref(),
                                Some(training_jobs::TrainingJobConfig::NoesisWaypointPlan {
                                    task_schema_id,
                                    ..
                                }) if task_schema_id == training_jobs::NOESIS_WAYPOINT_PLANNER_SCHEMA_ID
                            )
                    } else if noesis_waypoint_reflector_candidate {
                        job.spec.trainer_revision
                            == training_jobs::NOESIS_WAYPOINT_REFLECTOR_TRAINER_REVISION
                            && job.spec.role == "reflector"
                            && job.spec.capability == "waypoint.reflect"
                            && job.spec.architecture_id
                                == training_jobs::NOESIS_ROLE_ARCHITECTURE_ID
                            && matches!(
                                job.spec.trainer_config.as_ref(),
                                Some(training_jobs::TrainingJobConfig::NoesisWaypointReflect {
                                    task_schema_id,
                                    ..
                                }) if task_schema_id == training_jobs::NOESIS_WAYPOINT_REFLECTOR_SCHEMA_ID
                            )
                    } else {
                        job.spec.trainer_id == training_jobs::NOESIS_ROLE_TRAINER_ID
                            && training_jobs::supports_noesis_single_role_revision(
                                &job.spec.trainer_revision,
                            )
                            && matches!(
                                job.spec.role.as_str(),
                                "solver" | "critic" | "explorer" | "planner" | "reflector"
                            )
                            && job.spec.architecture_id
                                == training_jobs::NOESIS_ROLE_ARCHITECTURE_ID
                    }
                },
            "Native candidate requires a supported supervised Jev job contract"
        );
        if job.spec.capability == "maze.solve" {
            ensure!(
                !praxis_candidate && job.spec.role == "solver",
                "maze.solve candidates require the native Noesis Solver role"
            );
        } else if job.spec.capability == "waypoint.plan" {
            ensure!(
                job.spec.role == "planner",
                "waypoint.plan requires the Planner role"
            );
        } else if job.spec.capability == "waypoint.reflect" {
            ensure!(
                job.spec.role == "reflector",
                "waypoint.reflect requires the Reflector role"
            );
        }
        let trainer_sha256 = job
            .trainer_sha256
            .as_deref()
            .ok_or_else(|| anyhow!("Training job has no pinned trainer"))?;
        let result: TrainingResult = serde_json::from_str(
            job.result_json
                .as_deref()
                .ok_or_else(|| anyhow!("Completed training job has no result"))?,
        )?;
        let artifact = self.read_training_job_blob(&job, "artifact", artifact_root)?;
        let evaluation = self.read_training_job_blob(&job, "evaluation", artifact_root)?;
        let evaluation: serde_json::Value =
            crate::strict_json::value(&evaluation, training_jobs::MAX_JOB_RESULT_BYTES)?;
        let (train_instances, test_instances) = match job.spec.trainer_config.as_ref() {
            Some(training_jobs::TrainingJobConfig::NoesisRoles {
                train_instances,
                test_instances,
                ..
            }) => (*train_instances, *test_instances),
            Some(training_jobs::TrainingJobConfig::PraxisOrchestration {
                train_episodes,
                test_episodes,
                ..
            }) if praxis_candidate => (*train_episodes, *test_episodes),
            Some(training_jobs::TrainingJobConfig::PraxisMazeDispatch {
                train_examples,
                test_examples,
                ..
            }) if praxis_maze_dispatch_candidate => (*train_examples, *test_examples),
            Some(training_jobs::TrainingJobConfig::PraxisGraphDispatch {
                train_examples,
                test_examples,
                ..
            }) if praxis_graph_dispatch_candidate => (*train_examples, *test_examples),
            Some(training_jobs::TrainingJobConfig::NoesisGraphPath {
                train_graphs,
                test_graphs,
                ..
            }) if noesis_graph_path_candidate => (*train_graphs, *test_graphs),
            Some(training_jobs::TrainingJobConfig::NoesisGraphPath {
                train_graphs,
                test_graphs,
                ..
            }) if noesis_graph_explorer_candidate => (*train_graphs, *test_graphs * 2),
            Some(training_jobs::TrainingJobConfig::NoesisGraphPath {
                train_graphs,
                test_graphs,
                ..
            }) if noesis_graph_verifier_candidate => (*train_graphs, *test_graphs * 4),
            Some(training_jobs::TrainingJobConfig::NoesisGraphCritic {
                train_graphs,
                test_graphs,
                ..
            }) if noesis_graph_critic_candidate => (*train_graphs * 4, *test_graphs * 4),
            Some(training_jobs::TrainingJobConfig::NoesisWaypointPlan {
                train_mazes,
                test_mazes,
                ..
            }) if noesis_waypoint_planner_candidate => (*train_mazes, *test_mazes),
            Some(training_jobs::TrainingJobConfig::NoesisWaypointReflect {
                train_mazes,
                test_mazes,
                ..
            }) if noesis_waypoint_reflector_candidate => (*train_mazes * 4, *test_mazes * 4),
            Some(training_jobs::TrainingJobConfig::JointDeveloperEpisodes {
                train_episodes,
                test_episodes,
                ..
            }) if joint_developer_candidate => (*train_episodes, *test_episodes),
            _ => {
                return Err(anyhow!(
                    "Native candidate has no supported pinned training configuration"
                ))
            }
        };
        let update_multiplier = if joint_developer_candidate
            || praxis_candidate
            || noesis_graph_critic_candidate
            || noesis_graph_path_candidate
            || noesis_graph_explorer_candidate
            || noesis_graph_verifier_candidate
            || noesis_waypoint_planner_candidate
            || noesis_waypoint_reflector_candidate
            || job.spec.role == "solver"
        {
            1
        } else {
            2
        };
        let expected_updates = if joint_developer_candidate {
            u64::from(job.spec.max_updates)
        } else {
            u64::from(job.spec.max_epochs)
                .checked_mul(u64::from(train_instances))
                .and_then(|updates| updates.checked_mul(update_multiplier))
                .ok_or_else(|| anyhow!("Training optimizer update total overflow"))?
        };
        let identity = evaluation.get("dataset_identity");
        let (expected_metric, expected_evaluator) = if joint_developer_candidate {
            ("test_loss", "joint_developer.same_runner_held_out.v1")
        } else if noesis_graph_critic_candidate {
            (
                "same_runner_accuracy",
                "noesis_graph_critic.same_runner_critic.v1",
            )
        } else if noesis_graph_path_candidate {
            (
                "same_runner_test_success_rate",
                "noesis_graph_path.same_runner_bfs.v1",
            )
        } else if noesis_graph_explorer_candidate {
            (
                "same_runner_test_success_rate",
                "noesis_graph_explorer.same_runner_alternative_path.v1",
            )
        } else if noesis_graph_verifier_candidate {
            (
                "same_runner_verifier_accuracy",
                "noesis_graph_verifier.same_runner_route_assessment.v1",
            )
        } else if noesis_waypoint_planner_candidate {
            (
                "test_complete_ordered_route_success",
                "noesis_waypoint_planner.same_runner_route_success.v1",
            )
        } else if noesis_waypoint_reflector_candidate {
            (
                "test_candidate_pool_selection_success",
                "noesis_waypoint_reflector.same_runner_candidate_pool.v1",
            )
        } else if praxis_maze_dispatch_candidate {
            (
                "test_dispatch_accuracy",
                "praxis_maze_dispatch.same_runner_test_split.v1",
            )
        } else if praxis_graph_dispatch_candidate {
            (
                "test_dispatch_accuracy",
                if job.spec.trainer_revision
                    == training_jobs::PRAXIS_GRAPH_DISPATCH_TRAINER_REVISION
                {
                    "praxis_graph_path_dispatch.same_runner_test_split.v2"
                } else {
                    "praxis_graph_path_dispatch.same_runner_test_split.v1"
                },
            )
        } else if praxis_candidate {
            (
                "test_greedy_success",
                "praxis_orchestration.same_runner_test_split.v1",
            )
        } else {
            (
                noesis_training_metric_name(&job.spec.role)
                    .ok_or_else(|| anyhow!("Unsupported native Noesis candidate role"))?,
                "noesis_roles.same_runner_test_split.v1",
            )
        };
        ensure!(
            evaluation
                .get("evaluator_independent")
                .and_then(serde_json::Value::as_bool)
                == Some(false)
                && evaluation
                    .get("evaluator_id")
                    .and_then(serde_json::Value::as_str)
                    == Some(result.evaluator_id.as_str())
                && evaluation
                    .get("held_out_examples")
                    .and_then(serde_json::Value::as_u64)
                    == Some(u64::from(test_instances))
                && evaluation
                    .get("metric_name")
                    .and_then(serde_json::Value::as_str)
                    == Some(result.metric_name.as_str())
                && result.metric_name == expected_metric
                && result.evaluator_id == expected_evaluator
                && evaluation
                    .get("metric_value")
                    .and_then(serde_json::Value::as_f64)
                    == Some(result.metric_value)
                && evaluation
                    .get("trainer_sha256")
                    .and_then(serde_json::Value::as_str)
                    == Some(trainer_sha256)
                && evaluation
                    .get("optimizer_updates")
                    .and_then(serde_json::Value::as_u64)
                    == Some(expected_updates)
                && identity
                    .and_then(|value| value.get("role"))
                    .and_then(serde_json::Value::as_str)
                    == Some(job.spec.role.as_str())
                && identity
                    .and_then(|value| value.get("seed"))
                    .and_then(serde_json::Value::as_u64)
                    == Some(job.spec.seed)
                && identity
                    .and_then(|value| value.get("dataset_sha256"))
                    .and_then(serde_json::Value::as_str)
                    == Some(job.spec.dataset_sha256.as_str())
                && identity
                    .and_then(|value| value.get("train_split_sha256"))
                    .and_then(serde_json::Value::as_str)
                    == Some(job.spec.train_split_sha256.as_str())
                && identity
                    .and_then(|value| value.get("validation_split_sha256"))
                    .and_then(serde_json::Value::as_str)
                    == Some(job.spec.validation_split_sha256.as_str())
                && identity
                    .and_then(|value| value.get("test_split_sha256"))
                    .and_then(serde_json::Value::as_str)
                    == Some(job.spec.test_split_sha256.as_str()),
            "Native candidate provenance requires a same-runner evaluation report for its exact role"
        );
        if joint_developer_candidate {
            let loaded = cogfabric_jev_model::joint_developer::load_artifact(
                &artifact,
                &cogfabric_jev_model::cpu_device(),
            )?;
            loaded.validate_executable_candidate()?;
            let Some(training_jobs::TrainingJobConfig::JointDeveloperEpisodes {
                dimensions, ..
            }) = job.spec.trainer_config.as_ref()
            else {
                return Err(anyhow!(
                    "Joint developer candidate has no pinned episode configuration"
                ));
            };
            ensure!(
                loaded.manifest.architecture_id == job.spec.architecture_id
                    && loaded.manifest.architecture_revision == job.spec.architecture_revision
                    && loaded.manifest.training_stage == "joint"
                    && loaded.manifest.training_objective
                        == cogfabric_jev_model::joint_developer::JOINT_TRAINING_OBJECTIVE
                    && loaded.manifest.trainer_id == job.spec.trainer_id
                    && loaded.manifest.trainer_revision == job.spec.trainer_revision
                    && loaded.manifest.training_seed == job.spec.seed
                    && loaded.manifest.train_dataset_sha256 == job.spec.train_split_sha256
                    && loaded.manifest.validation_dataset_sha256
                        == job.spec.validation_split_sha256
                    && loaded.manifest.test_dataset_sha256 == job.spec.test_split_sha256
                    && loaded.manifest.input_schema_id
                        == cogfabric_jev_model::joint_developer::INPUT_SCHEMA_ID
                    && loaded.manifest.output_schema_id
                        == cogfabric_jev_model::joint_developer::OUTPUT_SCHEMA_ID
                    && loaded.manifest.dimensions == *dimensions
                    && loaded.manifest.training_steps == expected_updates
                    && loaded.manifest.parameter_count
                        == job.spec.max_trainable_parameters as usize,
                "Joint developer artifact does not match the completed job contract"
            );
        } else if praxis_candidate {
            if praxis_graph_dispatch_candidate
                && job.spec.trainer_revision
                    == training_jobs::PRAXIS_GRAPH_DISPATCH_TRAINER_REVISION
            {
                let validate_counts = |field: &str, expected: u64| -> Result<()> {
                    let counts = evaluation
                        .get(field)
                        .ok_or_else(|| anyhow!("Graph-dispatch evaluation is missing {field}"))?;
                    let values = ["native_solver", "solver_critic_pair", "reject"]
                        .iter()
                        .map(|action| {
                            counts
                                .get(action)
                                .and_then(serde_json::Value::as_u64)
                                .filter(|value| *value > 0)
                                .ok_or_else(|| {
                                    anyhow!("Graph-dispatch evaluation has incomplete coverage")
                                })
                        })
                        .collect::<Result<Vec<_>>>()?;
                    ensure!(
                        values.iter().sum::<u64>() == expected,
                        "Graph-dispatch evaluation counts do not match split size"
                    );
                    Ok(())
                };
                let validate_metrics = |field: &str, expected: u64| -> Result<()> {
                    let metrics = evaluation
                        .get(field)
                        .and_then(serde_json::Value::as_array)
                        .ok_or_else(|| anyhow!("Graph-dispatch evaluation is missing {field}"))?;
                    let actions = ["native_solver", "solver_critic_pair", "reject"];
                    ensure!(
                        metrics.len() == actions.len(),
                        "Graph-dispatch evaluation metrics are incomplete"
                    );
                    let mut support_total = 0_u64;
                    let mut correct_total = 0_u64;
                    for (metric, action) in metrics.iter().zip(actions) {
                        ensure!(
                            metric.get("action").and_then(serde_json::Value::as_str)
                                == Some(action),
                            "Graph-dispatch evaluation metrics are out of order"
                        );
                        let support = metric
                            .get("support")
                            .and_then(serde_json::Value::as_u64)
                            .filter(|value| *value > 0)
                            .ok_or_else(|| anyhow!("Graph-dispatch action has no support"))?;
                        let correct = metric
                            .get("correct")
                            .and_then(serde_json::Value::as_u64)
                            .filter(|value| *value <= support)
                            .ok_or_else(|| anyhow!("Graph-dispatch action metric is invalid"))?;
                        let accuracy = metric
                            .get("accuracy")
                            .and_then(serde_json::Value::as_f64)
                            .filter(|value| value.is_finite() && (0.0..=1.0).contains(value))
                            .ok_or_else(|| anyhow!("Graph-dispatch action accuracy is invalid"))?;
                        ensure!(
                            (accuracy - correct as f64 / support as f64).abs() <= 1e-9,
                            "Graph-dispatch action accuracy does not match counts"
                        );
                        support_total += support;
                        correct_total += correct;
                    }
                    ensure!(
                        support_total == expected,
                        "Graph-dispatch metric support does not match split size"
                    );
                    let aggregate = correct_total as f64 / support_total as f64;
                    let expected_accuracy = evaluation
                        .get(if field == "test_action_metrics" {
                            "metric_value"
                        } else {
                            "validation_dispatch_accuracy"
                        })
                        .and_then(serde_json::Value::as_f64)
                        .ok_or_else(|| anyhow!("Graph-dispatch aggregate accuracy is missing"))?;
                    ensure!(
                        (aggregate - expected_accuracy).abs() <= 1e-9,
                        "Graph-dispatch aggregate accuracy does not match action metrics"
                    );
                    Ok(())
                };
                let Some(training_jobs::TrainingJobConfig::PraxisGraphDispatch {
                    train_examples,
                    validation_examples,
                    test_examples,
                    ..
                }) = job.spec.trainer_config.as_ref()
                else {
                    return Err(anyhow!(
                        "Praxis graph-dispatch candidate has no pinned training configuration"
                    ));
                };
                validate_counts("train_action_counts", u64::from(*train_examples))?;
                validate_metrics("validation_action_metrics", u64::from(*validation_examples))?;
                validate_metrics("test_action_metrics", u64::from(*test_examples))?;
            }
            let (manifest_bytes, checkpoint_bytes) =
                cogfabric_jev_model::decode_jev_artifact_bundle(&artifact)?;
            let loaded = cogfabric_jev_model::LoadedJevArtifact::load_bytes(
                &manifest_bytes,
                &checkpoint_bytes,
                cogfabric_jev_model::CognitiveRole::Praxis,
                cogfabric_jev_model::cpu_device(),
            )?;
            ensure!(
                loaded.manifest.architecture_id == job.spec.architecture_id
                    && loaded.manifest.role == cogfabric_jev_model::CognitiveRole::Praxis
                    && loaded.manifest.parameter_count
                        <= job.spec.max_trainable_parameters as usize
                    && loaded.manifest.training_steps == expected_updates
                    && if praxis_graph_dispatch_candidate {
                        loaded.manifest.observation_width
                            == cogfabric_jev_model::praxis_graph_dispatch_schema::OBSERVATION_WIDTH
                            && loaded.manifest.hidden_width == 32
                            && loaded.manifest.message_width == 8
                            && loaded.manifest.action_count
                                == cogfabric_jev_model::praxis_graph_dispatch_schema::ACTION_COUNT
                            && loaded.manifest.observation_schema_id
                                == cogfabric_jev_model::praxis_graph_dispatch_schema::OBSERVATION_SCHEMA_ID
                            && loaded.manifest.action_schema_id.as_deref()
                                == Some(cogfabric_jev_model::praxis_graph_dispatch_schema::ACTION_SCHEMA_ID)
                            && loaded.manifest.parameter_count
                                == training_jobs::PRAXIS_GRAPH_DISPATCH_PARAMETER_COUNT as usize
                    } else if praxis_maze_dispatch_candidate {
                        loaded.manifest.observation_width
                            == cogfabric_jev_model::praxis_task_schema::OBSERVATION_WIDTH
                            && loaded.manifest.hidden_width == 32
                            && loaded.manifest.message_width == 8
                            && loaded.manifest.action_count
                                == cogfabric_jev_model::praxis_task_schema::ACTION_COUNT
                            && loaded.manifest.observation_schema_id
                                == cogfabric_jev_model::praxis_task_schema::OBSERVATION_SCHEMA_ID
                            && loaded.manifest.action_schema_id.as_deref()
                                == Some(cogfabric_jev_model::praxis_task_schema::ACTION_SCHEMA_ID)
                            && loaded.manifest.parameter_count
                                == training_jobs::PRAXIS_MAZE_DISPATCH_PARAMETER_COUNT as usize
                    } else {
                        loaded.manifest.observation_width == 33
                            && loaded.manifest.hidden_width == 64
                            && loaded.manifest.message_width == 12
                            && loaded.manifest.action_count == 12
                            && loaded.manifest.observation_schema_id
                                == cogfabric_jev_model::praxis_schema::OBSERVATION_SCHEMA_ID
                            && loaded.manifest.action_schema_id.as_deref()
                                == Some(cogfabric_jev_model::praxis_schema::ACTION_SCHEMA_ID)
                    },
                "Praxis artifact does not match the completed job contract"
            );
        } else {
            let (manifest_bytes, checkpoint_bytes) =
                cogfabric_jev_model::modular_noesis::decode_artifact_bundle(&artifact)?;
            let loaded = cogfabric_jev_model::modular_noesis::LoadedModularNoesis::load_bytes_flex(
                &manifest_bytes,
                &checkpoint_bytes,
            )?;
            ensure!(
                loaded.manifest.architecture_id == job.spec.architecture_id
                    && loaded.manifest.mechanism.canonical_name() == job.spec.role
                    && loaded.manifest.parameter_count
                        <= job.spec.max_trainable_parameters as usize
                    && if noesis_graph_path_candidate {
                        loaded.manifest.task_schema_id.as_deref()
                            == Some(training_jobs::NOESIS_GRAPH_PATH_SCHEMA_ID)
                            && job.spec.capability == "path.solve"
                            && loaded.manifest.parameter_count
                                == training_jobs::NOESIS_GRAPH_PATH_PARAMETER_COUNT as usize
                            && loaded.manifest.training_steps == expected_updates
                    } else if noesis_graph_explorer_candidate {
                        loaded.manifest.task_schema_id.as_deref()
                            == Some(training_jobs::NOESIS_GRAPH_EXPLORER_SCHEMA_ID)
                            && job.spec.capability == "path.explore"
                            && loaded.manifest.mechanism
                                == cogfabric_jev_model::modular_noesis::NoesisMechanism::Explorer
                            && loaded.manifest.parameter_count
                                == training_jobs::NOESIS_GRAPH_EXPLORER_PARAMETER_COUNT as usize
                            && loaded.manifest.training_steps == expected_updates
                    } else if noesis_graph_verifier_candidate {
                        loaded.manifest.task_schema_id.as_deref()
                            == Some(training_jobs::NOESIS_GRAPH_VERIFIER_SCHEMA_ID)
                            && job.spec.capability == "path.assess"
                            && loaded.manifest.mechanism
                                == cogfabric_jev_model::modular_noesis::NoesisMechanism::Verifier
                            && loaded.manifest.parameter_count
                                == training_jobs::NOESIS_GRAPH_VERIFIER_PARAMETER_COUNT as usize
                            && loaded.manifest.training_steps == expected_updates
                    } else if noesis_graph_critic_candidate {
                        loaded.manifest.task_schema_id.as_deref()
                            == Some(training_jobs::NOESIS_GRAPH_CRITIC_SCHEMA_ID)
                            && job.spec.capability == "path.critic"
                            && loaded.manifest.mechanism
                                == cogfabric_jev_model::modular_noesis::NoesisMechanism::Critic
                            && loaded.manifest.training_steps == expected_updates
                            && loaded.manifest.parameter_count
                                == training_jobs::NOESIS_GRAPH_CRITIC_PARAMETER_COUNT as usize
                    } else if noesis_waypoint_planner_candidate {
                        loaded.manifest.task_schema_id.as_deref()
                            == Some(training_jobs::NOESIS_WAYPOINT_PLANNER_SCHEMA_ID)
                            && job.spec.capability == "waypoint.plan"
                            && cogfabric_jev_model::waypoint6x6_schema::candidate_matches_waypoint_planner(
                                &job.spec.capability,
                                loaded.manifest.mechanism,
                                &loaded.manifest,
                            )
                            && loaded.manifest.parameter_count
                                == training_jobs::NOESIS_WAYPOINT_PLANNER_PARAMETER_COUNT as usize
                            && loaded.manifest.training_steps == expected_updates
                    } else if noesis_waypoint_reflector_candidate {
                        loaded.manifest.task_schema_id.as_deref()
                            == Some(training_jobs::NOESIS_WAYPOINT_REFLECTOR_SCHEMA_ID)
                            && job.spec.capability == "waypoint.reflect"
                            && cogfabric_jev_model::waypoint6x6_schema::candidate_matches_waypoint_reflector(
                                &job.spec.capability,
                                loaded.manifest.mechanism,
                                &loaded.manifest,
                            )
                            && loaded.manifest.parameter_count
                                == training_jobs::NOESIS_WAYPOINT_REFLECTOR_PARAMETER_COUNT as usize
                            && loaded.manifest.training_steps == expected_updates
                    } else {
                        job.spec.capability != "path.solve"
                            && (job.spec.capability != "maze.solve"
                                || loaded.manifest.task_schema_id.as_deref()
                                    == Some(
                                        cogfabric_jev_model::modular_noesis::
                                            MODULAR_NOESIS_MAZE4X4_SOLVER_SCHEMA_ID,
                                    ))
                            && (job.spec.capability != "waypoint.plan"
                                || cogfabric_jev_model::waypoint6x6_schema::candidate_matches_waypoint_planner(
                                    &job.spec.capability,
                                    loaded.manifest.mechanism,
                                    &loaded.manifest,
                                ))
                            && (job.spec.capability != "waypoint.reflect"
                                || cogfabric_jev_model::waypoint6x6_schema::candidate_matches_waypoint_reflector(
                                    &job.spec.capability,
                                    loaded.manifest.mechanism,
                                    &loaded.manifest,
                                ))
                    },
                "Native artifact does not match the completed job contract"
            );
        }
        ensure!(
            result.artifact_bytes == artifact.len() as u64
                && result.evaluator_id == expected_evaluator,
            "Training result does not match the supported native artifact lifecycle"
        );
        let created = now();
        let mut connection = self.lock()?;
        let tx = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let persisted: Option<(String, String, Option<String>)> = tx
            .query_row(
                "SELECT state,spec_sha256,trainer_sha256 FROM training_jobs WHERE id=?1",
                [job_id],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .optional()?;
        let (state, spec_sha256, persisted_trainer) =
            persisted.ok_or_else(|| anyhow!("Unknown training job"))?;
        ensure!(
            state == "completed"
                && spec_sha256 == job.spec_sha256
                && persisted_trainer.as_deref() == Some(trainer_sha256),
            "Training job changed during candidate validation"
        );
        let runner_registered: bool = tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM training_runners WHERE trainer_id=?1 AND trainer_revision=?2 AND sha256=?3)",
            params![job.spec.trainer_id, job.spec.trainer_revision, trainer_sha256],
            |row| row.get(0),
        )?;
        ensure!(
            runner_registered,
            "Training job trainer is no longer registered"
        );
        let existing: Option<NativeModelCandidate> = tx
            .query_row(
                "SELECT id,capability,role,version,job_id,spec_sha256,trainer_sha256,architecture_id,architecture_revision,artifact_sha256,artifact_bytes,evaluation_sha256,state,created FROM native_model_candidates WHERE job_id=?1",
                [&job.id],
                |row| {
                    Ok(NativeModelCandidate {
                        id: row.get(0)?,
                        capability: row.get(1)?,
                        role: row.get(2)?,
                        version: row.get(3)?,
                        job_id: row.get(4)?,
                        spec_sha256: row.get(5)?,
                        trainer_sha256: row.get(6)?,
                        architecture_id: row.get(7)?,
                        architecture_revision: row.get(8)?,
                        artifact_sha256: row.get(9)?,
                        artifact_bytes: row.get(10)?,
                        evaluation_sha256: row.get(11)?,
                        state: row.get(12)?,
                        created: row.get(13)?,
                    })
                },
            )
            .optional()?;
        if let Some(existing) = existing {
            ensure!(
                existing.capability == job.spec.capability
                    && existing.role == job.spec.role
                    && existing.job_id == job.id
                    && existing.spec_sha256 == job.spec_sha256
                    && existing.trainer_sha256 == trainer_sha256
                    && existing.architecture_id == job.spec.architecture_id
                    && existing.architecture_revision == job.spec.architecture_revision
                    && existing.artifact_sha256 == result.artifact_sha256
                    && existing.artifact_bytes == result.artifact_bytes
                    && existing.evaluation_sha256 == result.evaluation_sha256
                    && existing.state == "inactive",
                "Existing native candidate does not match the completed job pins"
            );
            ensure!(
                !parent_pins.iter().any(|pin| pin.id == existing.id),
                "A native candidate cannot be its own parent"
            );
            let existing_lineage = native_candidate_lineage_for_child(&tx, &existing.id)?;
            ensure!(
                existing_lineage.len() == parent_pins.len()
                    && existing_lineage
                        .iter()
                        .zip(&parent_pins)
                        .all(|(lineage, parent)| {
                            lineage.parent == *parent && lineage.derivation_kind == derivation_kind
                        }),
                "Existing native candidate derivation does not match the requested parent pins"
            );
            tx.commit()?;
            return Ok(existing);
        }
        for parent in &parent_pins {
            let found: bool = tx.query_row(
                "SELECT EXISTS(SELECT 1 FROM native_model_candidates WHERE id=?1 AND version=?2 AND artifact_sha256=?3 AND state='inactive')",
                params![parent.id, parent.version, parent.artifact_sha256],
                |row| row.get(0),
            )?;
            ensure!(
                found,
                "Native candidate parent is absent or its exact artifact pin is stale"
            );
        }
        let duplicate_derivation: bool = tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM native_model_candidates WHERE capability=?1 AND role=?2 AND (artifact_sha256=?3 OR spec_sha256=?4))",
            params![job.spec.capability, job.spec.role, result.artifact_sha256, job.spec_sha256],
            |row| row.get(0),
        )?;
        ensure!(
            !duplicate_derivation,
            "An identical artifact or training specification is already registered for this capability and role"
        );
        let previous: Option<u32> = tx.query_row(
            "SELECT max(version) FROM native_model_candidates WHERE capability=?1 AND role=?2",
            params![job.spec.capability, job.spec.role],
            |row| row.get::<_, Option<u32>>(0),
        )?;
        let version = previous
            .unwrap_or(0)
            .checked_add(1)
            .ok_or_else(|| anyhow!("Native candidate version exhausted"))?;
        let id = Uuid::new_v4().to_string();
        let artifact_sha256 = result.artifact_sha256.clone();
        let candidate = NativeModelCandidate {
            id: id.clone(),
            capability: job.spec.capability.clone(),
            role: job.spec.role.clone(),
            version,
            job_id: job.id,
            spec_sha256: job.spec_sha256,
            trainer_sha256: trainer_sha256.to_owned(),
            architecture_id: job.spec.architecture_id,
            architecture_revision: job.spec.architecture_revision,
            artifact_sha256,
            artifact_bytes: result.artifact_bytes,
            evaluation_sha256: result.evaluation_sha256,
            state: "inactive".into(),
            created,
        };
        tx.execute(
            "INSERT INTO native_model_candidates(id,capability,role,version,job_id,spec_sha256,trainer_sha256,architecture_id,architecture_revision,artifact_sha256,artifact_bytes,evaluation_sha256,state,created) VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,'inactive',?13)",
            params![candidate.id,candidate.capability,candidate.role,candidate.version,candidate.job_id,candidate.spec_sha256,candidate.trainer_sha256,candidate.architecture_id,candidate.architecture_revision,candidate.artifact_sha256,candidate.artifact_bytes,candidate.evaluation_sha256,candidate.created],
        )?;
        tx.execute(
            "INSERT INTO native_model_candidate_events(candidate_id,kind,payload_json,created) VALUES(?1,'registered_inactive',?2,?3)",
            params![candidate.id, serde_json::to_string(&json!({"job_id":candidate.job_id,"state":"inactive","evaluation_independent":false,"derivation_kind":derivation_kind,"parent_pins":parent_pins}))?, candidate.created],
        )?;
        for parent in &parent_pins {
            tx.execute(
                "INSERT INTO native_model_candidate_lineage(child_id,parent_id,parent_version,parent_artifact_sha256,derivation_kind,created) VALUES(?1,?2,?3,?4,?5,?6)",
                params![candidate.id, parent.id, parent.version, parent.artifact_sha256, derivation_kind, candidate.created],
            )?;
        }
        tx.commit()?;
        #[cfg(test)]
        native_candidate_registration_commit_test_barrier()?;
        Ok(candidate)
    }

    /// Return immutable exact parent pins for a candidate. An empty list means
    /// that registration recorded no parent derivation relationship.
    pub fn native_model_candidate_lineage(
        &self,
        candidate_id: &str,
    ) -> Result<Vec<NativeModelCandidateLineage>> {
        let db = self.lock()?;
        let exists: bool = db.query_row(
            "SELECT EXISTS(SELECT 1 FROM native_model_candidates WHERE id=?1)",
            [candidate_id],
            |row| row.get(0),
        )?;
        ensure!(exists, "Unknown native model candidate");
        native_candidate_lineage_for_child(&db, candidate_id)
    }

    pub fn native_model_candidates(&self) -> Result<Vec<NativeModelCandidate>> {
        let db = self.lock()?;
        let mut statement = db.prepare(
            "SELECT id,capability,role,version,job_id,spec_sha256,trainer_sha256,architecture_id,architecture_revision,artifact_sha256,artifact_bytes,evaluation_sha256,state,created FROM native_model_candidates ORDER BY capability,role,version DESC LIMIT 1024",
        )?;
        let rows = statement.query_map([], |row| {
            Ok(NativeModelCandidate {
                id: row.get(0)?,
                capability: row.get(1)?,
                role: row.get(2)?,
                version: row.get(3)?,
                job_id: row.get(4)?,
                spec_sha256: row.get(5)?,
                trainer_sha256: row.get(6)?,
                architecture_id: row.get(7)?,
                architecture_revision: row.get(8)?,
                artifact_sha256: row.get(9)?,
                artifact_bytes: row.get(10)?,
                evaluation_sha256: row.get(11)?,
                state: row.get(12)?,
                created: row.get(13)?,
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    /// Return the verified content-addressed bundle for one inactive candidate.
    pub fn native_candidate_bundle(
        &self,
        candidate_id: &str,
        artifact_root: &Path,
    ) -> Result<(NativeModelCandidate, Vec<u8>)> {
        crate::security::authorize("human-cli", "model.select")?;
        let candidate = self
            .native_model_candidates()?
            .into_iter()
            .find(|candidate| candidate.id == candidate_id)
            .ok_or_else(|| anyhow!("Unknown native model candidate"))?;
        ensure!(
            self.native_candidate_disposition(candidate_id)?.is_none(),
            "Disposed native candidates cannot be loaded"
        );
        ensure!(
            candidate.state == "inactive",
            "Native candidate is not inactive"
        );
        let job = self.training_job(&candidate.job_id)?;
        ensure!(
            job.spec_sha256 == candidate.spec_sha256
                && job.spec.capability == candidate.capability
                && job.spec.role == candidate.role
                && job.spec.architecture_id == candidate.architecture_id
                && job.spec.architecture_revision == candidate.architecture_revision
                && job.trainer_sha256.as_deref() == Some(candidate.trainer_sha256.as_str()),
            "Native candidate provenance no longer matches its training job"
        );
        let bundle = self.read_training_job_blob(&job, "artifact", artifact_root)?;
        ensure!(
            bundle.len() as u64 == candidate.artifact_bytes
                && super::sha256(&bundle) == candidate.artifact_sha256,
            "Native candidate artifact integrity check failed"
        );
        if candidate.capability == "developer.agent" && candidate.role == "expert" {
            let loaded = cogfabric_jev_model::joint_developer::load_artifact(
                &bundle,
                &cogfabric_jev_model::cpu_device(),
            )?;
            loaded.validate_executable_candidate()?;
            ensure!(
                loaded.manifest.architecture_id == candidate.architecture_id
                    && loaded.manifest.architecture_revision == candidate.architecture_revision
                    && loaded.manifest.training_stage == "joint"
                    && loaded.manifest.training_objective
                        == cogfabric_jev_model::joint_developer::JOINT_TRAINING_OBJECTIVE
                    && loaded.manifest.trainer_id == training_jobs::JOINT_DEVELOPER_TRAINER_ID
                    && loaded.manifest.trainer_revision
                        == training_jobs::JOINT_DEVELOPER_TRAINER_REVISION,
                "Joint developer candidate manifest identity changed"
            );
        } else if candidate.role == "praxis" {
            let (manifest_bytes, checkpoint_bytes) =
                cogfabric_jev_model::decode_jev_artifact_bundle(&bundle)?;
            let loaded = cogfabric_jev_model::LoadedJevArtifact::load_bytes(
                &manifest_bytes,
                &checkpoint_bytes,
                cogfabric_jev_model::CognitiveRole::Praxis,
                cogfabric_jev_model::cpu_device(),
            )?;
            ensure!(
                loaded.manifest.architecture_id == candidate.architecture_id
                    && loaded.manifest.role == cogfabric_jev_model::CognitiveRole::Praxis
                    && match candidate.capability.as_str() {
                        "praxis.orchestration" => {
                            loaded.manifest.observation_schema_id
                                == cogfabric_jev_model::praxis_schema::OBSERVATION_SCHEMA_ID
                                && loaded.manifest.action_schema_id.as_deref()
                                    == Some(cogfabric_jev_model::praxis_schema::ACTION_SCHEMA_ID)
                        }
                        "maze.executor.dispatch.v1" => {
                            loaded.manifest.observation_schema_id
                                == cogfabric_jev_model::praxis_task_schema::OBSERVATION_SCHEMA_ID
                                && loaded.manifest.action_schema_id.as_deref()
                                    == Some(
                                        cogfabric_jev_model::praxis_task_schema::ACTION_SCHEMA_ID,
                                    )
                        }
                        "path.executor.dispatch.v1" => {
                            loaded.manifest.observation_schema_id
                                == cogfabric_jev_model::praxis_graph_dispatch_schema::OBSERVATION_SCHEMA_ID
                                && loaded.manifest.action_schema_id.as_deref()
                                    == Some(cogfabric_jev_model::praxis_graph_dispatch_schema::ACTION_SCHEMA_ID)
                        }
                        _ => false,
                    },
                "Native Praxis candidate manifest identity changed"
            );
        } else {
            let (manifest_bytes, checkpoint_bytes) =
                cogfabric_jev_model::modular_noesis::decode_artifact_bundle(&bundle)?;
            let loaded = cogfabric_jev_model::modular_noesis::LoadedModularNoesis::load_bytes_flex(
                &manifest_bytes,
                &checkpoint_bytes,
            )?;
            ensure!(
                loaded.manifest.architecture_id == candidate.architecture_id
                    && loaded.manifest.mechanism.canonical_name() == candidate.role
                    && match candidate.capability.as_str() {
                        "maze.solve" => loaded.manifest.task_schema_id.as_deref()
                            == Some(
                                cogfabric_jev_model::modular_noesis::
                                    MODULAR_NOESIS_MAZE4X4_SOLVER_SCHEMA_ID,
                            ),
                        "path.solve" => loaded.manifest.task_schema_id.as_deref()
                            == Some(training_jobs::NOESIS_GRAPH_PATH_SCHEMA_ID),
                        "path.explore" => loaded.manifest.task_schema_id.as_deref()
                            == Some(training_jobs::NOESIS_GRAPH_EXPLORER_SCHEMA_ID),
                        "path.assess" => loaded.manifest.task_schema_id.as_deref()
                            == Some(training_jobs::NOESIS_GRAPH_VERIFIER_SCHEMA_ID),
                        "waypoint.plan" => {
                            cogfabric_jev_model::waypoint6x6_schema::candidate_matches_waypoint_planner(
                                &candidate.capability,
                                loaded.manifest.mechanism,
                                &loaded.manifest,
                            )
                        }
                        "waypoint.reflect" => {
                            cogfabric_jev_model::waypoint6x6_schema::candidate_matches_waypoint_reflector(
                                &candidate.capability,
                                loaded.manifest.mechanism,
                                &loaded.manifest,
                            )
                        }
                        _ => true,
                    },
                "Native candidate manifest identity changed"
            );
        }
        Ok((candidate, bundle))
    }
}

#[cfg(test)]
fn native_candidate_registration_commit_test_barrier() -> Result<()> {
    use std::os::unix::fs::OpenOptionsExt;

    let Some(marker) = std::env::var_os("CGF_TEST_NATIVE_CANDIDATE_COMMIT_BARRIER") else {
        return Ok(());
    };
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(marker)?;
    use std::io::Write;
    file.write_all(b"native candidate registration committed")?;
    file.sync_all()?;
    loop {
        std::thread::sleep(std::time::Duration::from_secs(60));
    }
}

#[cfg(test)]
fn native_candidate_selection_commit_test_barrier() -> Result<()> {
    use std::os::unix::fs::OpenOptionsExt;

    let Some(marker) = std::env::var_os("CGF_TEST_NATIVE_CANDIDATE_SELECTION_COMMIT_BARRIER")
    else {
        return Ok(());
    };
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(marker)?;
    use std::io::Write;
    file.write_all(b"native candidate selection committed")?;
    file.sync_all()?;
    loop {
        std::thread::sleep(std::time::Duration::from_secs(60));
    }
}

#[cfg(test)]
fn native_candidate_evaluation_commit_test_barrier() -> Result<()> {
    use std::os::unix::fs::OpenOptionsExt;

    let Some(marker) = std::env::var_os("CGF_TEST_NATIVE_CANDIDATE_EVALUATION_COMMIT_BARRIER")
    else {
        return Ok(());
    };
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(marker)?;
    use std::io::Write;
    file.write_all(b"native candidate evaluation committed")?;
    file.sync_all()?;
    loop {
        std::thread::sleep(std::time::Duration::from_secs(60));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::training_jobs::{
        TrainingJobConfig, TrainingJobSpec, TrainingResult, JOINT_DEVELOPER_ARCHITECTURE_ID,
        JOINT_DEVELOPER_ARCHITECTURE_REVISION, JOINT_DEVELOPER_TRAINER_ID,
        JOINT_DEVELOPER_TRAINER_REVISION, NOESIS_GRAPH_CRITIC_PARAMETER_COUNT,
        NOESIS_GRAPH_CRITIC_SCHEMA_ID, NOESIS_GRAPH_CRITIC_TRAINER_ID,
        NOESIS_GRAPH_CRITIC_TRAINER_REVISION, NOESIS_GRAPH_EXPLORER_PARAMETER_COUNT,
        NOESIS_GRAPH_EXPLORER_SCHEMA_ID, NOESIS_GRAPH_EXPLORER_TRAINER_ID,
        NOESIS_GRAPH_EXPLORER_TRAINER_REVISION, NOESIS_GRAPH_PATH_PARAMETER_COUNT,
        NOESIS_GRAPH_PATH_SCHEMA_ID, NOESIS_GRAPH_PATH_TRAINER_ID,
        NOESIS_GRAPH_PATH_TRAINER_REVISION, NOESIS_GRAPH_VERIFIER_PARAMETER_COUNT,
        NOESIS_GRAPH_VERIFIER_SCHEMA_ID, NOESIS_GRAPH_VERIFIER_TRAINER_ID,
        NOESIS_GRAPH_VERIFIER_TRAINER_REVISION, NOESIS_LEGACY_TRAINER_REVISION,
        NOESIS_ROLE_ARCHITECTURE_ID, NOESIS_ROLE_PARAMETER_COUNT, NOESIS_ROLE_TRAINER_ID,
        NOESIS_ROLE_TRAINER_REVISION, NOESIS_WAYPOINT_PLANNER_PARAMETER_COUNT,
        NOESIS_WAYPOINT_PLANNER_SCHEMA_ID, NOESIS_WAYPOINT_PLANNER_TRAINER_ID,
        NOESIS_WAYPOINT_PLANNER_TRAINER_REVISION, PRAXIS_MAZE_DISPATCH_PARAMETER_COUNT,
        PRAXIS_MAZE_DISPATCH_TRAINER_ID, PRAXIS_MAZE_DISPATCH_TRAINER_REVISION,
        PRAXIS_ORCHESTRATION_ARCHITECTURE_ID, PRAXIS_ORCHESTRATION_PARAMETER_COUNT,
        PRAXIS_ORCHESTRATION_TRAINER_ID, PRAXIS_ORCHESTRATION_TRAINER_REVISION,
    };
    use cogfabric_jev_model::joint_developer::{
        JointDeveloperArtifactManifest, JointDeveloperConfig, JointDeveloperDimensions,
        JointDeveloperModel, INPUT_SCHEMA_ID as JOINT_INPUT_SCHEMA_ID, JOINT_TRAINING_OBJECTIVE,
        OUTPUT_SCHEMA_ID as JOINT_OUTPUT_SCHEMA_ID,
    };
    use cogfabric_jev_model::modular_noesis::{
        encode_artifact_bundle, ModularNoesisManifest, ModularNoesisModel, NoesisMechanism,
    };
    use serde_json::json;
    use sha2::{Digest, Sha256};
    use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
    use std::process::{Command, Stdio};

    fn hash(bytes: &[u8]) -> String {
        format!("{:x}", Sha256::digest(bytes))
    }

    fn joint_dimensions() -> JointDeveloperDimensions {
        JointDeveloperDimensions {
            encoder_width: 8,
            encoder_embedding_width: 2,
            encoder_hidden_width: 4,
            encoder_window: 16,
            praxis_hidden_width: 4,
            praxis_message_width: 1,
            praxis_actions: 2,
            noesis_candidate_width: 1,
            noesis_hidden_width: 4,
            noesis_message_width: 1,
            noesis_candidates: 2,
            decoder_conditioning_width: 4,
            decoder_hidden_width: 4,
            decoder_embedding_width: 2,
        }
    }

    fn joint_bundle(
        spec: &TrainingJobSpec,
        stage: &str,
        schema: &str,
        corrupt_checkpoint_digest: bool,
    ) -> Vec<u8> {
        let dimensions = match spec.trainer_config.as_ref().unwrap() {
            TrainingJobConfig::JointDeveloperEpisodes { dimensions, .. } => dimensions.clone(),
            _ => panic!("expected joint developer configuration"),
        };
        let model = JointDeveloperModel::new(
            JointDeveloperConfig::from(dimensions.clone()),
            &cogfabric_jev_model::cpu_device(),
        )
        .unwrap();
        let checkpoint = model.checkpoint_bytes().unwrap();
        let checkpoint_sha256 = if corrupt_checkpoint_digest {
            hash(b"not the checkpoint")
        } else {
            hash(&checkpoint)
        };
        let manifest = JointDeveloperArtifactManifest {
            format_version: 1,
            architecture_id: JOINT_DEVELOPER_ARCHITECTURE_ID.into(),
            architecture_revision: JOINT_DEVELOPER_ARCHITECTURE_REVISION.into(),
            model_id: "joint-developer-fixture".into(),
            training_stage: stage.into(),
            training_objective: JOINT_TRAINING_OBJECTIVE.into(),
            training_steps: u64::from(spec.max_updates),
            trainer_id: JOINT_DEVELOPER_TRAINER_ID.into(),
            trainer_revision: JOINT_DEVELOPER_TRAINER_REVISION.into(),
            training_seed: spec.seed,
            train_dataset_sha256: spec.train_split_sha256.clone(),
            validation_dataset_sha256: spec.validation_split_sha256.clone(),
            test_dataset_sha256: spec.test_split_sha256.clone(),
            input_schema_id: schema.into(),
            output_schema_id: JOINT_OUTPUT_SCHEMA_ID.into(),
            dimensions,
            parameter_count: model.parameter_count(),
            checkpoint_sha256,
        };
        let manifest = serde_json::to_vec(&manifest).unwrap();
        let mut bundle = b"CGFJDM01".to_vec();
        bundle.extend_from_slice(&(manifest.len() as u32).to_be_bytes());
        bundle.extend_from_slice(&manifest);
        bundle.extend_from_slice(&(checkpoint.len() as u64).to_be_bytes());
        bundle.extend_from_slice(&checkpoint);
        bundle
    }

    fn completed_joint_developer_job(
        store: &Store,
        artifact_root: &std::path::Path,
        runner_sha256: &str,
        stage: &str,
        schema: &str,
        corrupt_checkpoint_digest: bool,
    ) -> String {
        completed_joint_developer_job_with_seed(
            store,
            artifact_root,
            runner_sha256,
            stage,
            schema,
            corrupt_checkpoint_digest,
            29,
            Vec::new(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn completed_joint_developer_job_with_seed(
        store: &Store,
        artifact_root: &std::path::Path,
        runner_sha256: &str,
        stage: &str,
        schema: &str,
        corrupt_checkpoint_digest: bool,
        seed: u64,
        parent_candidates: Vec<NativeModelParentPin>,
    ) -> String {
        let dimensions = joint_dimensions();
        let model = JointDeveloperModel::new(
            JointDeveloperConfig::from(dimensions.clone()),
            &cogfabric_jev_model::cpu_device(),
        )
        .unwrap();
        let parameters = model.parameter_count() as u32;
        let spec = TrainingJobSpec {
            format_version: 2,
            capability: "developer.agent".into(),
            role: "expert".into(),
            architecture_id: JOINT_DEVELOPER_ARCHITECTURE_ID.into(),
            architecture_revision: JOINT_DEVELOPER_ARCHITECTURE_REVISION.into(),
            trainer_id: JOINT_DEVELOPER_TRAINER_ID.into(),
            trainer_revision: JOINT_DEVELOPER_TRAINER_REVISION.into(),
            trainer_config: Some(TrainingJobConfig::JointDeveloperEpisodes {
                train_episodes: 2,
                validation_episodes: 1,
                test_episodes: 1,
                learning_rate_micros: 1_000,
                max_episode_context_bytes: 4096,
                max_episode_target_bytes: 1024,
                gradient_accumulation: 1,
                micro_batch_size: 1,
                dimensions,
                execution: Default::default(),
                parent_candidates,
                pretraining_parent: None,
            }),
            dataset_sha256: hash(b"joint dataset"),
            train_split_sha256: hash(b"joint train"),
            validation_split_sha256: hash(b"joint validation"),
            test_split_sha256: hash(b"joint test"),
            source: "authored-fixture".into(),
            license: "CC0".into(),
            seed,
            max_epochs: 1,
            max_updates: 1,
            max_trainable_parameters: parameters,
            max_wall_seconds: 30,
            max_cuda_vram_bytes: 0,
        };
        let job = store.create_training_job(spec).unwrap();
        let running = store
            .start_training_job_with_runner(&job.id, job.revision, runner_sha256)
            .unwrap();
        let bundle = joint_bundle(&job.spec, stage, schema, corrupt_checkpoint_digest);
        let evaluation = serde_json::to_vec(&json!({
            "evaluator_id":"joint_developer.same_runner_held_out.v1",
            "evaluator_independent":false,
            "held_out_examples":1,
            "metric_name":"test_loss",
            "metric_value":0.5,
            "trainer_sha256":runner_sha256,
            "optimizer_updates":job.spec.max_updates,
            "dataset_identity":{
                "role":"expert","seed":job.spec.seed,"dataset_sha256":job.spec.dataset_sha256,
                "train_split_sha256":job.spec.train_split_sha256,
                "validation_split_sha256":job.spec.validation_split_sha256,
                "test_split_sha256":job.spec.test_split_sha256
            }
        }))
        .unwrap();
        store
            .finish_executed_training_job(
                &job.id,
                running.revision,
                TrainingResult {
                    artifact_sha256: hash(&bundle),
                    artifact_bytes: bundle.len() as u64,
                    evaluation_sha256: hash(&evaluation),
                    evaluation_bytes: evaluation.len() as u64,
                    evaluator_id: "joint_developer.same_runner_held_out.v1".into(),
                    held_out_examples: 1,
                    metric_name: "test_loss".into(),
                    metric_value: 0.5,
                },
                &bundle,
                &evaluation,
                artifact_root,
            )
            .unwrap();
        job.id
    }

    fn joint_candidate_fixture_roots() -> (std::path::PathBuf, std::path::PathBuf) {
        let root =
            std::env::temp_dir().join(format!("joint-developer-candidate-{}", Uuid::new_v4()));
        std::fs::DirBuilder::new()
            .mode(0o700)
            .create(&root)
            .unwrap();
        let artifact_root = root.join("artifacts");
        let runner_root = root.join("runners");
        for path in [&artifact_root, &runner_root] {
            std::fs::DirBuilder::new().mode(0o700).create(path).unwrap();
        }
        (artifact_root, runner_root)
    }

    fn joint_candidate_store(runner_root: &std::path::Path) -> (Store, String) {
        let store = Store::in_memory().unwrap();
        let runner = store
            .register_training_runner(
                JOINT_DEVELOPER_TRAINER_ID,
                JOINT_DEVELOPER_TRAINER_REVISION,
                b"\x7fELF-joint-developer-fixture-runner-v1",
                runner_root,
            )
            .unwrap();
        (store, runner.sha256)
    }

    #[test]
    fn operator_disposition_is_durable_and_blocks_candidate_load_and_selection() {
        let (artifact_root, runner_root) = joint_candidate_fixture_roots();
        let (store, runner_sha256) = joint_candidate_store(&runner_root);
        let job_id = completed_joint_developer_job(
            &store,
            &artifact_root,
            &runner_sha256,
            "joint",
            JOINT_INPUT_SCHEMA_ID,
            false,
        );
        let candidate = store
            .register_native_candidate(&job_id, &artifact_root)
            .unwrap();
        assert!(store
            .dispose_native_candidate(&candidate.id, "rejected", "failed held-out check", false)
            .is_err());

        let disposition = store
            .dispose_native_candidate(&candidate.id, "rejected", "failed held-out check", true)
            .unwrap();
        assert_eq!(disposition.disposition, "rejected");
        assert_eq!(disposition.authorized_by, "human-cli");
        assert_eq!(
            store.native_candidate_disposition(&candidate.id).unwrap(),
            Some(disposition)
        );
        assert!(store
            .native_candidate_bundle(&candidate.id, &artifact_root)
            .is_err());
        assert!(store
            .select_native_candidate(
                &candidate.id,
                &candidate.capability,
                &candidate.role,
                candidate.version,
                &candidate.artifact_sha256,
                0,
                true,
                &artifact_root,
            )
            .is_err());
        assert!(store
            .dispose_native_candidate(&candidate.id, "retired", "duplicate", true)
            .is_err());
        assert_eq!(store.native_model_candidates().unwrap().len(), 1);
        let _ = std::fs::remove_dir_all(artifact_root.parent().unwrap());
    }

    #[test]
    fn active_native_candidate_cannot_be_retired() {
        let (artifact_root, runner_root) = joint_candidate_fixture_roots();
        let (store, runner_sha256) = joint_candidate_store(&runner_root);
        let job_id = completed_joint_developer_job(
            &store,
            &artifact_root,
            &runner_sha256,
            "joint",
            JOINT_INPUT_SCHEMA_ID,
            false,
        );
        let candidate = store
            .register_native_candidate(&job_id, &artifact_root)
            .unwrap();
        {
            let db = store.lock().unwrap();
            db.execute(
                "INSERT INTO native_model_selections(id,capability,role,revision,action,candidate_id,candidate_version,artifact_sha256,created) VALUES(?1,?2,?3,1,'select',?4,?5,?6,?7)",
                params![Uuid::new_v4().to_string(), candidate.capability, candidate.role, candidate.id, candidate.version, candidate.artifact_sha256, now()],
            )
            .unwrap();
        }
        assert!(store
            .dispose_native_candidate(&candidate.id, "retired", "active", true)
            .is_err());
        assert!(store
            .native_candidate_disposition(&candidate.id)
            .unwrap()
            .is_none());
        let _ = std::fs::remove_dir_all(artifact_root.parent().unwrap());
    }

    #[test]
    fn native_candidate_disposition_migration_from_v51_is_idempotent() {
        let root =
            std::env::temp_dir().join(format!("native-disposition-migration-{}", Uuid::new_v4()));
        std::fs::DirBuilder::new()
            .mode(0o700)
            .create(&root)
            .unwrap();
        let database = root.join("fabric.sqlite3");
        let store = Store::open(&database).unwrap();
        {
            let db = store.lock().unwrap();
            db.execute_batch(
                "DROP TRIGGER native_model_candidate_dispositions_no_delete;
                 DROP TRIGGER native_model_candidate_dispositions_no_update;
                 DROP TRIGGER native_model_candidate_dispositions_quota;
                 DROP INDEX native_model_candidate_dispositions_kind;
                 DROP TABLE native_model_candidate_dispositions;
                 PRAGMA user_version=51;",
            )
            .unwrap();
        }
        drop(store);
        let migrated = Store::open(&database).unwrap();
        let version: i64 = migrated
            .lock()
            .unwrap()
            .pragma_query_value(None, "user_version", |row| row.get(0))
            .unwrap();
        assert_eq!(version, 52);
        drop(migrated);
        let reopened = Store::open(&database).unwrap();
        assert_eq!(
            reopened
                .lock()
                .unwrap()
                .pragma_query_value(None, "user_version", |row| row.get::<_, i64>(0))
                .unwrap(),
            52
        );
        drop(reopened);
        let _ = std::fs::remove_dir_all(root);
    }

    fn joint_comparison_report(candidate_sha: &str, baseline_sha: &str) -> Vec<u8> {
        let metrics = |artifact_sha: &str, exact: u64, bytes: u64| {
            json!({
                "evaluator_id":"joint_developer.runtime_generation.v1",
                "evaluator_revision":"1",
                "evaluator_sha256":"a".repeat(64),
                "execution":"store_fixture",
                "device":"cpu",
                "evaluation_wall_time_ms":1,
                "artifact_sha256":artifact_sha,
                "dataset_sha256":"b".repeat(64),
                "split_manifest_sha256":"c".repeat(64),
                "split":"test",
                "artifact_test_dataset_sha256":"b".repeat(64),
                "episodes":1,
                "repository_groups":1,
                "turns":2,
                "generated_target_matches":exact,
                "exact_target_accuracy":exact as f64 / 2.0,
                "byte_token_matches":bytes,
                "byte_token_count":2,
                "byte_token_accuracy":bytes as f64 / 2.0,
                "tool_call_target_matches":0,
                "tool_call_targets":0,
                "tool_call_target_accuracy":null,
                "praxis_action":{"correct":1,"total":1,"accuracy":1.0},
                "noesis_candidate":{"correct":1,"total":1,"accuracy":1.0},
                "noesis_control":{"correct":1,"total":1,"accuracy":1.0}
            })
        };
        serde_json::to_vec(&json!({
            "format_version":1,
            "evaluation_kind":"joint_developer_candidate_vs_exact_baseline",
            "independent_evaluation":false,
            "device":"cpu",
            "candidate":metrics(candidate_sha, 2, 2),
            "baseline":metrics(baseline_sha, 1, 1),
            "deltas":{
                "exact_target_accuracy":0.5,
                "byte_token_accuracy":0.5,
                "tool_call_target_accuracy":null,
                "praxis_action_accuracy":0.0,
                "noesis_candidate_accuracy":0.0,
                "noesis_control_accuracy":0.0
            },
            "no_regression":{
                "passed":true,
                "exact_target_accuracy_not_decreased":true,
                "byte_token_accuracy_not_decreased":true,
                "tool_call_accuracy_not_decreased_when_scored":true,
                "praxis_action_accuracy_not_decreased_when_scored":true,
                "noesis_candidate_accuracy_not_decreased_when_scored":true,
                "noesis_control_accuracy_not_decreased_when_scored":true,
                "rule":"fixture"
            },
            "acceptance":{
                "primary_metric_improved":true,
                "passed":true,
                "primary_rule":"fixture"
            }
        }))
        .unwrap()
    }

    fn joint_external_comparison_report(candidate_sha: &str, baseline_sha: &str) -> Vec<u8> {
        let metrics = |artifact_sha: &str, exact: u64, bytes: u64| {
            json!({
                "artifact_sha256":artifact_sha,
                "artifact_train_dataset_sha256":"d".repeat(64),
                "artifact_validation_dataset_sha256":"e".repeat(64),
                "artifact_declared_test_dataset_sha256":"f".repeat(64),
                "episodes":1,
                "repository_groups":1,
                "turns":2,
                "generated_target_matches":exact,
                "exact_target_accuracy":exact as f64 / 2.0,
                "byte_token_matches":bytes,
                "byte_token_count":2,
                "byte_token_accuracy":bytes as f64 / 2.0,
                "tool_call_target_matches":0,
                "tool_call_targets":0,
                "tool_call_target_accuracy":null,
                "praxis_action":{"correct":1,"total":1,"accuracy":1.0},
                "noesis_candidate":{"correct":1,"total":1,"accuracy":1.0},
                "noesis_control":{"correct":1,"total":1,"accuracy":1.0},
                "generated_byte_tokens":2,
                "load_and_inference_wall_time_ms":2,
                "inference_wall_time_ms":1,
                "process_peak_rss_kib":null
            })
        };
        serde_json::to_vec(&json!({
            "format_version":1,
            "evaluation_kind":"joint_developer_external_suite_candidate_vs_baseline",
            "independent_evaluation":false,
            "suite_input_mode":"separately_supplied_external_dataset_and_manifest",
            "provenance_status":"caller_supplied_claims",
            "trust_limit":"fixture report; no independence proof",
            "evaluator_sha256":"a".repeat(64),
            "device":"cpu",
            "suite_manifest_sha256":"b".repeat(64),
            "suite_dataset_sha256":"c".repeat(64),
            "suite_id":"external.fixture",
            "suite_revision":"1",
            "suite_publisher":"fixture-publisher",
            "suite_source_sha256":"9".repeat(64),
            "suite_license":"CC0",
            "suite_episodes":1,
            "suite_repository_groups":1,
            "exact_target_accuracy_delta":0.5,
            "byte_token_accuracy_delta":0.5,
            "tool_call_accuracy_delta":null,
            "generated_byte_tokens_delta":0,
            "load_and_inference_wall_time_ms_delta":0,
            "inference_wall_time_ms_delta":0,
            "process_peak_rss_kib_delta":null,
            "no_regression_passed":true,
            "improvement_passed":true,
            "candidate":metrics(candidate_sha, 2, 2),
            "baseline":metrics(baseline_sha, 1, 1)
        }))
        .unwrap()
    }

    #[test]
    fn external_joint_evaluation_receipt_is_persisted_and_can_gate_explicit_selection() {
        let (artifact_root, runner_root) = joint_candidate_fixture_roots();
        let database_path = artifact_root
            .parent()
            .expect("candidate fixture has a root")
            .join("state.sqlite3");
        let store = Store::open(&database_path).unwrap();
        let runner_sha256 = store
            .register_training_runner(
                JOINT_DEVELOPER_TRAINER_ID,
                JOINT_DEVELOPER_TRAINER_REVISION,
                b"\x7fELF-joint-developer-fixture-runner-v1",
                &runner_root,
            )
            .unwrap()
            .sha256;
        let baseline_job = completed_joint_developer_job(
            &store,
            &artifact_root,
            &runner_sha256,
            "joint",
            JOINT_INPUT_SCHEMA_ID,
            false,
        );
        let baseline = store
            .register_native_candidate(&baseline_job, &artifact_root)
            .unwrap();
        let candidate_job = completed_joint_developer_job_with_seed(
            &store,
            &artifact_root,
            &runner_sha256,
            "joint",
            JOINT_INPUT_SCHEMA_ID,
            false,
            30,
            Vec::new(),
        );
        let candidate = store
            .register_native_candidate(&candidate_job, &artifact_root)
            .unwrap();
        assert!(!store
            .native_candidate_was_ever_selected(&candidate.id)
            .unwrap());
        let mut no_improvement: serde_json::Value =
            serde_json::from_slice(&joint_external_comparison_report(
                &candidate.artifact_sha256,
                &baseline.artifact_sha256,
            ))
            .unwrap();
        no_improvement["candidate"] = no_improvement["baseline"].clone();
        no_improvement["candidate"]["artifact_sha256"] = json!(candidate.artifact_sha256.clone());
        no_improvement["exact_target_accuracy_delta"] = json!(0.0);
        no_improvement["byte_token_accuracy_delta"] = json!(0.0);
        no_improvement["improvement_passed"] = json!(false);
        let rejected = store
            .record_joint_developer_evaluation(
                &candidate.id,
                &baseline.id,
                &serde_json::to_vec(&no_improvement).unwrap(),
            )
            .unwrap();
        assert!(!rejected.passed);
        assert!(store
            .select_joint_developer_candidate(
                &candidate.id,
                candidate.version,
                &candidate.artifact_sha256,
                &rejected.id,
                0,
                true,
                &artifact_root,
            )
            .is_err());
        let dataset_bytes = b"repository-disjoint held-out episode fixture";
        let manifest_bytes = b"suite manifest fixture";
        let mut report_value: serde_json::Value =
            serde_json::from_slice(&joint_external_comparison_report(
                &candidate.artifact_sha256,
                &baseline.artifact_sha256,
            ))
            .unwrap();
        report_value["suite_dataset_sha256"] = json!(hash(dataset_bytes));
        report_value["suite_manifest_sha256"] = json!(hash(manifest_bytes));
        let report = serde_json::to_vec(&report_value).unwrap();
        let receipt = store
            .record_joint_developer_evaluation(&candidate.id, &baseline.id, &report)
            .unwrap();
        assert!(receipt.passed);
        assert!(!receipt.independent_evaluation);
        assert_eq!(receipt.dataset_sha256, hash(dataset_bytes));
        assert_eq!(receipt.split_manifest_sha256, hash(manifest_bytes));
        store
            .retain_joint_developer_external_evaluation_inputs(
                &receipt.id,
                dataset_bytes,
                manifest_bytes,
            )
            .unwrap();
        store
            .retain_joint_developer_external_evaluation_inputs(
                &receipt.id,
                dataset_bytes,
                manifest_bytes,
            )
            .unwrap();
        assert_eq!(
            store
                .joint_developer_external_evaluation_inputs(&receipt.id)
                .unwrap()
                .unwrap(),
            (dataset_bytes.to_vec(), manifest_bytes.to_vec())
        );
        drop(store);
        let store = Store::open(&database_path).unwrap();
        assert_eq!(
            store
                .joint_developer_external_evaluation_inputs(&receipt.id)
                .unwrap()
                .unwrap(),
            (dataset_bytes.to_vec(), manifest_bytes.to_vec())
        );
        assert!(store
            .retain_joint_developer_external_evaluation_inputs(
                &receipt.id,
                b"different dataset bytes",
                manifest_bytes,
            )
            .is_err());
        assert_eq!(
            store
                .joint_developer_evaluation_for_pins(
                    &candidate.id,
                    &baseline.id,
                    &receipt.evaluator_sha256,
                    &receipt.dataset_sha256,
                    &receipt.split_manifest_sha256,
                )
                .unwrap()
                .unwrap()
                .id,
            receipt.id
        );
        assert!(store
            .joint_developer_evaluation_for_pins(
                &candidate.id,
                &baseline.id,
                &"d".repeat(64),
                &receipt.dataset_sha256,
                &receipt.split_manifest_sha256,
            )
            .unwrap()
            .is_none());
        assert_eq!(
            store
                .joint_developer_evaluation_report(&receipt.id)
                .unwrap(),
            report
        );

        let selection = store
            .select_joint_developer_candidate(
                &candidate.id,
                candidate.version,
                &candidate.artifact_sha256,
                &receipt.id,
                0,
                true,
                &artifact_root,
            )
            .unwrap();
        assert!(store
            .native_candidate_was_ever_selected(&candidate.id)
            .unwrap());
        assert_eq!(selection.candidate_id, candidate.id);
        assert_eq!(selection.revision, 1);
        assert!(store
            .select_joint_developer_candidate(
                &candidate.id,
                candidate.version,
                &candidate.artifact_sha256,
                &receipt.id,
                1,
                false,
                &artifact_root,
            )
            .is_err());
        let _ = std::fs::remove_dir_all(artifact_root.parent().unwrap());
    }

    #[test]
    fn joint_developer_job_registers_inactive_candidate_and_returns_exact_validated_bundle() {
        let (artifact_root, runner_root) = joint_candidate_fixture_roots();
        let (store, runner_sha256) = joint_candidate_store(&runner_root);
        let job_id = completed_joint_developer_job(
            &store,
            &artifact_root,
            &runner_sha256,
            "joint",
            JOINT_INPUT_SCHEMA_ID,
            false,
        );
        let job = store.training_job(&job_id).unwrap();
        let original = store
            .read_training_job_blob(&job, "artifact", &artifact_root)
            .unwrap();
        let candidate = store
            .register_native_candidate(&job_id, &artifact_root)
            .unwrap();
        assert_eq!(candidate.capability, "developer.agent");
        assert_eq!(candidate.role, "expert");
        assert_eq!(candidate.state, "inactive");
        let (retrieved, bundle) = store
            .native_candidate_bundle(&candidate.id, &artifact_root)
            .unwrap();
        assert_eq!(retrieved, candidate);
        assert_eq!(bundle, original);
        let loaded = cogfabric_jev_model::joint_developer::load_artifact(
            &bundle,
            &cogfabric_jev_model::cpu_device(),
        )
        .unwrap();
        loaded.validate_executable_candidate().unwrap();

        // Simulate the immutable compatibility record emitted by the v48
        // migration for an exact selection that existed before receipts.
        let legacy_selection_id = Uuid::new_v4().to_string();
        {
            let db = store.lock().unwrap();
            db.execute(
                "INSERT INTO native_model_selections(id,capability,role,revision,action,candidate_id,candidate_version,artifact_sha256,previous_selection_id,rollback_target_selection_id,created) VALUES(?1,'developer.agent','expert',1,'select',?2,?3,?4,NULL,NULL,?5)",
                params![legacy_selection_id,candidate.id,candidate.version,candidate.artifact_sha256,now()],
            )
            .unwrap();
            db.execute(
                "INSERT INTO joint_developer_candidate_selection_legacy(selection_id,compatibility_reason,recorded) VALUES(?1,'pre_v48_exact_selection_preserved',?2)",
                params![legacy_selection_id,now()],
            )
            .unwrap();
        }
        let legacy = store
            .native_candidate_selection_current("developer.agent", "expert")
            .unwrap()
            .unwrap();
        assert_eq!(legacy.id, legacy_selection_id);
        assert_eq!(legacy.artifact_sha256, candidate.artifact_sha256);
    }

    #[test]
    fn joint_developer_selection_hot_swaps_after_sessions_drain_and_can_unload_reload() {
        use crate::{config::Config, engine::Engine};
        use std::sync::Arc;

        let root =
            std::env::temp_dir().join(format!("joint-developer-hot-swap-{}", Uuid::new_v4()));
        std::fs::DirBuilder::new()
            .mode(0o700)
            .create(&root)
            .unwrap();
        let artifact_root = root.join("training-artifacts");
        let runner_root = root.join("training-runners");
        for path in [&artifact_root, &runner_root] {
            std::fs::DirBuilder::new().mode(0o700).create(path).unwrap();
        }
        let (store, runner_sha256) = joint_candidate_store(&runner_root);
        let store = Arc::new(store);
        let first_job = completed_joint_developer_job(
            &store,
            &artifact_root,
            &runner_sha256,
            "joint",
            JOINT_INPUT_SCHEMA_ID,
            false,
        );
        let first = store
            .register_native_candidate(&first_job, &artifact_root)
            .unwrap();
        let baseline_job = completed_joint_developer_job_with_seed(
            &store,
            &artifact_root,
            &runner_sha256,
            "joint",
            JOINT_INPUT_SCHEMA_ID,
            false,
            30,
            Vec::new(),
        );
        let baseline = store
            .register_native_candidate(&baseline_job, &artifact_root)
            .unwrap();
        assert!(store
            .select_native_candidate(
                &first.id,
                "developer.agent",
                "expert",
                first.version,
                &first.artifact_sha256,
                0,
                true,
                &artifact_root,
            )
            .is_err());
        let first_report =
            joint_comparison_report(&first.artifact_sha256, &baseline.artifact_sha256);
        let first_receipt = store
            .record_joint_developer_evaluation(&first.id, &baseline.id, &first_report)
            .unwrap();
        assert!(first_receipt.passed);
        assert_eq!(first_receipt.comparison_mode, "bootstrap");
        let first_selection = store
            .select_joint_developer_candidate(
                &first.id,
                first.version,
                &first.artifact_sha256,
                &first_receipt.id,
                0,
                true,
                &artifact_root,
            )
            .unwrap();
        let (_, first_bundle) = store
            .native_candidate_bundle(&first.id, &artifact_root)
            .unwrap();
        let engine = Engine::new(
            crate::config::Config {
                home: root.clone(),
                ..Config::default()
            },
            store.clone(),
        )
        .with_registered_joint_developer_candidate_selection(
            first.clone(),
            first_bundle,
            Some(first_selection.clone()),
            true,
        )
        .unwrap();
        let session = engine
            .create_joint_developer_session("developer.agent")
            .unwrap();

        let second_job = completed_joint_developer_job_with_seed(
            &store,
            &artifact_root,
            &runner_sha256,
            "joint",
            JOINT_INPUT_SCHEMA_ID,
            false,
            31,
            Vec::new(),
        );
        let second = store
            .register_native_candidate(&second_job, &artifact_root)
            .unwrap();
        let second_report =
            joint_comparison_report(&second.artifact_sha256, &first.artifact_sha256);
        let second_receipt = store
            .record_joint_developer_evaluation(&second.id, &first.id, &second_report)
            .unwrap();
        assert_eq!(second_receipt.comparison_mode, "incumbent");
        let second_selection = store
            .select_joint_developer_candidate(
                &second.id,
                second.version,
                &second.artifact_sha256,
                &second_receipt.id,
                1,
                true,
                &artifact_root,
            )
            .unwrap();
        let mut stale_baseline_report: serde_json::Value =
            serde_json::from_slice(&second_report).unwrap();
        stale_baseline_report["candidate"]["evaluation_wall_time_ms"] = json!(2);
        let stale_baseline_report = serde_json::to_vec(&stale_baseline_report).unwrap();
        assert!(store
            .record_joint_developer_evaluation(&second.id, &baseline.id, &stale_baseline_report,)
            .is_err());

        assert!(engine
            .reload_current_joint_developer_candidate(
                "developer.agent",
                second_selection.revision,
                &artifact_root,
                true,
            )
            .is_err());
        engine.close_joint_developer_session(&session.id).unwrap();
        let reloaded = engine
            .reload_current_joint_developer_candidate(
                "developer.agent",
                second_selection.revision,
                &artifact_root,
                true,
            )
            .unwrap();
        assert_eq!(
            reloaded.native_candidate,
            Some((second.id.clone(), second.version))
        );
        assert_eq!(
            reloaded
                .native_selection
                .as_ref()
                .map(|selection| selection.revision),
            Some(second_selection.revision)
        );

        engine
            .unload_current_joint_developer_candidate(
                "developer.agent",
                second_selection.revision,
                true,
            )
            .unwrap();
        assert!(engine
            .joint_developer_runtime_identity("developer.agent")
            .is_err());
        let reloaded_again = engine
            .reload_current_joint_developer_candidate(
                "developer.agent",
                second_selection.revision,
                &artifact_root,
                true,
            )
            .unwrap();
        assert_eq!(reloaded_again.artifact_sha256, second.artifact_sha256);

        let rollback = store
            .rollback_native_candidate_selection(
                "developer.agent",
                "expert",
                &first_selection.id,
                second_selection.revision,
                true,
                &artifact_root,
            )
            .unwrap();
        assert_eq!(rollback.action, "rollback");
        assert_eq!(rollback.revision, second_selection.revision + 1);
        assert_eq!(
            rollback.rollback_target_selection_id.as_deref(),
            Some(first_selection.id.as_str())
        );
        let rolled_back = engine
            .reload_current_joint_developer_candidate(
                "developer.agent",
                rollback.revision,
                &artifact_root,
                true,
            )
            .unwrap();
        assert_eq!(
            rolled_back.native_candidate,
            Some((first.id.clone(), first.version))
        );
        assert_eq!(rolled_back.artifact_sha256, first.artifact_sha256);
        assert_eq!(
            rolled_back
                .native_selection
                .as_ref()
                .map(|selection| selection.revision),
            Some(rollback.revision)
        );
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn joint_developer_registration_rejects_wrong_stage_schema_and_checkpoint_hash() {
        let (artifact_root, runner_root) = joint_candidate_fixture_roots();
        let (store, runner_sha256) = joint_candidate_store(&runner_root);
        for (stage, schema, corrupt_digest) in [
            ("encoder_decoder", JOINT_INPUT_SCHEMA_ID, false),
            ("joint", "cgf.developer_episode.wrong.v1", false),
            ("joint", JOINT_INPUT_SCHEMA_ID, true),
        ] {
            let job_id = completed_joint_developer_job(
                &store,
                &artifact_root,
                &runner_sha256,
                stage,
                schema,
                corrupt_digest,
            );
            assert!(store
                .register_native_candidate(&job_id, &artifact_root)
                .is_err());
            assert!(store.native_model_candidates().unwrap().is_empty());
        }
    }

    #[test]
    fn derived_native_candidate_pins_retained_parent_and_rejects_redundant_artifact() {
        let (artifact_root, runner_root) = joint_candidate_fixture_roots();
        let (store, runner_sha256) = joint_candidate_store(&runner_root);
        let parent_job = completed_joint_developer_job_with_seed(
            &store,
            &artifact_root,
            &runner_sha256,
            "joint",
            JOINT_INPUT_SCHEMA_ID,
            false,
            29,
            Vec::new(),
        );
        let parent = store
            .register_native_candidate(&parent_job, &artifact_root)
            .unwrap();
        assert!(store
            .native_model_candidate_lineage(&parent.id)
            .unwrap()
            .is_empty());

        let parent_pin = NativeModelParentPin {
            id: parent.id.clone(),
            version: parent.version,
            artifact_sha256: parent.artifact_sha256.clone(),
        };
        let child_job = completed_joint_developer_job_with_seed(
            &store,
            &artifact_root,
            &runner_sha256,
            "joint",
            JOINT_INPUT_SCHEMA_ID,
            false,
            30,
            vec![parent_pin.clone()],
        );
        let child = store
            .register_native_candidate(&child_job, &artifact_root)
            .unwrap();
        assert_eq!(child.state, "inactive");
        assert_ne!(child.artifact_sha256, parent.artifact_sha256);
        let lineage = store.native_model_candidate_lineage(&child.id).unwrap();
        assert_eq!(lineage.len(), 1);
        assert_eq!(lineage[0].child_id, child.id);
        assert_eq!(lineage[0].parent, parent_pin);
        assert_eq!(lineage[0].derivation_kind, "fine_tuning");

        let stale_job = completed_joint_developer_job_with_seed(
            &store,
            &artifact_root,
            &runner_sha256,
            "joint",
            JOINT_INPUT_SCHEMA_ID,
            false,
            31,
            Vec::new(),
        );
        let before_stale = store.native_model_candidates().unwrap().len();
        let mut stale_pin = NativeModelParentPin {
            id: parent.id.clone(),
            version: parent.version,
            artifact_sha256: parent.artifact_sha256.clone(),
        };
        stale_pin.artifact_sha256 = if parent.artifact_sha256 == "0".repeat(64) {
            "1".repeat(64)
        } else {
            "0".repeat(64)
        };
        assert!(store
            .register_native_candidate_from_parents(
                &stale_job,
                &artifact_root,
                &[stale_pin],
                "fine_tuning",
            )
            .is_err());
        assert_eq!(store.native_model_candidates().unwrap().len(), before_stale);

        let duplicate_artifact_job = completed_joint_developer_job_with_seed(
            &store,
            &artifact_root,
            &runner_sha256,
            "joint",
            JOINT_INPUT_SCHEMA_ID,
            false,
            30,
            vec![parent_pin],
        );
        assert_ne!(duplicate_artifact_job, child_job);
        assert!(store
            .register_native_candidate(&duplicate_artifact_job, &artifact_root)
            .is_err());
        assert_eq!(store.native_model_candidates().unwrap().len(), before_stale);

        let db = store.lock().unwrap();
        assert!(db
            .execute(
                "UPDATE native_model_candidate_lineage SET derivation_kind='merge' WHERE child_id=?1",
                [&child.id],
            )
            .is_err());
        assert!(db
            .execute(
                "DELETE FROM native_model_candidate_lineage WHERE child_id=?1",
                [&child.id],
            )
            .is_err());
        drop(db);
        let _ = std::fs::remove_dir_all(artifact_root.parent().unwrap());
    }

    #[test]
    fn joint_developer_candidate_bundle_revalidates_store_blob_integrity() {
        let (artifact_root, runner_root) = joint_candidate_fixture_roots();
        let (store, runner_sha256) = joint_candidate_store(&runner_root);
        let job_id = completed_joint_developer_job(
            &store,
            &artifact_root,
            &runner_sha256,
            "joint",
            JOINT_INPUT_SCHEMA_ID,
            false,
        );
        let candidate = store
            .register_native_candidate(&job_id, &artifact_root)
            .unwrap();
        let artifact_path = artifact_root
            .join(&candidate.job_id)
            .join(format!("{}.artifact", candidate.artifact_sha256));
        std::fs::set_permissions(&artifact_path, std::fs::Permissions::from_mode(0o600)).unwrap();
        let mut tampered = std::fs::read(&artifact_path).unwrap();
        let last = tampered.len() - 1;
        tampered[last] ^= 1;
        std::fs::write(&artifact_path, tampered).unwrap();
        assert!(store
            .native_candidate_bundle(&candidate.id, &artifact_root)
            .is_err());
    }

    fn completed_graph_path_candidate(
        store: &Store,
        mut spec: TrainingJobSpec,
        runner_sha256: &str,
        artifact_root: &std::path::Path,
        model_id: &str,
    ) -> NativeModelCandidate {
        let seed = spec.seed;
        spec.dataset_sha256 = hash(format!("graph-path dataset {seed}").as_bytes());
        spec.train_split_sha256 = hash(format!("graph-path train {seed}").as_bytes());
        spec.validation_split_sha256 = hash(format!("graph-path validation {seed}").as_bytes());
        spec.test_split_sha256 = hash(format!("graph-path test {seed}").as_bytes());
        let job = store.create_training_job(spec).unwrap();
        let running = store
            .start_training_job_with_runner(&job.id, job.revision, runner_sha256)
            .unwrap();
        let device = cogfabric_jev_model::cpu_device();
        let model = ModularNoesisModel::new(
            NoesisMechanism::Solver,
            cogfabric_jev_model::graph_path_schema::GRAPH_PATH_OBSERVATION_WIDTH,
            cogfabric_jev_model::graph_path_schema::GRAPH_PATH_CANDIDATE_WIDTH,
            cogfabric_jev_model::graph_path_schema::GRAPH_PATH_HIDDEN_WIDTH,
            cogfabric_jev_model::graph_path_schema::GRAPH_PATH_MESSAGE_WIDTH,
            cogfabric_jev_model::graph_path_schema::GRAPH_PATH_OUTPUT_WIDTH,
            &device,
        )
        .unwrap();
        let checkpoint = cogfabric_jev_model::checkpoint_bytes(&model).unwrap();
        let mut manifest = ModularNoesisManifest::for_model(
            model_id,
            NoesisMechanism::Solver,
            &model,
            8,
            &checkpoint,
        );
        manifest.task_schema_id = Some(NOESIS_GRAPH_PATH_SCHEMA_ID.into());
        let bundle =
            encode_artifact_bundle(&manifest.to_json_bytes().unwrap(), &checkpoint).unwrap();
        let evaluation = serde_json::to_vec(&json!({
            "evaluator_id":"noesis_graph_path.same_runner_bfs.v1",
            "evaluator_independent":false,
            "held_out_examples":4,
            "metric_name":"same_runner_test_success_rate",
            "metric_value":0.25,
            "trainer_sha256":runner_sha256,
            "optimizer_updates":8,
            "dataset_identity":{
                "role":"solver","seed":seed,"dataset_sha256":job.spec.dataset_sha256,
                "train_split_sha256":job.spec.train_split_sha256,
                "validation_split_sha256":job.spec.validation_split_sha256,
                "test_split_sha256":job.spec.test_split_sha256
            }
        }))
        .unwrap();
        store
            .finish_executed_training_job(
                &job.id,
                running.revision,
                TrainingResult {
                    artifact_sha256: hash(&bundle),
                    artifact_bytes: bundle.len() as u64,
                    evaluation_sha256: hash(&evaluation),
                    evaluation_bytes: evaluation.len() as u64,
                    evaluator_id: "noesis_graph_path.same_runner_bfs.v1".into(),
                    held_out_examples: 4,
                    metric_name: "same_runner_test_success_rate".into(),
                    metric_value: 0.25,
                },
                &bundle,
                &evaluation,
                artifact_root,
            )
            .unwrap();
        store
            .register_native_candidate(&job.id, artifact_root)
            .unwrap()
    }

    #[tokio::test]
    async fn completed_waypoint_planner_job_selects_from_gap_and_executes_later_task() {
        use cogfabric_jev_model::waypoint6x6_schema::*;

        let root = std::env::temp_dir().join(format!(
            "waypoint-planner-candidate-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::DirBuilder::new()
            .mode(0o700)
            .create(&root)
            .unwrap();
        let artifact_root = root.join("artifacts");
        let runner_root = root.join("runners");
        std::fs::DirBuilder::new()
            .mode(0o700)
            .create(&artifact_root)
            .unwrap();
        std::fs::DirBuilder::new()
            .mode(0o700)
            .create(&runner_root)
            .unwrap();
        let store = std::sync::Arc::new(Store::in_memory().unwrap());
        let runner = store
            .register_training_runner(
                NOESIS_WAYPOINT_PLANNER_TRAINER_ID,
                NOESIS_WAYPOINT_PLANNER_TRAINER_REVISION,
                b"\x7fELF-waypoint-planner-fixture-runner-v1",
                &runner_root,
            )
            .unwrap();
        let spec = TrainingJobSpec {
            format_version: 2,
            capability: "waypoint.plan".into(),
            role: "planner".into(),
            architecture_id: NOESIS_ROLE_ARCHITECTURE_ID.into(),
            architecture_revision: "2".into(),
            trainer_id: NOESIS_WAYPOINT_PLANNER_TRAINER_ID.into(),
            trainer_revision: NOESIS_WAYPOINT_PLANNER_TRAINER_REVISION.into(),
            trainer_config: Some(TrainingJobConfig::NoesisWaypointPlan {
                train_mazes: 16,
                validation_mazes: 8,
                test_mazes: 8,
                learning_rate_micros: 1_000,
                task_schema_id: NOESIS_WAYPOINT_PLANNER_SCHEMA_ID.into(),
            }),
            dataset_sha256: hash(b"waypoint planner dataset"),
            train_split_sha256: hash(b"waypoint planner train"),
            validation_split_sha256: hash(b"waypoint planner validation"),
            test_split_sha256: hash(b"waypoint planner test"),
            source: "authored-fixture".into(),
            license: "CC0".into(),
            seed: 17,
            max_epochs: 1,
            max_updates: 16,
            max_trainable_parameters: NOESIS_WAYPOINT_PLANNER_PARAMETER_COUNT,
            max_wall_seconds: 30,
            max_cuda_vram_bytes: 0,
        };
        let gap_task = store
            .create_task("Find a waypoint Planner for a recorded gap", "standard")
            .unwrap();
        store
            .event(
                &gap_task,
                "capability_gap",
                "praxis",
                json!({
                    "missing":["waypoint.plan"],
                    "task_schema_id":WAYPOINT6X6_PLANNER_SCHEMA_ID
                }),
            )
            .unwrap();
        let requirement = store
            .create_expert_requirement_from_gap(&gap_task, spec.clone())
            .unwrap();
        let job = store
            .create_training_job_from_expert_requirement(&requirement.id)
            .unwrap();
        assert_eq!(
            job.expert_requirement
                .as_ref()
                .map(|pin| pin.requirement_id.as_str()),
            Some(requirement.id.as_str())
        );
        let running = store
            .start_training_job_with_runner(&job.id, job.revision, &runner.sha256)
            .unwrap();
        let device = cogfabric_jev_model::cpu_device();
        let model = ModularNoesisModel::new(
            NoesisMechanism::Planner,
            WAYPOINT6X6_OBSERVATION_WIDTH,
            WAYPOINT6X6_CANDIDATE_WIDTH,
            WAYPOINT6X6_HIDDEN_WIDTH,
            WAYPOINT6X6_MESSAGE_WIDTH,
            WAYPOINT6X6_OUTPUT_WIDTH,
            &device,
        )
        .unwrap();
        assert_eq!(
            model.parameter_count(),
            NOESIS_WAYPOINT_PLANNER_PARAMETER_COUNT as usize
        );
        let checkpoint = cogfabric_jev_model::checkpoint_bytes(&model).unwrap();
        let mut manifest = ModularNoesisManifest::for_model(
            "waypoint-planner-candidate-fixture",
            NoesisMechanism::Planner,
            &model,
            16,
            &checkpoint,
        );
        manifest.task_schema_id = Some(WAYPOINT6X6_PLANNER_SCHEMA_ID.into());
        let bundle =
            encode_artifact_bundle(&manifest.to_json_bytes().unwrap(), &checkpoint).unwrap();
        let evaluation = serde_json::to_vec(&json!({
            "evaluator_id":"noesis_waypoint_planner.same_runner_route_success.v1",
            "evaluator_independent":false,
            "held_out_examples":8,
            "metric_name":"test_complete_ordered_route_success",
            "metric_value":0.0,
            "trainer_sha256":runner.sha256,
            "optimizer_updates":16,
            "dataset_identity":{
                "role":"planner","seed":17,"dataset_sha256":spec.dataset_sha256,
                "train_split_sha256":spec.train_split_sha256,
                "validation_split_sha256":spec.validation_split_sha256,
                "test_split_sha256":spec.test_split_sha256
            }
        }))
        .unwrap();
        store
            .finish_executed_training_job(
                &job.id,
                running.revision,
                TrainingResult {
                    artifact_sha256: hash(&bundle),
                    artifact_bytes: bundle.len() as u64,
                    evaluation_sha256: hash(&evaluation),
                    evaluation_bytes: evaluation.len() as u64,
                    evaluator_id: "noesis_waypoint_planner.same_runner_route_success.v1".into(),
                    held_out_examples: 8,
                    metric_name: "test_complete_ordered_route_success".into(),
                    metric_value: 0.0,
                },
                &bundle,
                &evaluation,
                &artifact_root,
            )
            .unwrap();
        let candidate = store
            .register_native_candidate(&job.id, &artifact_root)
            .unwrap();
        assert_eq!(candidate.capability, "waypoint.plan");
        assert_eq!(candidate.role, "planner");
        assert_eq!(candidate.state, "inactive");
        let selected = crate::gaps::select_native_candidate_from_gap(
            &store,
            &gap_task,
            "waypoint.plan",
            &candidate.id,
            0,
            true,
            &artifact_root,
        )
        .unwrap();
        let selection = selected.selection;
        assert_eq!(selection.action, "select");
        assert_eq!(selection.candidate_id, candidate.id);
        assert!(!selected.verified);
        assert!(!selected.permissions_granted);
        assert!(selected.requires_operator_load);
        let selection_event = store.task(&gap_task).unwrap()["events"]
            .as_array()
            .unwrap()
            .iter()
            .find(|event| event["kind"] == "native_candidate_selected_from_gap")
            .cloned()
            .unwrap();
        assert_eq!(selection_event["payload"]["permissions_granted"], false);
        assert_eq!(selection_event["payload"]["verified"], false);
        assert_eq!(
            store
                .native_candidate_selection_current("waypoint.plan", "planner")
                .unwrap()
                .unwrap()
                .candidate_id,
            candidate.id
        );
        let (_, artifact) = store
            .native_candidate_bundle(&candidate.id, &artifact_root)
            .unwrap();
        let (manifest_bytes, checkpoint_bytes) =
            cogfabric_jev_model::modular_noesis::decode_artifact_bundle(&artifact).unwrap();
        let loaded: ModularNoesisManifest = serde_json::from_slice(&manifest_bytes).unwrap();
        assert_eq!(
            loaded.task_schema_id.as_deref(),
            Some(WAYPOINT6X6_PLANNER_SCHEMA_ID)
        );
        assert_eq!(checkpoint_bytes, checkpoint);

        let engine = crate::engine::Engine::new(
            crate::config::Config {
                interpret_goals: false,
                max_calls: 16,
                max_cycles: 12,
                ..crate::config::Config::default()
            },
            store.clone(),
        )
        .with_registered_modular_noesis_candidates_with_selections(
            [(
                NoesisMechanism::Planner,
                (candidate.clone(), artifact, Some(selection.clone())),
            )]
            .into(),
            true,
        )
        .unwrap();
        let task = Waypoint6x6Task {
            walls: vec![false; 36],
            start: 0,
            waypoint_a: 1,
            waypoint_b: 2,
            goal: 3,
        };
        let outcome = engine
            .run_profile(
                &format!("waypoint6x6:{}", serde_json::to_string(&task).unwrap()),
                "research",
                crate::engine::ExecutionProfile::Full,
            )
            .await
            .unwrap();
        assert!(outcome.calls <= 16);
        assert!(outcome.cycles <= 12);
        let events = store.task(&outcome.task_id).unwrap();
        let events = events["events"].as_array().unwrap();
        assert!(events.iter().any(|event| {
            event["kind"] == "native_waypoint_task_pin"
                && event["payload"]["candidate_id"] == candidate.id
                && event["payload"]["selection_id"] == selection.id
        }));
        std::fs::remove_dir_all(root).unwrap();
    }

    fn completed_graph_critic_candidate(
        store: &Store,
        runner_sha256: &str,
        artifact_root: &std::path::Path,
    ) -> NativeModelCandidate {
        let spec = TrainingJobSpec {
            format_version: 2,
            capability: "path.critic".into(),
            role: "critic".into(),
            architecture_id: NOESIS_ROLE_ARCHITECTURE_ID.into(),
            architecture_revision: "2".into(),
            trainer_id: NOESIS_GRAPH_CRITIC_TRAINER_ID.into(),
            trainer_revision: NOESIS_GRAPH_CRITIC_TRAINER_REVISION.into(),
            trainer_config: Some(TrainingJobConfig::NoesisGraphCritic {
                train_graphs: 8,
                validation_graphs: 4,
                test_graphs: 4,
                learning_rate_micros: 1_000,
                task_schema_id: NOESIS_GRAPH_CRITIC_SCHEMA_ID.into(),
            }),
            dataset_sha256: hash(b"in-flight pair critic dataset"),
            train_split_sha256: hash(b"in-flight pair critic train"),
            validation_split_sha256: hash(b"in-flight pair critic validation"),
            test_split_sha256: hash(b"in-flight pair critic test"),
            source: "fixture".into(),
            license: "CC0".into(),
            seed: 912,
            max_epochs: 1,
            max_updates: 32,
            max_trainable_parameters: NOESIS_GRAPH_CRITIC_PARAMETER_COUNT,
            max_wall_seconds: 30,
            max_cuda_vram_bytes: 0,
        };
        let job = store.create_training_job(spec).unwrap();
        let running = store
            .start_training_job_with_runner(&job.id, job.revision, runner_sha256)
            .unwrap();
        let device = cogfabric_jev_model::cpu_device();
        let model = ModularNoesisModel::new(
            NoesisMechanism::Critic,
            cogfabric_jev_model::graph_path_schema::GRAPH_PATH_OBSERVATION_WIDTH,
            cogfabric_jev_model::graph_path_schema::GRAPH_PATH_CRITIC_CANDIDATE_WIDTH,
            cogfabric_jev_model::graph_path_schema::GRAPH_PATH_HIDDEN_WIDTH,
            cogfabric_jev_model::graph_path_schema::GRAPH_PATH_MESSAGE_WIDTH,
            cogfabric_jev_model::graph_path_schema::GRAPH_PATH_OUTPUT_WIDTH,
            &device,
        )
        .unwrap();
        let checkpoint = cogfabric_jev_model::checkpoint_bytes(&model).unwrap();
        let mut manifest = ModularNoesisManifest::for_model(
            "in-flight-pair-graph-critic",
            NoesisMechanism::Critic,
            &model,
            32,
            &checkpoint,
        );
        manifest.task_schema_id = Some(NOESIS_GRAPH_CRITIC_SCHEMA_ID.into());
        let bundle =
            encode_artifact_bundle(&manifest.to_json_bytes().unwrap(), &checkpoint).unwrap();
        let evaluation = serde_json::to_vec(&json!({
            "evaluator_id":"noesis_graph_critic.same_runner_critic.v1",
            "evaluator_independent":false,
            "held_out_examples":16,
            "metric_name":"same_runner_accuracy",
            "metric_value":0.5,
            "trainer_sha256":runner_sha256,
            "optimizer_updates":32,
            "dataset_identity":{
                "role":"critic","seed":912,"dataset_sha256":job.spec.dataset_sha256,
                "train_split_sha256":job.spec.train_split_sha256,
                "validation_split_sha256":job.spec.validation_split_sha256,
                "test_split_sha256":job.spec.test_split_sha256
            }
        }))
        .unwrap();
        store
            .finish_executed_training_job(
                &job.id,
                running.revision,
                TrainingResult {
                    artifact_sha256: hash(&bundle),
                    artifact_bytes: bundle.len() as u64,
                    evaluation_sha256: hash(&evaluation),
                    evaluation_bytes: evaluation.len() as u64,
                    evaluator_id: "noesis_graph_critic.same_runner_critic.v1".into(),
                    held_out_examples: 16,
                    metric_name: "same_runner_accuracy".into(),
                    metric_value: 0.5,
                },
                &bundle,
                &evaluation,
                artifact_root,
            )
            .unwrap();
        store
            .register_native_candidate(&job.id, artifact_root)
            .unwrap()
    }

    fn completed_graph_explorer_candidate(
        store: &Store,
        runner_sha256: &str,
        artifact_root: &std::path::Path,
    ) -> NativeModelCandidate {
        let spec = TrainingJobSpec {
            format_version: 2,
            capability: "path.explore".into(),
            role: "explorer".into(),
            architecture_id: NOESIS_ROLE_ARCHITECTURE_ID.into(),
            architecture_revision: "2".into(),
            trainer_id: NOESIS_GRAPH_EXPLORER_TRAINER_ID.into(),
            trainer_revision: NOESIS_GRAPH_EXPLORER_TRAINER_REVISION.into(),
            trainer_config: Some(TrainingJobConfig::NoesisGraphPath {
                train_graphs: 8,
                validation_graphs: 4,
                test_graphs: 4,
                learning_rate_micros: 1_000,
                task_schema_id: NOESIS_GRAPH_EXPLORER_SCHEMA_ID.into(),
            }),
            dataset_sha256: hash(b"graph Explorer dataset"),
            train_split_sha256: hash(b"graph Explorer train"),
            validation_split_sha256: hash(b"graph Explorer validation"),
            test_split_sha256: hash(b"graph Explorer test"),
            source: "fixture".into(),
            license: "CC0".into(),
            seed: 8721,
            max_epochs: 1,
            max_updates: 8,
            max_trainable_parameters: NOESIS_GRAPH_EXPLORER_PARAMETER_COUNT,
            max_wall_seconds: 30,
            max_cuda_vram_bytes: 0,
        };
        let job = store.create_training_job(spec).unwrap();
        let running = store
            .start_training_job_with_runner(&job.id, job.revision, runner_sha256)
            .unwrap();
        let device = cogfabric_jev_model::cpu_device();
        let model = ModularNoesisModel::new(
            NoesisMechanism::Explorer,
            cogfabric_jev_model::graph_path_schema::GRAPH_PATH_OBSERVATION_WIDTH,
            cogfabric_jev_model::graph_path_schema::GRAPH_PATH_EXPLORER_CANDIDATE_WIDTH,
            cogfabric_jev_model::graph_path_schema::GRAPH_PATH_HIDDEN_WIDTH,
            cogfabric_jev_model::graph_path_schema::GRAPH_PATH_MESSAGE_WIDTH,
            cogfabric_jev_model::graph_path_schema::GRAPH_PATH_OUTPUT_WIDTH,
            &device,
        )
        .unwrap();
        let checkpoint = cogfabric_jev_model::checkpoint_bytes(&model).unwrap();
        let mut manifest = ModularNoesisManifest::for_model(
            "native-graph-explorer-evaluation-test",
            NoesisMechanism::Explorer,
            &model,
            8,
            &checkpoint,
        );
        manifest.task_schema_id = Some(NOESIS_GRAPH_EXPLORER_SCHEMA_ID.into());
        let bundle =
            encode_artifact_bundle(&manifest.to_json_bytes().unwrap(), &checkpoint).unwrap();
        let evaluation = serde_json::to_vec(&json!({
            "evaluator_id":"noesis_graph_explorer.same_runner_alternative_path.v1",
            "evaluator_independent":false,
            "held_out_examples":8,
            "metric_name":"same_runner_test_success_rate",
            "metric_value":0.0,
            "trainer_sha256":runner_sha256,
            "optimizer_updates":8,
            "dataset_identity":{
                "role":"explorer","seed":8721,
                "dataset_sha256":job.spec.dataset_sha256,
                "train_split_sha256":job.spec.train_split_sha256,
                "validation_split_sha256":job.spec.validation_split_sha256,
                "test_split_sha256":job.spec.test_split_sha256
            }
        }))
        .unwrap();
        store
            .finish_executed_training_job(
                &job.id,
                running.revision,
                TrainingResult {
                    artifact_sha256: hash(&bundle),
                    artifact_bytes: bundle.len() as u64,
                    evaluation_sha256: hash(&evaluation),
                    evaluation_bytes: evaluation.len() as u64,
                    evaluator_id: "noesis_graph_explorer.same_runner_alternative_path.v1".into(),
                    held_out_examples: 8,
                    metric_name: "same_runner_test_success_rate".into(),
                    metric_value: 0.0,
                },
                &bundle,
                &evaluation,
                artifact_root,
            )
            .unwrap();
        store
            .register_native_candidate(&job.id, artifact_root)
            .unwrap()
    }

    fn completed_graph_verifier_candidate(
        store: &Store,
        runner_sha256: &str,
        artifact_root: &std::path::Path,
    ) -> NativeModelCandidate {
        let spec = TrainingJobSpec {
            format_version: 2,
            capability: "path.assess".into(),
            role: "verifier".into(),
            architecture_id: NOESIS_ROLE_ARCHITECTURE_ID.into(),
            architecture_revision: "2".into(),
            trainer_id: NOESIS_GRAPH_VERIFIER_TRAINER_ID.into(),
            trainer_revision: NOESIS_GRAPH_VERIFIER_TRAINER_REVISION.into(),
            trainer_config: Some(TrainingJobConfig::NoesisGraphPath {
                train_graphs: 8,
                validation_graphs: 4,
                test_graphs: 4,
                learning_rate_micros: 1_000,
                task_schema_id: NOESIS_GRAPH_VERIFIER_SCHEMA_ID.into(),
            }),
            dataset_sha256: hash(b"graph Verifier dataset"),
            train_split_sha256: hash(b"graph Verifier train"),
            validation_split_sha256: hash(b"graph Verifier validation"),
            test_split_sha256: hash(b"graph Verifier test"),
            source: "fixture".into(),
            license: "CC0".into(),
            seed: 8722,
            max_epochs: 1,
            max_updates: 8,
            max_trainable_parameters: NOESIS_GRAPH_VERIFIER_PARAMETER_COUNT,
            max_wall_seconds: 30,
            max_cuda_vram_bytes: 0,
        };
        let job = store.create_training_job(spec).unwrap();
        let running = store
            .start_training_job_with_runner(&job.id, job.revision, runner_sha256)
            .unwrap();
        let device = cogfabric_jev_model::cpu_device();
        let model = ModularNoesisModel::new(
            NoesisMechanism::Verifier,
            cogfabric_jev_model::graph_path_schema::GRAPH_PATH_OBSERVATION_WIDTH,
            cogfabric_jev_model::graph_path_schema::GRAPH_PATH_VERIFIER_CANDIDATE_WIDTH,
            cogfabric_jev_model::graph_path_schema::GRAPH_PATH_HIDDEN_WIDTH,
            cogfabric_jev_model::graph_path_schema::GRAPH_PATH_MESSAGE_WIDTH,
            cogfabric_jev_model::graph_path_schema::GRAPH_PATH_VERIFIER_CLASS_COUNT,
            &device,
        )
        .unwrap();
        let checkpoint = cogfabric_jev_model::checkpoint_bytes(&model).unwrap();
        let mut manifest = ModularNoesisManifest::for_model(
            "native-graph-verifier-evaluation-test",
            NoesisMechanism::Verifier,
            &model,
            8,
            &checkpoint,
        );
        manifest.task_schema_id = Some(NOESIS_GRAPH_VERIFIER_SCHEMA_ID.into());
        let bundle =
            encode_artifact_bundle(&manifest.to_json_bytes().unwrap(), &checkpoint).unwrap();
        let evaluation = serde_json::to_vec(&json!({
            "evaluator_id":"noesis_graph_verifier.same_runner_route_assessment.v1",
            "evaluator_independent":false,
            "held_out_examples":16,
            "metric_name":"same_runner_verifier_accuracy",
            "metric_value":0.25,
            "trainer_sha256":runner_sha256,
            "optimizer_updates":8,
            "dataset_identity":{
                "role":"verifier","seed":8722,
                "dataset_sha256":job.spec.dataset_sha256,
                "train_split_sha256":job.spec.train_split_sha256,
                "validation_split_sha256":job.spec.validation_split_sha256,
                "test_split_sha256":job.spec.test_split_sha256
            }
        }))
        .unwrap();
        store
            .finish_executed_training_job(
                &job.id,
                running.revision,
                TrainingResult {
                    artifact_sha256: hash(&bundle),
                    artifact_bytes: bundle.len() as u64,
                    evaluation_sha256: hash(&evaluation),
                    evaluation_bytes: evaluation.len() as u64,
                    evaluator_id: "noesis_graph_verifier.same_runner_route_assessment.v1".into(),
                    held_out_examples: 16,
                    metric_name: "same_runner_verifier_accuracy".into(),
                    metric_value: 0.25,
                },
                &bundle,
                &evaluation,
                artifact_root,
            )
            .unwrap();
        store
            .register_native_candidate(&job.id, artifact_root)
            .unwrap()
    }

    #[test]
    fn graph_explorer_and_critic_candidates_select_from_exact_gap_profiles() {
        let root =
            std::env::temp_dir().join(format!("graph-role-gap-selection-{}", uuid::Uuid::new_v4()));
        std::fs::DirBuilder::new()
            .mode(0o700)
            .create(&root)
            .unwrap();
        let artifact_root = root.join("artifacts");
        let runner_root = root.join("runners");
        std::fs::DirBuilder::new()
            .mode(0o700)
            .create(&artifact_root)
            .unwrap();
        std::fs::DirBuilder::new()
            .mode(0o700)
            .create(&runner_root)
            .unwrap();
        let store = Store::in_memory().unwrap();
        let explorer_runner = store
            .register_training_runner(
                NOESIS_GRAPH_EXPLORER_TRAINER_ID,
                NOESIS_GRAPH_EXPLORER_TRAINER_REVISION,
                b"\x7fELF-graph-explorer-gap-selection-fixture",
                &runner_root,
            )
            .unwrap();
        let critic_runner = store
            .register_training_runner(
                NOESIS_GRAPH_CRITIC_TRAINER_ID,
                NOESIS_GRAPH_CRITIC_TRAINER_REVISION,
                b"\x7fELF-graph-critic-gap-selection-fixture",
                &runner_root,
            )
            .unwrap();
        let explorer =
            completed_graph_explorer_candidate(&store, &explorer_runner.sha256, &artifact_root);
        let critic =
            completed_graph_critic_candidate(&store, &critic_runner.sha256, &artifact_root);

        for (candidate, capability) in [(&explorer, "path.explore"), (&critic, "path.critic")] {
            let objective = format!("Find a {capability} candidate");
            let task = store.create_task(&objective, "standard").unwrap();
            store
                .event(
                    &task,
                    "capability_gap",
                    "praxis",
                    json!({"missing":[capability]}),
                )
                .unwrap();
            let selected = crate::gaps::select_native_candidate_from_gap(
                &store,
                &task,
                capability,
                &candidate.id,
                0,
                true,
                &artifact_root,
            )
            .unwrap();
            assert_eq!(selected.selection.candidate_id, candidate.id);
            assert_eq!(selected.selection.capability, capability);
            assert!(!selected.verified);
            assert!(!selected.permissions_granted);
            assert!(selected.requires_operator_load);
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn graph_explorer_evaluation_is_role_bound_immutable_and_retryable() {
        let store = Store::in_memory().unwrap();
        let root = std::env::temp_dir().join(format!("graph-explorer-eval-{}", Uuid::new_v4()));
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
                NOESIS_GRAPH_EXPLORER_TRAINER_ID,
                NOESIS_GRAPH_EXPLORER_TRAINER_REVISION,
                b"\x7fELF-reviewed-graph-explorer-runner",
                &runner_root,
            )
            .unwrap();
        let candidate = completed_graph_explorer_candidate(&store, &runner.sha256, &artifact_root);
        let report_bytes = serde_json::to_vec(&json!({
            "format_version":1,
            "evaluator_id":"jev_lab.noesis_graph_explorer_evaluator",
            "evaluator_revision":"0.1.6",
            "evaluator_sha256":hash(b"explorer evaluator"),
            "evaluator_execution":"standalone Rust CLI binary",
            "artifact_sha256":candidate.artifact_sha256,
            "architecture_id":"jev.arche.modular_noesis/v2",
            "architecture_revision":"2",
            "artifact_format_version":2,
            "role":"explorer",
            "snapshot_sha256":hash(b"explorer snapshot"),
            "snapshot_split":"held_out_test",
            "snapshot_generator_id":"jev_lab.noesis_graph_explorer_snapshot",
            "snapshot_generator_revision":"1",
            "cases":2,
            "successes":1,
            "metric_name":"explorer_distinct_shortest_route_rate",
            "metric_value":0.5,
            "inference_steps":3,
            "independent_evaluation":false,
            "independence_limit":"This is not a neural safety evaluation.",
            "case_scores":[
                {"case_id":"case-1","found_distinct_shortest_route":true},
                {"case_id":"case-2","found_distinct_shortest_route":false}
            ]
        }))
        .unwrap();
        let receipt = NativeEvaluationExecutionReceipt {
            format_version: 1,
            supervisor_id: "cogfabric.native_candidate_cli.graph_explorer_evaluator.v1".into(),
            evaluator_sha256: hash(b"explorer evaluator"),
            artifact_sha256: candidate.artifact_sha256.clone(),
            snapshot_sha256: hash(b"explorer snapshot"),
            report_sha256: hash(&report_bytes),
            process_exit_codes: vec![0],
            timed_out: false,
            max_process_wall_millis: 30_000,
            max_cpu_seconds: 30,
            max_address_space_bytes: 1024 * 1024 * 1024,
            max_output_bytes_per_stream: 64 * 1024,
            max_snapshot_bytes: 64 * 1024,
            max_report_bytes: MAX_NATIVE_EVALUATION_REPORT_BYTES as u32,
            observed_wall_millis: 10,
            stdout_bytes: 100,
            stderr_bytes: 0,
        };
        let recorded = store
            .record_native_candidate_evaluation_with_receipt(&candidate.id, &report_bytes, &receipt)
            .unwrap();
        assert_eq!(
            recorded.evaluator_id,
            "jev_lab.noesis_graph_explorer_evaluator"
        );
        assert_eq!(
            recorded.metric_name,
            "explorer_distinct_shortest_route_rate"
        );
        assert_eq!(recorded.metric_value, 0.5);
        assert_eq!(recorded.execution_receipt, Some(receipt.clone()));
        assert_eq!(
            recorded.execution_receipt_sha256,
            Some(hash(&serde_json::to_vec(&receipt).unwrap()))
        );
        assert_eq!(
            store
                .native_candidate_evaluation_report(&recorded.id)
                .unwrap(),
            report_bytes
        );
        assert_eq!(
            store
                .record_native_candidate_evaluation_with_receipt(
                    &candidate.id,
                    &report_bytes,
                    &receipt,
                )
                .unwrap(),
            recorded
        );
        assert_eq!(
            store.native_candidate_evaluations(&candidate.id).unwrap(),
            vec![recorded.clone()]
        );
        let mut mismatched = serde_json::from_slice::<serde_json::Value>(&report_bytes).unwrap();
        mismatched["artifact_sha256"] = json!(hash(b"different artifact"));
        assert!(store
            .record_native_candidate_evaluation(
                &candidate.id,
                &serde_json::to_vec(&mismatched).unwrap()
            )
            .is_err());
        let db = store.lock().unwrap();
        assert!(db
            .execute(
                "UPDATE native_graph_explorer_candidate_evaluations SET successes=2 WHERE id=?1",
                [&recorded.id]
            )
            .is_err());
        drop(db);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn graph_verifier_evaluation_is_role_bound_receipt_pinned_and_retryable() {
        let store = Store::in_memory().unwrap();
        let root = std::env::temp_dir().join(format!("graph-verifier-eval-{}", Uuid::new_v4()));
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
                NOESIS_GRAPH_VERIFIER_TRAINER_ID,
                NOESIS_GRAPH_VERIFIER_TRAINER_REVISION,
                b"\x7fELF-reviewed-graph-verifier-runner",
                &runner_root,
            )
            .unwrap();
        let candidate = completed_graph_verifier_candidate(&store, &runner.sha256, &artifact_root);
        let evaluator_sha256 = hash(b"separate graph verifier evaluator");
        let snapshot_sha256 = hash(b"fresh graph verifier snapshot");
        let report_bytes = serde_json::to_vec(&json!({
            "format_version":1,
            "evaluator_id":"jev_lab.noesis_graph_verifier_evaluator",
            "evaluator_revision":"0.1.6",
            "evaluator_sha256":evaluator_sha256,
            "evaluator_execution":"standalone Rust CLI binary",
            "artifact_sha256":candidate.artifact_sha256,
            "architecture_id":"jev.arche.modular_noesis/v2",
            "architecture_revision":"2",
            "artifact_format_version":2,
            "role":"verifier",
            "snapshot_sha256":snapshot_sha256,
            "snapshot_split":"held_out_test",
            "snapshot_generator_id":"jev_lab.noesis_graph_verifier_snapshot",
            "snapshot_generator_revision":"1",
            "cases":3,
            "successes":2,
            "metric_name":"verifier_route_assessment_accuracy",
            "metric_value":2.0/3.0,
            "inference_steps":3,
            "independent_evaluation":false,
            "independence_limit":"Separate process, not a neural safety evaluation.",
            "case_scores":[
                {"case_id":"case-1","expected_class":"invalid","predicted_class":"invalid","correct":true},
                {"case_id":"case-2","expected_class":"valid_nonshortest","predicted_class":"valid_shortest","correct":false},
                {"case_id":"case-3","expected_class":"valid_shortest","predicted_class":"valid_shortest","correct":true}
            ]
        }))
        .unwrap();
        let receipt = NativeEvaluationExecutionReceipt {
            format_version: 1,
            supervisor_id: "cogfabric.native_candidate_cli.graph_verifier_evaluator.v1".into(),
            evaluator_sha256,
            artifact_sha256: candidate.artifact_sha256.clone(),
            snapshot_sha256,
            report_sha256: hash(&report_bytes),
            process_exit_codes: vec![0],
            timed_out: false,
            max_process_wall_millis: 30_000,
            max_cpu_seconds: 30,
            max_address_space_bytes: 1024 * 1024 * 1024,
            max_output_bytes_per_stream: 64 * 1024,
            max_snapshot_bytes: 16_000_000,
            max_report_bytes: MAX_NATIVE_EVALUATION_REPORT_BYTES as u32,
            observed_wall_millis: 10,
            stdout_bytes: 100,
            stderr_bytes: 0,
        };
        assert!(store
            .record_native_candidate_evaluation(&candidate.id, &report_bytes)
            .is_err());
        let recorded = store
            .record_native_candidate_evaluation_with_receipt(&candidate.id, &report_bytes, &receipt)
            .unwrap();
        assert_eq!(
            recorded.evaluator_id,
            "jev_lab.noesis_graph_verifier_evaluator"
        );
        assert_eq!(recorded.metric_name, "verifier_route_assessment_accuracy");
        assert_eq!(recorded.metric_value, 2.0 / 3.0);
        assert_eq!(recorded.execution_receipt, Some(receipt.clone()));
        assert_eq!(
            store
                .native_candidate_evaluation_report(&recorded.id)
                .unwrap(),
            report_bytes
        );
        assert_eq!(
            store
                .record_native_candidate_evaluation_with_receipt(
                    &candidate.id,
                    &report_bytes,
                    &receipt,
                )
                .unwrap(),
            recorded
        );
        let db = store.lock().unwrap();
        assert!(db
            .execute(
                "UPDATE native_graph_verifier_candidate_evaluations SET successes=3 WHERE id=?1",
                [&recorded.id]
            )
            .is_err());
        drop(db);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn graph_critic_candidate_registers_inactive_with_exact_schema_and_metric_pins() {
        let store = Store::in_memory().unwrap();
        let root = std::env::temp_dir().join(format!("graph-critic-candidate-{}", Uuid::new_v4()));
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
                NOESIS_GRAPH_CRITIC_TRAINER_ID,
                NOESIS_GRAPH_CRITIC_TRAINER_REVISION,
                b"\x7fELF-reviewed-graph-critic-runner",
                &runner_root,
            )
            .unwrap();
        let spec = TrainingJobSpec {
            format_version: 2,
            capability: "path.critic".into(),
            role: "critic".into(),
            architecture_id: NOESIS_ROLE_ARCHITECTURE_ID.into(),
            architecture_revision: "2".into(),
            trainer_id: NOESIS_GRAPH_CRITIC_TRAINER_ID.into(),
            trainer_revision: NOESIS_GRAPH_CRITIC_TRAINER_REVISION.into(),
            trainer_config: Some(TrainingJobConfig::NoesisGraphCritic {
                train_graphs: 8,
                validation_graphs: 4,
                test_graphs: 4,
                learning_rate_micros: 1_000,
                task_schema_id: NOESIS_GRAPH_CRITIC_SCHEMA_ID.into(),
            }),
            dataset_sha256: hash(b"graph-critic dataset"),
            train_split_sha256: hash(b"graph-critic train"),
            validation_split_sha256: hash(b"graph-critic validation"),
            test_split_sha256: hash(b"graph-critic test"),
            source: "fixture".into(),
            license: "CC0".into(),
            seed: 881,
            max_epochs: 1,
            max_updates: 32,
            max_trainable_parameters: NOESIS_GRAPH_CRITIC_PARAMETER_COUNT,
            max_wall_seconds: 30,
            max_cuda_vram_bytes: 0,
        };
        let job = store.create_training_job(spec).unwrap();
        let running = store
            .start_training_job_with_runner(&job.id, job.revision, &runner.sha256)
            .unwrap();

        let device = cogfabric_jev_model::cpu_device();
        let model = ModularNoesisModel::new(
            NoesisMechanism::Critic,
            cogfabric_jev_model::graph_path_schema::GRAPH_PATH_OBSERVATION_WIDTH,
            cogfabric_jev_model::graph_path_schema::GRAPH_PATH_CRITIC_CANDIDATE_WIDTH,
            cogfabric_jev_model::graph_path_schema::GRAPH_PATH_HIDDEN_WIDTH,
            cogfabric_jev_model::graph_path_schema::GRAPH_PATH_MESSAGE_WIDTH,
            cogfabric_jev_model::graph_path_schema::GRAPH_PATH_OUTPUT_WIDTH,
            &device,
        )
        .unwrap();
        assert_eq!(
            model.parameter_count(),
            NOESIS_GRAPH_CRITIC_PARAMETER_COUNT as usize
        );
        let checkpoint = cogfabric_jev_model::checkpoint_bytes(&model).unwrap();
        let mut manifest = ModularNoesisManifest::for_model(
            "graph-path-critic-candidate",
            NoesisMechanism::Critic,
            &model,
            32,
            &checkpoint,
        );
        manifest.task_schema_id = Some(NOESIS_GRAPH_CRITIC_SCHEMA_ID.into());
        let manifest_bytes = manifest.to_json_bytes().unwrap();
        let bundle = encode_artifact_bundle(&manifest_bytes, &checkpoint).unwrap();
        let evaluation = serde_json::to_vec(&json!({
            "evaluator_id":"noesis_graph_critic.same_runner_critic.v1",
            "evaluator_independent":false,
            "held_out_examples":16,
            "metric_name":"same_runner_accuracy",
            "metric_value":0.5,
            "trainer_sha256":runner.sha256,
            "optimizer_updates":32,
            "dataset_identity":{
                "role":"critic","seed":881,"dataset_sha256":job.spec.dataset_sha256,
                "train_split_sha256":job.spec.train_split_sha256,
                "validation_split_sha256":job.spec.validation_split_sha256,
                "test_split_sha256":job.spec.test_split_sha256
            }
        }))
        .unwrap();
        store
            .finish_executed_training_job(
                &job.id,
                running.revision,
                TrainingResult {
                    artifact_sha256: hash(&bundle),
                    artifact_bytes: bundle.len() as u64,
                    evaluation_sha256: hash(&evaluation),
                    evaluation_bytes: evaluation.len() as u64,
                    evaluator_id: "noesis_graph_critic.same_runner_critic.v1".into(),
                    held_out_examples: 16,
                    metric_name: "same_runner_accuracy".into(),
                    metric_value: 0.5,
                },
                &bundle,
                &evaluation,
                &artifact_root,
            )
            .unwrap();

        let candidate = store
            .register_native_candidate(&job.id, &artifact_root)
            .unwrap();
        assert_eq!(candidate.capability, "path.critic");
        assert_eq!(candidate.role, "critic");
        assert_eq!(candidate.state, "inactive");
        let (_, registered_bundle) = store
            .native_candidate_bundle(&candidate.id, &artifact_root)
            .unwrap();
        let (registered_manifest, _) =
            cogfabric_jev_model::modular_noesis::decode_artifact_bundle(&registered_bundle)
                .unwrap();
        let registered_manifest: ModularNoesisManifest =
            serde_json::from_slice(&registered_manifest).unwrap();
        assert_eq!(
            registered_manifest.task_schema_id.as_deref(),
            Some(NOESIS_GRAPH_CRITIC_SCHEMA_ID)
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    #[tokio::test]
    async fn maze_candidate_selected_from_recorded_gap_routes_a_later_task() {
        let store = std::sync::Arc::new(Store::in_memory().unwrap());
        let root = std::env::temp_dir().join(format!("gap-maze-candidate-{}", Uuid::new_v4()));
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
                NOESIS_ROLE_TRAINER_REVISION,
                b"\x7fELF-reviewed-maze-gap-runner",
                &runner_root,
            )
            .unwrap();
        let job_spec = TrainingJobSpec {
            format_version: 2,
            capability: "maze.solve".into(),
            role: "solver".into(),
            architecture_id: NOESIS_ROLE_ARCHITECTURE_ID.into(),
            architecture_revision: "2".into(),
            trainer_id: NOESIS_ROLE_TRAINER_ID.into(),
            trainer_revision: NOESIS_ROLE_TRAINER_REVISION.into(),
            trainer_config: Some(TrainingJobConfig::NoesisRoles {
                train_instances: 8,
                validation_instances: 4,
                test_instances: 4,
                learning_rate_micros: 1_000,
            }),
            dataset_sha256: hash(b"maze gap dataset"),
            train_split_sha256: hash(b"maze gap train"),
            validation_split_sha256: hash(b"maze gap validation"),
            test_split_sha256: hash(b"maze gap test"),
            source: "fixture".into(),
            license: "CC0".into(),
            seed: 881,
            max_epochs: 1,
            max_updates: 8,
            max_trainable_parameters: NOESIS_ROLE_PARAMETER_COUNT,
            max_wall_seconds: 30,
            max_cuda_vram_bytes: 0,
        };
        let job = store.create_training_job(job_spec).unwrap();
        let running = store
            .start_training_job_with_runner(&job.id, job.revision, &runner.sha256)
            .unwrap();

        let device = cogfabric_jev_model::cpu_device();
        let model = ModularNoesisModel::new(
            NoesisMechanism::Solver,
            crate::verification::maze4x4::OBSERVATION_WIDTH,
            crate::verification::maze4x4::CANDIDATE_WIDTH,
            24,
            12,
            crate::verification::maze4x4::OUTPUT_WIDTH,
            &device,
        )
        .unwrap();
        let checkpoint = cogfabric_jev_model::checkpoint_bytes(&model).unwrap();
        let mut manifest = ModularNoesisManifest::for_model(
            "gap-maze-solver",
            NoesisMechanism::Solver,
            &model,
            8,
            &checkpoint,
        );
        manifest.task_schema_id = Some(
            cogfabric_jev_model::modular_noesis::MODULAR_NOESIS_MAZE4X4_SOLVER_SCHEMA_ID.into(),
        );
        let bundle =
            encode_artifact_bundle(&manifest.to_json_bytes().unwrap(), &checkpoint).unwrap();
        let evaluation = serde_json::to_vec(&json!({
            "evaluator_id":"noesis_roles.same_runner_test_split.v1",
            "evaluator_independent":false,
            "held_out_examples":4,
            "metric_name":"solver_trajectory_success_rate",
            "metric_value":0.25,
            "trainer_sha256":runner.sha256,
            "optimizer_updates":8,
            "dataset_identity":{
                "role":"solver","seed":881,"dataset_sha256":job.spec.dataset_sha256,
                "train_split_sha256":job.spec.train_split_sha256,
                "validation_split_sha256":job.spec.validation_split_sha256,
                "test_split_sha256":job.spec.test_split_sha256
            }
        }))
        .unwrap();
        store
            .finish_executed_training_job(
                &job.id,
                running.revision,
                TrainingResult {
                    artifact_sha256: hash(&bundle),
                    artifact_bytes: bundle.len() as u64,
                    evaluation_sha256: hash(&evaluation),
                    evaluation_bytes: evaluation.len() as u64,
                    evaluator_id: "noesis_roles.same_runner_test_split.v1".into(),
                    held_out_examples: 4,
                    metric_name: "solver_trajectory_success_rate".into(),
                    metric_value: 0.25,
                },
                &bundle,
                &evaluation,
                &artifact_root,
            )
            .unwrap();
        let candidate = store
            .register_native_candidate(&job.id, &artifact_root)
            .unwrap();
        let gap_task = store
            .create_task("Find a maze Solver for a recorded gap", "standard")
            .unwrap();
        store
            .event(
                &gap_task,
                "capability_gap",
                "praxis",
                json!({"missing":["maze.solve"]}),
            )
            .unwrap();
        let selected = crate::gaps::select_native_candidate_from_gap(
            &store,
            &gap_task,
            "maze.solve",
            &candidate.id,
            0,
            true,
            &artifact_root,
        )
        .unwrap();
        assert_eq!(selected.selection.candidate_id, candidate.id);
        assert_eq!(
            selected.selection.artifact_sha256,
            candidate.artifact_sha256
        );
        assert!(!selected.verified);
        assert!(!selected.permissions_granted);
        assert!(selected.requires_operator_load);
        let gap_trace = store.task(&gap_task).unwrap();
        let selection_event = gap_trace["events"]
            .as_array()
            .unwrap()
            .iter()
            .find(|event| event["kind"] == "native_candidate_selected_from_gap")
            .unwrap();
        assert_eq!(
            selection_event["payload"]["gap_event_id"],
            selected.gap_event_id
        );
        assert_eq!(
            selection_event["payload"]["gap_checksum"],
            selected.gap_checksum
        );
        assert_eq!(selection_event["payload"]["candidate_id"], candidate.id);
        assert_eq!(selection_event["payload"]["permissions_granted"], false);
        assert_eq!(selection_event["payload"]["verified"], false);

        let (candidate, registered_bundle) = store
            .native_candidate_bundle(&candidate.id, &artifact_root)
            .unwrap();
        let engine = crate::engine::Engine::new(
            crate::config::Config {
                max_cycles: 3,
                ..crate::config::Config::default()
            },
            store.clone(),
        )
        .with_registered_modular_noesis_candidates(
            [(
                NoesisMechanism::Solver,
                (candidate.clone(), registered_bundle),
            )]
            .into(),
            true,
        )
        .unwrap();
        let outcome = engine
            .run(r#"maze4x4:{"walls":[],"start":0,"goal":1}"#, "standard")
            .await
            .unwrap();
        assert!(matches!(outcome.status.as_str(), "completed" | "rejected"));
        assert_eq!(outcome.calls, 1);
        let run_trace = store.task(&outcome.task_id).unwrap();
        let pin = run_trace["events"]
            .as_array()
            .unwrap()
            .iter()
            .find(|event| event["kind"] == "native_solver_task_pin")
            .unwrap();
        assert_eq!(pin["payload"]["native_candidate_id"], candidate.id);
        assert_eq!(pin["payload"]["artifact_sha256"], candidate.artifact_sha256);
        assert!(run_trace["events"].as_array().unwrap().iter().any(|event| {
            event["kind"] == "verification"
                && event["payload"]["checker"] == "maze4x4/v1"
                && event["payload"]["verified"].is_boolean()
        }));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[tokio::test]
    async fn graph_path_candidate_selection_reload_and_rollback_preserve_inflight_pins() {
        let store = std::sync::Arc::new(Store::in_memory().unwrap());
        let root = std::env::temp_dir().join(format!("graph-path-candidate-{}", Uuid::new_v4()));
        let runner_root = root.join("runners");
        let artifact_root = root.join("training-artifacts");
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
                NOESIS_GRAPH_PATH_TRAINER_ID,
                NOESIS_GRAPH_PATH_TRAINER_REVISION,
                b"\x7fELF-reviewed-graph-path-runner",
                &runner_root,
            )
            .unwrap();
        let job_spec = TrainingJobSpec {
            format_version: 2,
            capability: "path.solve".into(),
            role: "solver".into(),
            architecture_id: NOESIS_ROLE_ARCHITECTURE_ID.into(),
            architecture_revision: "2".into(),
            trainer_id: NOESIS_GRAPH_PATH_TRAINER_ID.into(),
            trainer_revision: NOESIS_GRAPH_PATH_TRAINER_REVISION.into(),
            trainer_config: Some(TrainingJobConfig::NoesisGraphPath {
                train_graphs: 8,
                validation_graphs: 4,
                test_graphs: 4,
                learning_rate_micros: 1_000,
                task_schema_id: NOESIS_GRAPH_PATH_SCHEMA_ID.into(),
            }),
            dataset_sha256: hash(b"graph-path dataset"),
            train_split_sha256: hash(b"graph-path train"),
            validation_split_sha256: hash(b"graph-path validation"),
            test_split_sha256: hash(b"graph-path test"),
            source: "fixture".into(),
            license: "CC0".into(),
            seed: 881,
            max_epochs: 1,
            max_updates: 8,
            max_trainable_parameters: NOESIS_GRAPH_PATH_PARAMETER_COUNT,
            max_wall_seconds: 30,
            max_cuda_vram_bytes: 0,
        };
        let job = store.create_training_job(job_spec).unwrap();
        let running = store
            .start_training_job_with_runner(&job.id, job.revision, &runner.sha256)
            .unwrap();

        let device = cogfabric_jev_model::cpu_device();
        let model = ModularNoesisModel::new(
            NoesisMechanism::Solver,
            cogfabric_jev_model::graph_path_schema::GRAPH_PATH_OBSERVATION_WIDTH,
            cogfabric_jev_model::graph_path_schema::GRAPH_PATH_CANDIDATE_WIDTH,
            cogfabric_jev_model::graph_path_schema::GRAPH_PATH_HIDDEN_WIDTH,
            cogfabric_jev_model::graph_path_schema::GRAPH_PATH_MESSAGE_WIDTH,
            cogfabric_jev_model::graph_path_schema::GRAPH_PATH_OUTPUT_WIDTH,
            &device,
        )
        .unwrap();
        let checkpoint = cogfabric_jev_model::checkpoint_bytes(&model).unwrap();
        let mut manifest = ModularNoesisManifest::for_model(
            "graph-path-solver-candidate",
            NoesisMechanism::Solver,
            &model,
            8,
            &checkpoint,
        );
        manifest.task_schema_id = Some(NOESIS_GRAPH_PATH_SCHEMA_ID.into());
        let bundle =
            encode_artifact_bundle(&manifest.to_json_bytes().unwrap(), &checkpoint).unwrap();
        let evaluation = serde_json::to_vec(&json!({
            "evaluator_id":"noesis_graph_path.same_runner_bfs.v1",
            "evaluator_independent":false,
            "held_out_examples":4,
            "metric_name":"same_runner_test_success_rate",
            "metric_value":0.25,
            "trainer_sha256":runner.sha256,
            "optimizer_updates":8,
            "dataset_identity":{
                "role":"solver","seed":881,"dataset_sha256":job.spec.dataset_sha256,
                "train_split_sha256":job.spec.train_split_sha256,
                "validation_split_sha256":job.spec.validation_split_sha256,
                "test_split_sha256":job.spec.test_split_sha256
            }
        }))
        .unwrap();
        store
            .finish_executed_training_job(
                &job.id,
                running.revision,
                TrainingResult {
                    artifact_sha256: hash(&bundle),
                    artifact_bytes: bundle.len() as u64,
                    evaluation_sha256: hash(&evaluation),
                    evaluation_bytes: evaluation.len() as u64,
                    evaluator_id: "noesis_graph_path.same_runner_bfs.v1".into(),
                    held_out_examples: 4,
                    metric_name: "same_runner_test_success_rate".into(),
                    metric_value: 0.25,
                },
                &bundle,
                &evaluation,
                &artifact_root,
            )
            .unwrap();

        let candidate = store
            .register_native_candidate(&job.id, &artifact_root)
            .unwrap();
        assert_eq!(candidate.capability, "path.solve");
        assert_eq!(candidate.role, "solver");
        assert_eq!(candidate.state, "inactive");
        let (_, registered_bundle) = store
            .native_candidate_bundle(&candidate.id, &artifact_root)
            .unwrap();
        let (manifest_bytes, _) =
            cogfabric_jev_model::modular_noesis::decode_artifact_bundle(&registered_bundle)
                .unwrap();
        let registered_manifest: ModularNoesisManifest =
            serde_json::from_slice(&manifest_bytes).unwrap();
        assert_eq!(
            registered_manifest.task_schema_id.as_deref(),
            Some(NOESIS_GRAPH_PATH_SCHEMA_ID)
        );
        let gap_task = store
            .create_task("Find a graph-path Solver for a recorded gap", "standard")
            .unwrap();
        store
            .event(
                &gap_task,
                "capability_gap",
                "praxis",
                json!({"missing":["path.solve"]}),
            )
            .unwrap();
        let selected = crate::gaps::select_native_candidate_from_gap(
            &store,
            &gap_task,
            "path.solve",
            &candidate.id,
            0,
            true,
            &artifact_root,
        )
        .unwrap();
        assert_eq!(selected.selection.candidate_id, candidate.id);
        assert_eq!(
            selected.selection.artifact_sha256,
            candidate.artifact_sha256
        );
        assert!(!selected.verified);
        assert!(!selected.permissions_granted);
        assert!(selected.requires_operator_load);
        let (selected_candidate, selected_bundle) = store
            .native_candidate_bundle(&selected.selection.candidate_id, &artifact_root)
            .unwrap();
        let mut replacement_spec = job.spec.clone();
        replacement_spec.seed = 882;
        let replacement = completed_graph_path_candidate(
            &store,
            replacement_spec,
            &runner.sha256,
            &artifact_root,
            "graph-path-solver-candidate-v2",
        );
        assert_eq!(replacement.version, 2);
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let gate = std::sync::Arc::new(crate::engine::NativeGraphInferenceTestGate {
            mechanism: cogfabric_jev_model::modular_noesis::NoesisMechanism::Solver,
            started: tokio::sync::Notify::new(),
            release: std::sync::Mutex::new(release_rx),
            used: std::sync::atomic::AtomicBool::new(false),
        });
        let engine = crate::engine::Engine::new(
            crate::config::Config {
                home: root.clone(),
                ..crate::config::Config::default()
            },
            store.clone(),
        )
        .with_registered_modular_noesis_candidates_with_selections(
            [(
                cogfabric_jev_model::modular_noesis::NoesisMechanism::Solver,
                (
                    selected_candidate,
                    selected_bundle,
                    Some(selected.selection.clone()),
                ),
            )]
            .into(),
            true,
        )
        .unwrap()
        .with_graph_inference_test_gate(gate.clone());
        let initial_residency = engine.native_model_residency_snapshot().unwrap();
        assert_eq!(initial_residency.registered_role_candidates, 2);
        assert_eq!(initial_residency.registered_noesis_pairs, 0);
        assert_eq!(initial_residency.registered_graph_pair_bindings, 0);
        assert_eq!(initial_residency.resident_roles.len(), 1);
        assert_eq!(
            initial_residency.resident_roles[0].native_candidate,
            Some((candidate.id.clone(), 1))
        );
        assert!(initial_residency.estimated_host_weight_bytes > 0);
        assert_eq!(initial_residency.estimated_device_weight_bytes, 0);
        assert!(!initial_residency.physical_residency_measured);
        let running_engine = engine.clone();
        let running = tokio::spawn(async move {
            running_engine
                .run_until(
                    r#"path:{"nodes":["a","b"],"edges":[["a","b"]],"start":"a","goal":"b"}"#,
                    "research",
                    std::future::pending::<()>(),
                )
                .await
                .unwrap()
        });
        tokio::time::timeout(std::time::Duration::from_secs(2), gate.started.notified())
            .await
            .expect("version-1 graph inference should be active before selection changes");

        let selected_v2 = store
            .select_native_candidate(
                &replacement.id,
                &replacement.capability,
                &replacement.role,
                replacement.version,
                &replacement.artifact_sha256,
                selected.selection.revision,
                true,
                &artifact_root,
            )
            .unwrap();
        let replacement_identity = engine
            .reload_current_native_noesis_candidate(
                "path.solve",
                NoesisMechanism::Solver,
                selected_v2.revision,
                &artifact_root,
                true,
            )
            .unwrap();
        assert_eq!(
            replacement_identity.native_candidate,
            Some((replacement.id.clone(), 2))
        );
        let replacement_residency = engine.native_model_residency_snapshot().unwrap();
        assert_eq!(replacement_residency.registered_role_candidates, 2);
        assert_eq!(replacement_residency.resident_roles.len(), 1);
        assert_eq!(
            replacement_residency.resident_roles[0].native_candidate,
            Some((replacement.id.clone(), 2))
        );
        release_tx.send(()).unwrap();
        let outcome = tokio::time::timeout(std::time::Duration::from_secs(2), running)
            .await
            .expect("in-flight version-1 task should finish after releasing its worker")
            .unwrap();
        assert_eq!(outcome.status, "completed");
        let trace_pin = |task_id: &str| {
            let trace = store.task(task_id).unwrap();
            trace["events"]
                .as_array()
                .unwrap()
                .iter()
                .find(|event| event["kind"] == "native_graph_path_task_pin")
                .unwrap()
                .clone()
        };
        let in_flight_pin = trace_pin(&outcome.task_id);
        assert_eq!(in_flight_pin["payload"]["candidate_id"], candidate.id);
        assert_eq!(in_flight_pin["payload"]["candidate_version"], 1);
        assert_eq!(
            in_flight_pin["payload"]["artifact_sha256"],
            candidate.artifact_sha256
        );
        assert_eq!(
            in_flight_pin["payload"]["selection_id"],
            selected.selection.id
        );

        let replacement_outcome = engine
            .run(
                r#"path:{"nodes":["a","b"],"edges":[["a","b"]],"start":"a","goal":"b"}"#,
                "research",
            )
            .await
            .unwrap();
        assert_eq!(replacement_outcome.status, "completed");
        let replacement_pin = trace_pin(&replacement_outcome.task_id);
        assert_eq!(replacement_pin["payload"]["candidate_id"], replacement.id);
        assert_eq!(replacement_pin["payload"]["candidate_version"], 2);
        assert_eq!(
            replacement_pin["payload"]["artifact_sha256"],
            replacement.artifact_sha256
        );
        assert_eq!(replacement_pin["payload"]["selection_id"], selected_v2.id);

        let unloaded = engine
            .unload_current_native_noesis_candidate(
                "path.solve",
                NoesisMechanism::Solver,
                selected_v2.revision,
                true,
            )
            .unwrap();
        assert_eq!(unloaded.native_candidate, Some((replacement.id.clone(), 2)));
        assert!(engine
            .native_model_residency_snapshot()
            .unwrap()
            .resident_roles
            .is_empty());
        let cold_loaded_outcome = engine
            .run(
                r#"path:{"nodes":["a","b"],"edges":[["a","b"]],"start":"a","goal":"b"}"#,
                "research",
            )
            .await
            .unwrap();
        assert_eq!(cold_loaded_outcome.status, "completed");
        assert_eq!(
            trace_pin(&cold_loaded_outcome.task_id)["payload"]["candidate_id"],
            replacement.id
        );

        let rollback = store
            .rollback_native_candidate_selection(
                "path.solve",
                "solver",
                &selected.selection.id,
                selected_v2.revision,
                true,
                &artifact_root,
            )
            .unwrap();
        let rollback_outcome = engine
            .run(
                r#"path:{"nodes":["a","b"],"edges":[["a","b"]],"start":"a","goal":"b"}"#,
                "research",
            )
            .await
            .unwrap();
        assert_eq!(rollback_outcome.status, "completed");
        let rollback_pin = trace_pin(&rollback_outcome.task_id);
        let rollback_residency = engine.native_model_residency_snapshot().unwrap();
        assert_eq!(rollback_residency.resident_roles.len(), 1);
        assert_eq!(
            rollback_residency.resident_roles[0].native_candidate,
            Some((candidate.id.clone(), 1))
        );
        assert_eq!(rollback_pin["payload"]["candidate_id"], candidate.id);
        assert_eq!(rollback_pin["payload"]["candidate_version"], 1);
        assert_eq!(
            rollback_pin["payload"]["artifact_sha256"],
            candidate.artifact_sha256
        );
        assert_eq!(rollback_pin["payload"]["selection_id"], rollback.id);
        assert_eq!(rollback_pin["payload"]["selection_action"], "rollback");
        std::fs::remove_dir_all(root).unwrap();
    }

    #[tokio::test]
    async fn graph_pair_sqlite_reload_during_inference_preserves_task_pins() {
        use cogfabric_jev_model::modular_noesis::NoesisMechanism;

        let store = std::sync::Arc::new(Store::in_memory().unwrap());
        let root = std::env::temp_dir().join(format!("graph-pair-reload-{}", Uuid::new_v4()));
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
        let solver_runner = store
            .register_training_runner(
                NOESIS_GRAPH_PATH_TRAINER_ID,
                NOESIS_GRAPH_PATH_TRAINER_REVISION,
                b"\x7fELF-reviewed-in-flight-solver-runner",
                &runner_root,
            )
            .unwrap();
        let critic_runner = store
            .register_training_runner(
                NOESIS_GRAPH_CRITIC_TRAINER_ID,
                NOESIS_GRAPH_CRITIC_TRAINER_REVISION,
                b"\x7fELF-reviewed-in-flight-critic-runner",
                &runner_root,
            )
            .unwrap();
        let solver_spec = |seed| TrainingJobSpec {
            format_version: 2,
            capability: "path.solve".into(),
            role: "solver".into(),
            architecture_id: NOESIS_ROLE_ARCHITECTURE_ID.into(),
            architecture_revision: "2".into(),
            trainer_id: NOESIS_GRAPH_PATH_TRAINER_ID.into(),
            trainer_revision: NOESIS_GRAPH_PATH_TRAINER_REVISION.into(),
            trainer_config: Some(TrainingJobConfig::NoesisGraphPath {
                train_graphs: 8,
                validation_graphs: 4,
                test_graphs: 4,
                learning_rate_micros: 1_000,
                task_schema_id: NOESIS_GRAPH_PATH_SCHEMA_ID.into(),
            }),
            dataset_sha256: hash(format!("pair reload dataset {seed}").as_bytes()),
            train_split_sha256: hash(format!("pair reload train {seed}").as_bytes()),
            validation_split_sha256: hash(format!("pair reload validation {seed}").as_bytes()),
            test_split_sha256: hash(format!("pair reload test {seed}").as_bytes()),
            source: "fixture".into(),
            license: "CC0".into(),
            seed,
            max_epochs: 1,
            max_updates: 8,
            max_trainable_parameters: NOESIS_GRAPH_PATH_PARAMETER_COUNT,
            max_wall_seconds: 30,
            max_cuda_vram_bytes: 0,
        };
        let solver_v1 = completed_graph_path_candidate(
            &store,
            solver_spec(913),
            &solver_runner.sha256,
            &artifact_root,
            "in-flight-pair-solver-v1",
        );
        let solver_v2 = completed_graph_path_candidate(
            &store,
            solver_spec(914),
            &solver_runner.sha256,
            &artifact_root,
            "in-flight-pair-solver-v2",
        );
        let critic =
            completed_graph_critic_candidate(&store, &critic_runner.sha256, &artifact_root);
        let binding_v1 = store
            .register_graph_noesis_pair_binding(&solver_v1.id, &critic.id, &artifact_root)
            .unwrap();
        let selected_v1 = store
            .select_graph_noesis_pair_binding(&binding_v1.id, 0, true, &artifact_root)
            .unwrap();
        let binding_v2 = store
            .register_graph_noesis_pair_binding(&solver_v2.id, &critic.id, &artifact_root)
            .unwrap();
        let initial_artifacts = store
            .graph_noesis_pair_binding_artifacts(&binding_v1.id, &artifact_root)
            .unwrap();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let gate = std::sync::Arc::new(crate::engine::NativeGraphInferenceTestGate {
            mechanism: NoesisMechanism::Solver,
            started: tokio::sync::Notify::new(),
            release: std::sync::Mutex::new(release_rx),
            used: std::sync::atomic::AtomicBool::new(false),
        });
        let engine = crate::engine::Engine::new(crate::config::Config::default(), store.clone())
            .with_registered_graph_noesis_pair_binding_and_selection(
                initial_artifacts,
                selected_v1.clone(),
                true,
            )
            .unwrap()
            .with_graph_inference_test_gate(gate.clone());
        let running_engine = engine.clone();
        let running = tokio::spawn(async move {
            running_engine
                .run_until(
                    r#"path:{"nodes":["a","b"],"edges":[["a","b"]],"start":"a","goal":"b"}"#,
                    "research",
                    std::future::pending::<()>(),
                )
                .await
                .unwrap()
        });
        tokio::time::timeout(std::time::Duration::from_secs(2), gate.started.notified())
            .await
            .expect("version-1 pair Solver inference should be active before SQLite reload");

        let selected_v2 = store
            .select_graph_noesis_pair_binding(
                &binding_v2.id,
                selected_v1.revision,
                true,
                &artifact_root,
            )
            .unwrap();
        let replacement = engine
            .reload_current_graph_noesis_pair_binding(selected_v2.revision, &artifact_root, true)
            .unwrap();
        assert_eq!(replacement.candidate_id, binding_v2.id);
        assert_eq!(
            replacement.solver_artifact_sha256,
            solver_v2.artifact_sha256
        );

        release_tx.send(()).unwrap();
        let outcome = tokio::time::timeout(std::time::Duration::from_secs(2), running)
            .await
            .expect("in-flight pair task should finish after releasing its worker")
            .unwrap();
        let task_pin = |task_id: &str| {
            let trace = store.task(task_id).unwrap();
            trace["events"]
                .as_array()
                .unwrap()
                .iter()
                .find(|event| event["kind"] == "native_graph_path_task_pin")
                .unwrap()
                .clone()
        };
        let old_pin = task_pin(&outcome.task_id);
        assert_eq!(old_pin["payload"]["pair_binding_id"], binding_v1.id);
        assert_eq!(old_pin["payload"]["candidate_id"], solver_v1.id);
        assert_eq!(old_pin["payload"]["critic_candidate_id"], critic.id);
        assert_eq!(old_pin["payload"]["selection_id"], selected_v1.id);
        assert_eq!(
            old_pin["payload"]["pair_contract_sha256"],
            binding_v1.pair_contract_sha256
        );

        let replacement_outcome = engine
            .run(
                r#"path:{"nodes":["a","b"],"edges":[["a","b"]],"start":"a","goal":"b"}"#,
                "research",
            )
            .await
            .unwrap();
        let replacement_pin = task_pin(&replacement_outcome.task_id);
        assert_eq!(replacement_pin["payload"]["pair_binding_id"], binding_v2.id);
        assert_eq!(replacement_pin["payload"]["candidate_id"], solver_v2.id);
        assert_eq!(replacement_pin["payload"]["critic_candidate_id"], critic.id);
        assert_eq!(replacement_pin["payload"]["selection_id"], selected_v2.id);

        let rollback = store
            .rollback_graph_noesis_pair_binding_selection(
                &selected_v1.id,
                selected_v2.revision,
                true,
                &artifact_root,
            )
            .unwrap();
        let restored = engine
            .reload_current_graph_noesis_pair_binding(rollback.revision, &artifact_root, true)
            .unwrap();
        assert_eq!(restored.candidate_id, binding_v1.id);
        let rollback_outcome = engine
            .run(
                r#"path:{"nodes":["a","b"],"edges":[["a","b"]],"start":"a","goal":"b"}"#,
                "research",
            )
            .await
            .unwrap();
        let rollback_pin = task_pin(&rollback_outcome.task_id);
        assert_eq!(rollback_pin["payload"]["pair_binding_id"], binding_v1.id);
        assert_eq!(rollback_pin["payload"]["candidate_id"], solver_v1.id);
        assert_eq!(rollback_pin["payload"]["selection_id"], rollback.id);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[tokio::test]
    async fn completed_critic_job_registers_inactive_and_executes_through_engine() {
        let store = std::sync::Arc::new(Store::in_memory().unwrap());
        let root = std::env::temp_dir().join(format!("native-critic-candidate-{}", Uuid::new_v4()));
        let runner_root = root.join("runners");
        let artifact_root = root.join("artifacts");
        std::fs::DirBuilder::new()
            .mode(0o700)
            .recursive(true)
            .create(&runner_root)
            .unwrap();
        let runner = store
            .register_training_runner(
                NOESIS_ROLE_TRAINER_ID,
                NOESIS_LEGACY_TRAINER_REVISION,
                b"\x7fELF-reviewed-test-runner",
                &runner_root,
            )
            .unwrap();
        let job_spec = TrainingJobSpec {
            format_version: 2,
            capability: "noesis.critic.navigation".into(),
            role: "critic".into(),
            architecture_id: NOESIS_ROLE_ARCHITECTURE_ID.into(),
            architecture_revision: "2".into(),
            trainer_id: NOESIS_ROLE_TRAINER_ID.into(),
            trainer_revision: NOESIS_LEGACY_TRAINER_REVISION.into(),
            trainer_config: Some(TrainingJobConfig::NoesisRoles {
                train_instances: 8,
                validation_instances: 4,
                test_instances: 4,
                learning_rate_micros: 1_000,
            }),
            dataset_sha256: hash(b"critic dataset"),
            train_split_sha256: hash(b"critic train"),
            validation_split_sha256: hash(b"critic validation"),
            test_split_sha256: hash(b"critic test"),
            source: "fixture".into(),
            license: "CC0".into(),
            seed: 7,
            max_epochs: 1,
            max_updates: 16,
            max_trainable_parameters: NOESIS_ROLE_PARAMETER_COUNT,
            max_wall_seconds: 30,
            max_cuda_vram_bytes: 0,
        };
        let job = store.create_training_job(job_spec).unwrap();
        let running = store
            .start_training_job_with_runner(&job.id, job.revision, &runner.sha256)
            .unwrap();

        let device = cogfabric_jev_model::cpu_device();
        let model =
            ModularNoesisModel::new(NoesisMechanism::Critic, 3, 2, 16, 4, 3, &device).unwrap();
        let checkpoint = cogfabric_jev_model::checkpoint_bytes(&model).unwrap();
        let manifest = ModularNoesisManifest::for_model(
            "native-critic-candidate-test",
            NoesisMechanism::Critic,
            &model,
            8,
            &checkpoint,
        );
        let bundle =
            encode_artifact_bundle(&manifest.to_json_bytes().unwrap(), &checkpoint).unwrap();
        let evaluation = serde_json::to_vec(&json!({
            "evaluator_id":"noesis_roles.same_runner_test_split.v1",
            "evaluator_independent":false,
            "held_out_examples":4,
            "metric_name":"test_candidate_success_rate",
            "metric_value":0.25,
            "trainer_sha256":runner.sha256,
            "optimizer_updates":16,
            "dataset_identity":{
                "role":"critic","seed":7,"dataset_sha256":job.spec.dataset_sha256,
                "train_split_sha256":job.spec.train_split_sha256,
                "validation_split_sha256":job.spec.validation_split_sha256,
                "test_split_sha256":job.spec.test_split_sha256
            }
        }))
        .unwrap();
        let result = TrainingResult {
            artifact_sha256: hash(&bundle),
            artifact_bytes: bundle.len() as u64,
            evaluation_sha256: hash(&evaluation),
            evaluation_bytes: evaluation.len() as u64,
            evaluator_id: "noesis_roles.same_runner_test_split.v1".into(),
            held_out_examples: 4,
            metric_name: "test_candidate_success_rate".into(),
            metric_value: 0.25,
        };
        store
            .finish_executed_training_job(
                &job.id,
                running.revision,
                result,
                &bundle,
                &evaluation,
                &artifact_root,
            )
            .unwrap();

        let candidate = store
            .register_native_candidate(&job.id, &artifact_root)
            .unwrap();
        assert_eq!(candidate.state, "inactive");
        assert_eq!(candidate.role, "critic");
        let first_selection = store
            .select_native_candidate(
                &candidate.id,
                &candidate.capability,
                &candidate.role,
                candidate.version,
                &candidate.artifact_sha256,
                0,
                true,
                &artifact_root,
            )
            .unwrap();
        let (candidate, registered_bundle) = store
            .native_candidate_bundle(&candidate.id, &artifact_root)
            .unwrap();
        let (manifest_bytes, checkpoint_bytes) =
            cogfabric_jev_model::modular_noesis::decode_artifact_bundle(&registered_bundle)
                .unwrap();
        let loaded = cogfabric_jev_model::modular_noesis::LoadedModularNoesis::load_bytes_flex(
            &manifest_bytes,
            &checkpoint_bytes,
        )
        .unwrap();
        let state = loaded
            .initialize_state(vec!["entity-a".into(), "entity-b".into()])
            .unwrap();
        let session_model_id = state.model_id.clone();
        let engine = crate::engine::Engine::new(crate::config::Config::default(), store.clone())
            .with_registered_modular_noesis_candidates(
                [(
                    NoesisMechanism::Critic,
                    (candidate.clone(), registered_bundle),
                )]
                .into_iter()
                .collect(),
                true,
            )
            .unwrap();
        let session = store
            .create_noesis_session(
                NoesisMechanism::Critic,
                &session_model_id,
                &candidate.artifact_sha256,
                Some((candidate.id.clone(), candidate.version)),
                state,
            )
            .unwrap();

        let replacement_spec = TrainingJobSpec {
            seed: 8,
            dataset_sha256: hash(b"critic dataset replacement"),
            train_split_sha256: hash(b"critic train replacement"),
            validation_split_sha256: hash(b"critic validation replacement"),
            test_split_sha256: hash(b"critic test replacement"),
            ..job.spec.clone()
        };
        let replacement_job = store.create_training_job(replacement_spec).unwrap();
        let replacement_running = store
            .start_training_job_with_runner(
                &replacement_job.id,
                replacement_job.revision,
                &runner.sha256,
            )
            .unwrap();
        let replacement_model =
            ModularNoesisModel::new(NoesisMechanism::Critic, 3, 2, 16, 4, 3, &device).unwrap();
        let replacement_checkpoint =
            cogfabric_jev_model::checkpoint_bytes(&replacement_model).unwrap();
        let replacement_manifest = ModularNoesisManifest::for_model(
            "native-critic-candidate-replacement",
            NoesisMechanism::Critic,
            &replacement_model,
            8,
            &replacement_checkpoint,
        );
        let replacement_bundle = encode_artifact_bundle(
            &replacement_manifest.to_json_bytes().unwrap(),
            &replacement_checkpoint,
        )
        .unwrap();
        let replacement_evaluation = serde_json::to_vec(&json!({
            "evaluator_id":"noesis_roles.same_runner_test_split.v1",
            "evaluator_independent":false,
            "held_out_examples":4,
            "metric_name":"test_candidate_success_rate",
            "metric_value":0.25,
            "trainer_sha256":runner.sha256,
            "optimizer_updates":16,
            "dataset_identity":{
                "role":"critic","seed":8,"dataset_sha256":replacement_job.spec.dataset_sha256,
                "train_split_sha256":replacement_job.spec.train_split_sha256,
                "validation_split_sha256":replacement_job.spec.validation_split_sha256,
                "test_split_sha256":replacement_job.spec.test_split_sha256
            }
        }))
        .unwrap();
        store
            .finish_executed_training_job(
                &replacement_job.id,
                replacement_running.revision,
                TrainingResult {
                    artifact_sha256: hash(&replacement_bundle),
                    artifact_bytes: replacement_bundle.len() as u64,
                    evaluation_sha256: hash(&replacement_evaluation),
                    evaluation_bytes: replacement_evaluation.len() as u64,
                    evaluator_id: "noesis_roles.same_runner_test_split.v1".into(),
                    held_out_examples: 4,
                    metric_name: "test_candidate_success_rate".into(),
                    metric_value: 0.25,
                },
                &replacement_bundle,
                &replacement_evaluation,
                &artifact_root,
            )
            .unwrap();
        let replacement = store
            .register_native_candidate(&replacement_job.id, &artifact_root)
            .unwrap();
        assert_eq!(replacement.version, 2);
        store
            .select_native_candidate(
                &replacement.id,
                &replacement.capability,
                &replacement.role,
                replacement.version,
                &replacement.artifact_sha256,
                first_selection.revision,
                true,
                &artifact_root,
            )
            .unwrap();
        assert!(
            engine
                .reload_current_native_noesis_candidate(
                    &replacement.capability,
                    NoesisMechanism::Critic,
                    first_selection.revision + 1,
                    &artifact_root,
                    true,
                )
                .is_err(),
            "active durable sessions must block role replacement"
        );
        assert!(
            engine
                .unload_current_native_noesis_candidate(
                    &candidate.capability,
                    NoesisMechanism::Critic,
                    first_selection.revision,
                    true,
                )
                .is_err(),
            "active durable sessions must block role unload"
        );
        store.close_noesis_session(&session.id).unwrap();
        let replacement_identity = engine
            .reload_current_native_noesis_candidate(
                &replacement.capability,
                NoesisMechanism::Critic,
                first_selection.revision + 1,
                &artifact_root,
                true,
            )
            .unwrap();
        assert_eq!(
            replacement_identity.native_candidate,
            Some((replacement.id.clone(), 2))
        );
        let selection_revision = first_selection.revision + 1;
        let unloaded = engine
            .unload_current_native_noesis_candidate(
                &replacement.capability,
                NoesisMechanism::Critic,
                selection_revision,
                true,
            )
            .unwrap();
        assert_eq!(
            unloaded.native_candidate,
            replacement_identity.native_candidate
        );
        assert!(engine
            .initialize_modular_noesis_state(
                NoesisMechanism::Critic,
                vec!["entity-a".into(), "entity-b".into()],
            )
            .is_err());
        assert!(engine
            .unload_current_native_noesis_candidate(
                &replacement.capability,
                NoesisMechanism::Critic,
                selection_revision - 1,
                true,
            )
            .is_err());
        let reloaded = engine
            .reload_current_native_noesis_candidate(
                &replacement.capability,
                NoesisMechanism::Critic,
                selection_revision,
                &artifact_root,
                true,
            )
            .unwrap();
        assert_eq!(
            reloaded.native_candidate,
            replacement_identity.native_candidate
        );
        let state = engine
            .initialize_modular_noesis_state(
                NoesisMechanism::Critic,
                vec!["entity-a".into(), "entity-b".into()],
            )
            .unwrap();
        let loaded = engine
            .infer_modular_noesis(
                NoesisMechanism::Critic,
                cogfabric_jev_model::modular_noesis::ModularNoesisInput::new(
                    vec![0.1, 0.2, 0.3, -0.1, -0.2, -0.3],
                    vec![0.4, 0.5, 0.6, 0.7],
                )
                .with_candidate(
                    cogfabric_jev_model::modular_noesis::TypedHypothesis {
                        id: "critic-candidate".into(),
                        values: vec![
                            cogfabric_jev_model::modular_noesis::StructuredValue::IntegerVector(
                                vec![1, 0],
                            ),
                        ],
                        confidence: 0.5,
                        origin: NoesisMechanism::Solver,
                    },
                ),
                vec![1, 1, 1, 1],
                vec![0.0; 4],
                state,
                1,
                0.99,
                std::future::pending::<()>(),
            )
            .await
            .unwrap();
        assert_eq!(loaded.mechanism, NoesisMechanism::Critic);
        assert_eq!(loaded.status, "unverified");
        assert_eq!(loaded.model_id, "native-critic-candidate-replacement");
        std::fs::remove_dir_all(root).unwrap();
    }

    #[tokio::test]
    async fn completed_praxis_job_registers_pins_and_executes_through_engine() {
        let store = Store::in_memory().unwrap();
        let root = std::env::temp_dir().join(format!("native-praxis-candidate-{}", Uuid::new_v4()));
        let runner_root = root.join("runners");
        let artifact_root = root.join("artifacts");
        std::fs::DirBuilder::new()
            .mode(0o700)
            .recursive(true)
            .create(&runner_root)
            .unwrap();
        let runner = store
            .register_training_runner(
                PRAXIS_ORCHESTRATION_TRAINER_ID,
                PRAXIS_ORCHESTRATION_TRAINER_REVISION,
                b"\x7fELF-reviewed-praxis-test-runner",
                &runner_root,
            )
            .unwrap();
        let gap_task = store
            .create_task("Find a Praxis orchestration expert", "standard")
            .unwrap();
        store
            .event(
                &gap_task,
                "capability_gap",
                "praxis",
                json!({
                    "missing":["praxis.orchestration"],
                    "task_schema_id":cogfabric_jev_model::praxis_schema::OBSERVATION_SCHEMA_ID
                }),
            )
            .unwrap();
        let job_spec = TrainingJobSpec {
            format_version: 2,
            capability: "praxis.orchestration".into(),
            role: "praxis".into(),
            architecture_id: PRAXIS_ORCHESTRATION_ARCHITECTURE_ID.into(),
            architecture_revision: "2".into(),
            trainer_id: PRAXIS_ORCHESTRATION_TRAINER_ID.into(),
            trainer_revision: PRAXIS_ORCHESTRATION_TRAINER_REVISION.into(),
            trainer_config: Some(TrainingJobConfig::PraxisOrchestration {
                train_episodes: 16,
                validation_episodes: 8,
                test_episodes: 8,
                learning_rate_micros: 1_000,
            }),
            dataset_sha256: hash(b"praxis dataset"),
            train_split_sha256: hash(b"praxis train"),
            validation_split_sha256: hash(b"praxis validation"),
            test_split_sha256: hash(b"praxis test"),
            source: "fixture".into(),
            license: "CC0".into(),
            seed: 7,
            max_epochs: 1,
            max_updates: 16,
            max_trainable_parameters: PRAXIS_ORCHESTRATION_PARAMETER_COUNT,
            max_wall_seconds: 30,
            max_cuda_vram_bytes: 0,
        };
        let requirement = store
            .create_expert_requirement_from_gap(&gap_task, job_spec.clone())
            .unwrap();
        let job = store
            .create_training_job_from_expert_requirement(&requirement.id)
            .unwrap();
        let running = store
            .start_training_job_with_runner(&job.id, job.revision, &runner.sha256)
            .unwrap();

        let device = cogfabric_jev_model::cpu_device();
        let model = cogfabric_jev_model::PraxisModel::new(33, 64, 12, 12, &device).unwrap();
        let checkpoint = cogfabric_jev_model::checkpoint_bytes(&model).unwrap();
        let manifest = cogfabric_jev_model::ArtifactManifest::for_praxis_orchestration(
            "praxis.orchestration.test",
            &model,
            16,
            &checkpoint,
        )
        .unwrap();
        let bundle = cogfabric_jev_model::encode_jev_artifact_bundle(
            &manifest.to_json_bytes().unwrap(),
            &checkpoint,
        )
        .unwrap();
        let evaluation = serde_json::to_vec(&json!({
            "evaluator_id":"praxis_orchestration.same_runner_test_split.v1",
            "evaluator_independent":false,
            "held_out_examples":8,
            "metric_name":"test_greedy_success",
            "metric_value":0.0,
            "trainer_sha256":runner.sha256,
            "optimizer_updates":16,
            "dataset_identity":{
                "role":"praxis","seed":7,"dataset_sha256":job.spec.dataset_sha256,
                "train_split_sha256":job.spec.train_split_sha256,
                "validation_split_sha256":job.spec.validation_split_sha256,
                "test_split_sha256":job.spec.test_split_sha256
            }
        }))
        .unwrap();
        let result = TrainingResult {
            artifact_sha256: hash(&bundle),
            artifact_bytes: bundle.len() as u64,
            evaluation_sha256: hash(&evaluation),
            evaluation_bytes: evaluation.len() as u64,
            evaluator_id: "praxis_orchestration.same_runner_test_split.v1".into(),
            held_out_examples: 8,
            metric_name: "test_greedy_success".into(),
            metric_value: 0.0,
        };
        store
            .finish_executed_training_job(
                &job.id,
                running.revision,
                result,
                &bundle,
                &evaluation,
                &artifact_root,
            )
            .unwrap();

        let candidate = store
            .register_native_candidate(&job.id, &artifact_root)
            .unwrap();
        assert_eq!(candidate.state, "inactive");
        assert_eq!(candidate.role, "praxis");
        let (_, registered_bundle) = store
            .native_candidate_bundle(&candidate.id, &artifact_root)
            .unwrap();
        let (manifest_bytes, checkpoint_bytes) =
            cogfabric_jev_model::decode_jev_artifact_bundle(&registered_bundle).unwrap();
        let loaded = cogfabric_jev_model::LoadedJevArtifact::load_bytes(
            &manifest_bytes,
            &checkpoint_bytes,
            cogfabric_jev_model::CognitiveRole::Praxis,
            cogfabric_jev_model::cpu_device(),
        )
        .unwrap();
        assert_eq!(
            loaded.manifest.parameter_count,
            PRAXIS_ORCHESTRATION_PARAMETER_COUNT as usize
        );
        let gap_selection = crate::gaps::select_native_candidate_from_gap(
            &store,
            &gap_task,
            "praxis.orchestration",
            &candidate.id,
            0,
            true,
            &artifact_root,
        )
        .unwrap();
        assert_eq!(gap_selection.selection.candidate_id, candidate.id);
        assert_eq!(gap_selection.gap_event_id, requirement.gap_event_id);
        assert!(!gap_selection.verified);
        assert!(!gap_selection.permissions_granted);
        assert!(gap_selection.requires_operator_load);
        let selection = gap_selection.selection;
        assert_eq!(selection.candidate_id, candidate.id);
        assert_eq!(selection.candidate_version, candidate.version);
        assert_eq!(selection.role, "praxis");
        let next_selection = store
            .select_native_candidate(
                &candidate.id,
                &candidate.capability,
                &candidate.role,
                candidate.version,
                &candidate.artifact_sha256,
                1,
                true,
                &artifact_root,
            )
            .unwrap();
        let rollback = store
            .rollback_native_candidate_selection(
                &candidate.capability,
                &candidate.role,
                &selection.id,
                next_selection.revision,
                true,
                &artifact_root,
            )
            .unwrap();
        assert_eq!(rollback.action, "rollback");
        assert_eq!(
            rollback.rollback_target_selection_id.as_deref(),
            Some(selection.id.as_str())
        );
        assert_eq!(
            store
                .native_candidate_selection_current(&candidate.capability, &candidate.role)
                .unwrap()
                .unwrap()
                .id,
            rollback.id
        );
        let store = std::sync::Arc::new(store);
        let device = cogfabric_jev_model::cpu_device();
        let noesis = cogfabric_jev_model::NoesisModel::new(33, 64, 12, &device).unwrap();
        let noesis_checkpoint = cogfabric_jev_model::checkpoint_bytes(&noesis).unwrap();
        let noesis_manifest = cogfabric_jev_model::ArtifactManifest::for_noesis(
            "praxis-session-pin-noesis",
            &noesis,
            1,
            &noesis_checkpoint,
        );
        let noesis_manifest_path = artifact_root.join("praxis-session-pin-noesis.json");
        std::fs::write(
            &noesis_manifest_path,
            noesis_manifest.to_json_bytes().unwrap(),
        )
        .unwrap();
        std::fs::write(
            noesis_manifest_path.with_extension("bpk"),
            noesis_checkpoint,
        )
        .unwrap();
        let engine = crate::engine::Engine::new(crate::config::Config::default(), store.clone())
            .with_experimental_jev_artifacts(
                [(crate::jev::Role::Noesis, noesis_manifest_path)].into(),
                true,
            )
            .unwrap()
            .with_registered_praxis_candidate(candidate.clone(), registered_bundle, true)
            .unwrap();
        let identity = engine
            .experimental_jev_identity(crate::jev::Role::Praxis)
            .unwrap();
        let registered_candidate_count = engine
            .native_model_residency_snapshot()
            .unwrap()
            .registered_role_candidates;
        assert!(registered_candidate_count > 0);
        let session = store
            .create_praxis_session(
                &identity.model_id,
                &identity.artifact_sha256,
                identity.native_candidate.clone(),
                identity.hidden_width,
            )
            .unwrap();
        let replacement_selection = store
            .select_native_candidate(
                &candidate.id,
                &candidate.capability,
                &candidate.role,
                candidate.version,
                &candidate.artifact_sha256,
                rollback.revision,
                true,
                &artifact_root,
            )
            .unwrap();
        assert!(
            engine
                .reload_current_native_praxis_candidate(
                    &candidate.capability,
                    replacement_selection.revision,
                    &artifact_root,
                    true,
                )
                .is_err(),
            "active durable Praxis sessions must block role replacement"
        );
        store.close_praxis_session(&session.id).unwrap();
        let pair_session = engine
            .create_experimental_jev_pair_session(vec!["source".into(), "goal".into()])
            .unwrap();
        assert!(
            engine
                .reload_current_native_praxis_candidate(
                    &candidate.capability,
                    replacement_selection.revision,
                    &artifact_root,
                    true,
                )
                .is_err(),
            "an active paired session must retain its pinned Praxis artifact"
        );
        assert!(
            engine
                .unload_current_native_praxis_candidate(
                    &candidate.capability,
                    replacement_selection.revision,
                    true,
                )
                .is_err(),
            "an active paired session must block Praxis unload"
        );
        store
            .lock()
            .unwrap()
            .execute(
                "UPDATE jev_pair_sessions SET status='interrupted' WHERE id=?1",
                [&pair_session.id],
            )
            .unwrap();
        assert!(
            engine
                .reload_current_native_praxis_candidate(
                    &candidate.capability,
                    replacement_selection.revision,
                    &artifact_root,
                    true,
                )
                .is_err(),
            "an interrupted paired session must retain its pinned Praxis artifact"
        );
        assert!(
            engine
                .unload_current_native_praxis_candidate(
                    &candidate.capability,
                    replacement_selection.revision,
                    true,
                )
                .is_err(),
            "an interrupted paired session must block Praxis unload"
        );
        store
            .recover_jev_pair_session(&pair_session.id, pair_session.revision, true)
            .unwrap();
        store.close_jev_pair_session(&pair_session.id).unwrap();
        let replacement_identity = engine
            .reload_current_native_praxis_candidate(
                &candidate.capability,
                replacement_selection.revision,
                &artifact_root,
                true,
            )
            .unwrap();
        assert_eq!(
            replacement_identity.native_candidate,
            Some((candidate.id.clone(), candidate.version))
        );
        let mut stale_identity = replacement_identity.clone();
        stale_identity.artifact_sha256 = "0".repeat(64);
        assert!(
            engine
                .infer_experimental_jev_vector_for_identity(
                    crate::jev::Role::Praxis,
                    &stale_identity,
                    vec![0.2; 33],
                    vec![0.0; stale_identity.hidden_width],
                )
                .await
                .is_err(),
            "a recurrent state identity must be checked atomically with the loaded snapshot"
        );
        let result = engine
            .infer_experimental_jev_vector(crate::jev::Role::Praxis, vec![0.2; 33], Vec::new())
            .await
            .unwrap();
        assert_eq!(
            result.native_candidate,
            Some((candidate.id.clone(), candidate.version))
        );
        assert_eq!(result.status, "unverified");
        assert!(!result.verified);
        let active_session = store
            .create_praxis_session(
                &replacement_identity.model_id,
                &replacement_identity.artifact_sha256,
                replacement_identity.native_candidate.clone(),
                replacement_identity.hidden_width,
            )
            .unwrap();
        assert!(
            engine
                .unload_current_native_praxis_candidate(
                    &candidate.capability,
                    replacement_selection.revision,
                    false,
                )
                .is_err(),
            "unload requires explicit operator approval"
        );
        assert!(
            engine
                .unload_current_native_praxis_candidate(
                    &candidate.capability,
                    replacement_selection.revision.saturating_sub(1),
                    true,
                )
                .is_err(),
            "unload requires the current selection revision"
        );
        assert!(
            engine
                .unload_current_native_praxis_candidate(
                    &candidate.capability,
                    replacement_selection.revision,
                    true,
                )
                .is_err(),
            "active durable Praxis sessions must block role unload"
        );
        store.close_praxis_session(&active_session.id).unwrap();
        let unloaded = engine
            .unload_current_native_praxis_candidate(
                &candidate.capability,
                replacement_selection.revision,
                true,
            )
            .unwrap();
        assert_eq!(
            unloaded.native_candidate,
            Some((candidate.id.clone(), candidate.version))
        );
        let unloaded_residency = engine.native_model_residency_snapshot().unwrap();
        assert_eq!(
            unloaded_residency.registered_role_candidates,
            registered_candidate_count
        );
        assert_eq!(unloaded_residency.resident_roles.len(), 1);
        assert!(unloaded_residency
            .resident_roles
            .iter()
            .all(|role| role.role != "praxis"));
        assert!(
            engine
                .unload_current_native_praxis_candidate(
                    &candidate.capability,
                    replacement_selection.revision,
                    true,
                )
                .is_err(),
            "a second unload must fail after the role has been removed"
        );
        assert!(
            engine
                .infer_experimental_jev_vector(crate::jev::Role::Praxis, vec![0.2; 33], Vec::new())
                .await
                .is_err(),
            "inference must fail while the native role is unloaded"
        );
        let reloaded = engine
            .reload_current_native_praxis_candidate(
                &candidate.capability,
                replacement_selection.revision,
                &artifact_root,
                true,
            )
            .unwrap();
        assert_eq!(
            reloaded.native_candidate,
            Some((candidate.id.clone(), candidate.version))
        );
        let reloaded_residency = engine.native_model_residency_snapshot().unwrap();
        assert_eq!(
            reloaded_residency.registered_role_candidates,
            registered_candidate_count
        );
        assert_eq!(reloaded_residency.resident_roles.len(), 2);
        let resident_praxis = reloaded_residency
            .resident_roles
            .iter()
            .find(|role| role.role == "praxis")
            .unwrap();
        assert_eq!(
            resident_praxis.native_candidate,
            Some((candidate.id.clone(), candidate.version))
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    fn kill_after_native_selection_commit(
        database: &Path,
        candidate: &NativeModelCandidate,
        artifact_root: &Path,
        action: &str,
        expected_revision: u32,
        rollback_target: Option<&str>,
        marker: &Path,
    ) {
        const CHILD_DB: &str = "CGF_TEST_NATIVE_CANDIDATE_CHILD_DB";
        const CHILD_ROOT: &str = "CGF_TEST_NATIVE_CANDIDATE_CHILD_ROOT";
        const CHILD_ACTION: &str = "CGF_TEST_NATIVE_CANDIDATE_CHILD_ACTION";
        const CHILD_ID: &str = "CGF_TEST_NATIVE_CANDIDATE_CHILD_ID";
        const CHILD_CAPABILITY: &str = "CGF_TEST_NATIVE_CANDIDATE_CHILD_CAPABILITY";
        const CHILD_ROLE: &str = "CGF_TEST_NATIVE_CANDIDATE_CHILD_ROLE";
        const CHILD_VERSION: &str = "CGF_TEST_NATIVE_CANDIDATE_CHILD_VERSION";
        const CHILD_ARTIFACT: &str = "CGF_TEST_NATIVE_CANDIDATE_CHILD_ARTIFACT";
        const CHILD_REVISION: &str = "CGF_TEST_NATIVE_CANDIDATE_CHILD_REVISION";
        const CHILD_TARGET: &str = "CGF_TEST_NATIVE_CANDIDATE_CHILD_TARGET";
        const BARRIER: &str = "CGF_TEST_NATIVE_CANDIDATE_SELECTION_COMMIT_BARRIER";

        let mut command = Command::new(std::env::current_exe().unwrap());
        command
            .args([
                "completed_praxis_maze_dispatch_job_registers_as_exact_inactive_candidate",
                "--nocapture",
            ])
            .env(CHILD_DB, database)
            .env(CHILD_ROOT, artifact_root)
            .env(CHILD_ACTION, action)
            .env(CHILD_ID, &candidate.id)
            .env(CHILD_CAPABILITY, &candidate.capability)
            .env(CHILD_ROLE, &candidate.role)
            .env(CHILD_VERSION, candidate.version.to_string())
            .env(CHILD_ARTIFACT, &candidate.artifact_sha256)
            .env(CHILD_REVISION, expected_revision.to_string())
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
                    panic!("timed out waiting for committed native {action}");
                }
                Ok(Some(status)) => {
                    panic!("native {action} child exited before commit barrier: {status}")
                }
                Err(error) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    panic!("failed to inspect native {action} child: {error}");
                }
            }
        }
        child.kill().unwrap();
        assert!(!child.wait().unwrap().success());
    }

    fn kill_after_native_candidate_evaluation_commit(
        database: &Path,
        candidate_id: &str,
        report_path: &Path,
        marker: &Path,
    ) {
        const CHILD_DB: &str = "CGF_TEST_NATIVE_EVAL_CHILD_DB";
        const CHILD_ID: &str = "CGF_TEST_NATIVE_EVAL_CHILD_ID";
        const CHILD_REPORT: &str = "CGF_TEST_NATIVE_EVAL_CHILD_REPORT";
        const BARRIER: &str = "CGF_TEST_NATIVE_CANDIDATE_EVALUATION_COMMIT_BARRIER";

        let mut child = Command::new(std::env::current_exe().unwrap())
            .args([
                "completed_bundle_registers_inactive_and_runs_through_engine_by_explicit_approval",
                "--nocapture",
            ])
            .env(CHILD_DB, database)
            .env(CHILD_ID, candidate_id)
            .env(CHILD_REPORT, report_path)
            .env(BARRIER, marker)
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
                    panic!("timed out waiting for committed native evaluation");
                }
                Ok(Some(status)) => {
                    panic!("native evaluation child exited before commit barrier: {status}")
                }
                Err(error) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    panic!("failed to inspect native evaluation child: {error}");
                }
            }
        }
        child.kill().unwrap();
        assert!(!child.wait().unwrap().success());
    }

    #[test]
    fn completed_praxis_graph_dispatch_candidate_selects_from_exact_capability_gap() {
        use crate::store::training_jobs::{
            PRAXIS_GRAPH_DISPATCH_PARAMETER_COUNT, PRAXIS_GRAPH_DISPATCH_TRAINER_ID,
            PRAXIS_GRAPH_DISPATCH_TRAINER_REVISION,
        };
        use cogfabric_jev_model::praxis_graph_dispatch_schema;

        let root = std::env::temp_dir().join(format!(
            "praxis-graph-dispatch-gap-selection-{}",
            Uuid::new_v4()
        ));
        std::fs::DirBuilder::new()
            .mode(0o700)
            .recursive(true)
            .create(&root)
            .unwrap();
        let runner_root = root.join("runners");
        let artifact_root = root.join("artifacts");
        std::fs::DirBuilder::new()
            .mode(0o700)
            .create(&runner_root)
            .unwrap();
        std::fs::DirBuilder::new()
            .mode(0o700)
            .create(&artifact_root)
            .unwrap();
        let store = Store::open(&root.join("fabric.sqlite3")).unwrap();
        let runner = store
            .register_training_runner(
                PRAXIS_GRAPH_DISPATCH_TRAINER_ID,
                PRAXIS_GRAPH_DISPATCH_TRAINER_REVISION,
                b"\x7fELF-reviewed-praxis-graph-dispatch-runner",
                &runner_root,
            )
            .unwrap();
        let job_spec = TrainingJobSpec {
            format_version: 2,
            capability: "path.executor.dispatch.v1".into(),
            role: "praxis".into(),
            architecture_id: PRAXIS_ORCHESTRATION_ARCHITECTURE_ID.into(),
            architecture_revision: "2".into(),
            trainer_id: PRAXIS_GRAPH_DISPATCH_TRAINER_ID.into(),
            trainer_revision: PRAXIS_GRAPH_DISPATCH_TRAINER_REVISION.into(),
            trainer_config: Some(TrainingJobConfig::PraxisGraphDispatch {
                train_examples: 8,
                validation_examples: 4,
                test_examples: 4,
                learning_rate_micros: 1_000,
            }),
            dataset_sha256: hash(b"praxis graph-dispatch gap dataset"),
            train_split_sha256: hash(b"praxis graph-dispatch gap train"),
            validation_split_sha256: hash(b"praxis graph-dispatch gap validation"),
            test_split_sha256: hash(b"praxis graph-dispatch gap test"),
            source: "fixture".into(),
            license: "CC0".into(),
            seed: 8722,
            max_epochs: 1,
            max_updates: 8,
            max_trainable_parameters: PRAXIS_GRAPH_DISPATCH_PARAMETER_COUNT,
            max_wall_seconds: 30,
            max_cuda_vram_bytes: 0,
        };
        let job = store.create_training_job(job_spec.clone()).unwrap();
        let running = store
            .start_training_job_with_runner(&job.id, job.revision, &runner.sha256)
            .unwrap();
        let device = cogfabric_jev_model::cpu_device();
        let model = cogfabric_jev_model::PraxisModel::new(
            praxis_graph_dispatch_schema::OBSERVATION_WIDTH,
            32,
            8,
            praxis_graph_dispatch_schema::ACTION_COUNT,
            &device,
        )
        .unwrap();
        let checkpoint = cogfabric_jev_model::checkpoint_bytes(&model).unwrap();
        let manifest =
            cogfabric_jev_model::ArtifactManifest::for_praxis_graph_path_executor_dispatch(
                "praxis.graph-dispatch.gap-selection-fixture",
                &model,
                8,
                &checkpoint,
            )
            .unwrap();
        let bundle = cogfabric_jev_model::encode_jev_artifact_bundle(
            &manifest.to_json_bytes().unwrap(),
            &checkpoint,
        )
        .unwrap();
        let evaluation = serde_json::to_vec(&json!({
            "evaluator_id":"praxis_graph_path_dispatch.same_runner_test_split.v2",
            "evaluator_independent":false,
            "held_out_examples":4,
            "metric_name":"test_dispatch_accuracy",
            "metric_value":0.25,
            "validation_dispatch_accuracy":0.25,
            "train_action_counts":{"native_solver":3,"solver_critic_pair":3,"reject":2},
            "validation_action_metrics":[
                {"action":"native_solver","support":2,"correct":1,"accuracy":0.5},
                {"action":"solver_critic_pair","support":1,"correct":0,"accuracy":0.0},
                {"action":"reject","support":1,"correct":0,"accuracy":0.0}
            ],
            "test_action_metrics":[
                {"action":"native_solver","support":2,"correct":1,"accuracy":0.5},
                {"action":"solver_critic_pair","support":1,"correct":0,"accuracy":0.0},
                {"action":"reject","support":1,"correct":0,"accuracy":0.0}
            ],
            "trainer_sha256":runner.sha256,
            "optimizer_updates":8,
            "dataset_identity":{
                "role":"praxis","capability":"path.executor.dispatch.v1","seed":8722,
                "dataset_sha256":job.spec.dataset_sha256,
                "train_split_sha256":job.spec.train_split_sha256,
                "validation_split_sha256":job.spec.validation_split_sha256,
                "test_split_sha256":job.spec.test_split_sha256
            }
        }))
        .unwrap();
        store
            .finish_executed_training_job(
                &job.id,
                running.revision,
                TrainingResult {
                    artifact_sha256: hash(&bundle),
                    artifact_bytes: bundle.len() as u64,
                    evaluation_sha256: hash(&evaluation),
                    evaluation_bytes: evaluation.len() as u64,
                    evaluator_id: "praxis_graph_path_dispatch.same_runner_test_split.v2".into(),
                    held_out_examples: 4,
                    metric_name: "test_dispatch_accuracy".into(),
                    metric_value: 0.25,
                },
                &bundle,
                &evaluation,
                &artifact_root,
            )
            .unwrap();
        let candidate = store
            .register_native_candidate(&job.id, &artifact_root)
            .unwrap();
        assert_eq!(candidate.capability, "path.executor.dispatch.v1");
        assert_eq!(candidate.role, "praxis");
        assert_eq!(candidate.state, "inactive");

        let gap_task = store
            .create_task("Find a graph-path dispatcher for this gap", "standard")
            .unwrap();
        store
            .event(
                &gap_task,
                "capability_gap",
                "praxis",
                json!({
                    "missing":["path.executor.dispatch.v1"],
                    "task_schema_id":praxis_graph_dispatch_schema::OBSERVATION_SCHEMA_ID
                }),
            )
            .unwrap();
        let selection = crate::gaps::select_native_candidate_from_gap(
            &store,
            &gap_task,
            "path.executor.dispatch.v1",
            &candidate.id,
            0,
            true,
            &artifact_root,
        )
        .unwrap();
        assert_eq!(selection.selection.action, "select");
        assert_eq!(selection.selection.candidate_id, candidate.id);
        assert!(!selection.verified);
        assert!(!selection.permissions_granted);
        assert!(selection.requires_operator_load);
        assert_eq!(
            store
                .native_candidate_selection_current("path.executor.dispatch.v1", "praxis")
                .unwrap()
                .unwrap()
                .candidate_id,
            candidate.id
        );
        let candidate_state: String = store
            .lock()
            .unwrap()
            .query_row(
                "SELECT state FROM native_model_candidates WHERE id=?1",
                [&candidate.id],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(candidate_state, "inactive");
        let event = store.task(&gap_task).unwrap()["events"]
            .as_array()
            .unwrap()
            .iter()
            .find(|event| event["kind"] == "native_candidate_selected_from_gap")
            .cloned()
            .unwrap();
        assert_eq!(event["payload"]["permissions_granted"], false);
        assert_eq!(event["payload"]["verified"], false);
        drop(store);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn completed_praxis_maze_dispatch_job_registers_as_exact_inactive_candidate() {
        const CHILD_DB: &str = "CGF_TEST_NATIVE_CANDIDATE_CHILD_DB";
        const CHILD_JOB: &str = "CGF_TEST_NATIVE_CANDIDATE_CHILD_JOB";
        const CHILD_ROOT: &str = "CGF_TEST_NATIVE_CANDIDATE_CHILD_ROOT";
        const CHILD_ACTION: &str = "CGF_TEST_NATIVE_CANDIDATE_CHILD_ACTION";
        const CHILD_ID: &str = "CGF_TEST_NATIVE_CANDIDATE_CHILD_ID";
        const CHILD_CAPABILITY: &str = "CGF_TEST_NATIVE_CANDIDATE_CHILD_CAPABILITY";
        const CHILD_ROLE: &str = "CGF_TEST_NATIVE_CANDIDATE_CHILD_ROLE";
        const CHILD_VERSION: &str = "CGF_TEST_NATIVE_CANDIDATE_CHILD_VERSION";
        const CHILD_ARTIFACT: &str = "CGF_TEST_NATIVE_CANDIDATE_CHILD_ARTIFACT";
        const CHILD_REVISION: &str = "CGF_TEST_NATIVE_CANDIDATE_CHILD_REVISION";
        const CHILD_TARGET: &str = "CGF_TEST_NATIVE_CANDIDATE_CHILD_TARGET";
        const BARRIER: &str = "CGF_TEST_NATIVE_CANDIDATE_COMMIT_BARRIER";

        if let Some(database) = std::env::var_os(CHILD_DB) {
            let artifact_root = std::path::PathBuf::from(std::env::var_os(CHILD_ROOT).unwrap());
            let store = Store::open(&std::path::PathBuf::from(database)).unwrap();
            let action = std::env::var(CHILD_ACTION).unwrap();
            match action.as_str() {
                "register" => {
                    let job_id = std::env::var(CHILD_JOB).unwrap();
                    store
                        .register_native_candidate(&job_id, &artifact_root)
                        .unwrap();
                }
                "select" => {
                    store
                        .select_native_candidate(
                            &std::env::var(CHILD_ID).unwrap(),
                            &std::env::var(CHILD_CAPABILITY).unwrap(),
                            &std::env::var(CHILD_ROLE).unwrap(),
                            std::env::var(CHILD_VERSION).unwrap().parse().unwrap(),
                            &std::env::var(CHILD_ARTIFACT).unwrap(),
                            std::env::var(CHILD_REVISION).unwrap().parse().unwrap(),
                            true,
                            &artifact_root,
                        )
                        .unwrap();
                }
                "rollback" => {
                    store
                        .rollback_native_candidate_selection(
                            &std::env::var(CHILD_CAPABILITY).unwrap(),
                            &std::env::var(CHILD_ROLE).unwrap(),
                            &std::env::var(CHILD_TARGET).unwrap(),
                            std::env::var(CHILD_REVISION).unwrap().parse().unwrap(),
                            true,
                            &artifact_root,
                        )
                        .unwrap();
                }
                action => panic!("unknown native candidate child action: {action}"),
            }
            panic!("native candidate {action} commit barrier did not stop the child");
        }

        let root = std::env::temp_dir().join(format!("native-praxis-dispatch-{}", Uuid::new_v4()));
        std::fs::DirBuilder::new()
            .mode(0o700)
            .recursive(true)
            .create(&root)
            .unwrap();
        let database = root.join("fabric.sqlite3");
        let store = Store::open(&database).unwrap();
        let runner_root = root.join("runners");
        let artifact_root = root.join("artifacts");
        std::fs::DirBuilder::new()
            .mode(0o700)
            .recursive(true)
            .create(&runner_root)
            .unwrap();
        let runner = store
            .register_training_runner(
                PRAXIS_MAZE_DISPATCH_TRAINER_ID,
                PRAXIS_MAZE_DISPATCH_TRAINER_REVISION,
                b"\x7fELF-reviewed-praxis-maze-dispatch-runner",
                &runner_root,
            )
            .unwrap();
        let job_spec = TrainingJobSpec {
            format_version: 2,
            capability: "maze.executor.dispatch.v1".into(),
            role: "praxis".into(),
            architecture_id: PRAXIS_ORCHESTRATION_ARCHITECTURE_ID.into(),
            architecture_revision: "2".into(),
            trainer_id: PRAXIS_MAZE_DISPATCH_TRAINER_ID.into(),
            trainer_revision: PRAXIS_MAZE_DISPATCH_TRAINER_REVISION.into(),
            trainer_config: Some(TrainingJobConfig::PraxisMazeDispatch {
                train_examples: 8,
                validation_examples: 4,
                test_examples: 4,
                learning_rate_micros: 1_000,
            }),
            dataset_sha256: hash(b"praxis dispatch dataset"),
            train_split_sha256: hash(b"praxis dispatch train"),
            validation_split_sha256: hash(b"praxis dispatch validation"),
            test_split_sha256: hash(b"praxis dispatch test"),
            source: "fixture".into(),
            license: "CC0".into(),
            seed: 827,
            max_epochs: 1,
            max_updates: 8,
            max_trainable_parameters: PRAXIS_MAZE_DISPATCH_PARAMETER_COUNT,
            max_wall_seconds: 30,
            max_cuda_vram_bytes: 0,
        };
        let job = store.create_training_job(job_spec).unwrap();
        let running = store
            .start_training_job_with_runner(&job.id, job.revision, &runner.sha256)
            .unwrap();
        let device = cogfabric_jev_model::cpu_device();
        let model = cogfabric_jev_model::PraxisModel::new(
            cogfabric_jev_model::praxis_task_schema::OBSERVATION_WIDTH,
            32,
            8,
            cogfabric_jev_model::praxis_task_schema::ACTION_COUNT,
            &device,
        )
        .unwrap();
        let checkpoint = cogfabric_jev_model::checkpoint_bytes(&model).unwrap();
        let manifest = cogfabric_jev_model::ArtifactManifest::for_praxis_maze_executor_dispatch(
            "praxis.maze-dispatch.candidate-test",
            &model,
            8,
            &checkpoint,
        )
        .unwrap();
        let bundle = cogfabric_jev_model::encode_jev_artifact_bundle(
            &manifest.to_json_bytes().unwrap(),
            &checkpoint,
        )
        .unwrap();
        let evaluation = serde_json::to_vec(&json!({
            "evaluator_id":"praxis_maze_dispatch.same_runner_test_split.v1",
            "evaluator_independent":false,
            "held_out_examples":4,
            "metric_name":"test_dispatch_accuracy",
            "metric_value":0.25,
            "trainer_sha256":runner.sha256,
            "optimizer_updates":8,
            "dataset_identity":{
                "role":"praxis","capability":"maze.executor.dispatch.v1","seed":827,
                "dataset_sha256":job.spec.dataset_sha256,
                "train_split_sha256":job.spec.train_split_sha256,
                "validation_split_sha256":job.spec.validation_split_sha256,
                "test_split_sha256":job.spec.test_split_sha256
            }
        }))
        .unwrap();
        store
            .finish_executed_training_job(
                &job.id,
                running.revision,
                TrainingResult {
                    artifact_sha256: hash(&bundle),
                    artifact_bytes: bundle.len() as u64,
                    evaluation_sha256: hash(&evaluation),
                    evaluation_bytes: evaluation.len() as u64,
                    evaluator_id: "praxis_maze_dispatch.same_runner_test_split.v1".into(),
                    held_out_examples: 4,
                    metric_name: "test_dispatch_accuracy".into(),
                    metric_value: 0.25,
                },
                &bundle,
                &evaluation,
                &artifact_root,
            )
            .unwrap();

        drop(store);
        let marker = root.join("candidate-registration-committed");
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args([
                "completed_praxis_maze_dispatch_job_registers_as_exact_inactive_candidate",
                "--nocapture",
            ])
            .env(CHILD_DB, &database)
            .env(CHILD_JOB, &job.id)
            .env(CHILD_ROOT, &artifact_root)
            .env(CHILD_ACTION, "register")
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
                    panic!("timed out waiting for committed candidate registration");
                }
                Ok(Some(status)) => {
                    panic!("candidate child exited before commit barrier: {status}")
                }
                Err(error) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    panic!("failed to inspect candidate child: {error}");
                }
            }
        }
        child.kill().unwrap();
        assert!(!child.wait().unwrap().success());

        let store = Store::open(&database).unwrap();
        let committed = store.native_model_candidates().unwrap();
        assert_eq!(committed.len(), 1);
        assert_eq!(committed[0].state, "inactive");
        let registration_events: u64 = store
            .lock()
            .unwrap()
            .query_row(
                "SELECT count(*) FROM native_model_candidate_events WHERE candidate_id=?1 AND kind='registered_inactive'",
                [&committed[0].id],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(registration_events, 1);
        let candidate = store
            .register_native_candidate(&job.id, &artifact_root)
            .unwrap();
        assert_eq!(candidate.id, committed[0].id);
        assert_eq!(candidate.version, committed[0].version);
        assert_eq!(
            store.native_model_candidates().unwrap().len(),
            1,
            "retry after an unknown committed result must not duplicate the candidate"
        );
        let registration_events: u64 = store
            .lock()
            .unwrap()
            .query_row(
                "SELECT count(*) FROM native_model_candidate_events WHERE candidate_id=?1 AND kind='registered_inactive'",
                [&candidate.id],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(registration_events, 1);
        assert_eq!(candidate.capability, "maze.executor.dispatch.v1");
        assert_eq!(candidate.role, "praxis");
        assert_eq!(candidate.state, "inactive");
        let (_, registered_bundle) = store
            .native_candidate_bundle(&candidate.id, &artifact_root)
            .unwrap();
        let (manifest_bytes, checkpoint_bytes) =
            cogfabric_jev_model::decode_jev_artifact_bundle(&registered_bundle).unwrap();
        let loaded = cogfabric_jev_model::LoadedJevArtifact::load_bytes(
            &manifest_bytes,
            &checkpoint_bytes,
            cogfabric_jev_model::CognitiveRole::Praxis,
            cogfabric_jev_model::cpu_device(),
        )
        .unwrap();
        assert_eq!(
            loaded.manifest.observation_schema_id,
            cogfabric_jev_model::praxis_task_schema::OBSERVATION_SCHEMA_ID
        );
        let evaluator_binary = b"praxis evaluator test executable";
        let evaluation_report = crate::store::praxis_candidate_evaluations::report_bytes_for_test(
            &loaded,
            &candidate.artifact_sha256,
            &hash(evaluator_binary),
        )
        .unwrap();
        let report_value: serde_json::Value = serde_json::from_slice(&evaluation_report).unwrap();
        assert!(store
            .record_praxis_candidate_evaluation(
                &candidate.id,
                &evaluation_report,
                evaluator_binary,
                false,
                &artifact_root,
            )
            .is_err());
        assert!(store
            .praxis_candidate_evaluations(&candidate.id)
            .unwrap()
            .is_empty());
        let mut altered_report = report_value.clone();
        let raw_action = altered_report["case_scores"][0]["raw_action"]
            .as_u64()
            .unwrap() as u8;
        altered_report["case_scores"][0]["raw_action"] = json!((raw_action + 1) % 3);
        assert!(store
            .record_praxis_candidate_evaluation(
                &candidate.id,
                &serde_json::to_vec(&altered_report).unwrap(),
                evaluator_binary,
                true,
                &artifact_root,
            )
            .is_err());
        assert!(store
            .praxis_candidate_evaluations(&candidate.id)
            .unwrap()
            .is_empty());
        let recorded = store
            .record_praxis_candidate_evaluation(
                &candidate.id,
                &evaluation_report,
                evaluator_binary,
                true,
                &artifact_root,
            )
            .unwrap();
        assert_eq!(recorded.candidate_id, candidate.id);
        assert_eq!(recorded.artifact_sha256, candidate.artifact_sha256);
        assert!(!recorded.independent_evaluation);
        assert_eq!(recorded.cases, 18);
        assert_eq!(
            recorded.teacher_matches,
            report_value["teacher_matches"].as_u64().unwrap() as u32
        );
        assert_eq!(
            store
                .praxis_candidate_evaluation_report(&recorded.id)
                .unwrap(),
            evaluation_report
        );

        let moving_map_bytes = b"type octile\nheight 4\nwidth 4\nmap\n....\n....\n....\n....\n";
        let moving_scenario_bytes = b"version 1\n0 sample.map 4 4 0 0 1 0 1.0\n";
        let moving_snapshot = serde_json::to_vec_pretty(&json!({
            "format_version": 1,
            "generator_id": "jev_lab.movingai_room_dispatch_snapshot",
            "generator_revision": "1",
            "split": "external_held_out_inputs",
            "external_source": {
                "dataset_id": "movingai.room.sample",
                "map_file": "sample.map",
                "scenario_file": "sample.map.scen",
                "map_sha256": hash(moving_map_bytes),
                "scenario_sha256": hash(moving_scenario_bytes),
                "map_url": "https://www.movingai.com/benchmarks/room/sample.map.zip",
                "scenario_url": "https://www.movingai.com/benchmarks/room/sample.map-scen.zip",
                "license": "ODbL-1.0 (Moving AI benchmark page attribution)",
                "attribution": "Nathan Sturtevant / Moving AI Lab, room maps benchmark",
                "citation": "N. Sturtevant, Benchmarks for Grid-Based Pathfinding, Transactions on Computational Intelligence and AI in Games 4(2), 144-148, 2012.",
                "transformation": "Bounded local crop and cardinal reachability filter.",
                "dispatcher_inputs": "Availability and labels are CGF-authored."
            },
            "cases": [{
                "case_id": "movingai:sample:0002",
                "observation": {
                    "walls": 0,
                    "start": 0,
                    "goal": 1,
                    "solver_available": true,
                    "pair_available": false,
                    "remaining_calls": 1,
                    "call_limit": 2
                }
            }]
        }))
        .unwrap();
        let moving_report =
            crate::store::praxis_candidate_evaluations::external_report_bytes_for_test(
                &loaded,
                &candidate.artifact_sha256,
                &hash(evaluator_binary),
                &moving_snapshot,
            )
            .unwrap();
        let mut tampered_moving_report: serde_json::Value =
            serde_json::from_slice(&moving_report).unwrap();
        let selected_action = tampered_moving_report["case_scores"][0]["selected_action"]
            .as_u64()
            .unwrap();
        tampered_moving_report["case_scores"][0]["selected_action"] =
            json!((selected_action + 1) % 3);
        assert!(store
            .record_external_praxis_candidate_evaluation(
                crate::store::praxis_candidate_evaluations::PraxisExternalEvaluationRecord {
                    candidate_id: &candidate.id,
                    report_bytes: &serde_json::to_vec(&tampered_moving_report).unwrap(),
                    snapshot_bytes: &moving_snapshot,
                    map_bytes: moving_map_bytes,
                    scenario_bytes: moving_scenario_bytes,
                    evaluator_binary_bytes: evaluator_binary,
                    human_approve: true,
                    artifact_root: &artifact_root,
                },
            )
            .is_err());
        assert!(store
            .record_external_praxis_candidate_evaluation(
                crate::store::praxis_candidate_evaluations::PraxisExternalEvaluationRecord {
                    candidate_id: &candidate.id,
                    report_bytes: &moving_report,
                    snapshot_bytes: &moving_snapshot,
                    map_bytes: b"different map bytes",
                    scenario_bytes: moving_scenario_bytes,
                    evaluator_binary_bytes: evaluator_binary,
                    human_approve: true,
                    artifact_root: &artifact_root,
                },
            )
            .is_err());
        let external = store
            .record_external_praxis_candidate_evaluation(
                crate::store::praxis_candidate_evaluations::PraxisExternalEvaluationRecord {
                    candidate_id: &candidate.id,
                    report_bytes: &moving_report,
                    snapshot_bytes: &moving_snapshot,
                    map_bytes: moving_map_bytes,
                    scenario_bytes: moving_scenario_bytes,
                    evaluator_binary_bytes: evaluator_binary,
                    human_approve: true,
                    artifact_root: &artifact_root,
                },
            )
            .unwrap();
        assert_eq!(external.snapshot_sha256, hash(&moving_snapshot));
        assert_eq!(external.external_source.dataset_id, "movingai.room.sample");
        assert_eq!(external.cases, 1);
        assert_eq!(external.snapshot_bytes, moving_snapshot.len() as u64);
        assert_eq!(external.source_map_bytes, moving_map_bytes.len() as u64);
        assert_eq!(
            external.source_scenario_bytes,
            moving_scenario_bytes.len() as u64
        );
        assert!(!external.independent_evaluation);
        assert_eq!(
            store
                .external_praxis_candidate_evaluation_report(&external.id)
                .unwrap(),
            moving_report
        );
        assert_eq!(
            store
                .external_praxis_candidate_evaluation_snapshot(&external.id)
                .unwrap(),
            moving_snapshot
        );
        assert_eq!(
            store
                .external_praxis_candidate_evaluation_sources(&external.id)
                .unwrap(),
            (moving_map_bytes.to_vec(), moving_scenario_bytes.to_vec())
        );
        assert_eq!(
            store
                .external_praxis_candidate_evaluations(&candidate.id)
                .unwrap()
                .len(),
            1
        );
        assert!(store
            .record_external_praxis_candidate_evaluation(
                crate::store::praxis_candidate_evaluations::PraxisExternalEvaluationRecord {
                    candidate_id: &candidate.id,
                    report_bytes: &moving_report,
                    snapshot_bytes: &moving_snapshot,
                    map_bytes: moving_map_bytes,
                    scenario_bytes: moving_scenario_bytes,
                    evaluator_binary_bytes: evaluator_binary,
                    human_approve: true,
                    artifact_root: &artifact_root,
                },
            )
            .is_err());
        let db = store.lock().unwrap();
        assert!(db
            .execute(
                "UPDATE praxis_model_candidate_external_evaluations SET cases=2 WHERE id=?1",
                [&external.id],
            )
            .is_err());
        assert!(db
            .execute(
                "DELETE FROM praxis_model_candidate_external_evaluations WHERE id=?1",
                [&external.id],
            )
            .is_err());
        drop(db);
        let mut receipt_report_value = report_value.clone();
        receipt_report_value["elapsed_millis"] = json!(2);
        let receipt_report = serde_json::to_vec(&receipt_report_value).unwrap();
        let receipt =
            crate::store::praxis_candidate_evaluations::PraxisEvaluationExecutionReceipt {
                format_version: 1,
                supervisor_id: "cogfabric.native_candidate_cli.praxis_evaluator.v1".into(),
                evaluator_sha256: hash(evaluator_binary),
                artifact_sha256: candidate.artifact_sha256.clone(),
                snapshot_sha256: receipt_report_value["snapshot_sha256"]
                    .as_str()
                    .unwrap()
                    .to_owned(),
                report_sha256: hash(&receipt_report),
                process_exit_codes: vec![0, 0],
                timed_out: false,
                max_process_wall_millis: 30_000,
                max_cpu_seconds: 30,
                max_address_space_bytes: 1024 * 1024 * 1024,
                max_output_bytes_per_stream: 64 * 1024,
                max_snapshot_bytes: 64 * 1024,
                max_report_bytes: 2_000_000,
                observed_wall_millis: 2,
                stdout_bytes: 64,
                stderr_bytes: 0,
            };
        let mut mismatched_receipt = receipt.clone();
        mismatched_receipt.artifact_sha256 = hash(b"other artifact");
        assert!(store
            .record_praxis_candidate_evaluation_with_receipt(
                &candidate.id,
                &receipt_report,
                evaluator_binary,
                &mismatched_receipt,
                true,
                &artifact_root,
            )
            .is_err());
        let recorded_with_receipt = store
            .record_praxis_candidate_evaluation_with_receipt(
                &candidate.id,
                &receipt_report,
                evaluator_binary,
                &receipt,
                true,
                &artifact_root,
            )
            .unwrap();
        assert_eq!(
            recorded_with_receipt.execution_receipt.as_ref(),
            Some(&receipt)
        );
        let receipt_sha256 = hash(&serde_json::to_vec(&receipt).unwrap());
        assert_eq!(
            recorded_with_receipt.execution_receipt_sha256.as_deref(),
            Some(receipt_sha256.as_str())
        );
        assert!(store
            .record_praxis_candidate_evaluation(
                &candidate.id,
                &evaluation_report,
                evaluator_binary,
                true,
                &artifact_root,
            )
            .is_err());
        assert_eq!(
            store.native_model_candidates().unwrap()[0].state,
            "inactive"
        );

        let selection_database = root.join("fabric.sqlite3");
        let select_marker = root.join("native-selection-committed");
        drop(store);
        kill_after_native_selection_commit(
            &selection_database,
            &candidate,
            &artifact_root,
            "select",
            0,
            None,
            &select_marker,
        );
        let store = Store::open(&selection_database).unwrap();
        let first = store
            .native_candidate_selection_current(&candidate.capability, &candidate.role)
            .unwrap()
            .unwrap();
        assert_eq!(first.revision, 1);
        assert_eq!(first.action, "select");
        assert_eq!(
            store
                .native_candidate_selection_history(&candidate.capability, &candidate.role)
                .unwrap(),
            vec![first.clone()]
        );
        assert!(store
            .select_native_candidate(
                &candidate.id,
                &candidate.capability,
                &candidate.role,
                candidate.version,
                &candidate.artifact_sha256,
                0,
                true,
                &artifact_root,
            )
            .is_err());
        assert_eq!(
            store
                .native_candidate_selection_history(&candidate.capability, &candidate.role)
                .unwrap()
                .len(),
            1
        );
        let second = store
            .select_native_candidate(
                &candidate.id,
                &candidate.capability,
                &candidate.role,
                candidate.version,
                &candidate.artifact_sha256,
                1,
                true,
                &artifact_root,
            )
            .unwrap();
        assert_eq!(second.revision, 2);
        drop(store);

        let rollback_marker = root.join("native-rollback-committed");
        kill_after_native_selection_commit(
            &selection_database,
            &candidate,
            &artifact_root,
            "rollback",
            2,
            Some(&first.id),
            &rollback_marker,
        );
        let store = Store::open(&selection_database).unwrap();
        let history = store
            .native_candidate_selection_history(&candidate.capability, &candidate.role)
            .unwrap();
        assert_eq!(history.len(), 3);
        let rollback = history.last().unwrap();
        assert_eq!(rollback.revision, 3);
        assert_eq!(rollback.action, "rollback");
        assert_eq!(
            rollback.rollback_target_selection_id.as_deref(),
            Some(first.id.as_str())
        );
        assert_eq!(
            rollback.previous_selection_id.as_deref(),
            Some(second.id.as_str())
        );
        assert!(store
            .rollback_native_candidate_selection(
                &candidate.capability,
                &candidate.role,
                &first.id,
                2,
                true,
                &artifact_root,
            )
            .is_err());
        assert_eq!(
            store
                .native_candidate_selection_history(&candidate.capability, &candidate.role)
                .unwrap(),
            history
        );
        assert_eq!(
            store.native_model_candidates().unwrap()[0].state,
            "inactive"
        );

        let gap_task = store
            .create_task("Find a maze executor from this capability gap", "standard")
            .unwrap();
        store
            .event(
                &gap_task,
                "capability_gap",
                "praxis",
                json!({
                    "format_version":1,
                    "missing":["maze.executor.dispatch.v1"],
                    "task_schema_id":cogfabric_jev_model::praxis_task_schema::OBSERVATION_SCHEMA_ID
                }),
            )
            .unwrap();
        let preparation =
            crate::gaps::prepare(&store, &gap_task, "maze.executor.dispatch.v1").unwrap();
        assert_eq!(preparation.inactive_native_candidates.len(), 1);
        assert_eq!(
            preparation.inactive_native_candidates[0].candidate_id,
            candidate.id
        );
        assert_eq!(
            preparation.inactive_native_candidates[0]
                .task_schema_id
                .as_deref(),
            Some(cogfabric_jev_model::praxis_task_schema::OBSERVATION_SCHEMA_ID)
        );
        assert!(!preparation.permissions_granted);
        let gap_selection = crate::gaps::select_native_candidate_from_gap(
            &store,
            &gap_task,
            "maze.executor.dispatch.v1",
            &candidate.id,
            3,
            true,
            &artifact_root,
        )
        .unwrap();
        assert_eq!(gap_selection.selection.revision, 4);
        assert_eq!(gap_selection.selection.candidate_id, candidate.id);
        assert!(!gap_selection.permissions_granted);
        assert!(!gap_selection.verified);
        assert!(gap_selection.requires_operator_load);
        assert_eq!(
            store
                .native_candidate_selection_current("maze.executor.dispatch.v1", "praxis")
                .unwrap()
                .unwrap()
                .id,
            gap_selection.selection.id
        );
        assert_eq!(
            store.native_model_candidates().unwrap()[0].state,
            "inactive"
        );
        assert!(store.task(&gap_task).unwrap()["events"]
            .as_array()
            .unwrap()
            .iter()
            .any(|event| event["kind"] == "native_candidate_selected_from_gap"));

        std::fs::remove_dir_all(root).unwrap();
    }

    #[tokio::test]
    async fn completed_bundle_registers_inactive_and_runs_through_engine_by_explicit_approval() {
        const CHILD_DB: &str = "CGF_TEST_NATIVE_EVAL_CHILD_DB";
        const CHILD_ID: &str = "CGF_TEST_NATIVE_EVAL_CHILD_ID";
        const CHILD_REPORT: &str = "CGF_TEST_NATIVE_EVAL_CHILD_REPORT";
        if let Some(database) = std::env::var_os(CHILD_DB) {
            let candidate_id = std::env::var(CHILD_ID).unwrap();
            let report_bytes = std::fs::read(std::env::var_os(CHILD_REPORT).unwrap()).unwrap();
            Store::open(&std::path::PathBuf::from(database))
                .unwrap()
                .record_native_candidate_evaluation(&candidate_id, &report_bytes)
                .unwrap();
            panic!("native candidate evaluation commit barrier did not stop the child");
        }
        let root = std::env::temp_dir().join(format!("native-candidate-{}", Uuid::new_v4()));
        std::fs::DirBuilder::new()
            .mode(0o700)
            .recursive(true)
            .create(&root)
            .unwrap();
        let database = root.join("fabric.sqlite3");
        let store = std::sync::Arc::new(Store::open(&database).unwrap());
        let runner_root = root.join("runners");
        let artifact_root = root.join("artifacts");
        std::fs::DirBuilder::new()
            .mode(0o700)
            .recursive(true)
            .create(&runner_root)
            .unwrap();
        let runner = store
            .register_training_runner(
                NOESIS_ROLE_TRAINER_ID,
                NOESIS_ROLE_TRAINER_REVISION,
                b"\x7fELF-reviewed-test-runner",
                &runner_root,
            )
            .unwrap();
        let job_spec = TrainingJobSpec {
            format_version: 2,
            capability: "noesis.solver.navigation".into(),
            role: "solver".into(),
            architecture_id: NOESIS_ROLE_ARCHITECTURE_ID.into(),
            architecture_revision: "2".into(),
            trainer_id: NOESIS_ROLE_TRAINER_ID.into(),
            trainer_revision: NOESIS_ROLE_TRAINER_REVISION.into(),
            trainer_config: Some(TrainingJobConfig::NoesisRoles {
                train_instances: 8,
                validation_instances: 4,
                test_instances: 4,
                learning_rate_micros: 1_000,
            }),
            dataset_sha256: hash(b"dataset"),
            train_split_sha256: hash(b"train"),
            validation_split_sha256: hash(b"validation"),
            test_split_sha256: hash(b"test"),
            source: "fixture".into(),
            license: "CC0".into(),
            seed: 7,
            max_epochs: 1,
            max_updates: 8,
            max_trainable_parameters: NOESIS_ROLE_PARAMETER_COUNT,
            max_wall_seconds: 30,
            max_cuda_vram_bytes: 0,
        };
        let job = store.create_training_job(job_spec).unwrap();
        let running = store
            .start_training_job_with_runner(&job.id, job.revision, &runner.sha256)
            .unwrap();

        let device = cogfabric_jev_model::cpu_device();
        let model =
            ModularNoesisModel::new(NoesisMechanism::Solver, 3, 2, 16, 4, 3, &device).unwrap();
        let checkpoint = cogfabric_jev_model::checkpoint_bytes(&model).unwrap();
        let manifest = ModularNoesisManifest::for_model(
            "native-candidate-test",
            NoesisMechanism::Solver,
            &model,
            8,
            &checkpoint,
        );
        let bundle =
            encode_artifact_bundle(&manifest.to_json_bytes().unwrap(), &checkpoint).unwrap();
        let evaluation = serde_json::to_vec(&json!({
            "evaluator_id":"noesis_roles.same_runner_test_split.v1",
            "evaluator_independent":false,
            "held_out_examples":4,
            "metric_name":"solver_trajectory_success_rate",
            "metric_value":0.5,
            "trainer_sha256":runner.sha256,
            "optimizer_updates":8,
            "dataset_identity":{
                "role":"solver","seed":7,"dataset_sha256":job.spec.dataset_sha256,
                "train_split_sha256":job.spec.train_split_sha256,
                "validation_split_sha256":job.spec.validation_split_sha256,
                "test_split_sha256":job.spec.test_split_sha256
            }
        }))
        .unwrap();
        let result = TrainingResult {
            artifact_sha256: hash(&bundle),
            artifact_bytes: bundle.len() as u64,
            evaluation_sha256: hash(&evaluation),
            evaluation_bytes: evaluation.len() as u64,
            evaluator_id: "noesis_roles.same_runner_test_split.v1".into(),
            held_out_examples: 4,
            metric_name: "solver_trajectory_success_rate".into(),
            metric_value: 0.5,
        };
        store
            .finish_executed_training_job(
                &job.id,
                running.revision,
                result,
                &bundle,
                &evaluation,
                &artifact_root,
            )
            .unwrap();

        let candidate = store
            .register_native_candidate(&job.id, &artifact_root)
            .unwrap();
        assert_eq!(candidate.state, "inactive");
        assert_eq!(candidate.role, "solver");
        assert_eq!(candidate.version, 1);
        assert_eq!(
            store.native_model_candidates().unwrap(),
            vec![candidate.clone()]
        );
        let retried = store
            .register_native_candidate(&job.id, &artifact_root)
            .unwrap();
        assert_eq!(retried, candidate);
        assert_eq!(
            store.native_model_candidates().unwrap(),
            vec![retried.clone()]
        );
        let registration_events: u64 = store
            .lock()
            .unwrap()
            .query_row(
                "SELECT count(*) FROM native_model_candidate_events WHERE candidate_id=?1 AND kind='registered_inactive'",
                [&retried.id],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(registration_events, 1);
        let report_bytes = serde_json::to_vec(&json!({
            "format_version":1,
            "evaluator_id":"jev_lab.noesis_solver_evaluator",
            "evaluator_revision":"0.1.1",
            "evaluator_sha256":hash(b"evaluator"),
            "evaluator_execution":"standalone Rust CLI binary",
            "artifact_sha256":candidate.artifact_sha256,
            "architecture_id":"jev.arche.modular_noesis/v2",
            "architecture_revision":"2",
            "artifact_format_version":2,
            "role":"solver",
            "snapshot_sha256":hash(b"snapshot"),
            "snapshot_split":"held_out_test",
            "snapshot_generator_id":"jev_lab.noesis_solver_snapshot",
            "snapshot_generator_revision":"1",
            "cases":2,
            "successes":1,
            "metric_name":"solver_trajectory_success_rate",
            "metric_value":0.5,
            "inference_steps":3,
            "halt_threshold":1.0,
            "max_route_moves":16,
            "independent_evaluation":false,
            "independence_limit":"Separate process does not establish semantic independence; this is not a neural safety evaluation.",
            "case_scores":[
                {"case_id":"maze-1","reached_goal_with_legal_simple_route":true},
                {"case_id":"maze-2","reached_goal_with_legal_simple_route":false}
            ]
        })).unwrap();
        let report_path = root.join("native-candidate-evaluation.json");
        std::fs::write(&report_path, &report_bytes).unwrap();
        let evaluation_marker = root.join("native-candidate-evaluation-committed");
        drop(store);
        kill_after_native_candidate_evaluation_commit(
            &database,
            &candidate.id,
            &report_path,
            &evaluation_marker,
        );
        let store = std::sync::Arc::new(Store::open(&database).unwrap());
        let evaluations = store.native_candidate_evaluations(&candidate.id).unwrap();
        assert_eq!(evaluations.len(), 1);
        let recorded = evaluations[0].clone();
        assert_eq!(recorded.candidate_version, candidate.version);
        assert_eq!(recorded.artifact_sha256, candidate.artifact_sha256);
        assert_eq!(recorded.report_sha256, hash(&report_bytes));
        assert!(!recorded.independent_evaluation);
        assert_eq!(
            store
                .native_candidate_evaluation_report(&recorded.id)
                .unwrap(),
            report_bytes
        );
        let retried = store
            .record_native_candidate_evaluation(&candidate.id, &report_bytes)
            .unwrap();
        assert_eq!(retried, recorded);
        let evaluation_events: u64 = store
            .lock()
            .unwrap()
            .query_row(
                "SELECT count(*) FROM native_model_candidate_evaluation_events WHERE evaluation_id=?1 AND kind='evaluation_recorded'",
                [&recorded.id],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(evaluation_events, 1);
        let mut mismatched = serde_json::from_slice::<serde_json::Value>(&report_bytes).unwrap();
        mismatched["artifact_sha256"] = json!(hash(b"another artifact"));
        let mismatched = serde_json::to_vec(&mismatched).unwrap();
        assert!(store
            .record_native_candidate_evaluation(&candidate.id, &mismatched)
            .is_err());
        let mut inconsistent = serde_json::from_slice::<serde_json::Value>(&report_bytes).unwrap();
        inconsistent["successes"] = json!(2);
        let inconsistent = serde_json::to_vec(&inconsistent).unwrap();
        assert!(store
            .record_native_candidate_evaluation(&candidate.id, &inconsistent)
            .is_err());
        let mut independent = serde_json::from_slice::<serde_json::Value>(&report_bytes).unwrap();
        independent["independent_evaluation"] = json!(true);
        let independent = serde_json::to_vec(&independent).unwrap();
        assert!(store
            .record_native_candidate_evaluation(&candidate.id, &independent)
            .is_err());

        assert!(store
            .native_candidate_selection_current(&candidate.capability, &candidate.role)
            .unwrap()
            .is_none());
        let first = store
            .select_native_candidate(
                &candidate.id,
                &candidate.capability,
                &candidate.role,
                candidate.version,
                &candidate.artifact_sha256,
                0,
                true,
                &artifact_root,
            )
            .unwrap();
        assert_eq!(first.revision, 1);
        assert_eq!(first.action, "select");
        assert!(first.previous_selection_id.is_none());
        assert!(first.rollback_target_selection_id.is_none());
        assert_eq!(
            store
                .native_candidate_selection_current(&candidate.capability, &candidate.role)
                .unwrap(),
            Some(first.clone())
        );
        assert!(store
            .select_native_candidate(
                &candidate.id,
                &candidate.capability,
                &candidate.role,
                candidate.version,
                &candidate.artifact_sha256,
                0,
                true,
                &artifact_root,
            )
            .is_err());
        assert!(store
            .select_native_candidate(
                &candidate.id,
                "other.capability",
                &candidate.role,
                candidate.version,
                &candidate.artifact_sha256,
                1,
                true,
                &artifact_root,
            )
            .is_err());
        assert!(store
            .select_native_candidate(
                &candidate.id,
                &candidate.capability,
                "critic",
                candidate.version,
                &candidate.artifact_sha256,
                1,
                true,
                &artifact_root,
            )
            .is_err());
        assert!(store
            .select_native_candidate(
                &candidate.id,
                &candidate.capability,
                &candidate.role,
                candidate.version + 1,
                &candidate.artifact_sha256,
                1,
                true,
                &artifact_root,
            )
            .is_err());
        assert!(store
            .select_native_candidate(
                &candidate.id,
                &candidate.capability,
                &candidate.role,
                candidate.version,
                &candidate.artifact_sha256,
                1,
                false,
                &artifact_root,
            )
            .is_err());
        let second = store
            .select_native_candidate(
                &candidate.id,
                &candidate.capability,
                &candidate.role,
                candidate.version,
                &candidate.artifact_sha256,
                1,
                true,
                &artifact_root,
            )
            .unwrap();
        assert_eq!(second.revision, 2);
        assert_eq!(
            second.previous_selection_id.as_deref(),
            Some(first.id.as_str())
        );
        assert!(store
            .rollback_native_candidate_selection(
                &candidate.capability,
                "critic",
                &first.id,
                2,
                true,
                &artifact_root,
            )
            .is_err());
        assert!(store
            .rollback_native_candidate_selection(
                &candidate.capability,
                &candidate.role,
                &first.id,
                1,
                true,
                &artifact_root,
            )
            .is_err());
        assert!(store
            .rollback_native_candidate_selection(
                &candidate.capability,
                &candidate.role,
                &first.id,
                2,
                false,
                &artifact_root,
            )
            .is_err());
        let rolled_back = store
            .rollback_native_candidate_selection(
                &candidate.capability,
                &candidate.role,
                &first.id,
                2,
                true,
                &artifact_root,
            )
            .unwrap();
        assert_eq!(rolled_back.revision, 3);
        assert_eq!(rolled_back.action, "rollback");
        assert_eq!(
            rolled_back.rollback_target_selection_id.as_deref(),
            Some(first.id.as_str())
        );
        assert_eq!(
            rolled_back.previous_selection_id.as_deref(),
            Some(second.id.as_str())
        );
        assert_eq!(rolled_back.candidate_id, first.candidate_id);
        assert_eq!(
            store
                .native_candidate_selection_history(&candidate.capability, &candidate.role)
                .unwrap(),
            vec![first.clone(), second.clone(), rolled_back.clone()]
        );
        assert_eq!(
            store
                .native_candidate_selection_current(&candidate.capability, &candidate.role)
                .unwrap(),
            Some(rolled_back.clone())
        );
        assert_eq!(
            store.native_model_candidates().unwrap()[0].state,
            "inactive"
        );
        {
            let db = store.lock().unwrap();
            db.execute_batch("CREATE TRIGGER native_model_selection_insert_failure BEFORE INSERT ON native_model_selections BEGIN SELECT RAISE(ABORT,'injected selection history failure'); END;")
                .unwrap();
        }
        assert!(store
            .select_native_candidate(
                &candidate.id,
                &candidate.capability,
                &candidate.role,
                candidate.version,
                &candidate.artifact_sha256,
                3,
                true,
                &artifact_root,
            )
            .is_err());
        {
            let db = store.lock().unwrap();
            db.execute_batch("DROP TRIGGER native_model_selection_insert_failure")
                .unwrap();
        }
        assert_eq!(
            store
                .native_candidate_selection_current(&candidate.capability, &candidate.role)
                .unwrap(),
            Some(rolled_back.clone())
        );
        let (_, registered_bundle) = store
            .native_candidate_bundle(&candidate.id, &artifact_root)
            .unwrap();
        let (manifest_bytes, checkpoint_bytes) =
            cogfabric_jev_model::modular_noesis::decode_artifact_bundle(&registered_bundle)
                .unwrap();
        let loaded = cogfabric_jev_model::modular_noesis::LoadedModularNoesis::load_bytes_flex(
            &manifest_bytes,
            &checkpoint_bytes,
        )
        .unwrap();
        let state = loaded.initialize_state(vec!["entity-a".into()]).unwrap();
        let engine = crate::engine::Engine::new(crate::config::Config::default(), store.clone())
            .with_registered_modular_noesis_candidates(
                [(
                    NoesisMechanism::Solver,
                    (candidate.clone(), registered_bundle),
                )]
                .into_iter()
                .collect(),
                true,
            )
            .unwrap();
        let inference = engine
            .infer_modular_noesis(
                NoesisMechanism::Solver,
                cogfabric_jev_model::modular_noesis::ModularNoesisInput::new(
                    vec![0.1, 0.2, 0.3],
                    vec![0.4, 0.5],
                ),
                vec![1],
                vec![0.0; 4],
                state,
                1,
                0.99,
                std::future::pending::<()>(),
            )
            .await
            .unwrap();
        assert_eq!(inference.mechanism, NoesisMechanism::Solver);
        assert_eq!(inference.status, "unverified");
        assert!(!inference.verified);
        let trace = store.task(&inference.task_id).unwrap();
        let dispatch = trace["events"]
            .as_array()
            .unwrap()
            .iter()
            .find(|event| event["kind"] == "jev_modular_dispatch")
            .unwrap();
        assert_eq!(dispatch["payload"]["native_candidate_id"], candidate.id);
        assert_eq!(
            dispatch["payload"]["native_candidate_version"],
            candidate.version
        );
        let db = store.lock().unwrap();
        assert!(db
            .execute("UPDATE native_model_candidates SET state='active'", [])
            .is_err());
        assert!(db
            .execute("DELETE FROM native_model_candidates", [])
            .is_err());
        assert!(db
            .execute(
                "UPDATE native_model_candidate_evaluations SET report_bytes=x'00' WHERE id=?1",
                [&recorded.id],
            )
            .is_err());
        drop(db);
        let artifact_path = artifact_root
            .join(&candidate.job_id)
            .join(format!("{}.artifact", candidate.artifact_sha256));
        std::fs::set_permissions(&artifact_path, std::fs::Permissions::from_mode(0o600)).unwrap();
        std::fs::write(&artifact_path, b"tampered bundle").unwrap();
        assert!(store
            .native_candidate_bundle(&candidate.id, &artifact_root)
            .is_err());
        assert!(store
            .select_native_candidate(
                &candidate.id,
                &candidate.capability,
                &candidate.role,
                candidate.version,
                &candidate.artifact_sha256,
                3,
                true,
                &artifact_root,
            )
            .is_err());
        assert!(store
            .rollback_native_candidate_selection(
                &candidate.capability,
                &candidate.role,
                &first.id,
                3,
                true,
                &artifact_root,
            )
            .is_err());
        let db = store.lock().unwrap();
        db.execute_batch("DROP TRIGGER native_model_candidate_evaluations_no_update")
            .unwrap();
        db.execute(
            "UPDATE native_model_candidate_evaluations SET report_bytes=x'00' WHERE id=?1",
            [&recorded.id],
        )
        .unwrap();
        drop(db);
        assert!(store.native_candidate_evaluation(&recorded.id).is_err());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn schema_thirteen_database_migrates_with_empty_native_registry() {
        let root = std::env::temp_dir().join(format!("native-candidate-v13-{}", Uuid::new_v4()));
        std::fs::create_dir(&root).unwrap();
        let database = root.join("fabric.sqlite3");
        let store = Store::open(&database).unwrap();
        drop(store);
        let connection = rusqlite::Connection::open(&database).unwrap();
        crate::store::drop_pair_candidate_schema_for_migration_fixture(&connection).unwrap();
        connection
            .execute_batch(
                "DROP TRIGGER native_model_candidate_evaluation_events_no_delete;
                 DROP TRIGGER native_model_candidate_evaluation_events_no_update;
                 DROP INDEX native_model_candidate_evaluation_events_record;
                 DROP TRIGGER native_model_selections_no_delete; DROP TRIGGER native_model_selections_no_update; DROP TRIGGER native_model_selections_quota; DROP INDEX native_model_selections_candidate; DROP INDEX native_model_selections_current; DROP TABLE native_model_selections; DROP TABLE native_model_candidate_evaluation_events;
                 DROP TRIGGER native_model_candidate_evaluations_no_delete;
                 DROP TRIGGER native_model_candidate_evaluations_no_update;
                 DROP TRIGGER native_model_candidate_evaluations_quota;
                 DROP INDEX native_model_candidate_evaluations_candidate;
                 DROP TABLE native_model_candidate_evaluations;
                 DROP TRIGGER native_model_candidate_events_no_delete;
                 DROP TRIGGER native_model_candidate_events_no_update;
                 DROP INDEX native_model_candidate_events_candidate;
                 DROP TRIGGER episodic_memory_audit_no_delete; DROP TRIGGER episodic_memory_audit_no_update; DROP INDEX episodic_memory_audit_record; DROP TABLE episodic_memory_audit; DROP TRIGGER episodic_memory_revocations_no_delete; DROP TRIGGER episodic_memory_revocations_no_update; DROP TABLE episodic_memory_revocations; DROP INDEX episodic_memory_tags_lookup; DROP TRIGGER episodic_memory_tags_no_delete; DROP TRIGGER episodic_memory_tags_no_update; DROP TRIGGER episodic_memory_tags_quota; DROP TABLE episodic_memory_tags; DROP TRIGGER episodic_memory_records_no_delete; DROP TRIGGER episodic_memory_records_no_update; DROP TRIGGER episodic_memory_records_quota; DROP TABLE episodic_memory_records; DROP TABLE native_model_candidate_events;
                 DROP TRIGGER native_model_candidates_no_delete;
                 DROP TRIGGER native_model_candidates_no_update;
                 DROP INDEX native_model_candidates_role_version;
                 DROP TABLE native_model_candidates; DROP TABLE noesis_sessions; DROP TABLE praxis_sessions;
                 PRAGMA user_version=13;",
            )
            .unwrap();
        drop(connection);
        let migrated = Store::open(&database).unwrap();
        assert!(migrated.native_model_candidates().unwrap().is_empty());
        assert_eq!(
            migrated
                .lock()
                .unwrap()
                .pragma_query_value(None, "user_version", |row| row.get::<_, i64>(0))
                .unwrap(),
            crate::store::CURRENT_SCHEMA_VERSION
        );
        drop(migrated);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn schema_fourteen_migration_rolls_back_on_table_conflict() {
        let root =
            std::env::temp_dir().join(format!("native-candidate-conflict-{}", Uuid::new_v4()));
        std::fs::create_dir(&root).unwrap();
        let database = root.join("fabric.sqlite3");
        let store = Store::open(&database).unwrap();
        drop(store);
        let connection = rusqlite::Connection::open(&database).unwrap();
        crate::store::drop_pair_candidate_schema_for_migration_fixture(&connection).unwrap();
        connection
            .execute_batch(
                "DROP TRIGGER native_model_candidate_events_no_delete;
                 DROP TRIGGER native_model_candidate_events_no_update;
                 DROP INDEX native_model_candidate_events_candidate;
                 DROP TRIGGER episodic_memory_audit_no_delete; DROP TRIGGER episodic_memory_audit_no_update; DROP INDEX episodic_memory_audit_record; DROP TABLE episodic_memory_audit; DROP TRIGGER episodic_memory_revocations_no_delete; DROP TRIGGER episodic_memory_revocations_no_update; DROP TABLE episodic_memory_revocations; DROP INDEX episodic_memory_tags_lookup; DROP TRIGGER episodic_memory_tags_no_delete; DROP TRIGGER episodic_memory_tags_no_update; DROP TRIGGER episodic_memory_tags_quota; DROP TABLE episodic_memory_tags; DROP TRIGGER episodic_memory_records_no_delete; DROP TRIGGER episodic_memory_records_no_update; DROP TRIGGER episodic_memory_records_quota; DROP TABLE episodic_memory_records; DROP TABLE native_model_candidate_events;
                 DROP TRIGGER native_model_candidates_no_delete;
                 DROP TRIGGER native_model_candidates_no_update;
                 DROP INDEX native_model_candidates_role_version;
                 DROP TABLE native_model_candidates;
                 CREATE TABLE native_model_candidates(conflict INTEGER);
                 PRAGMA user_version=13;",
            )
            .unwrap();
        drop(connection);
        assert!(Store::open(&database).is_err());
        let connection = rusqlite::Connection::open(&database).unwrap();
        assert_eq!(
            connection
                .pragma_query_value(None, "user_version", |row| row.get::<_, i64>(0))
                .unwrap(),
            13
        );
        drop(connection);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn schema_fifteen_evaluation_migration_rolls_back_on_conflict() {
        let root = std::env::temp_dir().join(format!("native-evaluation-v15-{}", Uuid::new_v4()));
        std::fs::create_dir(&root).unwrap();
        let database = root.join("fabric.sqlite3");
        drop(Store::open(&database).unwrap());
        let connection = rusqlite::Connection::open(&database).unwrap();
        crate::store::drop_pair_candidate_schema_for_migration_fixture(&connection).unwrap();
        connection
            .execute_batch(
                "DROP TRIGGER native_model_candidate_evaluation_events_no_delete;
                 DROP TRIGGER native_model_candidate_evaluation_events_no_update;
                 DROP INDEX native_model_candidate_evaluation_events_record;
                 DROP TRIGGER native_model_selections_no_delete; DROP TRIGGER native_model_selections_no_update; DROP TRIGGER native_model_selections_quota; DROP INDEX native_model_selections_candidate; DROP INDEX native_model_selections_current; DROP TABLE native_model_selections; DROP TABLE native_model_candidate_evaluation_events;
                 DROP TRIGGER native_model_candidate_evaluations_no_delete;
                 DROP TRIGGER native_model_candidate_evaluations_no_update;
                 DROP TRIGGER native_model_candidate_evaluations_quota;
                 DROP INDEX native_model_candidate_evaluations_candidate;
                 DROP TABLE native_model_candidate_evaluations;
                 CREATE TABLE native_model_candidate_evaluations(conflict INTEGER);
                 PRAGMA user_version=15;",
            )
            .unwrap();
        drop(connection);
        assert!(Store::open(&database).is_err());
        let connection = rusqlite::Connection::open(&database).unwrap();
        assert_eq!(
            connection
                .pragma_query_value(None, "user_version", |row| row.get::<_, i64>(0))
                .unwrap(),
            15
        );
        assert!(connection
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type='table' AND name='native_model_candidate_evaluations')",
                [],
                |row| row.get::<_, bool>(0),
            )
            .unwrap());
        drop(connection);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn schema_sixteen_selection_migration_rolls_back_on_conflict() {
        let root = std::env::temp_dir().join(format!("native-selection-v16-{}", Uuid::new_v4()));
        std::fs::create_dir(&root).unwrap();
        let database = root.join("fabric.sqlite3");
        drop(Store::open(&database).unwrap());
        let connection = rusqlite::Connection::open(&database).unwrap();
        crate::store::drop_pair_candidate_schema_for_migration_fixture(&connection).unwrap();
        connection
            .execute_batch(
                "DROP TRIGGER native_model_selections_no_delete;
                 DROP TRIGGER native_model_selections_no_update;
                 DROP TRIGGER native_model_selections_quota;
                 DROP INDEX native_model_selections_candidate;
                 DROP INDEX native_model_selections_current;
                 DROP TABLE native_model_selections;
                 CREATE TABLE native_model_selections(conflict INTEGER);
                 PRAGMA user_version=16;",
            )
            .unwrap();
        drop(connection);
        assert!(Store::open(&database).is_err());
        let connection = rusqlite::Connection::open(&database).unwrap();
        assert_eq!(
            connection
                .pragma_query_value(None, "user_version", |row| row.get::<_, i64>(0))
                .unwrap(),
            16
        );
        assert!(connection
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type='table' AND name='native_model_selections')",
                [],
                |row| row.get::<_, bool>(0),
            )
            .unwrap());
        drop(connection);
        std::fs::remove_dir_all(root).unwrap();
    }
}
