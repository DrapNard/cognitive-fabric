//! Versioned, gap-bound proposals for reviewed native training profiles.
//!
//! This module resolves a prepared-profile envelope into an operator-reviewable
//! proposal. It never starts training, selects a candidate, or grants a task
//! capability. The exact gap is read again when the operator approves the
//! proposal.

use super::{expert_requirements, sha256, Store};
use crate::store::training_jobs::{
    TrainingJob, TrainingJobConfig, TrainingJobSpec, MAX_JOB_RESULT_BYTES,
    NOESIS_GRAPH_CRITIC_SCHEMA_ID, NOESIS_GRAPH_EXPLORER_SCHEMA_ID, NOESIS_GRAPH_PATH_SCHEMA_ID,
    NOESIS_GRAPH_VERIFIER_SCHEMA_ID, NOESIS_ROLE_ARCHITECTURE_ID,
    NOESIS_WAYPOINT_PLANNER_SCHEMA_ID, NOESIS_WAYPOINT_REFLECTOR_SCHEMA_ID,
    PRAXIS_ORCHESTRATION_ARCHITECTURE_ID,
};
use anyhow::{bail, ensure, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const EXPERT_FACTORY_PROFILE_VERSION: u16 = 1;

/// Normalized, versioned output of a task-specific dataset preparation parser.
///
/// `source_report_sha256` identifies the original preparation report. The
/// embedded spec contains the exact dataset, split, trainer, architecture,
/// seed and resource pins that the resolver checks against its reviewed
/// capability profile.
#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct PreparedExpertProfileReport {
    format_version: u16,
    source_report_sha256: String,
    spec: TrainingJobSpec,
}

impl PreparedExpertProfileReport {
    /// Validate an already parsed preparation report and bind its raw bytes.
    pub fn from_validated_preparation(spec: TrainingJobSpec, source_report: &[u8]) -> Result<Self> {
        ensure!(
            !source_report.is_empty() && source_report.len() <= MAX_JOB_RESULT_BYTES,
            "Prepared expert report exceeds its byte limit"
        );
        let profile = validate_profile_spec(&spec)?;
        validate_preparation_report(source_report, &spec, profile)?;
        let report = Self {
            format_version: EXPERT_FACTORY_PROFILE_VERSION,
            source_report_sha256: sha256(source_report),
            spec,
        };
        report.validate()?;
        Ok(report)
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.format_version == EXPERT_FACTORY_PROFILE_VERSION,
            "Unsupported Expert Factory profile report version"
        );
        ensure!(
            is_sha256(&self.source_report_sha256),
            "Prepared expert report hash is invalid"
        );
        validate_profile_spec(&self.spec)?;
        Ok(())
    }

    pub fn spec(&self) -> &TrainingJobSpec {
        &self.spec
    }

    pub fn source_report_sha256(&self) -> &str {
        &self.source_report_sha256
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        self.validate()?;
        let bytes = serde_json::to_vec(self)?;
        ensure!(
            bytes.len() <= MAX_JOB_RESULT_BYTES,
            "Prepared Expert Factory profile report exceeds its byte limit"
        );
        Ok(bytes)
    }
}

/// A read-only proposal bound to one exact recorded capability gap.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ExpertFactoryProposal {
    pub format_version: u16,
    pub task_id: String,
    pub gap_event_id: i64,
    pub gap_checksum: String,
    pub prepared_report_sha256: String,
    pub profile_id: String,
    pub spec: TrainingJobSpec,
    pub automatic_promotion: bool,
    pub permissions_granted: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ProfileContract {
    id: &'static str,
    capability: &'static str,
    role: &'static str,
    schema: &'static str,
    action_schema: Option<&'static str>,
    architecture: &'static str,
    architecture_revision: &'static str,
}

fn profile_for_capability(capability: &str) -> Option<ProfileContract> {
    let noesis = NOESIS_ROLE_ARCHITECTURE_ID;
    let praxis = PRAXIS_ORCHESTRATION_ARCHITECTURE_ID;
    let profile = match capability {
        "maze.solve" => ProfileContract {
            id: "noesis.maze4x4.solver.v1",
            capability: "maze.solve",
            role: "solver",
            schema: cogfabric_jev_model::modular_noesis::MODULAR_NOESIS_MAZE4X4_SOLVER_SCHEMA_ID,
            action_schema: None,
            architecture: noesis,
            architecture_revision: "2",
        },
        "waypoint.plan" => ProfileContract {
            id: "noesis.waypoint.planner.v1",
            capability: "waypoint.plan",
            role: "planner",
            schema: NOESIS_WAYPOINT_PLANNER_SCHEMA_ID,
            action_schema: None,
            architecture: noesis,
            architecture_revision: "2",
        },
        "waypoint.reflect" => ProfileContract {
            id: "noesis.waypoint.reflector.v1",
            capability: "waypoint.reflect",
            role: "reflector",
            schema: NOESIS_WAYPOINT_REFLECTOR_SCHEMA_ID,
            action_schema: None,
            architecture: noesis,
            architecture_revision: "2",
        },
        crate::store::noesis_pair_candidates::NOESIS_PAIR_CAPABILITY => ProfileContract {
            id: "noesis.maze4x4.solver_critic_pair.v1",
            capability: crate::store::noesis_pair_candidates::NOESIS_PAIR_CAPABILITY,
            role: "solver_critic_pair",
            schema: cogfabric_jev_model::modular_noesis::MODULAR_NOESIS_PAIR_SCHEMA_ID,
            action_schema: None,
            architecture: noesis,
            architecture_revision: "2",
        },
        "path.solve" => ProfileContract {
            id: "noesis.graph_path.solver.v1",
            capability: "path.solve",
            role: "solver",
            schema: NOESIS_GRAPH_PATH_SCHEMA_ID,
            action_schema: None,
            architecture: noesis,
            architecture_revision: "2",
        },
        "path.explore" => ProfileContract {
            id: "noesis.graph_path.explorer.v1",
            capability: "path.explore",
            role: "explorer",
            schema: NOESIS_GRAPH_EXPLORER_SCHEMA_ID,
            action_schema: None,
            architecture: noesis,
            architecture_revision: "2",
        },
        "path.assess" => ProfileContract {
            id: "noesis.graph_path.verifier.v1",
            capability: "path.assess",
            role: "verifier",
            schema: NOESIS_GRAPH_VERIFIER_SCHEMA_ID,
            action_schema: None,
            architecture: noesis,
            architecture_revision: "2",
        },
        "path.critic" => ProfileContract {
            id: "noesis.graph_path.critic.v1",
            capability: "path.critic",
            role: "critic",
            schema: NOESIS_GRAPH_CRITIC_SCHEMA_ID,
            action_schema: None,
            architecture: noesis,
            architecture_revision: "2",
        },
        "praxis.orchestration" => ProfileContract {
            id: "praxis.outcome_orchestration.v1",
            capability: "praxis.orchestration",
            role: "praxis",
            schema: cogfabric_jev_model::praxis_schema::OBSERVATION_SCHEMA_ID,
            action_schema: Some(cogfabric_jev_model::praxis_schema::ACTION_SCHEMA_ID),
            architecture: praxis,
            architecture_revision: "2",
        },
        "maze.executor.dispatch.v1" => ProfileContract {
            id: "praxis.maze4x4.dispatch.v1",
            capability: "maze.executor.dispatch.v1",
            role: "praxis",
            schema: cogfabric_jev_model::praxis_task_schema::OBSERVATION_SCHEMA_ID,
            action_schema: Some(cogfabric_jev_model::praxis_task_schema::ACTION_SCHEMA_ID),
            architecture: praxis,
            architecture_revision: "2",
        },
        "path.executor.dispatch.v1" => ProfileContract {
            id: "praxis.graph_path.dispatch.v1",
            capability: "path.executor.dispatch.v1",
            role: "praxis",
            schema: cogfabric_jev_model::praxis_graph_dispatch_schema::OBSERVATION_SCHEMA_ID,
            action_schema: Some(
                cogfabric_jev_model::praxis_graph_dispatch_schema::ACTION_SCHEMA_ID,
            ),
            architecture: praxis,
            architecture_revision: "2",
        },
        "developer.agent" => ProfileContract {
            id: "developer.joint_episode_agent.v1",
            capability: "developer.agent",
            role: "expert",
            schema: cogfabric_jev_model::joint_developer::INPUT_SCHEMA_ID,
            action_schema: Some(cogfabric_jev_model::joint_developer::OUTPUT_SCHEMA_ID),
            architecture: cogfabric_jev_model::joint_developer::ARCHITECTURE_ID,
            architecture_revision: cogfabric_jev_model::joint_developer::ARCHITECTURE_REVISION,
        },
        _ => return None,
    };
    Some(profile)
}

fn validate_profile_spec(spec: &TrainingJobSpec) -> Result<ProfileContract> {
    spec.validate()?;
    expert_requirements::validate_spec(spec)?;
    let profile = profile_for_capability(&spec.capability).ok_or_else(|| {
        anyhow::anyhow!("No reviewed Expert Factory profile supports this capability")
    })?;
    ensure!(
        spec.capability == profile.capability
            && spec.role == profile.role
            && spec.architecture_id == profile.architecture
            && spec.architecture_revision == profile.architecture_revision,
        "Prepared report drifted from its reviewed Expert Factory profile"
    );
    let task_schema = match spec.trainer_config.as_ref() {
        Some(TrainingJobConfig::NoesisGraphPath { task_schema_id, .. })
        | Some(TrainingJobConfig::NoesisGraphCritic { task_schema_id, .. })
        | Some(TrainingJobConfig::NoesisWaypointPlan { task_schema_id, .. })
        | Some(TrainingJobConfig::NoesisWaypointReflect { task_schema_id, .. }) => {
            Some(task_schema_id.as_str())
        }
        Some(TrainingJobConfig::PraxisMazeDispatch { .. }) => {
            Some(cogfabric_jev_model::praxis_task_schema::OBSERVATION_SCHEMA_ID)
        }
        Some(TrainingJobConfig::PraxisGraphDispatch { .. }) => {
            Some(cogfabric_jev_model::praxis_graph_dispatch_schema::OBSERVATION_SCHEMA_ID)
        }
        Some(TrainingJobConfig::NoesisRoles { .. }) => {
            Some(cogfabric_jev_model::modular_noesis::MODULAR_NOESIS_MAZE4X4_SOLVER_SCHEMA_ID)
        }
        Some(TrainingJobConfig::NoesisSolverCriticPair { .. }) => {
            Some(cogfabric_jev_model::modular_noesis::MODULAR_NOESIS_PAIR_SCHEMA_ID)
        }
        Some(TrainingJobConfig::PraxisOrchestration { .. }) => {
            Some(cogfabric_jev_model::praxis_schema::OBSERVATION_SCHEMA_ID)
        }
        Some(TrainingJobConfig::JointDeveloperEpisodes { .. }) => {
            Some(cogfabric_jev_model::joint_developer::INPUT_SCHEMA_ID)
        }
        Some(TrainingJobConfig::SourceContinuation { .. }) => {
            anyhow::bail!("Source continuation is pretraining, not an Expert Factory profile")
        }
        None => None,
    };
    ensure!(
        task_schema == Some(profile.schema),
        "Prepared report schema does not match the reviewed capability profile"
    );
    Ok(profile)
}

fn collect_values<'a>(value: &'a Value, key: &str, output: &mut Vec<&'a Value>) {
    match value {
        Value::Object(object) => {
            for (name, value) in object {
                if name == key {
                    output.push(value);
                }
                collect_values(value, key, output);
            }
        }
        Value::Array(values) => {
            for value in values {
                collect_values(value, key, output);
            }
        }
        _ => {}
    }
}

fn report_values<'a>(report: &'a Value, keys: &[&str]) -> Vec<&'a Value> {
    let mut values = Vec::new();
    for key in keys {
        collect_values(report, key, &mut values);
    }
    values
}

fn collect_matching_identity_values<'a>(
    value: &'a Value,
    keys: &[&str],
    role: &str,
    seed: u64,
    output: &mut Vec<&'a Value>,
) {
    match value {
        Value::Object(object) => {
            let identity_role = object
                .get("role")
                .or_else(|| object.get("selected_role"))
                .and_then(Value::as_str);
            let identity_seed = object.get("seed").and_then(Value::as_u64);
            if identity_role == Some(role) && identity_seed == Some(seed) {
                for key in keys {
                    if let Some(value) = object.get(*key) {
                        output.push(value);
                    }
                }
            }
            for value in object.values() {
                collect_matching_identity_values(value, keys, role, seed, output);
            }
        }
        Value::Array(values) => {
            for value in values {
                collect_matching_identity_values(value, keys, role, seed, output);
            }
        }
        _ => {}
    }
}

fn require_report_string(
    report: &Value,
    keys: &[&str],
    expected: &str,
    label: &str,
    required: bool,
) -> Result<()> {
    let values = report_values(report, keys);
    ensure!(
        (!required && values.is_empty())
            || (!values.is_empty() && values.iter().all(|value| value.as_str() == Some(expected))),
        "Prepared report {label} does not match the reviewed profile"
    );
    Ok(())
}

fn require_report_number(
    report: &Value,
    keys: &[&str],
    expected: u64,
    label: &str,
    required: bool,
) -> Result<()> {
    let values = report_values(report, keys);
    ensure!(
        (!required && values.is_empty())
            || (!values.is_empty() && values.iter().all(|value| value.as_u64() == Some(expected))),
        "Prepared report {label} does not match the reviewed profile"
    );
    Ok(())
}

fn profile_sample_counts(spec: &TrainingJobSpec) -> Result<(u32, u32, u32, &'static str)> {
    let config = spec
        .trainer_config
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("Prepared profile has no trainer configuration"))?;
    match config {
        TrainingJobConfig::NoesisRoles {
            train_instances,
            validation_instances,
            test_instances,
            ..
        }
        | TrainingJobConfig::NoesisSolverCriticPair {
            train_instances,
            validation_instances,
            test_instances,
            ..
        } => Ok((
            *train_instances,
            *validation_instances,
            *test_instances,
            "instances_per_seed",
        )),
        TrainingJobConfig::NoesisGraphPath {
            train_graphs,
            validation_graphs,
            test_graphs,
            ..
        }
        | TrainingJobConfig::NoesisGraphCritic {
            train_graphs,
            validation_graphs,
            test_graphs,
            ..
        } => Ok((*train_graphs, *validation_graphs, *test_graphs, "graphs")),
        TrainingJobConfig::NoesisWaypointPlan {
            train_mazes,
            validation_mazes,
            test_mazes,
            ..
        }
        | TrainingJobConfig::NoesisWaypointReflect {
            train_mazes,
            validation_mazes,
            test_mazes,
            ..
        } => Ok((*train_mazes, *validation_mazes, *test_mazes, "mazes")),
        TrainingJobConfig::PraxisOrchestration {
            train_episodes,
            validation_episodes,
            test_episodes,
            ..
        } => Ok((
            *train_episodes,
            *validation_episodes,
            *test_episodes,
            "episodes",
        )),
        TrainingJobConfig::PraxisMazeDispatch {
            train_examples,
            validation_examples,
            test_examples,
            ..
        }
        | TrainingJobConfig::PraxisGraphDispatch {
            train_examples,
            validation_examples,
            test_examples,
            ..
        } => Ok((
            *train_examples,
            *validation_examples,
            *test_examples,
            "examples",
        )),
        TrainingJobConfig::JointDeveloperEpisodes {
            train_episodes,
            validation_episodes,
            test_episodes,
            ..
        } => Ok((
            *train_episodes,
            *validation_episodes,
            *test_episodes,
            "episodes",
        )),
        TrainingJobConfig::SourceContinuation { .. } => {
            anyhow::bail!("Source continuation cannot produce an executable expert")
        }
    }
}

fn validate_preparation_report(
    source_report: &[u8],
    spec: &TrainingJobSpec,
    profile: ProfileContract,
) -> Result<()> {
    let report = crate::strict_json::value(source_report, MAX_JOB_RESULT_BYTES)?;
    ensure!(report.is_object(), "Prepared report must be a JSON object");
    require_report_number(&report, &["format_version"], 1, "format version", true)?;
    for (keys, expected, label, required) in [
        (
            &["trainer_id"][..],
            spec.trainer_id.as_str(),
            "trainer identity",
            true,
        ),
        (
            &["trainer_revision"][..],
            spec.trainer_revision.as_str(),
            "trainer revision",
            true,
        ),
        (
            &["architecture_id"][..],
            spec.architecture_id.as_str(),
            "architecture identity",
            true,
        ),
        (
            &["architecture_revision"][..],
            spec.architecture_revision.as_str(),
            "architecture revision",
            false,
        ),
        (&["capability"][..], profile.capability, "capability", false),
    ] {
        require_report_string(&report, keys, expected, label, required)?;
    }
    let report_role = report
        .get("role")
        .or_else(|| report.get("selected_role"))
        .and_then(Value::as_str);
    ensure!(
        report_role == Some(profile.role),
        "Prepared report role does not match the reviewed profile"
    );
    let schema_required = !matches!(profile.capability, "maze.solve")
        && profile.capability != crate::store::noesis_pair_candidates::NOESIS_PAIR_CAPABILITY;
    require_report_string(
        &report,
        &["task_schema_id", "observation_schema_id"],
        profile.schema,
        "task schema",
        schema_required,
    )?;
    if let Some(action_schema) = profile.action_schema {
        require_report_string(
            &report,
            &["action_schema_id"],
            action_schema,
            "action schema",
            true,
        )?;
    }
    let seeds = report_values(&report, &["seed", "seeds"]);
    if !seeds.is_empty() {
        let expected = spec.seed;
        ensure!(
            seeds.iter().all(|value| {
                value.as_u64() == Some(expected)
                    || value.as_array().is_some_and(|values| {
                        values.iter().all(|seed| seed.as_u64() == Some(expected))
                    })
            }),
            "Prepared report seed does not match the reviewed profile"
        );
    }
    for (keys, expected, label) in [
        (
            &["dataset_sha256"][..],
            spec.dataset_sha256.as_str(),
            "dataset hash",
        ),
        (
            &["train_split_sha256", "train_sha256"][..],
            spec.train_split_sha256.as_str(),
            "training split hash",
        ),
        (
            &["validation_split_sha256", "validation_sha256"][..],
            spec.validation_split_sha256.as_str(),
            "validation split hash",
        ),
        (
            &["test_split_sha256", "test_sha256"][..],
            spec.test_split_sha256.as_str(),
            "test split hash",
        ),
    ] {
        let mut identity_values = Vec::new();
        collect_matching_identity_values(
            &report,
            keys,
            profile.role,
            spec.seed,
            &mut identity_values,
        );
        if identity_values.is_empty() {
            require_report_string(&report, keys, expected, label, true)?;
        } else {
            ensure!(
                identity_values
                    .iter()
                    .all(|value| value.as_str() == Some(expected)),
                "Prepared report {label} does not match the reviewed role and seed"
            );
        }
    }
    let (train, validation, test, suffix) = profile_sample_counts(spec)?;
    for (prefix, expected, label) in [
        ("train", train, "training sample count"),
        ("validation", validation, "validation sample count"),
        ("test", test, "test sample count"),
    ] {
        let full = format!("{prefix}_{suffix}");
        let per_seed = format!("{prefix}_{suffix}_per_seed");
        require_report_number(
            &report,
            &[full.as_str(), per_seed.as_str()],
            u64::from(expected),
            label,
            true,
        )?;
    }
    require_report_number(
        &report,
        &["epochs"],
        u64::from(spec.max_epochs),
        "epoch count",
        true,
    )?;
    let parameter_count_required = !matches!(
        spec.trainer_config.as_ref(),
        Some(
            TrainingJobConfig::NoesisRoles { .. }
                | TrainingJobConfig::NoesisSolverCriticPair { .. }
                | TrainingJobConfig::NoesisGraphCritic { .. }
        )
    );
    require_report_number(
        &report,
        &["parameter_count"],
        u64::from(spec.max_trainable_parameters),
        "parameter count",
        parameter_count_required,
    )?;
    for key in ["max_optimizer_updates", "planned_updates"] {
        require_report_number(
            &report,
            &[key],
            u64::from(spec.max_updates),
            "optimizer update count",
            false,
        )?;
    }
    Ok(())
}

/// Resolve a prepared profile against the latest exact gap. This does not
/// create a requirement or training job.
pub fn resolve_proposal(
    store: &Store,
    task_id: &str,
    report: &PreparedExpertProfileReport,
) -> Result<ExpertFactoryProposal> {
    report.validate()?;
    let profile = validate_profile_spec(&report.spec)?;
    let gap = crate::gaps::prepare(store, task_id, profile.capability)?;
    let prepared_report_sha256 = sha256(&report.to_bytes()?);
    Ok(ExpertFactoryProposal {
        format_version: EXPERT_FACTORY_PROFILE_VERSION,
        task_id: task_id.into(),
        gap_event_id: gap.gap_event_id,
        gap_checksum: gap.gap_checksum,
        prepared_report_sha256,
        profile_id: profile.id.into(),
        spec: report.spec.clone(),
        automatic_promotion: false,
        permissions_granted: false,
    })
}

/// Persist an approved proposal as an immutable requirement and runner-gated
/// training job. A fresh exact-gap resolution must still equal the proposal.
pub fn approve_proposal(
    store: &Store,
    proposal: &ExpertFactoryProposal,
    report: &PreparedExpertProfileReport,
    approve: bool,
) -> Result<TrainingJob> {
    if !approve {
        bail!("Persisting an Expert Factory proposal requires explicit approval")
    }
    crate::security::authorize("human-cli", "training.job.manage")?;
    ensure!(
        proposal.format_version == EXPERT_FACTORY_PROFILE_VERSION
            && !proposal.automatic_promotion
            && !proposal.permissions_granted,
        "Expert Factory proposal contains unsupported authority"
    );
    let current = resolve_proposal(store, &proposal.task_id, report)?;
    ensure!(
        current == *proposal,
        "Expert Factory proposal is stale or no longer matches its prepared report"
    );
    let requirement = store.create_expert_requirement_from_gap_exact(
        &proposal.task_id,
        proposal.spec.clone(),
        proposal.gap_event_id,
        &proposal.gap_checksum,
    )?;
    store.create_training_job_from_expert_requirement(&requirement.id)
}

fn is_sha256(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::DirBuilderExt;

    #[test]
    fn resolver_catalog_contains_only_reviewed_gap_task_profiles() {
        let expected = [
            (
                "maze.solve",
                "solver",
                cogfabric_jev_model::modular_noesis::MODULAR_NOESIS_MAZE4X4_SOLVER_SCHEMA_ID,
                None,
            ),
            (
                "waypoint.plan",
                "planner",
                NOESIS_WAYPOINT_PLANNER_SCHEMA_ID,
                None,
            ),
            (
                "waypoint.reflect",
                "reflector",
                NOESIS_WAYPOINT_REFLECTOR_SCHEMA_ID,
                None,
            ),
            (
                crate::store::noesis_pair_candidates::NOESIS_PAIR_CAPABILITY,
                "solver_critic_pair",
                cogfabric_jev_model::modular_noesis::MODULAR_NOESIS_PAIR_SCHEMA_ID,
                None,
            ),
            ("path.solve", "solver", NOESIS_GRAPH_PATH_SCHEMA_ID, None),
            (
                "path.explore",
                "explorer",
                NOESIS_GRAPH_EXPLORER_SCHEMA_ID,
                None,
            ),
            (
                "path.assess",
                "verifier",
                NOESIS_GRAPH_VERIFIER_SCHEMA_ID,
                None,
            ),
            ("path.critic", "critic", NOESIS_GRAPH_CRITIC_SCHEMA_ID, None),
            (
                "praxis.orchestration",
                "praxis",
                cogfabric_jev_model::praxis_schema::OBSERVATION_SCHEMA_ID,
                Some(cogfabric_jev_model::praxis_schema::ACTION_SCHEMA_ID),
            ),
            (
                "maze.executor.dispatch.v1",
                "praxis",
                cogfabric_jev_model::praxis_task_schema::OBSERVATION_SCHEMA_ID,
                Some(cogfabric_jev_model::praxis_task_schema::ACTION_SCHEMA_ID),
            ),
            (
                "path.executor.dispatch.v1",
                "praxis",
                cogfabric_jev_model::praxis_graph_dispatch_schema::OBSERVATION_SCHEMA_ID,
                Some(cogfabric_jev_model::praxis_graph_dispatch_schema::ACTION_SCHEMA_ID),
            ),
        ];
        for (capability, role, schema, action_schema) in expected {
            let profile = profile_for_capability(capability).expect("reviewed profile");
            assert_eq!(profile.capability, capability);
            assert_eq!(profile.role, role);
            assert_eq!(profile.schema, schema);
            assert_eq!(profile.action_schema, action_schema);
        }
        assert!(profile_for_capability("shell.exec").is_none());
        assert!(profile_for_capability("rust.async.s1").is_none());
    }

    #[test]
    fn unsupported_role_and_profile_drift_fail_closed() {
        let mut spec = test_specs::graph_solver();
        spec.role = "critic".into();
        assert!(validate_profile_spec(&spec).is_err());

        let mut spec = test_specs::graph_solver();
        spec.architecture_revision = "3".into();
        assert!(validate_profile_spec(&spec).is_err());

        let mut spec = test_specs::graph_solver();
        spec.trainer_id = "unreviewed.trainer".into();
        assert!(validate_profile_spec(&spec).is_err());

        let mut spec = test_specs::graph_solver();
        spec.capability = "path.explore".into();
        assert!(validate_profile_spec(&spec).is_err());
    }

    #[test]
    fn prepared_report_version_and_source_digest_are_checked() {
        let mut report = PreparedExpertProfileReport {
            format_version: EXPERT_FACTORY_PROFILE_VERSION,
            source_report_sha256: sha256(b"prepared graph report"),
            spec: test_specs::graph_solver(),
        };
        report.validate().unwrap();
        report.format_version += 1;
        assert!(report.validate().is_err());
        report.format_version = EXPERT_FACTORY_PROFILE_VERSION;
        report.source_report_sha256 = "invalid".into();
        assert!(report.validate().is_err());
    }

    #[test]
    fn report_must_match_the_exact_current_gap_and_stale_proposals_are_rejected() {
        let root =
            std::env::temp_dir().join(format!("expert-factory-proposal-{}", uuid::Uuid::new_v4()));
        std::fs::DirBuilder::new()
            .mode(0o700)
            .recursive(true)
            .create(&root)
            .unwrap();
        let store = Store::open(&root.join("fabric.sqlite3")).unwrap();
        let task = store
            .create_task("Find a graph-path Solver", "standard")
            .unwrap();
        store
            .event(
                &task,
                "capability_gap",
                "praxis",
                serde_json::json!({"missing":["path.solve"]}),
            )
            .unwrap();
        let report = test_specs::prepared_graph_report();
        let proposal = resolve_proposal(&store, &task, &report).unwrap();
        assert_eq!(proposal.profile_id, "noesis.graph_path.solver.v1");
        assert!(!proposal.automatic_promotion);
        assert!(!proposal.permissions_granted);

        assert!(approve_proposal(&store, &proposal, &report, false).is_err());
        assert!(store.expert_requirements(None, 8).unwrap().is_empty());

        store
            .event(
                &task,
                "capability_gap",
                "praxis",
                serde_json::json!({"missing":["path.solve"]}),
            )
            .unwrap();
        assert!(store
            .create_expert_requirement_from_gap_exact(
                &task,
                proposal.spec.clone(),
                proposal.gap_event_id,
                &proposal.gap_checksum,
            )
            .is_err());
        assert!(approve_proposal(&store, &proposal, &report, true).is_err());
        assert!(store.expert_requirements(None, 8).unwrap().is_empty());

        let runner_root = root.join("training-runners");
        std::fs::DirBuilder::new()
            .mode(0o700)
            .create(&runner_root)
            .unwrap();
        store
            .register_training_runner(
                &report.spec.trainer_id,
                &report.spec.trainer_revision,
                b"\x7fELF-reviewed-graph-solver-runner",
                &runner_root,
            )
            .unwrap();
        let current = resolve_proposal(&store, &task, &report).unwrap();
        let job = approve_proposal(&store, &current, &report, true).unwrap();
        assert_eq!(job.spec.capability, "path.solve");
        assert_eq!(job.spec.role, "solver");
        assert_eq!(
            job.state,
            crate::store::training_jobs::TrainingJobState::Queued
        );
        assert_eq!(store.expert_requirements(None, 8).unwrap().len(), 1);
        drop(store);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn report_capability_mismatch_cannot_create_a_proposal() {
        let root =
            std::env::temp_dir().join(format!("expert-factory-mismatch-{}", uuid::Uuid::new_v4()));
        std::fs::DirBuilder::new()
            .mode(0o700)
            .recursive(true)
            .create(&root)
            .unwrap();
        let store = Store::open(&root.join("fabric.sqlite3")).unwrap();
        let task = store
            .create_task("Find a graph-path Solver", "standard")
            .unwrap();
        store
            .event(
                &task,
                "capability_gap",
                "praxis",
                serde_json::json!({"missing":["maze.solve"]}),
            )
            .unwrap();
        let report = test_specs::prepared_graph_report();
        assert!(resolve_proposal(&store, &task, &report).is_err());
        drop(store);
        std::fs::remove_dir_all(root).unwrap();
    }

    mod test_specs {
        use super::*;
        use crate::store::training_jobs::{
            NOESIS_GRAPH_PATH_PARAMETER_COUNT, NOESIS_GRAPH_PATH_SCHEMA_ID,
            NOESIS_GRAPH_PATH_TRAINER_ID, NOESIS_GRAPH_PATH_TRAINER_REVISION,
        };

        pub fn graph_solver() -> TrainingJobSpec {
            TrainingJobSpec {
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
                dataset_sha256: sha256(b"dataset"),
                train_split_sha256: sha256(b"train"),
                validation_split_sha256: sha256(b"validation"),
                test_split_sha256: sha256(b"test"),
                source: "fixture".into(),
                license: "CC0".into(),
                seed: 1,
                max_epochs: 2,
                max_updates: 16,
                max_trainable_parameters: NOESIS_GRAPH_PATH_PARAMETER_COUNT,
                max_wall_seconds: 300,
                max_cuda_vram_bytes: 0,
            }
        }

        pub fn graph_solver_preparation_bytes(spec: &TrainingJobSpec) -> Vec<u8> {
            serde_json::to_vec(&serde_json::json!({
                "format_version":1,
                "trainer_id":spec.trainer_id,
                "trainer_revision":spec.trainer_revision,
                "architecture_id":spec.architecture_id,
                "architecture_revision":spec.architecture_revision,
                "task_schema_id":NOESIS_GRAPH_PATH_SCHEMA_ID,
                "role":"solver",
                "capability":"path.solve",
                "seed":spec.seed,
                "train_graphs":8,
                "validation_graphs":4,
                "test_graphs":4,
                "epochs":2,
                "max_optimizer_updates":16,
                "parameter_count":NOESIS_GRAPH_PATH_PARAMETER_COUNT,
                "dataset":{
                    "seed":spec.seed,
                    "train_graphs":8,
                    "validation_graphs":4,
                    "test_graphs":4,
                    "train_sha256":spec.train_split_sha256,
                    "validation_sha256":spec.validation_split_sha256,
                    "test_sha256":spec.test_split_sha256,
                    "dataset_sha256":spec.dataset_sha256
                }
            }))
            .unwrap()
        }

        pub fn prepared_graph_report() -> PreparedExpertProfileReport {
            let spec = graph_solver();
            let source = graph_solver_preparation_bytes(&spec);
            PreparedExpertProfileReport::from_validated_preparation(spec, &source).unwrap()
        }
    }

    #[test]
    fn prepared_report_must_match_profile_and_split_pins() {
        let spec = test_specs::graph_solver();
        let bytes = test_specs::graph_solver_preparation_bytes(&spec);
        PreparedExpertProfileReport::from_validated_preparation(spec.clone(), &bytes).unwrap();

        let mut mismatched: Value = serde_json::from_slice(&bytes).unwrap();
        mismatched["trainer_id"] = Value::String("unreviewed.trainer".into());
        let mismatched = serde_json::to_vec(&mismatched).unwrap();
        assert!(
            PreparedExpertProfileReport::from_validated_preparation(spec.clone(), &mismatched)
                .is_err()
        );

        let mut mismatched: Value = serde_json::from_slice(&bytes).unwrap();
        mismatched["dataset"]["train_sha256"] = Value::String("e".repeat(64));
        let mismatched = serde_json::to_vec(&mismatched).unwrap();
        assert!(
            PreparedExpertProfileReport::from_validated_preparation(spec, &mismatched).is_err()
        );
    }
}
