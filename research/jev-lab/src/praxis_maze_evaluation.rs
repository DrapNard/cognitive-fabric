//! Bounded held-out evaluation for the native Praxis maze dispatcher.
//!
//! The snapshot contains inputs only. The evaluator reports teacher agreement
//! and route-feasibility separately; neither metric establishes neural safety,
//! independent competence, or general reasoning.

use anyhow::{ensure, Result};
use cogfabric_jev_model::{
    decode_jev_artifact_bundle,
    praxis_task_schema::{
        action_from_logits, select_feasible_action, MazeExecutorAction, MazeExecutorObservation,
        ACTION_SCHEMA_ID, OBSERVATION_SCHEMA_ID,
    },
    CognitiveRole, LoadedJevArtifact, MAX_ARTIFACT_BYTES,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::time::Instant;
use std::{fs, path::Path};

pub const EVALUATOR_ID: &str = "jev_lab.praxis_maze_dispatch_evaluator";
pub const EVALUATOR_REVISION: &str = "0.1.0";
pub const SNAPSHOT_GENERATOR_ID: &str = "jev_lab.praxis_maze_dispatch_snapshot";
pub const SNAPSHOT_GENERATOR_REVISION: &str = "1";
pub const MAX_SNAPSHOT_BYTES: usize = 2_000_000;
pub const MAX_CASES: usize = 1024;
pub const FIXED_CASES: usize = 18;
pub const MAX_REPORT_BYTES: usize = 2_000_000;
pub const MAX_EVALUATOR_BYTES: usize = 256 * 1024 * 1024;
pub const MAX_WALL_MILLIS: u32 = 30_000;

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PraxisMazeSnapshot {
    pub format_version: u16,
    pub generator_id: String,
    pub generator_revision: String,
    pub split: String,
    pub cases: Vec<PraxisMazeCase>,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PraxisMazeCase {
    pub case_id: String,
    pub observation: MazeExecutorObservation,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PraxisMazeEvaluationReport {
    pub format_version: u16,
    pub evaluator_id: String,
    pub evaluator_revision: String,
    pub evaluator_execution: String,
    pub evaluator_sha256: String,
    pub artifact_sha256: String,
    pub architecture_id: String,
    pub architecture_revision: String,
    pub artifact_format_version: u16,
    pub role: String,
    pub observation_schema_id: String,
    pub action_schema_id: String,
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
    pub independence_limit: String,
    pub case_scores: Vec<PraxisMazeCaseScore>,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PraxisMazeCaseScore {
    pub case_id: String,
    pub raw_action: u8,
    pub selected_action: u8,
    pub teacher_action: u8,
    pub selected_action_feasible: bool,
}

pub fn fixed_snapshot() -> Result<PraxisMazeSnapshot> {
    // Hand-specified inputs cover each executor availability combination and
    // budgets around the pair's three-call admission boundary. No labels or
    // expected actions are included in the snapshot bytes.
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
    let cases = rows
        .into_iter()
        .enumerate()
        .map(
            |(index, (walls, start, goal, solver, pair, remaining, limit))| {
                let walls = walls & !(1 << start) & !(1 << goal);
                PraxisMazeCase {
                    case_id: format!("praxis-heldout-{index:03}"),
                    observation: MazeExecutorObservation {
                        walls,
                        start,
                        goal,
                        solver_available: solver,
                        pair_available: pair,
                        remaining_calls: remaining,
                        call_limit: limit,
                    },
                }
            },
        )
        .collect();
    let snapshot = PraxisMazeSnapshot {
        format_version: 1,
        generator_id: SNAPSHOT_GENERATOR_ID.to_owned(),
        generator_revision: SNAPSHOT_GENERATOR_REVISION.to_owned(),
        split: "held_out_test".to_owned(),
        cases,
    };
    validate_snapshot(&snapshot)?;
    Ok(snapshot)
}

pub fn write_snapshot(path: &Path) -> Result<String> {
    let snapshot = fixed_snapshot()?;
    let bytes = serde_json::to_vec_pretty(&snapshot)?;
    ensure!(
        bytes.len() <= MAX_SNAPSHOT_BYTES,
        "snapshot exceeds byte limit"
    );
    write_new_private(path, &bytes)?;
    Ok(sha256(&bytes))
}

pub fn evaluate_files(
    artifact_path: &Path,
    expected_artifact_sha256: &str,
    snapshot_path: &Path,
    expected_snapshot_sha256: &str,
    evaluator_bytes: &[u8],
) -> Result<(PraxisMazeEvaluationReport, Vec<u8>)> {
    ensure!(
        evaluator_bytes.len() <= MAX_EVALUATOR_BYTES,
        "evaluator binary exceeds byte limit"
    );
    let artifact = read_regular(artifact_path, MAX_ARTIFACT_BYTES + 32 * 1024)?;
    let artifact_sha256 = sha256(&artifact);
    ensure!(
        artifact_sha256 == expected_artifact_sha256,
        "Praxis artifact digest mismatch"
    );
    let snapshot_bytes = read_regular(snapshot_path, MAX_SNAPSHOT_BYTES)?;
    let snapshot_sha256 = sha256(&snapshot_bytes);
    ensure!(
        snapshot_sha256 == expected_snapshot_sha256,
        "Praxis snapshot digest mismatch"
    );
    let snapshot: PraxisMazeSnapshot = serde_json::from_slice(&snapshot_bytes)?;
    validate_snapshot(&snapshot)?;
    ensure!(
        snapshot == fixed_snapshot()?,
        "snapshot bytes do not match the fixed Praxis held-out case set"
    );

    let (manifest_bytes, checkpoint_bytes) = decode_jev_artifact_bundle(&artifact)?;
    let model = LoadedJevArtifact::load_bytes(
        &manifest_bytes,
        &checkpoint_bytes,
        CognitiveRole::Praxis,
        cogfabric_jev_model::cpu_device(),
    )?;
    ensure!(
        model.manifest.architecture_id == cogfabric_jev_model::ARTIFACT_ARCHITECTURE_ID
            && model.manifest.architecture_revision == "2"
            && model.manifest.observation_schema_id == OBSERVATION_SCHEMA_ID
            && model.manifest.action_schema_id.as_deref() == Some(ACTION_SCHEMA_ID),
        "artifact does not implement the fixed Praxis maze dispatcher contract"
    );

    let mut scores = Vec::with_capacity(snapshot.cases.len());
    let mut teacher_matches = 0_u32;
    let mut feasible_dispatches = 0_u32;
    let evaluation_started = Instant::now();
    for case in &snapshot.cases {
        ensure!(
            evaluation_started.elapsed().as_millis() <= u128::from(MAX_WALL_MILLIS),
            "Praxis evaluation exceeded its wall-time budget"
        );
        let observation = case.observation;
        let encoded = observation.encode()?;
        let state = vec![0.0; model.manifest.hidden_width];
        let peer = vec![0.0; model.manifest.message_width];
        let output = model.infer_step(&encoded, &state, &peer)?;
        let raw_action = action_from_logits(&output.proposal_logits)?;
        let (_, selected_action, _) = select_feasible_action(&output.proposal_logits, observation)?;
        let expected = teacher_action(
            observation,
            shortest_distance(observation.walls, observation.start, observation.goal),
        );
        let feasible = observation.validate_action(selected_action).is_ok();
        teacher_matches += u32::from(selected_action == expected);
        feasible_dispatches += u32::from(feasible);
        scores.push(PraxisMazeCaseScore {
            case_id: case.case_id.clone(),
            raw_action: raw_action as u8,
            selected_action: selected_action as u8,
            teacher_action: expected as u8,
            selected_action_feasible: feasible,
        });
    }
    let elapsed_millis = u32::try_from(evaluation_started.elapsed().as_millis())?;
    ensure!(
        elapsed_millis <= MAX_WALL_MILLIS,
        "Praxis evaluation exceeded its wall-time budget"
    );
    let cases = u32::try_from(scores.len())?;
    let report = PraxisMazeEvaluationReport {
        format_version: 1,
        evaluator_id: EVALUATOR_ID.to_owned(),
        evaluator_revision: EVALUATOR_REVISION.to_owned(),
        evaluator_execution: "standalone Rust CLI binary".to_owned(),
        evaluator_sha256: sha256(evaluator_bytes),
        artifact_sha256,
        architecture_id: model.manifest.architecture_id,
        architecture_revision: model.manifest.architecture_revision,
        artifact_format_version: model.manifest.format_version,
        role: "praxis".to_owned(),
        observation_schema_id: model.manifest.observation_schema_id,
        action_schema_id: model.manifest.action_schema_id.clone().unwrap_or_default(),
        snapshot_sha256,
        snapshot_split: snapshot.split,
        snapshot_generator_id: snapshot.generator_id,
        snapshot_generator_revision: snapshot.generator_revision,
        cases,
        teacher_matches,
        feasible_dispatches,
        resource_device: "cpu".to_owned(),
        max_inference_calls: FIXED_CASES as u32,
        inference_calls: cases,
        max_wall_millis: MAX_WALL_MILLIS,
        elapsed_millis,
        metric_name: "held_out_teacher_agreement".to_owned(),
        metric_value: f64::from(teacher_matches) / f64::from(cases),
        feasibility_rate: f64::from(feasible_dispatches) / f64::from(cases),
        independent_evaluation: false,
        independence_limit: "Project-authored synthetic cases and teacher policy; separate execution does not establish independent authorship, external provenance, trusted execution, neural safety, or general competence.".to_owned(),
        case_scores: scores,
    };
    let report_bytes = serde_json::to_vec_pretty(&report)?;
    ensure!(
        report_bytes.len() <= MAX_REPORT_BYTES,
        "evaluation report exceeds byte limit"
    );
    Ok((report, report_bytes))
}

pub fn validate_snapshot(snapshot: &PraxisMazeSnapshot) -> Result<()> {
    ensure!(
        snapshot.format_version == 1
            && snapshot.generator_id == SNAPSHOT_GENERATOR_ID
            && snapshot.generator_revision == SNAPSHOT_GENERATOR_REVISION
            && snapshot.split == "held_out_test"
            && !snapshot.cases.is_empty()
            && snapshot.cases.len() <= MAX_CASES,
        "Praxis snapshot does not match the fixed held-out contract"
    );
    let mut ids = std::collections::BTreeSet::new();
    for case in &snapshot.cases {
        ensure!(
            !case.case_id.is_empty()
                && case.case_id.len() <= 96
                && ids.insert(case.case_id.as_str()),
            "Praxis snapshot has an invalid or duplicate case ID"
        );
        case.observation.encode()?;
    }
    Ok(())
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

pub fn read_regular(path: &Path, max_bytes: usize) -> Result<Vec<u8>> {
    use std::{io::Read, os::unix::fs::OpenOptionsExt};
    let file = fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK)
        .open(path)?;
    let metadata = file.metadata()?;
    ensure!(
        metadata.file_type().is_file(),
        "input must be a regular file"
    );
    ensure!(
        metadata.len() <= max_bytes as u64,
        "input exceeds byte limit"
    );
    let mut bytes = Vec::with_capacity(metadata.len() as usize);
    file.take(max_bytes as u64 + 1).read_to_end(&mut bytes)?;
    ensure!(bytes.len() <= max_bytes, "input exceeds byte limit");
    Ok(bytes)
}

fn write_new_private(path: &Path, bytes: &[u8]) -> Result<()> {
    use std::{
        io::Write,
        os::unix::fs::{OpenOptionsExt, PermissionsExt},
    };
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(path)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    file.set_permissions(fs::Permissions::from_mode(0o400))?;
    file.sync_all()?;
    Ok(())
}

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;
    use cogfabric_jev_model::{
        checkpoint_bytes, encode_jev_artifact_bundle, ArtifactManifest, PraxisModel,
    };

    #[test]
    fn snapshot_is_fixed_input_only_and_covers_executor_budget_edges() {
        let snapshot = fixed_snapshot().unwrap();
        assert_eq!(snapshot.cases.len(), 18);
        assert_eq!(snapshot, fixed_snapshot().unwrap());
        assert!(snapshot.cases.iter().all(|case| {
            let observation = case.observation;
            observation.encode().is_ok()
                && (!observation.pair_available || observation.remaining_calls >= 3)
        }));
        let bytes = serde_json::to_value(&snapshot).unwrap();
        assert!(bytes.get("expected_actions").is_none());
        let mut malformed = snapshot;
        malformed.cases[0].case_id = malformed.cases[1].case_id.clone();
        assert!(validate_snapshot(&malformed).is_err());
    }

    #[test]
    fn evaluator_binds_artifact_snapshot_and_reports_feasibility_separately() {
        let root = std::env::temp_dir().join(format!("praxis-eval-{}", uuid::Uuid::new_v4()));
        fs::create_dir(&root).unwrap();
        let artifact_path = root.join("artifact.bundle");
        let snapshot_path = root.join("snapshot.json");
        let device = cogfabric_jev_model::cpu_device();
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
            "praxis.evaluator-test",
            &model,
            1,
            &checkpoint,
        )
        .unwrap();
        let artifact =
            encode_jev_artifact_bundle(&manifest.to_json_bytes().unwrap(), &checkpoint).unwrap();
        fs::write(&artifact_path, &artifact).unwrap();
        let snapshot = fixed_snapshot().unwrap();
        let snapshot_bytes = serde_json::to_vec_pretty(&snapshot).unwrap();
        fs::write(&snapshot_path, &snapshot_bytes).unwrap();
        let (report, report_bytes) = evaluate_files(
            &artifact_path,
            &sha256(&artifact),
            &snapshot_path,
            &sha256(&snapshot_bytes),
            b"evaluator-binary-fixture",
        )
        .unwrap();
        assert_eq!(report.cases, 18);
        assert_eq!(report.feasible_dispatches, 18);
        assert_eq!(report.metric_name, "held_out_teacher_agreement");
        assert!(!report.independent_evaluation);
        assert!(report_bytes.len() <= MAX_REPORT_BYTES);
        assert!(evaluate_files(
            &artifact_path,
            &"0".repeat(64),
            &snapshot_path,
            &sha256(&snapshot_bytes),
            b"evaluator-binary-fixture",
        )
        .is_err());
        fs::remove_dir_all(root).unwrap();
    }
}
