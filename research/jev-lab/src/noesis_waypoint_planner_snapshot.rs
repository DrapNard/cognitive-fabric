//! Input-only held-out snapshots and supervised evaluation for the native
//! ordered-waypoint Planner.

use anyhow::{ensure, Result};
use cogfabric_jev_model::{
    modular_noesis::{
        decode_artifact_bundle, LoadedModularNoesis, NoesisMechanism,
        MODULAR_NOESIS_ARCHITECTURE_ID, MODULAR_NOESIS_ARTIFACT_VERSION,
    },
    waypoint6x6_schema::{
        Waypoint6x6Task, WAYPOINT6X6_CANDIDATE_WIDTH, WAYPOINT6X6_CELLS, WAYPOINT6X6_HIDDEN_WIDTH,
        WAYPOINT6X6_MAX_ROUTE_STEPS, WAYPOINT6X6_MESSAGE_WIDTH, WAYPOINT6X6_OBSERVATION_WIDTH,
        WAYPOINT6X6_OUTPUT_WIDTH, WAYPOINT6X6_PLANNER_SCHEMA_ID,
    },
    MAX_ARTIFACT_BYTES,
};
use rand_chacha::ChaCha8Rng;
use rand_core::{RngCore, SeedableRng};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeSet,
    fs,
    io::{Read, Write},
    os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt},
    path::Path,
};

pub const FORMAT_VERSION: u16 = 1;
pub const GENERATOR_ID: &str = "jev_lab.noesis_waypoint_planner_snapshot";
pub const GENERATOR_REVISION: &str = "1";
pub const EVALUATOR_ID: &str = "jev_lab.noesis_waypoint_planner_evaluator";
pub const EVALUATOR_REVISION: &str = env!("CARGO_PKG_VERSION");
pub const HELD_OUT_SPLIT: &str = "held_out_test";
pub const REASONING_STEPS: usize = 3;
pub const MIN_CASES: usize = 3;
pub const MAX_CASES: usize = 2_000;
pub const MAX_SNAPSHOT_BYTES: usize = 4_000_000;
const MAX_EVALUATOR_BYTES: usize = 512_000_000;

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PlannerCase {
    pub case_id: String,
    /// Only task inputs are serialized; no reference route or success label.
    pub task: Waypoint6x6Task,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PlannerSnapshot {
    pub format_version: u16,
    pub generator_id: String,
    pub generator_revision: String,
    pub split: String,
    pub seed: u64,
    pub cases: Vec<PlannerCase>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CaseScore {
    pub case_id: String,
    pub completed_ordered_route: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct EvaluationReport {
    pub format_version: u16,
    pub evaluator_id: String,
    pub evaluator_revision: String,
    pub evaluator_sha256: String,
    pub evaluator_execution: String,
    pub artifact_sha256: String,
    pub architecture_id: String,
    pub architecture_revision: String,
    pub artifact_format_version: u16,
    pub role: String,
    pub snapshot_sha256: String,
    pub snapshot_split: String,
    pub snapshot_generator_id: String,
    pub snapshot_generator_revision: String,
    pub cases: usize,
    pub successes: usize,
    pub metric_name: String,
    pub metric_value: f64,
    pub inference_steps: usize,
    pub independent_evaluation: bool,
    pub independence_limit: String,
    pub case_scores: Vec<CaseScore>,
}

pub fn generate_snapshot(seed: u64, count: usize) -> Result<PlannerSnapshot> {
    ensure!(
        (MIN_CASES..=MAX_CASES).contains(&count),
        "Planner snapshot case count is outside supported bounds"
    );
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut cases = Vec::with_capacity(count);
    for index in 0..count {
        cases.push(make_case(index, &mut rng)?);
    }
    let snapshot = PlannerSnapshot {
        format_version: FORMAT_VERSION,
        generator_id: GENERATOR_ID.into(),
        generator_revision: GENERATOR_REVISION.into(),
        split: HELD_OUT_SPLIT.into(),
        seed,
        cases,
    };
    snapshot.validate()?;
    Ok(snapshot)
}

fn make_case(index: usize, rng: &mut ChaCha8Rng) -> Result<PlannerCase> {
    for _ in 0..20_000 {
        let walls = (0..WAYPOINT6X6_CELLS)
            .map(|_| rng.next_u32().is_multiple_of(5))
            .collect::<Vec<_>>();
        let start = rng.next_u32() as usize % WAYPOINT6X6_CELLS;
        let goal = rng.next_u32() as usize % WAYPOINT6X6_CELLS;
        if start == goal || walls[start] || walls[goal] {
            continue;
        }
        let Some(route) = shortest_route(&walls, start, goal) else {
            continue;
        };
        if route.len() < 7 {
            continue;
        }
        let task = Waypoint6x6Task {
            walls,
            start,
            waypoint_a: route[route.len() / 3],
            waypoint_b: route[2 * route.len() / 3],
            goal,
        };
        if task.validate().is_ok() {
            return Ok(PlannerCase {
                case_id: format!("waypoint-planner-{index:05}"),
                task,
            });
        }
    }
    anyhow::bail!("Unable to generate a bounded ordered-waypoint case")
}

fn shortest_route(walls: &[bool], start: usize, goal: usize) -> Option<Vec<usize>> {
    let mut parent = [usize::MAX; WAYPOINT6X6_CELLS];
    let mut queue = std::collections::VecDeque::from([start]);
    parent[start] = start;
    while let Some(cell) = queue.pop_front() {
        if cell == goal {
            break;
        }
        for next in neighbors(cell) {
            if !walls[next] && parent[next] == usize::MAX {
                parent[next] = cell;
                queue.push_back(next);
            }
        }
    }
    if parent[goal] == usize::MAX {
        return None;
    }
    let mut route = vec![goal];
    let mut cell = goal;
    while cell != start {
        cell = parent[cell];
        route.push(cell);
    }
    route.reverse();
    Some(route)
}

impl PlannerSnapshot {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.format_version == FORMAT_VERSION
                && self.generator_id == GENERATOR_ID
                && self.generator_revision == GENERATOR_REVISION
                && self.split == HELD_OUT_SPLIT,
            "Unsupported waypoint Planner snapshot contract"
        );
        ensure!(
            (MIN_CASES..=MAX_CASES).contains(&self.cases.len()),
            "Planner snapshot case count is outside supported bounds"
        );
        let mut ids = BTreeSet::new();
        for case in &self.cases {
            ensure!(
                !case.case_id.is_empty()
                    && case.case_id.len() <= 64
                    && case
                        .case_id
                        .bytes()
                        .all(|byte| { byte.is_ascii_alphanumeric() || b"._-".contains(&byte) })
                    && ids.insert(case.case_id.as_str()),
                "Invalid or duplicate Planner case identity"
            );
            case.task.validate()?;
        }
        Ok(())
    }

    pub fn to_json_bytes(&self) -> Result<Vec<u8>> {
        self.validate()?;
        let bytes = serde_json::to_vec_pretty(self)?;
        ensure!(
            bytes.len() <= MAX_SNAPSHOT_BYTES,
            "Planner snapshot exceeds byte limit"
        );
        Ok(bytes)
    }
}

pub fn evaluate_bundle(
    snapshot: &PlannerSnapshot,
    snapshot_sha256: &str,
    artifact_bundle: &[u8],
    artifact_sha256: &str,
    evaluator_sha256: &str,
) -> Result<EvaluationReport> {
    snapshot.validate()?;
    ensure!(
        is_sha256(snapshot_sha256)
            && sha256(&snapshot.to_json_bytes()?) == snapshot_sha256
            && is_sha256(artifact_sha256)
            && is_sha256(evaluator_sha256)
            && sha256(artifact_bundle) == artifact_sha256
            && artifact_bundle.len() <= MAX_ARTIFACT_BYTES + 32 * 1024,
        "Evaluator artifact or identity hash is invalid"
    );
    let (manifest_bytes, checkpoint_bytes) = decode_artifact_bundle(artifact_bundle)?;
    let loaded = LoadedModularNoesis::load_bytes_flex(&manifest_bytes, &checkpoint_bytes)?;
    let dimensions = loaded.dimensions();
    ensure!(
        loaded.mechanism() == NoesisMechanism::Planner
            && loaded.manifest.architecture_id == MODULAR_NOESIS_ARCHITECTURE_ID
            && loaded.manifest.format_version == MODULAR_NOESIS_ARTIFACT_VERSION
            && loaded.manifest.task_schema_id.as_deref() == Some(WAYPOINT6X6_PLANNER_SCHEMA_ID)
            && dimensions.observation_width == WAYPOINT6X6_OBSERVATION_WIDTH
            && dimensions.candidate_width == WAYPOINT6X6_CANDIDATE_WIDTH
            && dimensions.hidden_width == WAYPOINT6X6_HIDDEN_WIDTH
            && dimensions.message_width == WAYPOINT6X6_MESSAGE_WIDTH
            && dimensions.output_width == WAYPOINT6X6_OUTPUT_WIDTH,
        "Artifact does not match the fixed waypoint Planner evaluator contract"
    );
    let mut scores = Vec::with_capacity(snapshot.cases.len());
    for case in &snapshot.cases {
        scores.push(CaseScore {
            case_id: case.case_id.clone(),
            completed_ordered_route: evaluate_case(&loaded, &case.task)?,
        });
    }
    let successes = scores
        .iter()
        .filter(|score| score.completed_ordered_route)
        .count();
    Ok(EvaluationReport {
        format_version: 1,
        evaluator_id: EVALUATOR_ID.into(),
        evaluator_revision: EVALUATOR_REVISION.into(),
        evaluator_sha256: evaluator_sha256.into(),
        evaluator_execution: "standalone Rust CLI binary".into(),
        artifact_sha256: artifact_sha256.into(),
        architecture_id: loaded.manifest.architecture_id.clone(),
        architecture_revision: "2".into(),
        artifact_format_version: loaded.manifest.format_version,
        role: "planner".into(),
        snapshot_sha256: snapshot_sha256.into(),
        snapshot_split: snapshot.split.clone(),
        snapshot_generator_id: snapshot.generator_id.clone(),
        snapshot_generator_revision: snapshot.generator_revision.clone(),
        cases: scores.len(),
        successes,
        metric_name: "planner_complete_ordered_route_rate".into(),
        metric_value: successes as f64 / scores.len() as f64,
        inference_steps: REASONING_STEPS,
        independent_evaluation: false,
        independence_limit: "Separate process, fresh input-only mazes and a Rust route checker do not establish external data-source or semantic independence or useful learned competence; this is not a neural safety evaluation.".into(),
        case_scores: scores,
    })
}

fn evaluate_case(model: &LoadedModularNoesis, task: &Waypoint6x6Task) -> Result<bool> {
    let entities = (0..WAYPOINT6X6_CELLS)
        .map(|cell| format!("cell-{cell}"))
        .collect();
    let mut state = model.initialize_state(entities)?;
    let mut current = task.start;
    let mut stage = 0;
    let mut route = vec![current];
    let mut visited = BTreeSet::from([current]);
    for _ in 0..WAYPOINT6X6_MAX_ROUTE_STEPS {
        let (input, relation) = task.model_input(current, stage)?;
        let output = model.infer_bounded(
            &relation,
            &[0.0; WAYPOINT6X6_MESSAGE_WIDTH],
            &input,
            state,
            REASONING_STEPS,
            1.0,
        )?;
        state = output.state;
        let start = current * WAYPOINT6X6_OUTPUT_WIDTH;
        let logits = &output.candidate_logits[start..start + WAYPOINT6X6_OUTPUT_WIDTH];
        let action = best_legal_action(task, current, logits);
        if action == 4 {
            break;
        }
        let Some(next) = apply_move(task, current, action) else {
            break;
        };
        if !visited.insert(next) {
            break;
        }
        current = next;
        route.push(current);
        if stage == 0 && current == task.waypoint_a {
            stage = 1;
        } else if stage == 1 && current == task.waypoint_b {
            stage = 2;
        }
        if current == task.goal {
            break;
        }
    }
    Ok(task.verify_route(&route).is_ok())
}

fn best_legal_action(task: &Waypoint6x6Task, cell: usize, logits: &[f32]) -> usize {
    let mut best = 4;
    let mut best_value = f32::NEG_INFINITY;
    for (action, value) in logits.iter().copied().enumerate() {
        let legal = if action == 4 {
            cell == task.goal
        } else {
            apply_move(task, cell, action).is_some()
        };
        if legal && value > best_value {
            best = action;
            best_value = value;
        }
    }
    best
}

fn apply_move(task: &Waypoint6x6Task, cell: usize, action: usize) -> Option<usize> {
    let row = cell / 6;
    let col = cell % 6;
    let next = match action {
        0 if row > 0 => cell - 6,
        1 if col < 5 => cell + 1,
        2 if row < 5 => cell + 6,
        3 if col > 0 => cell - 1,
        _ => return None,
    };
    (!task.walls[next]).then_some(next)
}

fn neighbors(cell: usize) -> impl Iterator<Item = usize> {
    let row = cell / 6;
    let col = cell % 6;
    [
        (row > 0).then_some(cell.wrapping_sub(6)),
        (col < 5).then_some(cell + 1),
        (row < 5).then_some(cell + 6),
        (col > 0).then_some(cell.wrapping_sub(1)),
    ]
    .into_iter()
    .flatten()
}

pub fn evaluator_binary_sha256() -> Result<String> {
    let executable = std::env::current_exe()?;
    Ok(sha256(&read_regular_file(
        &executable,
        MAX_EVALUATOR_BYTES,
    )?))
}

pub fn read_snapshot(path: &Path) -> Result<(PlannerSnapshot, Vec<u8>, String)> {
    let bytes = read_regular_file(path, MAX_SNAPSHOT_BYTES)?;
    let snapshot: PlannerSnapshot = serde_json::from_slice(&bytes)?;
    snapshot.validate()?;
    let digest = sha256(&bytes);
    Ok((snapshot, bytes, digest))
}

pub fn write_new_snapshot(path: &Path, snapshot: &PlannerSnapshot) -> Result<(u64, String)> {
    let bytes = snapshot.to_json_bytes()?;
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(path)?;
    file.write_all(&bytes)?;
    file.sync_all()?;
    file.set_permissions(fs::Permissions::from_mode(0o400))?;
    file.sync_all()?;
    Ok((bytes.len() as u64, sha256(&bytes)))
}

pub fn read_regular_file(path: &Path, maximum: usize) -> Result<Vec<u8>> {
    let mut file = fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK)
        .open(path)?;
    let before = file.metadata()?;
    ensure!(before.is_file(), "Input must be a regular file");
    ensure!(
        before.len() <= maximum as u64,
        "Input exceeds its byte limit"
    );
    let mut bytes = Vec::with_capacity(before.len() as usize);
    Read::take(&mut file, maximum as u64 + 1).read_to_end(&mut bytes)?;
    let after = file.metadata()?;
    ensure!(
        bytes.len() <= maximum
            && bytes.len() as u64 == before.len()
            && after.len() == before.len()
            && after.mtime() == before.mtime()
            && after.mtime_nsec() == before.mtime_nsec(),
        "Input changed or exceeded its byte limit while reading"
    );
    Ok(bytes)
}

pub fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn is_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_snapshots_are_repeatable_and_input_only() {
        let first = generate_snapshot(20261215, 12).unwrap();
        let second = generate_snapshot(20261215, 12).unwrap();
        let bytes = first.to_json_bytes().unwrap();
        assert_eq!(bytes, second.to_json_bytes().unwrap());
        let value: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert!(value["cases"][0].get("route").is_none());
        assert!(value["cases"][0].get("success").is_none());
        assert_eq!(first.cases.len(), 12);
    }

    #[test]
    fn evaluator_runs_native_planner_and_checks_report_bindings() {
        use cogfabric_jev_model::{
            checkpoint_bytes,
            modular_noesis::{encode_artifact_bundle, ModularNoesisManifest, ModularNoesisModel},
        };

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
        let checkpoint = checkpoint_bytes(&model).unwrap();
        let mut manifest = ModularNoesisManifest::for_model(
            "waypoint-planner-evaluator-test",
            NoesisMechanism::Planner,
            &model,
            1,
            &checkpoint,
        );
        manifest.task_schema_id = Some(WAYPOINT6X6_PLANNER_SCHEMA_ID.into());
        let bundle =
            encode_artifact_bundle(&manifest.to_json_bytes().unwrap(), &checkpoint).unwrap();
        let snapshot = generate_snapshot(11893, 3).unwrap();
        let snapshot_hash = sha256(&snapshot.to_json_bytes().unwrap());
        let bundle_hash = sha256(&bundle);
        let report = evaluate_bundle(
            &snapshot,
            &snapshot_hash,
            &bundle,
            &bundle_hash,
            &"a".repeat(64),
        )
        .unwrap();
        assert_eq!(report.cases, 3);
        assert_eq!(report.role, "planner");
        assert_eq!(report.metric_name, "planner_complete_ordered_route_rate");
        assert!(!report.independent_evaluation);
        assert_eq!(report.case_scores.len(), 3);
    }
}
