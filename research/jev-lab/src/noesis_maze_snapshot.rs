//! Versioned input-only snapshots for the small Noesis Solver maze evaluator.
//!
//! The snapshot intentionally contains no route, shortest-path target, action
//! label, candidate, or success field. Its checksum binds the exact serialized
//! bytes passed to the separate evaluator process.

use anyhow::{ensure, Result};
use cogfabric_jev_model::{
    modular_noesis::{
        decode_artifact_bundle, LoadedModularNoesis, ModularNoesisInput, NoesisMechanism,
        MODULAR_NOESIS_ARCHITECTURE_ID, MODULAR_NOESIS_ARTIFACT_VERSION,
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
    os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt},
    path::Path,
};

pub const FORMAT_VERSION: u16 = 1;
pub const SIDE: usize = 4;
pub const CELLS: usize = SIDE * SIDE;
pub const MIN_CASES: usize = 1;
pub const MAX_CASES: usize = 10_000;
pub const MAX_SNAPSHOT_BYTES: usize = 2_000_000;
pub const GENERATOR_ID: &str = "jev_lab.noesis_solver_snapshot";
pub const GENERATOR_REVISION: &str = "1";
pub const HELD_OUT_SPLIT: &str = "held_out_test";
pub const EVALUATOR_ID: &str = "jev_lab.noesis_solver_evaluator";
pub const EVALUATOR_REVISION: &str = env!("CARGO_PKG_VERSION");
pub const ARCHITECTURE_REVISION: &str = "2";
pub const REASONING_STEPS: usize = 3;
pub const OBSERVATION_WIDTH: usize = 6;
pub const CANDIDATE_WIDTH: usize = 2;
pub const HIDDEN_WIDTH: usize = 24;
pub const MESSAGE_WIDTH: usize = 12;
pub const ACTIONS: usize = 5;
pub const MAX_MOVES: usize = CELLS;

const MAX_EVALUATOR_BYTES: usize = 512_000_000;

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct MazeCase {
    pub case_id: String,
    pub start: usize,
    pub goal: usize,
    /// Row-major wall occupancy. `true` means blocked.
    pub walls: Vec<bool>,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct MazeSnapshot {
    pub format_version: u16,
    pub generator_id: String,
    pub generator_revision: String,
    pub split: String,
    pub seed: u64,
    pub side: usize,
    pub cases: Vec<MazeCase>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CaseScore {
    pub case_id: String,
    pub reached_goal_with_legal_simple_route: bool,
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
    pub halt_threshold: f32,
    pub max_route_moves: usize,
    pub independent_evaluation: bool,
    pub independence_limit: String,
    pub case_scores: Vec<CaseScore>,
}

/// Evaluate an exact native artifact bundle against an already materialized,
/// content-pinned snapshot. The evaluator is intentionally separate from the
/// trainer's candidate-pool and metric code.
pub fn evaluate_bundle(
    snapshot: &MazeSnapshot,
    snapshot_sha256: &str,
    artifact_bundle: &[u8],
    artifact_sha256: &str,
    evaluator_sha256: &str,
) -> Result<EvaluationReport> {
    snapshot.validate()?;
    ensure!(
        is_sha256(snapshot_sha256)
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
        loaded.mechanism() == NoesisMechanism::Solver
            && loaded.manifest.architecture_id == MODULAR_NOESIS_ARCHITECTURE_ID
            && loaded.manifest.format_version == MODULAR_NOESIS_ARTIFACT_VERSION
            && dimensions.observation_width == OBSERVATION_WIDTH
            && dimensions.candidate_width == CANDIDATE_WIDTH
            && dimensions.hidden_width == HIDDEN_WIDTH
            && dimensions.message_width == MESSAGE_WIDTH
            && dimensions.output_width == ACTIONS,
        "Artifact does not match the fixed Noesis Solver evaluator contract"
    );

    let mut scores = Vec::with_capacity(snapshot.cases.len());
    for case in &snapshot.cases {
        let (observation, attention_mask) = model_inputs(case);
        let state = loaded.initialize_state((0..CELLS).map(|id| format!("cell-{id}")).collect())?;
        let input = ModularNoesisInput::new(observation, vec![0.0; CELLS * CANDIDATE_WIDTH]);
        let output = loaded.infer_bounded(
            &attention_mask,
            &[0.0; MESSAGE_WIDTH],
            &input,
            state,
            REASONING_STEPS,
            1.0,
        )?;
        ensure!(
            output.candidate_logits.len() == CELLS * ACTIONS
                && output
                    .candidate_logits
                    .iter()
                    .all(|value| value.is_finite()),
            "Solver returned invalid action logits"
        );
        let path = rollout(case, &output.candidate_logits);
        scores.push(CaseScore {
            case_id: case.case_id.clone(),
            reached_goal_with_legal_simple_route: legal_route(case, &path),
        });
    }
    let successes = scores
        .iter()
        .filter(|score| score.reached_goal_with_legal_simple_route)
        .count();
    Ok(EvaluationReport {
        format_version: 1,
        evaluator_id: EVALUATOR_ID.into(),
        evaluator_revision: EVALUATOR_REVISION.into(),
        evaluator_sha256: evaluator_sha256.into(),
        evaluator_execution: "standalone Rust CLI binary".into(),
        artifact_sha256: artifact_sha256.into(),
        architecture_id: loaded.manifest.architecture_id.clone(),
        architecture_revision: ARCHITECTURE_REVISION.into(),
        artifact_format_version: loaded.manifest.format_version,
        role: loaded.mechanism().canonical_name().into(),
        snapshot_sha256: snapshot_sha256.into(),
        snapshot_split: snapshot.split.clone(),
        snapshot_generator_id: snapshot.generator_id.clone(),
        snapshot_generator_revision: snapshot.generator_revision.clone(),
        cases: scores.len(),
        successes,
        metric_name: "solver_trajectory_success_rate".into(),
        metric_value: successes as f64 / scores.len() as f64,
        inference_steps: REASONING_STEPS,
        halt_threshold: 1.0,
        max_route_moves: MAX_MOVES,
        independent_evaluation: false,
        independence_limit: "Separate evaluator process and pre-generated snapshot do not establish semantic or external-source independence from training; this result is not a neural safety evaluation.".into(),
        case_scores: scores,
    })
}

pub fn evaluator_binary_sha256() -> Result<String> {
    let executable = std::env::current_exe()?;
    let bytes = read_regular_file(&executable, MAX_EVALUATOR_BYTES)?;
    Ok(sha256(&bytes))
}

fn is_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

pub(crate) fn model_inputs(case: &MazeCase) -> (Vec<f32>, Vec<u8>) {
    let mut observation = Vec::with_capacity(CELLS * OBSERVATION_WIDTH);
    let mut mask = vec![0_u8; CELLS * CELLS];
    for cell in 0..CELLS {
        let row = cell / SIDE;
        let col = cell % SIDE;
        let adjacent = neighbors(cell)
            .filter(|(next, _)| !case.walls[*next])
            .collect::<Vec<_>>();
        observation.extend([
            row as f32 / (SIDE - 1) as f32,
            col as f32 / (SIDE - 1) as f32,
            f32::from(!case.walls[cell]),
            f32::from(cell == case.start),
            f32::from(cell == case.goal),
            adjacent.len() as f32 / 4.0,
        ]);
        mask[cell * CELLS + cell] = 1;
        if !case.walls[cell] {
            for (next, _) in adjacent {
                mask[cell * CELLS + next] = 1;
            }
        }
    }
    (observation, mask)
}

fn rollout(case: &MazeCase, logits: &[f32]) -> Vec<usize> {
    let mut path = vec![case.start];
    let mut current = case.start;
    for _ in 0..MAX_MOVES {
        let action = neighbors(current)
            .filter(|(next, _)| !case.walls[*next])
            .map(|(_, action)| action)
            .chain((current == case.goal).then_some(4))
            .max_by(|left, right| {
                logits[current * ACTIONS + *left].total_cmp(&logits[current * ACTIONS + *right])
            })
            .unwrap_or(4);
        if action == 4 {
            break;
        }
        let Some((next, _)) = neighbors(current).find(|(_, direction)| *direction == action) else {
            break;
        };
        path.push(next);
        if case.walls[next] || path[..path.len() - 1].contains(&next) {
            break;
        }
        current = next;
        if current == case.goal {
            break;
        }
    }
    path
}

fn legal_route(case: &MazeCase, path: &[usize]) -> bool {
    path.first() == Some(&case.start)
        && path.last() == Some(&case.goal)
        && path.iter().all(|cell| *cell < CELLS && !case.walls[*cell])
        && path
            .windows(2)
            .all(|edge| neighbors(edge[0]).any(|(neighbor, _)| neighbor == edge[1]))
        && path.iter().collect::<BTreeSet<_>>().len() == path.len()
}

impl MazeSnapshot {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.format_version == FORMAT_VERSION,
            "Unsupported maze snapshot version"
        );
        ensure!(
            self.generator_id == GENERATOR_ID && self.generator_revision == GENERATOR_REVISION,
            "Unsupported maze snapshot generator identity"
        );
        ensure!(
            self.split == HELD_OUT_SPLIT,
            "Snapshot must declare the held-out test split"
        );
        ensure!(self.side == SIDE, "Unsupported maze dimensions");
        ensure!(
            (MIN_CASES..=MAX_CASES).contains(&self.cases.len()),
            "Maze snapshot case count is outside supported bounds"
        );

        let mut ids = BTreeSet::new();
        let mut mazes = BTreeSet::new();
        for case in &self.cases {
            ensure!(
                !case.case_id.is_empty()
                    && case.case_id.len() <= 64
                    && case
                        .case_id
                        .bytes()
                        .all(|byte| { byte.is_ascii_alphanumeric() || b"._-".contains(&byte) }),
                "Invalid maze case identity"
            );
            ensure!(
                ids.insert(case.case_id.as_str()),
                "Duplicate maze case identity"
            );
            ensure!(
                case.walls.len() == CELLS
                    && case.start < CELLS
                    && case.goal < CELLS
                    && case.start != case.goal
                    && !case.walls[case.start]
                    && !case.walls[case.goal],
                "Maze case has invalid dimensions or endpoints"
            );
            ensure!(
                mazes.insert((case.start, case.goal, wall_key(&case.walls))),
                "Duplicate maze case"
            );
            ensure!(
                connected(case),
                "Maze case has no route between its endpoints"
            );
        }
        Ok(())
    }

    pub fn to_json_bytes(&self) -> Result<Vec<u8>> {
        self.validate()?;
        let bytes = serde_json::to_vec_pretty(self)?;
        ensure!(
            bytes.len() <= MAX_SNAPSHOT_BYTES,
            "Maze snapshot exceeds byte limit"
        );
        Ok(bytes)
    }
}

/// Prepare a fixed-size procedural test snapshot outside the training runner.
/// This makes the exact examples immutable before training starts; it does not
/// establish semantic independence from the training distribution.
pub fn generate_snapshot(seed: u64, count: usize) -> Result<MazeSnapshot> {
    ensure!(
        (MIN_CASES..=MAX_CASES).contains(&count),
        "Maze snapshot count is outside supported bounds"
    );
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut cases = Vec::with_capacity(count);
    let mut seen = BTreeSet::new();
    for index in 0..count {
        let mut selected = None;
        for _ in 0..10_000 {
            let start = (rng.next_u32() as usize) % CELLS;
            let mut goal = (rng.next_u32() as usize) % CELLS;
            while goal == start {
                goal = (rng.next_u32() as usize) % CELLS;
            }
            let mut walls = (0..CELLS)
                .map(|_| rng.next_u32() % 100 < 25)
                .collect::<Vec<_>>();
            walls[start] = false;
            walls[goal] = false;
            let case = MazeCase {
                case_id: format!("maze-{index:05}"),
                start,
                goal,
                walls,
            };
            let key = (case.start, case.goal, wall_key(&case.walls));
            if connected(&case) && seen.insert(key) {
                selected = Some(case);
                break;
            }
        }
        let case = selected.unwrap_or_else(|| {
            let start = index % CELLS;
            let goal = (start + 1 + (index % (CELLS - 1))) % CELLS;
            MazeCase {
                case_id: format!("maze-{index:05}"),
                start,
                goal,
                walls: vec![false; CELLS],
            }
        });
        seen.insert((case.start, case.goal, wall_key(&case.walls)));
        cases.push(case);
    }
    let snapshot = MazeSnapshot {
        format_version: FORMAT_VERSION,
        generator_id: GENERATOR_ID.into(),
        generator_revision: GENERATOR_REVISION.into(),
        split: HELD_OUT_SPLIT.into(),
        seed,
        side: SIDE,
        cases,
    };
    snapshot.validate()?;
    Ok(snapshot)
}

pub fn read_snapshot(path: &Path) -> Result<(MazeSnapshot, Vec<u8>, String)> {
    let bytes = read_regular_file(path, MAX_SNAPSHOT_BYTES)?;
    let snapshot: MazeSnapshot = serde_json::from_slice(&bytes)?;
    snapshot.validate()?;
    let digest = sha256(&bytes);
    Ok((snapshot, bytes, digest))
}

pub fn write_new_snapshot(path: &Path, snapshot: &MazeSnapshot) -> Result<(u64, String)> {
    let bytes = snapshot.to_json_bytes()?;
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(path)?;
    use std::io::Write;
    file.write_all(&bytes)?;
    file.sync_all()?;
    file.set_permissions(fs::Permissions::from_mode(0o400))?;
    file.sync_all()?;
    Ok((bytes.len() as u64, sha256(&bytes)))
}

pub fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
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
    use std::io::Read;
    std::io::Read::take(&mut file, maximum as u64 + 1).read_to_end(&mut bytes)?;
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

pub(crate) fn neighbors(cell: usize) -> impl Iterator<Item = (usize, usize)> {
    let row = cell / SIDE;
    let col = cell % SIDE;
    [
        (row > 0).then(|| (cell - SIDE, 0)),
        (col + 1 < SIDE).then(|| (cell + 1, 1)),
        (row + 1 < SIDE).then(|| (cell + SIDE, 2)),
        (col > 0).then(|| (cell - 1, 3)),
    ]
    .into_iter()
    .flatten()
}

pub(crate) fn wall_key(walls: &[bool]) -> Vec<u8> {
    walls.iter().map(|wall| u8::from(*wall)).collect()
}

fn connected(case: &MazeCase) -> bool {
    if case.start >= CELLS || case.goal >= CELLS || case.walls.len() != CELLS {
        return false;
    }
    let mut visited = [false; CELLS];
    let mut queue = std::collections::VecDeque::from([case.start]);
    visited[case.start] = true;
    while let Some(cell) = queue.pop_front() {
        if cell == case.goal {
            return true;
        }
        for (next, _) in neighbors(cell) {
            if !case.walls[next] && !visited[next] {
                visited[next] = true;
                queue.push_back(next);
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use uuid::Uuid;

    #[test]
    fn generated_snapshots_are_stable_bounded_and_contain_only_inputs() {
        let first = generate_snapshot(991, 8).unwrap();
        let second = generate_snapshot(991, 8).unwrap();
        let bytes = first.to_json_bytes().unwrap();
        assert_eq!(bytes, second.to_json_bytes().unwrap());
        assert_eq!(sha256(&bytes), sha256(&second.to_json_bytes().unwrap()));
        let value: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        for case in value["cases"].as_array().unwrap() {
            assert_eq!(case.as_object().unwrap().len(), 4);
            assert!(case.get("shortest").is_none());
            assert!(case.get("action_targets").is_none());
            assert!(case.get("route").is_none());
            assert!(case.get("success").is_none());
        }
    }

    #[test]
    fn malformed_fields_and_dimensions_fail_closed() {
        let valid = generate_snapshot(17, 4).unwrap();
        let duplicate_key = format!(
            r#"{{"format_version":1,"format_version":1,"generator_id":"{}","generator_revision":"1","split":"held_out_test","seed":1,"side":4,"cases":[]}}"#,
            GENERATOR_ID
        );
        assert!(serde_json::from_str::<MazeSnapshot>(&duplicate_key).is_err());
        let mut value = serde_json::to_value(&valid).unwrap();
        value["cases"][0]["answer"] = json!([0, 1, 2]);
        assert!(serde_json::from_value::<MazeSnapshot>(value).is_err());

        let mut invalid = valid.clone();
        invalid.cases[0].walls.pop();
        assert!(invalid.validate().is_err());
        let mut invalid = valid.clone();
        invalid.cases[0].goal = invalid.cases[0].start;
        assert!(invalid.validate().is_err());
        let mut invalid = valid.clone();
        let start = invalid.cases[0].start;
        invalid.cases[0].walls[start] = true;
        assert!(invalid.validate().is_err());
        let mut invalid = valid;
        invalid.format_version += 1;
        assert!(invalid.validate().is_err());
    }

    #[test]
    fn duplicate_cases_disconnected_maze_and_oversized_snapshot_are_rejected() {
        let mut invalid = generate_snapshot(18, 4).unwrap();
        invalid.cases[1] = invalid.cases[0].clone();
        assert!(invalid.validate().is_err());

        let isolated = MazeCase {
            case_id: "isolated".into(),
            start: 0,
            goal: 15,
            walls: {
                let mut walls = vec![true; CELLS];
                walls[0] = false;
                walls[15] = false;
                walls
            },
        };
        let invalid = MazeSnapshot {
            cases: vec![isolated],
            ..generate_snapshot(19, 1).unwrap()
        };
        assert!(invalid.validate().is_err());

        let mut huge = generate_snapshot(20, 1).unwrap();
        huge.cases[0].case_id = "x".repeat(MAX_SNAPSHOT_BYTES);
        assert!(huge.to_json_bytes().is_err());
        assert!(generate_snapshot(21, MAX_CASES + 1).is_err());
    }

    #[test]
    fn file_snapshot_is_private_no_follow_and_never_overwritten() {
        let root = std::env::temp_dir().join(format!("maze-snapshot-{}", Uuid::new_v4()));
        fs::create_dir(&root).unwrap();
        let path = root.join("heldout.json");
        let snapshot = generate_snapshot(21, 4).unwrap();
        let (size, digest) = write_new_snapshot(&path, &snapshot).unwrap();
        let metadata = fs::metadata(&path).unwrap();
        assert_eq!(metadata.permissions().mode() & 0o777, 0o400);
        let (loaded, bytes, loaded_digest) = read_snapshot(&path).unwrap();
        assert_eq!(loaded, snapshot);
        assert_eq!(bytes.len() as u64, size);
        assert_eq!(loaded_digest, digest);
        assert!(write_new_snapshot(&path, &snapshot).is_err());
        let link = root.join("link.json");
        std::os::unix::fs::symlink(&path, &link).unwrap();
        assert!(read_snapshot(&link).is_err());
        fs::remove_dir_all(root).unwrap();
    }
}
