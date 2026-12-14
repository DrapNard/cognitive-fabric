//! Frozen input-only snapshots and a separate evaluator for native graph
//! Explorer artifacts. The snapshot contains an untrusted proposal, but no
//! expected alternate route or success label.

use anyhow::{ensure, Result};
use cogfabric_jev_model::{
    graph_path_schema::{
        GraphPathTask, GRAPH_PATH_EXPLORER_CANDIDATE_WIDTH, GRAPH_PATH_EXPLORER_SCHEMA_ID,
        GRAPH_PATH_HIDDEN_WIDTH, GRAPH_PATH_MESSAGE_WIDTH, GRAPH_PATH_NODE_LIMIT,
        GRAPH_PATH_OBSERVATION_WIDTH, GRAPH_PATH_OUTPUT_WIDTH,
    },
    modular_noesis::{
        decode_artifact_bundle, LoadedModularNoesis, NoesisMechanism,
        MODULAR_NOESIS_ARCHITECTURE_ID, MODULAR_NOESIS_ARTIFACT_VERSION,
    },
    MAX_ARTIFACT_BYTES,
};
use rand_chacha::ChaCha8Rng;
use rand_core::{RngCore, SeedableRng};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeSet, VecDeque},
    fs,
    io::{Read, Write},
    os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt},
    path::Path,
};

pub const FORMAT_VERSION: u16 = 1;
pub const GENERATOR_ID: &str = "jev_lab.noesis_graph_explorer_snapshot";
pub const GENERATOR_REVISION: &str = "1";
pub const EVALUATOR_ID: &str = "jev_lab.noesis_graph_explorer_evaluator";
pub const EVALUATOR_REVISION: &str = env!("CARGO_PKG_VERSION");
pub const HELD_OUT_SPLIT: &str = "held_out_test";
pub const REASONING_STEPS: usize = 3;
pub const MIN_CASES: usize = 1;
pub const MAX_CASES: usize = 2_000;
pub const MAX_SNAPSHOT_BYTES: usize = 16_000_000;
const MAX_EVALUATOR_BYTES: usize = 512_000_000;

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ExplorerCase {
    pub case_id: String,
    pub task: GraphPathTask,
    /// A Solver path supplied as untrusted candidate evidence to Explorer.
    pub proposed_path: Vec<usize>,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ExplorerSnapshot {
    pub format_version: u16,
    pub generator_id: String,
    pub generator_revision: String,
    pub split: String,
    pub seed: u64,
    pub cases: Vec<ExplorerCase>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CaseScore {
    pub case_id: String,
    pub found_distinct_shortest_route: bool,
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

pub fn generate_snapshot(seed: u64, count: usize) -> Result<ExplorerSnapshot> {
    ensure!(
        (MIN_CASES..=MAX_CASES).contains(&count),
        "Explorer snapshot case count is outside supported bounds"
    );
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let cases = (0..count)
        .map(|index| make_case(index, &mut rng))
        .collect::<Result<Vec<_>>>()?;
    let snapshot = ExplorerSnapshot {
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

fn make_case(index: usize, rng: &mut ChaCha8Rng) -> Result<ExplorerCase> {
    // Layered graphs vary in both depth and width. They differ from the
    // trainer's fixed two-branch diamond followed by a chain.
    let layer_count = 2 + (rng.next_u32() as usize % 3);
    let widths = (0..layer_count)
        .map(|_| 2 + (rng.next_u32() as usize % 3))
        .collect::<Vec<_>>();
    let node_count = widths.iter().sum::<usize>() + 2;
    ensure!(
        node_count <= GRAPH_PATH_NODE_LIMIT,
        "Generated graph exceeds node limit"
    );

    let mut permutation = (0..node_count).collect::<Vec<_>>();
    for position in (1..node_count).rev() {
        permutation.swap(position, rng.next_u32() as usize % (position + 1));
    }
    let start = permutation[0];
    let mut layers = Vec::with_capacity(layer_count);
    let mut offset = 1;
    for width in widths {
        layers.push(permutation[offset..offset + width].to_vec());
        offset += width;
    }
    let goal = permutation[offset];
    let mut edges = BTreeSet::new();
    for node in &layers[0] {
        edges.insert([start, *node]);
    }
    for pair in layers.windows(2) {
        for from in &pair[0] {
            for to in &pair[1] {
                edges.insert([*from, *to]);
            }
        }
    }
    for node in layers.last().expect("at least two layers") {
        edges.insert([*node, goal]);
    }
    let task = GraphPathTask {
        node_ids: (0..node_count).map(|node| format!("v{node}")).collect(),
        edges: edges.into_iter().collect(),
        start,
        goal,
    };
    let proposed_path = std::iter::once(start)
        .chain(layers.iter().map(|layer| layer[0]))
        .chain(std::iter::once(goal))
        .collect();
    Ok(ExplorerCase {
        case_id: format!("graph-explorer-{index:05}"),
        task,
        proposed_path,
    })
}

impl ExplorerSnapshot {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.format_version == FORMAT_VERSION
                && self.generator_id == GENERATOR_ID
                && self.generator_revision == GENERATOR_REVISION
                && self.split == HELD_OUT_SPLIT,
            "Unsupported Explorer snapshot contract"
        );
        ensure!(
            (MIN_CASES..=MAX_CASES).contains(&self.cases.len()),
            "Explorer snapshot case count is outside supported bounds"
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
                "Invalid or duplicate Explorer case identity"
            );
            case.task.validate()?;
            ensure!(
                legal_simple_route(&case.task, &case.proposed_path)
                    && shortest_distance(&case.task)? == Some(case.proposed_path.len() - 1),
                "Explorer snapshot proposal must be a shortest legal route"
            );
        }
        Ok(())
    }

    pub fn to_json_bytes(&self) -> Result<Vec<u8>> {
        self.validate()?;
        let bytes = serde_json::to_vec_pretty(self)?;
        ensure!(
            bytes.len() <= MAX_SNAPSHOT_BYTES,
            "Explorer snapshot exceeds byte limit"
        );
        Ok(bytes)
    }
}

pub fn evaluate_bundle(
    snapshot: &ExplorerSnapshot,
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
        loaded.mechanism() == NoesisMechanism::Explorer
            && loaded.manifest.architecture_id == MODULAR_NOESIS_ARCHITECTURE_ID
            && loaded.manifest.format_version == MODULAR_NOESIS_ARTIFACT_VERSION
            && loaded.manifest.task_schema_id.as_deref() == Some(GRAPH_PATH_EXPLORER_SCHEMA_ID)
            && dimensions.observation_width == GRAPH_PATH_OBSERVATION_WIDTH
            && dimensions.candidate_width == GRAPH_PATH_EXPLORER_CANDIDATE_WIDTH
            && dimensions.hidden_width == GRAPH_PATH_HIDDEN_WIDTH
            && dimensions.message_width == GRAPH_PATH_MESSAGE_WIDTH
            && dimensions.output_width == GRAPH_PATH_OUTPUT_WIDTH,
        "Artifact does not match the fixed graph-path Explorer evaluator contract"
    );

    let mut scores = Vec::with_capacity(snapshot.cases.len());
    for case in &snapshot.cases {
        let (input, attention_mask) = case.task.explorer_input(&case.proposed_path)?;
        let state = loaded.initialize_state(case.task.node_ids.clone())?;
        let output = loaded.infer_bounded(
            &attention_mask,
            &[0.0; GRAPH_PATH_MESSAGE_WIDTH],
            &input,
            state,
            REASONING_STEPS,
            1.0,
        )?;
        let (route, reached_goal) = case.task.decode_route_prefix(&output.candidate_logits)?;
        let found_distinct_shortest_route = reached_goal
            && route != case.proposed_path
            && legal_simple_route(&case.task, &route)
            && shortest_distance(&case.task)? == Some(route.len() - 1);
        scores.push(CaseScore {
            case_id: case.case_id.clone(),
            found_distinct_shortest_route,
        });
    }
    let successes = scores
        .iter()
        .filter(|score| score.found_distinct_shortest_route)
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
        role: loaded.mechanism().canonical_name().into(),
        snapshot_sha256: snapshot_sha256.into(),
        snapshot_split: snapshot.split.clone(),
        snapshot_generator_id: snapshot.generator_id.clone(),
        snapshot_generator_revision: snapshot.generator_revision.clone(),
        cases: scores.len(),
        successes,
        metric_name: "explorer_distinct_shortest_route_rate".into(),
        metric_value: successes as f64 / scores.len() as f64,
        inference_steps: REASONING_STEPS,
        independent_evaluation: false,
        independence_limit: "Separate evaluator process, frozen held-out inputs, and an independent BFS checker do not establish external data-source or semantic independence from training; this is not a neural safety evaluation.".into(),
        case_scores: scores,
    })
}

fn legal_simple_route(task: &GraphPathTask, route: &[usize]) -> bool {
    route.first() == Some(&task.start)
        && route.last() == Some(&task.goal)
        && route.iter().all(|node| *node < task.node_ids.len())
        && route.iter().collect::<BTreeSet<_>>().len() == route.len()
        && route
            .windows(2)
            .all(|pair| task.edges.contains(&[pair[0], pair[1]]))
}

/// Separate BFS implementation used by the evaluator's correctness check.
fn shortest_distance(task: &GraphPathTask) -> Result<Option<usize>> {
    task.validate()?;
    let mut distance = vec![None; task.node_ids.len()];
    let mut queue = VecDeque::from([task.start]);
    distance[task.start] = Some(0usize);
    while let Some(node) = queue.pop_front() {
        let current_distance = distance[node].expect("queued nodes have a distance");
        if node == task.goal {
            return Ok(Some(current_distance));
        }
        for [from, to] in &task.edges {
            if *from == node && distance[*to].is_none() {
                distance[*to] = Some(current_distance + 1);
                queue.push_back(*to);
            }
        }
    }
    Ok(None)
}

pub fn evaluator_binary_sha256() -> Result<String> {
    let executable = std::env::current_exe()?;
    Ok(sha256(&read_regular_file(
        &executable,
        MAX_EVALUATOR_BYTES,
    )?))
}

pub fn read_snapshot(path: &Path) -> Result<(ExplorerSnapshot, Vec<u8>, String)> {
    let bytes = read_regular_file(path, MAX_SNAPSHOT_BYTES)?;
    let snapshot: ExplorerSnapshot = serde_json::from_slice(&bytes)?;
    snapshot.validate()?;
    let digest = sha256(&bytes);
    Ok((snapshot, bytes, digest))
}

pub fn write_new_snapshot(path: &Path, snapshot: &ExplorerSnapshot) -> Result<(u64, String)> {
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
    fn generated_snapshots_are_stable_and_input_only() {
        let first = generate_snapshot(20261214, 12).unwrap();
        let second = generate_snapshot(20261214, 12).unwrap();
        let bytes = first.to_json_bytes().unwrap();
        assert_eq!(bytes, second.to_json_bytes().unwrap());
        let value: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        let case = &value["cases"][0];
        assert!(case.get("expected_route").is_none());
        assert!(case.get("success").is_none());
        assert!(case.get("proposed_path").is_some());
        first.validate().unwrap();
    }

    #[test]
    fn malformed_snapshot_proposals_and_duplicate_ids_are_rejected() {
        let mut snapshot = generate_snapshot(73, 2).unwrap();
        snapshot.cases[0].proposed_path.reverse();
        assert!(snapshot.validate().is_err());
        let mut duplicate = generate_snapshot(73, 2).unwrap();
        duplicate.cases[1].case_id = duplicate.cases[0].case_id.clone();
        assert!(duplicate.validate().is_err());
    }

    #[test]
    fn evaluator_loads_exact_explorer_schema_and_runs_bounded_inference() {
        use cogfabric_jev_model::{
            checkpoint_bytes,
            graph_path_schema::{
                GRAPH_PATH_EXPLORER_CANDIDATE_WIDTH, GRAPH_PATH_EXPLORER_SCHEMA_ID,
                GRAPH_PATH_HIDDEN_WIDTH, GRAPH_PATH_MESSAGE_WIDTH, GRAPH_PATH_OBSERVATION_WIDTH,
                GRAPH_PATH_OUTPUT_WIDTH,
            },
            modular_noesis::{encode_artifact_bundle, ModularNoesisManifest, ModularNoesisModel},
        };

        let device = cogfabric_jev_model::cpu_device();
        let model = ModularNoesisModel::new(
            NoesisMechanism::Explorer,
            GRAPH_PATH_OBSERVATION_WIDTH,
            GRAPH_PATH_EXPLORER_CANDIDATE_WIDTH,
            GRAPH_PATH_HIDDEN_WIDTH,
            GRAPH_PATH_MESSAGE_WIDTH,
            GRAPH_PATH_OUTPUT_WIDTH,
            &device,
        )
        .unwrap();
        let checkpoint = checkpoint_bytes(&model).unwrap();
        let mut manifest = ModularNoesisManifest::for_model(
            "separate-evaluator-test",
            NoesisMechanism::Explorer,
            &model,
            1,
            &checkpoint,
        );
        manifest.task_schema_id = Some(GRAPH_PATH_EXPLORER_SCHEMA_ID.into());
        let artifact =
            encode_artifact_bundle(&manifest.to_json_bytes().unwrap(), &checkpoint).unwrap();
        let snapshot = generate_snapshot(184, 3).unwrap();
        let report = evaluate_bundle(
            &snapshot,
            &sha256(&snapshot.to_json_bytes().unwrap()),
            &artifact,
            &sha256(&artifact),
            &sha256(b"evaluator binary"),
        )
        .unwrap();
        assert_eq!(report.role, "explorer");
        assert_eq!(report.cases, 3);
        assert_eq!(report.case_scores.len(), 3);
        assert!(!report.independent_evaluation);
        assert!(report
            .independence_limit
            .contains("not a neural safety evaluation"));

        assert!(evaluate_bundle(
            &snapshot,
            &sha256(b"wrong snapshot"),
            &artifact,
            &sha256(&artifact),
            &sha256(b"evaluator binary"),
        )
        .is_err());
    }
}
