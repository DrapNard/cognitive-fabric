//! Input-only held-out graph snapshots and a separate evaluator for native
//! graph-path Verifier artifacts.

use anyhow::{ensure, Result};
use cogfabric_jev_model::{
    graph_path_schema::{
        GraphPathTask, VerifierAdvice, GRAPH_PATH_HIDDEN_WIDTH, GRAPH_PATH_MESSAGE_WIDTH,
        GRAPH_PATH_NODE_LIMIT, GRAPH_PATH_OBSERVATION_WIDTH, GRAPH_PATH_VERIFIER_CANDIDATE_WIDTH,
        GRAPH_PATH_VERIFIER_CLASS_COUNT, GRAPH_PATH_VERIFIER_SCHEMA_ID,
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
pub const GENERATOR_ID: &str = "jev_lab.noesis_graph_verifier_snapshot";
pub const GENERATOR_REVISION: &str = "1";
pub const EVALUATOR_ID: &str = "jev_lab.noesis_graph_verifier_evaluator";
pub const EVALUATOR_REVISION: &str = env!("CARGO_PKG_VERSION");
pub const HELD_OUT_SPLIT: &str = "held_out_test";
pub const REASONING_STEPS: usize = 3;
pub const MIN_CASES: usize = 3;
pub const MAX_CASES: usize = 2_000;
pub const MAX_SNAPSHOT_BYTES: usize = 16_000_000;
const MAX_EVALUATOR_BYTES: usize = 512_000_000;

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct VerifierCase {
    pub case_id: String,
    pub task: GraphPathTask,
    /// The proposed route is evidence only; no expected assessment is stored.
    pub proposed_path: Vec<usize>,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct VerifierSnapshot {
    pub format_version: u16,
    pub generator_id: String,
    pub generator_revision: String,
    pub split: String,
    pub seed: u64,
    pub cases: Vec<VerifierCase>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CaseScore {
    pub case_id: String,
    pub expected_class: String,
    pub predicted_class: String,
    pub correct: bool,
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

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Assessment {
    Invalid,
    ValidNonShortest,
    ValidShortest,
}

impl Assessment {
    fn label(self) -> &'static str {
        match self {
            Self::Invalid => "invalid",
            Self::ValidNonShortest => "valid_nonshortest",
            Self::ValidShortest => "valid_shortest",
        }
    }

    fn advice(self) -> VerifierAdvice {
        match self {
            Self::Invalid => VerifierAdvice::Invalid,
            Self::ValidNonShortest => VerifierAdvice::ValidButNonShortest,
            Self::ValidShortest => VerifierAdvice::ValidShortest,
        }
    }
}

pub fn generate_snapshot(seed: u64, count: usize) -> Result<VerifierSnapshot> {
    ensure!(
        (MIN_CASES..=MAX_CASES).contains(&count) && count.is_multiple_of(3),
        "Verifier snapshot case count must be a multiple of three within bounds"
    );
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let cases = (0..count)
        .map(|index| make_case(index, &mut rng))
        .collect::<Result<Vec<_>>>()?;
    let snapshot = VerifierSnapshot {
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

fn make_case(index: usize, rng: &mut ChaCha8Rng) -> Result<VerifierCase> {
    let node_count = 5 + rng.next_u32() as usize % 5;
    let mut permutation: Vec<_> = (0..node_count).collect();
    for position in (1..node_count).rev() {
        permutation.swap(position, rng.next_u32() as usize % (position + 1));
    }
    let start = permutation[0];
    let goal = permutation[node_count - 1];
    let detour = permutation[1];
    let invalid_mid = permutation[2];
    let mut edges = BTreeSet::from([[start, goal], [start, detour], [detour, goal]]);
    for from in 0..node_count {
        for to in 0..node_count {
            if from != to
                && !(from == start && to == invalid_mid)
                && rng.next_u32().is_multiple_of(7)
            {
                edges.insert([from, to]);
            }
        }
    }
    let task = GraphPathTask {
        node_ids: (0..node_count).map(|node| format!("n{node}")).collect(),
        edges: edges.into_iter().collect(),
        start,
        goal,
    };
    let proposed_path = match index % 3 {
        0 => vec![start, goal],
        1 => vec![start, detour, goal],
        _ => vec![start, invalid_mid, goal],
    };
    Ok(VerifierCase {
        case_id: format!("graph-verifier-{index:05}"),
        task,
        proposed_path,
    })
}

impl VerifierSnapshot {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.format_version == FORMAT_VERSION
                && self.generator_id == GENERATOR_ID
                && self.generator_revision == GENERATOR_REVISION
                && self.split == HELD_OUT_SPLIT,
            "Unsupported Verifier snapshot contract"
        );
        ensure!(
            self.cases.len() >= MIN_CASES
                && self.cases.len() <= MAX_CASES
                && self.cases.len().is_multiple_of(3),
            "Verifier snapshot case count is outside supported bounds"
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
                "Invalid or duplicate Verifier case identity"
            );
            case.task.validate()?;
            ensure!(
                !case.proposed_path.is_empty()
                    && case.proposed_path.len() <= GRAPH_PATH_NODE_LIMIT
                    && case
                        .proposed_path
                        .iter()
                        .all(|node| *node < case.task.node_ids.len()),
                "Verifier proposal is outside its bounded node vocabulary"
            );
        }
        Ok(())
    }

    pub fn to_json_bytes(&self) -> Result<Vec<u8>> {
        self.validate()?;
        let bytes = serde_json::to_vec_pretty(self)?;
        ensure!(
            bytes.len() <= MAX_SNAPSHOT_BYTES,
            "Verifier snapshot exceeds byte limit"
        );
        Ok(bytes)
    }
}

pub fn evaluate_bundle(
    snapshot: &VerifierSnapshot,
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
        loaded.mechanism() == NoesisMechanism::Verifier
            && loaded.manifest.architecture_id == MODULAR_NOESIS_ARCHITECTURE_ID
            && loaded.manifest.format_version == MODULAR_NOESIS_ARTIFACT_VERSION
            && loaded.manifest.task_schema_id.as_deref() == Some(GRAPH_PATH_VERIFIER_SCHEMA_ID)
            && dimensions.observation_width == GRAPH_PATH_OBSERVATION_WIDTH
            && dimensions.candidate_width == GRAPH_PATH_VERIFIER_CANDIDATE_WIDTH
            && dimensions.hidden_width == GRAPH_PATH_HIDDEN_WIDTH
            && dimensions.message_width == GRAPH_PATH_MESSAGE_WIDTH
            && dimensions.output_width == GRAPH_PATH_VERIFIER_CLASS_COUNT,
        "Artifact does not match the fixed graph-path Verifier evaluator contract"
    );

    let mut scores = Vec::with_capacity(snapshot.cases.len());
    for case in &snapshot.cases {
        let expected = assess_route(&case.task, &case.proposed_path)?;
        let (input, attention_mask) = case.task.verifier_input(&case.proposed_path)?;
        let state = loaded.initialize_state(case.task.node_ids.clone())?;
        let output = loaded.infer_bounded(
            &attention_mask,
            &[0.0; GRAPH_PATH_MESSAGE_WIDTH],
            &input,
            state,
            REASONING_STEPS,
            1.0,
        )?;
        let predicted = case.task.decode_verifier_advice(&output.candidate_logits)?;
        scores.push(CaseScore {
            case_id: case.case_id.clone(),
            expected_class: expected.label().into(),
            predicted_class: advice_label(predicted).into(),
            correct: predicted == expected.advice(),
        });
    }
    let successes = scores.iter().filter(|score| score.correct).count();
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
        metric_name: "verifier_route_assessment_accuracy".into(),
        metric_value: successes as f64 / scores.len() as f64,
        inference_steps: REASONING_STEPS,
        independent_evaluation: false,
        independence_limit: "Separate evaluator process and fresh held-out graph inputs do not establish external data-source or semantic independence from training; deterministic advice is not a neural safety evaluation.".into(),
        case_scores: scores,
    })
}

fn assess_route(task: &GraphPathTask, path: &[usize]) -> Result<Assessment> {
    task.validate()?;
    let legal = path.first() == Some(&task.start)
        && path.last() == Some(&task.goal)
        && path.iter().all(|node| *node < task.node_ids.len())
        && path.iter().collect::<BTreeSet<_>>().len() == path.len()
        && path
            .windows(2)
            .all(|pair| task.edges.contains(&[pair[0], pair[1]]));
    if !legal {
        return Ok(Assessment::Invalid);
    }
    Ok(if shortest_distance(task)? == Some(path.len() - 1) {
        Assessment::ValidShortest
    } else {
        Assessment::ValidNonShortest
    })
}

fn shortest_distance(task: &GraphPathTask) -> Result<Option<usize>> {
    task.validate()?;
    let mut distances = vec![None; task.node_ids.len()];
    let mut queue = VecDeque::from([task.start]);
    distances[task.start] = Some(0usize);
    while let Some(node) = queue.pop_front() {
        let distance = distances[node].expect("queued nodes have a distance");
        if node == task.goal {
            return Ok(Some(distance));
        }
        for [from, to] in &task.edges {
            if *from == node && distances[*to].is_none() {
                distances[*to] = Some(distance + 1);
                queue.push_back(*to);
            }
        }
    }
    Ok(None)
}

fn advice_label(advice: VerifierAdvice) -> &'static str {
    match advice {
        VerifierAdvice::Invalid => "invalid",
        VerifierAdvice::ValidButNonShortest => "valid_nonshortest",
        VerifierAdvice::ValidShortest => "valid_shortest",
    }
}

pub fn evaluator_binary_sha256() -> Result<String> {
    let executable = std::env::current_exe()?;
    Ok(sha256(&read_regular_file(
        &executable,
        MAX_EVALUATOR_BYTES,
    )?))
}

pub fn read_snapshot(path: &Path) -> Result<(VerifierSnapshot, Vec<u8>, String)> {
    let bytes = read_regular_file(path, MAX_SNAPSHOT_BYTES)?;
    let snapshot: VerifierSnapshot = serde_json::from_slice(&bytes)?;
    snapshot.validate()?;
    let digest = sha256(&bytes);
    Ok((snapshot, bytes, digest))
}

pub fn write_new_snapshot(path: &Path, snapshot: &VerifierSnapshot) -> Result<(u64, String)> {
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
    fn generated_snapshots_are_repeatable_balanced_and_input_only() {
        let first = generate_snapshot(20261215, 30).unwrap();
        let second = generate_snapshot(20261215, 30).unwrap();
        let bytes = first.to_json_bytes().unwrap();
        assert_eq!(bytes, second.to_json_bytes().unwrap());
        let value: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert!(value["cases"][0].get("expected_class").is_none());
        assert!(value["cases"][0].get("proposed_path").is_some());
        let labels = first
            .cases
            .iter()
            .map(|case| assess_route(&case.task, &case.proposed_path).unwrap())
            .collect::<Vec<_>>();
        assert_eq!(
            labels
                .iter()
                .filter(|label| **label == Assessment::Invalid)
                .count(),
            10
        );
        assert_eq!(
            labels
                .iter()
                .filter(|label| **label == Assessment::ValidNonShortest)
                .count(),
            10
        );
        assert_eq!(
            labels
                .iter()
                .filter(|label| **label == Assessment::ValidShortest)
                .count(),
            10
        );
    }

    #[test]
    fn evaluator_rejects_other_roles_and_reports_bound_artifact_metadata() {
        use cogfabric_jev_model::{
            checkpoint_bytes,
            graph_path_schema::{
                GRAPH_PATH_VERIFIER_CANDIDATE_WIDTH, GRAPH_PATH_VERIFIER_CLASS_COUNT,
            },
            modular_noesis::{encode_artifact_bundle, ModularNoesisManifest, ModularNoesisModel},
        };

        let device = cogfabric_jev_model::cpu_device();
        let model = ModularNoesisModel::new(
            NoesisMechanism::Verifier,
            GRAPH_PATH_OBSERVATION_WIDTH,
            GRAPH_PATH_VERIFIER_CANDIDATE_WIDTH,
            GRAPH_PATH_HIDDEN_WIDTH,
            GRAPH_PATH_MESSAGE_WIDTH,
            GRAPH_PATH_VERIFIER_CLASS_COUNT,
            &device,
        )
        .unwrap();
        let checkpoint = checkpoint_bytes(&model).unwrap();
        let mut manifest = ModularNoesisManifest::for_model(
            "graph-verifier-evaluator-test",
            NoesisMechanism::Verifier,
            &model,
            1,
            &checkpoint,
        );
        manifest.task_schema_id = Some(GRAPH_PATH_VERIFIER_SCHEMA_ID.into());
        let bundle =
            encode_artifact_bundle(&manifest.to_json_bytes().unwrap(), &checkpoint).unwrap();
        let snapshot = generate_snapshot(9281, 3).unwrap();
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
        assert_eq!(report.metric_name, "verifier_route_assessment_accuracy");
        assert!(!report.independent_evaluation);
        assert_eq!(report.case_scores.len(), 3);
    }
}
