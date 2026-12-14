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
pub const MOVINGAI_SNAPSHOT_GENERATOR_ID: &str = "jev_lab.movingai_room_dispatch_snapshot";
pub const MOVINGAI_SNAPSHOT_GENERATOR_REVISION: &str = "1";
pub const MAX_SNAPSHOT_BYTES: usize = 2_000_000;
pub const MAX_CASES: usize = 1024;
pub const MAX_MOVINGAI_MAP_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_MOVINGAI_SCENARIO_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_MOVINGAI_CELLS: usize = 4_194_304;
pub const MAX_MOVINGAI_CASES: usize = 256;
pub const DEFAULT_MOVINGAI_CASES: usize = 10;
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub external_source: Option<PraxisMazeExternalSource>,
    pub cases: Vec<PraxisMazeCase>,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PraxisMazeExternalSource {
    pub dataset_id: String,
    pub map_file: String,
    pub scenario_file: String,
    pub map_sha256: String,
    pub scenario_sha256: String,
    pub map_url: String,
    pub scenario_url: String,
    pub license: String,
    pub attribution: String,
    pub citation: String,
    pub transformation: String,
    pub dispatcher_inputs: String,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub external_source: Option<PraxisMazeExternalSource>,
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
        external_source: None,
        cases,
    };
    validate_snapshot(&snapshot)?;
    Ok(snapshot)
}

pub fn write_snapshot(path: &Path) -> Result<String> {
    let snapshot = fixed_snapshot()?;
    write_snapshot_value(path, &snapshot)
}

pub fn write_movingai_snapshot(
    map_path: &Path,
    scenario_path: &Path,
    output_path: &Path,
    requested_cases: usize,
) -> Result<String> {
    ensure!(
        (1..=MAX_MOVINGAI_CASES).contains(&requested_cases),
        "requested Moving AI case count is outside its bound"
    );
    let map_bytes = read_regular(map_path, MAX_MOVINGAI_MAP_BYTES)?;
    let scenario_bytes = read_regular(scenario_path, MAX_MOVINGAI_SCENARIO_BYTES)?;
    let map_sha256 = sha256(&map_bytes);
    let scenario_sha256 = sha256(&scenario_bytes);
    let map_name = map_path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| anyhow::anyhow!("Moving AI map path has no UTF-8 filename"))?;
    let scenario_name = scenario_path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| anyhow::anyhow!("Moving AI scenario path has no UTF-8 filename"))?;
    validate_source_filename(map_name)?;
    validate_source_filename(scenario_name)?;
    ensure!(
        map_name.ends_with(".map") && scenario_name.ends_with(".map.scen"),
        "Moving AI inputs must be a .map file and its .map.scen file"
    );
    let grid = parse_movingai_map(&map_bytes)?;
    let cases = movingai_cases(&grid, &scenario_bytes, map_name, requested_cases)?;
    let dataset_id = map_name
        .strip_suffix(".map")
        .ok_or_else(|| anyhow::anyhow!("Moving AI map name is malformed"))?;
    let snapshot = PraxisMazeSnapshot {
        format_version: 1,
        generator_id: MOVINGAI_SNAPSHOT_GENERATOR_ID.to_owned(),
        generator_revision: MOVINGAI_SNAPSHOT_GENERATOR_REVISION.to_owned(),
        split: "external_held_out_inputs".to_owned(),
        external_source: Some(PraxisMazeExternalSource {
            dataset_id: format!("movingai.room.{dataset_id}"),
            map_file: map_name.to_owned(),
            scenario_file: scenario_name.to_owned(),
            map_sha256,
            scenario_sha256,
            map_url: format!(
                "https://www.movingai.com/benchmarks/room/{map_name}.zip"
            ),
            scenario_url: format!(
                "https://www.movingai.com/benchmarks/room/{}.map-scen.zip",
                dataset_id
            ),
            license: "ODbL-1.0 (Moving AI benchmark page attribution)".to_owned(),
            attribution: "Nathan Sturtevant / Moving AI Lab, room maps benchmark".to_owned(),
            citation: "N. Sturtevant, Benchmarks for Grid-Based Pathfinding, Transactions on Computational Intelligence and AI in Games 4(2), 144-148, 2012.".to_owned(),
            transformation: "For each accepted scenario, crop the smallest top-left-anchored 4x4 window containing its endpoints; encode '.', 'G', and 'S' as passable, and all other symbols (including 'W') as blocked; pad cells beyond the map as blocked. Skip crops where endpoints are disconnected under the local cardinal-move contract. Cropping can change global connectivity; local reachability and path length are recomputed from the crop, and the source optimal-cost field is not used as a dispatcher label.".to_owned(),
            dispatcher_inputs: "Solver and pair availability plus remaining-call budgets are assigned by the CGF snapshot generator in a fixed four-case cycle; these fields and all dispatcher labels are CGF-authored, not Moving AI annotations.".to_owned(),
        }),
        cases,
    };
    validate_snapshot(&snapshot)?;
    write_snapshot_value(output_path, &snapshot)
}

fn write_snapshot_value(path: &Path, snapshot: &PraxisMazeSnapshot) -> Result<String> {
    let bytes = serde_json::to_vec_pretty(&snapshot)?;
    ensure!(
        bytes.len() <= MAX_SNAPSHOT_BYTES,
        "snapshot exceeds byte limit"
    );
    write_new_private(path, &bytes)?;
    Ok(sha256(&bytes))
}

#[derive(Debug)]
struct MovingAiGrid {
    width: usize,
    height: usize,
    cells: Vec<u8>,
}

fn parse_movingai_map(bytes: &[u8]) -> Result<MovingAiGrid> {
    let text = std::str::from_utf8(bytes)?;
    let mut lines = text.lines();
    ensure!(
        lines.next() == Some("type octile"),
        "unsupported Moving AI map type"
    );
    let height = parse_header_dimension(lines.next(), "height")?;
    let width = parse_header_dimension(lines.next(), "width")?;
    ensure!(
        lines.next() == Some("map"),
        "Moving AI map is missing its grid marker"
    );
    ensure!(
        width > 0
            && height > 0
            && width
                .checked_mul(height)
                .is_some_and(|n| n <= MAX_MOVINGAI_CELLS),
        "Moving AI map dimensions exceed their bound"
    );
    let rows = lines.collect::<Vec<_>>();
    ensure!(
        rows.len() == height,
        "Moving AI map row count does not match its header"
    );
    let mut cells = Vec::with_capacity(width * height);
    for row in rows {
        ensure!(
            row.len() == width,
            "Moving AI map row width does not match its header"
        );
        ensure!(
            row.bytes()
                .all(|cell| matches!(cell, b'.' | b'G' | b'@' | b'O' | b'T' | b'S' | b'W')),
            "Moving AI map contains an unsupported cell symbol"
        );
        cells.extend_from_slice(row.as_bytes());
    }
    Ok(MovingAiGrid {
        width,
        height,
        cells,
    })
}

fn parse_header_dimension(line: Option<&str>, key: &str) -> Result<usize> {
    let line = line.ok_or_else(|| anyhow::anyhow!("Moving AI map is missing {key}"))?;
    let mut fields = line.split_ascii_whitespace();
    ensure!(
        fields.next() == Some(key),
        "Moving AI map header has an invalid {key} field"
    );
    let value = fields
        .next()
        .ok_or_else(|| anyhow::anyhow!("Moving AI map is missing the {key} value"))?
        .parse::<usize>()?;
    ensure!(
        fields.next().is_none(),
        "Moving AI map {key} header has extra fields"
    );
    Ok(value)
}

fn validate_source_filename(filename: &str) -> Result<()> {
    ensure!(
        !filename.is_empty()
            && filename.len() <= 128
            && !filename.starts_with('.')
            && filename
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-')),
        "Moving AI filename contains unsupported characters"
    );
    Ok(())
}

fn movingai_cases(
    grid: &MovingAiGrid,
    scenario_bytes: &[u8],
    map_name: &str,
    requested_cases: usize,
) -> Result<Vec<PraxisMazeCase>> {
    let text = std::str::from_utf8(scenario_bytes)?;
    let mut lines = text.lines();
    let version = lines.next().unwrap_or_default();
    ensure!(
        matches!(version, "version 1" | "version 1.0"),
        "unsupported Moving AI scenario version"
    );
    let mut cases = Vec::with_capacity(requested_cases);
    for (line_index, line) in lines.enumerate() {
        if cases.len() == requested_cases {
            break;
        }
        ensure!(
            line.len() <= 1024,
            "Moving AI scenario row exceeds its byte limit"
        );
        let fields = line.split_ascii_whitespace().collect::<Vec<_>>();
        ensure!(
            fields.len() == 9,
            "Moving AI scenario row must contain nine fields"
        );
        let scenario_map = Path::new(fields[1])
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or_else(|| anyhow::anyhow!("Moving AI scenario map reference is invalid"))?;
        ensure!(
            scenario_map == map_name,
            "Moving AI scenario references a different map"
        );
        let width = fields[2].parse::<usize>()?;
        let height = fields[3].parse::<usize>()?;
        ensure!(
            width == grid.width && height == grid.height,
            "Moving AI scenario dimensions do not match its map"
        );
        let start_x = fields[4].parse::<usize>()?;
        let start_y = fields[5].parse::<usize>()?;
        let goal_x = fields[6].parse::<usize>()?;
        let goal_y = fields[7].parse::<usize>()?;
        let optimal_cost = fields[8].parse::<f64>()?;
        ensure!(
            optimal_cost.is_finite() && optimal_cost >= 0.0,
            "scenario optimal cost is invalid"
        );
        if start_x >= grid.width
            || goal_x >= grid.width
            || start_y >= grid.height
            || goal_y >= grid.height
            || start_x.abs_diff(goal_x) > 3
            || start_y.abs_diff(goal_y) > 3
            || (start_x == goal_x && start_y == goal_y)
        {
            continue;
        }
        let start_global = start_y * grid.width + start_x;
        let goal_global = goal_y * grid.width + goal_x;
        if !is_movingai_passable(grid.cells[start_global])
            || !is_movingai_passable(grid.cells[goal_global])
        {
            continue;
        }
        let origin_x = start_x.min(goal_x).min(grid.width.saturating_sub(4));
        let origin_y = start_y.min(goal_y).min(grid.height.saturating_sub(4));
        let start = ((start_y - origin_y) * 4 + (start_x - origin_x)) as u8;
        let goal = ((goal_y - origin_y) * 4 + (goal_x - origin_x)) as u8;
        let mut walls = 0xffff_u16;
        for local_y in 0..4 {
            for local_x in 0..4 {
                let x = origin_x + local_x;
                let y = origin_y + local_y;
                if x < grid.width
                    && y < grid.height
                    && is_movingai_passable(grid.cells[y * grid.width + x])
                {
                    walls &= !(1 << (local_y * 4 + local_x));
                }
            }
        }
        walls &= !(1 << start) & !(1 << goal);
        if shortest_distance(walls, start, goal) >= 16 {
            continue;
        }
        let (solver_available, pair_available, remaining_calls, call_limit) = match cases.len() % 4
        {
            0 => (false, false, 0, 1),
            1 => (true, false, 1, 2),
            2 => (false, true, 3, 3),
            _ => (true, true, 3, 4),
        };
        cases.push(PraxisMazeCase {
            case_id: format!(
                "movingai:{}:{:04}",
                map_name.trim_end_matches(".map"),
                line_index + 2
            ),
            observation: MazeExecutorObservation {
                walls,
                start,
                goal,
                solver_available,
                pair_available,
                remaining_calls,
                call_limit,
            },
        });
    }
    ensure!(
        cases.len() == requested_cases,
        "Moving AI inputs produced {} accepted local scenarios; {requested_cases} were requested",
        cases.len()
    );
    Ok(cases)
}

fn is_movingai_passable(cell: u8) -> bool {
    matches!(cell, b'.' | b'G' | b'S')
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
    if snapshot.external_source.is_none() {
        ensure!(
            snapshot == fixed_snapshot()?,
            "snapshot bytes do not match the fixed Praxis held-out case set"
        );
    }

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
    let is_external = snapshot.external_source.is_some();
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
        external_source: snapshot.external_source,
        cases,
        teacher_matches,
        feasible_dispatches,
        resource_device: "cpu".to_owned(),
        max_inference_calls: if is_external {
            MAX_MOVINGAI_CASES as u32
        } else {
            FIXED_CASES as u32
        },
        inference_calls: cases,
        max_wall_millis: MAX_WALL_MILLIS,
        elapsed_millis,
        metric_name: "held_out_teacher_agreement".to_owned(),
        metric_value: f64::from(teacher_matches) / f64::from(cases),
        feasibility_rate: f64::from(feasible_dispatches) / f64::from(cases),
        independent_evaluation: false,
        independence_limit: if is_external {
            "Map topology and scenario endpoints come from an external benchmark; dispatcher availability, labels, evaluator implementation and execution remain CGF-authored, with no external review or trusted execution.".to_owned()
        } else {
            "Project-authored synthetic cases and teacher policy; separate execution does not establish independent authorship, external provenance, trusted execution, neural safety, or general competence.".to_owned()
        },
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
    let source_valid = match &snapshot.external_source {
        None => {
            snapshot.generator_id == SNAPSHOT_GENERATOR_ID
                && snapshot.generator_revision == SNAPSHOT_GENERATOR_REVISION
                && snapshot.split == "held_out_test"
        }
        Some(source) => {
            snapshot.generator_id == MOVINGAI_SNAPSHOT_GENERATOR_ID
                && snapshot.generator_revision == MOVINGAI_SNAPSHOT_GENERATOR_REVISION
                && snapshot.split == "external_held_out_inputs"
                && validate_source_filename(&source.map_file).is_ok()
                && validate_source_filename(&source.scenario_file).is_ok()
                && source.dataset_id
                    == format!("movingai.room.{}", source.map_file.trim_end_matches(".map"))
                && source.map_file.ends_with(".map")
                && source.scenario_file == format!("{}.scen", source.map_file)
                && is_sha256(&source.map_sha256)
                && is_sha256(&source.scenario_sha256)
                && source.map_url
                    == format!(
                        "https://www.movingai.com/benchmarks/room/{}.zip",
                        source.map_file
                    )
                && source.scenario_url
                    == format!(
                        "https://www.movingai.com/benchmarks/room/{}.map-scen.zip",
                        source.map_file.trim_end_matches(".map")
                    )
                && source.license == "ODbL-1.0 (Moving AI benchmark page attribution)"
                && !source.attribution.is_empty()
                && !source.citation.is_empty()
                && !source.transformation.is_empty()
                && !source.dispatcher_inputs.is_empty()
        }
    };
    ensure!(
        snapshot.format_version == 1
            && source_valid
            && !snapshot.cases.is_empty()
            && snapshot.cases.len() <= MAX_CASES,
        "Praxis snapshot does not match a supported held-out contract"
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

fn is_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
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
    fn movingai_snapshot_pins_sources_and_keeps_dispatcher_inputs_authored() {
        let root = std::env::temp_dir().join(format!("movingai-praxis-{}", uuid::Uuid::new_v4()));
        fs::create_dir(&root).unwrap();
        let map_path = root.join("sample.map");
        let scenario_path = root.join("sample.map.scen");
        let snapshot_path = root.join("snapshot.json");
        let map = b"type octile\nheight 4\nwidth 4\nmap\n....\nS@W.\n....\n....\n";
        let scenarios = b"version 1\n0 sample.map 4 4 0 0 2 0 2.0\n0 sample.map 4 4 0 0 0 3 3.0\n";
        fs::write(&map_path, map).unwrap();
        fs::write(&scenario_path, scenarios).unwrap();

        let snapshot_sha256 =
            write_movingai_snapshot(&map_path, &scenario_path, &snapshot_path, 2).unwrap();
        let snapshot_bytes = read_regular(&snapshot_path, MAX_SNAPSHOT_BYTES).unwrap();
        assert_eq!(snapshot_sha256, sha256(&snapshot_bytes));
        let snapshot: PraxisMazeSnapshot = serde_json::from_slice(&snapshot_bytes).unwrap();
        validate_snapshot(&snapshot).unwrap();
        let source = snapshot.external_source.as_ref().unwrap();
        assert_eq!(source.dataset_id, "movingai.room.sample");
        assert_eq!(
            source.scenario_url,
            "https://www.movingai.com/benchmarks/room/sample.map-scen.zip"
        );
        assert_eq!(source.map_sha256, sha256(map));
        assert_eq!(source.scenario_sha256, sha256(scenarios));
        assert_eq!(
            source.license,
            "ODbL-1.0 (Moving AI benchmark page attribution)"
        );
        assert!(source.dispatcher_inputs.contains("CGF-authored"));
        assert_eq!(snapshot.cases.len(), 2);
        assert_eq!(snapshot.cases[0].case_id, "movingai:sample:0002");
        assert_eq!(snapshot.cases[0].observation.walls & (1 << 5), 1 << 5);
        assert_eq!(snapshot.cases[0].observation.walls & (1 << 4), 0);
        assert_eq!(snapshot.cases[0].observation.walls & (1 << 6), 1 << 6);
        assert_eq!(snapshot.cases[0].observation.start, 0);
        assert_eq!(snapshot.cases[0].observation.goal, 2);
        assert!(!snapshot.cases[0].observation.solver_available);
        assert!(!snapshot.cases[0].observation.pair_available);
        assert!(snapshot.cases[1].observation.solver_available);

        let mut tampered = snapshot.clone();
        tampered.external_source.as_mut().unwrap().map_sha256 = "f".repeat(64);
        assert!(validate_snapshot(&tampered).is_ok());
        tampered.external_source.as_mut().unwrap().map_sha256 = "invalid".into();
        assert!(validate_snapshot(&tampered).is_err());

        let artifact_path = root.join("artifact.bundle");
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
            "praxis.movingai-evaluator-test",
            &model,
            1,
            &checkpoint,
        )
        .unwrap();
        let artifact =
            encode_jev_artifact_bundle(&manifest.to_json_bytes().unwrap(), &checkpoint).unwrap();
        fs::write(&artifact_path, &artifact).unwrap();
        let (report, _) = evaluate_files(
            &artifact_path,
            &sha256(&artifact),
            &snapshot_path,
            &snapshot_sha256,
            b"evaluator-binary-fixture",
        )
        .unwrap();
        assert_eq!(report.cases, 2);
        assert_eq!(report.max_inference_calls, MAX_MOVINGAI_CASES as u32);
        assert_eq!(report.snapshot_generator_id, MOVINGAI_SNAPSHOT_GENERATOR_ID);
        assert!(!report.independent_evaluation);
        assert!(report.independence_limit.contains("CGF-authored"));
        assert_eq!(report.feasible_dispatches, 2);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn movingai_snapshot_skips_scenarios_disconnected_by_the_local_crop() {
        let root = std::env::temp_dir().join(format!("movingai-crop-{}", uuid::Uuid::new_v4()));
        fs::create_dir(&root).unwrap();
        let map_path = root.join("blocked.map");
        let scenario_path = root.join("blocked.map.scen");
        let snapshot_path = root.join("snapshot.json");
        let map = b"type octile\nheight 4\nwidth 4\nmap\n.@..\n@@@@\n....\n....\n";
        let scenarios = b"version 1\n0 blocked.map 4 4 0 0 3 0 5.0\n";
        fs::write(&map_path, map).unwrap();
        fs::write(&scenario_path, scenarios).unwrap();

        let error =
            write_movingai_snapshot(&map_path, &scenario_path, &snapshot_path, 1).unwrap_err();
        assert!(error
            .to_string()
            .contains("produced 0 accepted local scenarios"));
        assert!(!snapshot_path.exists());
        fs::remove_dir_all(root).unwrap();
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
        assert_eq!(report.max_inference_calls, FIXED_CASES as u32);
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
