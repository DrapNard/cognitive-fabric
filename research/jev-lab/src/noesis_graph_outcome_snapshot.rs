//! External Moving AI grid inputs encoded as bounded graph-path tasks.
//!
//! The snapshot contains map topology and scenario endpoints only. Moving AI
//! does not supply CGF executor-availability or route-choice labels.

use anyhow::{ensure, Context, Result};
use cogfabric_jev_model::graph_path_schema::{
    GraphPathTask, GRAPH_PATH_EDGE_LIMIT, GRAPH_PATH_NODE_LIMIT,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeSet, VecDeque};

pub const FORMAT_VERSION: u16 = 1;
pub const GENERATOR_ID: &str = "jev_lab.noesis_graph_outcome_snapshot";
pub const GENERATOR_REVISION: &str = "1";
pub const MAX_SOURCE_BYTES: usize = 64 * 1024 * 1024;
pub const MAX_SNAPSHOT_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_CASES: usize = 2_000;
const CROP_WIDTH: usize = 8;
const MAX_MAP_CELLS: usize = 4_000_000;

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct MovingAiProvenance {
    pub map_filename: String,
    pub scenario_filename: String,
    pub map_url: String,
    pub scenario_url: String,
    pub map_sha256: String,
    pub scenario_sha256: String,
    pub license: String,
    pub attribution: String,
    pub citation: String,
    pub transformation: String,
    pub labels: String,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct GraphOutcomeCase {
    pub case_id: String,
    pub scenario_line: u32,
    pub task: GraphPathTask,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct GraphOutcomeSnapshot {
    pub format_version: u16,
    pub generator_id: String,
    pub generator_revision: String,
    pub split: String,
    pub provenance: MovingAiProvenance,
    pub cases: Vec<GraphOutcomeCase>,
}

#[derive(Debug)]
struct MovingAiGrid {
    width: usize,
    height: usize,
    cells: Vec<u8>,
}

/// Convert local Moving AI map/scenario files into a frozen graph-path
/// snapshot. Coordinates more than seven cells apart cannot fit in one
/// 8x8 window and are skipped. The source optimal-cost column is parsed for
/// validity but never used as a route or executor label.
pub fn snapshot_moving_ai(
    map_bytes: &[u8],
    scenario_bytes: &[u8],
    map_filename: &str,
    scenario_filename: &str,
    requested_cases: usize,
) -> Result<GraphOutcomeSnapshot> {
    ensure!(
        (1..=MAX_CASES).contains(&requested_cases)
            && map_bytes.len() <= MAX_SOURCE_BYTES
            && scenario_bytes.len() <= MAX_SOURCE_BYTES,
        "Moving AI graph input exceeds configured bounds"
    );
    validate_filename(map_filename, ".map")?;
    validate_filename(scenario_filename, ".scen")?;
    let grid = parse_map(map_bytes)?;
    let cases = scenario_cases(&grid, scenario_bytes, map_filename, requested_cases)?;
    let map_stem = map_filename.trim_end_matches(".map");
    let provenance = MovingAiProvenance {
        map_filename: map_filename.to_owned(),
        scenario_filename: scenario_filename.to_owned(),
        map_url: format!("https://www.movingai.com/benchmarks/room/{map_filename}.zip"),
        scenario_url: format!("https://www.movingai.com/benchmarks/room/{map_stem}.map-scen.zip"),
        map_sha256: sha256(map_bytes),
        scenario_sha256: sha256(scenario_bytes),
        license: "ODbL-1.0 (Moving AI benchmark page attribution)".into(),
        attribution: "Nathan Sturtevant / Moving AI Lab, room maps benchmark".into(),
        citation: "N. Sturtevant, Benchmarks for Grid-Based Pathfinding, Transactions on Computational Intelligence and AI in Games 4(2), 144-148, 2012.".into(),
        transformation: format!(
            "Each accepted scenario is represented by a fixed {CROP_WIDTH}x{CROP_WIDTH} window containing both endpoints, top-left anchored at the endpoints and clamped to map bounds. Passable cells are '.', 'G', and 'S'; all other supported symbols, including 'W', are blocked. Only cardinal moves are encoded as reciprocal directed edges. Cases outside the crop, with blocked endpoints, or locally disconnected are skipped. Moving AI's diagonal cost and optimal-cost field are not used; path lengths are recomputed by the graph evaluator."
        ),
        labels: "No executor availability or route-choice labels are imported. Availability scenarios and route selection are CGF-authored evaluator conditions.".into(),
    };
    let snapshot = GraphOutcomeSnapshot {
        format_version: FORMAT_VERSION,
        generator_id: GENERATOR_ID.into(),
        generator_revision: GENERATOR_REVISION.into(),
        split: "external_map_scenarios".into(),
        provenance,
        cases,
    };
    snapshot.validate()?;
    let bytes = serde_json::to_vec(&snapshot)?;
    ensure!(
        bytes.len() <= MAX_SNAPSHOT_BYTES,
        "graph outcome snapshot exceeds byte limit"
    );
    Ok(snapshot)
}

impl GraphOutcomeSnapshot {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.format_version == FORMAT_VERSION
                && self.generator_id == GENERATOR_ID
                && self.generator_revision == GENERATOR_REVISION
                && self.split == "external_map_scenarios"
                && (1..=MAX_CASES).contains(&self.cases.len()),
            "unsupported graph outcome snapshot contract"
        );
        validate_filename(&self.provenance.map_filename, ".map")?;
        validate_filename(&self.provenance.scenario_filename, ".scen")?;
        let map_stem = self.provenance.map_filename.trim_end_matches(".map");
        ensure!(
            is_sha256(&self.provenance.map_sha256)
                && is_sha256(&self.provenance.scenario_sha256)
                && self.provenance.scenario_filename
                    == format!("{}.scen", self.provenance.map_filename)
                && self.provenance.map_url
                    == format!(
                        "https://www.movingai.com/benchmarks/room/{}.zip",
                        self.provenance.map_filename
                    )
                && self.provenance.scenario_url
                    == format!("https://www.movingai.com/benchmarks/room/{map_stem}.map-scen.zip")
                && self.provenance.license == "ODbL-1.0 (Moving AI benchmark page attribution)"
                && self.provenance.attribution.contains("Moving AI Lab")
                && self.provenance.citation.contains("Sturtevant")
                && self.provenance.labels.contains("CGF-authored"),
            "graph outcome source provenance is incomplete"
        );
        let mut ids = BTreeSet::new();
        for case in &self.cases {
            ensure!(
                !case.case_id.is_empty()
                    && case.case_id.len() <= 96
                    && case
                        .case_id
                        .bytes()
                        .all(|byte| { byte.is_ascii_alphanumeric() || b"._:-".contains(&byte) })
                    && ids.insert(case.case_id.as_str())
                    && case.scenario_line > 1,
                "invalid or duplicate graph outcome case identity"
            );
            case.task.validate()?;
            ensure!(
                case.task.node_ids.len() <= GRAPH_PATH_NODE_LIMIT
                    && case.task.edges.len() <= GRAPH_PATH_EDGE_LIMIT
                    && shortest_distance(&case.task)?.is_some(),
                "external graph case must be bounded and locally reachable"
            );
        }
        Ok(())
    }

    pub fn to_json_bytes(&self) -> Result<Vec<u8>> {
        self.validate()?;
        let bytes = serde_json::to_vec_pretty(self)?;
        ensure!(
            bytes.len() <= MAX_SNAPSHOT_BYTES,
            "graph outcome snapshot exceeds byte limit"
        );
        Ok(bytes)
    }
}

fn parse_map(bytes: &[u8]) -> Result<MovingAiGrid> {
    let text = std::str::from_utf8(bytes)?;
    let mut lines = text.lines();
    ensure!(
        lines.next() == Some("type octile"),
        "unsupported Moving AI map type"
    );
    let height = parse_dimension(lines.next(), "height")?;
    let width = parse_dimension(lines.next(), "width")?;
    ensure!(
        lines.next() == Some("map"),
        "Moving AI map is missing its grid marker"
    );
    ensure!(
        width > 0
            && height > 0
            && width
                .checked_mul(height)
                .is_some_and(|n| n <= MAX_MAP_CELLS),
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
            row.len() == width
                && row
                    .bytes()
                    .all(|cell| matches!(cell, b'.' | b'G' | b'@' | b'O' | b'T' | b'S' | b'W')),
            "Moving AI map row has invalid width or symbols"
        );
        cells.extend_from_slice(row.as_bytes());
    }
    Ok(MovingAiGrid {
        width,
        height,
        cells,
    })
}

fn parse_dimension(line: Option<&str>, key: &str) -> Result<usize> {
    let mut fields = line
        .context("Moving AI map is missing a dimension")?
        .split_ascii_whitespace();
    ensure!(
        fields.next() == Some(key),
        "Moving AI map dimension key is invalid"
    );
    let value = fields
        .next()
        .context("Moving AI map dimension has no value")?
        .parse::<usize>()?;
    ensure!(
        fields.next().is_none(),
        "Moving AI map dimension has extra fields"
    );
    Ok(value)
}

fn scenario_cases(
    grid: &MovingAiGrid,
    bytes: &[u8],
    map_filename: &str,
    requested: usize,
) -> Result<Vec<GraphOutcomeCase>> {
    let mut lines = std::str::from_utf8(bytes)?.lines();
    ensure!(
        matches!(lines.next(), Some("version 1" | "version 1.0")),
        "unsupported Moving AI scenario version"
    );
    let mut cases = Vec::with_capacity(requested);
    for (index, line) in lines.enumerate() {
        ensure!(
            line.len() <= 1024,
            "Moving AI scenario row exceeds its byte limit"
        );
        let fields = line.split_ascii_whitespace().collect::<Vec<_>>();
        ensure!(
            fields.len() == 9,
            "Moving AI scenario row must contain nine fields"
        );
        fields[0].parse::<u32>()?;
        ensure!(
            std::path::Path::new(fields[1])
                .file_name()
                .and_then(|name| name.to_str())
                == Some(map_filename),
            "Moving AI scenario references a different map"
        );
        ensure!(
            fields[2].parse::<usize>()? == grid.width && fields[3].parse::<usize>()? == grid.height,
            "Moving AI scenario dimensions do not match its map"
        );
        let start_x = fields[4].parse::<usize>()?;
        let start_y = fields[5].parse::<usize>()?;
        let goal_x = fields[6].parse::<usize>()?;
        let goal_y = fields[7].parse::<usize>()?;
        let source_cost = fields[8].parse::<f64>()?;
        ensure!(
            source_cost.is_finite() && source_cost >= 0.0,
            "scenario optimal cost is invalid"
        );
        if start_x >= grid.width
            || goal_x >= grid.width
            || start_y >= grid.height
            || goal_y >= grid.height
            || start_x.abs_diff(goal_x) >= CROP_WIDTH
            || start_y.abs_diff(goal_y) >= CROP_WIDTH
            || (start_x == goal_x && start_y == goal_y)
        {
            continue;
        }
        let origin_x = start_x
            .min(goal_x)
            .min(grid.width.saturating_sub(CROP_WIDTH));
        let origin_y = start_y
            .min(goal_y)
            .min(grid.height.saturating_sub(CROP_WIDTH));
        let width = CROP_WIDTH.min(grid.width);
        let height = CROP_WIDTH.min(grid.height);
        let end_x = origin_x + width;
        let end_y = origin_y + height;
        if start_x < origin_x
            || goal_x < origin_x
            || start_x >= end_x
            || goal_x >= end_x
            || start_y < origin_y
            || goal_y < origin_y
            || start_y >= end_y
            || goal_y >= end_y
        {
            continue;
        }
        let mut coordinates = Vec::new();
        let mut indices = vec![None; width * height];
        for y in 0..height {
            for x in 0..width {
                let gx = origin_x + x;
                let gy = origin_y + y;
                let cell = grid.cells[gy * grid.width + gx];
                if is_passable(cell) {
                    let node = coordinates.len();
                    coordinates.push((x, y));
                    indices[y * width + x] = Some(node);
                }
            }
        }
        let Some(start) = indices[(start_y - origin_y) * width + start_x - origin_x] else {
            continue;
        };
        let Some(goal) = indices[(goal_y - origin_y) * width + goal_x - origin_x] else {
            continue;
        };
        if coordinates.len() > GRAPH_PATH_NODE_LIMIT || start == goal {
            continue;
        }
        let mut edges = BTreeSet::new();
        for (node, (x, y)) in coordinates.iter().copied().enumerate() {
            for (nx, ny) in [
                (x.wrapping_sub(1), y),
                (x + 1, y),
                (x, y.wrapping_sub(1)),
                (x, y + 1),
            ] {
                if nx < width && ny < height {
                    if let Some(next) = indices[ny * width + nx] {
                        edges.insert([node, next]);
                    }
                }
            }
        }
        let task = GraphPathTask {
            node_ids: coordinates
                .iter()
                .map(|(x, y)| format!("c{x}_{y}"))
                .collect(),
            edges: edges.into_iter().collect(),
            start,
            goal,
        };
        if task.edges.len() > GRAPH_PATH_EDGE_LIMIT || shortest_distance(&task)?.is_none() {
            continue;
        }
        cases.push(GraphOutcomeCase {
            case_id: format!("movingai:{:06}", index + 2),
            scenario_line: u32::try_from(index + 2)?,
            task,
        });
        if cases.len() == requested {
            break;
        }
    }
    ensure!(
        cases.len() == requested,
        "Moving AI inputs produced {} accepted graph scenarios; {requested} were requested",
        cases.len()
    );
    Ok(cases)
}

fn is_passable(cell: u8) -> bool {
    matches!(cell, b'.' | b'G' | b'S')
}

fn shortest_distance(task: &GraphPathTask) -> Result<Option<usize>> {
    task.validate()?;
    let mut distances = vec![None; task.node_ids.len()];
    distances[task.start] = Some(0_usize);
    let mut queue = VecDeque::from([task.start]);
    while let Some(node) = queue.pop_front() {
        let next_distance = distances[node].context("queued graph node has no distance")? + 1;
        for [from, to] in &task.edges {
            if *from == node && distances[*to].is_none() {
                distances[*to] = Some(next_distance);
                queue.push_back(*to);
            }
        }
    }
    Ok(distances[task.goal])
}

fn validate_filename(value: &str, suffix: &str) -> Result<()> {
    ensure!(
        value.len() <= 128
            && value.ends_with(suffix)
            && !value.starts_with('.')
            && value
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || b"._-".contains(&byte)),
        "Moving AI filename is invalid"
    );
    Ok(())
}

pub fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
fn is_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moving_ai_graph_snapshot_keeps_map_provenance_without_importing_labels() {
        let map = b"type octile\nheight 3\nwidth 4\nmap\n....\n.W..\n....\n";
        let scen = b"version 1\n0 test.map 4 3 0 0 3 2 4.2\n";
        let snapshot = snapshot_moving_ai(map, scen, "test.map", "test.map.scen", 1).unwrap();
        snapshot.validate().unwrap();
        assert_eq!(snapshot.provenance.map_sha256, sha256(map));
        assert_eq!(snapshot.provenance.scenario_sha256, sha256(scen));
        assert_eq!(snapshot.cases[0].task.node_ids.len(), 11);
        assert_eq!(snapshot.cases[0].task.start, 0);
        assert_eq!(snapshot.cases[0].task.goal, 10);
        assert!(snapshot.provenance.labels.contains("CGF-authored"));
        assert!(!snapshot.provenance.transformation.contains("teacher"));
    }

    #[test]
    fn moving_ai_graph_snapshot_rejects_bad_source_binding_and_unreachable_cases() {
        let map = b"type octile\nheight 2\nwidth 3\nmap\n.W.\n...\n";
        let scen = b"version 1\n0 test.map 3 2 0 0 2 0 2.0\n";
        assert!(snapshot_moving_ai(map, scen, "other.map", "test.map.scen", 1).is_err());
        let reachable_scen = b"version 1\n0 test.map 3 2 0 0 2 1 3.0\n";
        let result = snapshot_moving_ai(map, reachable_scen, "test.map", "test.map.scen", 1);
        assert!(result.is_ok());
        let disconnected_map = b"type octile\nheight 1\nwidth 3\nmap\n.W.\n";
        let disconnected_scen = b"version 1\n0 test.map 3 1 0 0 2 0 2.0\n";
        assert!(snapshot_moving_ai(
            disconnected_map,
            disconnected_scen,
            "test.map",
            "test.map.scen",
            1
        )
        .is_err());
    }
}
