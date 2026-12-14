//! Typed bounded task contract for the experimental 6x6 ordered-waypoint Planner.

use super::modular_noesis::{ModularNoesisInput, NoesisMechanism};
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};

pub const WAYPOINT6X6_PLANNER_SCHEMA_ID: &str = "jev.noesis.grid36-waypoint-planner/v1";
pub const WAYPOINT6X6_REFLECTOR_SCHEMA_ID: &str = "jev.noesis.grid36-waypoint-reflector/v1";
pub const WAYPOINT6X6_SIDE: usize = 6;
pub const WAYPOINT6X6_CELLS: usize = WAYPOINT6X6_SIDE * WAYPOINT6X6_SIDE;
pub const WAYPOINT6X6_OBSERVATION_WIDTH: usize = 10;
pub const WAYPOINT6X6_CANDIDATE_WIDTH: usize = 3;
pub const WAYPOINT6X6_HIDDEN_WIDTH: usize = 32;
pub const WAYPOINT6X6_MESSAGE_WIDTH: usize = 8;
pub const WAYPOINT6X6_OUTPUT_WIDTH: usize = 5;
pub const WAYPOINT6X6_MAX_ROUTE_STEPS: usize = 2 * WAYPOINT6X6_CELLS;
const WAYPOINT6X6_REFLECTOR_MAX_CELL_VISITS: f32 = 32.0;

/// A bounded grid task with two mandatory, ordered intermediate cells.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Waypoint6x6Task {
    pub walls: Vec<bool>,
    pub start: usize,
    pub waypoint_a: usize,
    pub waypoint_b: usize,
    pub goal: usize,
}

impl Waypoint6x6Task {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.walls.len() == WAYPOINT6X6_CELLS
                && [self.start, self.waypoint_a, self.waypoint_b, self.goal]
                    .iter()
                    .all(|cell| *cell < WAYPOINT6X6_CELLS)
                && self.start != self.waypoint_a
                && self.start != self.waypoint_b
                && self.start != self.goal
                && self.waypoint_a != self.waypoint_b
                && self.waypoint_a != self.goal
                && self.waypoint_b != self.goal
                && [self.start, self.waypoint_a, self.waypoint_b, self.goal]
                    .iter()
                    .all(|cell| !self.walls[*cell]),
            "Invalid 6x6 waypoint task dimensions or endpoints"
        );
        ensure!(
            reachable(&self.walls, self.start, self.waypoint_a)
                && reachable(&self.walls, self.waypoint_a, self.waypoint_b)
                && reachable(&self.walls, self.waypoint_b, self.goal),
            "Ordered waypoints must be reachable through unblocked grid cells"
        );
        Ok(())
    }

    /// Encode the trainer's exact ten per-cell features and relation mask.
    pub fn model_input(
        &self,
        current: usize,
        stage: usize,
    ) -> Result<(ModularNoesisInput, Vec<u8>)> {
        self.validate()?;
        ensure!(
            current < WAYPOINT6X6_CELLS && stage < 3,
            "Current cell or waypoint stage is outside the task contract"
        );
        let mut observation = vec![0.0; WAYPOINT6X6_CELLS * WAYPOINT6X6_OBSERVATION_WIDTH];
        let mut attention = vec![0_u8; WAYPOINT6X6_CELLS * WAYPOINT6X6_CELLS];
        for cell in 0..WAYPOINT6X6_CELLS {
            let base = cell * WAYPOINT6X6_OBSERVATION_WIDTH;
            observation[base] = 1.0;
            observation[base + 1] = f32::from(self.walls[cell]);
            observation[base + 2] = f32::from(cell == self.start);
            observation[base + 3] = f32::from(cell == self.waypoint_a);
            observation[base + 4] = f32::from(cell == self.waypoint_b);
            observation[base + 5] = f32::from(cell == self.goal);
            observation[base + 6] = f32::from(cell == current);
            observation[base + 7] = f32::from(stage == 0);
            observation[base + 8] = f32::from(stage == 1);
            observation[base + 9] = f32::from(stage == 2);
            attention[cell * WAYPOINT6X6_CELLS + cell] = 1;
            if !self.walls[cell] {
                for next in grid_neighbors(cell) {
                    if !self.walls[next] {
                        attention[cell * WAYPOINT6X6_CELLS + next] = 1;
                    }
                }
            }
        }
        Ok((
            ModularNoesisInput::new(
                observation,
                vec![0.0; WAYPOINT6X6_CELLS * WAYPOINT6X6_CANDIDATE_WIDTH],
            ),
            attention,
        ))
    }

    /// Encode one bounded candidate prefix using the waypoint Reflector's
    /// training contract. Repeated and blocked cells are retained so the role
    /// can diagnose failures; they remain untrusted input for the host checker.
    pub fn reflector_input(
        &self,
        current: usize,
        stage: usize,
        visible_prefix: &[usize],
    ) -> Result<(ModularNoesisInput, Vec<u8>)> {
        ensure!(
            !visible_prefix.is_empty()
                && visible_prefix.len() <= WAYPOINT6X6_MAX_ROUTE_STEPS
                && visible_prefix.last() == Some(&current)
                && visible_prefix.iter().all(|cell| *cell < WAYPOINT6X6_CELLS),
            "Reflector candidate prefix is empty, oversized, or outside the task contract"
        );
        let (mut input, attention_mask) = self.model_input(current, stage)?;
        for (time, cell) in visible_prefix.iter().copied().enumerate() {
            let base = cell * WAYPOINT6X6_CANDIDATE_WIDTH;
            input.candidate_features[base] = (time + 1) as f32 / WAYPOINT6X6_MAX_ROUTE_STEPS as f32;
            input.candidate_features[base + 1] = (input.candidate_features[base + 1] + 1.0)
                .min(WAYPOINT6X6_REFLECTOR_MAX_CELL_VISITS);
        }
        input.candidate_features[current * WAYPOINT6X6_CANDIDATE_WIDTH + 2] = 1.0;
        Ok((input, attention_mask))
    }

    /// Decode one of the model's five actions as an untrusted adjacent move.
    pub fn apply_action(&self, current: usize, action: usize) -> Result<usize> {
        self.validate()?;
        ensure!(
            current < WAYPOINT6X6_CELLS,
            "Current cell is outside the grid"
        );
        let row = current / WAYPOINT6X6_SIDE;
        let col = current % WAYPOINT6X6_SIDE;
        let next = match action {
            0 if row > 0 => current - WAYPOINT6X6_SIDE,
            1 if col + 1 < WAYPOINT6X6_SIDE => current + 1,
            2 if row + 1 < WAYPOINT6X6_SIDE => current + WAYPOINT6X6_SIDE,
            3 if col > 0 => current - 1,
            _ => anyhow::bail!("Planner action is not a legal grid move"),
        };
        ensure!(!self.walls[next], "Planner action enters a blocked cell");
        Ok(next)
    }

    /// Independently verify route legality and ordered waypoint completion.
    pub fn verify_route(&self, route: &[usize]) -> Result<()> {
        self.validate()?;
        ensure!(
            (2..=WAYPOINT6X6_MAX_ROUTE_STEPS).contains(&route.len())
                && route.first() == Some(&self.start)
                && route.last() == Some(&self.goal),
            "Planner route has invalid endpoints or length"
        );
        let mut seen = [false; WAYPOINT6X6_CELLS];
        let mut stage = 0;
        for (index, cell) in route.iter().copied().enumerate() {
            ensure!(
                cell < WAYPOINT6X6_CELLS && !self.walls[cell] && !seen[cell],
                "Planner route contains a blocked, out-of-range, or repeated cell"
            );
            seen[cell] = true;
            if index > 0 {
                ensure!(
                    grid_neighbors(route[index - 1]).contains(&cell),
                    "Planner route contains a non-adjacent move"
                );
            }
            if stage == 0 && cell == self.waypoint_a {
                stage = 1;
            } else if stage == 1 && cell == self.waypoint_b {
                stage = 2;
            } else if stage == 2 && cell == self.goal {
                stage = 3;
            }
            ensure!(
                index + 1 == route.len() || cell != self.goal,
                "Planner route reaches the goal before its end"
            );
        }
        ensure!(stage == 3, "Planner route missed the ordered waypoints");
        Ok(())
    }
}

pub fn candidate_matches_waypoint_planner(
    capability: &str,
    mechanism: NoesisMechanism,
    manifest: &super::modular_noesis::ModularNoesisManifest,
) -> bool {
    capability == "waypoint.plan"
        && mechanism == NoesisMechanism::Planner
        && manifest.task_schema_id.as_deref() == Some(WAYPOINT6X6_PLANNER_SCHEMA_ID)
        && manifest.observation_width == WAYPOINT6X6_OBSERVATION_WIDTH
        && manifest.candidate_width == WAYPOINT6X6_CANDIDATE_WIDTH
        && manifest.hidden_width == WAYPOINT6X6_HIDDEN_WIDTH
        && manifest.message_width == WAYPOINT6X6_MESSAGE_WIDTH
        && manifest.output_width == WAYPOINT6X6_OUTPUT_WIDTH
}

pub fn candidate_matches_waypoint_reflector(
    capability: &str,
    mechanism: NoesisMechanism,
    manifest: &super::modular_noesis::ModularNoesisManifest,
) -> bool {
    capability == "waypoint.reflect"
        && mechanism == NoesisMechanism::Reflector
        && manifest.task_schema_id.as_deref() == Some(WAYPOINT6X6_REFLECTOR_SCHEMA_ID)
        && manifest.observation_width == WAYPOINT6X6_OBSERVATION_WIDTH
        && manifest.candidate_width == WAYPOINT6X6_CANDIDATE_WIDTH
        && manifest.hidden_width == WAYPOINT6X6_HIDDEN_WIDTH
        && manifest.message_width == WAYPOINT6X6_MESSAGE_WIDTH
        && manifest.output_width == WAYPOINT6X6_OUTPUT_WIDTH
}

fn grid_neighbors(cell: usize) -> Vec<usize> {
    let row = cell / WAYPOINT6X6_SIDE;
    let col = cell % WAYPOINT6X6_SIDE;
    let mut neighbors = Vec::with_capacity(4);
    if row > 0 {
        neighbors.push(cell - WAYPOINT6X6_SIDE);
    }
    if col + 1 < WAYPOINT6X6_SIDE {
        neighbors.push(cell + 1);
    }
    if row + 1 < WAYPOINT6X6_SIDE {
        neighbors.push(cell + WAYPOINT6X6_SIDE);
    }
    if col > 0 {
        neighbors.push(cell - 1);
    }
    neighbors
}

fn reachable(walls: &[bool], start: usize, goal: usize) -> bool {
    let mut seen = [false; WAYPOINT6X6_CELLS];
    let mut queue = std::collections::VecDeque::from([start]);
    seen[start] = true;
    while let Some(cell) = queue.pop_front() {
        if cell == goal {
            return true;
        }
        for next in grid_neighbors(cell) {
            if !walls[next] && !seen[next] {
                seen[next] = true;
                queue.push_back(next);
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    fn task() -> Waypoint6x6Task {
        Waypoint6x6Task {
            walls: vec![false; WAYPOINT6X6_CELLS],
            start: 0,
            waypoint_a: 2,
            waypoint_b: 20,
            goal: 35,
        }
    }

    #[test]
    fn encodes_trainer_contract_and_decodes_only_legal_moves() {
        let task = task();
        let (input, relation) = task.model_input(1, 0).unwrap();
        assert_eq!(input.observation_features.len(), WAYPOINT6X6_CELLS * 10);
        assert_eq!(input.candidate_features.len(), WAYPOINT6X6_CELLS * 3);
        assert_eq!(relation.len(), WAYPOINT6X6_CELLS * WAYPOINT6X6_CELLS);
        assert_eq!(
            &input.observation_features[10..20],
            &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0]
        );
        assert_eq!(relation[WAYPOINT6X6_CELLS + 7], 1);
        assert_eq!(task.apply_action(1, 1).unwrap(), 2);
        assert!(task.apply_action(0, 3).is_err());
    }

    #[test]
    fn reflector_encoder_preserves_repeated_and_wall_cells_for_diagnosis() {
        let mut task = task();
        task.walls[13] = true;
        let prefix = [0, 1, 1, 13];
        let (input, relation) = task.reflector_input(13, 1, &prefix).unwrap();
        input
            .validate(NoesisMechanism::Reflector)
            .expect("the shared Reflector tensor must match its model input bound");

        assert_eq!(
            input.observation_features[13 * WAYPOINT6X6_OBSERVATION_WIDTH + 1],
            1.0
        );
        assert_eq!(
            input.observation_features[13 * WAYPOINT6X6_OBSERVATION_WIDTH + 6],
            1.0
        );
        assert_eq!(
            input.candidate_features[1 * WAYPOINT6X6_CANDIDATE_WIDTH],
            3.0 / 72.0
        );
        assert_eq!(
            input.candidate_features[1 * WAYPOINT6X6_CANDIDATE_WIDTH + 1],
            2.0
        );
        assert_eq!(
            input.candidate_features[13 * WAYPOINT6X6_CANDIDATE_WIDTH],
            4.0 / 72.0
        );
        assert_eq!(
            input.candidate_features[13 * WAYPOINT6X6_CANDIDATE_WIDTH + 2],
            1.0
        );
        assert_eq!(relation[13 * WAYPOINT6X6_CELLS + 13], 1);
    }

    #[test]
    fn reflector_prefix_is_bounded_and_saturates_visit_counts() {
        let task = task();
        let long_loop = vec![0; WAYPOINT6X6_REFLECTOR_MAX_CELL_VISITS as usize + 8];
        let (input, _) = task.reflector_input(0, 0, &long_loop).unwrap();
        assert_eq!(
            input.candidate_features[1],
            WAYPOINT6X6_REFLECTOR_MAX_CELL_VISITS
        );
        assert!(task.reflector_input(0, 0, &[]).is_err());
        assert!(task.reflector_input(1, 0, &[0]).is_err());
        assert!(task.reflector_input(0, 0, &[WAYPOINT6X6_CELLS]).is_err());
        assert!(task
            .reflector_input(0, 0, &vec![0; WAYPOINT6X6_MAX_ROUTE_STEPS + 1])
            .is_err());
    }

    #[test]
    fn verifier_rejects_bad_order_loops_walls_and_non_edges() {
        let mut blocked = task();
        blocked.walls[8] = true;
        assert!(blocked
            .verify_route(&[0, 1, 2, 8, 14, 20, 26, 32, 33, 34, 35])
            .is_err());
        let task = task();
        task.verify_route(&[0, 1, 2, 8, 14, 20, 26, 32, 33, 34, 35])
            .unwrap();
        assert!(task
            .verify_route(&[0, 1, 2, 8, 14, 20, 26, 32, 33, 34, 35, 33, 34, 35])
            .is_err());
        assert!(task
            .verify_route(&[0, 1, 2, 8, 14, 20, 26, 32, 35])
            .is_err());
        assert!(task
            .verify_route(&[0, 6, 12, 18, 19, 20, 14, 8, 2, 3, 4, 5, 11, 17, 23, 29, 35])
            .is_err());
    }

    #[test]
    fn validates_exact_candidate_schema() {
        let device = super::super::cpu_device();
        let model = super::super::modular_noesis::ModularNoesisModel::new(
            NoesisMechanism::Planner,
            WAYPOINT6X6_OBSERVATION_WIDTH,
            WAYPOINT6X6_CANDIDATE_WIDTH,
            WAYPOINT6X6_HIDDEN_WIDTH,
            WAYPOINT6X6_MESSAGE_WIDTH,
            WAYPOINT6X6_OUTPUT_WIDTH,
            &device,
        )
        .unwrap();
        let checkpoint = super::super::checkpoint_bytes(&model).unwrap();
        let mut manifest = super::super::modular_noesis::ModularNoesisManifest::for_model(
            "waypoint-planner-test",
            NoesisMechanism::Planner,
            &model,
            1,
            &checkpoint,
        );
        manifest.task_schema_id = Some(WAYPOINT6X6_PLANNER_SCHEMA_ID.into());
        assert!(candidate_matches_waypoint_planner(
            "waypoint.plan",
            NoesisMechanism::Planner,
            &manifest
        ));
        assert!(!candidate_matches_waypoint_planner(
            "waypoint.plan",
            NoesisMechanism::Reflector,
            &manifest
        ));

        let reflector = super::super::modular_noesis::ModularNoesisModel::new(
            NoesisMechanism::Reflector,
            WAYPOINT6X6_OBSERVATION_WIDTH,
            WAYPOINT6X6_CANDIDATE_WIDTH,
            WAYPOINT6X6_HIDDEN_WIDTH,
            WAYPOINT6X6_MESSAGE_WIDTH,
            WAYPOINT6X6_OUTPUT_WIDTH,
            &device,
        )
        .unwrap();
        let reflector_checkpoint = super::super::checkpoint_bytes(&reflector).unwrap();
        let mut reflector_manifest = super::super::modular_noesis::ModularNoesisManifest::for_model(
            "waypoint-reflector-test",
            NoesisMechanism::Reflector,
            &reflector,
            1,
            &reflector_checkpoint,
        );
        reflector_manifest.task_schema_id = Some(WAYPOINT6X6_REFLECTOR_SCHEMA_ID.into());
        assert!(candidate_matches_waypoint_reflector(
            "waypoint.reflect",
            NoesisMechanism::Reflector,
            &reflector_manifest
        ));
        assert!(reflector_manifest.to_json_bytes().is_ok());
        assert!(!candidate_matches_waypoint_reflector(
            "waypoint.reflect",
            NoesisMechanism::Planner,
            &reflector_manifest
        ));
    }
}
