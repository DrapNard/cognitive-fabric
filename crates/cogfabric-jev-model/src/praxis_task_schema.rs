//! Task-specific Praxis contract for choosing a bounded native maze executor.
//!
//! This is separate from `praxis_schema`, whose observation describes the
//! two-task training simulator. A selected action is only a proposal; Rust
//! still checks candidate identity, remaining call budget and task policy.

use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};

pub const OBSERVATION_SCHEMA_ID: &str = "jev.praxis.maze_executor_dispatch/v1";
pub const ACTION_SCHEMA_ID: &str = "jev.praxis.maze_executor_dispatch.action/v1";
pub const CELL_COUNT: usize = 16;
pub const OBSERVATION_WIDTH: usize = CELL_COUNT * 3 + 4;
pub const ACTION_COUNT: usize = 3;
pub const MAX_TASK_CALLS: u8 = 32;
pub const PAIR_CALLS: u8 = 3;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
#[repr(usize)]
pub enum MazeExecutorAction {
    NativeSolver = 0,
    SolverCriticPair = 1,
    Reject = 2,
}

impl TryFrom<usize> for MazeExecutorAction {
    type Error = anyhow::Error;

    fn try_from(index: usize) -> Result<Self> {
        match index {
            0 => Ok(Self::NativeSolver),
            1 => Ok(Self::SolverCriticPair),
            2 => Ok(Self::Reject),
            _ => anyhow::bail!("Praxis emitted an unknown maze executor action"),
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct MazeExecutorObservation {
    /// Bit `i` is one when maze cell `i` is blocked.
    pub walls: u16,
    pub start: u8,
    pub goal: u8,
    /// True only when the exact registered candidate is loaded and admissible.
    pub solver_available: bool,
    /// True only when the exact registered pair is loaded and three calls fit.
    pub pair_available: bool,
    pub remaining_calls: u8,
    pub call_limit: u8,
}

impl MazeExecutorObservation {
    pub fn encode(self) -> Result<[f32; OBSERVATION_WIDTH]> {
        ensure!(
            (self.start as usize) < CELL_COUNT
                && (self.goal as usize) < CELL_COUNT
                && self.start != self.goal,
            "Maze executor positions are outside the task schema"
        );
        let start_blocked = self.walls & (1 << self.start) != 0;
        let goal_blocked = self.walls & (1 << self.goal) != 0;
        ensure!(
            !start_blocked && !goal_blocked,
            "Maze executor endpoints cannot be blocked"
        );
        ensure!(
            self.call_limit <= MAX_TASK_CALLS && self.remaining_calls <= self.call_limit,
            "Maze executor call budget is outside the task schema"
        );
        ensure!(
            !self.pair_available || self.remaining_calls >= PAIR_CALLS,
            "Pair dispatch is inadmissible under the remaining call budget"
        );

        let mut output = [0.0; OBSERVATION_WIDTH];
        for cell in 0..CELL_COUNT {
            output[cell] = ((self.walls >> cell) & 1) as f32;
            output[CELL_COUNT + cell] = (cell == self.start as usize) as u8 as f32;
            output[CELL_COUNT * 2 + cell] = (cell == self.goal as usize) as u8 as f32;
        }
        output[CELL_COUNT * 3] = self.solver_available as u8 as f32;
        output[CELL_COUNT * 3 + 1] = self.pair_available as u8 as f32;
        output[CELL_COUNT * 3 + 2] = self.remaining_calls as f32 / MAX_TASK_CALLS as f32;
        output[CELL_COUNT * 3 + 3] = self.call_limit as f32 / MAX_TASK_CALLS as f32;
        Ok(output)
    }

    /// Validate a proposed dispatch choice against exact executor availability.
    /// This does not grant model permissions or invoke the selected executor.
    pub fn validate_action(self, action: MazeExecutorAction) -> Result<()> {
        self.encode()?;
        match action {
            MazeExecutorAction::NativeSolver => ensure!(
                self.solver_available && self.remaining_calls >= 1,
                "Selected maze Solver is not available within the task budget"
            ),
            MazeExecutorAction::SolverCriticPair => ensure!(
                self.pair_available && self.remaining_calls >= PAIR_CALLS,
                "Selected Solver/Critic pair is not available within the task budget"
            ),
            MazeExecutorAction::Reject => {}
        }
        Ok(())
    }
}

/// Decode finite logits with stable lower-index tie breaking.
pub fn action_from_logits(logits: &[f32]) -> Result<MazeExecutorAction> {
    ensure!(
        logits.len() == ACTION_COUNT && logits.iter().all(|value| value.is_finite()),
        "Praxis maze executor logits do not match the action schema"
    );
    let selected = logits
        .iter()
        .enumerate()
        .max_by(|(left_index, left), (right_index, right)| {
            left.total_cmp(right)
                .then_with(|| right_index.cmp(left_index))
        })
        .map(|(index, _)| index)
        .ok_or_else(|| anyhow::anyhow!("Praxis maze executor has no action logits"))?;
    MazeExecutorAction::try_from(selected)
}

/// Select the highest-scoring route that is currently feasible. The raw
/// proposal remains observable so an unavailable model preference is not
/// hidden by the deterministic execution constraint.
pub fn select_feasible_action(
    logits: &[f32],
    observation: MazeExecutorObservation,
) -> Result<(
    MazeExecutorAction,
    MazeExecutorAction,
    Vec<MazeExecutorAction>,
)> {
    let proposed = action_from_logits(logits)?;
    observation.encode()?;

    let feasible = [
        observation.solver_available && observation.remaining_calls >= 1,
        observation.pair_available && observation.remaining_calls >= PAIR_CALLS,
        true,
    ];
    let mut masked = Vec::new();
    for (index, is_feasible) in feasible.iter().enumerate() {
        if !is_feasible {
            masked.push(MazeExecutorAction::try_from(index)?);
        }
    }
    let selected = logits
        .iter()
        .enumerate()
        .filter(|(index, _)| feasible[*index])
        .max_by(|(left_index, left), (right_index, right)| {
            left.total_cmp(right)
                .then_with(|| right_index.cmp(left_index))
        })
        .map(|(index, _)| MazeExecutorAction::try_from(index))
        .transpose()?
        .ok_or_else(|| anyhow::anyhow!("Praxis has no feasible maze route"))?;
    observation.validate_action(selected)?;
    Ok((proposed, selected, masked))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn observation() -> MazeExecutorObservation {
        MazeExecutorObservation {
            walls: (1 << 2) | (1 << 7),
            start: 0,
            goal: 15,
            solver_available: true,
            pair_available: true,
            remaining_calls: 3,
            call_limit: 8,
        }
    }

    #[test]
    fn encoder_has_stable_maze_and_resource_fields() {
        let encoded = observation().encode().unwrap();
        assert_eq!(encoded.len(), 52);
        assert_eq!(encoded[2], 1.0);
        assert_eq!(encoded[7], 1.0);
        assert_eq!(encoded[16], 1.0);
        assert_eq!(encoded[47], 1.0);
        assert_eq!(encoded[48], 1.0);
        assert_eq!(encoded[49], 1.0);
        assert_eq!(encoded[50], 3.0 / 32.0);
        assert_eq!(encoded[51], 8.0 / 32.0);
    }

    #[test]
    fn encoder_rejects_blocked_endpoints_and_inadmissible_pair_budget() {
        let mut blocked_start = observation();
        blocked_start.walls |= 1;
        assert!(blocked_start.encode().is_err());

        let mut blocked_goal = observation();
        blocked_goal.walls |= 1 << 15;
        assert!(blocked_goal.encode().is_err());

        let mut underfunded_pair = observation();
        underfunded_pair.remaining_calls = 2;
        assert!(underfunded_pair.encode().is_err());
    }

    #[test]
    fn action_decode_is_bounded_finite_and_stably_tied() {
        assert_eq!(
            action_from_logits(&[0.4, 0.4, 0.1]).unwrap(),
            MazeExecutorAction::NativeSolver
        );
        assert_eq!(
            action_from_logits(&[0.0, 0.7, 0.1]).unwrap(),
            MazeExecutorAction::SolverCriticPair
        );
        assert_eq!(
            action_from_logits(&[0.0, 0.1, 0.8]).unwrap(),
            MazeExecutorAction::Reject
        );
        assert!(action_from_logits(&[0.0, f32::NAN, 1.0]).is_err());
        assert!(action_from_logits(&[0.0, 1.0]).is_err());
        assert!(MazeExecutorAction::try_from(3).is_err());
    }

    #[test]
    fn action_validation_rejects_missing_experts_without_fallback() {
        let mut no_solver = observation();
        no_solver.solver_available = false;
        assert!(no_solver
            .validate_action(MazeExecutorAction::NativeSolver)
            .is_err());
        assert!(no_solver
            .validate_action(MazeExecutorAction::SolverCriticPair)
            .is_ok());
        assert!(no_solver
            .validate_action(MazeExecutorAction::Reject)
            .is_ok());

        let mut no_pair = observation();
        no_pair.pair_available = false;
        assert!(no_pair
            .validate_action(MazeExecutorAction::SolverCriticPair)
            .is_err());
        assert!(no_pair
            .validate_action(MazeExecutorAction::NativeSolver)
            .is_ok());
    }

    #[test]
    fn constrained_selection_masks_unavailable_routes_and_preserves_feasible_scores() {
        let mut pair_only = observation();
        pair_only.solver_available = false;
        let (proposed, selected, masked) =
            select_feasible_action(&[0.9, 0.8, 0.1], pair_only).unwrap();
        assert_eq!(proposed, MazeExecutorAction::NativeSolver);
        assert_eq!(selected, MazeExecutorAction::SolverCriticPair);
        assert_eq!(masked, vec![MazeExecutorAction::NativeSolver]);

        let mut solver_only = observation();
        solver_only.pair_available = false;
        let (_, selected, masked) = select_feasible_action(&[0.3, 0.9, 0.2], solver_only).unwrap();
        assert_eq!(selected, MazeExecutorAction::NativeSolver);
        assert_eq!(masked, vec![MazeExecutorAction::SolverCriticPair]);
    }

    #[test]
    fn constrained_selection_rejects_when_no_executor_fits_the_budget() {
        let no_executor = MazeExecutorObservation {
            walls: 0,
            start: 0,
            goal: 15,
            solver_available: false,
            pair_available: false,
            remaining_calls: 0,
            call_limit: 1,
        };
        let (proposed, selected, masked) =
            select_feasible_action(&[0.9, 0.8, 0.1], no_executor).unwrap();
        assert_eq!(proposed, MazeExecutorAction::NativeSolver);
        assert_eq!(selected, MazeExecutorAction::Reject);
        assert_eq!(
            masked,
            vec![
                MazeExecutorAction::NativeSolver,
                MazeExecutorAction::SolverCriticPair
            ]
        );
    }
}
