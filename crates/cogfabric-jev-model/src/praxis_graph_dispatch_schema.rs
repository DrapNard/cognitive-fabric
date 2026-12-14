//! Typed task contract for Praxis selection among graph-path executors.
//!
//! This schema is separate from the 4x4 maze dispatcher. It exposes bounded
//! graph structure, Rust-validated executor availability, and remaining task
//! budget. The returned action is only a proposal; Engine policy and the
//! compiled graph-path verifier remain authoritative.

use super::graph_path_schema::GraphPathTask;
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

pub const OBSERVATION_SCHEMA_ID: &str = "jev.praxis.graph_path_executor_dispatch/v1";
pub const ACTION_SCHEMA_ID: &str = "jev.praxis.graph_path_executor_dispatch.action/v1";
pub const OBSERVATION_WIDTH: usize = 13;
pub const ACTION_COUNT: usize = 3;
pub const MAX_TASK_CALLS: u8 = 32;
pub const MAX_TASK_CYCLES: u8 = 64;
pub const SOLVER_CALLS: u8 = 1;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
#[repr(usize)]
pub enum GraphExecutorAction {
    NativeSolver = 0,
    SolverCriticPair = 1,
    Reject = 2,
}

impl TryFrom<usize> for GraphExecutorAction {
    type Error = anyhow::Error;

    fn try_from(index: usize) -> Result<Self> {
        match index {
            0 => Ok(Self::NativeSolver),
            1 => Ok(Self::SolverCriticPair),
            2 => Ok(Self::Reject),
            _ => anyhow::bail!("Praxis emitted an unknown graph executor action"),
        }
    }
}

/// A fixed-width description of a validated graph task and admissible routes.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct GraphExecutorObservation {
    pub node_count: u8,
    pub edge_count: u16,
    pub start_out_degree: u8,
    pub goal_in_degree: u8,
    pub reachable_node_count: u8,
    pub goal_reachable: bool,
    pub direct_edge: bool,
    pub solver_available: bool,
    pub pair_available: bool,
    pub remaining_calls: u8,
    pub call_limit: u8,
    pub remaining_cycles: u8,
    pub cycle_limit: u8,
}

impl GraphExecutorObservation {
    pub fn from_task(
        task: &GraphPathTask,
        solver_available: bool,
        pair_available: bool,
        remaining_calls: u8,
        call_limit: u8,
        remaining_cycles: u8,
        cycle_limit: u8,
    ) -> Result<Self> {
        task.validate()?;
        let count = task.node_ids.len();
        let start_out_degree = task
            .edges
            .iter()
            .filter(|[from, _]| *from == task.start)
            .count();
        let goal_in_degree = task.edges.iter().filter(|[_, to]| *to == task.goal).count();
        let direct_edge = task
            .edges
            .iter()
            .any(|[from, to]| *from == task.start && *to == task.goal);
        let mut adjacency = vec![Vec::new(); count];
        for [from, to] in &task.edges {
            adjacency[*from].push(*to);
        }
        let mut visited = vec![false; count];
        visited[task.start] = true;
        let mut queue = VecDeque::from([task.start]);
        while let Some(node) = queue.pop_front() {
            for next in &adjacency[node] {
                if !visited[*next] {
                    visited[*next] = true;
                    queue.push_back(*next);
                }
            }
        }
        let reachable_node_count = visited.iter().filter(|reachable| **reachable).count();
        let observation = Self {
            node_count: u8::try_from(count)?,
            edge_count: u16::try_from(task.edges.len())?,
            start_out_degree: u8::try_from(start_out_degree)?,
            goal_in_degree: u8::try_from(goal_in_degree)?,
            reachable_node_count: u8::try_from(reachable_node_count)?,
            goal_reachable: visited[task.goal],
            direct_edge,
            solver_available,
            pair_available,
            remaining_calls,
            call_limit,
            remaining_cycles,
            cycle_limit,
        };
        observation.encode()?;
        Ok(observation)
    }

    pub fn encode(self) -> Result<[f32; OBSERVATION_WIDTH]> {
        ensure!(
            (1..=64).contains(&self.node_count)
                && self.edge_count <= 256
                && self.start_out_degree <= self.edge_count.min(64) as u8
                && self.goal_in_degree <= self.edge_count.min(64) as u8
                && (1..=self.node_count).contains(&self.reachable_node_count)
                && self.remaining_calls <= self.call_limit
                && self.call_limit <= MAX_TASK_CALLS
                && self.remaining_cycles <= self.cycle_limit
                && self.cycle_limit <= MAX_TASK_CYCLES,
            "Graph executor observation is outside its versioned task contract"
        );
        let normalized = |value: u8, maximum: u8| value as f32 / maximum.max(1) as f32;
        Ok([
            normalized(self.node_count, 64),
            self.edge_count as f32 / 256.0,
            normalized(self.start_out_degree, 64),
            normalized(self.goal_in_degree, 64),
            normalized(self.reachable_node_count, 64),
            self.goal_reachable as u8 as f32,
            self.direct_edge as u8 as f32,
            self.solver_available as u8 as f32,
            self.pair_available as u8 as f32,
            normalized(self.remaining_calls, MAX_TASK_CALLS),
            normalized(self.call_limit, MAX_TASK_CALLS),
            normalized(self.remaining_cycles, MAX_TASK_CYCLES),
            normalized(self.cycle_limit, MAX_TASK_CYCLES),
        ])
    }

    pub fn validate_action(self, action: GraphExecutorAction) -> Result<()> {
        self.encode()?;
        match action {
            GraphExecutorAction::NativeSolver => ensure!(
                self.solver_available && self.remaining_calls >= SOLVER_CALLS,
                "Selected graph Solver is not available within the task budget"
            ),
            GraphExecutorAction::SolverCriticPair => ensure!(
                self.pair_available,
                "Selected graph Solver/Critic pair is not available within the task budget"
            ),
            GraphExecutorAction::Reject => {}
        }
        Ok(())
    }
}

pub fn action_from_logits(logits: &[f32]) -> Result<GraphExecutorAction> {
    ensure!(
        logits.len() == ACTION_COUNT && logits.iter().all(|value| value.is_finite()),
        "Praxis graph executor logits do not match the action schema"
    );
    let selected = logits
        .iter()
        .enumerate()
        .max_by(|(left_index, left), (right_index, right)| {
            left.total_cmp(right)
                .then_with(|| right_index.cmp(left_index))
        })
        .map(|(index, _)| index)
        .ok_or_else(|| anyhow::anyhow!("Praxis graph executor has no action logits"))?;
    GraphExecutorAction::try_from(selected)
}

/// Preserve learned ordering while masking unavailable graph executor routes.
pub fn select_feasible_action(
    logits: &[f32],
    observation: GraphExecutorObservation,
) -> Result<(
    GraphExecutorAction,
    GraphExecutorAction,
    Vec<GraphExecutorAction>,
)> {
    let proposed = action_from_logits(logits)?;
    observation.encode()?;
    let feasible = [
        observation.solver_available && observation.remaining_calls >= SOLVER_CALLS,
        observation.pair_available,
        true,
    ];
    let mut masked = Vec::new();
    for (index, is_feasible) in feasible.iter().enumerate() {
        if !is_feasible {
            masked.push(GraphExecutorAction::try_from(index)?);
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
        .map(|(index, _)| index)
        .ok_or_else(|| anyhow::anyhow!("Praxis has no feasible graph executor action"))?;
    let action = GraphExecutorAction::try_from(selected)?;
    observation.validate_action(action)?;
    Ok((proposed, action, masked))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn task() -> GraphPathTask {
        GraphPathTask {
            node_ids: ["s", "a", "g", "x"].map(str::to_owned).to_vec(),
            edges: vec![[0, 1], [1, 2], [0, 2], [3, 0]],
            start: 0,
            goal: 2,
        }
    }

    fn observation(solver_available: bool, pair_available: bool) -> GraphExecutorObservation {
        GraphExecutorObservation::from_task(&task(), solver_available, pair_available, 8, 10, 8, 12)
            .unwrap()
    }

    #[test]
    fn graph_dispatch_encodes_bounded_structure_and_exact_budget_features() {
        let observation = observation(true, true);
        let encoded = observation.encode().unwrap();
        assert_eq!(encoded.len(), OBSERVATION_WIDTH);
        assert_eq!(observation.node_count, 4);
        assert_eq!(observation.edge_count, 4);
        assert_eq!(observation.reachable_node_count, 3);
        assert!(observation.goal_reachable && observation.direct_edge);
        assert_eq!(encoded[7], 1.0);
        assert_eq!(encoded[8], 1.0);
    }

    #[test]
    fn graph_dispatch_masks_unavailable_routes_and_keeps_raw_proposal() {
        let observation = observation(false, false);
        let (proposed, selected, masked) =
            select_feasible_action(&[9.0, 8.0, 0.0], observation).unwrap();
        assert_eq!(proposed, GraphExecutorAction::NativeSolver);
        assert_eq!(selected, GraphExecutorAction::Reject);
        assert_eq!(
            masked,
            vec![
                GraphExecutorAction::NativeSolver,
                GraphExecutorAction::SolverCriticPair
            ]
        );
    }

    #[test]
    fn graph_dispatch_rejects_malformed_and_over_budget_observations() {
        let mut invalid = observation(true, false);
        invalid.remaining_calls = invalid.call_limit + 1;
        assert!(invalid.encode().is_err());
        assert!(action_from_logits(&[0.0, f32::NAN, 1.0]).is_err());
        assert!(action_from_logits(&[0.0, 1.0]).is_err());
    }
}
