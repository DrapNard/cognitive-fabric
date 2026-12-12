//! Typed observation and action contract for the experimental orchestration policy.
//!
//! This contract describes the two-task training simulator. It is not a
//! general CGF task or permission schema and must not be used to authorize
//! execution actions.
use anyhow::{ensure, Result};
use serde::Serialize;

pub const OBSERVATION_SCHEMA_ID: &str = "jev.praxis.orchestration.simulator/v1";
pub const ACTION_SCHEMA_ID: &str = "jev.praxis.orchestration.action/v1";
pub const TASK_COUNT: usize = 2;
pub const EXPERT_COUNT: usize = 3;
pub const HEADER_WIDTH: usize = 17;
pub const TASK_FEATURE_WIDTH: usize = 8;
pub const OBSERVATION_WIDTH: usize = HEADER_WIDTH + TASK_COUNT * TASK_FEATURE_WIDTH;
pub const ACTION_COUNT: usize = 12;
pub const INITIAL_BUDGET: u8 = 12;
pub const MAX_HORIZON: u8 = 28;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
#[repr(usize)]
pub enum PraxisAction {
    Decompose = 0,
    RouteExpert0 = 1,
    RouteExpert1 = 2,
    RouteExpert2 = 3,
    AllocateSmall = 4,
    AllocateLarge = 5,
    UseTool = 6,
    Execute = 7,
    Verify = 8,
    Recover = 9,
    SelectOtherTask = 10,
    Stop = 11,
}

impl PraxisAction {
    pub fn from(index: usize) -> Self {
        match index {
            0 => Self::Decompose,
            1 => Self::RouteExpert0,
            2 => Self::RouteExpert1,
            3 => Self::RouteExpert2,
            4 => Self::AllocateSmall,
            5 => Self::AllocateLarge,
            6 => Self::UseTool,
            7 => Self::Execute,
            8 => Self::Verify,
            9 => Self::Recover,
            10 => Self::SelectOtherTask,
            _ => Self::Stop,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TaskObservation {
    /// Simulator expert category in `[0, EXPERT_COUNT)`.
    pub required_expert: usize,
    /// Difficulty and uncertainty values are normalized to `[0, 1]`.
    pub difficulty: f32,
    pub uncertainty: f32,
    pub tool_available: bool,
    pub verified: bool,
    /// Dependency index, or `None` when the task has no dependency.
    pub dependency: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PraxisObservation {
    pub decomposed: bool,
    pub allocated_slots: u8,
    pub compute_left: u8,
    pub budget: u8,
    pub tool_calls_left: u8,
    pub evidence_count: u8,
    pub active_task: usize,
    pub invalid_actions: u8,
    pub verified_tasks: u8,
    pub failed_tasks: u8,
    pub active_expert: Option<usize>,
    /// `1.0` means no outcome, `-1.0` means failure, `0.5` means success.
    pub active_outcome: f32,
    pub active_attempts: u8,
    pub active_tool_used: bool,
    pub active_verification_completed: bool,
    pub tasks: [TaskObservation; TASK_COUNT],
}

impl PraxisObservation {
    pub fn encode(self) -> Result<[f32; OBSERVATION_WIDTH]> {
        ensure!(
            self.allocated_slots <= 4
                && self.compute_left <= 4
                && self.budget <= INITIAL_BUDGET
                && self.tool_calls_left <= 2
                && self.evidence_count as usize <= TASK_COUNT
                && self.active_task < TASK_COUNT
                && self.invalid_actions <= MAX_HORIZON
                && self.verified_tasks as usize <= TASK_COUNT
                && self.failed_tasks as usize <= TASK_COUNT
                && self.active_expert.is_none_or(|value| value < EXPERT_COUNT)
                && matches!(self.active_outcome, 1.0 | -1.0 | 0.5)
                && self.active_attempts <= 2,
            "Praxis orchestration header is outside schema bounds"
        );
        let mut output = [0.0; OBSERVATION_WIDTH];
        output[0] = self.decomposed as u8 as f32;
        output[1] = self.allocated_slots as f32 / 4.0;
        output[2] = self.compute_left as f32 / 4.0;
        output[3] = self.budget as f32 / INITIAL_BUDGET as f32;
        output[4] = self.tool_calls_left as f32 / 2.0;
        output[5] = self.evidence_count as f32 / TASK_COUNT as f32;
        output[6] = self.active_task as f32 / (TASK_COUNT - 1) as f32;
        output[7] = self.invalid_actions as f32 / MAX_HORIZON as f32;
        output[8] = self.verified_tasks as f32 / TASK_COUNT as f32;
        output[9] = self.failed_tasks as f32 / TASK_COUNT as f32;
        if let Some(expert) = self.active_expert {
            output[10 + expert] = 1.0;
        }
        output[13] = self.active_outcome;
        output[14] = self.active_attempts as f32 / 2.0;
        output[15] = self.active_tool_used as u8 as f32;
        output[16] = self.active_verification_completed as u8 as f32;
        for (index, task) in self.tasks.iter().enumerate() {
            ensure!(
                task.required_expert < EXPERT_COUNT
                    && task.difficulty.is_finite()
                    && (0.0..=1.0).contains(&task.difficulty)
                    && task.uncertainty.is_finite()
                    && (0.0..=1.0).contains(&task.uncertainty)
                    && task
                        .dependency
                        .is_none_or(|dependency| dependency < TASK_COUNT),
                "Praxis task observation is outside schema bounds"
            );
            let start = HEADER_WIDTH + index * TASK_FEATURE_WIDTH;
            output[start + task.required_expert] = 1.0;
            output[start + 3] = task.difficulty;
            output[start + 4] = task.uncertainty;
            output[start + 5] = task.tool_available as u8 as f32;
            output[start + 6] = task.verified as u8 as f32;
            output[start + 7] = task.dependency.map_or(0.0, |value| 1.0 + value as f32);
        }
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn task(required_expert: usize, dependency: Option<usize>) -> TaskObservation {
        TaskObservation {
            required_expert,
            difficulty: 0.25,
            uncertainty: 0.75,
            tool_available: true,
            verified: false,
            dependency,
        }
    }

    #[test]
    fn simulator_encoder_has_stable_fields_and_normalization() {
        let encoded = PraxisObservation {
            decomposed: true,
            allocated_slots: 2,
            compute_left: 1,
            budget: 6,
            tool_calls_left: 1,
            evidence_count: 1,
            active_task: 1,
            invalid_actions: 14,
            verified_tasks: 1,
            failed_tasks: 0,
            active_expert: Some(2),
            active_outcome: -1.0,
            active_attempts: 1,
            active_tool_used: true,
            active_verification_completed: false,
            tasks: [task(0, None), task(2, Some(0))],
        }
        .encode()
        .unwrap();
        assert_eq!(encoded.len(), OBSERVATION_WIDTH);
        assert_eq!(
            &encoded[..17],
            &[
                1.0, 0.5, 0.25, 0.5, 0.5, 0.5, 1.0, 0.5, 0.5, 0.0, 0.0, 0.0, 1.0, -1.0, 0.5, 1.0,
                0.0
            ]
        );
        assert_eq!(
            &encoded[HEADER_WIDTH..],
            &[1.0, 0.0, 0.0, 0.25, 0.75, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.25, 0.75, 1.0, 0.0, 1.0]
        );
    }

    #[test]
    fn simulator_encoder_rejects_out_of_contract_values() {
        let invalid = PraxisObservation {
            decomposed: false,
            allocated_slots: 5,
            compute_left: 0,
            budget: 0,
            tool_calls_left: 0,
            evidence_count: 0,
            active_task: 0,
            invalid_actions: 0,
            verified_tasks: 0,
            failed_tasks: 0,
            active_expert: None,
            active_outcome: 1.0,
            active_attempts: 0,
            active_tool_used: false,
            active_verification_completed: false,
            tasks: [task(0, None), task(1, None)],
        };
        assert!(invalid.encode().is_err());
        assert_eq!(PraxisAction::from(99), PraxisAction::Stop);
        assert_eq!(PraxisAction::RouteExpert1 as usize, 2);
    }
}
