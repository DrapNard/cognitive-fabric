//! Typed bounded graph-path contract for native Noesis Solver candidates.
//!
//! This contract is deliberately separate from the Maze4x4 adapter. It fixes
//! the node vocabulary, directed adjacency mask, feature layout, action space,
//! and shortest-successor supervision used by graph-path training and runtime.

use super::modular_noesis::ModularNoesisInput;
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, VecDeque};

pub const GRAPH_PATH_SCHEMA_ID: &str = "jev.noesis.graph64-shortest-path/v1";
/// Separate artifact contract for a candidate-conditioned graph-path Explorer.
pub const GRAPH_PATH_EXPLORER_SCHEMA_ID: &str = "jev.noesis.graph64-path-explorer/v1";
/// Candidate-conditioned advisory assessment contract for graph-path Verifier.
pub const GRAPH_PATH_VERIFIER_SCHEMA_ID: &str = "jev.noesis.graph64-path-verifier/v1";
/// Separate artifact contract for a learned Critic inspecting a graph-path
/// proposal. It must not be used by Solver artifacts or Maze4x4 candidates.
pub const GRAPH_PATH_CRITIC_SCHEMA_ID: &str = "jev.noesis.graph64-shortest-path-critic/v1";
pub const GRAPH_PATH_NODE_LIMIT: usize = 64;
pub const GRAPH_PATH_EDGE_LIMIT: usize = 256;
pub const GRAPH_PATH_OBSERVATION_WIDTH: usize = 4;
pub const GRAPH_PATH_CANDIDATE_WIDTH: usize = 1;
pub const GRAPH_PATH_CRITIC_CANDIDATE_WIDTH: usize = 2;
/// Explorer sees the proposed route as membership and normalized position
/// features for each graph node.
pub const GRAPH_PATH_EXPLORER_CANDIDATE_WIDTH: usize = 2;
/// Each node receives a 64-position bit vector, preserving route order and
/// repeated nodes for every bounded proposal.
pub const GRAPH_PATH_VERIFIER_CANDIDATE_WIDTH: usize = GRAPH_PATH_NODE_LIMIT;
/// Advisory classes: invalid, valid but non-shortest, and valid shortest.
pub const GRAPH_PATH_VERIFIER_CLASS_COUNT: usize = 3;
pub const GRAPH_PATH_OUTPUT_WIDTH: usize = GRAPH_PATH_NODE_LIMIT;
/// Fixed recurrent state width for graph-path Solver artifacts. Pinning these
/// widths in the task schema keeps serialized artifacts and runners compatible.
pub const GRAPH_PATH_HIDDEN_WIDTH: usize = 24;
pub const GRAPH_PATH_MESSAGE_WIDTH: usize = 12;

/// A directed, unweighted graph with stable integer action identities. The
/// external task parser maps declared node names to these canonical indices.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct GraphPathTask {
    pub node_ids: Vec<String>,
    pub edges: Vec<[usize; 2]>,
    pub start: usize,
    pub goal: usize,
}

impl GraphPathTask {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            (1..=GRAPH_PATH_NODE_LIMIT).contains(&self.node_ids.len())
                && self.edges.len() <= GRAPH_PATH_EDGE_LIMIT
                && self.start < self.node_ids.len()
                && self.goal < self.node_ids.len(),
            "Graph-path task exceeds its node, edge, or endpoint bounds"
        );
        let mut node_ids = BTreeSet::new();
        ensure!(
            self.node_ids.iter().all(|node| {
                !node.is_empty()
                    && node.len() <= 32
                    && node
                        .bytes()
                        .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
                    && node_ids.insert(node)
            }),
            "Graph-path node identities must be unique bounded identifiers"
        );
        let mut edges = BTreeSet::new();
        ensure!(
            self.edges.iter().all(|[from, to]| {
                *from < self.node_ids.len()
                    && *to < self.node_ids.len()
                    && from != to
                    && edges.insert((*from, *to))
            }),
            "Graph-path edges must be unique, directed, and reference known nodes"
        );
        Ok(())
    }

    /// Encode each node as `[is_start, is_goal, is_current, normalized_out_degree]`.
    /// The reflexive directed adjacency mask is supplied separately to Noesis.
    pub fn observation(&self, current: usize) -> Result<(Vec<f32>, Vec<u8>)> {
        self.validate()?;
        ensure!(
            current < self.node_ids.len(),
            "Current graph-path node is outside the task"
        );
        let count = self.node_ids.len();
        let mut features = Vec::with_capacity(count * GRAPH_PATH_OBSERVATION_WIDTH);
        let mut attention = vec![0_u8; count * count];
        let mut out_degrees = vec![0_usize; count];
        for [from, _] in &self.edges {
            out_degrees[*from] += 1;
        }
        for node in 0..count {
            features.extend([
                f32::from(node == self.start),
                f32::from(node == self.goal),
                f32::from(node == current),
                out_degrees[node] as f32 / GRAPH_PATH_NODE_LIMIT as f32,
            ]);
            attention[node * count + node] = 1;
        }
        for [from, to] in &self.edges {
            attention[from * count + to] = 1;
        }
        Ok((features, attention))
    }

    /// Build the exact Noesis input, including a zero candidate feature row
    /// because graph-path Solver inference is not candidate-conditioned.
    pub fn model_input(&self, current: usize) -> Result<(ModularNoesisInput, Vec<u8>)> {
        let (observation, attention) = self.observation(current)?;
        Ok((
            ModularNoesisInput::new(
                observation,
                vec![0.0; self.node_ids.len() * GRAPH_PATH_CANDIDATE_WIDTH],
            ),
            attention,
        ))
    }

    /// Encode a bounded Solver route proposal as untrusted evidence for the
    /// candidate-conditioned Explorer. The proposal may be incomplete,
    /// cyclic, non-shortest, or contain non-edges; the compiled criterion
    /// remains responsible for accepting any Explorer result.
    pub fn explorer_input(&self, proposed_path: &[usize]) -> Result<(ModularNoesisInput, Vec<u8>)> {
        use super::modular_noesis::{NoesisMechanism, StructuredValue, TypedHypothesis};

        self.validate()?;
        ensure!(
            !proposed_path.is_empty()
                && proposed_path.len() <= GRAPH_PATH_NODE_LIMIT
                && proposed_path.iter().all(|node| *node < self.node_ids.len()),
            "Graph-path Explorer proposal exceeds its bounded node vocabulary"
        );
        let (observation, attention_mask) = self.observation(self.start)?;
        let mut candidate_features =
            vec![0.0_f32; self.node_ids.len() * GRAPH_PATH_EXPLORER_CANDIDATE_WIDTH];
        let denominator = proposed_path.len().saturating_sub(1).max(1) as f32;
        for (position, node) in proposed_path.iter().copied().enumerate() {
            let offset = node * GRAPH_PATH_EXPLORER_CANDIDATE_WIDTH;
            if candidate_features[offset] == 0.0 {
                candidate_features[offset] = 1.0;
                candidate_features[offset + 1] = position as f32 / denominator;
            }
        }
        let candidate = TypedHypothesis {
            id: "graph-path-explorer-baseline".into(),
            values: vec![StructuredValue::IntegerVector(
                proposed_path.iter().map(|node| *node as i64).collect(),
            )],
            confidence: 0.0,
            origin: NoesisMechanism::Solver,
        };
        Ok((
            ModularNoesisInput::new(observation, candidate_features).with_candidate(candidate),
            attention_mask,
        ))
    }

    /// Encode an exact untrusted route proposal for a separately trained
    /// graph-path Critic. The proposal is deliberately allowed to be
    /// incomplete, non-shortest, cyclic, or to contain non-edges so the Critic
    /// can learn to diagnose those failures. Only node identities outside the
    /// task vocabulary and oversized sequences are rejected here.
    pub fn critic_input(&self, proposed_path: &[usize]) -> Result<(ModularNoesisInput, Vec<u8>)> {
        use super::modular_noesis::{NoesisMechanism, StructuredValue, TypedHypothesis};

        self.validate()?;
        ensure!(
            !proposed_path.is_empty()
                && proposed_path.len() <= GRAPH_PATH_NODE_LIMIT
                && proposed_path.iter().all(|node| *node < self.node_ids.len()),
            "Graph-path Critic proposal exceeds its bounded node vocabulary"
        );
        let (observation, attention_mask) = self.observation(self.start)?;
        let mut candidate_features = vec![0.0_f32; self.node_ids.len() * 2];
        let denominator = proposed_path.len().saturating_sub(1).max(1) as f32;
        for (position, node) in proposed_path.iter().copied().enumerate() {
            let offset = node * 2;
            if candidate_features[offset] == 0.0 {
                candidate_features[offset] = 1.0;
                candidate_features[offset + 1] = position as f32 / denominator;
            }
        }
        let candidate = TypedHypothesis {
            id: "graph-path-proposal".into(),
            values: vec![StructuredValue::IntegerVector(
                proposed_path.iter().map(|node| *node as i64).collect(),
            )],
            // Zero marks this as an uncalibrated proposal. It is not a
            // probability or an assertion that the route is correct.
            confidence: 0.0,
            origin: NoesisMechanism::Solver,
        };
        Ok((
            ModularNoesisInput::new(observation, candidate_features).with_candidate(candidate),
            attention_mask,
        ))
    }

    /// Encode a bounded route proposal for the trainable Verifier. This is
    /// only an advisory input: the Engine's compiled criterion remains the
    /// authority for accepting a result.
    pub fn verifier_input(&self, proposed_path: &[usize]) -> Result<(ModularNoesisInput, Vec<u8>)> {
        use super::modular_noesis::{NoesisMechanism, StructuredValue, TypedHypothesis};

        self.validate()?;
        ensure!(
            !proposed_path.is_empty()
                && proposed_path.len() <= GRAPH_PATH_NODE_LIMIT
                && proposed_path.iter().all(|node| *node < self.node_ids.len()),
            "Graph-path Verifier proposal exceeds its bounded node vocabulary"
        );
        let (observation, attention_mask) = self.observation(self.start)?;
        let mut candidate_features =
            vec![0.0_f32; self.node_ids.len() * GRAPH_PATH_VERIFIER_CANDIDATE_WIDTH];
        for (position, node) in proposed_path.iter().copied().enumerate() {
            let offset = node * GRAPH_PATH_VERIFIER_CANDIDATE_WIDTH;
            candidate_features[offset + position] = 1.0;
        }
        let candidate = TypedHypothesis {
            id: "graph-path-verifier-proposal".into(),
            values: vec![StructuredValue::IntegerVector(
                proposed_path.iter().map(|node| *node as i64).collect(),
            )],
            confidence: 0.0,
            origin: NoesisMechanism::Solver,
        };
        Ok((
            ModularNoesisInput::new(observation, candidate_features).with_candidate(candidate),
            attention_mask,
        ))
    }

    /// Reduce entity-level class logits to one task-level advisory class.
    /// This decoder has no authority to alter the compiled route check.
    pub fn decode_verifier_advice(&self, logits: &[f32]) -> Result<VerifierAdvice> {
        self.validate()?;
        ensure!(
            logits.len() == self.node_ids.len() * GRAPH_PATH_VERIFIER_CLASS_COUNT
                && logits.iter().all(|value| value.is_finite()),
            "Graph-path Verifier logits do not match the task contract"
        );
        let mut scores = [0.0_f64; GRAPH_PATH_VERIFIER_CLASS_COUNT];
        for row in logits.chunks_exact(GRAPH_PATH_VERIFIER_CLASS_COUNT) {
            for (score, value) in scores.iter_mut().zip(row) {
                *score += f64::from(*value);
            }
        }
        let winner = scores
            .iter()
            .enumerate()
            .max_by(|left, right| left.1.total_cmp(right.1))
            .map(|(index, _)| index)
            .expect("the verifier class set is nonempty");
        Ok(match winner {
            0 => VerifierAdvice::Invalid,
            1 => VerifierAdvice::ValidButNonShortest,
            2 => VerifierAdvice::ValidShortest,
            _ => unreachable!("verifier class index is bounded"),
        })
    }

    /// Produce multi-label shortest-successor targets for every node. The
    /// per-node weight is zero for unreachable nodes and the goal, which have
    /// no next-edge action under this schema.
    pub fn shortest_successor_targets(&self) -> Result<(Vec<f32>, Vec<f32>)> {
        self.validate()?;
        let count = self.node_ids.len();
        let mut reverse = vec![Vec::new(); count];
        for [from, to] in &self.edges {
            reverse[*to].push(*from);
        }
        let mut distances = vec![None; count];
        distances[self.goal] = Some(0_usize);
        let mut queue = VecDeque::from([self.goal]);
        while let Some(node) = queue.pop_front() {
            let next_distance = distances[node].expect("queued nodes have a distance") + 1;
            for predecessor in &reverse[node] {
                if distances[*predecessor].is_none() {
                    distances[*predecessor] = Some(next_distance);
                    queue.push_back(*predecessor);
                }
            }
        }

        let mut targets = vec![0.0_f32; count * GRAPH_PATH_OUTPUT_WIDTH];
        let mut row_weights = vec![0.0_f32; count];
        for node in 0..count {
            let Some(distance) = distances[node] else {
                continue;
            };
            if distance == 0 {
                continue;
            }
            let shortest_successors: Vec<_> = self
                .edges
                .iter()
                .filter_map(|[from, to]| {
                    (*from == node && distances[*to].is_some_and(|next| next + 1 == distance))
                        .then_some(*to)
                })
                .collect();
            ensure!(
                !shortest_successors.is_empty(),
                "Reachable graph node has no shortest successor"
            );
            for successor in shortest_successors {
                targets[node * GRAPH_PATH_OUTPUT_WIDTH + successor] = 1.0;
            }
            row_weights[node] = 1.0;
        }
        Ok((targets, row_weights))
    }

    /// Apply a learned row of node logits to the exact task graph and return a
    /// legal simple path prefix. The independent Rust criterion checker still
    /// decides whether the complete proposal is a shortest path.
    pub fn decode_route_prefix(&self, logits: &[f32]) -> Result<(Vec<usize>, bool)> {
        self.validate()?;
        let count = self.node_ids.len();
        ensure!(
            logits.len() == count * GRAPH_PATH_OUTPUT_WIDTH
                && logits.iter().all(|value| value.is_finite()),
            "Graph-path logits do not match the v1 action schema"
        );
        let mut path = vec![self.start];
        let mut current = self.start;
        for _ in 0..count {
            if current == self.goal {
                return Ok((path, true));
            }
            let row =
                &logits[current * GRAPH_PATH_OUTPUT_WIDTH..(current + 1) * GRAPH_PATH_OUTPUT_WIDTH];
            let next = self
                .edges
                .iter()
                .filter_map(|[from, to]| (*from == current && !path.contains(to)).then_some(*to))
                .max_by(|left, right| {
                    row[*left]
                        .total_cmp(&row[*right])
                        .then_with(|| right.cmp(left))
                });
            let Some(next) = next else {
                return Ok((path, false));
            };
            path.push(next);
            current = next;
        }
        Ok((path, current == self.goal))
    }

    /// Select one legal unvisited successor from the current node's action
    /// logits. An empty result means the model proposed no remaining edge.
    pub fn decode_route_step(
        &self,
        current: usize,
        visited: &[usize],
        logits: &[f32],
    ) -> Result<Option<usize>> {
        self.validate()?;
        ensure!(
            current < self.node_ids.len()
                && !visited.is_empty()
                && visited.last() == Some(&current)
                && visited.iter().all(|node| *node < self.node_ids.len())
                && logits.len() == GRAPH_PATH_OUTPUT_WIDTH
                && logits.iter().all(|value| value.is_finite()),
            "Graph-path step input does not match the v1 action schema"
        );
        Ok(self
            .edges
            .iter()
            .filter_map(|[from, to]| (*from == current && !visited.contains(to)).then_some(*to))
            .max_by(|left, right| {
                logits[*left]
                    .total_cmp(&logits[*right])
                    .then_with(|| right.cmp(left))
            }))
    }
}

/// Learned graph-path assessment. It is advisory and never replaces compiled
/// validation of route structure, task completion, or shortest-path criteria.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum VerifierAdvice {
    Invalid,
    ValidButNonShortest,
    ValidShortest,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn task() -> GraphPathTask {
        GraphPathTask {
            node_ids: ["s", "a", "b", "g", "x"].map(str::to_owned).to_vec(),
            edges: vec![[0, 1], [0, 2], [1, 3], [2, 3], [0, 4], [4, 0]],
            start: 0,
            goal: 3,
        }
    }

    #[test]
    fn graph_path_contract_encodes_direction_and_all_shortest_successors() {
        let task = task();
        let (features, mask) = task.observation(1).unwrap();
        assert_eq!(features.len(), 5 * GRAPH_PATH_OBSERVATION_WIDTH);
        assert_eq!(
            &features[GRAPH_PATH_OBSERVATION_WIDTH..2 * GRAPH_PATH_OBSERVATION_WIDTH],
            &[0.0, 0.0, 1.0, 1.0 / 64.0]
        );
        assert_eq!(mask[2 * 5], 0);
        assert_eq!(mask[4 * 5], 1);
        assert_eq!(mask[0], 1);
        let (input, input_mask) = task.model_input(1).unwrap();
        assert_eq!(input.observation_features, features);
        assert_eq!(input.candidate_features, vec![0.0; 5]);
        assert_eq!(input_mask, mask);

        let (targets, weights) = task.shortest_successor_targets().unwrap();
        assert_eq!(weights, vec![1.0, 1.0, 1.0, 0.0, 1.0]);
        assert_eq!(targets[1], 1.0);
        assert_eq!(targets[2], 1.0);
        assert_eq!(targets[0], 0.0);
        assert_eq!(targets[GRAPH_PATH_OUTPUT_WIDTH + 3], 1.0);
        assert_eq!(targets[2 * GRAPH_PATH_OUTPUT_WIDTH + 3], 1.0);
        assert_eq!(targets[4 * GRAPH_PATH_OUTPUT_WIDTH], 1.0);
    }

    #[test]
    fn graph_path_critic_input_binds_the_exact_untrusted_proposal() {
        use super::super::modular_noesis::{NoesisMechanism, StructuredValue};

        let task = task();
        // This proposal uses a non-edge and ends before the goal. The schema
        // preserves it as Critic input instead of silently repairing it.
        let (input, mask) = task.critic_input(&[0, 3]).unwrap();
        input.validate(NoesisMechanism::Critic).unwrap();
        assert_eq!(mask[3], 0);
        assert_eq!(
            input.observation_features.len(),
            5 * GRAPH_PATH_OBSERVATION_WIDTH
        );
        assert_eq!(
            input.candidate_features.len(),
            5 * GRAPH_PATH_CRITIC_CANDIDATE_WIDTH
        );
        assert_eq!(
            input.candidate_hypothesis.as_ref().unwrap().values,
            vec![StructuredValue::IntegerVector(vec![0, 3])]
        );
        assert_eq!(
            input.candidate_features,
            vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0]
        );
        assert!(task.critic_input(&[]).is_err());
        assert!(task.critic_input(&[0, 5]).is_err());
        assert!(task
            .critic_input(&vec![0; GRAPH_PATH_NODE_LIMIT + 1])
            .is_err());
    }

    #[test]
    fn graph_path_explorer_input_is_candidate_conditioned_and_bounded() {
        use super::super::modular_noesis::{NoesisMechanism, StructuredValue};

        let task = task();
        // This proposal is incomplete and contains a non-edge. Explorer gets
        // the exact evidence and must produce a separately checked revision.
        let (input, mask) = task.explorer_input(&[0, 3]).unwrap();
        input.validate(NoesisMechanism::Explorer).unwrap();
        assert_eq!(mask[3], 0);
        assert_eq!(
            input.candidate_features.len(),
            5 * GRAPH_PATH_EXPLORER_CANDIDATE_WIDTH
        );
        assert_eq!(
            input.candidate_features,
            vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0]
        );
        let hypothesis = input.candidate_hypothesis.as_ref().unwrap();
        assert_eq!(hypothesis.origin, NoesisMechanism::Solver);
        assert_eq!(
            hypothesis.values,
            vec![StructuredValue::IntegerVector(vec![0, 3])]
        );
        assert!(task.explorer_input(&[]).is_err());
        assert!(task.explorer_input(&[0, 5]).is_err());
        assert!(task
            .explorer_input(&vec![0; GRAPH_PATH_NODE_LIMIT + 1])
            .is_err());
    }

    #[test]
    fn graph_path_verifier_input_preserves_order_and_repeated_nodes() {
        use super::super::modular_noesis::{NoesisMechanism, StructuredValue};

        let task = task();
        let (input, mask) = task.verifier_input(&[0, 1, 1, 3]).unwrap();
        input.validate(NoesisMechanism::Verifier).unwrap();
        assert_eq!(mask.len(), 25);
        assert_eq!(
            input.candidate_features.len(),
            5 * GRAPH_PATH_VERIFIER_CANDIDATE_WIDTH
        );
        let width = GRAPH_PATH_VERIFIER_CANDIDATE_WIDTH;
        let node_zero = &input.candidate_features[0..width];
        let node_one = &input.candidate_features[width..2 * width];
        let node_three = &input.candidate_features[3 * width..4 * width];
        assert_eq!(node_zero[0], 1.0);
        assert_eq!(node_one[1], 1.0);
        assert_eq!(node_one[2], 1.0);
        assert_eq!(node_one.iter().filter(|value| **value == 1.0).count(), 2);
        assert_eq!(node_three[3], 1.0);
        let hypothesis = input.candidate_hypothesis.as_ref().unwrap();
        assert_eq!(hypothesis.origin, NoesisMechanism::Solver);
        assert_eq!(
            hypothesis.values,
            vec![StructuredValue::IntegerVector(vec![0, 1, 1, 3])]
        );
        let mut missing_candidate = input.clone();
        missing_candidate.candidate_hypothesis = None;
        assert!(missing_candidate
            .validate(NoesisMechanism::Verifier)
            .is_err());
        let mut wrong_origin = input.clone();
        wrong_origin.candidate_hypothesis.as_mut().unwrap().origin = NoesisMechanism::Explorer;
        assert!(wrong_origin.validate(NoesisMechanism::Verifier).is_err());
        assert!(task.verifier_input(&[]).is_err());
        assert!(task.verifier_input(&[0, 8]).is_err());
        assert!(task
            .verifier_input(&vec![0; GRAPH_PATH_NODE_LIMIT + 1])
            .is_err());
    }

    #[test]
    fn graph_path_verifier_advice_reduces_logits_without_claiming_authority() {
        let task = task();
        let mut logits = vec![0.0; 5 * GRAPH_PATH_VERIFIER_CLASS_COUNT];
        for row in logits.chunks_exact_mut(GRAPH_PATH_VERIFIER_CLASS_COUNT) {
            row[2] = 1.0;
        }
        assert_eq!(
            task.decode_verifier_advice(&logits).unwrap(),
            VerifierAdvice::ValidShortest
        );
        for row in logits.chunks_exact_mut(GRAPH_PATH_VERIFIER_CLASS_COUNT) {
            row[1] = 2.0;
        }
        assert_eq!(
            task.decode_verifier_advice(&logits).unwrap(),
            VerifierAdvice::ValidButNonShortest
        );
        assert!(task.decode_verifier_advice(&[f32::NAN]).is_err());
    }

    #[test]
    fn graph_path_decoder_masks_non_edges_and_returns_only_legal_simple_prefixes() {
        let task = task();
        let mut logits = vec![-10.0; 5 * GRAPH_PATH_OUTPUT_WIDTH];
        logits[GRAPH_PATH_NODE_LIMIT - 1] = 100.0;
        logits[4] = 10.0;
        logits[1] = 20.0;
        logits[GRAPH_PATH_OUTPUT_WIDTH + 3] = 10.0;
        let (path, reached) = task.decode_route_prefix(&logits).unwrap();
        assert_eq!(path, vec![0, 1, 3]);
        assert!(reached);
    }

    #[test]
    fn graph_path_step_decoder_masks_non_edges_and_visited_nodes() {
        let task = task();
        let mut logits = vec![-10.0; GRAPH_PATH_OUTPUT_WIDTH];
        logits[3] = 100.0;
        logits[4] = 10.0;
        assert_eq!(task.decode_route_step(0, &[0], &logits).unwrap(), Some(4));
        assert!(task
            .decode_route_step(4, &[0, 4], &logits)
            .unwrap()
            .is_none());
        assert!(task
            .decode_route_step(0, &[0], &[f32::NAN; GRAPH_PATH_OUTPUT_WIDTH])
            .is_err());
    }

    #[test]
    fn graph_path_contract_rejects_duplicate_edges_and_bad_actions() {
        let mut malformed = task();
        malformed.edges.push([0, 1]);
        assert!(malformed.validate().is_err());

        let task = task();
        assert!(task
            .decode_route_prefix(&[f32::NAN; 5 * GRAPH_PATH_OUTPUT_WIDTH])
            .is_err());
    }
}
