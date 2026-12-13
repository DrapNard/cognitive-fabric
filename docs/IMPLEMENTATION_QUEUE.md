# Cognitive Fabric v1.0 implementation queue

Last reviewed against `develop/v1.0` on 2026-12-13. This queue
prioritizes verifiable work toward the complete architecture; it does not narrow
the canonical scope in [ARCHITECTURE.md](ARCHITECTURE.md). Status details and
older evidence remain in [IMPLEMENTATION_MATRIX.md](IMPLEMENTATION_MATRIX.md).

## Priority 1 — Connect Praxis executive routing to ordinary Engine tasks

**Status: Partial.** Ordinary Engine routing currently supports a fixed 4×4
maze Solver and a registered Solver/Critic pair. Praxis candidates have
bounded training, registration, selection, durable sessions and structured
inference endpoints, but their existing simulator schema is incompatible with
live CGF task observations and they do not choose ordinary Engine routes. A
separate maze-executor schema now defines bounded observations and dispatch
actions. A standalone CPU trainer can now produce an artifact pinned to that
schema, but it is not a durable job profile and no Engine route uses it yet.
Other Noesis roles also do not participate in ordinary task orchestration.

**Next verifiable slice:** bring the task-specific trainer under a bounded
durable training-job profile with pinned preparation identity, checkpoint and
artifact validation. Then connect the resulting inactive candidate to the
ordinary Engine route. Let Rust map only the fixed Praxis action set to an
exact selected Noesis Solver/Critic route, and keep all permission decisions in
the Security Kernel. Verify task/schema/artifact pins, call ceilings,
unknown-action denial and independent maze checking. The outcome remains
unverified unless the checker accepts it.

Evidence to advance: `crates/cogfabric-jev-model/src/praxis_schema.rs`,
`src/engine.rs`, `src/store/native_candidates.rs`,
`crates/cogfabric-server/tests/registered_pair_startup.rs`, and the Praxis
training/Engine-integration rows in the matrix.

## Priority 2 — Reproducible gap-to-expert evolution lifecycle

**Status: Partial / Experimental.** Recorded gaps, reviewed data preparation,
durable training jobs, trainer pins, checkpoints, inactive candidate
registration, evaluation provenance, explicit selection and later Engine use
exist in bounded profiles. The Solver and Solver/Critic maze paths now have
CPU-fixture gap-to-subsequent-task coverage. General gap dispatch, automatic
supervisor restart, several Praxis trainer profiles and independent neural
evaluation are still absent.

**Next verifiable slice:** add supervisor-restart recovery for one already
supported training profile, proving OS lease ownership, checkpoint adoption,
exact trainer/data identity, bounded resource accounting and refusal while a
runner is still live. Keep candidates inactive until a separate reviewed
selection.

Evidence to advance: `src/training_supervisor.rs`,
`src/store/training_jobs.rs`, `src/main.rs`, `research/jev-lab/`, and the
training/evolution sections in the matrix.

## Priority 3 — Executable Expert Network and capability routing

**Status: Partial.** `src/registry.rs` versions reviewed manifests and manages
dependency-aware lifecycle. Native model candidates, skills, providers, tools
and MCP/client-owned capabilities still have distinct execution and discovery
paths; arbitrary executable experts are not generally loaded or dispatched.

**Next verifiable slice:** add one explicit, versioned bridge from an approved
native candidate into the expert capability catalog, with exact artifact and
schema binding, capability-scoped policy, in-flight version pinning, rollback,
and negative tests proving catalog presence alone grants no permission.

Evidence to advance: `src/registry.rs`, `src/gaps.rs`,
`src/store/native_candidates.rs`, `src/store/noesis_pair_candidates.rs`, and
`src/security.rs`.

## Priority 4 — Independent native-model evaluation and promotion controls

**Status: Partial.** Separate evaluator programs and immutable report ledgers
exist for bounded Noesis paths. Reports still include same-runner or
operator-supplied provenance, do not provide trusted execution attestation,
and do not establish neural safety or general competence. Sensitive neural
promotion remains gated.

**Next verifiable slice:** establish an independently built/owned evaluator
artifact and an execution record that binds the evaluator to the exact candidate,
held-out split and resource budget; then test that malformed, mismatched,
unapproved and inadequate evidence cannot change activation state.

Evidence to advance: `research/jev-lab/src/bin/noesis_pair_evaluator.rs`,
`src/store/noesis_pair_candidates.rs`, `src/evaluation.rs`, and the security and
candidate-evaluation rows in the matrix.

## Priority 5 — Persistent memory retrieval and task continuity

**Status: Partial.** Durable task/event state, bounded checkpoints, hash-only
episodes, and operator-authored episode-backed project facts are implemented.
Episode lessons are selected only through an exact project profile and enter
context as untrusted claims. Automatic lesson extraction, similarity retrieval,
portable checkpoint continuation and broader recovery remain incomplete.

**Next verifiable slice:** strengthen one bounded memory workflow without
trusting stored prose: exact retrieval/selection, integrity and revocation
checks, task trace pins, and regressions proving memory cannot affect policy or
verification authority.

Evidence to advance: `src/episodic_memory.rs`, `src/project_memory/`,
`src/agent/sessions.rs`, and the persistent-memory/recovery matrix rows.

## Priority 6 — Aggregate resource, residency and device enforcement

**Status: Partial.** Rust enforces task budgets, queues, cancellation and
declared resource profiles; GPU observation is optional. Aggregate model weight
residency, physical GPU memory enforcement, model-load cost and process-isolated
inference are not established. Durable Noesis/Praxis training profiles are
currently CPU-only and bounded by host process limits.

**Next verifiable slice:** add conservative aggregate resident-capacity
admission and lifecycle tests for approved model load/replacement/unload,
including stale declarations, concurrent requests, rollback and CPU-only
operation. Do not present observation as physical enforcement.

Evidence to advance: `src/resource_scheduler/`, `src/managed_residency/`,
`src/gpu/`, `src/config.rs`, and the resource-enforcement matrix rows.

## Priority 7 — Full release audit

**Status: Open.** The current root workspace all-target checks pass on the latest
recorded run, but this is not the complete release gate. Research workspaces,
exact FlatBuffers generator pairing, CLI/service end-to-end workflows, migration
compatibility, live backend behavior, security negatives, hardware limits and
reproducible comparative evaluation must be verified against the architecture.

**Completion evidence:** run every mandatory command and architecture-specific
verification on the final source; inspect actual workflows and migration
fixtures; report passed, failed, ignored and unavailable checks precisely. Do not
mark v1.0 complete while any required evidence is missing.
