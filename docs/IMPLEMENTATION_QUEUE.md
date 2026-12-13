# Cognitive Fabric v1.0 implementation queue

Last reviewed against `develop/v1.0` on 2026-12-13. This queue
prioritizes verifiable work toward the complete architecture; it does not narrow
the canonical scope in [ARCHITECTURE.md](ARCHITECTURE.md). Status details and
older evidence remain in [IMPLEMENTATION_MATRIX.md](IMPLEMENTATION_MATRIX.md).

## Priority 1 — Connect Praxis executive routing to ordinary Engine tasks

**Status: Partial / Experimental.** Ordinary full-profile Engine routing now
accepts an explicitly loaded task-specific Praxis dispatcher candidate. Rust
provides a bounded 4×4 observation containing exact Solver/pair availability
and remaining calls; Praxis selects only `maze.solve`, the registered
Solver/Critic pair, or reject. Rust enforces task/schema/artifact pins, route
availability, capability grants, call/cycle ceilings and candidate stability.
Only the selected Noesis route executes, and the independent maze checker
controls verified completion. Server startup can load the exact operator-pinned
Praxis candidate together with a selected Solver or pair. The durable CPU
trainer, orphan checkpoint recovery and inactive registration exist. Other
Noesis roles do not yet participate in ordinary task orchestration.

The opt-in server smoke now proves current-selection startup and ordinary Engine
dispatch with the real CPU-trained Praxis candidate. Its route trace records the
Praxis and selected Solver selection IDs/revisions/actions. It routed to a
selected fixture Solver, and the independent checker rejected that Solver's
proposal. The selected pair now carries selection ID/revision/action through
current-selection startup, reload identity, route trace and pair task pins;
stale pair selections are rejected. The opt-in Praxis run has not yet exercised
the pair route, and a separately trained Noesis artifact has not completed this
persistent workflow.

**Next verifiable slice:** run the persistent path with separately trained
Noesis Solver and Solver/Critic pair candidates. Exercise both Praxis routes
with the real CPU-trained dispatcher, verify only the selected route executes,
keep calls/cycles bounded, and confirm the independent checker alone controls
verified status. Keep candidates inactive and require explicit operator
approval; same-runner scores remain provenance only.

Evidence to advance: `crates/cogfabric-jev-model/src/praxis_task_schema.rs`,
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
evaluation are still absent. A focused Noesis recovery regression now holds an
actual child on the inherited OS lease, verifies that orphan recovery refuses
while it is live, then verifies adoption of the exact newer valid checkpoint
after it exits.

**Next verifiable slice:** add a cross-process CLI restart regression that
leaves a runner alive after its supervisor exits, refuses concurrent execution
while the inherited lease is held, then resumes from the exact adopted
checkpoint after the runner exits. Keep candidates inactive until a separate
reviewed selection.

Evidence to advance: `src/training_supervisor.rs`,
`src/store/training_jobs.rs`, `src/main.rs`, `research/jev-lab/`, and the
training/evolution sections in the matrix.

## Priority 3 — Executable Expert Network and capability routing

**Status: Partial.** `src/registry.rs` versions reviewed manifests and manages
dependency-aware lifecycle. Native model candidates, skills, providers, tools
and MCP/client-owned capabilities still have distinct execution and discovery
paths; arbitrary executable experts are not generally loaded or dispatched.
`skill-lookup` now exposes a read-only, bounded list for the exact `maze.solve`
Solver capability with version, architecture, artifact and required schema
pins. The catalog marks them non-executable; it does not infer process load
state, and selection, operator load and task authorization remain separate.

**Next verifiable slice:** define a versioned native expert binding that joins
catalog metadata to an exact candidate artifact and task schema while keeping
task-local permissions independent. Then route one approved expert through an
in-flight version pin and rollback test; catalog presence alone must never
authorize execution.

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
