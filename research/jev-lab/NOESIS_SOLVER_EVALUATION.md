# Noesis Solver Maze snapshot and evaluator

This research slice prepares a small input-only Maze snapshot and scores one
native Solver artifact in a separate Rust executable. It is a bounded
task-level functional measurement. It does not evaluate neural safety, prove
semantic data independence, or imply useful general reasoning.

## Snapshot format

`prepare_noesis_solver_snapshot` writes format version 1 as a new private
read-only file. Each case contains only a case ID, start cell, goal cell and
the 16 row-major wall flags for a 4×4 maze. It excludes routes, shortest-path
answers, action labels, reachability labels, candidates and success fields.
The reader checks the version, generator identity, split name, bounds,
duplicate cases, endpoint validity and connectivity. The exact file bytes are
identified by SHA-256. The CLI refuses to overwrite an existing snapshot.

Prepare a snapshot before starting a training or evaluation command:

```bash
cargo run --manifest-path research/jev-lab/Cargo.toml \
  --bin prepare_noesis_solver_snapshot -- \
  --output /tmp/noesis-heldout-v1.json --seed 991 --cases 32
```

The returned `snapshot_sha256` is the required evaluator pin. Store the file
with the evaluation run and keep its bytes unchanged.

## Evaluator contract

`noesis_solver_evaluator describe` prints the fixed evaluator identity and
supported artifact/dataset limits. `evaluate` requires explicit SHA-256 pins
for both the artifact bundle and snapshot. It loads the bundle through the
native `LoadedModularNoesis` loader, accepts only the version-2 Solver with the
fixed feature widths, and runs three bounded inference steps per case. Its
deterministic greedy rollout is scored by a Rust route checker that verifies
the path starts at the declared start, reaches the goal, stays on open cells,
uses adjacent moves and contains no repeated cells.

```bash
cargo run --manifest-path research/jev-lab/Cargo.toml \
  --bin noesis_solver_evaluator -- evaluate \
  --artifact-bundle /path/to/solver.artifact \
  --artifact-sha256 ARTIFACT_SHA256 \
  --snapshot /tmp/noesis-heldout-v1.json \
  --snapshot-sha256 SNAPSHOT_SHA256 \
  --report /tmp/noesis-evaluation-v1.json
```

The evaluator calculates its executable SHA-256 and includes it, the artifact
hash, snapshot hash, architecture, role, inference limits, per-case outcomes
and task success rate in a report written to a new private read-only file.
The caller should retain the report's exact bytes and hash alongside the
candidate record. This repository slice does not yet register or attest
evaluator executables in the Store.

The report deliberately sets `independent_evaluation` to false. The evaluator
runs in a separate process and consumes an immutable snapshot that the training
runner does not generate. The snapshot still comes from a procedural maze
distribution maintained in this repository; no external source, semantic
non-overlap with training data, independent review, or neural safety property
has been established. A pre-generated snapshot and a separate process are
necessary reproducibility boundaries, not proof of statistical independence.

The evaluator executable does not train, register, activate or dispatch model
artifacts. A random initialized artifact can be used to exercise the I/O path;
its score must not be reported as a trained-model result.
