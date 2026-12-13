# Noesis Solver→Critic pair evaluator

`noesis_pair_evaluator` runs in a separate process and measures the exact
bounded `maze4x4` task route used by the registered Solver→Critic runtime path.
It loads one format-1 pair bundle, validates both native role artifacts and
the versioned pair contract, and evaluates the Solver proposal with the Critic
using the learned peer message and a zero-message ablation. A separate
deterministic checker recomputes whether the proposed route is shortest and
legal; only Critic class 4 plus a checked route counts as a verified outcome.

This evaluator consumes a Maze snapshot with no routes, labels or success
fields. It derives the candidate from Solver inference and independently checks
the result. The report binds exact pair-bundle, role-checkpoint, contract,
snapshot and evaluator-binary hashes, and is written once as a private
read-only file. Evaluation is bounded to 1,024 cases, 64,000,000 bytes for the
pair bundle, the existing snapshot and role-artifact limits, and three
inference steps per role.

## Run

Prepare an input-only held-out snapshot and retain its exact digest:

```bash
cargo run --manifest-path research/jev-lab/Cargo.toml \
  --bin prepare_noesis_solver_snapshot -- \
  --output /tmp/noesis-pair-heldout-v1.json --seed 991 --cases 32
```

Use the completed pair job's exact `artifact` blob. In the configured CGF home,
the content-addressed file is stored at
`<CGF_HOME>/training-artifacts/<JOB_ID>/<ARTIFACT_SHA256>.artifact`. Pin the
whole pair bundle as well as the snapshot:

```bash
cargo run --manifest-path research/jev-lab/Cargo.toml \
  --bin noesis_pair_evaluator -- evaluate \
  --pair-bundle <CGF_HOME>/training-artifacts/<JOB_ID>/<ARTIFACT_SHA256>.artifact \
  --pair-bundle-sha256 PAIR_BUNDLE_SHA256 \
  --snapshot /tmp/noesis-pair-heldout-v1.json \
  --snapshot-sha256 SNAPSHOT_SHA256 \
  --report /tmp/noesis-pair-evaluation-v1.json
```

The report's `independent_evaluation` remains `false`: a separate executable
and pre-generated procedural snapshot do not establish semantic or
external-source independence. The metric is a fixed-contract end-to-end route
rate. It does not evaluate arbitrary Critic candidate-pool ranking, neural
safety, or general reasoning. Reports are standalone artifacts and are not
stored in a pair-candidate evaluation ledger or used as activation gates.
