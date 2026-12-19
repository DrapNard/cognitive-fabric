# Native developer-agent training

This pipeline jointly trains the order-aware source encoder, Praxis, Noesis,
and native byte decoder on multi-turn developer episodes. The dataset schema
retains repository/license/commit/source hashes, source files, objectives,
patches, tool calls and correlated results, and verifier outcomes. Split by
stable repository-family ID so forks and mirrors that could leak context stay
in one partition. The preparer rejects duplicate episodes and writes exact
split hashes. Training independently rejects overlap among split repository
IDs.
Each composed source + objective + tool-result turn is capped at the same 64 KiB
limit used by native inference; the trainer separately bounds aggregate episode
context and targets before allocating model state.

The runner supports deterministic CPU or CUDA execution, source-only
continuation pretraining, encoder-decoder episode pretraining, frozen
encoder/decoder cognitive training, joint fine-tuning,
gradient accumulation, Burn autodiff activation checkpointing, validation and
test evaluation, and atomic model-plus-Adam checkpoints after each optimizer
update. Optional experience replay mixes repository-disjoint prior developer
episodes into episode-stage training with `--replay-train PATH
--replay-interval N` (one replay episode after every N primary examples).
Replay is bounded by the same dataset and per-episode limits as the primary
split, cannot share repository families with validation or test, and is never
used for held-out evaluation. Its exact bytes and cadence are checkpoint-pinned;
resume rejects either changing. Resume with the same data, architecture, stage,
device, precision, seed, replay and optimizer settings; set `--steps` to the
desired total update count.
During `--stage joint`, `--trainable-modules encoder,praxis,noesis,decoder`
selects exactly which top-level modules update; the default is all four. The
selection is canonicalized, written to the evaluation report and checkpoint,
and must match on resume. Module-connected latent bridges follow their owning
Praxis, Noesis, or decoder trainability setting. The staged presets below
remain available for source continuation, encoder-decoder pretraining, and
cognitive training.
`--init-from` starts a new staged run from model weights and resets optimizer
state. No random sampling is used by this runner: it cycles deterministically
through the primary training split and, when enabled, the hash-pinned replay
split.

CUDA admission checks device-global used/free VRAM with `nvidia-smi` before
model setup and polls for the configured ceiling during training. This is a
monitored stop threshold, not a CUDA allocator cap: one in-flight kernel can
exceed it before the next check, and unrelated processes count toward the
ceiling. Run only on a device with adequate headroom. F16 mode initializes
parameters in the selected compute dtype, then keeps an FP32 master copy for
optimizer updates/checkpoints. The forward/backward pass computes in F16; each
microbatch gradient is cast to FP32 before accumulation, and Adam state is
FP32. Updated master weights are cast back to F16 after every optimizer step.
By default `--loss-scale` is fixed for the run; adding `--dynamic-loss-scale`
(with `--min-loss-scale`, `--max-loss-scale`, and `--loss-scale-growth-interval`)
enables bounded dynamic loss scaling in `f16-mixed` mode, backing off and
retrying the current update deterministically on non-finite loss or gradients
before Adam can step (failing closed if still non-finite at `--min-loss-scale`).
`Fp32MasterAdam` keeps Adam moments in FP32 across `--resume` even on
F16-configured devices, and the episode loss path uses pure-F32 BCE-with-logits,
`mean_or_zero`, and `frozen_encoder_encode`. Live CUDA F16 runs with these
fixes have not yet been executed; verify on your target hardware before relying on
`f16-mixed` over `f32`. Checkpoints store the FP32 master model and optimizer state.
Format v3 also pins the exact trainer executable SHA-256, so resume rejects replaced
binaries even if their declared revision is unchanged. The ceiling remains monitored
rather than allocator-enforced.
To warm-start `--stage joint` from a non-executable `source_pretrain` `.cgf`
artifact, pass `--init-pretraining-artifact`, `--pretraining-job-id`, and
`--pretraining-artifact-sha256` (pinned into checkpoints and resumes).

After held-out evaluation, each stage also writes `joint-developer-model.cgf`,
a model-only artifact separate from the resumable optimizer checkpoint. Its
bounded manifest pins the architecture and input/output schemas, model
dimensions, trainer revision and seed, training stage, exact split hashes, and
checkpoint digest. `joint_developer_artifact::load_artifact` validates and
reconstructs the model. `JointDeveloperModel::infer_turn` accepts source bytes,
an objective, and tool-result bytes directly; it carries recurrent Praxis,
Noesis, and decoder state, streams caller-constrained bytes through a callback,
and pins serializable state to the artifact SHA. It does not execute tools or
invoke an external LLM. This inference path remains in the research crate;
production Engine loading, candidate registration, and tool dispatch remain
separate implementation work.

## Prepare episodes

The input is schema version 1 JSON. See the `raw_dataset()` fixture in
`research/jev-lab/tests/developer_agent_training.rs` for a complete minimal
episode. A tool call must have a correlated result, and each call currently
supports exactly one verifier outcome so the binary verification label cannot
depend on checker ordering. For real data, curate the provenance and labels
before training.

Schema version 2 carries complete curated labels; schema version 3 also carries
opt-in, hash-pinned native-agent traces with optional cognitive labels. The
shared objective masks absent Praxis, Noesis and verifier terms while output
and compiled-verified episode-outcome objectives still update the connected
native stack. Enable `agent_training_trace_capture` together with
`agent_collective` to retain bounded request deltas and completions. Only the
exact final assistant answer is bound to the Store's compiled attestation;
intermediate client tool results remain explicitly unverified. If a captured
final trace differs from the Store-verified result, conversion preserves that
trace as unverified and appends the exact Store result as a separate attested
target. The hash-pinned export CLI accepts omitted labels while retaining the
required repository, license and context bindings. Trace capture is off by
default, and revoking it erases the retained database payloads. Repository,
license, commit and reference-source bindings are not inferred from task text;
the operator must supply reviewed bindings before an experience can enter a
training split.

```bash
export D=/data/cgf/developer-v1
cargo build --manifest-path research/jev-lab/Cargo.toml \
  --bin developer_training --bin developer_episode_prepare
research/jev-lab/target/debug/developer_training prepare \
  --input /data/cgf/episodes.json --output-dir "$D/split" \
  --seed 20261215 --train-fraction 0.8 --validation-fraction 0.1
```

For Store-verified tasks and opt-in native traces, the exporter first checks
the retained compiled-verifier result and the exact reviewed binding file. The
unified `prepare-verified` command then runs the existing hash-checking
converter and repository-family splitter in one batch. The output split bytes
are the training inputs; `split-manifest.json` records their exact hashes and
the converted all-episodes source hash.

```bash
export D=/data/cgf/developer-v1
export CGF_HOME=/data/cgf/state
cargo build --manifest-path research/jev-lab/Cargo.toml \
  --bin developer_training --bin developer_episode_convert
cargo build --bin cogfabric-episode-export

target/debug/cogfabric-episode-export --home "$CGF_HOME" \
  --bindings "$D/reviewed-bindings.json" \
  --bindings-sha256 "$(sha256sum "$D/reviewed-bindings.json" | cut -d ' ' -f1)" \
  --output "$D/verified-experiences.json"

research/jev-lab/target/debug/developer_training prepare-verified \
  --prepared-dir "$D/prepared-reference-bundle" \
  --prepared-report-sha256 "$(sha256sum "$D/prepared-reference-bundle/report.json" | cut -d ' ' -f1)" \
  --experiences "$D/verified-experiences.json" \
  --experiences-sha256 "$(sha256sum "$D/verified-experiences.json" | cut -d ' ' -f1)" \
  --output-dir "$D/episode-splits" --seed 20261216 \
  --train-fraction 0.8 --validation-fraction 0.1
```

`episode-splits/{train,validation,test}.json` are deterministic outputs. To
attach these to a durable joint-developer job, set `dataset_sha256` to the
SHA-256 of the exact `split-manifest.json` bytes and use each manifest split
hash for the matching split pin. The converter records the verified experience
export, reviewed bindings, and prepared source report hashes in
`conversion-manifest.json`. This batches data preparation; it does not invent
repository provenance or cognitive labels and does not itself enqueue training.

For bindings already stored against completed acquired-source jobs, export only
bindings whose compiled verification, trace consent, report, context, and
artifact still match Store, then assemble them across acquisition bundles. The
assembler rechecks every binding against Store, converts with the existing
verified-experience converter, and writes deterministic repository-family
splits plus a manifest. A one-shot `--store-backed` mode performs the same
bounded paging and revalidation directly from Store without writing an export
JSON file. It requires an operator-reviewed training-job template, and job
creation remains subject to `training.job.manage` authorization.

To prepare a reviewed binding, `propose-binding` takes only curator annotations
(reviewer, dataset and repository family metadata, selected acquired source IDs,
and the final target kind). Store supplies the current verification, acquisition,
gap, report and context hashes, then checks that the selected sources still
exist in the exact acquired context and share the declared license. The proposal
is written as a new private JSON file and is not stored, approved, or eligible
for training. Repository-family identity, commit and source provenance remain
curator assertions and must be reviewed.

The request contains `task_id`, `acquisition_job_id`, `reviewer`, `dataset_id`,
`context_source_ids`, and `repository` (`repository_id`, `repository_url`,
`commit`, `license`, `source_sha256`). Optional `final_target_kind` accepts
`text`, `code` or `patch`; patches also require a safe relative
`final_patch_path`.

```bash
export D=/data/cgf/developer-v1
export CGF_HOME=/data/cgf/state
cargo build --bin cogfabric-episode-export
target/debug/cogfabric-episode-export --home "$CGF_HOME" propose-binding \
  --request "$D/binding-request.json" \
  --output "$D/binding-draft.json"
# Inspect binding-draft.json, then explicitly persist that exact reviewed file.
target/debug/cogfabric-episode-export --home "$CGF_HOME" bind-reviewed \
  --binding "$D/binding-draft.json" \
  --binding-sha256 "$(sha256sum "$D/binding-draft.json" | cut -d ' ' -f1)" \
  --approve
```

```bash
cargo build --manifest-path research/jev-lab/Cargo.toml --bin developer_episode_assemble
target/debug/cogfabric-episode-export --home "$CGF_HOME" export-curated \
  --output "$D/curated-eligible.json" --page-size 128
research/jev-lab/target/debug/developer_episode_assemble \
  --home "$CGF_HOME" --experiences "$D/curated-eligible.json" \
  --experiences-sha256 "$(sha256sum "$D/curated-eligible.json" | cut -d ' ' -f1)" \
  --output-dir "$D/assembled-episodes" --seed 20261216
```

To hand the assembled dataset to the durable learner, pass an operator-reviewed
joint developer `TrainingJobSpec` template with bounded dimensions, optimizer,
update and wall-time settings. Assembly derives the exact split hashes and
episode counts, then atomically creates the queued job with its immutable split
bytes after `training.job.manage` authorization:

```bash
research/jev-lab/target/debug/developer_episode_assemble \
  --home "$CGF_HOME" --experiences "$D/curated-eligible.json" \
  --experiences-sha256 "$(sha256sum "$D/curated-eligible.json" | cut -d ' ' -f1)" \
  --output-dir "$D/assembled-episodes" --seed 20261216 \
  --training-job-template "$D/joint-developer-job-template.json"
```

The exact queued job ID is recorded in `assembly-manifest.json`. The queued
job does not start a worker, grant tool permissions, select a candidate or
promote a model. Repeating an equivalent assembly with an identical job
template and split bytes returns the existing job identity.

For a one-shot Store-backed handoff, omit the export steps and pass the same
reviewed template:

```bash
research/jev-lab/target/debug/developer_episode_assemble \
  --home "$CGF_HOME" --store-backed \
  --output-dir "$D/store-backed-episodes" --seed 20261216 \
  --training-job-template "$D/joint-developer-job-template.json"
```

This command runs once and exits. It scans at most 10,000 current eligible
bindings, bounds the serialized snapshot to 64 MiB, rechecks every exact
binding and source byte before and immediately before job creation, and relies
on Store's exact split/spec identity for idempotent retries. Re-running after
new bindings are curated may create a new dataset containing prior bindings as
well; curate a deliberate training cohort when replay is not intended.

To keep polling eligible Store bindings without local output artifacts, add
`--watch`, omit `--output-dir`, and bound the watcher with a poll interval and
maximum distinct job identities:

```bash
research/jev-lab/target/debug/developer_episode_assemble \
  --home "$CGF_HOME" --store-backed --watch \
  --poll-interval-seconds 10 --max-queued-jobs 100 \
  --seed 20261216 \
  --training-job-template "$D/joint-developer-job-template.json"
```

Watch mode idles while fewer than three newly eligible repository families are
available, reports Store/integrity errors, and exits after the configured
number of distinct job IDs. Schema migration 49 persists an immutable
profile-specific cohort watermark in SQLite. The profile hashes the exact
reviewed job template, seed, and split fractions. In one Store transaction,
the watcher attaches the exact pinned split bytes to a queued job and advances
the cursor to the last scanned binding. A crash before commit leaves both
unchanged; a crash after commit resumes after the cohort and recovers its job
identity. Concurrent retries recover the same job only when cursor, spec, and
dataset hashes match. Bindings from already committed cohorts are not replayed
on later polls. An incomplete cohort is re-read until it has enough repository
families to split. Changing the template, seed, or fractions creates a new
profile that starts from the beginning and can intentionally assemble a new
cohort. Curator review and exact source verification remain required; the
watermark grants no additional authority and starts no trainer. Run the
existing approved `training-job work` process separately in another terminal
to execute queued jobs:

```bash
target/debug/cogfabric --home "$CGF_HOME" training-job work \
  --approve --poll-interval-ms 5000
```

Send SIGINT to stop an idle watcher. Store retains the cohort cursor across
process restarts; it does not retain local dataset files for watch mode.

## RTX 3060 12 GB staged launch

These commands use bounded memory settings intended for a 12 GB card; they are
launch examples, not claims that every model/dataset fits. `--max-vram-mib`
limits total observed device use, including other processes. The 8 GiB ceiling
and 2 GiB startup reserve leave headroom on the RTX 3060 12 GiB target. The ceiling is
monitored and checked at training safe points; it is not allocator-enforced.
Lower microbatches or model widths if actual usage is higher. F32 is used in
the staged commands because the joint F16 smoke is currently reliable only for
a smaller one-turn fixture at loss scale 1. Build the CUDA feature once and
keep the same executable feature set for the whole run.

```bash
export D=/data/cgf/developer-v1
cargo build --manifest-path research/jev-lab/Cargo.toml --features cuda \
  --bin developer_training --bin developer_agent_train --bin developer_episode_prepare

TRAIN="$D/split/train.json"
VALIDATION="$D/split/validation.json"
TEST="$D/split/test.json"
COMMON="--train $TRAIN --validation $VALIDATION --test $TEST --device cuda --gpu-index 0 --max-vram-mib 8192 --startup-reserve-mib 2048 --precision f32 --activation-checkpointing --gradient-accumulation 4 --micro-batch-size 1 --learning-rate 0.0003 --seed 20261215 --encoder-width 128 --encoder-embedding-width 32 --encoder-hidden-width 128 --encoder-window 1024 --praxis-hidden-width 128 --praxis-message-width 64 --praxis-actions 8 --noesis-candidate-width 16 --noesis-hidden-width 128 --noesis-message-width 64 --noesis-candidates 8 --decoder-conditioning-width 256 --decoder-hidden-width 128 --decoder-embedding-width 32"

# Stage 0: self-supervised continuation on reviewed acquired source documents.
# The acquisition bundle emits reference.json (train), validation.json, and test.json.
# Each example bounds the encoder prefix to 2 KiB and decoder target to 512 bytes.
SOURCE_COMMON="--train $D/acquisition/source-pretraining/reference.json --validation $D/acquisition/source-pretraining/validation.json --test $D/acquisition/source-pretraining/test.json --device cuda --gpu-index 0 --max-vram-mib 8192 --startup-reserve-mib 2048 --precision f32 --activation-checkpointing --gradient-accumulation 4 --micro-batch-size 1 --learning-rate 0.0003 --seed 20261215 --encoder-width 128 --encoder-embedding-width 32 --encoder-hidden-width 128 --encoder-window 1024 --praxis-hidden-width 128 --praxis-message-width 64 --praxis-actions 8 --noesis-candidate-width 16 --noesis-hidden-width 128 --noesis-message-width 64 --noesis-candidates 8 --decoder-conditioning-width 256 --decoder-hidden-width 128 --decoder-embedding-width 32"
research/jev-lab/target/debug/developer_training train -- $SOURCE_COMMON \
  --output "$D/stage-0-source" --stage source-pretrain --steps 10000

# Stage 1: supervised encoder/decoder episode training, initialized from stage 0.
research/jev-lab/target/debug/developer_training train -- $COMMON \
  --output "$D/stage-1-encoder-decoder" --stage encoder-decoder --steps 10000 \
  --init-from "$D/stage-0-source/joint-training.checkpoint"

# Stage 2: freeze encoder/decoder and train Praxis/Noesis plus latent bridges.
research/jev-lab/target/debug/developer_training train -- $COMMON \
  --output "$D/stage-2-cognitive" --stage cognitive --steps 10000 \
  --init-from "$D/stage-1-encoder-decoder/joint-training.checkpoint"

# Stage 3: unfreeze all modules for joint episode fine-tuning.
research/jev-lab/target/debug/developer_training train -- $COMMON \
  --output "$D/stage-3-joint" --stage joint --steps 10000 \
  --init-from "$D/stage-2-cognitive/joint-training.checkpoint"

# Optional selective fine-tuning: update Praxis and Noesis while freezing the
# source encoder and decoder. Resume must repeat the same module list.
research/jev-lab/target/debug/developer_training train -- $COMMON \
  --output "$D/stage-3-cognitive-only" --stage joint --steps 10000 \
  --init-from "$D/stage-2-cognitive/joint-training.checkpoint" \
  --trainable-modules praxis,noesis
```

To resume a stage after interruption, rerun that exact stage command with the
same output directory and settings, increase `--steps` to the intended total,
and add `--resume`. Do not pass `--init-from` when resuming. For example:

```bash
research/jev-lab/target/debug/developer_training train -- $COMMON \
  --output "$D/stage-3-joint" --stage joint --steps 20000 --resume
```

Run the standalone CPU evaluator after training. It loads the immutable model
artifact in a separate process, verifies all three split files against their
pinned hashes, recomputes repository assignments and counts from each split,
and rejects cross-split episode-ID reuse. The report remains same-project
evidence; it does not establish source independence or evaluator independence.

```bash
cargo build --manifest-path research/jev-lab/Cargo.toml --bin joint_developer_evaluator
EVAL=research/jev-lab/target/debug/joint_developer_evaluator
"$EVAL" --artifact "$D/stage-3-joint/joint-developer-model.cgf" \
  --artifact-sha256 "$(sha256sum "$D/stage-3-joint/joint-developer-model.cgf" | cut -d ' ' -f1)" \
  --train-split "$D/split/train.json" \
  --train-split-sha256 "$(sha256sum "$D/split/train.json" | cut -d ' ' -f1)" \
  --validation-split "$D/split/validation.json" \
  --validation-split-sha256 "$(sha256sum "$D/split/validation.json" | cut -d ' ' -f1)" \
  --test-split "$D/split/test.json" \
  --test-split-sha256 "$(sha256sum "$D/split/test.json" | cut -d ' ' -f1)" \
  --split-manifest "$D/split/split-manifest.json" \
  --split-manifest-sha256 "$(sha256sum "$D/split/split-manifest.json" | cut -d ' ' -f1)" \
  --report "$D/stage-3-joint/comparison-report.json"
```

For a separately supplied held-out suite, use the external evaluator. The test
dataset must be distinct from each artifact's declared test split. The suite
manifest binds the test bytes and records publisher/source/license claims; the
evaluator preserves those claims but cannot authenticate them or prove that the
suite was absent from model training. Its report deliberately keeps
`independent_evaluation: false` and does not authorize promotion.

Example manifest (`external-suite.json`):

```json
{
  "format_version": 1,
  "suite_id": "developer-agent.external.v1",
  "suite_revision": "2026-12-17",
  "publisher": "independent-evaluator",
  "source_sha256": "<64 lowercase hex characters>",
  "license": "CC-BY-4.0",
  "dataset_sha256": "<sha256 of the exact test dataset bytes>",
  "episode_count": 100
}
```

```bash
cargo build --manifest-path research/jev-lab/Cargo.toml --bin joint_developer_external_evaluator
EXT_EVAL=research/jev-lab/target/debug/joint_developer_external_evaluator
"$EXT_EVAL" \
  --artifact "$D/stage-3-joint/joint-developer-model.cgf" \
  --artifact-sha256 "$(sha256sum "$D/stage-3-joint/joint-developer-model.cgf" | cut -d ' ' -f1)" \
  --baseline-artifact "$D/baseline/joint-developer-model.cgf" \
  --baseline-artifact-sha256 "$(sha256sum "$D/baseline/joint-developer-model.cgf" | cut -d ' ' -f1)" \
  --test-dataset "$D/external-suite/test.json" \
  --test-dataset-sha256 "$(sha256sum "$D/external-suite/test.json" | cut -d ' ' -f1)" \
  --suite-manifest "$D/external-suite/external-suite.json" \
  --suite-manifest-sha256 "$(sha256sum "$D/external-suite/external-suite.json" | cut -d ' ' -f1)" \
  --report "$D/external-suite/comparison-report.json"
```

For CPU smoke validation, use the same schema with three or more distinct
repository-family IDs, `--device cpu`, `--precision f32`, tiny model widths,
and `--steps 1`. The regression fixtures in
`research/jev-lab/tests/developer_agent_training.rs` exercise split
preparation, a multi-step patch/tool-feedback episode, one update in each of the
three supervised stages, one source-continuation update and resume, and full
model-plus-Adam checkpoint recovery. It also checks that
resuming to two updates produces the same held-out losses as an uninterrupted
two-update run. The runner rejects non-finite gradients after unscaling and
before Adam can modify weights or the checkpoint. The separate
`joint_developer_evaluator` process scores exact generated targets, byte-token
accuracy, tool-call matches and any available Praxis/Noesis labels without
using trainer losses or training forward passes.

## Evidence boundary

The tiny fixtures validate architecture wiring, gradient flow, deterministic
splits and checkpoint recovery. They do not measure developer competence or
training quality. The repository-family relationship is curator-supplied; the
preparer cannot infer undisclosed forks. CUDA VRAM monitoring is cooperative
and device-global, not a hard allocation guarantee. Larger licensed datasets,
independent held-out evaluation, and learned-competence claims remain separate
research work.
