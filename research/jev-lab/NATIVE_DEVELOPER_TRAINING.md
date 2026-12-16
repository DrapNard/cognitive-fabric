# Native developer-agent training

This pipeline jointly trains the order-aware source encoder, Praxis, Noesis,
and native byte decoder on multi-turn developer episodes. The dataset schema
retains repository/license/commit/source hashes, source files, objectives,
patches, tool calls and correlated results, and verifier outcomes. Split by
stable repository-family ID so forks and mirrors that could leak context stay
in one partition. The preparer rejects duplicate episodes and writes exact
split hashes. Training independently rejects overlap among split repository
IDs.

The runner supports deterministic CPU or CUDA execution, source-only
continuation pretraining, encoder-decoder episode pretraining, frozen
encoder/decoder cognitive training, joint fine-tuning,
gradient accumulation, Burn autodiff activation checkpointing, validation and
test evaluation, and atomic model-plus-Adam checkpoints after each optimizer
update. Resume with the same data, architecture, stage, device, precision, seed,
and optimizer settings; set `--steps` to the desired total update count.
`--init-from` starts a new staged run from model weights and resets optimizer
state. No random sampling is used by this runner: it cycles deterministically
through the supplied training split.

CUDA admission checks device-global used/free VRAM with `nvidia-smi` before
model setup and polls for the configured ceiling during training. This is a
monitored stop threshold, not a CUDA allocator cap: one in-flight kernel can
exceed it before the next check, and unrelated processes count toward the
ceiling. Run only on a device with adequate headroom. F16 mode initializes
parameters in the selected compute dtype, then keeps an FP32 master copy for
optimizer updates/checkpoints. The forward/backward pass computes in F16; each
microbatch gradient is cast to FP32 before accumulation, and Adam state is
FP32. Updated master weights are cast back to F16 after every optimizer step.
The configurable loss scale is fixed for the run; non-finite gradients abort
before the update, and dynamic loss scaling is not implemented. Checkpoints
store the FP32 master model and optimizer state, so format v2 rejects older
incompatible checkpoints. The ceiling remains monitored rather than
allocator-enforced.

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

Schema version 2 can also carry consented native-agent traces. Enable
`agent_training_trace_capture` together with `agent_collective` to retain
bounded request deltas and completions. The hash-pinned episode export requires
one operator-supplied Praxis/Noesis label row per captured generation; client
tool results remain unverified. Trace capture is off by default, and revoking
it erases the retained database payloads.

```bash
export D=/data/cgf/developer-v1
cargo build --manifest-path research/jev-lab/Cargo.toml \
  --bin developer_training --bin developer_episode_prepare
research/jev-lab/target/debug/developer_training prepare \
  --input /data/cgf/episodes.json --output-dir "$D/split" \
  --seed 20261215 --train-fraction 0.8 --validation-fraction 0.1
```

## RTX 3060 12 GB staged launch

These commands use bounded memory settings intended for a 12 GB card; they are
launch examples, not claims that every model/dataset fits. `--max-vram-mib`
limits total observed device use, including other processes. The values below
reserve 2 GiB at startup and stop if observed total usage exceeds 8 GiB.
Lower microbatches or model widths if actual usage is higher. Build the CUDA
feature once and keep the same executable feature set for the whole run.

```bash
export D=/data/cgf/developer-v1
cargo build --manifest-path research/jev-lab/Cargo.toml --features cuda \
  --bin developer_training --bin developer_agent_train --bin developer_episode_prepare

TRAIN="$D/split/train.json"
VALIDATION="$D/split/validation.json"
TEST="$D/split/test.json"
COMMON="--train $TRAIN --validation $VALIDATION --test $TEST --device cuda --gpu-index 0 --max-vram-mib 8192 --startup-reserve-mib 2048 --precision f16-mixed --loss-scale 128 --activation-checkpointing --gradient-accumulation 4 --micro-batch-size 1 --learning-rate 0.0003 --seed 20261215 --encoder-width 128 --encoder-embedding-width 32 --encoder-hidden-width 128 --encoder-window 1024 --praxis-hidden-width 128 --praxis-message-width 64 --praxis-actions 8 --noesis-candidate-width 16 --noesis-hidden-width 128 --noesis-message-width 64 --noesis-candidates 8 --decoder-conditioning-width 256 --decoder-hidden-width 128 --decoder-embedding-width 32"

# Stage 0: self-supervised continuation on reviewed acquired source documents.
# The acquisition bundle emits reference.json (train), validation.json, and test.json.
# Each example bounds the encoder prefix to 2 KiB and decoder target to 512 bytes.
SOURCE_COMMON="--train $D/acquisition/source-pretraining/reference.json --validation $D/acquisition/source-pretraining/validation.json --test $D/acquisition/source-pretraining/test.json --device cuda --gpu-index 0 --max-vram-mib 8192 --startup-reserve-mib 2048 --precision f16-mixed --loss-scale 128 --activation-checkpointing --gradient-accumulation 4 --micro-batch-size 1 --learning-rate 0.0003 --seed 20261215 --encoder-width 128 --encoder-embedding-width 32 --encoder-hidden-width 128 --encoder-window 1024 --praxis-hidden-width 128 --praxis-message-width 64 --praxis-actions 8 --noesis-candidate-width 16 --noesis-hidden-width 128 --noesis-message-width 64 --noesis-candidates 8 --decoder-conditioning-width 256 --decoder-hidden-width 128 --decoder-embedding-width 32"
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
```

To resume a stage after interruption, rerun that exact stage command with the
same output directory and settings, increase `--steps` to the intended total,
and add `--resume`. Do not pass `--init-from` when resuming. For example:

```bash
research/jev-lab/target/debug/developer_training train -- $COMMON \
  --output "$D/stage-3-joint" --stage joint --steps 20000 --resume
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
before Adam can modify weights or the checkpoint.

## Evidence boundary

The tiny fixtures validate architecture wiring, gradient flow, deterministic
splits and checkpoint recovery. They do not measure developer competence or
training quality. The repository-family relationship is curator-supplied; the
preparer cannot infer undisclosed forks. CUDA VRAM monitoring is cooperative
and device-global, not a hard allocation guarantee. Larger licensed datasets,
independent held-out evaluation, and learned-competence claims remain separate
research work.
