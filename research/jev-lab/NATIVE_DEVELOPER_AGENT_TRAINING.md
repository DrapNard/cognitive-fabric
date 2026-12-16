# Native developer-agent training

Use the unified `developer_training` entry point to prepare splits and launch
any existing training stage. `prepare` validates and splits episode data;
`train --` forwards trainer flags verbatim to `developer_agent_train`, so device,
precision and resource-policy choices stay explicit and failures remain visible.

This pipeline prepares repository-disjoint episodes and jointly optimizes the order-aware modality encoder, Praxis, Noesis, and native byte decoder. Episodes preserve license/commit/source hashes, code context, objectives, ordered text/code/patch/tool-call targets, correlated tool results, verifier labels, and Praxis/Noesis supervision. Curators must assign the same `repository_id` to forks or mirrors that must stay in one split.

Build the unified CLI and its two delegated sibling binaries once. For CPU use,
omit `--features cuda`; for the RTX 3060 commands below, keep it enabled.

```bash
cargo build --release --manifest-path research/jev-lab/Cargo.toml --features cuda \
  --bin developer_training --bin developer_episode_prepare --bin developer_agent_train
```

## Prepare data

Input is schema-version-1 or schema-version-2 JSON. Each episode has `repository`, `source_context`, `objective`, `steps`, `verification_outcomes`, and `outcome`. See the tiny fixture in `research/jev-lab/tests/developer_agent_training.rs` for required fields. Source-file hashes and tool-result `call_id` correlations are validated. Splits are assigned by a seeded hash of curated repository-family identity; the manifest binds source and split hashes and lists repository assignments.

```bash
research/jev-lab/target/release/developer_training prepare \
  --input /data/cgf/developer-episodes.json \
  --output-dir /data/cgf/split-20261215 \
  --seed 20261215 --train-fraction 0.8 --validation-fraction 0.1
```

The remaining 0.1 is test data. At least three distinct repository IDs are required.

## RTX 3060 12 GB staged training

Build all three sibling executables once with the existing Burn CUDA feature. The unified command delegates to `developer_episode_prepare` and `developer_agent_train`, so those siblings must be present in the same target directory. The default profile below caps total device use at 8 GiB and requires 2 GiB free before model allocation, leaving headroom for display/other processes. Lower batch accumulation, widths, or sequence windows when your corpus or desktop load needs more room. Admission and `nvidia-smi` monitoring reject/abort between bounded episode updates; Burn has no allocator-enforced ceiling for a single in-flight operation.

Each episode is preflight-limited to 256 KiB aggregate source/objective/tool-result context and 64 KiB aggregate generated targets by default. Override with `--max-episode-context-bytes` or `--max-episode-target-bytes` only when available VRAM and activation checkpointing have been checked for the target corpus. These bounds are part of checkpoint identity.

Stage A trains encoder + decoder while freezing Praxis and Noesis:

```bash
research/jev-lab/target/release/developer_training train -- \
  --train /data/cgf/split-20261215/train.json \
  --validation /data/cgf/split-20261215/validation.json \
  --test /data/cgf/split-20261215/test.json \
  --output /models/cgf/developer-stage-a \
  --stage encoder-decoder --device cuda --gpu-index 0 \
  --precision f16-mixed --activation-checkpointing \
  --max-vram-mib 8192 --startup-reserve-mib 2048 --monitor-interval-seconds 1 \
  --gradient-accumulation 4 --micro-batch-size 1 \
  --max-episode-context-bytes 262144 --max-episode-target-bytes 65536 \
  --steps 20000 --learning-rate 0.0003 --seed 20261215
```

Stage B initializes from Stage A weights, resets Adam, and trains Praxis/Noesis with encoder and decoder frozen:

```bash
research/jev-lab/target/release/developer_training train -- \
  --train /data/cgf/split-20261215/train.json \
  --validation /data/cgf/split-20261215/validation.json \
  --test /data/cgf/split-20261215/test.json \
  --output /models/cgf/developer-stage-b \
  --init-from /models/cgf/developer-stage-a/joint-training.checkpoint \
  --stage cognitive --device cuda --gpu-index 0 \
  --precision f16-mixed --activation-checkpointing \
  --max-vram-mib 8192 --startup-reserve-mib 2048 --monitor-interval-seconds 1 \
  --gradient-accumulation 4 --micro-batch-size 1 \
  --max-episode-context-bytes 262144 --max-episode-target-bytes 65536 \
  --steps 20000 --learning-rate 0.0003 --seed 20261215
```

Stage C initializes from Stage B and fine-tunes all four components together:

```bash
research/jev-lab/target/release/developer_training train -- \
  --train /data/cgf/split-20261215/train.json \
  --validation /data/cgf/split-20261215/validation.json \
  --test /data/cgf/split-20261215/test.json \
  --output /models/cgf/developer-stage-c \
  --init-from /models/cgf/developer-stage-b/joint-training.checkpoint \
  --stage joint --device cuda --gpu-index 0 \
  --precision f16-mixed --activation-checkpointing \
  --max-vram-mib 8192 --startup-reserve-mib 2048 --monitor-interval-seconds 1 \
  --gradient-accumulation 4 --micro-batch-size 1 \
  --max-episode-context-bytes 262144 --max-episode-target-bytes 65536 \
  --steps 20000 --learning-rate 0.0001 --seed 20261215
```

Each stage writes `joint-training.checkpoint` after every optimizer update and `evaluation-report.json` after independent validation and test evaluation. Resume an interrupted stage by re-running the same command with the same output, data, stage, precision, memory policy, seed, learning rate, and dimensions, increasing `--steps` to the new total and adding `--resume`. `--init-from` deliberately transfers only model weights to a new stage and starts a fresh optimizer; `--resume` restores the exact same stage's model and Adam state.

For reproducible CPU fixtures, omit `--features cuda`, set `--device cpu --precision f32`, and use `--steps 1 --gradient-accumulation 1 --micro-batch-size 1`. CUDA is rejected without the feature; mixed precision is rejected on CPU.

## Precision and evidence boundary

`f16-mixed` initializes parameters in the selected compute dtype, then keeps an FP32 master copy for updates/checkpoints. It computes in F16, converts each microbatch gradient to FP32 before accumulation, and keeps Adam moments in FP32. Every successful update recasts the master parameters to the F16 compute model. The fixed loss scale (`--loss-scale`, default 128) aborts on non-finite results; dynamic scaling is unsupported. Checkpoint format v2 stores the master model and optimizer state. VRAM checks observe physical device memory but cannot impose an allocator-level cap or prevent a single operation from overshooting. The tiny CPU fixture validates the dtype/update/restore path; live CUDA precision stability still requires an RTX 3060 campaign smoke check. These fixtures do not establish learned developer competence.
