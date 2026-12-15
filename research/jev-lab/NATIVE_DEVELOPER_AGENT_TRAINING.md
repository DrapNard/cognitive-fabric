# Native developer-agent training

This pipeline prepares repository-disjoint episodes and jointly optimizes the order-aware modality encoder, Praxis, Noesis, and native byte decoder. Episodes preserve license/commit/source hashes, code context, objectives, ordered text/code/patch/tool-call targets, correlated tool results, verifier labels, and Praxis/Noesis supervision. Curators must assign the same `repository_id` to forks or mirrors that must stay in one split.

## Prepare data

Input is schema-version-1 JSON. Each episode has `repository`, `source_context`, `objective`, `steps`, `verification_outcomes`, and `outcome`. See the tiny fixture in `research/jev-lab/tests/developer_agent_training.rs` for all required fields. Source-file hashes and tool-result `call_id` correlations are validated. Splits are assigned by a seeded hash of repository identity; the manifest binds source and split hashes and lists repository assignments.

```bash
cargo run --manifest-path research/jev-lab/Cargo.toml --bin developer_episode_prepare -- \
  --input /data/cgf/developer-episodes.json \
  --output-dir /data/cgf/split-20261215 \
  --seed 20261215 --train-fraction 0.8 --validation-fraction 0.1
```

The remaining 0.1 is test data. At least three distinct repository IDs are required.

## RTX 3060 12 GB staged training

Build/run with the existing Burn CUDA feature. The default profile below caps total device use at 8 GiB and requires 2 GiB free before model allocation, leaving headroom for display/other processes. Lower batch accumulation, widths, or sequence windows when your corpus or desktop load needs more room. Admission and `nvidia-smi` monitoring reject/abort between bounded episode updates; Burn has no allocator-enforced ceiling for a single in-flight operation.

Stage A trains encoder + decoder while freezing Praxis and Noesis:

```bash
cargo run --release --manifest-path research/jev-lab/Cargo.toml --features cuda --bin developer_agent_train -- \
  --train /data/cgf/split-20261215/train.json \
  --validation /data/cgf/split-20261215/validation.json \
  --test /data/cgf/split-20261215/test.json \
  --output /models/cgf/developer-stage-a \
  --stage encoder-decoder --device cuda --gpu-index 0 \
  --precision f16-mixed --activation-checkpointing \
  --max-vram-mib 8192 --startup-reserve-mib 2048 --monitor-interval-seconds 1 \
  --gradient-accumulation 4 --micro-batch-size 1 \
  --steps 20000 --learning-rate 0.0003 --seed 20261215
```

Stage B initializes from Stage A weights, resets Adam, and trains Praxis/Noesis with encoder and decoder frozen:

```bash
cargo run --release --manifest-path research/jev-lab/Cargo.toml --features cuda --bin developer_agent_train -- \
  --train /data/cgf/split-20261215/train.json \
  --validation /data/cgf/split-20261215/validation.json \
  --test /data/cgf/split-20261215/test.json \
  --output /models/cgf/developer-stage-b \
  --init-from /models/cgf/developer-stage-a/joint-training.checkpoint \
  --stage cognitive --device cuda --gpu-index 0 \
  --precision f16-mixed --activation-checkpointing \
  --max-vram-mib 8192 --startup-reserve-mib 2048 --monitor-interval-seconds 1 \
  --gradient-accumulation 4 --micro-batch-size 1 \
  --steps 20000 --learning-rate 0.0003 --seed 20261215
```

Stage C initializes from Stage B and fine-tunes all four components together:

```bash
cargo run --release --manifest-path research/jev-lab/Cargo.toml --features cuda --bin developer_agent_train -- \
  --train /data/cgf/split-20261215/train.json \
  --validation /data/cgf/split-20261215/validation.json \
  --test /data/cgf/split-20261215/test.json \
  --output /models/cgf/developer-stage-c \
  --init-from /models/cgf/developer-stage-b/joint-training.checkpoint \
  --stage joint --device cuda --gpu-index 0 \
  --precision f16-mixed --activation-checkpointing \
  --max-vram-mib 8192 --startup-reserve-mib 2048 --monitor-interval-seconds 1 \
  --gradient-accumulation 4 --micro-batch-size 1 \
  --steps 20000 --learning-rate 0.0001 --seed 20261215
```

Each stage writes `joint-training.checkpoint` after every optimizer update and `evaluation-report.json` after independent validation and test evaluation. Resume an interrupted stage by re-running the same command with the same output, data, stage, precision, memory policy, seed, learning rate, and dimensions, increasing `--steps` to the new total and adding `--resume`. `--init-from` deliberately transfers only model weights to a new stage and starts a fresh optimizer; `--resume` restores the exact same stage's model and Adam state.

For reproducible CPU fixtures, omit `--features cuda`, set `--device cpu --precision f32`, and use `--steps 1 --gradient-accumulation 1 --micro-batch-size 1`. CUDA is rejected without the feature; mixed precision is rejected on CPU.

## Precision and evidence boundary

`f16-mixed` configures CUDA model tensors to F16, casts each supervised loss to F32, applies the configurable static loss scale (`--loss-scale`, default 128), and accumulates gradients across the configured microbatches. Burn 0.22 does not expose autocast, dynamic loss scaling, or F32 master weights through this runtime API, so this is lower precision model execution with F32 loss accumulation, not a fully managed AMP implementation. Monitor/guard behavior is implemented, but CUDA precision stability and per-operation peak usage still require physical RTX 3060 verification. Fixture tests verify objective wiring and gradients; they do not establish learned developer competence.
