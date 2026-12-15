# Native model training on RTX 3060 12 GB

This is the reproducible **component-stage** launch path available today. It is not joint developer-agent training: Praxis and Noesis still train on their task-specific orchestration/maze distributions, and encoder/decoder datasets are separate. Do not combine their metrics as one agent score.

## 0. Keep runs bounded

Use a private, versioned dataset directory and fresh output directories. Record repository, commit, license, source hashes and deduplication decisions in the dataset manifest. Do not put secrets or generated checkpoints in the source tree. Start with one GPU and small windows/microbatches. Burn CUDA support does not currently enforce a VRAM ceiling or provide mixed-precision training; monitor with `nvidia-smi` and stop a run that exceeds the operator's budget. CUDA has not been validated on the RTX 3060 in this change.

```bash
nvidia-smi
```

## 1. Prepare and train an order-aware modality encoder

`modality_encoder_train` accepts schema-version-1 JSON with `examples: [{"payload":[byte,...],"target":[float,...]}]`. The target vectors must come from a documented training signal; random or hash-derived targets only validate plumbing. Keep a separate held-out dataset. The encoder reads source bytes in order, and the checkpoint pins dataset hash, architecture dimensions, seed and optimizer state.

```bash
cargo run --manifest-path research/jev-lab/Cargo.toml --features cuda --bin modality_encoder_train -- \
  --dataset /data/cgf/code-train.json \
  --eval-dataset /data/cgf/code-heldout.json \
  --output-dir /models/cgf/code-encoder-r1 \
  --artifact-id cgf.encoder.code \
  --modality source_code \
  --device cuda --cuda-device 0 \
  --steps 1000 --learning-rate 0.0003 --seed 20261215 \
  --embedding-width 32 --hidden-width 64 --sequence-window 256 \
  --micro-batch-size 1 \
  --checkpoint-state /checkpoints/cgf/code-encoder.state
```

To resume, keep the same dataset and all pinned settings, increase `--steps` to the new total update count, and add:

```bash
--resume-state /checkpoints/cgf/code-encoder.state
```

The trainer rejects a checkpoint when its identity pins differ. The current encoder dataset cap is 2 MiB total and 8 KiB per example, so this is a fixture/small-data path, not yet a repository-scale corpus loader.

## 2. Train Praxis, Noesis and decoder components

These commands train existing component objectives, not a shared developer-agent objective. Praxis and Noesis remain CPU trainers; CUDA is currently available only for the encoder and byte decoder.

```bash
cargo run --manifest-path research/jev-lab/Cargo.toml --bin praxis_orchestration -- \
  --episodes 128 --epochs 4 --seed 73191 \
  --output-dir /models/cgf/praxis-orchestration-r1 \
  --checkpoint-state /checkpoints/cgf/praxis-orchestration.state

cargo run --manifest-path research/jev-lab/Cargo.toml --bin noesis_roles -- \
  --role all --seeds 101,211,307 \
  --train-instances 80 --validation-instances 24 --test-instances 32 \
  --epochs 8 \
  --output-dir /models/cgf/noesis-maze-r1 \
  --report /models/cgf/noesis-maze-r1/report.json \
  --checkpoint-state /checkpoints/cgf/noesis-maze.state
```

Resume each run by supplying the corresponding `--resume-state` and the same run settings. Noesis generates bounded maze examples and Praxis samples its built-in orchestration environment; neither command consumes source repositories, code patches or tool-feedback trajectories.

The byte decoder JSONL schema is `{"conditioning":[float,...],"target_utf8":"..."}` (or `target_bytes_hex`). Conditioning width must match the native cognitive vector at inference. Keep evaluation rows separate and repository-disjoint when the upstream data supports it.

```bash
cargo run --manifest-path research/jev-lab/Cargo.toml --features cuda --bin native_decoder -- \
  --dataset-jsonl /data/cgf/decoder-train.jsonl \
  --eval-dataset-jsonl /data/cgf/decoder-heldout.jsonl \
  --output-dir /models/cgf/byte-decoder-r1 \
  --model-id cgf.decoder.byte --artifact-revision 1 \
  --device cuda --gpu-index 0 \
  --steps 1000 --learning-rate 0.0003 --seed 20261215 \
  --hidden-width 64 --embedding-width 32 \
  --checkpoint-state /checkpoints/cgf/byte-decoder.state
```

Resume with `--resume-state /checkpoints/cgf/byte-decoder.state`, the same dataset and architecture pins, and a larger total `--steps` value.

## Readiness boundary

The byte-LSTM encoder replaces the lossy histogram for new artifacts; version-1 histogram artifacts remain loadable for compatibility. A passing fixture demonstrates order sensitivity and checkpoint/artifact wiring only. Before a developer-agent campaign, implement a repository-grouped episode schema, source/provenance retention through training, shared optimizer/checkpoint across encoder + Praxis + Noesis + decoder, code/tool-feedback objectives, strict repository-disjoint evaluation, mixed precision and a hard device memory budget. The above commands do not establish developer-agent competence.
