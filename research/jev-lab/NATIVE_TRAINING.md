# Native encoder and decoder training fixtures

These commands cover reproducible dataset splitting, optimizer checkpoint
recovery, artifact loading, and held-out generation/encoding metrics. They are
bounded infrastructure fixtures, not a production-scale corpus pipeline or
evidence of learned semantic competence. Encoder data is limited to 64 rows and
2 MiB; decoder data is limited to 10,000 rows and 64 MiB. Keep training and
evaluation source data separate and review provenance/licensing before use.

The split utility rejects duplicate rows and writes a seeded SHA-256 split plus
`split-manifest.json`. Training and evaluation reports include data hashes.
Encoder resume restores both the Burn model record and Adam optimizer state and
checks the trainer, dataset hash, artifact/modality, output width, seed, and
learning rate before continuing. Decoder resume has equivalent identity checks.

## CPU smoke: encoder

Run from the repository root with a fresh temporary directory:

```bash
D="$(mktemp -d /tmp/cgf-native-training.XXXXXX)"
cargo run --manifest-path research/jev-lab/Cargo.toml --bin native_dataset_prepare -- \
  --kind modality-encoder \
  --input research/jev-lab/examples/modality_encoder_fixture.json \
  --output-dir "$D/encoder-data" --seed 19
cargo run --manifest-path research/jev-lab/Cargo.toml --bin modality_encoder_train -- \
  --dataset "$D/encoder-data/train.json" --eval-dataset "$D/encoder-data/eval.json" \
  --output-dir "$D/encoder-v1" --artifact-id native.encoder.smoke.v1 \
  --modality source_code --output-width 2 --steps 1 --seed 19 \
  --checkpoint-state "$D/encoder.state"
cargo run --manifest-path research/jev-lab/Cargo.toml --bin modality_encoder_train -- \
  --dataset "$D/encoder-data/train.json" --eval-dataset "$D/encoder-data/eval.json" \
  --output-dir "$D/encoder-v2" --artifact-id native.encoder.smoke.v1 \
  --modality source_code --output-width 2 --steps 2 --seed 19 \
  --checkpoint-state "$D/encoder.state" --resume-state "$D/encoder.state"
```

The second invocation resumes the one-update checkpoint to two total updates;
its training report includes held-out MSE and mean cosine similarity.

## CPU smoke: decoder

```bash
D="$(mktemp -d /tmp/cgf-native-training.XXXXXX)"
cargo run --manifest-path research/jev-lab/Cargo.toml --bin native_dataset_prepare -- \
  --kind native-decoder \
  --input research/jev-lab/examples/native_decoder_fixture.jsonl \
  --output-dir "$D/decoder-data" --seed 19
cargo run --manifest-path research/jev-lab/Cargo.toml --bin native_decoder -- \
  --dataset-jsonl "$D/decoder-data/train.jsonl" \
  --eval-dataset-jsonl "$D/decoder-data/eval.jsonl" \
  --output-dir "$D/decoder-v1" --model-id native.decoder.smoke --steps 1 \
  --hidden-width 8 --embedding-width 4 --seed 19 \
  --checkpoint-state "$D/decoder.state"
cargo run --manifest-path research/jev-lab/Cargo.toml --bin native_decoder -- \
  --dataset-jsonl "$D/decoder-data/train.jsonl" \
  --eval-dataset-jsonl "$D/decoder-data/eval.jsonl" \
  --output-dir "$D/decoder-v2" --model-id native.decoder.smoke --steps 2 \
  --hidden-width 8 --embedding-width 4 --seed 19 \
  --checkpoint-state "$D/decoder.state" --resume-state "$D/decoder.state"
```

The decoder report includes held-out exact-match fraction and position-wise
byte accuracy from unconstrained greedy byte generation.

## CUDA

Use the same preparation commands and replace the trainer invocations with the
CUDA feature/device flags below. These are execution-path smoke commands, not
large campaigns. CUDA requires a supported Burn backend and visible GPU.

```bash
cargo run --manifest-path research/jev-lab/Cargo.toml --features cuda --bin modality_encoder_train -- \
  --dataset "$D/encoder-data/train.json" --eval-dataset "$D/encoder-data/eval.json" \
  --output-dir "$D/encoder-cuda" --artifact-id native.encoder.cuda-smoke.v1 \
  --modality source_code --output-width 2 --steps 1 --seed 19 --device cuda --cuda-device 0 \
  --checkpoint-state "$D/encoder-cuda.state"
cargo run --manifest-path research/jev-lab/Cargo.toml --features cuda --bin native_decoder -- \
  --dataset-jsonl "$D/decoder-data/train.jsonl" --eval-dataset-jsonl "$D/decoder-data/eval.jsonl" \
  --output-dir "$D/decoder-cuda" --model-id native.decoder.cuda-smoke --steps 1 \
  --hidden-width 8 --embedding-width 4 --seed 19 --device cuda --gpu-index 0 \
  --checkpoint-state "$D/decoder-cuda.state"
```

For a fresh process recovery check, rerun either command with `--steps 2`, a
fresh output directory, and both `--checkpoint-state PATH --resume-state PATH`.
Reports explicitly set `learned_competence_claimed` to false. Evaluation is
generation/representation plumbing on small held-out rows, not independent
semantic validation.
