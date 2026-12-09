# Jev research and experimental program

**Status: active research; no general cognitive capability is claimed.**

Jev is the shared family of trainable cognitive architectures. Praxis specializes
in orchestration and decisions; Noesis specializes in planning, exploration,
solving, criticism and reflection. Both must consume structured/latent
representations and remain independent of conventional LLM calls. The Language
Interface remains the only deployed subsystem allowed to use a conventional
LLM. This document records research options and the first executable training
slice; it is not evidence that the final architecture has been selected.

## Research comparison

| Research line | Mechanism and reported evidence | Relevance to Jev | Limit / decision |
| --- | --- | --- | --- |
| HRM | Two recurrent modules update at different time scales. The paper reports strong results on structured puzzle, maze and ARC tasks from small task-specific datasets. [Paper](https://arxiv.org/abs/2506.21734), [Apache-2.0 code](https://github.com/sapientinc/HRM) | Compare hierarchical recurrence and adaptive stopping for Noesis planning. | Existing implementation is PyTorch/CUDA-oriented; published task results do not establish general reasoning. Reproduce only after establishing our own data and budget baselines. |
| TRM | A small shared recursive network repeatedly updates latent state and candidate output. The paper reports 7M parameters and ARC benchmark results. [Paper](https://arxiv.org/abs/2510.04871), [MIT code](https://github.com/SamsungSAILMontreal/TinyRecursiveModels) | Compare parameter sharing and recursive refinement against a fixed-depth graph model. | Official training recipes include GPU-intensive experiments; evaluate a small ablation rather than assume the reported scaling transfers. |
| Neural Algorithmic Reasoning / CLRS | Models learn algorithmic procedures through structured inputs, outputs and intermediate hints. CLRS provides graph and algorithm tasks, with train/test sizes intended to measure generalization. [Paper](https://arxiv.org/abs/2205.15659), [Apache-2.0 code](https://github.com/google-deepmind/clrs) | Initial official Noesis benchmark direction for structured reasoning and size generalization. | One DAG shortest-path task is now imported and measured; current evidence does not establish reflection or general reasoning. Add other tasks and models. |
| JEPA / world models | Predict target representations from context representations instead of reconstructing raw observations. I-JEPA starts with image representations; V-JEPA2 extends to video and action-conditioned prediction. [I-JEPA paper](https://arxiv.org/abs/2301.08243), [V-JEPA2 code](https://github.com/facebookresearch/vjepa2) | Possible future learned transition/world model when CGF has validated typed observations and action outcomes. | Current models and image/video datasets are oversized and modality-specific for this first symbolic path. No image, audio or video model is introduced here. |
| COCONUT / continuous latent reasoning | Reuses a language model's hidden states as continuous thought representations. [Paper](https://arxiv.org/abs/2412.06769), [MIT code](https://github.com/facebookresearch/coconut) | Useful reference for iterative latent state and teacher-distillation experiments. | The implementation is coupled to a causal language model and language-formatted reasoning data; it cannot be the deployed Noesis model. |
| DeepCritic, Reflexion, Self-Refine, PRefLexOR | Critique, feedback and revision improve selected LLM tasks; Reflexion and Self-Refine retain textual feedback while making repeated model calls. DeepCritic uses teacher-generated critique data and process scoring; PRefLexOR uses preference optimization. [DeepCritic](https://arxiv.org/abs/2505.00662), [Reflexion](https://arxiv.org/abs/2303.11366), [Self-Refine](https://arxiv.org/abs/2303.17651), [PRefLexOR](https://arxiv.org/abs/2410.12375) | Study error labels, alternative generation, confidence and stopping objectives for a learned Noesis critic/reflector. | Repeating an LLM call or storing verbal feedback is not a learned cognitive reflection capability. A native critic needs non-linguistic state labels and an independent held-out test. |
| Process Reward Models | Score intermediate reasoning steps rather than only final answers. PRM800K contains human judgments of math reasoning steps; ProcessBench tests identification of first incorrect steps. [PRM paper](https://arxiv.org/abs/2305.20050), [MIT data/code](https://github.com/openai/prm800k), [ProcessBench](https://arxiv.org/abs/2412.06559) | Inform process-level critic objectives and calibration. | These are textual/math traces, not native Jev state transitions. Any conversion needs provenance, licensing review and an explicit representation mapping; no data is silently imported. |
| Graph networks and learned memory | Message passing gives permutation-aware graph computation; Neural Turing Machines and DNCs add trainable read/write memory. [NTM](https://arxiv.org/abs/1410.5401), [DNC](https://www.nature.com/articles/nature20101) | Candidate foundation for graph-structured latent states, variable-size inputs and episodic memory. | Evaluate against algorithmic baselines and recurrence ablations. A memory buffer alone is not evidence of learned memory use. |
| Adaptive computation / learned coordination | Adaptive Computation Time learns when to stop recurrent updates; policy learning and multi-agent RL can train allocation/coordination. [ACT](https://arxiv.org/abs/1603.08983) | Candidate for bounded Noesis depth and Praxis model/skill selection. | Hard runtime caps stay deterministic and outside models. Learned choices must be evaluated against fixed-compute baselines and cannot grant permissions. |

## Shared Jev model contract under study

For a typed cognitive graph `G = (V, E, X)`, role `r` maintains trainable
parameters `theta_r`, latent node/edge state `Z_r^t`, bounded working memory
`M_r^t`, and a typed input message `C_r^t`. A candidate recurrent transition is

`(Z_r^(t+1), M_r^(t+1), a_r^t, q_r^t) = F_r(theta_r, G, Z_r^t, M_r^t, C_r^t)`

where `a` is a structured proposal and `q` is a calibrated uncertainty or
process estimate. Cross-model communication is a bounded projection of latent
state plus typed symbolic fields and evidence references; it never includes
permissions. Praxis and Noesis have independent parameters and objectives while
sharing schemas, artifact checks, memory contracts and evaluation harnesses.

This is a testable interface proposal, not a proof that one GNN or recurrence is
the correct Jev architecture. Planned comparisons include a fixed-depth MLP,
shared-weight recurrent MLP, graph message passing, hierarchical recurrence,
and learned memory. Compare each against exact algorithmic solvers and fixed
compute budgets. The runtime keeps time, memory, call and tool ceilings outside
all trainable models.

## First executable slice: graph transition learning

`research/jev-lab/src/lib.rs` defines a small autodiff model trained to classify whether
a candidate directed edge performs a valid Bellman-Ford distance relaxation.
The dataset generator creates bounded weighted DAGs and algorithm transition
labels. Training and validation graphs have 5–10 vertices with disjoint seeds;
the held-out test graphs have 12–18 vertices and another seed. The validation
split is reported but is not used for checkpoint selection yet. The model uses
shared weights for 9 hand-engineered edge/state features and a 32-unit ReLU MLP.
For edge `(u,v)` at transition `t`, it minimizes weighted cross-entropy
`CE(f_theta(x_uv^t), 1[d_u^t + w_uv < d_v^t])` using Burn reverse-mode autodiff
and Adam, then writes a backend-independent Burn checkpoint. Per-edge inference
is repeatedly applied to bounded Bellman-Ford state updates. The report measures validation and test
edge accuracy, test positive precision/recall, exact final-distance agreement,
training/evaluation time, parameter count and provider calls.

This is a controlled procedural dataset, not an external benchmark and not a
reflection dataset. It tests a narrow learned transition mechanism and graph-size
generalization. It does not yet test realistic exploration, assumptions,
alternative strategies, memory across tasks, calibrated uncertainty, learned
Praxis–Noesis coordination, or Engine integration. Procedural labels are derived
from a deterministic shortest-path algorithm, so this experiment must report the
exact-solver baseline and cannot claim independent general reasoning.

### First CPU result

Run on 9 December 2026 with Burn Flex CPU, seed `5351778626537083721`, 512
training graphs (5–10 vertices), 64 validation graphs (5–10 vertices on a
disjoint seed), 128 held-out test graphs (12–18 vertices), batch size 256, 12
epochs, Adam learning rate `0.003`, and positive-class weight `8`. The dataset
contained 26,306 training transitions; the model has 386 parameters.

| Metric | Result |
| --- | ---: |
| Validation edge accuracy | 99.29% |
| Validation exact-distance agreement | 100% |
| Held-out test edge accuracy | 99.02% |
| Held-out positive precision / recall | 99.33% / 91.91% |
| Held-out exact-distance agreement | 68.75% (88 / 128 graphs) |
| Exact algorithm baseline | 100% (128 / 128 graphs) |
| Training / validation + test evaluation | 3.41 s / 0.41 s |
| Process peak RSS | 126,856 KiB (about 124 MiB) |
| Provider calls / GPU use | 0 / 0; CPU Flex only |

These are procedural task metrics, not research-benchmark scores. The high
edge-level accuracy obscures transition errors that compound into shortest-path
failures, and the perfect validation exact score does not transfer to larger
test graphs. This is negative evidence against integrating the model now. GPU
VRAM was not measured because this run did not use a GPU. The result was
produced by the command in this document; a separate lab test also verifies
checkpoint serialization, loading, inference, and refusal to overwrite an
existing candidate.

Build/run on CPU with the optional feature:

```sh
cargo run --manifest-path research/jev-lab/Cargo.toml --release -- train \
  --output artifacts/noesis-bellman-ford --graphs 512 --epochs 12 --batch-size 256
```

The training laboratory is a separate Cargo workspace so research-only ML
dependencies and their large platform-specific dependency graph do not enter
the deployed CGF runtime or its lockfile. CUDA support is separately
feature-gated with `--features cuda`. Burn 0.22 supports CPU and CUDA
backends, reverse-mode autodiff and model records; CPU is the reproducible
fallback. See [Burn 0.22 documentation](https://burn.dev/docs/burn/) and the
[training workflow](https://burn.dev/books/burn/basic-workflow/index.html).

## Official CLRS-30 DAG shortest-path run

The procedural experiment above could not establish performance on an
independent benchmark. The research lab now imports the versioned official
CLRS-30 DAG shortest-path TFRecords through
`research/jev-lab/tools/export_clrs_dag.py`. The exporter bounds archive,
record, split and graph sizes; checks TFRecord CRC32C; writes source, directed
edges and official final `hint_d` distances to JSONL; and produces a manifest
with the archive and split SHA-256 values. The Rust trainer validates all three
split hashes before training. The archive used here had SHA-256
`7743b2f14459c34eb25f1eb6a70047924634bfd00f2ddf5872456b75f73c93b3`.
The upstream benchmark specifies 1,000 train trajectories at 16 nodes and 32
test trajectories at 64 nodes for this algorithm ([CLRS repository and
benchmark](https://github.com/google-deepmind/clrs#the-clrs-algorithmic-reasoning-benchmark)).
The exporter wrote 1,000 train, 32 validation and 32 test examples; only the
first 512 canonical training examples were used. No dataset files or weights
are checked into the repository.

For training labels, the lab replays its bounded shortest-path transition
procedure over the official training graph inputs. It does not train against
the benchmark's intermediate hint trace directly. Validation and final-distance
evaluation compare against the official final `hint_d`; the exact solver is
evaluated on the same labels. This separation is recorded so edge classification
accuracy is not confused with official task accuracy.

Run on 9 December 2026 using Burn Flex CPU, seed
`5351778626537083721`, 512 training graphs, all 32 validation and 32 test
graphs, 12 epochs, batch size 256, Adam learning rate `0.003`, and positive
class weight 8:

| Metric | Result |
| --- | ---: |
| Train graphs / generated transition examples | 512 / 92,624 |
| Validation transition accuracy | 99.76% |
| Validation exact-distance agreement | 32/32 (100%) |
| Derived 64-node test transition accuracy (diagnostic) | 99.66% |
| Derived transition positive precision / recall | 97.29% / 88.86% |
| Official test exact-distance agreement | 14/32 (43.75%) |
| Exact solver on same official test labels | 32/32 (100%) |
| Parameters / training / evaluation time | 386 / 12.12 s / 0.88 s |
| Peak process RSS / provider calls / GPU | 2,969 MiB / 0 / unused |
| CPU / RAM at run time | AMD Ryzen 5 5500 / 46 GiB system memory |
| Dataset manifest SHA-256 | `35d67bd505c11cab6acd4d789c505845cc5589c170c56834f80c036cebbeae82` |
| Model checkpoint SHA-256 | `a05679666c547ca6f6a4b069cf03905b9f290aa28a46af278c54f505c2e7331c` |

Split JSONL hashes (train/val/test):
`e4e2fe57c22125da38fdfd52510e059d7e315563c7f501bf63ed9bd812d25ba5`,
`3e0a01d56bb529d7a8089547b6e1f8e6d880a89dbab145982a212fc56727db0d`,
`b260f30d6d299208cc48e51459a2bea247e5c7e50f96a04a2ad7601e6ab02960`.

The checkpoint hash identifies this specific artifact. A second same-seed run
produced identical metrics and tensor payload bytes, but a different raw
Burnpack hash because Burnpack assigns new tensor parameter IDs during save.
Only 32 bytes of the two 2,312-byte files differed, all in those ID fields.

The transition precision/recall/accuracy figures are diagnostic labels derived
from local Bellman-Ford replay; they are not official CLRS metrics. Only the
final-distance comparison uses CLRS `hint_d`. The model reached perfect
validation distance agreement, yet only 14/32 exact shortest-path outcomes on
the larger official test split.
This is negative evidence for integration: small local errors compound, and
held-out success remains well below the exact algorithm. The 3 GiB peak RSS is
also a material cost for this tiny model and needs investigation before scaling.
This is one structured task with algorithmically generated benchmark graphs;
it does not establish general reasoning, reflection, memory or cooperation.

Reproduce after exporting the pinned dataset:

```sh
python3 research/jev-lab/tools/export_clrs_dag.py \
  /path/to/CLRS30_v1.0.0.tar.gz /tmp/jev-clrs30-dag
cargo run --manifest-path research/jev-lab/Cargo.toml -- train-clrs \
  --dataset-dir /tmp/jev-clrs30-dag --output /tmp/noesis-clrs-candidate \
  --graphs 512 --epochs 12 --batch-size 256 --learning-rate 0.003
```

## Data, licensing and experimental controls

- Keep generated task seeds, generator version, split policy, graph-size ranges,
  optimizer configuration, model hash and command line in every report.
- Keep train/validation/test graph seeds disjoint. Hold out graph sizes and
  random seeds; add topology and weight-distribution shifts before making a
  generalization claim.
- Record dataset source, version, license, content hash and transformations for
  every imported dataset. HRM is Apache-2.0, TRM and COCONUT code are MIT, and
  CLRS code is Apache-2.0 at the linked repositories; verify dataset-specific
  terms separately before use.
- Do not use benchmark answers or test labels for training, selection, reflection
  feedback, threshold tuning or checkpoint promotion.
- Report CPU/GPU model, memory, peak device memory where available, wall time,
  examples/second, parameters and energy only when directly measured.
- Compare learned results with exact Bellman-Ford/Dijkstra, a simple local
  feature baseline, and parameter/compute-matched neural ablations.
- Reflection experiments must include correct and deliberately corrupted
  intermediate states, measure error detection and post-correction accuracy,
  and include equal-compute controls to establish whether reflection helps.

## Open work and acceptance gates

1. **Partial:** official CLRS-30 import, split hashes, a CPU training run, and
   exact-solver comparison exist for DAG shortest paths. Add algorithms and
   repeatable resource profiling before making broader claims.
2. **Partial:** CLRS canonical validation/test and an exact-solver baseline are
   measured. Add matched local-feature and architecture baselines plus repeated
   seeds before comparing candidate models.
3. Train a separate learned critic to detect injected state/transition errors;
   measure correction lift, false alarms and confidence calibration at equal
   compute. Do not call the current transition classifier a reflector.
4. Compare recurrence and graph message passing; add held-out topologies and
   weight distributions.
5. Train a Praxis policy and Noesis role/expert models independently, then test
   learned latent coordination against isolated models and no-communication
   controls.
6. Add a versioned typed latent-memory protocol and safe candidate lifecycle.
7. Integrate only models that pass independent benchmarks into the Engine, then
   remove legacy cognitive LLM routes. Until then, a provider-free task may still
   be limited to the currently implemented exact solvers.
