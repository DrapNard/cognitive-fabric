# Jev research and experimental program

**Status: active research; no general cognitive capability is claimed.**

## Praxis dataset preparation contract — 12 December 2026

The Praxis orchestration runner now emits a versioned CPU `--describe`
contract and a `--prepare-only` report for outcome actor-critic training with
curriculum and heuristic pretraining disabled. The profile is bounded to
16–4,096 training episodes, 1–100 epochs and 20,000 optimizer updates. Split
hashes bind the deterministic procedural environment identities under
separate train, validation and test seed namespaces; they are generator
identities, not independently sourced data or an attestation of semantic
independence. The contract pins the shared recurrent Praxis dimensions and
parameter count (21,849).

For seed 7 with 16 episodes and one epoch, preparation and an actual CPU smoke
run produced matching hashes: train
`263e22df40ff31106b193170008e9275282a484edc82e654aa2f7b2bd2a8a3f5`, validation
`8cd60e65ac04c545a34ff826b7333dda354cd12ca7b2d2554c8b7c981e106d70`, and test
`f822653489f5045cf7904048d063302578f5c3c36ead69ac722121073353f144`. The smoke
run used 16 optimizer updates and reported 0% learned greedy success on each
eight-episode held-out split. This small result is a mechanics check, not a
capability evaluation. A subsequent durable lifecycle slice is recorded below.

## Praxis durable training job and artifact handoff — 12 December 2026

The format-2 native job ledger now accepts a distinct Praxis orchestration
configuration. The Rust CLI converts the versioned preparation report to an
immutable job, checks a registered runner's exact `--describe` contract, and
executes it with fixed arguments, cleared environment, CPU-only training, the
existing address-space/CPU/wall limits, cancellation and child reaping. The
runner checks all four pinned procedural data identities before training.
Rust validates the final report's seed, profile, split hashes, update/parameter
totals and held-out metric, reloads the Praxis manifest/checkpoint, and stores
a bounded versioned artifact bundle with a hash-linked same-runner evaluation
record.

An actual CLI workflow registered runner revision 0.1.2, created a prepared
job for seed 7 (16 train episodes, 8 validation, 8 test, one epoch), and
completed 16 updates. The 21,849-parameter checkpoint reloaded successfully;
test greedy success was 0/8. This confirms pipeline and artifact compatibility,
not useful learned behavior or independent evaluation. Praxis artifacts can
register as immutable inactive native candidates after bundle and job-lineage
validation. An operator can pin a candidate with the native selection history
and load the current pin at server startup. `/v1/jev/praxis-step` executes one
bounded structured step and returns the candidate identity as an unverified
proposal. This does not yet connect Praxis output to the broader task
orchestrator, durable sessions, tools or independent verification; a new pin
requires a server restart. The procedural split hashes are not external dataset
provenance, and same-user process limits are not a complete sandbox.

A later seed-7 CPU smoke registered and selected the trained Praxis candidate
`13959cc9-3988-441c-a040-2ff68e00e740@1`. Server startup loaded the current
pin; two consecutive authenticated HTTP steps reused its artifact-bound 64-wide
latent memory. The same-runner held-out score remained 0/8, so this validates
checkpoint compatibility and runtime wiring only.

## Corrected Praxis policy gradient and Noesis maze supervision — 11 December 2026

The earlier Praxis policy-gradient results are invalid: multiplying cross-
entropy by negative normalized advantage reversed the policy update. The
objective now multiplies cross-entropy by the advantage. Autodiff regression
tests verify that positive advantage raises the selected-action probability
and negative advantage lowers it, for both REINFORCE and clipped PPO. A
single-action episode retains its raw advantage instead of normalizing it to
zero. The runner compares unnormalized, per-episode and eight-episode
collection-batch normalization, REINFORCE, actor-critic and clipped PPO; its
optional heuristic behavior-cloning warm start is reported separately from
outcome-based updates.

The corrected historical 2,048-update actor-critic setting was rerun for seeds
73191, 73192 and 73193. Every sampled and greedy policy scored 0% task success;
the heuristic scored 63.28–66.41% and random scored 0–0.78%. On seed 73191,
unnormalized actor-critic, batch-normalized actor-critic, REINFORCE and PPO also
scored 0%. A four-epoch heuristic warm start followed by PPO reached 25.00%
sampled and 25.39% greedy success after 3,072 total optimizer updates, still
below the heuristic's 63.67%. The matched four-epoch warm-start-only control
reached 22.27% sampled and 27.34% greedy success. Thus, outcome fine-tuning
raised sampled success slightly but did not improve greedy success over the
warm-start control. This remains a single synthetic two-task environment and
does not establish useful Praxis generalization.

The Noesis maze Solver now learns from every reachable state, with a set-valued
target containing every shortest-path action, a Stop target only at the goal,
and a legal-action mask; walls and unreachable cells are excluded from loss.
Solver training, validation and inference receive no candidate conditioning.
Evaluation reports action-wise target recall, a training-majority baseline,
and autonomous complete-route success. Starts and goals are randomized and
exact maze-plus-endpoint cases are kept disjoint across train, validation and
test. The fixed board is still 4×4.

Three 80/24/32 train/validation/test runs (seeds 101, 211 and 307) produce a
small-dataset overfit check and fresh held-out autonomous rollouts. In the
candidate-selection experiment, mixed pools contain a guaranteed BFS answer:
their pass@k is therefore not a Critic capability measure. Learned Solver
samples are evaluated separately, with eight sampled candidates and no
search-inserted answer. Across the three seeds, sampled-pool pass@k and learned
Critic selection are 59.4/59.4%, 65.6/65.6%, and 71.9/71.9%; random selection
is 21.9%, 25.0%, and 18.8%. The shortest-complete-route heuristic reaches
56.3%, 65.6%, and 71.9%, so it matches Critic on two seeds and is 3.1 points
lower on one. Mean Critic gain over this simple cue is only about 1.0 point
across three seeds. In the mixed pools, a guaranteed BFS answer lets the
shortest-complete-route rule reach 100%; Critic reaches 75–84%. The greedy
Solver reaches 31.3–34.4%, while individual Solver-sampled candidates succeed
only 12.4–15.2% of the time. Per-action recall is unstable across seeds (Up
0–70%, Right 16–42%, Down 48–77%, Left 18–43%, Stop 0–9%), close to or only
modestly above majority-action baselines. This is a narrow procedural
navigation result, not evidence of general reflection. The CPU run took about
eight minutes. Full per-action metrics are in
`/tmp/jev-noesis-role-final-corrected.json`; role checkpoints are under
`/tmp/jev-noesis-role-final-corrected/` and are not committed.

The full research-lab all-target test command passes 105 tests, including
Praxis (17 tests) and Noesis roles (six tests for maze overfit, complete
navigation, disjoint splits, candidate-input alignment and sampled-pool
provenance). The new seed-101 trained Solver, Critic, Explorer, Planner and
Reflector checkpoints also pass the ignored Engine smoke test: each artifact
loads through the standard Engine path and executes one bounded inference
cycle, returning unverified output. This is artifact/runtime compatibility,
not an Engine-completed maze task. Strict Clippy for the full lab passes.

The earlier 11 December root test run recorded six failures in
`crates/cogfabric-server/tests/http.rs`, covering legacy provider-backed
agent/tool expectations, effort aliases, admission timing and disconnect
cancellation. That result is superseded by the 12 December
`cargo test --all-targets` run on the current development branch, which passed
all default workspace targets, including the server HTTP tests. Root format,
all-target check and strict Clippy also pass. No legacy LLM cognitive path was
restored to clear the earlier failures. Noesis remains a narrow experimental
maze policy; distance prediction, variable board sizes, broader task families,
and native task-level Praxis–Noesis integration remain open.

## Independent modular Noesis roles and orchestration policy — 11 December 2026

The shared Arche library now exposes independent versioned Solver, Critic,
Explorer, Planner, and Reflector artifacts. The `noesis_roles` runner trains
these roles as separate models on executable 4×4 maze trajectories. It trains
Solver first, then builds role datasets from generated and bounded-search
candidates, including success/failure outcomes and localized loop diagnoses.
Train and inference candidate inputs are aligned: Solver training receives a
zero candidate tensor, as do its inference rollouts. Three held-out seeds were
trained with the same small synthetic maze family. All five role artifacts
were reloaded through the shared loader; an ignored Engine smoke test also
loaded and executed each trained artifact through the production Engine path.

The measured Solver pass@1 was 0% on all three seeds. Search generated a
successful candidate in 50% of the evaluated cases; the fixed pool pass@k and
oracle ceiling were 100% because every pool contains a BFS solution. Critic
selection also scored 100%, while random selection scored 37.5–43.75% and
Solver-confidence selection scored 0%. This apparent Critic result is not
evidence of reflection: the fixed pool exposes goal membership and always
includes a known successful route, making its selection ceiling trivial. A
shortest-complete-route rule also reaches that ceiling. The independent
trained roles are loadable and produce outputs, but the trained Solver does
not solve these mazes and learned reflection has not been demonstrated. The
role report is `/tmp/jev-noesis-role-measured-20261211.json`; checkpoints live
under `/tmp/jev-noesis-role-measured-20261211/` and are intentionally not
committed.

Praxis now has a sampled-outcome orchestration trainer with executable
dependent tasks, experts, typed tools, finite compute/credit budgets,
uncertain outcomes, verification and evidence-gated recovery. On its one
synthetic environment, three 2,048-update runs reached only 4.30–10.16%
success versus 63.28–66.41% for a task-aware heuristic. An 8,192-update run and
several objective adjustments did not close the gap. This is a negative
training result, not a capable orchestration policy.

The release boundary remains experimental. The earlier test failures concerned
provider-backed agent tool selection/pending calls under the language-only
architecture; a later root all-target run passed the server HTTP suite without
restoring those cognitive provider paths. There is not yet a trained task-level
Praxis–Noesis tool workflow or durable server-owned Jev session API. No
independently sourced reasoning dataset, cross-family generalization, useful
learned communication, or capability promotion is demonstrated by these runs.

## Candidate-conditioned reflection audit and paired held-out experiment — 10 December 2026

The earlier critic saw the recurrent state before candidate sampling. The
current runner now samples a proposal, writes that exact proposal into the
versioned typed `CandidateProposal` observation field (v2 index 24), and evaluates it in a second Noesis forward pass from
the same pre-proposal latent state. The critic and value estimates are thus
conditional on the candidate. A candidate and its evaluated latent state are
saved together; a later candidate replaces them only when its learned failure
score is lower. The trainer uses the same candidate-conditioned pass and
selection/rollback operation. Episodes with no labels are neither scored nor
saved as ranked candidates, which prevents an unevaluated delayed-memory state
from displacing a labeled candidate. The shared model library tests that the
same candidate-conditioned checkpoint output is obtained through the artifact
loader used by the Engine.

The reachability process verifier now computes exact directed reachability from
the designated source and compares each labeled candidate bit with the closure.
It therefore rejects the trivial all-reachable assignment when unreachable
nodes exist. In the held-out adversarial probe it falsely accepted 0 of 53–55
all-reachable candidates per seed. This is a finite generated probe, not a
formal verifier audit over arbitrary inputs.

Two scheduled-diagnosis seeds were run on the RTX 3060, each with 512 generated
training episodes, 4,096 updates, batch 8, width 128 (141,459 parameters), and
320 held-out episodes. The independent random seeds share the deterministic
task split procedure but use distinct example seeds. Test exact-episode success:

| Seed | Raw output from scheduled-trained model | Learned candidate critic | Random revision | Adaptive learned control | Independently trained no-feedback model |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 73131 | 34.38% | 47.19% | 24.69% | not run in this binary | 48.13% |
| 73132 | 23.13% | 39.38% | 22.19% | 8.75% | 49.38% |

The learned critic improved over the same scheduled-trained checkpoint's raw
candidate stream by 12.81 and 16.25 percentage points, and exceeded random
revision by 22.50 and 17.19 points. It corrected 43.36% and 34.04% of initially
wrong episodes, while regressing 20.59% and 17.14% of initially correct ones.
Candidate-pair ranking accuracy was 87.8% on the scheduled model's seed 73132
test. However, neither learned-critic run beat its independently trained
no-feedback control (48.13% and 49.38%). The no-feedback seed-73132 checkpoint
itself reached 49.38% exact test success; its validation exact success was
65.0%, not its test result. The adaptive value threshold regressed to 8.75%
test exact success and still did not reduce evaluated candidates (7.8 per
example), so learned stopping is not demonstrated. These are paired outcomes
from narrow synthetic tasks, not evidence that the reflection mechanism
generalizes.

On seed 73132, the scheduled model's learned critic improved over its raw
candidate stream and random revision within that checkpoint, while an
independently trained no-feedback checkpoint performed better overall. The
critic reduced regression relative to raw sampling, but still regressed 17.14%
of initially correct episodes. This is evidence of a narrow candidate-ranking
signal on five generated binary-output families, not a net improvement from
reflection training. Alternatives remain stochastic samples from the same
binary head; process diagnosis is aggregate; there is no typed diagnosis,
explicit strategy alternative, learned backtrack operator, or useful learned
stopping improvement. The model performs up to eight fixed recurrent steps.

The Engine's first paired-checkpoint probe exposed different message widths in
the available trained Praxis (12) and candidate Noesis (16) artifacts. The
shared library and Engine now adapt cross-role vectors by zero-padding or
truncation so either checkpoint can be loaded and invoked. This compatibility
bridge is deterministic and untrained; it does not establish useful learned
communication, and truncation can discard message dimensions. A regression
test now runs the Engine graph-pair path with independently sized message
widths. `cogfabric-jev run-graph` then loaded and executed the actual 141K
candidate-conditioned Noesis checkpoint and the existing 8K trained Praxis
checkpoint, returned two Noesis entity outputs, advanced persistent state to
cycle 1, and wrote the state snapshot with mode 0600. The execution was marked
unverified as designed. This validates artifact loading and a bounded runtime
cycle, not a complete task solve, learned cooperation, or a multitask Praxis
capability.

Reproduce the seed-73132 scheduled and no-feedback conditions (use distinct
output directories):

```bash
cargo run --release --manifest-path research/jev-lab/Cargo.toml --features cuda \
  --bin jev_multitask_noesis -- --device cuda --gpu-index 0 --max-vram-mib 4096 \
  --train-examples 512 --epochs 64 --batch-size 8 --hidden-width 128 \
  --tbptt-window 8 --training-mode scheduled-diagnosis --seed 73132 \
  --output-dir /home/$USER/.cache/cgf-research-data/jev-candidate-conditioned-v2-seed73132-scheduled

cargo run --release --manifest-path research/jev-lab/Cargo.toml --features cuda \
  --bin jev_multitask_noesis -- --device cuda --gpu-index 0 --max-vram-mib 4096 \
  --train-examples 512 --epochs 64 --batch-size 8 --hidden-width 128 \
  --tbptt-window 8 --training-mode no-feedback --seed 73132 \
  --output-dir /home/$USER/.cache/cgf-research-data/jev-candidate-conditioned-v2-seed73132-nofeedback
```

The run sampled process VRAM peak at 2,594,177,024 bytes (about 2.42 GiB) and
peak RSS at 1,591,624 KiB; training took about 166 seconds per seed. The 4 GiB
limit is a sampled soft monitor and the process includes backend context and
workspace allocations. A 3 GiB backend reserve is used for preflight, but this
does not enforce an allocator-level cap. Artifacts/reports are local-only under
`~/.cache/cgf-research-data/jev-candidate-conditioned-*` and are not committed.

The audit also reconciles older answer-oracle measurements: 23.75% (seed 73131)
and 13.44% (seed 73132) were scheduled-diagnosis-trained checkpoints evaluated
with answer-bit inference feedback. The 97.81% result was a different,
answer-oracle-trained seed-73131 checkpoint evaluated with answer-bit feedback;
that checkpoint scored 11.88% without the leaked feedback. They describe
different training/inference conditions, not conflicting reports. The latest
candidate-conditioned seed-73132 report's answer-oracle inference control is
10.0% exact success, again on the scheduled-trained checkpoint.

### Research mechanisms inspected and adaptation boundary

HRM's implementation has separately updated fast and slow recurrent states and
adaptive computation; TRM recursively refines a latent/candidate pair with
deep supervision. The current model shares one recurrent Noesis core and adds
an explicit candidate-conditioned evaluator pass, but it does not reproduce
either full architecture or their complete training recipe. MuZero combines a
learned latent transition/reward/value/policy model with tree search; the
current runner has no learned transition model or MCTS. Expert Iteration
collects search-generated candidates and trains on high-reward examples; this
experiment ranks samples but does not yet train from a replay buffer of
search-improved trajectories. These distinctions guide the next design rather
than being presented as reproduced results. See the [HRM implementation](https://github.com/sapientinc/HRM/blob/main/models/hrm/hrm_act_v1.py),
[TRM training loop](https://github.com/SamsungSAILMontreal/TinyRecursiveModels/blob/main/pretrain.py),
[MuZero paper](https://arxiv.org/abs/1911.08265), and
[TorchRL Expert Iteration recipe](https://github.com/pytorch/rl/blob/main/sota-implementations/expert-iteration/README.md).

The next capability milestone is still open: typed candidate structures,
learned revision/backtracking actions, explicit matched-compute search and
reflection baselines, additional paired seeds and scaling runs, trained Praxis
on decomposition/tool/expert/resource tasks, and multi-family Engine
evaluation. No general reasoning or model-family completion is claimed.

## Reflection mismatch controls and recurrent-memory budget probe — 10 December 2026

The earlier reflection pilot gave the model exact per-entity correctness bits
during training, then compared deployment against an imperfect learned critic.
That objective exposed the target answer and is now retained only as an explicit
`answer-oracle-control` mismatch condition. The trainer supports three
independent training modes: `no-feedback`, `scheduled-diagnosis`, and
`answer-oracle-control`. Each samples Bernoulli candidates from the model's
predictions during its recurrent episode, computes an outcome reward, and
trains a planning-value baseline. The policy objective includes both the
verifiable task outcome and, where a task has local constraints, an aggregate
process score. In the scheduled condition, feedback starts from process
diagnosis and linearly shifts toward the learned critic across the training
updates. The critic predicts whether the sampled trajectory violates any
applicable constraint; it is not given per-node target differences.

The generated process checks cover graph reachability closure, coloring edge
constraints, and prefix-XOR recurrence. Delayed-memory and grid tasks have no
process feedback, preventing their output labels from being smuggled into the
inference cue. The critic's aggregate risk score is broadcast to labeled
entities. Inference draws candidates from the existing recurrent prediction
head, scores candidates with the learned critic, and can restore the latent
state paired with a previously better candidate. This is a useful recovery
scaffold, not a learned symbolic diagnosis or typed strategy generator.

The matched pilot used hidden width 128 (141,459 parameters), 512 training
episodes, 4,096 optimizer updates, batch size 8, and two independent seeds.
Each run consumed about 1.34 GB sampled process VRAM and took 123–142 seconds on
an RTX 3060 under the 4 GiB soft cap. The same training examples/split were used
between objective conditions per seed; no-feedback and scheduled-diagnosis
models were independently initialized and trained. Results are exact task
success on 320 generated test episodes per run:

| Seed | Independently trained no-feedback model | Scheduled-diagnosis model, no inference feedback | Scheduled model, learned critic | Scheduled model, process verifier | Scheduled model, answer-bit feedback | Separately answer-oracle-trained model, answer-bit feedback | Same answer-oracle-trained model, no feedback |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 73131 | 44.69% | 24.69% | 21.25% | 24.69% | 23.75% | 97.81% | 11.88% |
| 73132 | 14.06% | 11.88% | 11.56% | 11.88% | 13.44% | not run | not run |

The first seed's answer-oracle-trained model achieves 97.81% exact success when
fed the per-output answer bit, but only 11.88% without it. The separate 23.75%
figure is the scheduled-diagnosis-trained checkpoint evaluated with an
answer-bit feedback cue; it was not trained on answer-oracle feedback. The
13.44% figure in seed 73132 has the same interpretation. This distinction
reconciles the old report values. The large gap between 97.81% and 23.75% comes
from different training conditions, not conflicting measurements. This is strong
evidence that the former training signal creates an inference mismatch. The
scheduled critic has high aggregate process-failure recall on these generated
constraints (about 95–98% in these runs) but does not improve exact task
success; diagnosis alone is not correction. Across the two seeds, the
independently trained no-feedback model outperforms scheduled-diagnosis
training, while critic-driven inference is below its matching no-feedback
inference arm. These results reject the current reflection method as beneficial
and do not establish that reflection as a capability is ineffective. The
benchmark remains five procedurally generated families with a shared binary
node-label output, not external data or held-out task-family generalization.

To examine the width-512 memory failure, the episode runner gained a
configurable truncated-backpropagation window. With window 1, the 2,138,643-
parameter model completed 128 updates (one pass over 128 examples, batch 1) in
6.1 seconds; sampled process VRAM peaked at 1,283,457,024 bytes (1.20 GiB), and
peak RSS was 1,591,624 KiB. Gradients remained finite and nonzero (first/last
L2 0.0972/0.2453), while the sampled loss moved 0.2710 to 0.2490. The earlier
full-unroll attempt exceeded the configured 4 GiB soft monitor at batch 1.
Window 1 prevents gradient propagation across recurrent calls, so it changes
the learning signal and cannot be treated as an equivalent optimization or as
a quality result. It establishes a feasible short-window memory point only;
activation checkpointing, mixed precision, allocator-level measurements and
quality-matched window comparisons remain open.

### Architecture investigation

The official [HRM paper](https://arxiv.org/abs/2506.21734) and its
[ACT model implementation](https://github.com/sapientinc/HRM/blob/main/models/hrm/hrm_act_v1.py)
were inspected. The implementation separates fast and slow recurrent carries,
uses repeated no-gradient internal cycles followed by a differentiable update,
detaches the carried state, and trains halt/continue decisions from a learned
Q estimate. Its evaluation code uses a fixed maximum number of cycles for
batching. HRM is therefore a source of fast/slow state and adaptive-compute
training mechanisms to test, not a drop-in proof of Jev performance.

The [TRM repository](https://github.com/SamsungSAILMontreal/TinyRecursiveModels)
and [pretraining loop](https://github.com/SamsungSAILMontreal/TinyRecursiveModels/blob/main/pretrain.py)
were also inspected. TRM recursively updates an answer-like state together
with latent work state, uses deep supervision over recursive updates, and
backpropagates through the recursive sequence. These mechanisms motivate the
current comparison against a one-step truncation, but the Burn model has not
yet implemented the TRM recursion or its training schedule. The discussion of
process-supervision limitations is informed by the
[PRM lessons study](https://arxiv.org/abs/2501.07301): intermediate labels can
be poor proxies for useful recovery when trajectories and sampled candidates
do not match deployment.

### Scope and next experiment

This slice implements on-policy diagnosis controls, outcome/process reward
baselines, recurrent truncation and reproducible result reporting. It does not
implement adaptive depth, hierarchical latent workspaces, long-range memory,
typed output heads, an explicit search tree, structured backtracking, licensed
external corpora, multitask Praxis pretraining, or cooperative Engine inference
with these exact trained artifacts. Those remain the next architecture and
integration work. The research matrix records the completion state and
limitations. Checkpoints/reports are retained outside Git under
`~/.cache/cgf-research-data/jev-reflection-*` and
`~/.cache/cgf-research-data/jev-2m-tbptt1-smoke-v1`.

## Shared multitask Noesis and model-generated revision — 10 December 2026

`research/jev-lab/src/bin/jev_multitask_noesis.rs` trains the production-shared
`NoesisModel` from `cogfabric-jev-model`, not a second lab-only network. The
model uses masked relational attention, per-entity recurrent latent state and
eight recurrent steps. Training loss is computed over complete generated
episodes with backpropagation through those eight steps. Five task families
share the same model: directed reachability, bipartite constraint coloring,
prefix-XOR programs, delayed associative memory and binary-grid transforms.
Train/validation/test data use disjoint generator seeds; test data also shifts
graph and memory sizes and composes horizontal and vertical reflection, whose
individual operations occur in training.

This is a fixed-depth candidate: learned adaptive halting, explicit learned
memory read/write, and Praxis multitask pretraining are not implemented in
this runner. The reflection pilot supplies each later recurrent step with the
model's own previous answer. Its critic head is trained on the verifier's
binary correctness labels for those model-generated decisions, using
class-weighted BCE. During the learned-critic arm, only its signed estimate is
fed back. The no-feedback arm gets the same eight recurrent steps and previous
candidate but no error signal; this is the equal-compute self-refinement
control. A perfect binary verifier-feedback arm estimates the correctable
candidate ceiling. It does not evaluate free-form diagnosis or alternative
generation. The critic threshold is selected on validation by end-of-task
accuracy; test labels are not used to select it.

Two RTX 3060 runs (seed 73131, 4,096 optimizer updates each) completed within
the 4 GiB soft process-VRAM monitor:

| Hidden width | Parameters | Training examples | Updates | Train loss | Train time | Peak sampled process VRAM | Test first pass (node / exact episode) | 8-step self-refinement (node / exact episode) | Learned-critic feedback (node / exact episode) | Verifier ceiling |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 141,459 | 1,024 | 4,096 | 0.9486 → 0.1018 | 91.3 s | 3.21 GB | 58.6% / 14.1% | 52.9% / 14.1% | 58.6% / 14.1% | 100% |
| 256 | 545,043 | 512 | 4,096 | 0.9482 → 0.0975 | 88.1 s | 2.21 GB | 59.0% / 13.4% | 49.8% / 10.0% | 59.8% / 12.5% | 100% |
| 256 | 545,043 | 512 | 16,384 | 0.9482 → 0.0973 | 351.7 s | 2.21 GB | 50.0% / 13.1% | 49.9% / 11.9% | 50.0% / 13.4% | 100% |

The 545K model improves aggregate test node accuracy by 10.0 percentage points
over its eight-step self-refinement control and by 0.8 points over its first
pass, but exact episode success is 0.9 points below its first pass and 2.5
points above equal-compute self-refinement. The 141K model does not change exact
episode success. The critic detects only 5.6% of test errors at its
validation-selected threshold (precision 51.1%). Per-task critic accuracy was
60.7% constraint coloring, 46.9% delayed memory, 52.4% grid composition, 53.5%
prefix XOR and 74.9% relational reachability; the 8-step no-feedback arm ranged
from 37.6% to 60.7%. The smaller run's calibrated critic effectively made no
revisions. These results indicate the learned signal sometimes prevents
destructive self-refinement, but do not yet establish robust learned
self-correction. The 100% verifier arm uses a perfect error bit and should be
read only as an oracle-assisted ceiling. Delayed-memory performance is weak,
and the binary node-output contract allows task families to share labels more
easily than an open-ended reasoning workload.

This comparison is preliminary rather than a scaling curve: the 545K model saw
half as many training examples, both widths have one seed, and the task suite
is procedurally generated. On the same seed and dataset as the 4,096-update
545K run, extending to 16,384 updates left the training loss nearly unchanged
(0.0975 to 0.0973), reduced first-pass node accuracy from 59.0% to 50.0%, and
raised critic-guided exact episode success only from 13.1% to 13.4%; that is
0.3 percentage points over its first pass and 1.5 points over equal-compute
self-refinement. The longer run's validation critic gain did not translate to
meaningful held-out success. This is negative evidence against assuming that
more updates alone fix the learned critic. The 545K 4,096-update artifact
SHA-256 is
`ea6184c110d3e9cd8ffd0539b39a0ad68e390ccc7e46c152972f91d794631b4d`; the 141K
artifact SHA-256 is
`55d9863b9ef206b3c5e49b1ef0a349e77ed1a5335d62a132a0ae345c3e1caaf6`. Dataset
hashes are `0d17950215e124dd8dd3ff141837f5e151b9f2ff2d74a526c96f743b1f30cc48`
and `66a6362384983346de85367739751c01e62f8693daa33a93aeb4bd3590b335c1`,
respectively. The longer 16,384-update 545K artifact SHA-256 is
`c258dd190404d62173c71a9757aca341c47d4d6d3066769290e4b5e8b60db3fc`. Reports
and immutable model artifacts are kept outside the repository at
`/home/DrapNard/.cache/cgf-research-data/jev-multitask-noesis-{141k-cuda-v4,560k-cuda-v3,560k-cuda-16k-v1}`.

Reproduce the 545K run with:

```bash
cargo run --release --manifest-path research/jev-lab/Cargo.toml --features cuda \
  --bin jev_multitask_noesis -- --device cuda --gpu-index 0 --max-vram-mib 4096 \
  --train-examples 512 --epochs 64 --batch-size 8 --hidden-width 256 \
  --seed 73131 --output-dir /path/to/private-output
```

A 2.14M candidate (width 512) exceeded the configured monitor cap and stopped
at batch boundaries even with batch size one; the largest sampled peak was
4.80 GB. It produced no checkpoint. The cap remains a soft 25-ms sampler plus
preflight and batch-boundary stop, not driver-enforced isolation. Do not infer
that million-parameter training is categorically impossible: the next work is
reducing recurrent attention/workspace memory or using a smaller sequence
batch, then measuring again below the same cap.

This replaces a task-DAG-centered run agenda but does not remove that benchmark;
task-DAG stays a narrow communication/regression test. The complete task-DAG
observation audit found that both roles receive the full graph, including tool
qualities/costs and dependency information. Its current benchmark therefore
does not create complementary information that requires communication.
Designing a true specialization benchmark and independently pretraining
Praxis/Noesis remain open.

Relevant mechanisms being adapted rather than treated as evidence of general
capability include [TRM's recursive latent refinement and verifier-oriented
training](https://github.com/SamsungSAILMontreal/TinyRecursiveModels),
[HRM's fast/slow recurrent state and adaptive computation](https://github.com/sapientinc/HRM),
and [CLRS's algorithmic reasoning tasks](https://github.com/google-deepmind/clrs).
The current multitask model adopts recurrence and masked relational inputs but
not TRM's full recursive objective or HRM-style learned halting. Those are
candidate comparisons still to implement. All five tasks above remain
generated; imported datasets, independent task-family transfer, few-shot
adaptation, learned alternatives/backtracking, multi-seed reflection, and a
trained Praxis model remain unverified.

## Concurrent episode semantics and relational Engine inputs — 10 December 2026

The initial task-DAG sequence trainer had a training/runtime discrepancy: it
fed Noesis's current output to Praxis within the same decision. Engine execution
is concurrent and both roles consume only messages from the prior cycle. This
was corrected. Each training cycle now computes both role outputs from the
previous persistent role states/messages, then saves the new states/messages
for the next cycle. Variable-length episode batches retain role state across
decisions and detach recurrent state every three steps for truncated BPTT.

`episode_training_forward_matches_loaded_engine_role_steps_for_same_history`
passes with identical checkpoints, structured observations, attention masks,
and state/message history. It checks outputs, values, per-entity latent state,
planner logits, and both role messages at each step. The shared model library
also tests graph-batch deployment against its training forward path. Engine
`infer_experimental_jev_graph_pair` supports up to 512 entity observations with
entity IDs, binary attention/relation masks, and persistent per-entity Noesis
state. The graph API executes one graph per request; multi-graph batching,
durable Engine-managed sessions, production GPU loading/scheduling, hard
activation/workspace accounting, and preemption of an executing Burn kernel
remain unimplemented.

Corrected pilot command (CPU):

```bash
cargo run --release --manifest-path research/jev-lab/Cargo.toml --bin praxis_task_dag -- \
  --train-episodes 512 --epochs 24 --batch-size 32 --seed 73129 \
  --output-dir /home/DrapNard/.cache/cgf-research-data/praxis-noesis-episode-v2-cpu-corrected
```

CPU results: 14,351 parameters (Noesis 6,279; Praxis 8,072), 384 updates,
training loss 1.5817 → 1.1214, 3.2 seconds training, and 99,968 KiB peak RSS.
On 256 shifted same-schema episodes, exact critical-task success was 84.38%
with full communication, 84.38% with Praxis→Noesis only, 84.38% with Noesis→Praxis
only, 84.38% with zero messages, and 84.38% with shuffled messages. Exact oracle
success was 100%. The identical seed/configuration on an RTX 3060 completed in
10.0 seconds of training and reached 86.72% full-pair shifted success; its
sampled process VRAM peak was 222,298,112 bytes (the 4-GiB threshold is a soft
monitor). CUDA's validation/test took about 10.7/11.1 seconds, slower than CPU
for this small experiment. CUDA ablations ranged from 86.72% to 87.50%, showing
no measured communication benefit at this sample size. These are one-seed
results from one generated task family; they do not establish generalization,
reflection, memory competence, or effective cooperation. The reports and
checkpoints remain in the local research cache and are not committed.

## Shared training/runtime model and persistent pair pilot — 10 December 2026

This is the earlier three-round experiment, retained as historical evidence.
Its message timing and independent-decision loss were superseded by the
concurrent episode-level experiment above; do not treat its metrics as the
current training/runtime-equivalent result.

`crates/cogfabric-jev-model/` is now the common implementation for research
training and opt-in Engine inference. The lab re-exports this crate; it no longer
keeps a second copy of the `Arche`, `NoesisModel` or `PraxisModel` definitions.
Burn checkpoints are role-specific and are accompanied by a versioned manifest
with architecture revision, dimensions, training step count, parameter count and
checkpoint digest. The Engine validates and loads these artifacts directly.

The task-DAG model now performs three recurrent rounds per decision. Each round
updates persistent Noesis node states, pools its learned communication into
Praxis, incorporates typed task-priority scores in the Praxis observation, and
returns a learned Praxis message to Noesis. During rollout, both latent states
and both directional messages carry across the episode's decisions. The policy
still has a deterministic legality mask outside the model. The train objective
uses paired role losses and does **not** yet backpropagate through a complete
multi-action episode; independent role pretraining followed by joint fine-tuning
is also not implemented.

Pilot command:

```bash
cargo run --release --manifest-path research/jev-lab/Cargo.toml --bin praxis_task_dag -- \
  --train-episodes 512 --epochs 24 --batch-size 32 --seed 73129 \
  --output-dir /home/DrapNard/.cache/cgf-research-data/praxis-task-dag-shared-v2
```

CPU results: 13,319 parameters (Noesis 5,103; Praxis 8,216), 2,112 optimizer
updates, training loss 1.5634 → 0.3154, peak RSS 104,740 KiB. Held-out validation
critical-task success was 94.53% full pair, 96.09% structured-only, 84.38%
zero-message, and 89.06% with shuffled peer graph input. On the shifted same-
schema test it was 92.97%, 92.19%, 83.59% and 88.28% respectively; exact oracle
success was 100%. Thus this run shows a modest advantage over the structured
ablation and a larger advantage over zero communication, but does not support
the previously reported 98.4% as a stable result. One seed and a same-schema
shift are insufficient for a general cooperation claim.

The identical seed/configuration was also trained with `--features cuda` on the
available RTX 3060, using `--max-vram-mib 4096`. It completed 2,112 updates in
17.6 s of training, with 318,488 KiB peak RSS and a sampled 213,909,504-byte
process VRAM peak. Shifted success was 92.97% full pair, 89.06% structured-only,
56.25% zero-message and 85.94% shuffled input. The sampler is a soft guard, not
a hard device-memory limit; this is one seed and not a scaling comparison.

The exact emitted Praxis/Noesis checkpoints were then loaded by
`cogfabric-jev run` through the Engine's experimental pair API on CPU. It
returned two role outputs, non-zero messages in both directions, cycle 1 state,
and `verified: false`; the state snapshot was written with private file
permissions. This demonstrates artifact reuse and the runtime path, not
task-DAG end-to-end inference: the current Engine API accepts one fixed-width
vector per role, while the Noesis trainer's graph input is batched over nodes.
Graph-batch inference must be represented explicitly before this candidate can
serve full task graphs.

The Engine uses no LLM prediction slots and does not call a provider. Native
resource-pool admission currently reserves CPU slots and estimated host RAM;
GPU loading/scheduling is not wired into the production Engine path. Burn work
already running in `spawn_blocking` is bounded by the current one-cycle contract
but is not preemptible; cancellation waits for it to finish. Recurrent state is
caller-persisted and validated against artifact dimensions, not stored as a
durable Engine session. These are explicit remaining runtime limitations.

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
| HRM | Two recurrent modules update at different time scales; the inspected implementation has fast/slow carries, nested H/L cycles, and ACT-style halt/continue Q heads. The paper reports structured puzzle, maze and ARC results. [Paper](https://arxiv.org/abs/2506.21734), [Apache-2.0 repository](https://github.com/sapientinc/HRM), [ACT model source](https://github.com/sapientinc/HRM/blob/main/models/hrm/hrm_act_v1.py) | Compare hierarchical recurrence, persistent workspace and adaptive stopping for Noesis planning. | PyTorch/CUDA-oriented and substantially larger than the first local budget; published task results do not establish general reasoning. Our global-workspace candidate reuses the mechanism concept, not their code or weights. |
| TRM | A shared recursive model repeatedly updates a latent and candidate answer with deep supervision; the paper reports a 7M-parameter model and ARC benchmark results. [Paper](https://arxiv.org/abs/2510.04871), [MIT repository](https://github.com/SamsungSAILMontreal/TinyRecursiveModels) | Compare parameter sharing and recursive refinement against fixed-depth graph models. | The upstream repository is archived/read-only; its GPU-oriented recipe does not transfer directly to the local budget. No code or weights were copied. |
| Neural Algorithmic Reasoning / CLRS | Models learn algorithmic procedures through structured inputs, outputs and intermediate hints. We inspected the official graph processors (DeepSets, MPNN, PGN and attention variants). [Paper](https://arxiv.org/abs/2205.15659), [Apache-2.0 repository](https://github.com/google-deepmind/clrs), [processors.py](https://github.com/google-deepmind/clrs/blob/master/clrs/_src/processors.py) | Initial official Noesis benchmark for structured reasoning and size generalization. | One DAG shortest-path task is trained and measured; paired hop-count uses the same graph split and is not an independent benchmark. Current evidence does not establish reflection or general reasoning. |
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

## Extended architecture and scaling experiments — 10 December 2026

These are research candidates and measured task results, not evidence that Jev
has broad cognitive competence. All datasets and checkpoints below are local
research artifacts under `/home/DrapNard/.cache/cgf-research-data`; generated
weights and datasets are not committed. Tests verify implementation and
small-set overfit, while held-out metrics evaluate only the stated tasks.

### Recursive and fast/slow inference with learned halting

`research/jev-lab/src/bin/jev_adaptive_core_sweep.rs` compares an 8,621-parameter
recursive `(z, y)` model with an 8,557-parameter fast/slow model. Each has a
learned halt head supervised using exact closure depth, and a reachability head
whose logit threshold is selected on validation. The main comparison used
three seeds, 2,048 generated eight-node DAG training graphs per seed and 4,096
optimizer updates/model at learning rate 0.001. The held-out split has 512
graphs from the same generator family at changed density. Mean exact-graph
accuracy was 48.0% for adaptive recursive inference versus 44.5% at fixed depth,
and 45.8% for adaptive fast/slow versus 43.9% fixed. The all-reachable baseline
scored 16.0%; exact transitive closure scored 100%. Adaptive inference averaged
3.34 model updates instead of 7 for recursive, and 5.55 instead of 12 for
fast/slow (two fast and one slow update per cycle). Learned halt classification
was only 63–74% accurate. It reduced measured computation and gave small
accuracy lifts on this split, but neither result establishes useful general
adaptive reasoning.

Both candidates overfit an eight-graph slice (BCE 0.84→0.03 recursive and
0.85→0.05 fast/slow), with finite nonzero gradients and noncollapsed latent
variance. CPU peak RSS was approximately 12 MiB; training was about 5–7 seconds
per model for a seed. Increasing updates alone was not consistently helpful:
with 512 graphs/seed 41, recursive adaptive exact held-out accuracy fell from
32.4% at 4,096 updates to 26.6% at 16,384; with 2,048 graphs, 4,096→16,384
updates moved recursive from 50.6% to 45.5% and fast/slow from 49.2% to 48.8%.
Changing the learning rate to 0.0005 gave 50.0% recursive but 24.6% fast/slow
on the 2,048-graph setting. More training data helped this experiment compared
with the 512-graph setting; longer training did not reliably help. This is a
small scaling curve, not a basis for a universal capacity claim. Reports store
three split hashes, per-seed checkpoint hashes, resource profiles, and exact
commands in the `jev-adaptive-core-final-*` artifacts.

### Longer CUDA capacity, data-size and learning-rate sweep

The weighted-DAG `shared_core_scale` runner now exposes learning rate as a
validated command-line parameter and records it in the report. It was rebuilt
with the CUDA feature and run on an RTX 3060 12 GiB device, using the existing
soft 4 GiB device-memory monitor. The capacity sweep used 128 official training
graphs, 8 epochs (1,024 updates), seed 41, learning rate 0.001 and the same
validation split. At 9,881, 100,081, 997,921 and 5,004,937 parameters, validation
MAE was 0.2332, 0.2535, 0.2764 and 0.3023; reachability accuracy was 96.09%,
94.53%, 88.09% and 85.74%. Training took 19.0, 14.7, 15.8 and 30.4 seconds.
Peak process VRAM was 119.5, 123.7, 165.7 and 356.5 MB; peak RSS was about
285, 289, 294 and 322 MiB. Scaling parameters did not improve this fixed-update
benchmark; validation selected the smallest model.

At 100K parameters and the same 1,024-update budget, increasing data from 128
graphs × 8 epochs to 512 × 2 and 1,000 × 1 yielded validation MAE 0.2535,
0.2727 and 0.2859. This compares distinct data coverage with matched optimizer
updates, not matched number of passes. At 128 graphs, learning rates 0.0003,
0.001 and 0.003 produced MAE 0.2222, 0.2535 and 0.2542 (reachability 95.70%,
94.53% and 84.96%). The lower learning rate was better on this validation set;
this is not independently replicated across seeds.

The validation-selected 9.9K model was evaluated on a fresh 32-graph Dijkstra
holdout generated with seed 20261211: MAE 0.3371 and 99.41% reachability,
versus the exact solver's MAE 0 and 100%. The holdout was not used for selection.
This is encouraging within-family evidence, but remains far from exact distance
prediction and does not transfer across task families. All these CUDA timings
and memory measurements are single-run process observations, not power draws or
hardware-enforced caps. Reports, checkpoint digests, and split hashes are in
`scale-cuda-param-1k`, `scale-cuda-data512`, `scale-cuda-data1000`,
`scale-cuda-lr0003`, `scale-cuda-lr003`, and
`scale-cuda-selected-fresh20261211` under the local research cache.

### Noesis BFS reachability calibration and pointer alternatives

`clrs_bfs_noesis` now evaluates a linear concatenation parent scorer, learned
query/key scorer, and full bilinear scorer. All use the same masked legal-edge
pointer candidates, separate reachability logits, training graphs, and three
seeds (512 graphs, 6,144 updates/seed). Query/key was selected on validation:
11,553 parameters, about 30.3 seconds training on the measured run, versus
approximately 85–92 seconds for full bilinear and 30.6–31.4 seconds for
query/key. Validation reached 100% reachability accuracy and balanced accuracy
for query/key across seeds; its semantic shortest-parent score varied more than
the reachability score. The official 64-node CLRS test was read only after
validation selection. Query/key seed 47 scored 100% reachability and 100%
semantic shortest-parent validity on every test graph, but only 48.71% exact
official parent labels; multiple valid BFS trees explain some label mismatch.
It reached 0/32 exact official parent graphs and used the full 64 recurrent
steps, so its learned halting is not yet demonstrated.

Reachability threshold was calibrated using validation only. On 64 fresh
64-node graphs (long paths up to 63 hops, sparse random, four disconnected
components, and dense random), the validation cutoff of logit 7.082 yielded
76.83% reachability accuracy and 85.22% balanced accuracy; default logit-zero
threshold yielded 79.61% accuracy but only 52.88% balanced accuracy. The
threshold therefore improves class balance substantially, while plain accuracy
falls slightly. Fresh shortest-parent semantic validity was 97.74% per node and
71.88% per graph; there were 71 invalid predicted parent edges across the
distribution. This exposes topology-shift limits and is not overall BFS
completion. Query/key is a practical validation choice over the slower bilinear
variant; no scorer is yet eligible for integration. Fresh distribution seeds,
hash, split hashes, scorer reports and checkpoint digests are recorded in
`bfs-pointer-sweep/query-key-final-seed47-v2.json` and sibling reports.

### Relational learned memory

`jev_relational_memory` compares a 40,513-parameter dense MLP control with a
14,947-parameter learned query/key/value memory over graph-edge and CSP-conflict
lookups. Entity IDs are randomized so one-hot symbol identity cannot shortcut
the task. On 512 training examples and 400 optimizer updates, both models
overfit a small slice. The MLP training loss fell 0.693→0.039, with 46.1%
validation and 51.6% fresh-test accuracy. The learned-memory model fell
0.695→0.483, with 54.7% validation and 48.8% fresh-test accuracy; it trained
for 54.4 seconds compared with 10.4 seconds for the MLP and peaked at 36,912
KiB process RSS. This does not show a fresh-distribution generalization benefit
from the current memory mechanism. The benchmark asks direct edge membership
and one queried CSP conflict, not transitive graph reasoning or solving a full
CSP. Report and split hashes are in `jev-relational-memory-jevcore-109731.json`.

### Praxis–Noesis learned communication on task DAGs

`praxis_task_dag` trains separately parameterized Noesis and Praxis models on
small task-dependency episodes. An exhaustive dynamic-programming oracle rejects
infeasible episodes; runtime action masks enforce task prerequisites and
resource budgets. The pair has 12,363 trainable parameters (Noesis 3,853;
Praxis 8,510), 512 training episodes, three seeds and 2,112 optimizer updates
per seed. Every generated episode is oracle-solvable; all model parameter
tensors showed finite nonzero gradients. On fresh denser DAGs with 5–6 tasks,
the oracle achieved 100% critical-task success. Across the final three report
files, latent-plus-structured communication achieved 96.9–100% (98.4% pooled
mean) critical-task success, compared with about 80.4% pooled for zero-message
and 91.6% for shuffled peer messages; it also reduced mean utility regret
(pooled about 0.39 versus 2.52 zero-message and 1.31 shuffled). The result is a
strong signal that task-specific latent communication helps in this controlled
environment. Both models are jointly optimized on this one schema; independent
pretraining, expert routing and transfer to unrelated domains remain open.
Training took about 2.5 seconds/seed on CPU. The run reports/checkpoints are
under `praxis-task-dag-finalv2-*`.

A later integration pilot used seed 88721, 64 generated train episodes, one
epoch and 32-example batches (two optimizer updates) on CPU. The 14,351-parameter
pair had finite nonzero gradients in all 24 parameter tensors. On 256 validation
episodes, latent-plus-structured communication and zero-message controls both
reached 20.7% critical-task success; shuffled messages were also 20.7%. On the
256-episode denser shifted set, the modes ranged from 6.6% to 7.4%, with no
consistent gain from communication. This is a deliberately tiny lifecycle
smoke, not a competence result. Both generated artifacts were then loaded via
the authenticated experimental server option and completed one two-role
`/v1/jev/graph-step` cycle from zero-valued schema-shaped observations. The
server returned `unverified`; this proves load and message transport only, not
that the inputs represented a real task or that the messages improved a
decision. CPU artifacts and report are in
`/tmp/cgf-task-dag-communication-2026-12-12` and were not registered as
candidates. Report identity: dataset `eff47bf66d582e1755cf4afe100c67345412fdcc4f89851d56cccc2aa3e5bf89`,
Praxis artifact `ac65c50db89fbc32f06fd2d50b8ca1ab40bbd55f4dd2c244b2aa062dde889eec`,
Noesis artifact `9261a6c38cd9462c10de10463264ab3dd8f1851854c2cdd8697aed1ee5debaa4`.

### Isolated Engine inference boundary

The Engine now exposes a versioned opt-in path to load operator-approved,
role-matched native Jev artifacts and execute one structured inference. It
requires trained format-v1 artifacts, records an artifact digest and input
digest, authorizes only task-scoped `cognitive.infer`, executes one call and one
cycle, performs no provider or tool dispatch, and records the output as
`unverified`. Focused Engine/security tests pass 3/3. This path is not wired to
`Engine::run` or client workflow routing. It has a local one-slot concurrency
gate but does not reserve the configured provider `ResourcePool`; the synchronous
native call's wall time is checked after it returns, so this API is an isolated
prototype rather than the completed runtime inference path. No artifact is
promoted and no current model is approved for production.

### Current validation and runtime blockers

On 10 December 2026, `cargo fmt --all -- --check`,
`cargo check --workspace --all-targets`, and strict workspace Clippy passed.
Focused new research tests passed: BFS 6/6, recursive/fast-slow 4/4, relational
memory 3/3, and task-DAG 2/2. Full `cargo test --workspace --all-targets`
completed with exit 101: 888 passed, 13 failed, 1 ignored. Failures cover
legacy provider-backed cognitive workflow expectations, project-profile and
convergence behavior, and environment-sensitive test fixtures. Two Unix socket
fixture failures passed individually with a short temp directory; recovery
fixture failures remain due hardcoded `/tmp` quota and cross-device assumptions.
These failures are not bypassed by changing security policy or relaxing tests.
The native model work remains experimental and the v1.0 readiness gate remains
open.

## Corrected methodology and shared-core experiments — 10 December 2026

The first shifted Praxis slice was not a valid generalization test: with six
actions, mandatory verification, initial progress at most 0.16 and difficulty
at least 0.62, its progress ceiling was
`0.16 + 5 × 0.17 × (1 − 0.62) = 0.483`, below the 0.55 success threshold.
Both Praxis and the coordination simulator now have exhaustive legal-action
oracles, reject unaffordable actions without mutating state, and check every
shifted held-out episode for oracle feasibility. The revised 512 episode split
has oracle success 100% and utility 0.9375. Shared-core Praxis reaches 63.1%
shifted success, versus 45.9% for its stateless ablation and 100% for the
oracle. In the separate coordination ablation, latent-plus-structured messages
reach 57.03% shifted success, structured-only 19.73%, zero-message 28.71%, and
the oracle 100%. These results show the simulator is solvable and communication
helps this synthetic task; the large oracle gap remains.

The shared foundation in `research/jev-lab/src/jev_model.rs` provides a gated
recurrent state transition, a learned latent-message projection, independent
Praxis/Noesis task heads, a recursive `(z, y)` candidate update with bounded
learned halt probability, and an HRM-inspired fast/slow state pair. Role
checkpoints save and reload independently with identical inference outputs.
Praxis's policy and the BFS Noesis candidate use the shared recurrent core.
The recursive and fast/slow variants have bounded-inference tests only; their
weights and halt heads have not yet been trained. The synthetic communication
ablation uses an isolated paired model and does not establish common-core
cross-role training. The runtime still has no Jev Engine integration.

### Noesis BFS objectives and generalization

`clrs_bfs_noesis` now uses a masked categorical parent-pointer objective (only
actual graph edges are candidates) and binary reachability classification. It
reports official tie-broken parent-label agreement separately from semantic
shortest-parent validity and valid-forest checks. The source node's parent and
unreachable-node parent labels are excluded from supervision. Four arms used
the same 512 CLRS training graphs, 9,506 parameters and 6,144 optimizer updates
per seed, with seeds 13, 29 and 47. The actions were final-only supervision,
intermediate BFS-frontier supervision, a depth curriculum, and REINFORCE using
sampled legal parent choices and an exact shortest-layer verifier reward.

| Objective | Mean train loss | Train time | Peak RSS | Validation exact parent | Valid shortest parent | Reachability |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Final-output CE | 2.092 → 0.348 | 12.31 s | 9,431 KiB | 83.58% | 99.86% | 99.35% |
| BFS-frontier intermediate CE | 2.105 → 0.395 | 24.09 s | 11,129 KiB | 83.58% | 98.72% | 99.61% |
| Depth curriculum | 2.095 → 0.285 | 7.45 s | 9,332 KiB | 82.66% | 99.72% | 99.22% |
| Verifier-reward REINFORCE | 0.515 → 0.0755 | 12.23 s | 9,437 KiB | 82.66% | 100% | 99.87% |

All 10/10 parameter tensors had finite, nonzero first and last gradients. State
and output variance remained nonzero, but every arm reached the 16-step cap;
the learned model did not demonstrate adaptive early stopping. The tiny-graph
overfit test passes. Validation selected intermediate supervision, seed 47.
Only after selection was the official 64-node test evaluated: exact official
parent match 49.21%, shortest-parent validity 100%, valid BFS forests 100%, and
reachability 100%. Multiple shortest-path parents explain why exact official
trace agreement is lower than semantic correctness. This is promising evidence
of BFS generalization across graph size, not evidence of broad reasoning.
Reports and checkpoint hashes are in `/tmp/jev_bfs_sweep_final/`; the selected
checkpoint SHA-256 is
`d87322b4c2bd405a0270419844764e6b0f519fa7f5b17f6a2fc478ad99deec51`.

### Shared-core parameter sweep on CUDA

`shared_core_scale` uses the common Arche over weighted DAG inputs, with final
distance regression and reachability classification. The first capacity run
ignored edge weights and read the official test; it was invalidated and is not
used as model evidence. The corrected run used the first 128 official training
graphs (SHA-256
`6f01d639b1d806823279fa7a7d7fc5d1dc559678972a270cb8e951ef3aee1d45`), the same
32-graph validation split (SHA-256
`3e0a01d56bb529d7a8089547b6e1f8e6d880a89dbab145982a212fc56727db0d`), 256
updates per capacity, seed 41, and a fresh 32-graph exact-Dijkstra holdout
generated with seed `20261210` (SHA-256
`0a688840a7f4b073f7750c6d86496735fe6338adeedc3759ce6fa3555a53cc5e`). The
corrected run did not read `test.jsonl`. It selected capacity by validation and
scored the fresh holdout only for the selected checkpoint.

| Parameters | Train time | Validation MAE | Validation reachability | Peak process VRAM | Peak RSS |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 9,881 | 5.08 s | 0.3305 | 84.18% | 119.5 MB | 257,020 KiB |
| 100,081 | 3.79 s | 0.4148 | 79.49% | 123.7 MB | 263,916 KiB |
| 997,921 | 3.93 s | 0.4593 | 83.01% | 165.7 MB | 269,752 KiB |
| 5,004,937 | 7.60 s | 0.3952 | 75.59% | 356.5 MB | 312,140 KiB |

Validation selected the 9.9K model. On the fresh holdout it scored distance MAE
0.4946 and 91.60% reachability; exact Dijkstra scored MAE 0 and 100%
reachability. Initial→final train losses were 0.721→0.044, 0.684→0.033,
0.696→0.163 and 0.705→0.088. All 10 gradient tensors were finite and nonzero.
Latent variance was 0.2206, 0.0691, 0.0790 and 0.0995 respectively. Larger
models did not improve validation; the 5M model's final gradient norm rose from
1.80 to 5.87, so its training should be examined for instability. The run used
an RTX 3060 12 GiB device with a configured 4 GiB cap. Process peaks were
119.5, 123.7, 165.7 and 356.5 MB respectively, well below that ceiling, but
enforcement is a soft preflight plus 25-ms `nvidia-smi` sampling and
batch-boundary stop; it is not a driver-enforced allocation limit. The largest
model peaked at 312,140 KiB RSS. Exact phase timings, split hashes and checkpoint
hashes are in `/tmp/jev-scale-cuda-weighted-v2/scale-report.json`.

### Learned reflection on actual model trajectories

`jev_trajectory_critic` records recurrent Noesis proposals from an immutable
checkpoint, trains a 3,521-parameter node-error critic using exact verifier
labels, and compares final output, mean output, critic selection and an exact
temporal oracle. It also forks midpoint hidden states into two deterministic
unlearned `±0.15` latent perturbations; this is a branch-generation probe, not a
learned exploration policy. Across three critic seeds, held-out AUROC was
0.766–0.808 and Brier 0.0538–0.0567, but critic selection worsened mean error
from 60.00 to 60.84–61.00 bad nodes, selected no branch on the held-out split,
and every arm achieved 0/32 exact graphs. The exact temporal oracle also
achieved 0/32, so the current producer does not contain a correct candidate to
recover. The critic overfit a four-graph fixture (BCE 0.6804→0.1451, finite
nonzero gradients, nonconstant output); labels were heavily imbalanced.
Reflection is not validated as a useful capability. Three reports and
checkpoints are in `/tmp/jev-trajectory-critic-branch-seed-*`.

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

### Corrected feature and resource-profile rerun

The transition input previously exposed both the precomputed candidate distance
and its signed difference from the target distance. Those two answer-encoding
features are now removed. The model receives eight operands/structural features;
the iteration feature is now supplied consistently during rollout. The signed
margin is retained only outside model input to score the deterministic
`candidate < target_distance` sign baseline. This makes the experiment a local
comparison-classification baseline, not a cognitive model: the sign rule
already solves its per-edge target exactly.

On 9 December 2026, the corrected model was run in debug and release using the
same official dataset manifest, first 1,000 training graphs, all 32 validation
and 32 held-out 64-node test graphs, seed `5354029053163933001`, 12 epochs,
batch size 256, Adam learning rate `0.003`, and Burn Flex CPU. The model has 354
parameters. Results were identical across build profiles at the task-metric
level:

| Metric | Debug | Release |
| --- | ---: | ---: |
| Learned validation transition-label accuracy | 99.21% | 99.21% |
| Validation exact-distance agreement | 29/32 (90.63%) | 29/32 (90.63%) |
| Learned held-out transition-label accuracy | 99.38% | 99.38% |
| Deterministic sign-baseline transition accuracy | 100% | 100% |
| Learned held-out exact-distance agreement | 8/32 (25.00%) | 8/32 (25.00%) |
| Exact solver held-out exact-distance agreement | 32/32 (100%) | 32/32 (100%) |
| Training / evaluation time | 24.75 s / 0.83 s | 0.89 s / 0.012 s |
| End-to-end wall time (excluding compilation) | 25.88 s | 0.94 s |
| Peak process RSS | 45,864 KiB | 36,768 KiB |

The phase RSS sampler samples `/proc/self/statm` every 2 ms and reports the
absolute process RSS peak observed during each phase, including allocations
retained from earlier phases. Input loading peaked at 13,428 KiB (debug) and
7,928 KiB (release); dataset preparation at 31,152 KiB and 25,240 KiB; training
at 46,144 KiB and 36,988 KiB; and evaluation/inference at 38,620 KiB and
29,336 KiB. These phase values are process RSS observations, not isolated
backend allocator totals; brief peaks can be missed, and accelerator memory was
not used or measured. This paired run did not reproduce the earlier multi-GiB
measurement, whose cause remains unresolved; the code and workload changed, so
the two measurements are not a controlled comparison. The learned rollout's
low exact score despite high local accuracy further disqualifies this
classifier as a Noesis foundation.

Reproduce the paired runs by building the lab binary with and without
`--release`, then running the same command with distinct output paths:

```sh
cargo run --manifest-path research/jev-lab/Cargo.toml -- train-clrs \
  --dataset-dir /tmp/jev-clrs30-dag --output /tmp/noesis-debug \
  --graphs 1000 --epochs 12 --batch-size 256 --learning-rate 0.003 \
  --seed 5354029053163933001
cargo run --release --manifest-path research/jev-lab/Cargo.toml -- train-clrs \
  --dataset-dir /tmp/jev-clrs30-dag --output /tmp/noesis-release \
  --graphs 1000 --epochs 12 --batch-size 256 --learning-rate 0.003 \
  --seed 5354029053163933001
```

## Recurrent, stateless and hierarchical Noesis comparisons

Three learned approaches now run separately from the deployed Engine. The
recurrent message-passing model and the fixed-depth stateless GNN used the same
official CLRS split, 512 train graphs, 12 epochs, seed 41, and 12,288 optimizer
updates across shortest-path and paired derived hop-count targets. The stateless
model used 5,497 parameters versus 5,409 for the recurrent model (1.6% larger).
They did not have equal FLOPs: the stateless model used three fixed unshared
message-passing layers, while the recurrent model trained through 16 updates and
used adaptive-stability inference capped at 64 steps.

| Candidate | Parameters | Training | Held-out shortest path | Held-out paired hop count | Exact algorithm |
| --- | ---: | ---: | --- | --- | --- |
| Recurrent graph state (`recurrent_noesis.rs`) | 5,409 | 21.9 s | 0/32 exact graphs; <0.6% exact nodes; reached 64-step cap | 0/32 exact graphs; <0.6% exact nodes; reached cap | 32/32 graphs and 100% nodes on both tasks |
| Stateless fixed-depth GNN (`stateless_gnn_control.rs`) | 5,497 | 5.49 s | 0/32 exact graphs, 0/879 exact nodes, MAE 0.2647 | 0/32 graphs, 8/879 nodes exact (0.91%), MAE 0.3848 | 32/32 graphs and 100% nodes on both tasks |
| Fast/slow global workspace (`jev_hierarchical_noesis.rs`) | 1,202 | 11.98 s | 64-node MAE 0.2416 fixed / 0.2403 adaptive; 13.99% / 14.11% within 0.05 | Not evaluated | Bellman–Ford 32/32 graphs |

All three are experimental. The graph-state recurrent model did not outperform
the fixed-depth control on the current split, and neither learned model solved
the held-out shortest-path task. The hierarchical model's adaptive inference
reduced mean cycles from 8 to 3.94, but absolute output quality remained low.
The paired unweighted-hop task is derived from the DAG graph inputs and is not
an independent official CLRS BFS evaluation. Recurrent training used 21.9 s and
11.7 MiB high-water RSS; phase-boundary RSS samples were 4.1→6.4 MiB during
preparation, 6.8→10.7 MiB in training, and 10.7→11.7 MiB in held-out
evaluation. The stateless run used 10.5 MiB high-water RSS; its held-out
evaluation took about 40 ms (about 20 ms per task in model forward time). The
latest rerun took 5.49 s to train; an earlier same-seed run took 3.63 s under
different host contention, with identical task metrics. The hierarchical run used 1,000 train graphs,
12 epochs, 11.98 s training, 0.014 s evaluation, and boundary RSS snapshots of
4.0→8.4 MiB after preparation, 8.7 MiB after training, and 11.7 MiB after
inference. Snapshots/high-water values are process-level; they do not isolate
Burn/CubeCL backend allocator usage.

## Learned reflection/critic experiment

`research/jev-lab/src/bin/jev_reflection_critic.rs` trains a 3,523-parameter
graph critic with error, reachability and corrected-distance heads. It sees
only graph structure and a proposed state; CLRS answer distances supply labels
for training and final scoring. Training corruption types were clean, distance
offset, and reachability flip; node-swap corruption was reserved for test. A
fixed 0.5 critic threshold and a no-reflection control using the same critic
forward pass were used. Exact Bellman–Ford was recomputed from graph edges and
matched all official labels. This remains a controlled synthetic corruption
experiment, not correction of a learned Noesis trajectory.

Two seeds show that reflection is not reliable yet:

| Corruption / metric | Seed `5354029053163933001` | Seed `13` |
| --- | ---: | ---: |
| Clean false-positive / changed-node rate | 0.44%; graph exact 75% | 2.29%; graph exact fell 100%→97.71% |
| Offset detector AUROC / precision / recall | 0.897 / 0.857 / 0.762 | 0.945 / 0.563 / 0.783 |
| Offset node exact, no-reflection→reflection | 96.92%→98.14%; repaired 52.4% | 96.68%→96.48%; repaired 56.5% |
| Reachability-flip AUROC / P / R | 1.0 / 0.64 / 1.0 | 0.947 / 0.333 / 0.750 |
| Reachability-flip node exact, no-reflection→reflection | 98.44%→98.63%; repaired 68.8% | 98.44%→96.83%; repaired 46.9% |
| Held-out swap AUROC / P / R | 0.728 / 0.20 / 0.033 | 0.850 / 0.128 / 0.100 |
| Held-out swap node exact, no-reflection→reflection | 97.27%→96.88%; repaired 6.7% | 97.56%→95.56%; repaired 16.7% |

Both runs used 256 official training graphs for six epochs and required about
0.95–1.79 seconds to train, with roughly 17.7 MiB peak process RSS. On the
first and second seeds, checkpoint SHA-256 values were
`6a0ba8d1e94b510f664feb96ac41712892062ecbc70b8d4171e2f0d54282e81d` and
`3372d0b3e190841fc2f15c1b72fe681e86793403f9c388c054fe62842eaa64e6`;
the dataset manifest and split hashes are embedded in each JSON report. On the
known offset/flip corruption family, one seed showed modest correction lift.
The held-out swap type and clean controls reveal false positives and regressions;
the second seed worsened all reported correction categories. This candidate
must not be integrated or described as a reliable learned reflector. The result
does show that a trainable critic can detect some seeded synthetic corruption,
while also quantifying the cost of miscorrection.

## Praxis policy control

`research/jev-lab/src/bin/praxis_policy.rs` trains a 485-parameter recurrent
policy and an equally sized stateless latent-reset control from identical
initialization, examples, minibatch order and update counts. The 2,048 training
episodes are synthetic graph/sequence orchestration tasks; held-out sets include
clean, corrupted and shifted episodes. The recurrent policy improved action
accuracy over the stateless control on clean, corruption and shift splits, but
both models had zero task success on the harder shifted family. This establishes
an implementation and a small imitation benchmark, not useful general Praxis
decision-making or communication with Noesis. No model is integrated.

The recorded run used seed `5787760318567624753`, 2,048 training episodes, 50
epochs and batch size 64. Its dataset hash was
`a22b734a4c682665a28ac114cf582a6e11bc1ab9647b498d38b1e252a232ec80`; the
recurrent checkpoint hash was
`552c80cdcc0911f8450ce17f2f72317d679112b4dda6c6b8748d1b64100543e4`. The
recurrent/stateless policies each have 485 parameters (970 total trained across
both models). Clean action accuracy was 92.81%/89.55%, clean success
18.36%/17.38%, and utility 0.1016/0.0920; the teacher reached 18.75% success
and 0.1055 utility. On paired clean episodes, the recurrent policy beat the
teacher in 71 cases, tied in 382, and lost in 59. Corrupted action accuracy was
93.00%/88.74%, with success 11.33%/9.18%/5.86% and utility
0.0342/0.0122/−0.0206 for recurrent/stateless/teacher. Shifted action
accuracy was 81.87%/71.97%, but all three policies had 0/512 success and
approximately −0.097 utility. Training both models took about 2.02 s, and
process peak RSS was 8,424 KiB. These values measure teacher imitation in a
small simulator, not independent problem-solving.

## Learned Noesis–Praxis communication ablation

`research/jev-lab/src/bin/jev_coordination.rs` gives Noesis and Praxis separate
recurrent state and action heads. Noesis sends an 8D learned latent, confidence,
and a 5-way structured proposal; Praxis consumes the message to choose Plan,
Execute, Explore, Verify or Stop. Three separately trained pairs compare the
full message, structured-only message and zero-message control, all using the
same episodes, initialization policy, updates and rollout RNG. Each pair has
262 Noesis plus 485 Praxis parameters. A Noesis auxiliary head is trained on
hidden simulator state, so this is teacher/simulator supervision rather than
independent problem solving.

Run with seed `5351778699350855506`, 2,048 training episodes (499 corrupted),
1,600 updates per variant, and 512 each of clean, corrupted and shifted held-out
episodes. The dataset SHA-256 is
`2df386fdeb8de99d2e0937bfcae4a8407b62eaf781ded925ad13b22791f286ec`. Training
the three pairs took about 5.4–5.9 s, evaluation 0.45–0.52 s, and process peak
RSS about 9.8–9.97 MiB. No provider calls occurred.

| Held-out split | Full latent + structured | Structured-only | Zero-message |
| --- | --- | --- | --- |
| Clean success / utility / action accuracy | 20.51% / 0.1240 / 93.00% | 19.53% / 0.1141 / 93.26% | 20.31% / 0.1219 / 93.33% |
| Corrupted success / utility / action accuracy | 15.82% / 0.0778 / 92.51% | 15.23% / 0.0717 / 92.77% | 14.84% / 0.0679 / 91.76% |
| Shifted success / utility / action accuracy | 0% / −0.0972 / 82.45% | 0% / −0.0973 / 82.10% | 0% / −0.0974 / 78.55% |

Paired clean utility for the full message beat structured-only 45 times, tied
454 and lost 13; on corrupted episodes it won 65, tied 438 and lost 9. The full
message showed a small utility advantage on corrupted simulator episodes and
no success on the high-difficulty shifted family. This supports a narrow
learned-communication experiment, not robust cognitive cooperation or
production Praxis/Noesis capability. Permissions remain outside both models.

## EMA-target latent prediction (JEPA-inspired)

`research/jev-lab/src/bin/jev_latent_world_model.rs` trains a graph encoder and
action-conditioned predictor to forecast the EMA target encoder's latent after
revealing one hidden edge. It has no reconstruction decoder and does not use
CLRS distance labels. The target encoder has 880 parameters and is updated with
0.99 EMA decay; the action and matched zero-action models each have 1,200
trainable parameters. Both variants use the same initialization, transitions,
target latents, optimizer configuration and update count. The transitions come
from the same CLRS DAG family, so this is not an independent world-model task.

Two release seeds used 128 training graphs ×4 transitions, 8 epochs, 128
validation transitions and 128 held-out 64-node transitions. The dataset
manifest SHA-256 is
`35d67bd505c11cab6acd4d789c505845cc5589c170c56834f80c036cebbeae82`; train,
validation and test split hashes are recorded in the source report and match
the DAG experiment above.

| Seed | Validation MSE action / no-action | 64-node held-out MSE action / no-action | Train time | Process HWM |
| --- | --- | --- | ---: | ---: |
| A | 2.61e-5 / 1.99e-5 | 0.002108 / 0.001803 | 603 ms | 14,628 KiB |
| B | 2.09e-5 / 1.61e-5 | 0.003991 / 0.003329 | 633 ms | 14,732 KiB |

The no-action control predicted target latents better on both splits for both
seeds. Target and predicted dimension spread remained nonzero, so the loss was
not explained by complete latent collapse. The action-conditioned objective
did not demonstrate useful action prediction; this is negative evidence for
this representation/objective pairing, not evidence against all JEPA-style
approaches. The implementation and focused tests do not establish persistent
memory, planning, causal world understanding, or cross-family transfer.

## Independent official CLRS BFS task

`research/jev-lab/tools/export_clrs_bfs.py` imports the official 1,000-train,
32-validation and 32-test CLRS-30 BFS examples. It verifies the pinned archive
SHA-256, bounds the input and outputs, validates one-hot source markers,
undirected binary adjacency, predecessor ranges and final reachability targets,
and records raw and exported split hashes. The archive SHA-256 is
`7743b2f14459c34eb25f1eb6a70047924634bfd00f2ddf5872456b75f73c93b3`; manifest
SHA-256 is
`bf3194bd57c8f4a35d46e80371546b4e6f179e21fca95e1bc892976c6a6c3efc`.
Train/validation/test exported split hashes are
`59c4b1130c9fd3f45d6ae1f568ee7ce8812613039ea0c7680bff6239012eb6da`,
`d0a76e77a094adab8290026ef00e24f67a4f529cfa44c790e82b94f7940ca568`, and
`6ed10d367ddb7d25dc312adaf12c26227d4426349191ecd427f9ad01a62b103a`.
The upstream data license must be reviewed separately before redistribution;
the dataset itself is not checked in.

`research/jev-lab/src/bin/clrs_bfs_noesis.rs` is a 5,378-parameter recurrent
message-passing candidate with separate predecessor and reachability heads. It
receives only the source marker and adjacency matrix; targets are used for
training and held-out scoring. The predeclared release run used seed 13, 512
graphs per epoch and 12 epochs, taking 15.8 s with 16,212 KiB process peak RSS.
The immutable checkpoint SHA-256 is
`34b6353a472f40066d2361d2872a770efa0f98787f3dcafdc9d574897acdb466`.

| Held-out split | Learned predecessor accuracy | Learned reachability accuracy | Learned exact graphs | Queue BFS valid forests | Queue BFS reachability | Queue BFS official-parent label agreement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 16-node validation | 42.8% | 2.5% | 0/32 | 32/32 | 100% | 94.0% |
| 64-node untouched test | 20.1% | 0% | 0/32 | 32/32 | 100% | 98.8% |

The queue solver's official-parent exact graph agreement was 40.6%/62.5% on
validation/test because the official output and this queue traversal may choose
different valid parents under ties. It independently passed the semantic
shortest-path-forest validator on every graph. Thus parent-label agreement is
reported separately from solver validity. The learned model's failure on both
validation reachability and 64-node generalization is a negative result; no
test-driven tuning occurred. This is the first independent algorithm-family
benchmark beyond DAG shortest paths, but it does not demonstrate generalized
reasoning or valid learned BFS planning.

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

1. **Partial:** official CLRS-30 imports, split hashes, CPU training, resource
   snapshots and exact-solver comparisons exist for DAG shortest paths and
   BFS. The BFS candidate failed; add further algorithm families and stronger
   matched controls without tuning on held-out test splits.
2. **Partial:** the corrected transition classifier and two recurrent graph
   architectures have exact-solver comparisons. A parameter/update-count
   matched stateless GNN control is also measured; the recurrence candidate did
   not solve the current held-out task. Add repeated seeds and topology/weight
   distribution shifts before claiming architecture differences.
3. **Experimental:** a learned critic was trained on clean and synthetic
   corruptions and tested on a held-out corruption type with fixed-threshold
   calibration metrics and a no-reflection control. Two seeds expose unstable
   correction and clean-state regressions. Expand to model-generated reasoning
   traces and more independent corruption regimes; do not integrate yet.
4. **Experimental:** a recurrent Praxis policy beats its matched stateless
   control on imitation action accuracy in synthetic graph/sequence episodes,
   but both have zero success on the harder shifted family. Use realistic
   multi-task problem contexts and validated utility before claiming decisions.
5. **Experimental:** a paired Praxis–Noesis simulator model exchanges a learned
   latent plus structured fields, compared against structured-only and
   zero-message controls. The pair is jointly trained, not independently
   pretrained; shifted-task success is zero. Independent training, specialized
   experts and cross-family communication generalization remain unimplemented.
6. **Not implemented:** versioned typed latent memory, retention/retrieval
   objectives, and an auditable immutable candidate lifecycle for these research
   candidates.
7. Integrate only models that pass independent benchmarks into the Engine, then
   remove legacy cognitive LLM routes. Until then, provider-free tasks remain
   limited to currently available deterministic solvers and tools.

## Typed Noesis candidate selection and multitask Praxis — 11 December 2026

### Observation and recurrent-state correction

The candidate proposal observation is now bound by the v2 typed schema
`jev.noesis.entity/v2`: its proposal field is index 24 and the grid column is
index 17. The collision regression test preserves both. The artifact manifest
stores the observation schema ID; legacy v1 manifest loading remains covered.

Noesis episode training uses a `CandidateSnapshot` for historical proposals,
so proposal, critic score and diagnostic travel together. The same keep/restore
decision controls the recurrent state. Both active and saved-best state tensors
are detached at TBPTT boundaries. The value head uses a Brier loss over sigmoid
probabilities against binary episode-outcome targets, consistent with the
inference probability interpretation. Solver, Critic, Explorer and Reflector
do not yet have independently optimized parameter groups or typed action
interfaces.

### Fixed-pool selector result

Command (release/CUDA, seed 73133):

```sh
cargo run --release --manifest-path research/jev-lab/Cargo.toml \
  --features cuda --bin jev_multitask_noesis -- \
  --train-examples 512 --epochs 8 --batch-size 8 --tbptt-window 4 \
  --hidden-width 128 --learning-rate 0.001 --training-mode scheduled-diagnosis \
  --seed 73133 --device cuda --max-vram-mib 4096 \
  --output-dir /tmp/cgf-noesis-v2-reflection-20261211-128
```

The model has 141,587 parameters and trained for 512 updates in 22.724 seconds.
On 320 size-shifted held-out examples, eight autoregressively generated
candidates gave 34.375% pass@8. A later fixed-pool-only evaluation corrected a
state-input mismatch in the initial selector scorer: it now evaluates each
candidate from the same pre-proposal recurrent state used by training and
closed-loop inference. On this identical pool, confidence selection solved
15.000%, random selection 15.313%, candidate-conditioned critic selection
19.063%, and exact oracle selection 34.375%; the critic selected a
minimum-error candidate in 33.438% of pools. Closed-loop exact-episode results
were 16.563% for same-checkpoint no-feedback, 17.500% learned critic, 17.500%
random revision, and 17.813% adaptive learned stopping. This is not a robust
reflection improvement: the candidate ceiling is low, learned ranking has a
modest absolute advantage over confidence/random, and the result is one seed.
Corrected fixed-pool scoring used 2,560 candidate-generation and 2,560
candidate-evaluation forward passes and took 0.791 s on the CPU backend.

A separately trained no-feedback model used the same weight initialization
seed, dataset size, hidden width, update count, data split and compute settings.
Its raw no-feedback exact-episode success was 25.00%, versus 16.56% for the
scheduled-diagnosis model without feedback and 17.50% with learned-critic
revision. Corrected fixed-pool scoring reports 38.125% pass@8. Confidence
selection solved 25.625%, random selection 19.063%, the untrained critic head
selected 25.000%, and the exact oracle selected 38.125%. The no-feedback critic
number is only a random-head selector control, not a learned-critic score. This matched training condition
confirms that the current reflection objective underperforms the independent
no-feedback Solver on this benchmark.

Reproduce the corrected selector metrics by running the same command with
`--fixed-pool-checkpoint` set to either saved v2 manifest and a new output
directory. This loads the checkpoint and generates the fixed eight-candidate
pools without retraining; test examples are regenerated from the original
held-out split seed:

```sh
cargo run --release --manifest-path research/jev-lab/Cargo.toml --bin jev_multitask_noesis -- \
  --train-examples 512 --epochs 1 --batch-size 8 --tbptt-window 4 \
  --hidden-width 128 --learning-rate 0.001 --seed 73133 --device flex \
  --fixed-pool-checkpoint /tmp/cgf-noesis-v2-reflection-20261211-128/noesis.manifest.json \
  --output-dir /tmp/cgf-fixed-pool-scheduled-20261211
```

Sampled process VRAM peak was 2,581,594,112 bytes (2.40 GiB), peak RSS was
1,591,624 KiB. VRAM instrumentation is a 25-ms sampler plus batch-boundary
stop, not a hard allocation cap. Full report, schema-bound artifact and
checkpoint are in `/tmp/cgf-noesis-v2-reflection-20261211-128`, outside Git.

### Praxis multitask curriculum

`research/jev-lab/src/bin/praxis_multitask.rs` adds a separately parameterized
recurrent Praxis model with a 20-field observation and eight typed action
classes: decompose, select expert, use tool, allocate resources, explore,
verify, execute and stop. One policy is trained over six simulator families
(logic, mathematics, planning, tool selection, memory and resource allocation)
and exports the shared role-tagged model artifact. An Engine smoke test loads
the trained Praxis and Noesis artifacts and executes one structured graph
cycle; the output stays explicitly unverified.

Reproduce the smoke check with actual trainer outputs (weights are not checked
into Git):

```sh
CGF_PRAXIS_MANIFEST=/tmp/cgf-praxis-multitask-20261211/praxis.manifest.json \
CGF_NOESIS_MANIFEST=/tmp/cgf-noesis-v2-reflection-20261211-128/noesis.manifest.json \
cargo test --test jev_trained_checkpoint_smoke -- --ignored
```

Four independently seeded runs each used 512 episodes, 20 epochs and 320
optimizer updates at 75,801 parameters. Held-out action accuracy was 96.74% to
98.11%; closed-loop success was 90.10% to 95.31%; the hand-authored teacher
achieved 100% in each split. The model learned to
imitate this generated teacher but did not exceed it. The environment and
teacher are generated from hand-authored rules, so the results show simulator
imitation only and do not meet the independent-source dataset requirement.
The fourth run additionally measured 69.49% action accuracy and 79.95% success
on validation, versus 96.74% and 92.19% on its held-out test. The gap indicates
that the generated validation and test distributions are not yet a reliable
checkpoint-selection scheme. No checkpoint was selected using test outcomes.
That run used the Flex backend and peaked at 13,292 KiB RSS; prior three reports
do not include an RSS measurement.
Praxis reports and artifacts are under `/tmp/cgf-praxis-multitask-20261211*`,
not in the repository.

Candidate future data sources include Google's [CLRS code and algorithmic
traces](https://github.com/google-deepmind/clrs) and public [planning benchmark
suites](https://github.com/AI-Planning/planning-domains); neither was ingested
in these runs. Verify individual dataset licenses and source provenance before
using them.

### Next experimental gates

1. Split Solver, Critic, Explorer and Reflector optimization and artifacts;
   freeze Solver before critic training, then measure gradient interference
   during controlled joint fine-tuning.
2. Introduce structured candidates that can express revision or an alternative
   instead of sampling only binary entity labels.
3. Keep fixed-pool selectors and add independently trained no-feedback models
   on the same candidate-generation checkpoints and budgets across multiple
   seeds. Report candidate ceiling, critic ranking and closed-loop correction
   separately.
4. Add a provenance-preserving external data adapter, verify dataset terms,
   and reserve untouched task/domain families for transfer evaluation.
5. Replace deterministic width padding/truncation with a learned, versioned
   communication protocol; pretrain Praxis and Noesis independently before
   joint communication optimization.

## RNG, duplicate and target audit with corrected streams — 11 December 2026

The earlier `praxis_multitask.rs` and `jev_multitask_noesis.rs` procedural
generators initialized Xorshift streams from `seed + example_index`. Adjacent
Xorshift states are structurally related, and the old Praxis train/validation
sets also showed a degenerate complexity distribution. Both generators now
use ChaCha8 with SplitMix64-derived, domain-separated seeds for examples,
splits, evaluation sampling and training shuffles. Noesis generation performs
deterministic rejection sampling to prevent exact serialized-example overlap
within and across train, validation and test; Praxis tests assert both
within-split uniqueness and cross-split disjointness. These are procedural
datasets, not independently sourced data.

Two corrected Noesis seed-matched runs used 512 training examples, 8 epochs,
512 optimizer updates, batch 8, width 128 (141,587 parameters), and 320
validation and test examples per condition on the Flex CPU backend. The
held-out set uses larger graphs/memories and a composed grid transform:

| Seed | Condition | Validation exact | Test exact | Test candidate pass@8 | Critic selected | Random selector | Oracle ceiling |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 73,133 | No-feedback | 10.00% | 11.25% | 20.31% | 10.00% | 10.31% | 20.31% |
| 73,133 | Scheduled diagnosis / reflection | 12.19% | 10.94% | 20.63% | 8.75% | 10.94% | 20.63% |
| 73,134 | No-feedback | 31.56% | 26.56% | 39.38% | 16.25% | 17.19% | 39.38% |
| 73,134 | Scheduled diagnosis / reflection | 13.13% | 12.19% | 22.50% | 11.88% | 10.00% | 22.50% |

Reflection training reduced test exact success by 0.31 and 14.37 percentage
points against its matched no-feedback controls. The critic selected less
successfully than random in both seed-73,133 and seed-73,134 reflection pools;
it also fell below the oracle ceiling. Each checkpoint generated its own
candidate pool, so pool success is not a paired candidate-ranking comparison.
These results reject this reflection objective on this benchmark, not all
reflection approaches. Earlier fixed-pool values in this document that used
the adjacent-seed Xorshift generator are superseded by these corrected runs.
This remains a two-seed experiment on five generated binary-output tasks,
not evidence of independent task-family transfer or a general reflection
capability.

The generators' targets contain no explicit answer field in the Noesis input.
Relational labels are directed reachability from the visible source over the
visible adjacency mask; coloring labels are chain parity; prefix labels are
cumulative XOR of visible bits; delayed-memory labels are key/value retrieval
with the query withheld until its query step; grid labels apply a transform
specified by the visible input, coordinates and transform flags. These tasks
therefore expose their rule and inputs, and some have direct algorithmic
shortcuts, but the observations do not directly carry target values.

Praxis target actions are fully determined by observed simulator state and a
hand-authored teacher: thresholds include complexity >0.55, budget <0.58,
uncertainty >0.62 or >0.66, and progress >=0.4, alongside state flags and
family. This is intentionally behavior cloning, not target leakage from a
hidden outcome, but it makes action labels recoverable by implementing the
teacher's rules. The high scores below establish simulator imitation only,
not learned orchestration or general decision-making. All episodes were
solvable by the teacher (100%); three corrected seeds show held-out success
from 89.84% to 98.18%, while exact serialized examples are unique and disjoint
across the splits.

| Praxis seed | Validation action accuracy | Validation success | Held-out action accuracy | Held-out success | Teacher success |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 20,261,211 | 97.50% | 97.40% | 97.29% | 98.18% | 100% |
| 73,134 | 96.72% | 98.44% | 96.70% | 98.18% | 100% |
| 73,135 | 96.74% | 93.23% | 97.05% | 89.84% | 100% |

Each run trained on 512 episodes for 20 epochs (320 updates) at 75,801
parameters. The held-out split changes the family schedule and allows a lower
initial budget than training; the runs do not establish unseen-family
generalization. The earlier Praxis runs based on adjacent-seed Xorshift should
not be used as evidence for these corrected results.

The broader audit found additional procedural/research generators that still
use single sequential Xorshift streams (`jev_adaptive_core_sweep`,
`jev_coordination`, `praxis_policy`, `jev_latent_world_model`, and
`jev_reflection_critic`). These do not all use per-example adjacent-seed
initialization, but remain candidates for RNG and duplicate/distribution
audits. `jev_relational_memory` uses SplitMix-style generation and checks
domain balance and labels; its data also remains synthetic. CLRS BFS uses an
imported dataset with deterministic Xorshift sampling, rather than inventing
its labels.

## Frozen Solver/Critic pilot and architecture references — 11 December 2026

`research/jev-lab/src/bin/jev_modular_noesis.rs` is an isolated typed-candidate
experiment. A 4,443-parameter recurrent Solver is trained first, saved, loaded
back, and frozen. A separate 4,489-parameter Critic is then trained on
Solver-generated typed color assignments and graph observations. Confidence,
random, Critic, and exact-oracle selectors evaluate the same candidate pools.
The longer run used 64 generated training graphs, 32 held-out graphs, 30 Solver
epochs, 3 Critic epochs, six candidates per graph, seed
5351778622242041905, and learning rate 0.002. The JSON report is
`/tmp/jev-modular-noesis-final.json`; its SHA-256 is
`2ec300fb5fb0f2acf68bb25105358e5108a31d37e2702355febaa80cb46f64e6`.
Temporary weights and reports are intentionally not committed.

On this small fixed-size graph-coloring test, Solver pass@6 and the oracle
ceiling were 56.25%; confidence selection solved 21.88%, random selection
9.38%, and the learned Critic 25.00%. Pairwise ranking accuracy was 60.54%.
The Critic therefore improved selection by only 3.12 percentage points over
confidence and left a 31.25-point gap to the oracle. The earlier 4-epoch pilot
reported 90.72% pairwise ranking but had weaker Solver fit; that value is
exploratory and should not be treated as the main result. A larger 256-graph,
18/8-epoch run was stopped after more than four CPU minutes because the
per-candidate autodiff loop was too slow; it produced no evaluation result.
This establishes a first separately trainable candidate-conditioned Critic
slice, not effective reflection, broad generalization, or production-ready
Noesis. The experiment has no learned Explorer, Planner, or Reflector and is
not loadable through the Engine's standard role artifact path.

The implementation review inspected the [HRM recurrent high/low modules and
adaptive computation code](https://github.com/sapientinc/HRM/blob/main/models/hrm/hrm_act_v1.py),
the [official TRM recursive update implementation](https://github.com/SamsungSAILMontreal/TinyRecursiveModels/blob/main/models/recursive_reasoning/trm.py),
and [DeepMind's mctx search implementation](https://github.com/google-deepmind/mctx).
HRM's multi-timescale latent carries and TRM's repeated latent/answer updates
informed the bounded recurrent work and graph-message exchange. This slice does
not reproduce HRM's learned halting, TRM's full recursive training recipe, or
mctx's Gumbel sequential-halving search; those mechanisms remain experimental
work. The TRM repository identifies its implementation as MIT-licensed. No
third-party source code or model weights were copied into this experiment.

### Trained-checkpoint Engine execution — 11 December 2026

The ignored manual test `tests/jev_trained_checkpoint_smoke.rs` now executes a
six-node path-coloring task for eight Engine cycles while carrying persistent
Praxis/Noesis state. With Praxis seed 20261211 and Noesis no-feedback seed
73134, an external deterministic edge checker accepted the assignment
`[0,1,0,1,0,1]`. The Engine still returned `unverified`; it does not claim that
its own verifier proved the result. Repeating the same task with Noesis seed
73133 produced `[0,1,1,1,1,1]` and failed the edge constraints. This is one
successful and one failed six-node task from two checkpoints in one procedural
family. It demonstrates checkpoint loading, persistent multi-cycle execution,
and a narrow learned capability, not broad task generalization or Praxis
effectiveness. Run with
`CGF_PRAXIS_MANIFEST` and `CGF_NOESIS_MANIFEST` pointing to the trained
manifests, then `cargo test --test jev_trained_checkpoint_smoke -- --ignored`.

## Praxis outcome-trained orchestration environment — 11 December 2026

`research/jev-lab/src/bin/praxis_orchestration.rs` adds a standalone
Arche-based Praxis experiment. The procedural environment executes two typed
subtasks, with optional dependency edges, visible expert requirements, compute
allocations, optional bounded tools, uncertain execution outcomes, one-time
evidence checks, verified-failure recovery and an explicit action to select an
independent subtask. Compute, tool calls, retries, total credits and episode
horizon are bounded. Recovery requires a failed verification; verification
cannot be repeated to drain credits, and completed failed subtasks cannot be
reselected in a free loop. A regression also covers reallocation after a
previous allocation is consumed.

The 21,849-parameter shared `PraxisModel` trains on-policy with per-episode
return-to-go policy/value losses over its own sampled trajectories; it receives
no teacher action labels. Heuristic, masked-random and exhaustively enumerated
static expert/tool/retry plans are reported. The oracle computes expected
environment return with a conservative worst-case budget check, but is optimal
only within that static plan family and is not an optimal adaptive policy. The
heuristic sees task kinds directly, so it is a task-aware reference rather than
a learned baseline.

The initial release-mode pilot used 64 training episodes for 4 epochs (256
optimizer updates), learning rate 0.001 and seed 73191. Across 64 fresh
procedural evaluation episodes it achieved 1.56% success and mean return
-0.029; the task-aware heuristic achieved 60.94% and 0.930; masked random
achieved 0% and 0.129. The restricted static-plan oracle's expected return was
1.226. Peak process RSS was 9,768 KiB and training took 526 ms. Its full
training episode stream hash is
`cfa186bb5460e9cdeff63f931ec34f814bf8773a54114384e25d2e91f7f96219`.

A scale/tuning comparison then used 256 training episodes, 8 epochs (2,048
updates), 256 held-out procedural evaluation seeds per run and three model/data
seeds (73191, 73192, 73193). With learning rate 0.001, sampled success was
0.00%, 0.00%, 0.39%; greedy success was 0% for all three seeds. At learning
rate 0.0001, sampled success was 6.64%, 10.16%, 4.30%, while greedy success
was 8.98%, 9.38%, 9.77%. These low-rate policies beat masked random on success
in these seeds, but sampled mean returns were -0.018, 0.055, -0.027 and greedy
returns were -0.009, -0.008, 0.010. The task-aware heuristic achieved
63.67%, 63.28%, 66.41% success and mean returns 1.025, 1.021, 1.065. Random
success was 0.78%, 0%, 0%; the static-plan oracle's expected returns were
1.224, 1.227, 1.186. RSS was roughly 9.6 MiB and low-rate 2,048-update runs
took 4.3–5.4 seconds each. Increasing the run to 8,192 updates at seed 73191
and learning rate 0.0001 regressed to 0.39% sampled success, 0% greedy success,
and respective returns -0.136 and -0.083 after 29.35 seconds. Thus the current
policy-gradient experiment shows a small success-rate signal above random at
the lower learning rate, but remains far below the task-aware heuristic and
restricted static-plan oracle. It does not demonstrate useful Praxis
effectiveness or justify promotion.

Focused verification passed: ten binary tests, strict binary Clippy and a
release train/evaluate run. The report marks the experiment
`experimental_not_engine_integrated`; no checkpoint was emitted in the reported
run. Evaluation uses held-out seeds only, not a held-out distribution, and the
environment remains a small synthetic benchmark. It is an executable Praxis
training slice, not evidence of general orchestration, cross-family transfer or
production integration.

Two follow-up outcome-only variants were tested on the same 2,048-update seed
73191 run. Version 3 standardized advantages within each episode and added
masked categorical entropy regularization (coefficient 0.01): at learning rate
0.0001, sampled success was 0.39%, greedy success 0%, and mean return 0.118 / a
greedy 0.150. The greedy policy stopped immediately, averaging 2.73 steps. A
version 4 reward variant imposed an explicit penalty for unfinished tasks; with
the same training settings it still achieved 0% success and mean return -0.331
(3.21 steps). Raising entropy regularization to 0.1 did not improve success.
The heuristic held at 63.67%, and the finite plan baseline expected 1.137
under the adjusted reward. The optimizer still preferred cheap stopping over
exploration and recovery. Advantage normalization, entropy and stronger
completion penalties therefore do not resolve the search problem; these are
negative training results, not a basis for promotion.

## Candidate-specific modular Noesis and Engine execution — 11 December 2026

The fixed-pool Solver/Critic pilot now computes candidate confidence from the
sampled assignment's normalized log-likelihood over active nodes, then fits
Platt calibration only on a separate validation split. Candidate schema v2
records each active graph size; 4–8-node graphs are padded to eight and padded
labels are excluded from the permutation-invariant objective. Solver loss is
minimized across the six global color permutations. This addresses color-label
symmetry, not the set of all valid graph colorings.

Two small release runs used 64 training, 32 validation, and 32 test graphs,
four Solver epochs, three Critic epochs, six candidates per graph, and seeds 71
and 72. Both seeds had 87.5% pass@6 and 87.5% oracle selection. For seed 71,
calibrated confidence selected 68.75%, random 50.00%, and the Critic 75.00%;
for seed 72, confidence selected 62.50%, random 62.50%, and the Critic 59.38%.
Brier scores were 0.2394 and 0.2612; Critic pairwise accuracy was 88.89% and
67.59%. Correction rate was 9.38% and 3.13%. Critic performance is mixed and
does not establish a reliable benefit over confidence or random selection.
Reports and weights remain outside Git.

`cogfabric-jev-model::modular_noesis` provides independently loadable Solver,
Critic, Explorer, Planner, and Reflector artifacts with hash-bound state,
distinct candidate and observation features, typed candidates/actions,
relational attention, recurrent memory, bounded recursive inference and a
learned halt head. Critic inference requires an exact typed hypothesis and
candidate feature tensor. Unit tests show candidate features alter diagnosis
under the same observation/state and reject shape, role, and hash mismatches.
Only the separate small graph Solver/Critic pilot has been trained. The other
mechanisms have architecture/inference support but no trained checkpoints; the
typed-candidate-to-feature encoder is not yet a shared trainer/runtime
component.

Engine loads per-mechanism manifests/checkpoints after operator approval and
runs one bounded, resource-accounted mechanism under the native security
policy. A CPU Engine test uses random fixture weights to exercise loading,
execute and resume a Critic state across two calls, and reject a call that
exceeds the cumulative cycle budget; it does not demonstrate trained capability.
The HTTP `/v1/jev/noesis-step` endpoint now loads and runs one pinned modular
Noesis role, while `/v1/jev/graph-step` runs the pinned Praxis/Noesis pair.
Both enforce auth/bounds and report unverified output; SSE disconnect is tested.
State is returned to and resubmitted by the client; a durable server-managed
session store is not implemented.

That earlier test snapshot was 10/16 because six cases expected the forbidden
LLM-driven tool-selection or continuation path. The current `/v1/chat/completions`
contract explicitly routes plain conversations through the Language Interface
and rejects client-declared tools before dispatch. The HTTP suite is now 16/16;
the native-worker suite is 8/8. This boundary correction does not implement
native task-level tool selection or complete multi-role workflow execution.

## Corrected candidate semantics, PPO, and distinct role objectives — 11 December 2026

`research/jev-lab/src/bin/noesis_roles.rs` now computes each candidate's loss
from an independently initialized latent state and workspace. Recurrent state
continues within one candidate trajectory and is reset before evaluating the
next candidate, matching the Engine's pristine-state inference semantics.
Regression coverage checks candidate-order invariance and training/inference
logit equivalence for all five modular roles. The Solver also receives no
candidate-conditioning features in train, validation, or inference.

`research/jev-lab/src/bin/praxis_orchestration.rs` now collects eight
on-policy episodes before a PPO update, preserves old observations/actions/
masks/log probabilities/values/returns, and runs shuffled minibatches for
multiple epochs. Policy and value objectives use clipping; KL, clip fraction,
entropy, explained variance, update count, and early-stop information are
reported, with a target-KL stop and bounded epoch/minibatch settings. Tests
exercise both active policy clipping branches. Explained variance is reported
as undefined for near-constant or non-finite target variance rather than
emitting misleading extreme values.

On the three matched 2,048-update runs (seeds 73191–73193), PPO, REINFORCE, and
actor-critic each achieved 0% sampled and greedy task success; the task-aware
heuristic achieved 63.28–66.41%. PPO's KL remained around 0.00004–0.00005 and
clip fraction was at most 0.0002, indicating that clipping was rarely active
in that budget. A separate small matched BC/DAgger run used 32 optimizer
updates and 16 evaluation episodes: BC scored 6.25% sampled / 0% greedy,
DAgger 12.5% sampled / 0% greedy, the heuristic 75%, and masked random 0%.
DAgger visited 103 states, disagreed with the teacher on 33.98% of visited
states, and collected 6.25% success. This is one small procedural seed and
does not establish an improvement. DAgger uses learner actions for transition
and separate teacher labels for supervision; no ungrounded counterfactual
action preferences are fabricated.

A larger matched-budget comparison used three seeds (73191–73193), 256 training
episodes, four BC warm-start epochs, four additional epochs, a 4-to-8 episode
task curriculum, 2,048 optimizer updates per method, and 256 fresh procedural
evaluation episodes. BC greedy success was 62.50%, 63.28%, and 64.06%; DAgger
was 62.89%, 62.11%, and 64.45%; the task-aware heuristic was 63.67%, 63.28%,
and 66.41%. Masked-random success was 0.78%, 0%, and 0%. BC therefore closely
imitates this heuristic on the same generated task family; DAgger did not
consistently improve on BC. In DAgger, the four collection iterations visited
11.5K–11.7K states and disagreement with the teacher was about 5.7–6.5%.
Each DAgger run took about 4.1 seconds and peaked at 80–84 MiB RSS, versus
about 2.2 seconds and 9 MiB for BC.

Outcome fine-tuning from a four-epoch BC warm start was also tested with
2,048 total optimizer updates, PPO minibatches of four, four policy epochs,
learning rate 0.0001, and seed 73191. Greedy success fell to 23.44% from the
matched BC result of 62.50%; approximate KL was 0.0000127 and clip fraction
was zero. This single-seed negative result shows no outcome-learning gain and
signals that the update did not usefully preserve or improve the learned
policy. Do not select or promote this checkpoint.

The new `noesis_role_objectives.rs` trains independent equal-capacity Planner
and Reflector models with distinct losses. Across three seeds and held-out
6x6 procedural mazes, Planner action accuracy was 52.9–63.6%, but complete
ordered-waypoint route success was 0/24 for every seed. Reflector raw step
accuracy was 84.7–90.2% against an 83.1–83.7% Continue-majority baseline;
macro recall was 0.470–0.583. Each fixed pool contains a verifier-built
successful route, so Reflector selection tied shortest-verified and oracle at
100%; random selection was 20.8–37.5%. The run demonstrates different
trainable objectives, not useful Planner completion or added reflection value.
The first run leaked a label feature and was discarded; only the corrected
run is recorded here. These are CPU procedural pilots, not external benchmarks
or model-generated self-improvement trajectories.

The separate `noesis_candidate_set_attention.rs` experiment compares
independent per-candidate scoring with an explicitly permutation-equivariant
candidate-set attention ranker on shared pools and controlled parameter/update
budgets. The corrected report is `/tmp/jev-noesis-candidate-set-attention-v1-final.json`.
Each of three seeds used 32 training, 8 validation, and 12 test pools; each
model had 96 updates per seed and eight unique candidates per pool. The
independent scorer had 1,185 parameters and set attention 1,239 (4.36% more).
Mean held-out pool selection was 47.2% for independent scoring, 38.9% for set
attention, and 36.1% for random; the shortest-valid exact verifier scored
100%. Mean candidate classification accuracy was about 60% for either learned
model. CPU Flex latency was about 2.38 ms/pool for independent scoring and
3.26 ms/pool for set attention. The set model was permutation-equivariant to
less than 1.2e-7 maximum score error and its score changed when a peer
candidate changed, but showed no selection benefit over the independent
baseline. Since all pools contain a valid shortest route, pass@8=100% is an
oracle ceiling and says nothing about candidate generation. This separate
versioned model is not a production ModularNoesis artifact.

For native service coverage, ordinary `MODEL` chat now enters a dedicated
validated Language Interface path. It rejects tool declarations, tool choice,
tool-history continuation, and cognitive collective execution before provider
dispatch; the narrower `interface:llm.generate` grant is tested. This preserves
the language-only LLM boundary but does not implement native multi-role task
orchestration. The one-cycle `/v1/jev/graph-step` and `/v1/jev/noesis-step`
endpoints remain opt-in, return unverified results, and require the client to
carry state; server-managed durable sessions and complete Planner/Explorer/
Solver/Critic/Reflector/Praxis workflows remain unimplemented. Tests that
formerly asserted LLM-generated tool planning must not be described as proof of
native tool orchestration.

Final verification on this tree — 11 December 2026: `cargo fmt --all --
--check`, research-lab format check, `FLATC=/tmp/cogfabric-flatc-http-runtime/
build/flatc cargo check --all-targets`, and strict root Clippy passed. Root
`cargo test --all-targets --quiet` passed: 910 library tests, 1 ignored library
test, and all integration targets; the HTTP suite passed 16/16 and native-worker
suite 8/8. The research lab passed 123 tests across all targets and strict
Clippy. Two issues found by the first full run were fixed before this final
verification: v5 language-only bootstrap markers may omit a language role
profile, and a scheduler metric test now uses a non-dominating backend wait
fixture so it actually checks pool wait accumulation. Ignored real-artifact
Engine workflow tests still require trained manifests and were not part of this
run. The green server suite validates authenticated language-only requests,
structured single-step endpoints, and denial of cognitive provider calls; it
does not validate complete native multi-role task orchestration, durable
server-managed cognitive sessions, or real backend execution.

## Content-bound Noesis role datasets — 12 December 2026

`noesis_roles.rs` reports SHA-256 identities for the exact serialized
train/validation/test values consumed by each role. The Solver identity covers
the generated maze observations, masks, shortest-path targets and reachability
labels. Critic, Explorer, Planner and Reflector identities cover generated
episode/candidate values. Their reports retain the Solver checkpoint digest as
separate lineage metadata; the dataset hash covers the exact serialized split
contents, not incidental checkpoint serialization bytes. These are
reproducibility identities for the procedural generator; they do not establish
independent-source data or held-out semantic independence.

The runner accepts `--role solver|critic|explorer|planner|reflector`; selecting a
non-Solver role trains and records its Solver teacher artifact plus only the
requested role. The default `--role all` preserves the five-role comparative
experiment. This allows one role to be improved without training every role in
the family, while retaining the Solver dependency explicitly.

The focused identity regression verifies deterministic repeated hashes, changed
hashes after a row mutation, and stable dataset identity alongside separately
changed teacher-lineage hashes when only the teacher digest changes. A real CPU
smoke run (seed 991, 8/4/4 instances, one epoch)
produced five role artifacts and five dataset identities. Its tiny held-out
sample is only a report/serialization check and is not a capability result.

## Native runner contract and one-role CPU smoke — 12 December 2026

The role trainer's `--describe` emits a versioned contract with trainer ID and
revision, modular Noesis architecture revision, five supported roles, Flex CPU
device, 9,912 parameters and caps of 20,000 optimizer updates and 10,000
instances. Rust's operator registration path runs that descriptor with a
10-second wall deadline, 5-second CPU limit, 4 GiB address-space ceiling and
4 KiB output limit. It rejects any contract that differs from the fixed
allowlisted trainer. The format-2 supervisor passes expected dataset/split hashes
and the runner compares them before training the selected role. Registration
pins the executable hash in schema 13; this does not sandbox same-user code.

A fresh one-role smoke with seed 991, 8 training mazes, 4 validation mazes, 4
test mazes, one epoch and Solver only completed 8 updates on Flex CPU. The model
had 9,912 parameters; its measured Solver trajectory success was 0.5 over four
generated test mazes. The report bound train, validation and test split hashes
and the artifact checkpoint hash. This confirms small-run training and artifact
reload mechanics only; the tiny procedural sample is not independent evaluation
or evidence of general reasoning capability. The persistent job CLI still does
not provide an independent evaluator, optimizer/RNG recovery, or candidate
registration.

A supervised v2 Solver job using the same seed and 8/4/4 split completed through
`training-job execute` under a 120-second wall limit, 120-second CPU limit and
4 GiB address-space ceiling. The parent verified the runner pin, generated
split hashes, 8 total updates, 9,912 parameters, report counts and loaded
manifest/checkpoint bundle before persisting completion. The bundled artifact
was 45,492 bytes. Its same-runner test candidate success metric was 0.28, while
the primary Solver trajectory success metric was 0.5 over four held-out mazes.
The supervisor records the trajectory metric as Solver's primary result; it is
not independent evidence and is not promoted or registered as an active model.
Ctrl-C kills/reaps and marks the job interrupted, but compatible training-state
resume and cancellation from a separate CLI process remain unimplemented. The
At the time of this earlier Solver run, the durable format-2 supervisor accepted
Solver jobs only. The role lifecycle has since been extended; its current
Critic smoke and reproducible dataset identity are recorded in the latest
implementation-matrix entry.
