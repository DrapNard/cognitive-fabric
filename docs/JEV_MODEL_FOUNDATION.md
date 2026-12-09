# Jev model family: research and engineering foundation

**Status:** architecture proposal and experiment plan, not an implemented or validated model family.
**Scope:** native cognitive models only. The Language Interface is the only subsystem permitted to call a conventional LLM.

This document defines a testable foundation for Praxis and Noesis. It deliberately
separates established mechanisms from hypotheses about the Jev family. A module
is a Jev model only when it has learned parameters, an explicit representation,
an executable inference rule, a training objective and data, and an evaluation
that measures held-out task capability. A route table, solver, prompt, or model
registry entry alone does not meet that definition.

## 1. Design commitments

1. Cognitive inputs and outputs are typed structures, graphs, evidence handles,
   and bounded latent tensors. Jev inference has no text tokenizer and makes no
   token predictions.
2. Praxis and Noesis share a model *interface and architectural family*, not a
   provider model or a requirement to share weights. Each role/expert artifact
   is independently trainable, versioned, loadable, and executable.
3. Learned models estimate policies, state updates, values, uncertainty,
   retrieval relevance, and coordination. Exact solvers, search, validators,
   and other algorithms remain callable tools with explicit outputs and costs.
4. Learned confidence is not proof. Only independent verifiers and the Security
   Kernel can certify evidence or authorize an external effect.
5. No architecture is declared the Jev answer before controlled comparison.
   The first candidate below is a research baseline to compare against
   recursive and hierarchical latent models, not a claim of novelty.

## 2. Structured cognitive state

Represent a task at step `t` by a bounded typed graph

`G_t = (V_t, E_t, X_t, P_t, Q_t)`

where `V_t` contains entities, goals, subgoals, actions, resources and memories;
`E_t` contains typed relations (dependency, causal, temporal, supports,
contradicts, ownership); `X_t` contains typed scalar, categorical, set or
tensor-valued attributes; `P_t` carries provenance and trust labels; and `Q_t`
contains the explicit remaining resource and reasoning budgets. Large payloads
remain in bounded, validated stores and are referenced by IDs. Raw instructions,
untrusted observations, hypotheses and verified facts remain separate types.
The representation is independent of natural language and may be produced by
the language adapter, a structured API client, a tool, or another Jev model.

An inference call is `F_{theta,r}(G_t, M_t, I_t) -> (A_t, Z_t, M_{t+1}, U_t)`:

- `r` is a stable role or expert capability identifier;
- `M_t` is task-scoped episodic/working memory with provenance;
- `I_t` is a bounded set of typed incoming messages;
- `A_t` is a typed action distribution over currently valid candidates,
  including abstain / request-evidence / stop where appropriate;
- `Z_t` is the learned latent state and uncertainty estimate;
- `M_{t+1}` is a bounded memory update proposal, not an unrestricted write;
- `U_t` contains learned utility/value estimates and resource predictions.

The inference API never returns shell commands or permissions. Actions name a
typed tool or graph operation; Rust policy code validates and authorizes it.

## 3. Shared Jev family candidate

The initial candidate is a **typed graph recurrent latent reasoner**. It is a
research baseline to compare against TRM/HRM-like latent recursion and
neural-algorithmic graph processors. For node `v` of type `tau(v)`, edge `e`
of relation type `rho(e)`, and internal update `k`:

```text
h_v^0 = Embed_{tau(v)}(x_v)
m_{u->v}^k = Message_{rho(e)}(h_u^k, h_v^k, x_e, z_t, I_t)
a_v^k = Aggregate_{tau(v)}({m_{u->v}^k : (u,v) in E_t})
h_v^{k+1} = Cell_{tau(v)}(h_v^k, a_v^k, Read(M_t, h_v^k))
z_t^{k+1} = GlobalCell(z_t^k, Pool({h_v^{k+1}}), Read(M_t, z_t^k))
```

The aggregation must be permutation invariant over unordered neighbors, and the
model must support variable graph sizes within explicit node, edge and tensor
bounds. Relation- and node-type parameterization may use embeddings plus shared
functions to avoid one independent network per type. Recursion depth is a
bounded inference budget; it is not assumed to improve quality monotonically.

Working memory and persistent memory are distinct. The recurrent latent is
short-lived state for one task. Persistent episodic records are typed,
provenance-bound entries stored by the Cognitive Fabric. A learned query/key
module may rank those entries, but deterministic access control, freshness,
ownership and trust filtering happen before a model sees them. A Jev model may
propose a memory write; Rust validates size, type, task ownership, retention
policy and evidence provenance.

The family shares the typed graph contract, parameter/artifact metadata,
message envelope, training/evaluation interfaces, memory API, and resource
accounting. Role artifacts may differ in hidden widths, recursion schedules,
memory policies, observation adapters, output heads, and training objectives.
There is no requirement that all roles use one monolithic backbone.

## 4. Cognitive specialization

Praxis learns executive decisions over a task graph: capability routing,
dependency-aware scheduling, resource allocation, expected-utility-based
escalation, stopping, and task-level evaluation. Deterministic feasibility and
permission checks remain outside its learned policy. Training labels include
successful versus wasteful routes and measured resource costs, not hand-authored
synthetic action IDs alone.

Noesis roles use the same representation and artifact contract with distinct
learned parameters and role-specific output heads/objectives:

| Model | Learned output | Useful algorithmic/tool feedback |
| --- | --- | --- |
| Planner | Subgoal graph and dependencies | Executability and dependency checker |
| Solver | Candidate typed state transition or solution object | Exact domain solver and outcome |
| Explorer | Candidate alternative / information-gathering action | Search result and novelty/cost signal |
| Critic | Counterexample target, risk or contradiction relation | Independent structural and policy checks |
| Verifier | Evidence request and calibrated support estimate | Trusted deterministic verifier result |
| Reflector | Bounded revision to a failed plan/model state | Failure trace and post-revision outcome |

Specialized experts follow the same model contract. An expert is a trained
capability model with a declared structured domain, data lineage, independent
artifact and held-out evaluation. A compiled solver, retrieval collection, or
LLM-backed workflow is a tool or placeholder, not a trained Jev expert.

## 5. Learned coordination and message protocol

Internal messages have a versioned typed envelope:

```text
Message = (task_id, message_id, sender_model_id, sender_version,
           receiver_capability, schema_id, latent_code, typed_claims,
           evidence_refs, uncertainty, budget, expiry)
```

Latent codes are only exchanged between compatible schema versions. They are
not executable instructions. The receiver has a learned decoder/projection
trained on paired cross-role data. Typed claims and evidence references preserve
inspectability; a peer latent never upgrades an untrusted claim to a verified
fact. FlatBuffers carry the bounded internal envelope; model-specific tensor
blobs use versioned, dimension-checked representations and content references.

Coordination is learned, not a fixed `join!` followed by an untrained latent
projection. Candidate models learn (a) which peer/capability to query,
(b) a compact query/message code, (c) how to combine received state, and
(d) whether that communication changed the decision usefully. Training pairs
must include sender context, receiver context, message, outcome, and a
counterfactual/no-message outcome. Evaluate message ablations, shuffled peers,
wrong-schema messages and adversarial low-quality peers. Runtime scheduling is
parallel where dependencies allow, with Tokio/resource limits; provider slots
are not involved.

## 6. Training objectives and learning protocol

No single loss proves cognition. The trainer records per-objective values and
held-out metrics separately. A candidate multi-objective loss is

```text
L = lambda_action L_action
  + lambda_transition L_transition
  + lambda_value L_value
  + lambda_calibration L_calibration
  + lambda_coordination L_coordination
  + lambda_memory L_memory
  + lambda_cost L_resource
```

`L_action` supervises valid typed actions/subgoals; `L_transition` predicts the
next graph or selected state deltas; `L_value` ranks outcomes under measured
task reward/cost; `L_calibration` penalizes confidence errors and supports
abstention; `L_coordination` measures useful cross-role communication against
counterfactual ablations; `L_memory` trains retrieval/write relevance and
memory-update quality; `L_resource` predicts inference cost without learning
security limits. Each term is enabled only where the dataset supplies a valid
label. Safety permission decisions are never learned.

Training stages: (1) train each role on its own task/trajectory data;
(2) validate on held-out rules, compositions, sizes, and seeds; (3) freeze role
artifacts and train learned message encoders/decoders and routing; (4) jointly
fine-tune only if ablations show benefit and per-role regression is bounded;
(5) package immutable candidates with data hashes, licenses, training config,
code revision, seed, parameter count and evaluation report. Candidate promotion
remains an independent operator decision. Data must be provenance-tracked,
deduplicated before splitting, license-checked, and separated by generator rule
or source lineage to prevent near-duplicate leakage.

## 7. Data and independent reasoning evaluation

The benchmark suite must contain hidden-test generation and explicit task
families, rather than only fixed fixtures:

| Capability | Representative task families |
| --- | --- |
| Planning | Variable-size dependency graphs, resource-constrained project plans, symbolic state planning |
| Problem solving | Multi-step constraint satisfaction, arithmetic/relational compositions, graph algorithms |
| Exploration | Information-gathering choice under partial observability; value-of-information targets |
| Criticism | Injected plan faults, inconsistent evidence, counterexample discovery |
| Reflection | Recover from controlled tool failure and revise without repeating the failed action |
| Generalization | Larger graph sizes, held-out rule combinations, changed labels/topology, compositional shifts |
| Memory | Delayed recall, interference, selective write/retrieval, multi-task episodes and stale evidence |
| Coordination | Planner-solver-critic/expert teams; communication budgets and no-message/shuffled-message controls |

Each family includes train/dev/locked-test partitions grouped by generating
rule, template lineage and random seed. Include multiple generators and, where
licensing permits, independent public datasets. A benchmark administrator owns
the locked set; model training and code changes cannot read its labels. Report
exact solved rate, partial objective score, invalid-action rate, evidence
quality, calibration, transfer curves versus size/recursion budget, seed
variation and bootstrap confidence intervals.

Compare (1) deterministic tool-only baselines, (2) each Jev role independently,
(3) the Jev collective, (4) collective without memory, (5) collective without
learned communication, and (6) parameter/compute-matched alternative recursive
or graph models. A language LLM can be compared only on separately translated
tasks and is not the Jev model baseline. Report parameter count, serialized
size, peak RSS and VRAM, warm/cold latency, p50/p95, steps, message bytes,
energy when measurable, and success per joule/compute. Throughput on an
identity fixture is only a systems microbenchmark and is never reasoning
evidence.

## 8. Research choices to test

Primary sources and the engineering implication for CGF:

- [Hierarchical Reasoning Model (HRM)](https://arxiv.org/abs/2506.21734) studies
  two recurrent modules on different computational timescales. It motivates a
  slow executive latent and a fast local update as an ablation, not as evidence
  that brain-inspired hierarchy is inherently superior.
- [Tiny Recursive Model (TRM)](https://arxiv.org/abs/2510.04871) reports strong
  small-data structured-puzzle results from repeated latent refinement. It
  motivates a compact recursion baseline. Its benchmark-specific results must
  not be generalized to arbitrary cognitive tasks; evaluate single-run accuracy,
  test-time compute and augmentation separately.
- [Neural Algorithmic Reasoning](https://arxiv.org/abs/2105.02761) and the
  [Generalist Neural Algorithmic Learner](https://arxiv.org/abs/2209.11142)
  study learned execution of graph algorithms and OOD size generalization.
  These motivate structured graph inputs and algorithmic supervision, while
  keeping exact algorithm implementations as tools and baselines.
- [Neural Turing Machines](https://arxiv.org/abs/1410.5401) and
  [Differentiable Neural Computers](https://www.nature.com/articles/nature20101)
  motivate learned access to external memory. Their training complexity and
  memory interference risks require direct comparison to simpler keyed episodic
  retrieval and recurrent working state.
- [DreamerV3](https://arxiv.org/abs/2301.04104) motivates learning state
  transitions/value over latent states for planning. It comes from control and
  does not establish a general task planner; treat it as a world-model component
  experiment only when CGF has sequential environments with reliable outcomes.

These are research starting points, not proof that any specific architecture
will work for CGF. The initial benchmark should compare the typed graph recurrent
candidate with a TRM-like iterative latent cell and a graph-algorithm learner on
identical task generators, training examples, parameter budgets, compute limits
and split rules. Add explicit external memory and learned coordination only in
separate ablations so their marginal contribution is measurable.

For a Rust training implementation, [Burn's official autodiff backend
documentation](https://burn.dev/books/burn/building-blocks/autodiff.html) and
[backend matrix](https://burn.dev/books/burn/building-blocks/backend.html)
show a maintained Rust tensor/autodiff stack with CPU and optional GPU backends.
Burn 0.22.0 is a plausible trainer/runtime candidate; it should be evaluated in
a small isolated prototype for CPU reproducibility, compile cost, artifact
format, parameter updates, and optional CubeCL GPU support before becoming a
workspace dependency. Keep the CGF model/artifact contract backend-neutral so
the Rust/Tokio runtime does not inherit a tensor-library API as its IPC format.

## 9. Implementation milestones and completion criteria

1. **Foundation and audit:** freeze schemas, data/artifact contracts, legacy LLM
   call inventory, and migration policy. Passes when every cognitive call site
   is classified and blocked from provider routing by a test.
2. **Trainable structured core:** implement one graph/recurrent model with
   autodiff-backed training, deterministic CPU inference, safe versioned
   serialization and shape/resource validation. Passes when a trained artifact
   learns a nontrivial held-out compositional task and reloads to matching
   outputs.
3. **Role models and datasets:** train separate Praxis executive and at least
   Planner/Solver/Critic Noesis models on representative task generators. Passes
   only with locked-test reasoning metrics above trivial/tool-only controls.
4. **Coordination and memory:** train learned cross-role messages and memory
   retrieval/write mechanisms. Passes only when no-message/shuffled-message and
   no-memory ablations establish a reproducible held-out benefit.
5. **Full roles/experts and Engine migration:** implement all Noesis roles and
   evaluated expert models, integrate provider-free execution, cancellation,
   structured traces, memory, FlatBuffers and resource accounting. Remove
   cognitive provider routes; retain LLM calls only in Language Interface code.
6. **System verification:** diagnose and fix existing failures without deleting
   or loosening tests or security policy; run mandatory workspace checks,
   malformed input/policy-denial/cancellation/migration tests, locked-set
   benchmarks and CPU/RAM/GPU profiles. No v1.0 completion claim before the
   release gate in `AGENTS.md` is met.

### Current implementation boundary (2026-12-09)

Only the separate prototype in `src/jev.rs` exists. It is a fixed-width MLP
trained with hand-written SGD on six synthetic action-label fixtures. It has no
graph representation, autodiff trainer, multi-objective learning, representative
dataset, held-out generalization, durable memory, trained cross-role protocol,
role/expert family, or Engine integration. Its CPU smoke timing is not a
reasoning benchmark. The existing provider-backed cognitive paths remain
architectural violations and must be migrated before the language-only LLM
boundary is true in runtime behavior.
