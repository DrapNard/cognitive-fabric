# Jev architecture audit — 2026-12-09

## Required boundary

The owner clarification makes the Language Interface the only conventional LLM
consumer. Praxis, Noesis and cognitive experts must use native Jev-family models
with their own trainable parameters and internal representations. Deterministic
algorithms remain valid tools, but are not trainable models. All native
execution must work with the provider stopped.

## Existing implementation inventory

| Area | Current mechanism | Classification | Finding |
| --- | --- | --- | --- |
| `src/engine.rs` interpretation and presentation | `interface` and `synthesizer` calls through the configured inference backend | LLM interface | Permitted when limited to translation and explanation. |
| `src/reasoning.rs` planner, solver, explorer, critic, reflector | Prompt construction and `Session::call`/`InferenceBackend` generation | LLM-backed stand-ins | These roles currently ask a conventional LLM to perform Noesis cognition. They must be replaced with native Jev inference; no model-specific learned weights are present in these call paths. |
| `src/agent/collective.rs` client collective | Provider-backed role calls for translation, planning, solving, critique and synthesis | Mixed language/cognitive path | Interface/synthesis are allowed; cognitive role generation is not. Client collective is not a native Jev collective. |
| `src/reasoning.rs` workflow advice and `src/agent/collective/experts.rs` | Registered workflow prompts executed using a selected model backend | LLM-backed expert placeholders | A pinned model registration and prompt workflow are not independently trained cognitive experts. |
| `src/config.rs`, `src/models.rs`, `src/residency/` | Per-role model routes, provider selection, activation and LM Studio lifecycle | Provider/model management | Lifecycle policy now drafts only the configured language model and activation rejects cognitive roles. Legacy per-role configs and direct inference paths still need cutover. |
| `src/routing.rs`, `src/planning.rs`, `src/resource_scheduler.rs`, `src/scheduling.rs` | Tag matching, graph checks, queues, budgets and deterministic resource selection | Hardcoded/algorithmic mechanisms | Useful Praxis functions and runtime algorithms, but not trainable Praxis models. |
| `src/reasoning/finite_search.rs`, `src/verification.rs`, `src/math.rs`, `src/sql.rs`, typed modules | Bounded search, exact arithmetic/SQL, structural validation and checks | Compiled cognitive tools | Useful Noesis tools and verifier mechanisms, not learned Noesis models. |
| `src/evolution.rs`, `src/registry.rs` | RAG and imported artifact registration, including externally prepared LoRA metadata | Evolution/artifact plumbing | No native Jev optimizer/training pipeline or Jev parameter serialization existed before this change. Registering an artifact is not training it. |
| `src/jev.rs` (new) | Trainable role-specific MLPs, typed latent state, bounded checksummed artifacts, provider-free parallel execution | Native Jev model prototype | Real learned parameters and independent save/load/inference exist. The supplied synthetic task set is only a mechanism smoke test. |

## Native model prototype delivered

`JevModel` implements an 8-feature typed input, a 16-unit learned tanh latent
representation, role-specific action heads, bounded typed working memory with learned
recurrent weights, and supervised cross-entropy training with SGD. Praxis and Noesis are separate artifacts and action spaces. Artifacts are
role-pinned, bounded, checksummed, private on creation and immutable at the
chosen path. `run_collective` schedules both model inferences on independent
blocking workers and exchanges typed latent/action messages. The model accepts/returns bounded typed working memory through a learned
recurrent projection. The `cogfabric-jev` command trains fixture candidates, loads/runs artifacts, and reports a measured
provider-free smoke benchmark.

## Language-only provider boundary — 2026-12-09

The implementation now rejects conventional provider model selection for
planner, solver, explorer, critic, reflector, Praxis and expert roles:
`Config::model_settings` and `require_role_model` permit only `interface` and
`synthesizer`; provider target discovery returns `Deterministic` for cognitive
roles; Noesis has no `llm.generate` capability; and the client-agent policy has
no model-generation grant. The legacy `Config::language_network` command path
that configured reasoning LLMs fails with an explicit unsupported message.
Focused tests cover the denial and retain interface routing.

This is a fail-closed boundary, not the native replacement. Legacy cognitive
prompt/call code remains in `reasoning.rs`, client collective and expert
modules, and Engine execution that still requires those paths will fail until
the native Jev models are integrated. Compiled solvers remain available only
for their stated narrow domains. No unrestricted provider slot or LM Studio
residency is available to Jev inference.

## Not complete

- The Engine, client collective, workflow experts and direct configured role routes
  still contain LLM-backed cognitive call paths. The current native prototype
  does not yet replace those call sites; deployment must not claim the user
  requirement is complete.
- Native training examples are synthetic identity-label fixtures. They prove
  parameter updates and executable artifacts, not planning quality or transfer.
- The first model pair covers only a Praxis executive action head and Noesis action
  head. Typed working memory is returned per step but no durable Engine-owned
  memory lifecycle is integrated. Noesis's Planner, Solver, Explorer, Critic, Verifier and Reflector, plus
  specialized experts, need suitable native representations, architectures,
  datasets and independent held-out evaluations.
- The collective consumes peer latents in a second feed-forward update. Its
  peer projection trains on the model's own latent as a recurrence fixture; it
  still needs cross-role training examples and held-out coordination evaluation.
- The prototype uses JSON artifact envelopes and a SHA-256 integrity check, not
  safetensors, signatures, provenance validation or a production candidate
  promotion pipeline.
- Runtime Engine integration, provider-free end-to-end task execution,
  persistent Engine-managed memory lifecycle, cancellation/resource accounting for native inference,
  and representative benchmarks are outstanding.

## Measured smoke validation

Latest rerun: `cargo run --locked --bin cogfabric-jev -- benchmark --cases 100
--epochs 100` completed with 32,656 us training, 12,136 us total inference,
111 us p50, 168 us p95, 334 us max, and 8,239.9 cases/s; provider calls: zero.
The command's own report states that this is fixture-label correctness, not a
general reasoning benchmark.

The command `cargo run --locked --bin cogfabric-jev -- benchmark --cases 250
--epochs 300` trained two fixture models and completed 250 paired CPU inference
cases. It reported 98,899 microseconds training, 32,662 microseconds total paired
inference, 118 microseconds median case, 175 microseconds p95, 334 microseconds
maximum, 7,654.2 cases/second, and zero provider calls in this run. These figures
are specific to this machine/build and the tiny synthetic mechanism fixture;
they are not reasoning-quality, GPU, energy, or Jev-vs-LLM results.

## Broader foundation and test remediation — 2026-12-09

`docs/JEV_MODEL_FOUNDATION.md` now specifies a candidate typed-graph recurrent
latent family, role specialization, memory/coordination contracts, training
objectives, dataset splits, independent benchmark families, and architecture
comparisons. It explicitly labels this as a proposal. Research baselines include
HRM/TRM, Neural Algorithmic Reasoning / CLRS, learned external memory, and
Dreamer-style latent dynamics. These methods have task-specific published
evidence; none establish general-purpose cognition.

The full workspace test suite initially reproduced 838 passed, 53 failed, 1
ignored. After migration fixture corrections it reached 843 passed, 48 failed,
1 ignored. After adding the language-only provider boundary, a full run was
post-boundary serialized run exposed numerous legacy agent/session and
provider-backed cognition failures and was interrupted during Unix transport
tests; no complete post-boundary total is available. The previously affected
fabric broker subgroup passes 25/25 after retargeting its provider transport
fixtures to the Language Interface; Unix transport and worker tests pass 18/18;
security tests pass 11/11; and provider-role config/backend boundary tests pass
2/2. Formatting, workspace check, and strict workspace Clippy pass on the
current tree. The initial pre-boundary failure causes observed in the
reproduced logs group as follows:

- Agent/session mock backends return prose where the implementation now expects
  validated structured response data; several session recovery tests fail
  during initial fixture setup for this reason.
- Legacy Engine, language, reasoning, and client tests expect provider-backed
  planner/solver/critic roles or associated routing. Those semantics conflict
  with the owner requirement and must be replaced with native-model behavior
  tests, not restored as provider access.
- Migration tests create current-schema databases, lower `user_version`, and
  leave later-schema tables in place; migrations then encounter duplicate
  `project_memory_records`. Fixtures need to model actual prior schemas, while
  migration safety must continue to reject inconsistent states.
- Independent failures included provider target selection (`backend.rs`),
  resource queue-wait accounting (`resource_scheduler/tests.rs`), a
  client-collective capability authorization expectation (`security.rs`), and
  service cancellation coverage that currently uses a deterministic arithmetic
  task which completes without inference.

Migration fixture failures were fixed by constructing real prior schemas; the
security grant was removed; and provider-transport role fixtures now use the
Language Interface. The pre-boundary report numbers above refer to runs before
the last boundary changes. These are
classifications based on observed assertion/error text, not proof that each
area has one root cause. Completion requires fixing genuine bugs and replacing
forbidden-architecture assumptions with equivalent or stronger native-path,
denial, persistence, cancellation, and malformed-input coverage.
