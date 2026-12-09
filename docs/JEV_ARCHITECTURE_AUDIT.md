# Jev architecture audit — 2026-12-09

## Required boundary

The owner clarification makes the Language Interface the only conventional LLM
consumer. Jev+, Jev-R and cognitive experts must use native Jev-family models
with their own trainable parameters and internal representations. Deterministic
algorithms remain valid tools, but are not trainable models. All native
execution must work with the provider stopped.

## Existing implementation inventory

| Area | Current mechanism | Classification | Finding |
| --- | --- | --- | --- |
| `src/engine.rs` interpretation and presentation | `interface` and `synthesizer` calls through the configured inference backend | LLM interface | Permitted when limited to translation and explanation. |
| `src/reasoning.rs` planner, solver, explorer, critic, reflector | Prompt construction and `Session::call`/`InferenceBackend` generation | LLM-backed stand-ins | These roles currently ask a conventional LLM to perform Jev-R cognition. They must be replaced with native Jev inference; no model-specific learned weights are present in these call paths. |
| `src/agent/collective.rs` client collective | Provider-backed role calls for translation, planning, solving, critique and synthesis | Mixed language/cognitive path | Interface/synthesis are allowed; cognitive role generation is not. Client collective is not a native Jev collective. |
| `src/reasoning.rs` workflow advice and `src/agent/collective/experts.rs` | Registered workflow prompts executed using a selected model backend | LLM-backed expert placeholders | A pinned model registration and prompt workflow are not independently trained cognitive experts. |
| `src/config.rs`, `src/models.rs`, `src/residency/` | Per-role model routes, provider selection, activation and LM Studio lifecycle | Provider/model management | Lifecycle policy now drafts only the configured language model and activation rejects cognitive roles. Legacy per-role configs and direct inference paths still need cutover. |
| `src/routing.rs`, `src/planning.rs`, `src/resource_scheduler.rs`, `src/scheduling.rs` | Tag matching, graph checks, queues, budgets and deterministic resource selection | Hardcoded/algorithmic mechanisms | Useful Jev+ functions and runtime algorithms, but not trainable Jev+ models. |
| `src/reasoning/finite_search.rs`, `src/verification.rs`, `src/math.rs`, `src/sql.rs`, typed modules | Bounded search, exact arithmetic/SQL, structural validation and checks | Compiled cognitive tools | Useful Jev-R tools and verifier mechanisms, not learned Jev-R models. |
| `src/evolution.rs`, `src/registry.rs` | RAG and imported artifact registration, including externally prepared LoRA metadata | Evolution/artifact plumbing | No native Jev optimizer/training pipeline or Jev parameter serialization existed before this change. Registering an artifact is not training it. |
| `src/jev.rs` (new) | Trainable role-specific MLPs, typed latent state, bounded checksummed artifacts, provider-free parallel execution | Native Jev model prototype | Real learned parameters and independent save/load/inference exist. The supplied synthetic task set is only a mechanism smoke test. |

## Native model prototype delivered

`JevModel` implements an 8-feature typed input, a 16-unit learned tanh latent
representation, role-specific action heads, bounded typed working memory with learned
recurrent weights, and supervised cross-entropy training with SGD. Jev+ and Jev-R are separate artifacts and action spaces. Artifacts are
role-pinned, bounded, checksummed, private on creation and immutable at the
chosen path. `run_collective` schedules both model inferences on independent
blocking workers and exchanges typed latent/action messages. The model accepts/returns bounded typed working memory through a learned
recurrent projection. The `cogfabric-jev` command trains fixture candidates, loads/runs artifacts, and reports a measured
provider-free smoke benchmark.

## Not complete

- The Engine, client collective, workflow experts and direct configured role routes
  still contain LLM-backed cognitive call paths. The current native prototype
  does not yet replace those call sites; deployment must not claim the user
  requirement is complete.
- Native training examples are synthetic identity-label fixtures. They prove
  parameter updates and executable artifacts, not planning quality or transfer.
- The first model pair covers only a Jev+ executive action head and Jev-R action
  head. Typed working memory is returned per step but no durable Engine-owned
  memory lifecycle is integrated. Jev-R's Planner, Solver, Explorer, Critic, Verifier and Reflector, plus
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

The command `cargo run --locked --bin cogfabric-jev -- benchmark --cases 250
--epochs 300` trained two fixture models and completed 250 paired CPU inference
cases. It reported 98,899 microseconds training, 32,662 microseconds total paired
inference, 118 microseconds median case, 175 microseconds p95, 334 microseconds
maximum, 7,654.2 cases/second, and zero provider calls in this run. These figures
are specific to this machine/build and the tiny synthetic mechanism fixture;
they are not reasoning-quality, GPU, energy, or Jev-vs-LLM results.
