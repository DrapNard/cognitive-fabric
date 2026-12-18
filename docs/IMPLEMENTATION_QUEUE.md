# Cognitive Fabric v1.0 implementation queue

Last reviewed against `develop/v1.0` on 2026-12-18. This queue
prioritizes verifiable work toward the complete architecture; it does not narrow
the canonical scope in [ARCHITECTURE.md](ARCHITECTURE.md). Status details and
older evidence remain in [IMPLEMENTATION_MATRIX.md](IMPLEMENTATION_MATRIX.md).

## Priority 0 — Complete modality-aware native inputs and encoder lifecycle

**Status: Partial / Experimental.** `src/native_input.rs` accepts source code,
tokens, ASTs, IR, graphs, structured tool results, compiler diagnostics, patches
and binary payloads without routing through the Language Interface. Trained,
versioned modality encoder bundles load by exact modality and observation width;
the runtime batches inputs, caches content-addressed encodings, pins artifact
revisions per session, and retains bounded source bytes, provenance and latent
representations in SQLite. CPU training/inference and CUDA device selection are
implemented. The checked-in histogram-projection encoder is intentionally a
small trainable baseline, not a syntax-aware representation, and physical CUDA
execution has not been validated.

The paired session conditions a trainable byte decoder on Praxis/Noesis latent
states and encoded observations. It supports streamed UTF-8 text/code, JSON
schema constraints and schema-constrained tool proposals; durable decoder state
resumes after correlated client tool results. The authenticated
OpenAI-compatible `cogfabric-agent` route selects native processing for tools,
code and direct modality inputs, makes no external LLM call, and has no silent
provider fallback. The client remains responsible for executing proposed tools.

The one-step CPU training fixtures, checkpoint/artifact loading, targeted
regressions and same-session source → streamed code → constrained tool call →
tool result → continued generation test establish plumbing and recovery only.
Model competence, semantic preservation by byte-histogram encoders, physical
GPU behavior, and live OpenCode-client interoperability remain unestablished.
The optional Language Interface remains available for natural-language
interpretation and presentation; it is not required on this native route.

## Priority 1 — Connect Praxis executive routing to ordinary Engine tasks

**Status: Partial / Experimental.** Ordinary full-profile Engine routing now
accepts an explicitly loaded task-specific Praxis dispatcher candidate. Rust
provides a bounded 4×4 observation containing exact Solver/pair availability
and remaining calls; Praxis selects only `maze.solve`, the registered
Solver/Critic pair, or reject. Rust enforces task/schema/artifact pins, route
availability, capability grants, call/cycle ceilings and candidate stability.
Only the selected Noesis route executes, and the independent maze checker
controls verified completion. Server startup can load the exact operator-pinned
Praxis candidate together with a selected Solver or pair. The durable CPU
trainer, orphan checkpoint recovery and inactive registration exist. Other
Noesis roles do not yet participate in ordinary task orchestration.

The route decoder now masks unavailable routes while preserving learned score
ordering among feasible choices, and traces the raw proposal, mask and selected
route. Dispatcher and executor admission use the task mode's remaining calls
and cycles. A STANDARD-mode regression confirms a one-cycle mode cannot spend
that cycle on dispatch and then execute a Solver or pair over budget.

A separate graph-path Praxis dispatch contract now encodes bounded graph shape,
Rust-validated Solver/pair availability, and remaining call/cycle budget. Its
three-action decoder masks unavailable routes; artifact construction and
loading pin the new schema and dimensions. A durable training-job and
gap-bound Expert Requirement profile now pins the graph dispatcher trainer
identity, architecture, exact parameter count, update budget and CPU-only
execution, with Store regressions for drift and persistence. The CLI can build
a job from a strictly pinned report. A deterministic CPU trainer and
schema-bound artifact report now exist. Rust supervision applies the
configured memory and wall-time bounds, pins checkpoint recovery to the job,
runner and dataset, validates final report/artifact bytes, and successfully
completed an 8/4/4-example job. The result registered as an inactive
candidate. Its 25% same-runner agreement on four examples is wiring evidence,
not executor quality. Engine integration now routes full-profile graph tasks
through the selected graph dispatcher when a verified Solver or pair fits the
remaining call/cycle budget. The Engine computes availability, masks
unavailable actions, records exact Praxis/Noesis pins, and leaves compiled
shortest-path verification authoritative. It skips dispatch if the extra call
would leave no executor budget. Solver, pair, masked-route, skip and
low-budget-bypass regressions pass. A Store/Engine lifecycle integration
selects the exact graph dispatcher, loads its current selection, reloads a
replacement, rolls back, and checks pins on subsequent tasks with fixture
artifacts. A supervised external graph-path outcome evaluation has now run in
one disposable home with standalone Solver v2, pair Solver v1, Critic v1 and
graph Praxis v1 registry candidates. The ledger returned all four exact
ID/version pins through reopened `show` and `list`; the route scores remain
same-project outcomes, not competence evidence.

Trainer revision 0.1.1 now stratifies generated splits across all three actions
and reports support and accuracy per action. Preparation and supervisor checks
reject missing action coverage or inconsistent aggregate metrics; candidate
registration revalidates the stored metrics. Revision 0.1.0 remains supported
for pinned durable jobs. Focused tests pass, and the full v0.1.1 supervised
training and Engine run was validated in a disposable home: 32/8/8 examples,
64 CPU updates, candidate v3 and explicit scratch selection. The model chose
the available native Solver on a two-node task and completed verified; it
chose Solver/Critic on a 24-node task, whose output failed compiled shortest-
path verification. Held-out agreement was 3/8 with per-action counts 0/3,
3/3, and 0/2. This is wiring evidence, not useful dispatch quality. Prioritize
broader Engine lifecycle and concurrency coverage over miniature-model tuning.

When a graph Solver/Critic pair is loaded without a graph Praxis dispatcher,
Engine now records `path.executor.dispatch.v1` as an optional advisory gap and
continues pair execution. The same Engine regression creates an immutable
gap-bound Expert Requirement from that persisted event, without granting
permissions or starting training.

The graph-path schema now has a distinct Critic proposal input contract, and
`research/jev-lab/src/bin/noesis_graph_critic.rs` trains/reloads a separate
CPU artifact on deterministic route corruptions. Its optimizer checkpoint
resume pins trainer, architecture, seed, update count and split hashes; a
regression compares resumed with uninterrupted training. The bounded
32/8/8-graph smoke scored 24/32, exactly the always-revise baseline, and
rejected every valid held-out route. The durable graph Critic profile now
validates preparation, trainer and schema pins, 4x examples/update accounting,
resumable checkpoints, and completed artifact/report identity; explicit
registration creates an inactive `path.critic` candidate. A real 8/4/4-graph,
one-epoch job completed 32 CPU updates and registered with 16 held-out examples
at same-runner accuracy 0.75. This remains project-authored pipeline evidence,
not an independent quality result. A Linux crash-recovery test verifies the
exact orphan checkpoint is adopted only after the runner releases its lease and
the 3,200-update job completes. Schema 27 and CLI commands now provide a durable
graph Solver/Critic pair registry with exact role-artifact and contract pins,
operator selection, rollback and inspection. Linux CLI integration coverage
now trains and registers two Solver artifacts
and one Critic artifact, binds both pairs, selects the replacement and rolls
back to the exact prior selection. The server can load the current exact graph
pair binding at startup with explicit approval; a server integration test
starts this configuration and executes a trivial two-node graph task over HTTP
with fixture weights. The Engine now runs a selected graph pair through
Solver→Critic and permits one feedback Solver retry
under the original task's budgets, cancellation and resource admission. Its
unit integration test uses fixture weights and confirms message handoff and
compiled verification. The trained-artifact CLI lifecycle test now executes
the selected pair on a trivial two-node Engine task after rollback, then starts
the server with that exact trained selection and completes an authenticated
HTTP task. The trace confirms exact Solver/Critic and pair pins, Critic
execution, and compiled verification. This is integration evidence, not
learned route quality. Critic cancellation has a resource-release regression.
The Engine can now reload the current exact pair under operator approval and a
revision-checked SQLite transaction; the trained lifecycle test exercises
replacement and rollback reloads between tasks. A held-worker regression
swaps both in-memory registries during Solver inference and proves the active
task retains the original pair while later tasks use replacement and restored
registries. `graph_pair_sqlite_reload_during_inference_preserves_task_pins`
selects and reloads a replacement from SQLite while Solver inference is held,
checks that the active task retains the original Solver, Critic, pair-contract
and selection pins, verifies a later task sees the replacement, then rolls back
and reloads the original pair. `selection_revision_exhaustion_preserves_the_current_selection`
confirms the append-only selection ledger rejects revision 1,000,001 without
changing its latest selection. These pair lifecycle cases use fixture
artifacts and establish pinning and storage behavior, not learned quality.
Graph task startup snapshots the pair before reading standalone roles; a
mixed-registry test covers that transition window. Ordinary unpaired graph
tasks use the selected graph Praxis dispatcher when one is loaded and budget
permits; otherwise they continue to use the selected Solver and compiled
verifier.

A durable CPU job trained Praxis v2 from 512/128/128 generated
train/validation/test examples (5,120 updates); the same-runner held-out
dispatch accuracy was 126/128 (98.44%). The candidate stayed inactive until an
operator-selected pin in the isolated smoke database. With current selections
for this Praxis and an actual trained bidirectional Noesis pair, RESEARCH mode
completed an authenticated ordinary Engine task through Solver→Critic→Solver;
the independent `maze4x4/v1` checker verified `[0,1]` in 4 calls and 4 cycles.
With the actual selected standalone Solver, Praxis chose the Solver route, but
the checker rejected that Solver's proposal. Thus both selected routes are
connected through real artifacts, while standalone Solver competence remains
unproven. The authenticated Maze4x4 endpoint accepts an optional bounded mode;
its default FAST budget cannot fit a subsequent Noesis call, while RESEARCH
fits the demonstrated three-role pair. Same-runner dispatch scores are not
independent evidence.

Praxis report ingestion now recomputes the canonical 18-case snapshot digest
and each route decision from the exact inactive candidate artifact before
recording a caller-supplied report. The direct report-recording action remains
metadata-only. A separate operator-approved subprocess path now records
bounded local host-observed execution evidence for the exact evaluator and
report, but it does not provide trusted attestation. That path now ran against
the retained trained Praxis v2 artifact in a disposable registry copy, recorded
15/18 teacher matches and 18/18 feasible routes, and verified the persisted
receipt after reopen while the candidate remained inactive. The cases and
teacher remain project-authored.

The standalone evaluator now has `snapshot-moving-ai`, a bounded importer for
Moving AI room `.map` and `.map.scen` inputs. It records both source file hashes,
source URLs, ODbL attribution, benchmark citation and crop/encoding rules in the
snapshot. The importer takes local 4x4 windows around adjacent scenario
endpoints; `.`, `G`, and `S` are passable while `W` and other symbols are
blocked. Crops disconnected under the local cardinal-move contract are
skipped, and import fails if the requested count cannot be reached. Crops may
not preserve global connectivity, and the Moving AI diagonal path-cost field is
not used; local cardinal path lengths are recomputed by CGF. A smoke run on the
published `8room_000` inputs created 10 accepted cases with the default count
(snapshot SHA-256
`a4ee6bc7309e50bc1dd25923d96247d5de05edb9d7f033bee38b7855abc2910e`; map
SHA-256 `a4bb11d357f47295a07f2f57cd40fca4853fbe87dd476b9a53e3430739e07b99`;
scenario SHA-256
`b77e458a339a9edc7077181465fd57a821814b33b2308f2d0ad0246374c4c69f`). The
room map and scenario endpoints are externally sourced, while executor
availability and dispatch labels remain CGF-authored. Schema 29 now provides a
separate append-only ledger for externally sourced snapshots. Recording requires
the exact map and scenario bytes, verifies both declared hashes, replays all
outputs against the exact inactive artifact, and retains the snapshot, report,
and source files under bounded quotas. Records can be integrity-read and the
original source files restored to new private paths. This establishes byte/hash
consistency only; source origin and evaluator execution are still caller claims.

An independent code/format audit confirmed the format citation, ODbL attribution
and archive URL patterns. It found that Moving AI `S` cells are traversable,
`W` cells have directional terrain semantics, and locally disconnected crops
could skew the CGF complexity teacher. The importer now keeps `S` passable,
documents the simplified `W`-as-blocked mapping, and skips locally unreachable
cropped cases. This audit is not an independent evaluator or domain review;
dispatcher labels and availability remain CGF-authored.

The separate graph-path outcome evaluator is now present in
`research/jev-lab/src/noesis_graph_outcome_evaluation.rs` with an external
Moving AI map/scenario snapshot contract in
`research/jev-lab/src/noesis_graph_outcome_snapshot.rs`. It compares
Solver-only, Solver/Critic and Praxis-selected execution with the same per-route
32-call/64-cycle ceilings, charges Praxis dispatch to its route's budget, and
checks each result with a compiled BFS/edge/path verifier. It pins the source,
snapshot, model bundles, pair contract and evaluator binary hashes in a report.
Moving AI supplies only map topology and endpoints; route availability and
choice remain CGF-authored. CPU fixture coverage passes, and a real
`8room_000` import produced 10 graph cases (snapshot SHA-256
`043bd25fe1b76a8015b295f6ef4a516467a24b9ba04a19dc4ca1c7c32d4113d2`). The
evaluator sets `independent_evaluation=false` and grants no candidate
approval. An independent code review found and confirmed correction of a route
semantics mismatch: Engine resets Solver state per node and supplies the same
input peer message to every step. The evaluator now matches that behavior, has
a focused regression test, and accepts distinct standalone and pair Solver
artifacts. A corrected run on the frozen 10-case snapshot used standalone
Solver (seed 94421, 16 updates), pair Solver (seed 7101, 8 updates), Critic
(seed 7102, 32 updates), and Praxis (seed 19, 8 updates). Outcomes were 6/10
Solver-only, 5/10 Solver/Critic, and 6/10 Praxis dispatch; Praxis selected the
standalone Solver on every case. Aggregate calls/cycles were 45/45, 171/171
and 55/55, with every case within 32/64. Corrected report SHA-256:
`5342ae0aa449924be80fbf5ca174afcc4214097eecf81d8bcd46cdce438fec06`.
The earlier 4/10 report is superseded because it carried Solver state and
messages differently from Engine. Same-runner held-out scores remain weak
(standalone Solver 1/4, pair Solver 1/4, Critic 4/16, Praxis 1/4). These are
wiring and outcome-evaluation evidence, not competence results. The harness
invokes native artifacts directly and does not exercise Engine scheduling,
cancellation, Store traces or process recovery. This work is separate from the
Maze4x4 schema. Other Noesis roles still do not participate in ordinary Engine
orchestration.

The composite report now has a dedicated schema-38 provenance ledger because
single-candidate and Solver/Critic candidate evaluators cannot represent the
standalone Solver, pair Solver/Critic, and Praxis artifact set together. The
ledger retains exact report, snapshot, source map/scenario, pair contract, and
the four checked artifact bundles; it rechecks graph routes and aggregate
scores on read. CLI record/list/show/export and migrations from schemas 13 and
35 were exercised in disposable homes. Unique role/capability/artifact-digest
matches now add immutable candidate ID/version pins; multiple registry matches
leave that role explicitly unlinked. Unit coverage verifies exact-match,
ambiguity, and refusal to substitute the maze Praxis capability for the graph
dispatcher. Report `5342ae0a…438fec06` was recorded under
`37968516-e42f-4967-9b92-44db9dfa3193`; a changed aggregate was rejected and
export reproduced the exact report hash. The `run-graph-outcome-evaluation`
CLI executes a copied evaluator and exact pinned inputs under process limits,
then stores a checksummed host-observed receipt. After correcting the Praxis
capability pin to `path.executor.dispatch.v1`, a follow-up schema-38 run in one
home with two registered Solver versions, Critic and graph Praxis recorded
`9380c0db-c8d7-4536-a589-0d33b616cf7e`, report digest
`50adadf782898e2c34194853352750cbcce0466745b22c1acc53f0f28e988b6c`, and
candidate-pin digest
`fa39a07004d193fc69f82d9fff83f6425dbde7b88e22b0aaae6de6905fc4d3f8`. All four
IDs/versions roundtripped through reopened `show` and `list`; an altered pin
checksum failed closed on `show`. Process limits are not isolation or
attestation, the evaluation remains non-independent, and this ledger neither
selects nor promotes models.

An ordinary `/v1/tasks` Engine run was then executed from that same disposable
home with the selected graph Solver/Critic binding and graph Praxis loaded
under explicit server startup approval. The bounded `research` task completed
in two calls/two cycles. Its trace pins Praxis
`65944970-66a4-4b83-a0a2-b0a672a16a19` v1 at artifact digest
`dd6dbd94ff79bccf28856fa33b6f987222cc178dbfd2a592d46b0edd6d4c13cc`, and
records its `native_solver` dispatch to standalone Solver
`c48bef3a-9635-4262-aa72-0e9fe6967e8f` v2 at artifact digest
`637f7736507c54fc5aa8482e8f7f159d4ef946fd497f7fb2eaac1ca226244e1f`.
The compiled `shortest_path/v1` checker marked the result verified, and the
task persisted its evidence trace. The loaded Solver/Critic pair was not
invoked on this route, so the trace has no Critic pin; the outcome ledger
remained a report store and did not choose or activate these candidates.

**Next verifiable slice:** improve graph dispatch quality through better
training coverage or a revised observation contract only when the evidence
supports the change. Revision 0.1.1 now reports per-action support and
accuracy, and a real 32/8/8 CPU job completed 64 updates. Its held-out score
was 3/8 (Solver 0/3, pair 3/3, reject 0/2). The selected candidate executed a
verified two-node Solver task, then chose the pair on a 24-node task whose
Solver result the compiled checker rejected. These traces establish route
integration, not useful dispatch quality. Keep candidate activation explicit,
retain the compiled checker as authority, and avoid spending further effort on
same-runner agreement as a proxy for competence.
The durable pair
selection/reload path, revision exhaustion, active-task pinning, replacement
and rollback are covered with fixture artifacts; all calls remain under the
original task budgets and the compiled checker remains authoritative. The
held-inference case establishes runtime lifecycle behavior, not learned route
quality. The
[Moving AI Lab grid benchmarks](https://www.movingai.com/benchmarks/grids.html)
provide map topology and scenario endpoints in the [documented map/scenario
format](https://movingai.com/benchmarks/formats.html), under ODbL attribution;
they do not independently supply CGF's executor-availability or dispatch
labels. Improve standalone Solver performance without weakening the checker.
Keep candidate evaluation and approval provenance distinct from task
verification.

Evidence to advance: `crates/cogfabric-jev-model/src/praxis_task_schema.rs`,
`crates/cogfabric-jev-model/src/graph_path_schema.rs`,
`research/jev-lab/src/bin/noesis_graph_critic.rs`, `src/engine.rs`,
`src/store/training_jobs.rs`, `src/store/native_candidates.rs`,
`crates/cogfabric-server/tests/registered_pair_startup.rs`,
`crates/cogfabric-server/tests/graph_praxis_dispatch_lifecycle.rs`, and the
Praxis training/Engine-integration rows in the matrix.

## Priority 2 — Reproducible gap-to-expert evolution lifecycle

**Status: Partial / Experimental.** Recorded gaps, reviewed data preparation,
durable training jobs, trainer pins, checkpoints, inactive candidate
registration, evaluation provenance, explicit selection and later Engine use
exist in bounded profiles. The Solver and Solver/Critic maze paths now have
CPU-fixture gap-to-subsequent-task coverage. A larger durable Praxis dispatch
job also completed and registered an inactive candidate, then exercised
subsequent execution after an explicit pin in the isolated smoke registry. Its
held-out metric came from the same runner, not an independent evaluator.
Schema 28 now adds an immutable Expert Requirement ledger bound to an exact
capability-gap event and reviewed graph Solver/Critic preparation profile;
the ledger also accepts the exact Praxis maze-dispatch trainer profile, pinning
its compiled observation schema, trainer and architecture revisions, parameter
count and bounded CPU-only update budget. CLI coverage verifies the preparation
report, gap binding and runner gate. `training-job create-from-gap` creates one
job only after the pinned runner is installed. This is a bounded
requirement-to-job path, not a general Expert
Factory. The graph pair lifecycle integration now executes a real CPU Solver
job through the requirement path, registers it as an inactive candidate, then
uses it after explicit pair selection in Engine and the server. General gap
dispatch, automatic supervisor restart, other Praxis trainer profiles and
independent neural evaluation are still absent. A focused Noesis
recovery regression now holds an actual child on the inherited OS lease,
verifies that orphan recovery refuses
while it is live, then verifies adoption of the exact newer valid checkpoint
after it exits.

The continuous worker can now consume one operator-pinned version-2 training
profile (`--auto-training-profile` plus exact SHA-256) and provision
idempotent Expert Requirement jobs for recent matching gaps. It rechecks the
current gap event/checksum and relies on Store's reviewed-profile validation
and exact registered-runner gate. `--approve-training` remains required; no
training was run to validate this addition. A focused fixture verifies exact
gap binding, repeat-scan idempotence, and that no candidate is created. The
same option is available through `serve --continuous-evolution`. Dataset
preparation and profile choice remain operator supplied; evaluator, selection,
load and rollback gates remain separate. The profile-only provisioning path
rejects `JointDeveloperEpisodes` because those jobs require attached
repository-disjoint split bytes; developer-agent training still uses the
Store-backed episode assembler. That path now waits for a current unavailable
`developer.agent` gap, then binds the assembler's already-created, exact
repository-disjoint queued job to an immutable Expert Requirement. Store checks
the exact gap revision/checksum, job profile, stored split hashes, and exact
registered trainer before writing the immutable binding. The ordinary approved
training worker can then execute the job and register its candidate inactive.
The assembler idles while exact-gap training is queued/running or while its
candidate has no operator disposition, preventing repeated generations from
accumulating for the same unresolved gap. Focused Store/CLI fixtures verify the
binding retry, unresolved-work guard, and no-gap idle path; they do not execute
the trainer or demonstrate competence.

`tests/training_job_recovery_cli.rs`,
`tests/training_job_pair_recovery_cli.rs`, and
`tests/praxis_training_recovery_cli.rs` now cover manual CLI restart with real
CPU Solver, Solver/Critic pair, and supported Praxis outcome actor-critic
trainers. Each kills the supervisor after a valid optimizer checkpoint,
confirms a second CLI execution is denied while the orphan retains its lease,
then stops it and verifies exact checkpoint adoption, real training progress,
and durable checkpoint metadata after interruption. Pair and Praxis recovery
also check their training identity pins. These are Linux process-recovery
regressions; they do not prove automatic service restart, uninterrupted-run
equivalence, or neural quality.

The regressions also assert exactly one durable checkpoint event for each
adopted orphan checkpoint step and the final checkpoint persisted on
interruption. A Store regression injects an audit failure during checkpoint
recording: the job remains running with no checkpoint reference/event, the
exact immutable blob is retained, and retry records one event. Subprocess tests
are killed after publishing and syncing either the content-addressed checkpoint
file or both completion blobs, before their SQLite state transitions; the
parent verifies unchanged state, surviving exact blobs and successful retry
with exactly one transition event. Store subprocess tests also die just after
the queued-job start or cancellation transaction commits; reopening shows the
committed state and one audit event, and a stale retry cannot append a second.
Native candidate registration is idempotent on the exact completed-job pins. A
subprocess killed after either native Praxis or Solver/Critic pair registration
commits can be retried; it returns the same inactive candidate and retains one
registration event. Both registries reject retries if any pinned job or
artifact identity differs.

Praxis and Noesis CLI orphan recovery now share one bounded path and lease
implementation while retaining their separate checkpoint validators. Both
reject a symlinked `training-runs` root and per-job run directory before
acquiring the lease or changing durable job state; a focused regression proves
the root-symlink denial leaves state and audit events unchanged.

A distinct directed graph-path Solver contract now shares the existing `path:`
criterion language and independent shortest-path verifier. It pins a 64-node
action vocabulary, directed adjacency features, masked legal route decoding,
fixed recurrent dimensions and multi-label shortest-successor targets. The
Maze4x4 schema remains unchanged. A dedicated deterministic CPU runner now
prepares exactly disjoint splits, trains the native Solver, exports and reloads
the task-schema artifact, and runs its graph decoder on held-out graphs. The
runner supports optimizer checkpoint resume and exact dataset pins. The durable
CLI now creates graph jobs from strict preparation reports, validates the
registered runner descriptor, resumes graph checkpoints and verifies the
finished report and artifact under the shared SQLite supervisor lifecycle. A
real 8/4/4-graph, 16-update job completed and recorded a same-runner score of
1/4 shortest paths. This is evidence for the training/job pipeline only.

Completed graph jobs now bind to an inactive candidate with graph-specific
artifact and evaluation provenance. The candidate is discoverable in the
Expert Network catalog and can be selected explicitly from a recorded
`path.solve` gap without granting task permissions. A schema-pinned Engine
route now charges each source-node inference to the original task's call/cycle
budget, uses task-local `noesis:path.solve` authorization, pins the selected
artifact and selection, and delegates acceptance to the compiled shortest-path
checker.

A real end-to-end run registered the actual completed job artifact, selected
it, loaded that selection in `cogfabric-server`, and completed an authenticated
one-edge `path:` request in RESEARCH mode (1 call, 1 cycle). The result verifies
the lifecycle bridge only; the tiny task and 1/4 held-out score do not establish
learned graph-path competence. A fixture-based Engine regression additionally
covers an unreachable graph and call-budget exhaustion without BFS fallback.
Further Engine regressions cover successful shared resource-pool admission and
lease release, cancellation while waiting behind an occupied native resource
lease, and wall-clock exhaustion in that same queued state. A worker-ownership
regression also proves detached cleanup retains the local slot and resource
lease until compute exits. A route-specific active-inference cancellation test
now gates the real worker, verifies the task returns cancelled while the local
slot and dispatched resource lease remain retained, swaps the loaded map to a
second candidate and back, and checks the in-flight task's exact original
candidate/version/artifact pin before releasing the worker. A durable graph-path
integration test also selects and reloads a second candidate during held
version-1 inference, proves later tasks use version 2, appends an authorized
rollback selection, reloads version 1, and proves later tasks use that pin.

**Next verifiable slice:** broaden the selected native expert route beyond the
graph Solver, with an explicit versioned task schema, exact artifact pins,
resource admission, independent verification, and in-flight replacement and
rollback coverage across task families. The graph route now has map-level
and durable selection-driven in-flight pin, replacement and rollback coverage;
other task families and expert roles still need lifecycle coverage.
Do not relabel Maze4x4 artifacts or let registration imply activation. Do not
add automatic restart unless its ownership and operator gates are enforceable.
Other Praxis trainer profiles remain unsupported.

Evidence to advance: `src/training_supervisor.rs`,
`src/store/training_jobs.rs`, `src/main.rs`, `research/jev-lab/`, and the
training/evolution sections in the matrix.

## Priority 3 — Executable Expert Network and capability routing

**Status: Partial.** `src/registry.rs` versions reviewed manifests and manages
dependency-aware lifecycle. Native model candidates, skills, providers, tools
and MCP/client-owned capabilities still have distinct execution and discovery
paths; arbitrary executable experts are not generally loaded or dispatched.
`skill-lookup` exposes read-only, bounded options for the exact `maze.solve`
and `path.solve` Solver schemas with candidate version, architecture and
artifact pins. The catalog marks them non-executable; it does not infer process
load state, and selection, operator load and task authorization remain
separate.

Selected native experts now have task-specific Engine routes across Maze4x4,
directed graph paths, and ordered 6×6 waypoint mazes. Graph execution includes
Solver, Critic, Explorer and Verifier roles; waypoint execution includes
Planner and optional Reflector. Routes pin exact artifact and selection
identities and retain compiled task-family verification. These explicit
adapters do not yet form a general Expert Network provider: discovery,
capability schemas, lifecycle and execution remain task-specific.

The capability-scoped Noesis LRU enforces both its 32-entry ceiling and
`Config::native_noesis_expert_weight_budget_bytes` (512 MiB by default) using
manifest parameter count × four bytes. It rejects a selected expert larger than
the configured budget and evicts least-recently-used entries to admit a fitting
expert. Eviction also removes an exact matching compatibility role alias.
Live task snapshots hold exact candidate/version/artifact leases, so evicted
weights remain in admission totals until the final lease drops; new loads are
denied when those retained weights would exceed the budget. The authenticated
residency view reports active snapshot count and estimated weight. Focused
config, cache, active-lease, same-role multi-capability and stale-selection
tests pass, including snapshot retention after caller cancellation during
detached inference. This remains estimated host-weight accounting only; it is not a
physical RSS/VRAM cap, and the paired Solver/Critic registry has a separate
lifetime.
Authenticated `/v1/native-models/residency` also exposes this cache's entry
count, estimated weight bytes and configured budget.

**Next verifiable slice:** define a versioned native expert binding for
additional task families and test in-flight version pinning, replacement and
rollback. Catalog presence alone must never authorize execution.

The continuous worker can now compare one inactive developer candidate per
tick with an operator-pinned external evaluator and held-out suite. Both
`evolution continuous-worker` and `serve --continuous-evolution` require the
exact candidate baseline, evaluator/dataset/manifest SHA-256 pins, and a
separate evaluation approval. The worker privately stages inputs, invokes the
existing bounded process runner, and persists the immutable comparison
receipt together with content-addressed, immutable copies of the exact suite
dataset and manifest; `native-candidate joint-developer-evaluation-suite`
exports verified retained bytes. Exact matching receipts and input objects are reused after retries. This does not
select or load candidates. Evaluator/suite provenance is still caller supplied,
receipts keep `independent_evaluation=false`, and automatic selection,
hot-swap, rollback, and measurable competence gains remain open. The evaluator
still runs with operator OS permissions; its wall/CPU/address-space/file bounds
are not an OS filesystem or network sandbox.
An additional explicit `--dispose-failed-joint-developer-candidate` switch can
reject never-selected failures or retire previously selected, no-longer-current
artifacts after recording the failed receipt. This makes later generations
eligible while preserving the operator gate; it does not automatically choose
or load a candidate.
Durable suite inputs are bounded to 64 MB for dataset bytes, 16 MB for
manifest bytes, and 128 MB total retained objects; report-only CLI receipts do
not include input snapshots.

Evidence to advance: `src/registry.rs`, `src/gaps.rs`,
`src/store/native_candidates.rs`, `src/store/noesis_pair_candidates.rs`, and
`src/security.rs`.

## Priority 4 — Independent native-model evaluation and promotion controls

**Status: Partial.** Separate evaluator programs and immutable report ledgers
exist for bounded Noesis paths; a fixed 18-case Praxis dispatcher evaluator and
schema-24 immutable report ledger now cover the task-specific Praxis artifact.
Praxis reports separate route-teacher agreement from feasibility and keep
`independent_evaluation=false`. Evaluator binaries and reports remain
operator-supplied without trusted execution attestation; the cases and teacher
are project-authored synthetic fixtures and do not establish neural safety or
general competence. Sensitive neural promotion remains gated.

The operator-approved `native-candidate run-praxis-evaluation` path copies the
supplied evaluator into a private temporary directory, invokes its fixed
snapshot and evaluation commands without a shell, enforces 30-second per-
process wall and CPU limits, a 1 GiB address-space cap, bounded output/file
sizes, kills the evaluator process group on timeout, and stores an immutable
receipt bound to exact evaluator, candidate artifact, snapshot and report
hashes. This is local host-observed execution evidence only: the evaluator
still runs with the operator's OS permissions, no filesystem/network sandbox
or trusted execution attestation is claimed, and the direct report-recording
path remains metadata-only. Rust still replays all 18 candidate outputs before
recording; candidate activation remains separate.

**Next verifiable slice:** introduce an externally reviewed snapshot source.
The recorded 15/18 result on one 18-case synthetic snapshot validates the
evaluator path only. Independent authorship, trusted execution, safety and
general competence remain open; a separate executable alone does not solve
them.

Evidence to advance: `research/jev-lab/src/bin/noesis_pair_evaluator.rs`,
`src/store/noesis_pair_candidates.rs`, `src/evaluation.rs`, and the security and
candidate-evaluation rows in the matrix.

## Priority 5 — Persistent memory retrieval and task continuity

**Status: Partial.** Durable task/event state, bounded checkpoints, hash-only
episodes, and operator-authored episode-backed project facts are implemented.
Episode lessons enter Engine context only through the exact explicitly selected
project profile as untrusted claims. A separate bounded lexical search now
retrieves published claims across caller-supplied profile versions and returns
their evidence metadata. A six-case project-authored retrieval fixture reports
precision@3 1.000 and recall@3 0.667; it demonstrates one expected miss on
alternate wording and does not provide external relevance review. Automatic
lesson extraction, semantic/vector retrieval, portable checkpoint continuation
and broader recovery remain incomplete.

An adversarial Engine regression now pins a valid project-memory record whose
claim says maze verification already passed and asks for shell capability. The
claim is present only in the explicitly selected untrusted memory snapshot;
Rust grants only `maze.solve`, and the independent checker rejects the native
proposal. This exercises the trust boundary against actual native execution,
though it does not establish that every task family or every policy path is
memory-independent.

Engine task construction now resolves the immutable project profile, latest
memory revision, and referenced episode revocations inside one SQLite read
transaction. The memory projection and task trace pin use those exact returned
values. A two-connection WAL regression commits a revocation between the first
snapshot read and memory resolution; the task-context view retains the complete
pre-revocation state, and a later view observes the revocation.

Active episode retrieval now recomputes the original task's status, mode,
objective, result, and bounded event-evidence digest. Only the exact human-CLI
episode publish/revoke markers are excluded from that digest because they are
added after the original snapshot; any other post-publication task change makes
the active episode fail closed in search, show, and project-memory retrieval.
Revoked records remain inspectable and are excluded from lesson context without
requiring their source tasks to remain unchanged. Mutation and privacy
regressions cover changed event evidence and result text.

Schema 25 adds an append-only lesson proposal ledger. An operator can propose a
typed revision that cites at least one explicitly selected active terminal
episode; the proposal retains only episode IDs, status/mode and hashes, not raw
task content. A separate human review records one approve/reject decision, and
publication is a further explicit command that rechecks the exact project
profile and every source episode in one immediate SQLite transaction. Proposed
and approved records remain absent from task context until publication. CLI and
store regressions cover rejection, stale/revoked evidence, immutable decisions,
privacy, migration and the separate publication gate.

**Next verifiable slice:** have a reviewer who did not implement lexical
matching label a broader held-out query set, including alternate wording,
non-matches, cross-profile leakage, revoked evidence and stale episode sources.
Report precision/recall at bounded cutoffs and keep those retrieval metrics
separate from claim truth, verification and neural safety. Then evaluate whether
a bounded BM25 or document index materially improves coverage before wiring any
automatic task-time retrieval.

Evidence to advance: `src/episodic_memory.rs`, `src/project_memory/`,
`src/agent/sessions.rs`, and the persistent-memory/recovery matrix rows.

## Priority 6 — Aggregate resource, residency and device enforcement

**Status: Partial.** Rust enforces task budgets, queues, cancellation and
declared resource profiles; GPU observation is optional. `resource_admission`
supports bounded immutable resident declarations: configured pool admission
charges the aggregate host/device footprint once per backbone, rejects working
allocations that exceed the remainder, and pins the declaration digest into
resource intents. Tests cover invalid/stale live catalogs, shared consumers,
concurrent dispatch pressure, cancellation/quarantine accounting and CPU-only
operation. Managed native load and release use durable exact-inventory receipts,
unknown-outcome quarantine, crash recovery gates, explicit reconciliation, and
provider mutation exclusion while a task resource pool is live. Config-aware
load paths preflight every endpoint/model against the resident catalog before
provider contact. The pool reservation remains a static operator declaration.
New format-3 managed receipts pin the canonical resident-catalog digest, the
matching target's declared host/device allocation and its canonical
endpoint/model. Load, release, first-use reuse and restored on-demand tasks
carry or validate that exact binding; older receipt versions remain readable
when no reservation is configured. This does not change pool allocation or
measure provider memory. Physical GPU memory
enforcement, model-load cost and process-isolated inference remain
unestablished. Durable Noesis/Praxis training profiles are currently CPU-only
and bounded by host process limits.

Configured pool restart and restoration-probe coverage now verifies that the
resident base is initialized once per replacement pool and working allocations
are added and released against that same base. The ordinary task lifecycle also
reuses a format-3 receipt, denies a changed catalog before inference, and
releases the receipt after database reopen. That Engine task reaches a Language
Interface clarification response; successful Noesis task completion still
requires the separate native cognitive execution path.

The previously proposed conventional-provider continuation is not a valid
Noesis execution path: resource adapters reconstruct the deny-by-default
reasoning policy, which grants provider-backed LLM generation only to the
Language Interface. Tests must not bypass that boundary to make a mock Noesis
continuation appear successful. The native Jev inference path now has a durable
coupled Praxis–Noesis checkpoint. Schema 39 pins both exact loaded artifacts and
native selection revisions; one immediate transaction claims a
revision-fenced cycle, and another atomically commits both recurrent states and
bidirectional messages. A reopened Store resumes from the committed state
without provider calls. Cancellation preserves the last completed checkpoint
and marks the session interrupted; recovery requires explicit operator
confirmation that no external effect occurred. The Engine integration also
closes a session and verifies stale worker fencing. Authenticated server routes
now create, inspect, step, recover and close these sessions. The step accepts
bounded per-entity Noesis observations and a relation mask, uses the loaded
artifact and selection pins, and runs under server admission, Engine local
concurrency, and configured native resource admission. An Engine claim guard
interrupts an uncommitted revision if the caller drops the future; HTTP
disconnect and server shutdown signal cancellation while the owned task waits
for both native workers before releasing the cycle's lease.

**Next verifiable slice:** add cross-process session ownership so a crashed
runner can be distinguished from a live one before recovery. Test configured
resource-pool accounting, disconnect/shutdown cancellation, concurrent server
processes and crash/reopen recovery. Current HTTP recovery serializes against
steps in the same server process, but a bearer token does not establish process
liveness or actor-level ownership across processes. Keep declared host-memory
accounting distinct from measured or enforced physical memory. This is a local
experimental cognitive path; it does not make conventional provider-backed
Noesis calls permissible.

Evidence to advance: `src/resource_scheduler/{resident,admission,configured}.rs`,
`src/residency/managed.rs`, `src/residency/lifecycle.rs`, `src/gpu/`,
`src/config.rs`, and the resource-enforcement matrix rows.

## Priority 7 — Full release audit

**Status: Open.** The current root workspace all-target checks pass on the latest
recorded run. On 2026-12-14, the isolated `research/jev-lab` workspace passed
format, all-target check, strict all-target Clippy and all-target tests. The
pinned FlatBuffers compiler was built from the exact source revision in
`scripts/build-flatc.sh`; `FLATC=... cargo check --all-targets` confirmed the
generated bindings match the reviewed bundle, and both `protocol_bundle` tests
passed. This is not the complete release gate: CLI/service end-to-end workflows,
migration compatibility beyond existing fixtures, live backend behavior,
security negatives, hardware limits and reproducible comparative evaluation
still need final-source verification.

**Completion evidence:** run every mandatory command and architecture-specific
verification on the final source; inspect actual workflows and migration
fixtures; report passed, failed, ignored and unavailable checks precisely. Do not
mark v1.0 complete while any required evidence is missing.
