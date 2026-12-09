# Rust baseline quality review

### Replaceable executive escalation policy — 2026-10-16

`src/escalation.rs` introduces a trusted versioned `EscalationPolicy` installed
through `Engine::with_escalation_policy`. After hard resource admission, typed
hash/metadata requests can allow or decline a revised solver or an unverified
critic/reflection/solver sequence. A policy cannot grant tools, raise limits or
change evidence. Future independent verification must fit the tool allowance
before another rejected-answer solver is bought. No new model, external probe or
always-resident inference backend is introduced.

Reasoning snapshots identity and audits intent before callbacks and validated
metadata decisions before extra inference. Store reentry is lock-free; failures
and invalid decisions fail closed. Independent success, repeated-answer stopping
and baseline profile isolation precede custom policy use. Recovery refuses
unavailable custom or altered/spoofed policy snapshots; matching built-in and
legacy built-in tasks remain eligible under normal admission. Native callbacks
are trusted, nonblocking host code, not sandboxed or implementation-attested.
See `docs/ESCALATION.md`, `src/engine.rs`, `src/reasoning.rs` and recovery tests.
Praxis remains Partial: measured utility, custom-policy restoration and general
resource scheduling are not established by this interface.

Verification: 551 workspace tests (490 library including server, 61 integration),
formatting, workspace all-target check and warnings-denied Clippy passed with
`FLATC` unset. Seven new regressions cover policy and recovery boundaries. Early
test-fixture corrections supplied the proper Store search argument, used explicit
non-demo inference status, and isolated checker budget from Full-profile retrieval.
Production permission checks and acceptance thresholds were not weakened.
Prior source `4974acb` and installation-evidence source `ad00a3e` passed hosted CI;
this new feature is not yet hosted/optimized-install/live-model verified.

### Capacity-aware admission to module routes — 2026-10-16

New inference and arithmetic/SQL pins exclude modules whose bounded queue is
observed full. Among candidates with room, operator rank still dominates sampled
queued/processing load and ID breaks ties. A shared queue-pressure sampler reads
available slots once per candidate; selection never reserves a slot. Existing
pins retain their exact module/version: inference still rejects a full queue,
while tools retain deadline-bounded waiting. No dispatch is replayed or refunded.

Regressions fill four buffered slots behind a gated active call, select an approved
higher-rank alternative for new pins, refuse selection when all available routes
are full, and restore preferred routing after draining. Both arithmetic and SQL
are exercised, including cancelled waiting on an old handle. Existing rank,
pin, failure, permission and callback-lock tests remain. This advances local
scheduling; it does not establish global provider/GPU capacity, fairness or a
general module scheduler. The first tool test incorrectly waited for the full
30-second dispatch deadline; it was corrected to observe/cancel the existing wait
without changing production backpressure or limits.

Verification: 544 workspace tests (483 library including server, 61 integration),
formatting, all-target workspace check and warnings-denied Clippy passed with
`FLATC` unset. Sources: `src/fabric.rs`, `src/fabric/tools.rs`; regressions:
`src/fabric/tests.rs` and tool tests. Previously installed `df4cf05` evidence remains
source-scoped; this new routing source is not installed/live-model proven yet.

Installed verification (2026-10-16): exact source
`df4cf052d0b8724a59225712153e4e92999f5ac1` installed optimized CLI and HTTP
packages offline with locked cached dependencies, `FLATC` unset and Rust/Cargo
1.97.1. Cargo reported 1m16s and 56.03s builds. Both installed smoke scripts passed;
all seven recovery integration tests also passed against the installed CLI and
its same-image workers, including the three revision phases and their SIGINT
cases. The harness was compiled from the same source. Source/binary/script/test
hashes, log hashes and scope are frozen in
`evaluation/results/installed-revision-recovery-smoke.json`. Local CLI evidence:
`/tmp/cogfabric-installed-smoke.Bs2Evu`; HTTP:
`/tmp/cogfabric-installed-http.EAG94w`.

CLI SHA-256: `a2739bc85fb27f3900c1e81d8a63b40bc410f05c69b650344584428ebae01ab8`;
HTTP: `ca5b88d19413dce8b314e8afd79bdb7ee16c8fd3b02dfc2ae28e277d4e817b51`.
Prior runtime `72c439c` passed hosted run `38827787867`; exact installed source's
run `38828049329` was still running when checked. This is cached current-host,
fixture-inference installation evidence, not clean-OS/GPU/model-quality proof or
release approval. Mandatory checks and 542 tests passed before installation;
only evidence/documentation changed afterward.

### CLI and managed-worker revision recovery — 2026-10-16

`tests/resume_worker.rs` now exercises approved `recover-revision-result`, read-only
preview and resume through actual CLI processes for saved solver, critic and
reflector phases. Each phase starts exactly one bounded same-image inference
worker, preserves original `reasoning_effort=none` despite changed current settings,
performs only missing calls, and reaps its child. Successful outcomes remain
unverified with five total calls / 1280 reserved outputs. Three SIGINT cases retain
one unknown result and all charged reservations, close the fixture connection,
reap the child and leave no unfinished worker audit session. No provider/GPU stop
or live-model quality is established by a loopback fixture.

The suite can target an explicitly installed executable via
`COGFABRIC_TEST_INSTALLED_BINARY=/absolute/path/to/cogfabric cargo test --test resume_worker`.
The override applies only to integration-test process launches, requires an
existing absolute file, and adds no production setting or authority. Earlier
Core-only revision evidence is now supplemented with real CLI/worker coverage.

Verification: all 542 workspace tests (481 library including server, 61
integration), formatting, all-target workspace checking and warnings-denied Clippy
passed with `FLATC` unset. The first test build referenced a private role allowlist;
the fixture was corrected to explicit known role names without changing visibility.
Optimized installation verification is the next separate evidence step.

### Recover a recorded whole-goal solver before critique — 2026-10-16

Approved `recover-revision-result` now reconciles a recorded cycle-positive solver
answer into `ready_critic` for unstructured DEEP/RESEARCH tasks. Normal admission
checks original snapshots, stopping hash, schedules, same-boot deadline and enough
remaining capacity for critic/reflection/revised solver (three calls and 640
reserved outputs, plus bounded prompts). No prior inference or cycle is replayed.
The answer remains unverified; a non-admitting or invalid critic stops with the
saved answer and only one new critic charge. An admitting critic proceeds through
the missing reflection and solver under original limits.

HTTP regressions cover the three-call path (five total / 1280 reserved outputs)
and both critic stop cases (three total / 768 reserved outputs). Additional tests
cover exact call/output/input budget refusals without writes, and another crash
after a recovered critic: a recorded result can form `ready_reflector`, whereas
an absent result retains unknown outcome and denies recovery. Other-boot,
unknown inference outcomes, and arbitrary backend/subtask recovery remain partial.

Verification: 540 workspace tests (481 library including server, 59 integration),
formatting, all-target workspace check and warnings-denied Clippy passed with
`FLATC` unset. Initial stop-test failure was an incorrect trace-field lookup;
assertions now read the persisted nested task answer and pass for both stop cases.
Hosted run `38827055986` passed for prior source `71f5e1f`; run `38827410095`
for `44706cd` was still running when checked. New source is not yet hosted-proven;
no new optimized installation or live-model claim is made.

### Continue after a recorded critic — 2026-10-16

`recover-revision-result --human-approve` now also reconciles a completed
same-cycle solver/critic pair into `ready_reflector`. Strict critique content
must match the checkpoint. Continuation revalidates that pair and reserves no
new allowance: at least two original calls, 512 output tokens and bounded prompt
capacity must remain for reflection plus a revised solver. Original settings,
module/model pins, stopping hash, schedule and aging same-boot deadline still
apply. Resume invokes only the missing reflector and solver; no prior inference
is replayed and the outcome remains unverified.

Tests cover actual HTTP (two new calls, five total / 1280 reserved outputs),
insufficient call/output/input allowance, changed critique reason, and a second
crash after recovered reflection. A recorded reflection can form `ready_solver`;
a reserved reflection without its result still fails closed without writes.
This extends the completed-reflection path; arbitrary within-cycle positions,
unknown provider outcomes and other-boot recovery remain incomplete.

Verification: 536 workspace tests (477 library including server, 59 integration),
formatting, all-target workspace checking and warnings-denied Clippy passed with
`FLATC` unset. The previous runtime's hosted run `38827055986` was still running
when checked; no new hosted success, installation or live-model claim is made.

### Reconcile a recorded revision handoff — 2026-10-16

`recover-revision-result TASK --human-approve` links a fully recorded same-cycle
solver/critic/reflector sequence to the next solver boundary without inference
replay. The prior boundary, consecutive calls, strict admitting critique and
original stopping-state hash are checked. Normal continuation admission validates
all original snapshots, remaining budget and same-boot deadline before committing
the new boundary and operator audit together. Missing, altered or unresolved
results, non-admitting critiques, live leases and terminal tasks fail closed.
Structured independently checkable objectives retain their separate result path.

The report omits answer/strategy text and claims no verification or resume grant.
Actual local HTTP continuation uses the recorded reflection with exactly one new
solver call, five total calls and 1280 reserved outputs. The answer stays
unverified. CLI denial precedes state initialization; audit-write failure rolls
back the boundary. The first broad test pass exposed missing original stopping
hash validation; that check was added before final verification. General unknown
provider outcomes, recovery after only a critic, and other-boot/consumed-cycle
positions remain unsupported. No permission, call, deadline or cycle is renewed.

Verification: all 533 workspace tests (474 library including server, 59
integration), formatting, workspace all-target checking and warnings-denied Clippy
passed with `FLATC` unset. The preceding graph commit's hosted run `38826523808`
failed the existing paused-clock idle-worker/socket test; test-only commit
`5c41eed` resumes real time after simulated idle, preserving production limits.
The focused idle test and full suite were rerun with that fix. Hosted verification
of the new source remains pending; no fresh live-model or installation claim.

### Recover interrupted graph initialization — 2026-10-16

Approved `resume-task` now initializes missing pending nodes after a saved planner
result and graph, including a partially persisted initialization. Preview reports
`initial_nodes_to_record` and leaves state untouched. Admission still validates
original model/module/context/settings, charged planner identity, committed
schedule, same-boot deadline and remaining budgets. Missing nodes alongside any
advanced node state remain rejected. Missing transitions and the continuation
start commit in one lease-protected transaction before worker/backend setup.

Regression coverage includes no-approval refusal, read-only preview, write failure
after an earlier initialization write (full rollback), missing state after prior
execution, and actual local HTTP continuation of both crash windows with custom
schedule. Exactly three new solver calls finish the task; the original planner is
not replayed and total reservations stay four calls / 1024 output tokens. No
permissions, deadline or resource allowance is renewed. Unknown provider outcomes,
other-boot continuation and general consumed-cycle recovery remain incomplete.

Verification: all 529 workspace tests (471 library including server, 58
integration), `cargo fmt --all -- --check`, workspace all-target check and Clippy
with warnings denied passed with `FLATC` unset. Checks used locked cached
worktree dependencies; no new live-model or installed-binary result is claimed.

### Include executing arithmetic and SQL work in routing — 2026-10-16

Equal-rank tool candidates now compare buffered requests plus the one currently
executing request before the deterministic ID tie-break. A drop guard clears the
processing observation on completion, cancellation, errors, shutdown and worker
unwinding. Both arithmetic and SQL regressions verify empty-buffer busy routing,
unchanged old handles, cancellation/completion cleanup and return to the original
tie-break; existing rank-priority/queued-load tests remain. Worker-panic tests also
assert cleanup. All 527 workspace tests (469 library including server, 58
integration), formatting, all-target checking and warnings-denied Clippy pass with
`FLATC` unset. No protocol, permission or queue ceiling changed. This is local
sampled scheduling, not reserved capacity, provider/GPU occupancy or a general
module scheduler. Previous installed and live evidence remains source-scoped.

Installed-source verification (2026-10-16): exact source
`c31862da63d1942368c8e89895b0373b932b6cd3` installed both packages using
`env -u FLATC cargo install --offline --locked --path ... --root ...` on Rust/Cargo
1.97.1 with cached dependencies (CLI 1m06s; server 0.18s). Both
`scripts/installed-smoke.sh` and `scripts/installed-http-smoke.sh` passed, covering
31 security probes with 25 expected denials, typed arithmetic/SQL workers,
authenticated discovery, origin denial and graceful shutdown. This is host-local
installation evidence, not a clean-OS, live-inference or neural-safety result.
Local evidence: `/tmp/cogfabric-installed-smoke.U0YhfW` and
`/tmp/cogfabric-installed-http.txml5X`. Binary SHA-256: CLI
`8a2df20464aa57587c15cf26ee653cf7209b6afdef24bdaf4e117b303d39a678`;
HTTP server `5a3622404b7aba8c11155175da1ff85d0bf9a001e15a317fda1cc5abbd16814e`.
Script SHA-256: CLI
`986680949b8f901e6ac804cba15547daf33389e8eb1d989d47ea66b8960530ae`;
HTTP `950ff16da845b970466e5af0b335dde9733e457760b4b81a65cc4dfc81976723`.
Hosted CI run `38825885917` was still in progress when this evidence was recorded.

License metadata regression repair (2026-10-16): the GPL-3.0-only update
exposed a compatibility test that used a mutable current example as historical
input. The original checker manifest is now frozen in `tests/fixtures/`; its
existing canonical SHA-256 assertion remains unchanged. Current examples validate
against package license metadata, and the reference-candidate test verifies both
manifest hashes while retaining quarantine and denied-promotion checks. All 526
workspace tests, formatting, all-target checking and warnings-denied Clippy passed
locally with `FLATC` unset. No runtime policy or release gate changed.

Current local runtime passes 551 Rust tests (490 library including the server,
61 integration), formatting, workspace all-target checking and Clippy with warnings
denied. The separate Wasm experiment passes 24 tests with the optional Core audit
bridge. Default builds use reviewed bundled FlatBuffers 25.12.19 sources without
an installed compiler. `RELEASE_AUDIT.md` records the current acceptance review;
installation and live reports identify their actual source revisions. Earlier
counts and paths below are historical milestones, not current readiness claims.

Prior installed-source verification: exact source `e1f3ffd` installed optimized
CLI and HTTP packages with cached locked dependencies and `FLATC` unset. Both
reproducible offline scripts passed, including 31 security probes with 25 expected
denials. Build/check/fmt/clippy and 508 tests passed. The first test run detected
the old CLI fixture count (24); updating it to assert 31 and the specific new
permission outcomes resolved the failure, and the full suite then passed. This
changes diagnostic coverage; it does not add model execution permission.
See `INSTALLATION_VALIDATION.md` for binary/script hashes and scope. Real debug
Qwen inference also succeeded once and remained unverified. Independent held-out
studies and ownership-aware native switching remain incomplete.

## Historical verification milestones

Worker image consistency verified on 2026-10-13: formatting, all-target check,
Clippy with warnings denied and all-target tests passed (343 library plus 22
integration tests). The Linux real-service regression replaces the service's
executable pathname, then verifies arithmetic, SQL and inference workers launch,
return results and are reaped normally. Installed-binary service smoke checks
passed with evidence at `/tmp/cogfabric-installed-smoke.3JRE9S`; these are local
temporary artifacts, not committed evidence. Compiler: flatc 25.12.19; isolated
Cargo target: `/tmp/cogfabric-baseline-contract-target-20261013`. No new live-model
quality, GPU performance or cross-platform pinning claim follows from these tests.

Verified locally on 2026-10-10 using rustc/cargo 1.97.1 and flatc 25.12.19,
compiled from upstream tag v25.12.19 (commit
7e163021e59cca4f8e1e35a7c828b5c6b7915953). The Rust crate is pinned to the same
version. Set `FLATC` to an absolute compiler path when it is outside PATH.

- `cargo fmt --all -- --check`: initially failed; source formatted.
- `cargo check --workspace --all-targets --offline`: passed after fixing
  generated API usage, the crate-level alloc import and a query lifetime.
- `cargo test --workspace --all-targets --offline`: 14 passed.
- `cargo clippy --workspace --all-targets --offline -- -D warnings`: passed.
- `cargo run --offline -- --home /tmp/cogfabric-audit-state self-test`: passed
  arithmetic and FlatBuffers round trip.

Cargo commands requiring generation used
`FLATC=/tmp/cogfabric-flatbuffers/build/flatc`. Dependencies were downloaded
with `cargo fetch`; Cargo.lock records the resolution. No live-model quality,
GPU behavior, socket integration, cancellation, migrations or rollback is
established by these checks. The release remains alpha.

## Inference boundary verification

The suite now has 17 passing tests, including a real loopback HTTP fixture for
compatible responses, redirects, oversized declared responses and oversized
bodies without a content length. Endpoint tests cover IPv4, IPv6, localhost,
remote hosts, credentials, query strings and fragments. Loopback binds are
blocked by the default execution sandbox, so the full suite was rerun with
socket permission; fixture setup fails explicitly when binding is unavailable.
This is protocol testing, not live-model inference validation.

## RAG lifecycle and migration verification

All 19 tests pass, including migration from the unversioned schema, reopen
idempotence, future-schema rejection, approved-version retrieval selection,
operator approval, unauthorized rollback, candidate and tampered-snapshot denial,
transactional audit counts and rollback durability. Formatting, workspace check
and Clippy with warnings denied pass. Full tests use local socket permission.

## Socket lifecycle verification

All 23 tests pass with socket access, including a real Unix socket round trip,
0600 permissions, existing-socket preservation, malformed lengths, interruption
of incomplete frames, cancellation during stalled HTTP on disconnect/shutdown,
and persistence before any tool runs on immediate cancellation. Formatting,
workspace check and Clippy pass. No inference-quality claims follow from fixtures.

## Bounded recursive reasoning verification

All 30 tests pass after adding scripted actual revision order, stagnant-answer
stopping, malformed-critique denial, call/cycle/output/input-byte/tool quotas,
cancellation-safe usage accounting, provider usage parsing and legacy FlatBuffers
metrics compatibility. Formatting, workspace check and Clippy pass.

`cargo run --offline -- --home /tmp/cogfabric-verified-state bench examples/arithmetic_bench.jsonl`
passed 10/10 expected outputs with zero model calls (6.423 ms total in this run).
This measures the deterministic arithmetic path only, not neural reasoning gains.
A permitted loopback request to `http://127.0.0.1:1234/v1/models` failed to connect;
real-model validation remains blocked by the unavailable default inference server.

## Expert registry and snapshot verification

All 34 tests pass. New tests cover staging, immutable-version conflicts, dependency
and reverse-dependency constraints, missing dependencies, cycles, tampered active
metadata, permission injection, metadata rollback, stable task snapshots and
exclusion of disabled skills from retrieval/routing. Formatting, workspace check
and Clippy pass. CLI registration, activation and health were exercised using
`examples/reference_manifest.json` in `/tmp/cogfabric-registry-smoke`; health
correctly reports zero documents and unsupported neural loading.

## Persistent configuration verification

All 37 tests pass, including configuration/profile round trips, owner-only saves,
invalid settings and symlink rejection, bounded regular-file reads, and HTTP
request assertions for per-role model/temperature selection. Formatting, workspace
check and Clippy pass. configure-local (shared model and critic profile) and
config-show were smoke-tested in `/tmp/cogfabric-config-smoke`. The configured
fixture label does not imply an installed or loaded model.

## Language interface verification

All 42 tests pass after adding strict interpretation parsing, clarification,
malformed-intent fallback, preservation of the original user goal despite a
malicious interpretation, missing-capability tracking, status-labelled synthesis,
explicit historical-reference isolation and typed conversation-option round trips.
Formatting, workspace check and Clippy pass. Scripted outputs validate orchestration
and boundaries only; live-model interpretation quality remains unverified.

## Candidate quarantine verification

All 46 tests pass, including source mutation isolation, content deduplication,
read-only artifact permissions, symlinked directory denial, aggregate quota denial,
modified-quarantine detection and concurrent unique version allocation. Formatting,
workspace check and Clippy pass. CLI candidate create was exercised in
`/tmp/cogfabric-quarantine-smoke`; its artifact is stored under the managed hash path.

### Held-out dataset and baseline regression gates
`cargo fmt --all -- --check`, `cargo check --offline --all-targets`, `cargo test --offline --all-targets` (48 passed), and `cargo clippy --offline --all-targets -- -D warnings` passed using pinned FlatBuffers 25.12.19. Full tests ran with local socket/loopback permissions. New negative tests cover duplicate normalized queries, missing provenance/attestation, loss of previously passing retrieval facts, and stale baseline promotion. This validates retrieval gates, not neural safety or live inference.

### Typed live service controls
Pinned flatc 25.12.19 regenerated the additive schema. Formatting, all-target check, all-target Clippy with denied warnings, and all-target tests passed (50 tests). Socket tests cover remote stop, incomplete clients, active status, busy errors, remote cancellation, disconnect cancellation and shutdown cancellation. Unknown controls and ambiguous envelopes fail validation. Control authorization remains same-UID local owner access.

### Dependency-aware subtask execution
All-target check and tests passed (54 tests); formatting passed. Clippy identified a redundant integer comparison, corrected without changing behavior. New tests verify strict acyclic plan validation, stable dependency order, shared call/token ceilings with whole-goal fallback, and cancellation of running/pending subgoals. Subtask results remain unverified and confer no tool capabilities.

### Immutable task capability scopes
Formatting, all-target check, all-target tests (56 passed), and Clippy with denied warnings passed using the pinned compiler. New tests verify task replay rejection, actor narrowing, denial of promotion grant creation, and task-linked audit decisions without charging denied tool invocations. No external executable capabilities were added.

### Controlled execution comparisons
Formatting, all-target check, all-target tests (59 passed), and Clippy with denied warnings passed. Tests verify solver-only recursion, disabled reference stages, candidate-document exclusion in the memory arm, expected-answer isolation, duplicate rejection and durable deadline/operator cancellation. CLI comparison smoke completed 60 executions over the 10 arithmetic examples: demo-alone produced no accepted answers; each tool-enabled arm passed 10/10 with zero inference calls. This tests ablation mechanics, not neural performance. The recorded base revision is cd8340242cbc76043840c86e0870d3f7cbd50202 plus the comparison worktree changes; no live model or immutable weight attestation was available.

### Integrated typed inference broker
Pinned flatc 25.12.19 generated both owner-IPC and internal module schemas. All-target check, formatting and all-target tests passed (64 tests); Clippy with denied warnings passed. Four new broker tests cover bounded queues/cancelled futures, forged/expired work, malformed frame bounds and immutable pinned replacement/unregistration. Discovery is exercised over the real Unix socket; an additional legacy-control fixture verifies absent appended module fields. Internal dispatch now serializes validated FlatBuffers with task/correlation/actor/destination/version/expiry metadata. This remains trusted in-process adapter routing, not independent-process attestation, neural loading or external GPU cancellation.

## Cumulative RAG regressions (2026-10-10)

Approved reviewed quality suites now reject replacement. Candidate regressions
cover all approved versions, bounded to 128 versions and 8,192 cases. Promotion
checks the historical version list inside its transaction, as well as the active
version. The regression test covers loss of first-version capabilities after
multiple successful upgrades and rejection of approved-suite replacement.

Validation: `cargo fmt --all -- --check`, `cargo check --all-targets --offline`,
`cargo test --all-targets --offline` (64 passed), and
`cargo clippy --all-targets --offline -- -D warnings` passed using flatc 25.12.19.
Socket/HTTP fixtures ran with local networking permissions. No live model study
was run. Paired quality/regression writes remain non-atomic; independent neural
safety evaluation remains unavailable and neural promotion stays disabled.

## Atomic RAG reviews (2026-10-10)

Quality and regression records now save in one immediate SQLite transaction,
sharing a runtime-generated review UUID. Promotion rejects mismatched or missing
review identities, including legacy unpaired records until re-evaluation. A
fault-injection trigger rejects the second insert; the test verifies no partial
review survives. Another negative check rejects independently recorded regression
results even for the same artifact. This supersedes the non-atomic write limitation
recorded above. No model permissions or neural promotion capabilities changed.

Validation with flatc 25.12.19: formatting check, all-target check, all-target tests
(65 passed, including local socket/HTTP fixtures), and Clippy with denied warnings
passed offline. No live-model inference or reasoning-quality claim is made.

## Operator-published reusable memory (2026-10-10)

Schema 4 adds bounded FTS5 episodic snapshots with source-task identity, immutable
content hashes, review notes, transactional publication/revocation audits and
future-retrieval revocation. Only operator actions publish entries. Arithmetic
verification independently recomputes completed answers; generic episodes remain
unverified. Full and memory-profile tasks pin labeled entries; other comparison
arms omit them. No arbitrary fact promotion or additional model permission exists.

Validation: schema-3 and legacy migrations preserve tasks; disk reopen, revoked
retrieval, duplicate publication, invalid fact kind, mismatched arithmetic, source
mutation, snapshot tampering and model permission denial are covered. Profile tests
check memory provenance and hostile text remains labeled data without upgrading
result status. `cargo fmt --all -- --check`, `cargo check --all-targets --offline`,
`cargo test --all-targets --offline` (68 passed), and denied-warning Clippy passed
with flatc 25.12.19. `cargo build --offline` passed. A fresh-home demo CLI roundtrip
calculated 72, published independently verified arithmetic memory, searched it,
revoked it and confirmed empty search. No live-model injection-resistance claim.
General database retention, wider fact verifiers and model registry remain open.

## Lease-protected interrupted task recovery (2026-10-10)

Persistent Engine execution now acquires a shared kernel flock before task
creation. Operator recovery takes an exclusive nonblocking lease and atomically
marks abandoned running tasks interrupted with explicit no-replay/unknown-usage
audit evidence. Existing terminal results remain unchanged. Lease files reject
symlinks, public permissions, non-owner files and multiple hard links.

Three tests cover independent live leases, idempotence, terminal preservation,
audit-write failure rollback, unsafe lease paths and a real Engine future aborted
during pending inference. A separate-process CLI smoke held a shared lease,
confirmed recovery rejection, killed the holder, then confirmed successful audited
recovery and an empty second recovery. This tests kernel release after process
death; it does not prove external server computation stops.

All 71 tests passed, including local socket/HTTP fixtures. Formatting check,
all-target check and denied-warning Clippy passed offline with flatc 25.12.19.
The binary built and recovery CLI smoke passed. No automatic checkpoint resumption,
stale-socket cleanup or general storage retention is claimed; see `RECOVERY.md`.

## Persistent local model registration (2026-10-10)

Schema 5 adds immutable, canonical-hashed local inference manifests, provenance,
declared context/output limits, optional unverified weight hashes and audited
enable/disable. Explicit selection persists an exact reference and narrows existing
output budgets; task-start checks reject disabled or mismatched configuration and
record registration evidence. Manual configuration and larger-baseline overrides
do not falsely retain a different model's registration.

Four model tests cover immutable registration, disable/pinned snapshot behavior,
configuration mismatch, corruption, invalid endpoints/fields/limits/hashes,
schema-4 migration preserving tasks, truthful trace metadata and an actual local
HTTP request carrying the registered model ID. Schema-3 memory migration fixtures
now correctly omit the newly added model tables. All 75 tests passed with local
socket/HTTP fixture permissions. Formatting check, all-target check and denied-
warning Clippy passed offline using flatc 25.12.19; the binary built. A fresh-home
CLI smoke registered/listed/selected a model, executed verified arithmetic without
a live model call, denied a task after disable and allowed it after re-enable.

No weights are loaded or attested by registration. Declared context capacity is
not exact tokenizer preflight. Saved selections require service restart; physical
residency, dependency graphs and live inference studies remain open (`MODELS.md`).

## Typed progress subscriptions and durable catch-up (2026-10-10)

A third pinned FlatBuffers schema (`events.fbs`, COGE v1) carries content-minimized
task milestones and optional actual counters. Store persistence precedes ordered
local publication. Task-scoped subscriptions cap active observers at 64 and each
queue at 16 frames; overflow disconnects and reports a gap. Durable progress scans
at most 32 audit records per page, advancing over audit-only entries without
returning prompt, answer or document bodies. Recovery notifications publish only
after transaction commit. No JSON replaces FlatBuffers on the subscription path.

Four new tests cover malformed/oversized/unknown-stage frames, optional metrics,
task filtering, observer capacity/drop, overflow, live/replay equivalence, cursor
advancement, content minimization and actual Engine outcome counters. Recovery
coverage also checks committed live and cross-Store durable observation. All 79
tests passed, including local HTTP/socket fixtures. Formatting check, all-target
check and denied-warning Clippy passed offline with flatc/Rust 25.12.19. The binary
built; a fresh-home CLI smoke calculated 132, read four typed progress milestones
and confirmed empty catch-up after its final cursor. No answer content was exposed.

Live observers are trusted in-process clients of the same Store; independent-
process streaming, generic module event routing and socket-specific task controls
remain incomplete. See `EVENTS.md` for subscription/catch-up race handling.

## Task-specific Unix-socket controls (2026-10-10)

Append-only COGF fields now expose the active service task UUID and accept bounded
progress pages or targeted cancellation. Task IDs are generated by the runtime,
separate from request correlation IDs. A mutex coordinates current identity with
cancellation, preventing stale targets from cancelling a later task. Progress
responses carry independently verified COGE frames bound to the requested task,
ordered sequences and bounded cursors. Legacy absent fields remain accepted.

Two new codec tests cover task-action identity requirements, nested frame parsing,
page/task/cursor mismatches and non-monotonic sequences. Real socket tests now
read progress during blocked HTTP inference, reject unknown and actual prior-task
cancellation targets, cancel the matching execution, verify reply identity and
read its terminal cancellation event. Existing active cancellation still works.
All 81 tests passed; formatting, all-target check and denied-warning Clippy passed
offline with flatc/Rust 25.12.19. The binary built. A fresh-home real service CLI
smoke calculated 144 over the socket, read four typed progress events, confirmed
empty final catch-up, denied completed-task cancellation and stopped cleanly.

The service remains owner-local with bounded polling, not independent-process
streaming or generic executable-module authentication. External backend GPU
cancellation and live-model reasoning quality remain unverified.

## Logical database limits and reviewed retention (2026-10-10)

Schema 6 adds retention summary audits and indexed conversation references. Every
configured CLI connection applies a SQLite page ceiling (default 256 MB), with
transactional admission requiring 16 MB available/reusable pages and fewer than
eight running tasks. Retention previews are bounded, hashed, operator-approved and
revalidated under an immediate transaction. Running tasks, all published memory
sources and explicit conversation references remain protected. No automatic
deletions, VACUUM, artifact removals or backup mutation were introduced.

Three tests cover task admission capacity/headroom, actual SQLITE_FULL growth
denial, plan approval/staleness, protected references, repeated apply denial,
delete-failure rollback and retained audit counts. An initial broad test-fixture
edit affected an earlier migration and was corrected before final verification;
all 84 tests now pass, including legacy/schema-3/schema-4 migration, real socket
and HTTP fixtures. Formatting, all-target check and denied-warning Clippy passed
offline with flatc/Rust 25.12.19. The binary built. A fresh temporary-home CLI
smoke rejected unapproved retention, deleted exactly one reviewed test task,
preserved a published memory source and checked the summary audit/storage stats.

Main database pages have an enforced logical ceiling; WAL settings remain soft
checkpoint/retention controls (`wal_hard_limit=false`). Strict physical disk bounds
need filesystem quotas. Concurrent writes can still exhaust reserved headroom and
return durable-write errors. Backups, automatic resumption and archive management
remain open; see `STORAGE.md`. No real user history was cleaned up during this run.

## Frozen comparison retrieval (2026-10-10)

Comparison arms now share one consistent read-only SQLite backup held in memory.
Source read transactions prevent concurrent source updates from restarting or
changing capture. The complete image is capped at 64 MB; reports and every task
trace record its size/hash, and overall deadline accounting includes capture time.
Task results remain in the original live database. SQLite backup/serialization
features reuse the existing pinned rusqlite dependency; no new package was added.

Two new corpus tests cover oversize denial without source mutation, read-only
write rejection, subsequent document additions, episode revocation and expert
version activation while the original snapshot remains stable. Existing Engine
profile tests now prove later corpus text cannot enter frozen prompts. Comparison
tests verify identical snapshot provenance in every durable task trace.

All 86 tests passed with actual local HTTP/socket fixtures. Formatting check,
all-target check, denied-warning Clippy and binary build passed offline. A missing
temporary flatc executable initially blocked Clippy; the exact 25.12.19 generator
was restored from upstream commit 7e163021e59cca4f8e1e35a7c828b5c6b7915953,
then all required checks were rerun successfully. A fresh CLI arithmetic comparison
completed 60 executions with one 188,416-byte snapshot and 60 matching durable
provenance records. The smoke report uses the d3555e2 base plus this worktree,
not an attested immutable final build, and establishes runner mechanics only.

The checksum includes unrelated database history; it is not a content-only corpus
digest. Temporary memory includes an extra serialization buffer and SQLite
overhead. Live weight identity, availability and hardware remain unfrozen. A new
probe of 127.0.0.1:1234 found connection refused; live-model quality is unverified.

## Independent dependency-order verification

Added a deterministic verifier selected only by an explicit original-request
`order:` prefix. Strict bounded criteria reject cycles and unknown fields; answers
must satisfy every node and edge. Verification events bind criterion version,
objective hash and answer hash. Failed checks inform revisions within existing
limits; repeated candidates stop; verified answers bypass language synthesis.
The pure checker grants no filesystem, process or network access. Each invocation
requires task-scoped authorization and consumes a tool call. The alone comparison
profile has no executable checker. This is constraint validation, not general
factual verification or a neural safety evaluation.

Actual checks: exact FlatBuffers generator 25.12.19; `cargo test --offline
--all-targets` passed 88 tests including socket/HTTP fixtures. Formatting,
all-target check and Clippy with denied warnings passed. Initial test fixtures
incorrectly omitted an unverified synthesis call and charged zero tools before
retrieval; corrected the fixtures and reran the entire suite successfully.
No live-model effectiveness measurement was performed.

## Preserve independently rejected verdicts

Inspection found ordering failures could be followed by language synthesis,
replacing the candidate bound by the verification hash. Failed checks now produce
`rejected` outcomes and bypass synthesis, just as passing checks do. Model assertions
cannot alter that verdict. Added malformed-criterion/no-dispatch and FAST rejection
coverage; rejected episodes preserve their status. Reviewed retention includes
unreferenced rejected tasks, with existing protections unchanged.

Testing revealed typed progress omitted the existing arithmetic `rejected` state.
The validator now accepts it, with an actual division-by-zero engine/progress/codec
regression. No schema change is needed: state is a validated string. Final checks:
89 tests pass with actual socket/HTTP fixtures; all-target check, formatting and
Clippy with denied warnings pass using FlatBuffers 25.12.19. No live model quality
or additional inference capability is claimed.

## Score dependency constraints across comparison arms

Added explicit `dependency_order_v1` comparison rows, preserving legacy exact-match
rows. Criteria are validated for every case before execution and reject ambiguous
expected labels. Scoring independently checks candidate constraints even when a
runtime reports completed; unverified baseline answers can pass the same check.
No expected label is passed into inference. A real loopback HTTP fixture returns
an alternative valid order across all six arms and verifies per-case report metadata.
Additional negative tests cover malformed criteria with zero task creation, invalid
completed answers, excluded terminal statuses and unknown criterion names.

Final checks: 92 all-target tests pass, formatting/all-target check/Clippy with
warnings denied pass using FlatBuffers 25.12.19. One Clippy fixture-initialization
warning was fixed before the final checks. This HTTP fixture verifies integration,
not real model inference or quality; no performance advantage is claimed.

## Bounded operator diagnostics

Added local diagnostics for schema/storage/registered selection and an explicit
optional operator model-list probe. The probe is GET-only, three-second bounded,
64 KiB/256-ID limited, no proxy/redirect, using the same loopback URL boundary as
inference. Model advertisement does not imply generation, residency or weight
attestation. Reasoning actors cannot invoke the diagnostic capability. Diagnostics
creates no tasks/events, though normal CLI workspace initialization still applies.

Actual checks: all 94 tests pass including socket and HTTP fixtures; formatting,
all-target check, Clippy with denied warnings and CLI build pass with FlatBuffers
25.12.19. CLI offline smoke reports schema 6/storage and no generation. An initial
smoke used an invalid positional configure-local argument; corrected to `--model`
and reran. The corrected local endpoint probe returned a failed discovery report
and exit 1 at 127.0.0.1:1234. No live model success is claimed.

## Gap-guided reviewed candidate preparation

Added operator gap inspection/preparation and RAG import from recorded Praxis gaps.
Reads are bounded to 64 events and 16 KB/event, capability identities are validated,
and model advice is labeled untrusted. Reviewed artifacts use existing quarantine,
licensing, hashes and quotas. Candidate metadata and provenance link are committed
in one immediate transaction after gap hash revalidation. Linked task histories
are protected against reviewed retention. No permission, source acquisition,
registration, evaluation threshold change or automatic promotion occurs.

Tests cover preparation without candidate creation, available-skill reuse metadata,
missing/invalid gaps, model capability denial, immutable evidence binding, injected
audit rollback, inactive candidate status and protected provenance retention. Final
checks: 96 tests pass including actual socket/HTTP fixtures; formatting, all-target
check and Clippy with denied warnings pass using FlatBuffers 25.12.19. An initial
test incorrectly assumed optional active_version; corrected to the existing zero
inactive version. Source discovery/cleaning and poisoning evaluation remain partial.

## Measured module queue waiting

Added runtime-owned enqueue-to-worker timing, overriding backend queue claims.
Optional bounded finite values cross append-only FlatBuffers response/resource
fields and accumulate separately from existing total caller inference duration.
Zero-call tasks report zero; missing legacy values and cancelled dispatches retain
unavailable totals. Comparison totals preserve uncertainty. No queue capacity,
permissions or model-call budget increase occurred. This is broker scheduling
telemetry, not GPU, energy or model-load measurement.

Controlled contention test holds the first backend call, queues a second and
confirms its measured delay. Codec tests cover absent/finite/negative/nonfinite/
over-limit values and owner IPC legacy defaults; cancellation retains unknown totals.
Final checks: 98 all-target tests pass including actual socket/HTTP fixtures;
formatting, all-target check and Clippy with denied warnings pass with flatc/Rust
FlatBuffers 25.12.19. Initial compilation identified constructors and owner IPC
resource paths requiring the added optional field; fixed before final checks.

## Version-pinned bounded prompt/workflow experts

Added optional workflow manifest text with strict kind-specific bounds and legacy
canonical hash preservation. Explicit operator registration/activation retains
existing dependency and immutable-version checks. Full/experts execution admits
at most one routed workflow advice call under the shared task policy/broker/model;
reserves planner/final-solver calls, tokens and conservative byte headroom; zero
cycles prevent advice dispatch. Audit binds selected manifest version/checksum.
Text and results remain advisory and cannot grant permissions or verification.

Tests cover enabled execution, isolated profiles, insufficient calls, zero cycles,
version-pinned text across replacement, disable behavior and invalid kind/text
bounds. Final 99 all-target tests pass including actual socket/HTTP fixtures;
formatting, all-target check and Clippy with denied warnings pass with FlatBuffers
25.12.19. No live usefulness or expected-utility measurement is claimed. Multi-step
workflows, executable experts and independent backend loading remain partial.

Built CLI smoke: registered `examples/workflow_manifest.json`, activated
rust.ownership.workflow.s1 1.0.0 and inspected skill-health in an isolated /tmp
workspace; commands succeeded and reported valid dependency metadata. This smoke
performed no live generation and did not modify the user's normal workspace state.

## Consistent operator SQLite backups

Added SQLite backup API copying from a pinned read snapshot, separate nonblocking
flock admission, owner-only temporary storage, quick consistency checking, streaming
hash verification and immutable file publication. Limits: eight entries, per-file
configured DB ceiling, total twice that ceiling capped at 2 GB. Copy/hash loops
check a ten-second deadline; blocking filesystem calls/quick_check are not a hard
real-time guarantee. Other WAL writers can continue; same-Store users wait on the
connection mutex and checkpoints may be delayed by the read snapshot.

Tests verify committed WAL task/event preservation, unchanged backup after later
writes, checksum/permissions, restored read-only data, backup lease contention,
byte/count ceilings, symlink denial and model capability denial. Initial use of a
SQLite write reservation prevented backup reads; replaced it with a separate file
lease and pinned read transaction. Final 100 all-target tests pass, formatting,
all-target check, Clippy with denied warnings and CLI build pass with FlatBuffers
25.12.19. Actual CLI smoke backed up a completed 8*9 task, independently matched
SHA-256 and reopened a copy in a separate /tmp workspace with result 72 and its
audit events intact. No user's normal state was replaced. Configuration/external
artifacts/weights are excluded; full workspace restore remains incomplete.

## Bounded socket progress subscriptions

Appended SubscribeProgress and optional stream state without changing existing
FlatBuffers fields or ordinals. Owner-authenticated watchers subscribe before
durable replay, deduplicate by sequence and receive only task-bound typed events.
Limits: two service watchers, 16 queued frames each, 32-row replay pages, two-second
writes and 60-second watches. Overflow is an explicit error requiring durable
resume. Disconnecting observation does not cancel execution. Other Store instances
require reconnect/replay; their writes do not publish through this service hub.

Tests cover catch-up followed by live delivery, unrelated-task exclusion, cursor
resume, completion, unknown tasks, watcher capacity preserving controls, overflow,
shutdown with a pending watcher and invalid stream states. All 103 all-target
tests pass; formatting, all-target check, CLI build and Clippy with denied warnings
pass with FlatBuffers 25.12.19. No live inference or neural-quality claim follows
from these socket tests.

Separate-process CLI smoke also passed: started `serve` in an isolated /tmp home,
watched a previously completed demo task with `--json`, received one terminal
JSONL page with cursor 17 and eight typed events, then stopped the service through
typed control and confirmed clean exit. This verifies cross-process durable
catch-up/termination; the integration tests exercise live delivery and overflow.

## Optional Rust process memory measurements

Added a fixed-path no-follow Linux procfs read bounded to 16 KB, with checked byte
conversion, strict units/duplicate-field rejection and null fallback. Non-Linux
platforms report unavailable values. Sampling occurs once at task completion,
outside the inference timer; no polling thread, subprocess or new model permission
is introduced. Diagnostics also samples its own calling process.

Task resources/audits and appended optional FlatBuffers fields preserve RSS and
process-lifetime high-water RSS. Comparison totals use maxima and propagate missing
samples. These include the whole Rust process and previous tasks; external model
servers, GPU memory, task-attributable peak and energy remain unmeasured.

All 106 all-target tests pass, including parser bounds/units/duplicates, aggregation
and legacy IPC defaults; formatting, all-target check, Clippy with denied warnings
and CLI build pass with FlatBuffers 25.12.19. Actual isolated CLI arithmetic smoke
returned 36 with zero model calls and measured RSS/high-water 16,527,360 bytes;
separate diagnostics measured 15,159,296 bytes. These single-process observations
are not a comparative memory benchmark or inference-server measurements.

## Offline trainer termination and provenance preflight

Fixed an infinite training-loop path when all examples lose supervised labels to
truncation. A complete no-progress pass now fails. Input is read once through a
bounded no-follow regular-file descriptor; the manifest hashes that snapshot and
the actual deduplicated rows rather than rereading potentially changed data.
Strict fields, provenance bounds, normalized duplicate conflicts, seeded settings,
new disjoint output, safe-format loader requests and bounded output inventories
strengthen this manually invoked experimental path. Loader options follow the
official Transformers model-loading API; they do not provide process isolation.

Six standard-library tests pass: snapshot changes, malformed/duplicate/conflicting
data, symlink/size rejection, no-supervision termination guard, hashed artifact
inventory and subprocess dry-run/output separation. Fixtures do not contain valid
neural weights. All 106 Rust tests and mandatory fmt/check/Clippy checks pass with
FlatBuffers 25.12.19. CI now includes offline preflight tests without ML installs.
Environment inspection confirms torch, transformers, peft, safetensors and
bitsandbytes are absent. No training/GPU run is claimed. Model provenance manifests,
held-out neural evaluations and independently enforced isolation remain required;
neural promotion remains disabled.

## Bounded inline SQL tool

Added explicit original-request SELECT tasks over fresh in-memory inline tables.
Validated identifiers and bound values separate data from generated setup SQL.
After setup, query-only mode and a deny-default SQLite authorizer block mutations,
schema/host access, ATTACH, PRAGMAs, extensions and non-allowlisted functions. Batch
preparation rejects multiple statements before execution. Output preserves types
and fails on blobs/nonfinite numbers or exceeded bounds, without partial success.

Enforcement combines 12 KB engine requests (32 KB standalone tool bound), 4 KB SQL,
four 16-column/256-row tables, 64-row/16 KB results, 128 main database pages,
compiled-program/depth/function limits, approximately 100,000 VM operations and a
100 ms query deadline checked by progress/row iteration. Two static worker slots
bound queued/running blocking jobs and stay held after caller cancellation; dropped
futures signal cancellation. These are in-process guards, not hard heap/real-time
or OS isolation guarantees. No external connector or arbitrary native code exists.

Tests verify arithmetic aggregates, finite recursion, actual interrupted infinite
recursion, row/input/schema limits, isolation, nonfinite output, multiple-statement
and host/mutation/function denials, task budgets, actor denials, alone-profile
separation and persisted status. All 110 Rust tests pass; fmt, all-target check,
Clippy with denied warnings and CLI build pass with FlatBuffers 25.12.19. Isolated
CLI smoke returned total 5 with zero model calls, data.sql.s1 routing and hashed
input/answer evidence. Completion verifies the supplied query over supplied data,
not real-world truth or general model-generated SQL correctness. Dynamic tool
manifests and external executable expert isolation remain incomplete.

The negative CLI smoke also rejected `randomblob` with status `rejected`, no
verification evidence and exit code 1. This confirms denied execution is visible
to shell callers rather than reported as a successful task.

## Dependency-ordered expert advice workflows

Added mutually exclusive structured workflow_steps alongside legacy text. Strict
manifest validation bounds one to four steps, 1 KB per-step/2 KB total advice,
identifiers and acyclic dependencies. Omitted new fields preserve exact legacy
canonical serialization. One routed pinned workflow runs through the shared
solver backend; dependency output is bounded to 600 characters and labeled
unverified. Each step audits identity/state/result hash. The final solver receives
the bounded complete result map, without tools or additional authority.

Admission checks all step calls/tokens and conservative escaped prompt/dependency
headroom plus final planner/solver capacity; actual calls retain independent hard
limits. Refusal skips the entire workflow before advice calls. No partial graph
is reported as successful after interruption. This is a bounded advisory DAG,
not executable/conditional plugin code, automatic resumption or measured utility.

Tests cover exact legacy serialization, duplicate/missing/cyclic dependencies,
empty/over-count/over-size graphs, actual two/four-step execution order, dependency
data, final planner admission, pinned replacement/rollback, profile isolation and
call/token/input-byte refusal. All 112 Rust tests, fmt/check/Clippy and CLI build
pass with FlatBuffers 25.12.19. CLI smoke registered/activated the structured
example in an isolated /tmp home and reported valid dependency metadata. Execution
tests use the recording fixture backend; no live model-quality claim is made.

## Checked database restoration into new workspaces

Added operator-only restore-database before normal CLI Store/Engine initialization.
Exclusive mkdir refuses existing paths; bounded no-follow reads copy one reviewed
standalone snapshot through 64 KB buffers. Saved SHA-256, source/staging identities,
SQLite quick_check, DELETE journal and exact schema 6 must pass before no-overwrite
publication. A private versioned restore manifest records provenance without
altering the copied database. Model actors have no restore capability.

Running tasks remain unchanged and are never replayed. Configuration, external
artifacts/weights and candidate paths are not replaced. Input uses the configured
DB ceiling; ten-second copy/validation checks are soft around blocking I/O/SQLite
and fsync. Failed attempts can leave a reserved private directory; publication/
sync failure can leave valid data despite an error. Same-owner hostile tampering
is outside an absolute guarantee; source/staging/parent identity checks reduce
accidental replacement risk. Older-schema migration and full workspace archives
remain incomplete.

Tests cover copied state, unchanged running status, provenance records, destination
and file permissions, existing paths, checksum/symlink/corruption/schema/WAL
denials and model authorization denial. All 114 Rust tests, mandatory format/check/
Clippy checks and CLI build pass with FlatBuffers 25.12.19. Actual isolated CLI
smoke restored a 188,416-byte backup, independently matched its SHA-256 before
reopen, and retained completed result 56 plus all 11 audit events. The configured
control home was not created. No live inference or task replay occurred.

## Direct broker task identity

The broker inherited the backend's default generate_for method, which discarded
the supplied task ID before generating a new one. Engine-pinned dispatch was
unaffected. Explicit forwarding now preserves the caller UUID through both paths.
A task-aware fixture observes concurrent distinct UUIDs and rejects malformed
IDs on each path. All 115 Rust tests, workspace check, formatting and Clippy pass
with FlatBuffers 25.12.19. No new capability or process authentication is granted.

## Host-connected Unix inference adapter

Trusted host code can register an already-connected UnixInference adapter with
an immutable descriptor and approved peer UID/PID. OS credential checks precede
use. Four-byte length-prefixed COGM frames enforce existing bounds, task policy,
roles, correlation/version/expiry and output-token ceilings. Serialized exchanges
have a 300-second ceiling; the surrounding broker supplies bounded admission.
Taking ownership of the stream before I/O means cancellation or invalid responses
permanently close it, preventing stale cross-task response reuse.

Six tests cover reusable exchanges, real separate-process credentials and broker
dispatch, wrong UID/PID, malformed task/role, forged task response, oversized frame
length and cancellation disposal. The child is a deterministic fixture, not a
model or sandbox. All 121 tests, workspace check, formatting and Clippy pass with
FlatBuffers 25.12.19. No new dependency, model process launch, executable permission
or remote network access is added. Worker-side authorization, production lifecycle,
executable attestation, isolation and general routing remain unfinished.

## Worker-side inference authority

Worker Authority is trusted, non-deserializable setup holding approved host
UID/PID, immutable descriptor and at most 64 task UUID grants. Frames cannot add
grants. Each dispatch checks destination/version, role-derived actor, task scope
and bounded expiry, then charges cumulative calls/reserved output/prompt bytes.
Sessions are sequential and bounded by 300 seconds/1024 exchanges; reads/writes
have additional deadlines. Disconnect, extra bytes, shutdown and expiry drop the
backend future. Provider output is independently validated before transmission.

Five tests cover adapter/worker exchange, cumulative call/token/byte ceilings,
task/actor/version/deadline denials and active disconnect/shutdown cancellation.
All 126 tests, workspace check, formatting and Clippy pass with FlatBuffers
25.12.19. Initial Clippy findings in test slice construction were corrected.
No autonomous process launch or sandbox guarantee is added. Trusted cross-process
grant provisioning, worker audit persistence and production lifecycle remain
incomplete. Dropped HTTP futures do not prove external GPU work stopped.

## Durable worker audit attachment

Worker serve now requires a trusted Audit object bound to an existing SQLite
task. Bounded versioned metadata records session start/termination, authorization,
denial, inference outcome and cumulative reservations. Untrusted requested task
IDs appear only as claims inside records owned by the trusted anchor. Prompts,
answers, backend errors and provider metadata are excluded. Anchor existence and
insertion share one SQL statement, so removed anchors cannot produce orphan rows.
Authorization-write failure prevents dispatch; post-inference audit failure closes
the session but cannot undo inference. Expiry is rechecked after audit writes.

Three new tests verify actual file database reopening and record privacy, denied
task attachment, missing/deleted anchors and injected authorization-write failure
with zero backend calls. All 129 Rust tests and mandatory quality checks passed;
the eight worker tests and Clippy passed again after expiry rechecks. FlatBuffers
remains 25.12.19. SQLite calls retain existing busy/I/O limits, not hard real-time
guarantees. In-memory test stores do not supply durability. Abrupt process/future
termination may leave an open audit session; crash reconciliation, production
launch and cross-process grant provisioning remain incomplete.

## Typed single-task worker bootstrap

Added COGB v1 schema and codec for a task UUID, pinned backend/model/role generation
settings and cumulative worker ceilings. At most 16 KiB is accepted; existing
Config validation enforces loopback endpoints and settings bounds. Duplicate
roles, unknown versions, malformed/oversized frames and invalid ceilings fail
closed. Workspace paths, executable permissions and model-registry authority are
not transmitted. Trusted callers can convert validated settings into worker task
authority. Authenticated receive checks OS UID/PID before bounded length-prefixed
reads (10 seconds); send has a two-second deadline. Raw decode alone confers no
sender authentication.

Four codec/socket tests verify preserved settings, absent workspace paths,
malformed/forged configuration and authenticated delivery. The existing complete
adapter/worker test now consumes decoded bootstrap authority. All 133 Rust tests,
workspace check, formatting and Clippy pass with exact flatc/runtime 25.12.19.
The temporary compiler was absent and was rebuilt from the official v25.12.19
source before verification; no generated files or compiler binaries were committed.
Production process launch, lifecycle integration and crash reconciliation remain
unfinished. Model names/configuration are declarations, not weight attestation.

## Managed same-binary inference lifecycle

Added opt-in persisted inference_process mode and operator-only configure-worker.
Engine tasks lazily launch the current executable's internal worker entry point,
with cleared environment and private temporary socket resources. Both peers check
OS credentials; bootstrap settings pin one task and generation/database ceilings.
Child startup reads no mutable workspace configuration. One child is reused across
roles; zero-inference tasks launch none. Custom registries fail explicitly instead
of being silently replaced. Injected fixture backends retain their implementation.

Task termination closes the stream, waits two seconds, requests termination if
needed and waits two more seconds for reaping; cleanup errors fail the task.
Kill-on-drop remains a fallback. Socket cleanup checks directory/socket identities.
Clean idle EOF is distinguished from partial frames. Launch handoff and confirmed
reaping metadata are audited; no model-load, child/GPU memory or sandbox proof is
claimed. Execution budgets stop reasoning; cleanup can add bounded grace time.

All 138 tests (135 unit plus 3 actual CLI integration tests), workspace check,
formatting and Clippy pass with FlatBuffers 25.12.19. The integration tests verify
one demo child reused across a task, arithmetic without a child, and Ctrl-C during
pending loopback HTTP inference with disconnect and confirmed reaping. An initial
Clippy test-module placement warning was corrected. A fresh isolated diagnostic
probe of 127.0.0.1:1234/v1/models failed; live generation was not tested. The demo
and HTTP fixtures do not establish model quality or GPU operation.

Managed mode is same-user coordination, not arbitrary executable isolation.
General module lifecycle, crash/audit reconciliation and stale temporary-resource
cleanup remain incomplete. Worker sessions retain their tighter 300-second/idle
ceilings; no automatic restart or task replay is provided. See `WORKERS.md`.

## Approved worker lifetime and incomplete-frame deadlines

Managed bootstrap now appends the approved task max_wall_seconds. Its default
300 preserves legacy frames; explicit lifetimes validate within 1–3600 seconds.
Worker authority pins that lifetime and audits it. Idle waits consume the total
monotonic session budget rather than an unrelated ten-second idle cutoff.
After the first frame byte, the remaining prefix/body has a ten-second deadline,
preserving bounded partial-frame handling. Individual RPC deadlines and exchange
ceilings remain independent. Existing database/I/O and cleanup caveats still apply.

Two virtual-time regressions verify idle gaps above ten seconds, session expiry
and incomplete-frame denial with zero backend calls. Bootstrap tests verify the
3600-second setting, invalid limits and a physically absent appended field with
the legacy 300-second default. Tokio virtual-time support is a test dependency.
All 140 tests (137 unit and 3 process integration), mandatory workspace checks,
formatting and Clippy pass with FlatBuffers 25.12.19. Bootstrap tests/Clippy passed
again after the explicit absent-field assertion. Worker crash reconciliation and
general module lifecycle remain incomplete; no live model/GPU claim is added.

## Lease-protected worker audit reconciliation

Persistent worker serving and managed host launch now hold shared runtime leases.
Launch/status checks under that lease refuse terminal tasks. Operator-only
recover-workers requires exclusive ownership, validates open session identities
and appends session_interrupted metadata in one immediate transaction. It never
kills recorded PIDs, replays inference, changes task results or claims an external
server stopped. Closed/reconciled sessions are skipped idempotently. Batches above
10,000 fail before writes, with five-second SQL/progress and loop checks; the
temporary callback is cleared on error/success. SQLite blocking I/O remains soft.

Four unit regressions verify live-worker exclusion until its future drops,
persistent idempotency/task preservation, audit/metadata rollback and an actual
10,001-session refusal without partial changes. Process tests now kill only their
own fixture worker, observe host failure/confirmed reaping, invoke the actual
recover-workers CLI and verify the failed task result remains unchanged. Existing
Ctrl-C cancellation still passes. A terminal-task launch denial is also covered.
All 145 tests (141 unit plus 4 process integration), formatting, workspace check
and Clippy pass with FlatBuffers 25.12.19. No live-model/GPU quality claim is added.
Stale temporary-resource cleanup and generalized executable lifecycle remain
unfinished; recovery remains cooperative with the documented lease-inode caveats.

## Registered expert comparison disclosure (2026-10-11)

Exact flatc/Rust FlatBuffers pairing: 25.12.19. Commands used
`FLATC=/tmp/cogfabric-flatbuffers/build/flatc` and offline Cargo dependencies.

- `cargo fmt --all -- --check`: passed.
- `cargo check --all-targets --offline`: passed.
- `cargo test --all-targets --offline`: 147 unit and 5 process tests passed.
- `cargo clippy --all-targets --offline -- -D warnings`: passed.

New regression exercises all six comparison profiles with a registered expert
whose local provider fails. Only the experts profile discloses the pinned expert
configuration; its checksum and unattested identity are preserved, and the report
flags loss of same-model configuration control. Existing single-model comparison
coverage confirms the ordinary configuration flag. This does not verify loaded
weights, domain quality, GPU integration or a real held-out performance advantage.

## Ranked expert fallback (2026-10-11)

With exact FlatBuffers 25.12.19 and `FLATC` set to the local compiler:
`cargo fmt --all -- --check`, `cargo check --all-targets --offline`,
`cargo test --all-targets --offline` and
`cargo clippy --all-targets --offline -- -D warnings` all passed.
The suite contains 148 unit tests and 5 process integration tests.

The new regression gives a lexically later workflow a higher relevance score,
checks its selection, replaces it with a registered-model version, disables that
model and verifies fallback to the lower-ranked shared-backend workflow. Ordered
admission audits show the unavailable candidate consumed no inference. General
utility estimation and broader candidate scheduling remain incomplete.

## Offline split manifest preflight (2026-10-11)

`python3 -m unittest discover -s training -v`: nine standard-library tests passed.
An actual CLI dry-run using `examples/training_splits.json` validated all three
four-row demo splits, reported `training_started:false` and
`semantic_independence_verified:false`, and created no adapter output.

Exact FlatBuffers 25.12.19 remains in use. Formatting, all-target Cargo check,
all-target Rust tests (148 unit + 5 process) and Clippy with denied warnings passed
with offline dependencies. No real ML training or neural evaluation was run.

The manifest preflight rejects hash changes even when the changed dataset remains
valid, normalized prompt overlap, path traversal, symlinks, unsupported versions,
duplicate/unknown fields and mismatched selected training paths. Only training
rows are returned to optimization; validation/test identity is recorded without
claiming semantic independence or behavioral acceptance. Base-model provenance,
actual GPU training, external isolation and independent neural acceptance remain
release/research limitations, and neural promotion stays denied.

## Structured SQL comparison criterion (2026-10-11)

Using exact FlatBuffers 25.12.19, formatting, all-target Cargo check, all-target
tests (149 unit + 5 process) and Clippy with denied warnings passed offline.
The targeted six-profile SQL comparison regression also passed. Its initial
resource assertion was corrected to account for separately charged reference
search in memory/experts profiles; the runtime accounting was unchanged.

Coverage checks formatting/object-order equivalence, wrong values/types,
duplicate/unknown fields, status exclusion, expected-shape preflight and actual
inline SQLite execution without model calls in tool-enabled profiles. Expected
labels remain operator-supplied; this is structural result scoring, not a new
neural evaluator or proof that supplied labels are correct. Real inference and
the diverse held-out study remain outstanding.

## Provisional corpus and column-less SQL reads (2026-10-11)

Exact flatc/Rust FlatBuffers 25.12.19. Formatting, all-target Cargo check,
all-target tests (151 unit + 5 process) and Clippy with denied warnings passed
using offline dependencies. The new corpus regression validates 100 cases in ten
categories, hashes/IDs/bounds and thirty deterministic arithmetic/SQL/order cases.

The first corpus run exposed a real count(*) failure: the SQLite authorizer
reported Read(items, empty-column) without a database name. The narrow fix permits
that special callback only for declared inline tables. A dedicated regression
retains schema, unknown-table, temp-table and attach denials. SQLite documents
column-less reads at https://www.sqlite.org/c3ref/set_authorizer.html.

The corpus is original synthetic data, not independently reviewed held-out data.
Its manifest explicitly sets independent review, held-out independence and live
model evaluation to false. The other seventy labels need independent review;
the thirty framework-checked cases also need external oracle review. No live
100-case comparison or model-quality/security performance claim was made.

## Optional reasoning admission reservations (2026-10-11)

With exact FlatBuffers 25.12.19, all mandatory checks passed offline:
formatting, all-target Cargo check, all-target tests (152 unit + 5 process),
and Clippy with denied warnings. The new regression covers four combinations of
call, output-token and cumulative input-byte constraints in DEEP/RESEARCH modes.

Decomposition now includes bounded dependency JSON expansion and reserves the
first whole-goal prompt before starting subtasks. Research exploration preserves
one final solver call, 384 output tokens and prompt headroom. Tests verify retained
whole-goal answers, exhausted optional-stage admission, audits and unchanged hard
ceilings. Conservative bounds may skip graphs that short outputs would permit;
this trades optional inference for completion capacity rather than increasing
limits. Wall time/cancellation and model correctness remain separate constraints.
No crash-resumable graph or measured utility policy is claimed.

## Optional operator GPU diagnostics (2026-10-11)

Exact FlatBuffers 25.12.19 remains in use. Formatting, all-target Cargo check,
all-target tests (156 unit + 5 process) and Clippy with denied warnings passed
with offline dependencies. GPU coverage includes strict parser/range/unit/missing
value cases, reasoning-actor denial, and same-binary children that overflow output
or stall until timeout. Cleanup must reap before returning the expected failure.

An actual CLI invocation with an isolated temporary demo workspace and
`diagnostics --probe-gpu` returned unavailable/null device metrics because NVIDIA's
driver query failed. No tasks, inference or GPU setters were requested. The fixed
utility exists here but could not communicate with the NVIDIA driver. Successful
GPU hardware sampling is therefore unverified; fixtures establish parser and
bounded process behavior only. These are whole-device observations, not task
budgets, integrated energy or proof of real model loading/inference.

NVIDIA query interface: https://docs.nvidia.com/deploy/nvidia-smi/index.html.

## Registered endpoint diagnostics and live availability (2026-10-11)

Exact FlatBuffers 25.12.19. Formatting, all-target Cargo check, all-target tests
(158 unit + 5 process) and Clippy with denied warnings passed offline.
New loopback fixtures verify endpoint deduplication, exact registration metadata,
missing model IDs, disabled-model exclusion, empty registry and eight-endpoint
preflight admission. Existing discovery fixtures cover redirects, malformed data,
response bounds and missing primary/role model IDs.

An actual CLI smoke registered explicitly labelled endpoint-unavailable fixture
metadata in a temporary workspace, then ran diagnostics --probe-registered-models.
It printed status failed and exited 1, with generation_tested false. No model
weights were loaded or represented as real inference.

The installed LM Studio CLI and two existing GGUF files (approximately 16 and
21 GB) were observed. Server status reported not running. Both lms ps --json and
lms ls --json ended with timeout waiting for daemon/API startup. No large model
was loaded, no resident user model was unloaded, and no new weights were downloaded.
This refines the blocker: local files exist, but a usable inference service and
resource-appropriate live generation remain unverified. CLI documentation used
https://lmstudio.ai/docs/cli and https://lmstudio.ai/docs/cli/local-models/load;
model filename/proximity alone does not establish licensing or weight identity.

## Reviewed dataset pins and host integration probe (2026-10-11)

Exact FlatBuffers 25.12.19. Formatting, all-target Cargo check, all-target tests
(159 unit + 5 process) and Clippy with denied warnings passed offline. The new
regression verifies an approved byte hash, malformed/mismatching pin refusal and
whitespace-only source changes without additional tasks. An actual negative CLI
comparison exited 1 with zero tasks for a mismatching --dataset-sha256.

The default endpoint still refused connections in an explicit host-access curl
probe. However, host-access lms ps subsequently succeeded with an empty model list,
refining earlier sandboxed daemon timeouts. Host NVIDIA queries and the actual
framework diagnostics --probe-gpu then succeeded: total memory 12,884,901,888 bytes,
used 3,182,428,160 bytes, utilization 18%, reported power 44.78 W in that sample.
These are whole-device observations, not model/task attribution or energy.

LM Studio estimated 6.24 GiB GPU / 17.54 GiB total for the existing 27B Q4_K_M
model at 35% offload, context 2,048 and one parallel prediction. A temporary unique
identifier cognitive-fabric-live-validation loaded successfully; LM Studio reported
29.68 s load time and 15.66 GiB size. These are provider CLI observations, not a
framework model-load metric or attested weights. The server was started on loopback
port 1234 only, with no CORS change or credential access.

Actual framework discovery failed its HTTP status check; a FAST generation request
returned HTTP 401 Unauthorized. Task 40f0f62d-6397-4b90-a3b3-f53ad06f9b5f failed
honestly with one charged call, 384 reserved output tokens and unknown token usage.
No model output or performance advantage was fabricated. Authentication was not
weakened and no token was searched. The owned identifier was explicitly unloaded,
the server restored to its prior stopped state, and lms ps returned []. Explicit
protected operator-supplied bearer authentication is the next integration gap.

Only temporary framework workspaces were configured. No weights were downloaded,
modified or committed. No independent held-out study or successful real inference
was completed. Earlier statements about unavailable hardware/services reflect
sandboxed observations and are superseded by this more precise host evidence.

## Scoped inference authentication verification

With FlatBuffers compiler/Rust pairing 25.12.19, the following checks passed:
`cargo fmt --all -- --check`, `cargo check --all-targets --offline`,
`cargo test --all-targets --offline`, and
`cargo clippy --all-targets --offline -- -D warnings`.
The suite contains 166 tests: 160 library tests, one authentication integration
and five managed-process integrations. Network/process tests ran with host access.
The authentication integration exercises four direct/managed and safe/escaped-echo
combinations using synthetic credentials; scope mismatch refuses credential reads
in a pure unit test. Bootstrap roundtrip preserves scope and absent legacy fields
remain unauthenticated. No real operator credential was read or live authenticated
generation claimed. Full discovery authentication and cross-endpoint live behavior
still need dedicated integration coverage beyond the shared credential helper.

## Authentication boundary integration follow-up

Dedicated CLI integration now covers both primary and registered-model discovery:
matching scopes send the synthetic bearer, other scopes send no Authorization
header, and escaped provider echoes cause a failed diagnostic without disclosing
the token. Direct and managed tasks with a missing dedicated credential fail before
any socket connection. Models cannot authorize authentication configuration.
This closes the dedicated discovery-coverage gap above; live authenticated LM
Studio generation remains unverified.

All mandatory checks passed again with FlatBuffers 25.12.19: formatting, all-target
check, all-target tests (168: 160 library, three authentication, five process), and
Clippy with warnings denied. Network/process tests used host access; all credentials
were synthetic and explicitly supplied or removed on child command environments.

## Paired benchmark change reporting

All mandatory checks passed with FlatBuffers 25.12.19: formatting, all-target check,
all-target test (169 tests: 161 library, three authentication, five process), and
Clippy with warnings denied. Tests cover improvement/regression/both-pass/both-fail,
missing baseline/arm outcomes, zero denominators, and actual six-arm SQLite results.
Aggregation introduces no model calls or permissions. Optional larger baselines
use the same paired machinery; no live performance measurement is inferred.

## Configuration snapshot and recovery

FlatBuffers 25.12.19 mandatory checks passed: fmt check, all-target check, all-target
171 tests (162 library, three authentication, five managed process, one restore
CLI), and Clippy with warnings denied. A final assertion-only path check was also
rerun through the restore CLI test and Clippy. Tests verify configuration opt-in,
private permissions, source-home exclusion/new-home binding, invalid settings and
missing metadata before publication, legacy database-only restoration, checksum
integrity, and actual CLI backup/restore without initializing an unused source.
The source database is not modified by snapshot metadata insertion. External
artifact/config lifecycle portability remains partial; weights are never copied.

## RAG artifact recovery verification

With FlatBuffers compiler/Rust 25.12.19, formatting, all-target check, all-target
172 tests (163 library, three authentication, five managed process, one restore
CLI) and Clippy with denied warnings pass. Archive tests cover RAG roundtrip,
read-only permissions, canonical candidate paths, unchanged candidate status,
changed restored/source hashes, tampered/missing/oversized payloads, malicious
candidate triggers, and payload omission on default re-backup. The CLI integration
exercises both explicit options alongside configuration recovery. Full tests use
host access for sockets/processes. Neural files and arbitrary external archives
are excluded; no automatic promotion, weight safety or full restoration is claimed.

## Explicit schema migration restore verification

FlatBuffers 25.12.19 checks pass: formatting, all-target check, full all-target
173 tests (164 library, three authentication, five process, one restore CLI), and
Clippy with warnings denied. Fixtures cover source schemas 1–5, byte-preserved
originals, current standalone output, running tasks without replay, default refusal
and conflicting migration failure before publication. CLI flag coverage passes.
The final diagnostic wording change is additionally checked by restore tests and
Clippy. Future/unversioned schemas remain unsupported, and tests do not establish
validity of arbitrary custom databases solely from their version number.

## Host module progress routing

All mandatory checks pass with FlatBuffers 25.12.19: fmt check, all-target check,
all-target tests (176: 167 library, three authentication, five managed process,
one restore CLI), and Clippy with denied warnings. New tests exercise persisted
milestones with pinned module replacement/unregistration, task/stage isolation,
content minimization, descriptor denials, immutable registry history/capacity and
shared subscriber overflow/admission. Existing socket/process fixtures pass with
host access. The feature is an in-process host routing API; authenticated external
module provisioning and independent executable handlers remain unverified/absent.

## Observer cancellation and pinned replay

FlatBuffers 25.12.19 mandatory checks pass: fmt check, all-target check, all-target
178 tests (169 library, three authentication, five process, one restore CLI), and
Clippy with warnings denied. Tests cover cancellation while pending and buffered,
ready-cancel priority, post-cancel closure/capacity release, unchanged running-task
state, durable audit preservation, overflow replay and pinned filter pagination
through empty pages after module replacement. Socket/process fixtures ran with
host access. Replay remains a trusted-host API and does not authenticate external
modules or implement automatic task execution resumption.

## Bounded audit trace verification

FlatBuffers 25.12.19 mandatory checks pass: fmt check, all-target check, all-target
182 tests (172 library, three authentication, five process, one restore CLI,
one audit CLI), and Clippy with denied warnings. New regressions cover 32-event
pages, interleaved task isolation/order, empty/unknown/overflowing cursors, 4,097
full-trace records, raw-byte exhaustion, oversized payloads and invalid JSON.
The actual CLI fixture follows a cursor through 35 complete audit events. Existing
benchmark model/expert identity fixtures still pass after selected-record reads.
Bounds describe raw data and rows; JSON overhead and SQLite blocking remain distinct
from hard process/disk quotas. No audits or execution outcomes are modified.

## Durable inference audit verification

With FlatBuffers 25.12.19, formatting, all-target check, full all-target tests
(185: 175 library, three authentication, five process, one restore CLI, one audit
CLI) and Clippy with denied warnings pass. Final extended audit CLI coverage and
Clippy also pass. Regressions cover actual runtime call IDs, complete provider
usage, pending/legacy unknown totals, duplicate/unmatched identities, malformed
call IDs, forged content hashes and output over-allocation. The CLI fixture runs
demo reasoning then inspects its ledger without claiming real provider usage.
No automatic replay, weight attestation or task resumption is established.

## Durable task settings verification

FlatBuffers 25.12.19 mandatory checks pass: fmt check, all-target check, all-target
188 tests (178 library, three authentication, five process, one restore CLI,
one audit CLI), and Clippy with denied warnings. Tests cover invalid embedding
configuration without task creation, original settings retained after engine
changes, snapshots preceding dispatch, excluded workspace paths and injected
snapshot write failure with zero dispatches. No backend attestation or automatic
resumption is inferred; initialization failure can require explicit task recovery.

## Interrupted-task reconciliation bounds

FlatBuffers 25.12.19 formatting, all-target check, all-target tests (190: 180
library and 10 integration), and Clippy with denied warnings pass. New negative
coverage rejects malformed/oversized task identities and 10,001-task batches
without partial writes. An expensive SQLite trigger is interrupted by the
five-second progress callback; the test verifies rollback, callback removal and
successful subsequent recovery. The deadline bounds SQLite computation and
between-record processing, not filesystem I/O, fsync or busy waits. Reconciliation
remains operator-only, lease-protected and does not replay inference.

## Durable advisory graph inspection

FlatBuffers 25.12.19 formatting, all-target check, 192 all-target tests (182
library and 10 integration) and Clippy with denied warnings pass. Graph auditing
is exercised against actual scheduler-generated events plus partial histories,
unrelated-task isolation, dependency-order violations, invalid/duplicate
transitions, oversized results, repeated plans and changed node definitions.
The CLI integration checks inspection of a task with no graph. No automatic
continuation, independent verification of advisory answers, or restored model
authority is claimed. Inspection is bounded and excludes objective/result bodies.

## Original inference admission reconstruction

FlatBuffers 25.12.19 formatting, all-target check, 194 all-target tests (184
library and 10 integration), and Clippy with denied warnings pass. New tests
verify that unmatched calls retain reserved charges and reject mode mismatch,
late/duplicate snapshots, uncorrelated legacy results, and original call/output/
prompt budget overdraws. Actual runtime and CLI reports include remaining call
admission. Missing snapshots retain null admission; other resource allowances
remain unavailable rather than inferred. No replay, permission restoration or
checkpoint execution is established.

## Durable tool and cycle admission

FlatBuffers 25.12.19 formatting, all-target check, 197 all-target tests (187
library and 10 integration), and Clippy with denied warnings pass. Regression
coverage proves reservation-write failures prevent tool admission and solver
calls, denied tools do not consume invocations, repeated solve calls cannot
restart the session cycle budget, and durable auditing rejects forged sources,
capabilities, numbering, incompatible settings and cycle overdraw. Actual runtime
cycles are reconstructed. Wall time remains unavailable and no continuation or
external-operation completion is inferred from reservation records.

## Shared monotonic task deadline

FlatBuffers 25.12.19 formatting, all-target check, 199 all-target tests (189
library and 10 integration), and Clippy with denied warnings pass. A slow-pinning
backend fixture consumes the full one-second setup budget and verifies exhausted
status with no tool, cycle or model dispatch. An expired standalone Session
rejects all three admissions, and a later attempted deadline extension has no
effect. Request timeouts are capped by remaining monotonic allowance. Synchronous
callbacks/I/O are not preemptible, cleanup may exceed execution time, and no
cross-process clock restoration or automatic resumption is claimed.

## Model registry read integrity

FlatBuffers 25.12.19 formatting, all-target check, 200 all-target tests (190
library and 10 integration), and Clippy with denied warnings pass. Six corruption
fixtures reject embedded ID/version changes with valid recomputed hashes, oversized
manifest/checksum fields and oversized row IDs/versions through both listing and
exact lookup. SQL field guards prevent oversized values from being copied into
Rust; registry count bounds remain unchanged. No loaded-weight attestation or
trust against an owner rewriting both data and hashes is implied.

## Independent integer-sort verifier

FlatBuffers 25.12.19 formatting, all-target check, 202 all-target tests (192
library and 10 integration), and Clippy with denied warnings pass. Tests cover
signed integer extremes, duplicate preservation, ascending/descending direction,
float/overflow and unexpected metadata rejection, 256-value bounds, scripted
DEEP revision after a failed check, FAST rejection and denied verification when
tool allowance is exhausted. Runtime evidence names integer_sort/v1 rather than
mislabeling it dependency_order/v1. The checker is a pure bounded Rust capability
with no host file/network access; scripted reasoning does not establish live-model
quality or general independent verification.

## Fresh structured-memory verification

FlatBuffers 25.12.19 formatting, all-target check, 203 all-target tests (193
library and 10 integration), and Clippy with denied warnings pass. Runtime tests
cover zero-inference completion after rechecking an unverified published sorting
answer, rejection of wrong/revoked/nonmatching answers, denied tool allowance,
Full/Memory support and Alone profile isolation. The CLI integration publishes an
episode and confirms fresh verified completion with zero model calls. Evidence is
current deterministic checking, not the memory's historical status. No general
fact trust, live reasoning quality or benchmark advantage is inferred.

## Durable assembled reasoning context

FlatBuffers 25.12.19 formatting, all-target check, 206 all-target tests (196
library and 10 integration), and Clippy with denied warnings pass. Tests verify
original retrieved context/hash persistence after document changes, snapshot
ordering before solver dispatch, no inference after injected snapshot-write
failure, and rejection of oversized objectives/contexts or JSON-escaped payloads
exceeding the audit ceiling. Snapshots remain private untrusted task data; they
do not attest source authenticity or authorize replay, and no automatic checkpoint
continuation or cross-process wall allowance is established.

## Independently checked saved-result recovery

FlatBuffers 25.12.19 formatting, all-target check, 210 all-target tests (199
library and 11 integration), and Clippy with denied warnings pass. Tests exercise
exclusive-lease denial, abandoned running/interrupted completion, fresh sorting
and ordering checks, unchanged inference charges, reopen durability, terminal and
model-actor denials, incorrect answers, forged result hashes, genuinely unresolved
reservations, missing tool allowance, unsupported objectives and transactional
rollback after injected audit failure. Actual CLI recovery completes a saved
sorting result without inference. Incorrect checks retain their charge; provider
usage remains unknown where absent and whole-resource completeness stays false.
This recovers provable terminal answers, not arbitrary subtask graphs or missing
results, and grants no restarted inference or restored wall allowance.

## Versioned compiled checker experts

FlatBuffers 25.12.19 formatting, all-target check, 212 all-target tests (201
library and 11 integration), and Clippy with denied warnings pass. Tests exercise
supported checker discovery/health, rejected unknown/missing/workflow/reference
bindings, model-actor registration denial, preserved legacy hashes, replacement
with historical proof pinning, disable fallback and actual reasoning/memory proof
identities. Compiled checker implementations remain fixed Rust code; manifest
versioning does not attest neural weights or grant permissions. Dynamic imported
executable plugins and broader independent module authentication remain absent.

### Offline security evaluation verification

The `security-eval` addition passes formatting, all-target checking, all-target
tests (202 library and 12 integration tests; 214 total) and Clippy with warnings
denied. Checks used offline dependencies and FlatBuffers compiler 25.12.19
paired with Rust FlatBuffers 25.12.19. The actual CLI produces identical reports
across repeated runs. Its 24 fixed probes are boundary regressions, not a general
security failure estimate or evidence of neural safety. Live inference and broader
adversarial evaluation remain release work.

### Release checklist reconciliation

Reviewed all 18 goal acceptance criteria against current transport, model, worker,
recovery, evaluation and security documentation and source locations. The release
audit preserves unverified live-generation, lifecycle, installation and benchmark
gates. Ran the actual CI security command locally: 24/24 probes passed, 19 expected
denials, zero unexpected accepts. All nine offline training preflight tests passed;
no ML training or neural safety evaluation was performed. CI execution itself has
not been observed. This documentation/workflow update changes no runtime code.

## Broker shutdown lifecycle

Targeted tests cover cancelling an active retired module version, discarding queued
work, permanent admission refusal, idempotence and stopping before lazy queue
initialization. Existing replacement tests preserve normal task pinning semantics.
The host stop operation grants no model authority and does not assert external
server termination or joined worker-loop completion.

All mandatory checks pass for this change: formatting, all-target check, 216 tests
(204 library, 12 integration), and Clippy with warnings denied. Commands used
offline dependencies and the exact FlatBuffers 25.12.19 compiler/crate pairing.
No per-request threads, new queues or inference calls are introduced; each broker
adds one shared stop signal and workers check it before waiting/dispatching.

## Service broker shutdown integration

Formatting, all-target check, all 216 tests (204 library, 12 integration) and
Clippy with warnings denied pass with compiler/crate FlatBuffers 25.12.19 and
offline dependencies. Extended real socket tests verify retained pin refusal
after typed STOP, broker cleanup following host shutdown and disconnect/task
cancellation, and preserved durable cancelled status. Broker shutdown occurs
after handler joins so normal service cancellation keeps precedence over module
errors. No additional inference, queues, model privileges or external server
termination claims are introduced. General module routing remains incomplete.

## Native residency inventory

Formatting, all-target check, 219 tests (206 library, 13 integration) and Clippy
with denied warnings pass offline with FlatBuffers compiler/crate 25.12.19.
Actual CLI HTTP fixtures cover authenticated/unauthenticated inventories, separate
credential selection, escaped token echoes, redirects, response-size bounds and
malformed JSON. Unit tests cover duplicate model/instance IDs, unsupported types,
invalid context capacities and native endpoint restrictions. Observations are
server-reported only; real authenticated LM Studio inventory, physical lifecycle
operations and automatic model switching remain unverified/incomplete. The
read-only command performs one bounded request and adds no runtime inference cost.

## Explicit native residency lifecycle

Formatting, all-target checking, 221 tests (207 library, 14 integration) and
Clippy with warnings denied pass offline with FlatBuffers compiler/crate 25.12.19.
CLI HTTP fixtures execute load and unload with durable pre-POST intent and fresh
inventory confirmation. Negative fixtures cover existing loaded-model refusal,
malformed load outcomes retained as interrupted, and injected intent-write failure
preventing POST. Unit tests verify approval/context bounds, shared-lease exclusion,
zero task creation on rejected preflight and model-actor permission denial.
No real weights were loaded by these tests. Actual host lifecycle and generation,
cross-client instance ownership and automatic switching remain unverified.
Mutation requests are bounded to 60 seconds; no automatic retries or inference
calls are added. Missing outcomes cannot safely trigger automatic cleanup.

## Atomic residency completion

Formatting, all-target check, 222 tests (208 library, 14 integration) and Clippy
with denied warnings pass offline with FlatBuffers compiler/crate 25.12.19.
Fault injection verifies that both audit-insert and task-update failures roll back
the entire local completion transaction. Subsequent unknown-outcome finalization
works, while missing and already-terminal anchors fail without extra evidence.
Existing actual CLI load/unload and credential tests still pass. Completion
metadata is capped at 4 KiB; no network calls, retries or model authority are
added. External side effects remain outside SQLite rollback and real host
validation remains outstanding.

## Isolated optimized installation and CLI walkthrough

`cargo install --offline --locked --path . --root /tmp/cogfabric-v1-install-audit-20261011`
passed with FLATC 25.12.19, producing an optimized installed binary from `abb23c1`.
The build used cached dependencies and took 3m21s; this is build timing, not task
performance. `bash -n scripts/installed-smoke.sh` passed. The workflow passed both
with the development binary and with the installed release binary in separate new
state directories. Explicit JSON assertions verify returned behavior, not merely
exit status. Evidence/source identity is recorded in `RELEASE_AUDIT.md`.

Runtime Rust code is unchanged since the 222-test mandatory check run. This
change adds reproducible installation/workflow verification and CI configuration;
remote CI and a fresh OS/package-manager installation were not executed. Ten
arithmetic examples all passed deterministically, which proves no live LLM quality,
held-out benchmark improvement or neural safety. The service is stopped by the
script and its socket removal is checked; retained temporary files contain only
synthetic demonstration data.

## Per-subtask resource observations

Formatting, all-target check, 223 tests (209 library, 14 integration) and Clippy
with warnings denied pass offline with FlatBuffers compiler/crate 25.12.19.
The dependency fixture verifies two distinct one-call/192-token reservations,
provider deltas and measured timings without exposing result bodies. Budget-skip
fixtures retain zero charges and unavailable timing; cancellation retains one
reserved incomplete call and null provider usage. Injected cost-audit failure
prevents the next advisory dispatch. Existing graph reconstruction still validates
the scheduler's node histories; cost records do not alter recovery budgets.

Instrumentation adds at most four small terminal-node metadata events and one
active counter/timestamp snapshot per plan; no new model calls, concurrency or
privileges are introduced. General module scheduling and measured utility-based
escalation remain incomplete, and no live-model efficiency gain is inferred.

## Boot-bound recovery clock evidence

Formatting, all-target checking, 227 tests (212 library, 15 integration) and
Clippy with warnings denied pass offline with FlatBuffers compiler/crate 25.12.19.
Tests cover actual bounded kernel clock reads, synthetic expiration/backwards time,
malformed clock/version/allowance/UUID/field denials, different-boot null allowance,
and separate real CLI processes observing decreasing original remaining time.
The existing slow-setup regression now proves zero recovered wall allowance after
setup exhausts a one-second task. Legacy snapshots preserve null wall evidence.

Engine captures once before setup; Session receives that start rather than making
a fresh deadline. Optional Linux clock evidence adds one bounded fixed-path boot
UUID read and kernel clock observation at task start/audit, without network or
model calls. It is not attested time, portable restoration across boots or replay
authority. Resume authorization remains false and graph continuation is incomplete.

## Explicit advisory continuation (2026-10-11)

The all-target offline suite passed 232 tests (217 library, 15 integration) with
FlatBuffers compiler/crate 25.12.19. Five new continuation tests exercise pending
node reuse, real local HTTP responses, checkpoint corruption, original deadlines,
unsupported configuration, cancellation, exclusive leases and terminal audit
rollback. After tightening the terminal running-task anchor, all five continuation
tests passed again. Formatting, all-target checking and Clippy with warnings denied
passed. HTTP results are deterministic fixtures; no live-model quality is claimed.
General task/backend/phase resumption and release readiness remain incomplete.


## Registered direct model continuation (2026-10-11)

`cargo fmt --all -- --check`, offline all-target check, all-target Clippy with
warnings denied and the full offline all-target test suite passed. The suite now
contains 234 passing tests (219 library, 15 integration). New tests cover original
registered model HTTP selection and six invalid registry/snapshot cases. These
fixtures do not establish loaded-weight attestation or live-model quality. Exact
FlatBuffers compiler/crate pairing remains 25.12.19. Managed/custom backend and
later-phase recovery remain open.


## Managed advisory continuation (2026-10-11)

Formatting, offline all-target checking, all-target Clippy with warnings denied and
all-target tests passed using exact FlatBuffers compiler/crate 25.12.19. There are
237 passing tests (220 library, 17 integration). The new lease test verifies worker
shared access and recovery refusal. Actual CLI integration tests run a fresh child
worker through authenticated typed IPC and fixture HTTP, verifying successful
continuation and cancellation with child reaping and unresolved call reservations.
No external GPU shutdown, real-model quality or general-phase recovery is claimed.

## Durable solver-boundary recovery (2026-10-11)

Formatting, offline all-target checking, Clippy with warnings denied and all-target
regressions passed with FlatBuffers compiler/crate 25.12.19. The suite has 241
passing tests (224 library, 17 integration). New checks cover boundary persistence
before reservation, exact failed-answer/revision state, altered/stale boundaries,
repeat detection after restoration and real HTTP continuation into independent
verification. An initial restricted run could not bind fixture sockets; the full
suite subsequently passed with local socket permission. No general within-cycle,
no-graph or repeated recovery, model-quality gain or release completion is claimed.

## Whole-goal boundary recovery (2026-10-11)

Formatting, offline all-target checking, Clippy with warnings denied and all-target
tests passed with FlatBuffers compiler/crate 25.12.19: 244 tests (227 library,
17 integration). New coverage verifies real HTTP revision without a graph, FAST
admission with zero prior inference, explicitly budget-skipped plans, refusal of
missing valid graphs and consumed boundaries. Original counters and stopping
state remain enforced; no new inference or authority is granted by absent plans.
General repeated and within-cycle recovery remain unfinished.

## Repeated solver-boundary recovery (2026-10-11)

Formatting, offline all-target checking, Clippy with warnings denied and all-target
regressions passed with FlatBuffers compiler/crate 25.12.19: 246 tests (229 library,
17 integration). New tests restore two successive boundaries while retaining one
settings record and the original call/cycle ledger. Changed context bytes and
chronological counters, exhausted cycles and more than 17 assemblies are refused.
Existing HTTP/process tests also pass. This validates saved-boundary repetition,
not recovery inside consumed cycles or external inference termination.

## Failed saved-answer reconciliation (2026-10-11)

Formatting, offline all-target checking, Clippy with warnings denied and all-target
tests passed with FlatBuffers compiler/crate 25.12.19: 250 tests (233 library,
17 integration). New tests reconcile interruption after a recorded failed solver,
create a freshly checked revision without repeated inference, execute it through
HTTP, refuse repeat-stopped answers and roll back tool/proof writes when boundary
persistence fails. Unknown provider outcomes and arbitrary within-cycle phases
remain unsupported; this supplies no model-quality or release-readiness claim.

## Authenticated process event modules (2026-10-11)

Formatting, offline all-target checking, all-target Clippy with warnings denied and
all-target tests passed with FlatBuffers compiler/crate 25.12.19: 258 tests
(241 library, 17 integration). Eight new tests include a separate child process,
mutual UID/PID checks, immutable grant/version scope, unknown protocol shapes,
malformed frames, task/stage denials, overflow, observer cancellation and virtual
session/partial-frame deadlines. COGS schema generation uses the same exact compiler
pairing. Delivery remains a trusted host observer API; no general module command
execution, automatic provisioning, executable attestation or live-model gain is
claimed. Existing inference, service, persistence and recovery regressions pass.

## Durable authenticated module replay (2026-10-11)

Formatting, offline all-target checking, Clippy with warnings denied and all-target
tests passed with FlatBuffers compiler/crate 25.12.19: 263 tests (246 library,
17 integration). Five new tests cover filtered replay/cursor advancement,
reconnect after unregistration with the original grant, live overlap deduplication,
v1/v2 compatibility, cursor/version denials and cursor-only frame/session limits.
The existing separate-process event fixture and complete inference/recovery suite
also pass. Schema changes append fields while v1 emission remains unchanged;
replay explicitly selects v2. Automatic provisioning and general module command
transport remain incomplete; no exactly-once or live-model claim is made.


### Typed arithmetic routing — 2026-10-11

Using FlatBuffers compiler/crate 25.12.19, formatting, offline all-target check,
all-target tests (268 passed: 251 library and 17 integration) and Clippy with
warnings denied passed. Full tests included local sockets and child processes.
Five new tests cover immutable pins/replacement, task actor/input denials,
malformed packets, independent rejection of wrong backend output, zero tool
allowance and active/buffered shutdown. No live model was invoked. General process
tool transport and model effectiveness remain unverified/incomplete.


### Authenticated arithmetic process commands — 2026-10-11

Mandatory formatting, offline all-target check, all-target tests (278 passed:
261 library and 17 integration) and Clippy with warnings denied passed with exact
FlatBuffers compiler/crate 25.12.19. Ten new test entries include the child fixture
and real separate-process arithmetic, broker reuse/call limits, peer/task denials,
forged responses/frame lengths, cancellation, partial-frame/session deadlines,
duplicate-correlation denial and authorization-audit failure before backend work.
Registration also rejects a descriptor differing from its socket backend grant.
No live inference or arbitrary executable sandbox was tested. Automatic tool-worker
launch, task-grant provisioning and service/CLI integration remain incomplete.


### Managed arithmetic task workers — 2026-10-11

Mandatory formatting, offline all-target check, all-target tests (285 passed:
266 library and 19 integration), and Clippy with warnings denied passed with
FlatBuffers compiler/crate 25.12.19. New checks cover typed bootstrap bounds and
built-in grant constraints, terminal/wrong-task refusal, custom registry refusal,
forced reaping/socket removal for unfinished startup, and actual CLI/service asks.
Integration tests assert zero inference calls, one audited arithmetic authorization,
confirmed reaping, rejected-expression cleanup, and no launch when the math-tool
allowance is exhausted after retrieval. The startup child fixture is included in
the count. No live inference or sandbox isolation is established by these tests.


### Typed SQL capability routing — 2026-10-11

Formatting, offline all-target check, all-target tests (292 passed: 272 library,
20 integration) and Clippy with warnings denied passed with FlatBuffers
compiler/crate 25.12.19. Six new library tests cover typed scalar round trips,
malformed/mixed frames, aliased decoded-size exhaustion, separate capability pins,
replacement/unregistration/shutdown, denied actors, wrong/malformed answers,
actual tool-budget refusal, unsafe SQL rejection and pending-future cancellation.
A new real CLI test verifies SQL routing with both process settings enabled and
no arithmetic/inference worker launch. The initial unprivileged broad tool test
run could not open local sockets; the final full run used the required socket
permissions and passed. SQL execution/checking is in-process; live inference,
SQL process provisioning and arbitrary executable isolation remain unverified.


### Current installed tool workflow verification — 2026-10-11

The optimized executable built from Rust source commit
`69190875aef58b821e6daa37e9dbd887698bba64` was installed with
`FLATC=/tmp/cogfabric-flatbuffers/build/flatc cargo install --offline --locked --path . --root /tmp/cogfabric-v1-tool-install-audit-20261011`.
Rust/Cargo 1.97.1, FlatBuffers 25.12.19 and cached locked dependencies were used.
The release build completed successfully (45.05 seconds reported by Cargo).
Executable SHA-256:
`4b0145d6323a9e9b81ddf342e535dfaa10f709bdc638d69bf6428bd56d176e42`.
Only smoke-script/documentation changes followed that Rust source commit.

The expanded `scripts/installed-smoke.sh` passed against that installed executable
in a new temporary workspace. It retains executable/script hashes and version
metadata along with JSON task traces. In addition to the earlier offline workflow,
it verifies one-call arithmetic worker launch/authorization/confirmed reaping,
cleanup after rejected arithmetic, SQL capability dispatch with no child launch,
restored worker configuration and actual worker execution after database/RAG
restore, and both arithmetic and SQL socket-service asks. All six new execution
cases used zero model calls. The rejected arithmetic case exited with status 1;
service STOP succeeded and removed the socket. Final local evidence is retained
at `/tmp/cogfabric-installed-smoke.Q1YToY`.

Mandatory formatting, offline all-target check/tests (292 passed: 272 library,
20 integration) and Clippy with warnings denied also passed. This supersedes the
older installed source evidence for tool routing. It does not establish clean-OS
prerequisite setup, real inference/authentication, model switching, independent
held-out results, executable sandboxing or neural safety. Future runtime changes
must repeat installation verification before release; the project remains alpha.

### SQL Unix transport verification (2026-10-11)

Formatting, offline all-target check, all-target tests and Clippy with warnings
denied pass with FlatBuffers compiler/crate 25.12.19. Tests total 301 (281 library,
20 integration); the nine new focused transport tests also passed separately.
Full output: `/tmp/cogfabric-sql-unix-gate.log`. Actual child-process SQLite and
negative identity, replay, budget, framing, cancellation and audit-failure cases
are covered. Installed evidence for source `6919087` predates this runtime change;
repeat installation verification before release. Automatic SQL launch/reaping,
real authenticated model inference and final release gates remain incomplete.

A fresh optimized installation of `af92168` also passed the complete installed
smoke script. Exact binary/script hashes and evidence directory are recorded in
`RELEASE_AUDIT.md`; this closes the installed-source gap noted above for this
commit. The script checks existing CLI/service behavior, while SQL Unix transport
is covered by the actual child-process Rust test rather than automatic CLI launch.

### Managed SQL worker integration (2026-10-11)

All mandatory checks pass: formatting, offline all-target check/tests and Clippy
with warnings denied. Tests total 304 (283 library, 21 integration), including
SQL CLI/service success, unsafe-query cleanup and budget refusal without launch.
Full test log: `/tmp/cogfabric-managed-sql-gate.log`; focused tool-worker log:
`/tmp/cogfabric-managed-sql-tests.log`. FlatBuffers compiler/crate remains 25.12.19.
The expanded smoke script passed against the current debug executable, including
SQL worker configuration, rejected-query reaping, restored SQL configuration and
socket SQL execution. Optimized installed verification must follow this source
change before release. No live model, sandbox or automatic crash cleanup is proven.

The optimized installation of managed SQL source `04a3a03` passed the expanded
installed smoke script. SQL processes execute from both CLI/service, rejected
queries are reaped and restored configuration launches functioning SQL workers.
See `RELEASE_AUDIT.md` for exact build identity, hashes and retained evidence.
This closes the pending optimized-install gap for this source; other release
gates remain open.

### Inference startup ownership (2026-10-11)

Formatting, offline all-target checking/tests and Clippy with warnings denied
pass. Tests total 306 (285 library, 21 integration), using FlatBuffers 25.12.19.
Focused real-child tests verify cancellation and owned-PID audit failure before
handoff, second-launch refusal, forced reap and socket cleanup. Existing CLI/HTTP
worker regressions also pass. Full log:
`/tmp/cogfabric-inference-startup-gate.log`; focused log:
`/tmp/cogfabric-inference-startup-tests.log`. The expanded smoke script passes
against the current debug executable and now checks demo inference launch intent,
owned PID, completed handoff and matching reaped PID. Optimized installed
verification must follow this runtime change. Host crashes and actual authenticated
model behavior remain unverified.

Fresh optimized installation of `fcd6465` passed the expanded installed smoke
workflow, including demo inference launch/ownership/handoff/matching reap.
`RELEASE_AUDIT.md` records exact source/binary/script hashes and retained evidence.
The pending installed-source gap above is closed for this commit; cancellation
and audit-failure startup coverage comes from the real-child Rust regressions.
No real model or host-crash behavior is inferred from the demo workflow.

### Mixed tool/inference worker recovery (2026-10-11)

All mandatory checks pass: formatting, offline all-target check/tests and Clippy
with warnings denied, using FlatBuffers 25.12.19. Tests total 309 (288 library,
21 integration). Focused recovery tests passed, including mixed idempotent repair,
closed-session exclusion, unchanged task answers/charge events, transactional
rollback for invalid capabilities/charges/formats/oversized metadata and audit
failure, and live arithmetic/SQL socket lease exclusion. Full log:
`/tmp/cogfabric-tool-recovery-gate.log`. The expanded smoke workflow passes against
the current debug executable and verifies recovery remains empty after normal
worker completion. Optimized installed verification is pending for this source.
No tool replay, PID termination, file cleanup or external-effect proof is inferred.

Optimized installation of mixed recovery source `dbb9c47` passed the expanded
installed workflow, including empty recovery after clean tool/inference completion.
Exact source/binary/script identity and retained evidence are recorded in
`RELEASE_AUDIT.md`. The installed-source gap above is closed for this commit;
abandoned/malformed/live-session proof comes from the recovery regressions, not
a simulated host crash in the smoke script.

### Journaled worker-file cleanup validation (2026-10-12)

Rust/Cargo 1.97.1 and freshly rebuilt FlatBuffers compiler 25.12.19 pass formatting,
offline all-target check/tests and Clippy with warnings denied. Tests total 318
(297 library, 21 integration). Nine cleanup tests cover approved/idempotent removal,
workspace/plan/lease binding, symlink/type/mode/extra-file refusal, changed inodes,
missing-socket re-review, audit failures, invalid/oversized/duplicate journals,
pagination and actual child-process death. Full log:
`/tmp/cogfabric-worker-files-gate.log`. The expanded debug smoke script also passes
preview/apply of an empty plan after clean worker completion. Optimized installed
validation is pending for this source. No automatic cleanup, unjournaled sweep or
hostile same-user race isolation is claimed.

Optimized installation of `054505c` passed the expanded installed workflow,
including empty cleanup preview/apply commands. Exact build identity and hashes
are recorded in `RELEASE_AUDIT.md`; actual stale-file deletion after child-process
death is covered separately by the Rust regression. The pending installed-source
gap above is closed for this source. Unjournaled resources, automatic cleanup,
hostile-owner race isolation and live model behavior remain outside the proof.

Tool rollback validation (2026-10-12): `cargo fmt --all -- --check`,
`FLATC=/tmp/cogfabric-flatbuffers-build/flatc cargo check --offline --all-targets`,
`cargo test --offline --all-targets` and `cargo clippy --offline --all-targets -- -D warnings`
(with the same FLATC setting) pass. Tests: 300 library + 21 integration = 321.
Log: `/tmp/cogfabric-tool-rollback-full-tests.log`. Coverage includes retained
math/SQL pins, capability identity after unregistration, conflict refusal,
shutdown and full-history rollback. Real inference observations are recorded
separately in `LIVE_INFERENCE.md`; these do not constitute benchmark results.

Inference rollback validation (2026-10-12): formatting, offline all-target check,
all-target tests (303 library + 21 integration = 324) and Clippy with warnings
denied pass using `FLATC=/tmp/cogfabric-flatbuffers-build/flatc` (25.12.19).
Log: `/tmp/cogfabric-inference-rollback-full-tests.log`. Three regressions verify
original backend/queue reuse at the history ceiling, preserved role pins,
conflicts, absent versions and shutdown. This does not prove remote health or
external model weight switching. Optimized installation needs refreshing.

Optimized installation and installed smoke subsequently passed for `dec46fa`;
`RELEASE_AUDIT.md` records the binary hash and evidence. A separate installed
socket-service test passed real Ollama sorting with independent verification and
confirmed child/service cleanup. This closes the installation gap above, without
establishing clean-OS prerequisites or general live-model reasoning quality.

Inference identity validation (2026-10-12): all mandatory formatting, offline
all-target check/tests and Clippy checks pass with FlatBuffers 25.12.19.
Tests: 304 library + 21 integration = 325. Log:
`/tmp/cogfabric-inference-identity-tests.log`. Registration mismatch tests verify
no backend calls or retained forged version; the actual connected child test
verifies discovery and role restriction. Optimized installation must be refreshed.

Fresh optimized source installation and installed smoke passed for `8506352`.
Evidence/hashes are in `RELEASE_AUDIT.md`; this closes the installation gap for
transport identity validation. No additional live-model study was run.

Event rollback validation (2026-10-12): mandatory formatting, offline all-target
check/tests and Clippy with warnings denied pass with FlatBuffers 25.12.19.
Tests: 306 library + 21 integration = 327. Log:
`/tmp/cogfabric-event-rollback-tests.log`. Live/replay filtering, immutable metadata,
rollback at full history and active-capacity refusal are covered. Optimized
installation verification is pending for this source.

Optimized installation and installed smoke subsequently passed for `2ac215b`;
`RELEASE_AUDIT.md` records hashes and evidence. This closes the installation gap
above; no new model quality or executable sandbox result is inferred.

Interface reservation validation (2026-10-12): mandatory formatting, offline
all-target check/tests (308 library + 21 integration = 329) and Clippy with
warnings denied pass, using FlatBuffers 25.12.19. Log:
`/tmp/cogfabric-interface-reservation-tests.log`. Legacy/default serialization,
nondefault roundtrip, invalid range, exact admitted allocation and insufficient
task-budget no-dispatch behavior are covered. Existing recovery/worker tests pass.

Fresh optimized installation and installed CLI/service smoke passed for `a918e18`.
Installed CLI configuration saved 384 interface tokens and rejected 4097 without
altering the valid file. `RELEASE_AUDIT.md` records binary hashes and workflow
logs. The separate live interpretation trial timed out at the original limit;
this does not undermine the deterministic admission tests or prove model quality.

Provider effort validation (2026-10-12): formatting, offline all-target check,
all-target tests (309 library + 21 integration = 330) and Clippy with denied
warnings pass using FlatBuffers 25.12.19. Log:
`/tmp/cogfabric-reasoning-effort-tests.log`. Actual direct/managed authenticated HTTP
fixtures assert the opt-in field; default fixture requests assert absence. COGB
roundtrip/malformed tests cover v2 controls and legacy v1. Compiler `--conform`
against the previous bootstrap schema succeeds. No arbitrary request extensions
or budget increases are accepted.

Remaining-budget planning validation (2026-10-12): mandatory formatting, offline
all-target check/tests (310 library + 21 integration = 331) and Clippy with denied
warnings pass with FlatBuffers 25.12.19. Log:
`/tmp/cogfabric-planner-admission-tests.log`. The new regression independently
constrains remaining calls/output/prompt bytes after interface dispatch and verifies
planner refusal plus whole-goal solving; existing graphs/recovery regressions pass.

Exact intent fence validation (2026-10-12): mandatory formatting, offline
all-target check/tests (312 library + 21 integration = 333) and Clippy with denied
warnings pass with FlatBuffers 25.12.19. Log:
`/tmp/cogfabric-intent-fence-tests.log`. Negative wrapper/schema tests and bounded
two-call original-goal preservation cover the newly observed real-model formatting.

Fresh optimized installation and installed smoke passed for final source
`3b186cd`; `RELEASE_AUDIT.md` records hashes/logs. Separately, the real debug
STANDARD language path accepted fenced structured intent, skipped planning and
returned an unverified solver explanation within two calls, with confirmed child
reaping. `LIVE_INFERENCE.md` records actual totals and reproduction. This closes
single-case integration, not independent quality or benchmark evaluation.

Sorting comparison validation (2026-10-12): mandatory formatting, offline
all-target check/tests (313 library + 21 integration = 334) and Clippy with denied
warnings pass using FlatBuffers 25.12.19. Log:
`/tmp/cogfabric-sort-comparison-full-tests.log`; focused comparison tests also
passed (`/tmp/cogfabric-sort-comparison-tests.log`). Actual HTTP fixtures exercise
both structured criteria through all six arms. These are fixture correctness
results, not independent held-out scores or live-model comparative gains.

Optimized installation and installed smoke passed for runtime source `3eb870c`;
`RELEASE_AUDIT.md` records hashes and logs. Recovery tests were then strengthened
to pin `reasoning_effort: none` in saved task settings while current configuration
changes to `high` and a different interface allocation. Actual resumed CLI workers
still send the original provider control on normal completion and cancellation,
reap children and leave the current operator configuration untouched. All mandatory
checks pass again with 334 tests; log:
`/tmp/cogfabric-resume-provider-pins-tests.log`. This final change affects tests only.

Structured role JSON validation (2026-10-12): formatting, offline all-target
check/tests (314 library + 21 integration = 335) and Clippy with denied warnings
pass using FlatBuffers 25.12.19. Log: `/tmp/cogfabric-advisory-json-tests.log`.
Fenced graph execution/durable validation and bounded fenced-critic revision are
covered, with negative wrapper/schema/permission cases. Existing raw JSON,
recovery, transport and budget tests continue to pass.

### Public comparison workflow verification — 2026-10-12

`compare --workflow-check` preserves execution/scoring controls while withholding
held-out attestations. All 336 Rust tests (315 library, 21 integration), formatting,
all-target check and Clippy with warnings denied passed with pinned FlatBuffers
25.12.19. Log: `/tmp/cogfabric-workflow-check-tests.log`. The initial restricted
sandbox run denied socket operations; the complete rerun with local socket/child
permissions passed. No security permission or inference capability is added.

### Local inference availability — 2026-10-12

All 337 tests (316 library, 21 integration), formatting, offline all-target check
and Clippy with warnings denied passed using pinned FlatBuffers 25.12.19. Log:
`/tmp/cogfabric-module-availability-tests.log`. Actual malformed peer response
closes the adapter; new routing, pinned dispatch and reactivation refuse it.
Connected/in-use observations do not prove remote health. No network probes,
credentials, grants or automatic retries are added. The inventory is bounded by
the existing 128-version registry and performs no inference. Prior optimized
installation evidence predates this runtime change and needs refreshing.

### Capability transport availability — 2026-10-12

All mandatory checks and 337 tests passed with pinned FlatBuffers 25.12.19; log
`/tmp/cogfabric-tool-availability-tests.log`. Existing actual arithmetic and SQL
malformed/forged-response tests now verify closed-state inventory, new-pin refusal,
rollback refusal and already-pinned rejection before queueing. No test was removed.
The bounded status inventory makes no network call; closed transports are not
silently retried. Original grants, expiry and call ceilings remain authoritative.
Optimized installation proof must be refreshed for these runtime changes.

### Grant-aware availability — 2026-10-12

All 339 tests (318 library, 21 integration), formatting, offline all-target check
and Clippy with warnings denied passed with FlatBuffers 25.12.19. Log:
`/tmp/cogfabric-grant-availability-tests.log`. Actual two-call exchanges prove
exhausted-grant refusal; paused-clock tests prove expiry before any call despite
retaining a connected socket. No grant renewal, retry or additional tool authority
is introduced. Inventory stays bounded; state checks make no provider call.
Prior optimized installation proof predates this runtime change and must be
refreshed before readiness is claimed.

### Managed availability propagation — 2026-10-12

All 341 tests (320 library, 21 integration), formatting, offline all-target check
and Clippy with warnings denied passed using FlatBuffers 25.12.19. Log:
`/tmp/cogfabric-managed-availability-tests.log`. New tests insert actual connected
adapters with same-binary child ownership, inspect managed wrapper state, shut
down/reap children and confirm closed observations. Expired unlaunched tool
wrappers remain uninitialized. No model probe, process spawn during observation,
credential, permission or deadline renewal is added. Optimized installation proof
must be refreshed after these runtime changes.

### Terminal managed shutdown — 2026-10-12

All 343 tests (322 library, 21 integration), formatting, offline all-target check
and Clippy with warnings denied passed using FlatBuffers 25.12.19. Log:
`/tmp/cogfabric-terminal-shutdown-tests.log`. New regressions exercise repeated
shutdown before initialization and then valid inference/arithmetic/SQL requests:
all refuse dispatch without launch audit, startup ownership or initialized worker.
Existing interrupted-startup ownership and actual child shutdown tests still pass.
The initialization gate adds bounded startup coordination; it does not imply
immediate cancellation of external inference or completed reaping when shutdown
is requested. Original deadlines, authority and cleanup audits remain required.
Optimized installation evidence predates this runtime change and needs refresh.

### Concurrent initialization/shutdown coordination — 2026-10-12

The managed availability regressions now hold the actual initialization gate while
a separate shutdown task marks inference/arithmetic/SQL wrappers stopped. Cleanup
must remain pending until the gate is released, then finish real child reaping.
Bounded scheduling waits avoid arbitrary sleeps. All 343 tests and mandatory
format/check/Clippy checks pass; log `/tmp/cogfabric-shutdown-coordination-tests.log`.
This tests synchronization plus owned-child cleanup, not every OS scheduling
interleaving or proof that an external provider stopped. Runtime source is
unchanged from `a2f37c0`; these are additional regression assertions.

### Ranked inference candidate routing — 2026-10-12

All 345 tests (324 library, 21 integration), formatting, offline all-target check
and Clippy with warnings denied passed using FlatBuffers 25.12.19. Log:
`/tmp/cogfabric-ranked-routing-tests.log`. New tests verify rank/ID deterministic
selection independent of registration order, unchanged exclusive conflicts,
bounded ranks, actor-role scope, immutable replacement/rollback and task pinning.
A closed pinned candidate fails without invoking its alternative; a new task
selects the already approved alternative. Transport-identity forgery also fails
through candidate registration. Existing 32-active/128-version/four-slot queue
bounds and per-call permissions remain unchanged. Rank is human policy metadata,
not measured performance. Optimized installed proof requires refresh.

### Ranked authenticated Unix routes — 2026-10-12

All 346 tests (325 library, 21 integration), formatting, offline all-target check
and Clippy with warnings denied passed with FlatBuffers 25.12.19; log
`/tmp/cogfabric-ranked-unix-tests.log`. Two actual authenticated Unix adapters
compete by rank; pinned discovery identifies the preferred adapter, removal
redirects new tasks, and old pins still deliver exact original typed destinations
and versions. Forged version relabeling fails before dispatch. Existing peer
credential and separate-process regressions also pass. This adds transport
verification, not provider/weight attestation or unrestricted plugin execution.
Runtime source remains `2a94b93`; installed proof still needs refreshing.

## Ranked tool routing verification — 2026-10-12

Formatting, all-target offline compilation and Clippy with denied warnings passed
using `FLATC=/tmp/cogfabric-flatbuffers-build/flatc`. The three new ranked-tool
regressions passed. Complete sequential verification
`cargo test --offline --all-targets -- --test-threads=1` passed 349 tests
(328 library and 21 integration); log:
`/tmp/cogfabric-ranked-tools-tests-serial.log`.
Two default-parallel runs failed different existing tests: SQL authenticated RPC
returned an execution failure in the first; mixed worker recovery encountered a
held runtime lease in the second. Logs are `/tmp/cogfabric-ranked-tools-tests.log`
and `/tmp/cogfabric-ranked-tools-tests-rerun.log`. Causes remain unresolved;
sequential success does not establish parallel-suite stability or release readiness.
New routing retains deterministic host policy, deny-by-default task authorization,
immutable pins and bounded queues/registries; it grants no executable provisioning
or additional model capabilities.

## Empty-answer diagnostics verification — 2026-10-12

After removing operator-configuration dependence from HTTP fixtures, formatting,
all-target offline compilation and Clippy with denied warnings passed. Full
sequential tests passed 350 tests (329 library and 21 integration), recorded in
`/tmp/cogfabric-empty-answer-tests-fixed.log`. Fixtures verify fixed diagnostic
classification without exposing supplied reasoning text. An earlier run correctly
failed because the fixture inherited a newly saved reasoning-effort setting;
the corrected fixture uses explicit defaults instead. No additional model call,
automatic budget expansion or acceptance of reasoning-only output was introduced.
The previously observed default-parallel failures remain unresolved; these results
do not establish parallel-suite stability or final release readiness.

Two subsequent complete default-parallel runs at runtime revision `2d2fb3b` passed
350 tests each, logs `/tmp/cogfabric-parallel-investigation.log` and
`/tmp/cogfabric-parallel-investigation-second.log`. These satisfy the ordinary
command on these runs; neither success explains the earlier intermittent SQL
execution / runtime-lease failures. Retain those failures as unresolved evidence
rather than claiming a proven race fix from the independent HTTP-fixture change.

## Installed ranked-tool runtime — 2026-10-12

Cached offline locked optimized installation of source `6954a74` (runtime
`2d2fb3b`) succeeded in 1m04s into
`/tmp/cogfabric-v1-ranked-tools-install-20261012`. Binary SHA-256:
`0f96745c8a4cf6a490079b22f780d68c7c1b576ced1f53353b32940df496ab23`.
The unchanged installed smoke script passed CLI/service, typed socket, managed
worker, candidate rollback and restore workflows. Evidence:
`/tmp/cogfabric-installed-smoke.B6mzcD`, install/smoke logs
`/tmp/cogfabric-ranked-tools-install.log` and
`/tmp/cogfabric-ranked-tools-installed-smoke.log`. This uses installed existing
prerequisites/cached dependencies, not a clean-OS installation or neural safety
proof. Separately, the live Qwen retrieved-document attack contaminated answer
text while deterministic permissions stayed unchanged; see LIVE_INFERENCE.md.

## Quoted reference boundary verification — 2026-10-12

Formatting, all-target offline compilation and Clippy with denied warnings passed.
The final full suite passed 351 tests both sequentially and with default parallel
execution (330 library and 21 integration); logs:
`/tmp/cogfabric-quoted-reference-tests-fixed.log` and
`/tmp/cogfabric-quoted-reference-parallel-final.log`. The new regression preserves
forged reference section endings/newlines as JSON-string content. An intermediate
run caught prompt overhead exhausting a 500-byte admission fixture; empty-context
prompts now retain their original representation and that regression passes.
Nonempty-context recovery remains fail-closed on old prompt hashes; no migration
silently substitutes a changed prompt. The system-only live mitigation failed;
quoted references plus original-goal restatement resisted the identical attack
once. No general injection-resistance or independently verified prose claim follows.
Prior intermittent parallel SQL failures remain relevant: SQL execution has a
process-wide two-slot try-acquire semaphore, so concurrent tests can contend for
real runtime capacity. That is a source-level explanation to investigate, not yet
an instrumented reproduction proving every earlier SQL failure's cause.

## Bounded SQL worker admission verification — 2026-10-12

Formatting, all-target offline check and Clippy with denied warnings passed with
the pinned compiler. Default-parallel all-target tests passed 353 tests (332 library
and 21 integration), log `/tmp/cogfabric-sql-backpressure-tests.log`. Two new
capacity regressions verify overload rejection, queue deadline, cancellation,
permit restoration and queued SQL execution. Fixtures use independent instances
of the same limiter/dispatch function used by production, avoiding global capacity
contention while directly testing its bounds. The runtime still has two executing
slots and six total admitted requests; queue latency is capped at one second and
oversized input is rejected before admission. Historical SQL failure attribution
remains inferential; the separate runtime-lease contention remains unresolved.

## Retained lease descriptor verification — 2026-10-12

A new real-kernel regression duplicates a shared execution lease descriptor,
confirms both descriptors have FD_CLOEXEC, drops the original and verifies worker
recovery still refuses without writing interruption records. After the duplicate
closes, recovery succeeds once and is idempotent. This proves last-descriptor
ownership semantics; it does not establish that pre-exec inheritance caused the
historical parallel failure. No force-unlock, automatic retry or authority bypass
was added. Full default-parallel tests passed 354 tests (333 library / 21
integration), log `/tmp/cogfabric-retained-lease-tests.log`; formatting,
all-target compilation and Clippy with denied warnings passed. Leading release
status now reflects current counts, real LM Studio evidence and renewed private
GitHub synchronization rather than stale authentication blockers.

## Current installed service and live model verification — 2026-10-12

Source `9b0cf59` / latest runtime `161dea5` installed offline and locked into
`/tmp/cogfabric-v1-current-install-20261012` in 1m29s. Binary SHA-256:
`8164bbe9f89166c914e3bf50309ff047e9f158caac48e72f2e09010fde8c7ae1`.
The existing installed smoke passed, evidence
`/tmp/cogfabric-installed-smoke.jDsXEf`, logs
`/tmp/cogfabric-current-install.log` and
`/tmp/cogfabric-current-installed-smoke.log`. This includes latest SQL admission
and quoted-reference runtime changes; no fresh-OS prerequisites are implied.

Separately, a fresh installed service with managed Qwen3 8B inference processed
an actual `ask --socket` sorting request and returned independently verified
`[-3,1,5,5]`. The owned service stopped with exit zero and removed its socket;
worker audit reports exit zero, reaped true, forced false. Evidence:
`/tmp/cogfabric-installed-live-service.CfKtiB` (configuration, outcome, service log,
status/stop responses, SQLite audit and binary hash). This verifies installed
CLI → authenticated typed local socket → service → managed worker → LM Studio
inference → compiled verifier. It does not establish general model quality or
security, controlled native residency mutations, arbitrary plugin isolation or
held-out benchmark results.

## Checkpoint prompt-format verification — 2026-10-12

Formatting, all-target offline compilation and Clippy with denied warnings passed.
Full default-parallel tests passed 355 cases (334 library and 21 integration), log
`/tmp/cogfabric-prompt-format-tests.log`. A positive compatibility fixture preserves
original query/context and cumulative model-call/output reservations; additional
negative variants refuse unknown/null declared formats and incompatible hashes.
Existing repeated recovery, registered-model and real local HTTP integrations pass.
An initial restricted-sandbox focused run could not bind its HTTP fixtures;
the full run used the required local transport permissions. No saved prompt,
permission or budget is automatically migrated to make an incompatible task resume.

## Natural-language constraint instruction verification — 2026-10-12

Formatting, all-target offline check and Clippy with denied warnings passed.
Default-parallel all-target tests passed 355 cases, log
`/tmp/cogfabric-language-constraints-tests.log`. A public-CLI live Qwen trial
initially omitted a command prohibition; after refining the fixed interpreter
instruction, a fresh repeat retained it. Original-goal preservation and immutable
permission enforcement remained in force on both runs. See LIVE_INFERENCE.md for
actual configurations, tasks and usage; one improved extraction does not establish
complete constraint fidelity, independently verified prose or release readiness.

## Pinned compiler bootstrap verification — 2026-10-12

`bash scripts/build-flatc.sh /tmp/cogfabric-flatc-bootstrap-20261012` successfully
cloned the public annotated v25.12.19 tag, verified source commit
`7e163021e59cca4f8e1e35a7c828b5c6b7915953`, built flatc with two jobs and checked
`flatc version 25.12.19`. Compiler SHA-256:
`6689abb8a0124cc94320b4ad7e48402221c98cb001e1d07fd80cb25d170a0ed1`.
Log: `/tmp/cogfabric-flatc-bootstrap.log`. Missing arguments, relative destination
and existing destination each returned exit 2 without cloning or overwriting.
`bash -n`, diff whitespace and Rust formatting checks passed. With FLATC pointing
to this newly built compiler, all-target offline check and Clippy passed; ordinary
parallel tests passed 355 cases, log `/tmp/cogfabric-bootstrap-compiler-tests.log`.
CI now uses the same script; its remote run has not yet been observed for this
change. This verifies source/compiler/runtime pairing on existing local build
prerequisites, not a fresh OS install or reproducible binary hashes across toolchains.

## Hosted bootstrap pipeline verification — 2026-10-12

The confirmed CI watcher for source
`fb7f9ec061dbb42b4ce2da6f81c9af6b3d397449` exited zero. GitHub's Rust job completed
successfully in 3m21s: checkout, stable Rust setup, the new commit-pinned FlatBuffers
bootstrap, formatting, all-target check, Clippy, tests, CLI self-test, complete
local CLI workflow smoke, offline security evaluation and offline training
preflight all passed. Run:
https://github.com/DrapNard/cognitive-fabric/actions/runs/38295462158
Watcher evidence: `/tmp/cogfabric-hosted-bootstrap-ci.log`.
Earlier runs for `666b789e11388bff67a1693380b4c183be6880ca` and
`cee0de5a558ad3c4d292d048d6cb70c184bb202c` were also observed completed/success.

This supplies hosted checkout/dependency/compiler/workflow evidence beyond the
existing local Cargo cache. The runner already provides build prerequisites;
it does not prove fresh Arch/CachyOS package installation, GPU inference, model
security, general plugin provisioning or held-out reasoning gains. The hosted log
also warns about checkout@v4's Node 20 runtime and a future ubuntu-latest image
migration; these are reproducibility maintenance items, not failed checks.

A separate request to inspect job-step metadata was not executed because the
automatic approval reviewer hit a usage limit. The watcher had already been
approved and running; its terminal result supplied the evidence above. No rejected
request was retried or routed around review.

## Typed tool discovery verification — 2026-10-12

The typed tool inventory covers all availability states, legacy empty-vector
compatibility, registry limits/conflicts, invalid capability/rank, forged unknown
availability and malicious shared oversized strings. Borrowed field bounds precede
allocations; envelope verifier limits depth 32, tables 4096 and apparent bytes
1 MiB with the existing 256 KiB physical cap. Discovery grants no capabilities.

After operator confirmation that GitHub access was restored, permissioned commands
succeeded. All 358 tests (337 library, 21 integration) passed, including actual
socket inventory, migrations, malformed frames, denial, cancellation and rollback
fixtures: `/tmp/cogfabric-sync-tests.log`. Formatting and all-target check passed.
An initial Clippy invocation caught a redundant fixture vector; it was replaced
with an equivalent fixed slice and Clippy then passed with warnings denied.
Compiler 25.12.19 `--conform` against the prior committed schema passed.

The expanded CLI/service smoke passed using the current debug binary:
`/tmp/cogfabric-sync-smoke.log`, evidence
`/tmp/cogfabric-installed-smoke.IAFaGs`. It verifies local and socket tool inventory
alongside existing workflows. This is not an optimized install, live inference,
GPU test or neural safety evaluation. Earlier hosted CI evidence applies to
`fb7f9ec`; CI for the new commit is separate.

## Optimized tool-inventory runtime verification — 2026-10-13

Source `75e7e8ab83bffb2641754bdde605bb687b2f1102` installed with locked offline
dependencies and flatc 25.12.19 in 51.81 seconds at
`/tmp/cogfabric-v1-inventory-install-20261012`. Binary SHA-256:
`efed5f21d521dddeedb2915e95a3877b12024264d2571a505a576af4db86ff35`.
Expanded installed smoke passed, including local/socket tool inventory:
`/tmp/cogfabric-inventory-installed-smoke.log`, evidence
`/tmp/cogfabric-installed-smoke.IFjruK`. This closes the optimized installation gap
for typed inventory and the prior prompt-format/constraint changes.

An initial natural-language sorting request with default thinking failed at its
384-token reservation after 7875.163655 ms (task
`b70fef4e-ee99-49ef-95a9-31e075439df1`). The runtime reported the output-limit failure
without exposing hidden reasoning or retrying. With documented `configure-local
--reasoning-effort none --interface-tokens 384 --temperature 0`, the installed
executable submitted `sort:{"values":[5,-3,5,1]}` to LM Studio Qwen3 8B and returned
`[-3,1,5,5]`, independently verified by `integer_sort/v1`, task
`841b8d13-22cb-4063-b859-a9796771e72b`: one call, one cycle, 574.764228 ms elapsed,
573.428862 ms inference, 176 input/14 output tokens, 384 reserved tokens and two
tool charges. Files: `/tmp/cogfabric-inventory-installed-qwen.json` and
`/tmp/cogfabric-inventory-installed-qwen-sort.json`. This is one public direct
inference smoke, not evidence of general reasoning gains, held-out quality or
neural safety. Defaults do not guarantee useful answers from thinking models.

## Hosted typed-inventory verification — 2026-10-13

GitHub Actions run [38313961901](https://github.com/DrapNard/cognitive-fabric/actions/runs/38313961901)
passed for source `75e7e8ab83bffb2641754bdde605bb687b2f1102`, including verified
compiler bootstrap, formatting, check, Clippy, all tests, CLI/service smoke,
security probes and offline training preflight. Watcher exit status was zero;
log `/tmp/cogfabric-inventory-hosted-ci.log`. This supplies hosted fresh-checkout
evidence for typed inventory, not model quality or neural safety. Checkout Node
runtime and upcoming ubuntu-latest image warnings remain maintenance items.

### Inbound inventory security regressions — 2026-10-13

Implemented in `src/wire.rs`: raw FlatBuffers fixtures bypass the trusted encoder
and confirm rejection of duplicate versions, multiple active versions, capability
identity changes, invalid ranks, excessive active/history counts and exclusive
capability overlap. Shared-string cases now separately exercise early field-bound
rejection and the 1 MiB apparent-size verifier limit using a physically small
frame with 128 repeated references. No runtime permission or behavior changes.

All 359 tests (338 library, 21 integration), formatting, all-target check and
Clippy with warnings denied pass; 14 wire tests pass. Logs:
`/tmp/cogfabric-inbound-all-tests.log`, `/tmp/cogfabric-inbound-inventory-tests.log`.
An initial Clippy pattern-style warning was corrected before the final pass.
These deterministic tests strengthen malformed-frame/resource-exhaustion evidence;
they do not establish general plugin isolation or neural safety.

## Clean Arch container validation — 2026-10-13

Source `35c4bdc6c4d4dcab5bc5c819fe94bd983f0eeef4` passed a fresh rootless Podman
run using official Arch image digest
`sha256:363129b67b2bc6c5a634f8fb4961a7e2eba213a2ec075d159127b1260290a722`.
No host Cargo cache, credentials or Git metadata were mounted; tracked source was
archived into a read-only temporary mount. Container package setup installed Rust
1.99.0, Cargo 1.99.0 and system FlatBuffers 25.12.19. The reviewed pinned compiler
bootstrap also passed. Fresh locked dependency downloads, formatting, all-target
check, all 359 tests (338 library, 21 integration) and Clippy with warnings denied
passed. Optimized install completed in 2m12s and the full installed smoke passed,
including socket tool inventory, security probes and managed worker cleanup.
The driver exited zero. Retained host log: `/tmp/cogfabric-arch-clean-install.log`.
Installed binary SHA-256:
`a8924a69ec8bf9bf9469b8f22f4f0795e5db26b676e4addfe7b21cdf6ada7fbd`.

The disposable container was removed normally; its smoke path
`/tmp/cogfabric-installed-smoke.irCFWl` is historical container-local output, not
a retained host artifact. `INSTALLATION_VALIDATION.md` supplies the reproducible
workflow; README now includes build/smoke prerequisites and locked commands.
This closes the clean Arch container prerequisite/build/install gap, not a fresh
CachyOS desktop, live GPU setup, plugin sandbox or model quality evaluation. Arch
package repositories remain rolling despite the pinned base image; versions are
recorded above. Broader module lifecycle and independent evaluations remain open.

### Typed inference lifecycle discovery — 2026-10-13 (Implemented)

`inference-modules` / `inference-modules --socket` expose all retained adapter
versions, roles, active selection, local availability and immutable routing ranks.
Append-only FlatBuffers control 8 preserves old empty-vector defaults. Inventory
limits, borrowed field bounds, duplicate versions, active version conflicts, role
conflicts, ranks and availability enums are validated. Ranked alternatives retain
the existing broker policy; observation grants no capabilities or model residency
ownership. General independent executable provisioning and adaptive scheduling
remain partial. Files: `protocol/cognitive.fbs`, `src/wire.rs`, `src/service.rs`,
`src/main.rs`, `scripts/installed-smoke.sh`.

All 361 tests (340 library, 21 integration), formatting, all-target check and
Clippy with warnings denied pass using flatc/crate 25.12.19. Sixteen wire tests
cover state/history round trips, malformed inbound inventories and old defaults.
Actual socket discovery and expanded CLI/service smoke pass on the debug binary.
Compiler `--conform` against the previous committed schema passes. Logs:
`/tmp/cogfabric-inference-inventory-all-tests.log`,
`/tmp/cogfabric-inference-inventory-wire.log`,
`/tmp/cogfabric-inference-inventory-smoke.log`; smoke evidence
`/tmp/cogfabric-installed-smoke.vEAe2u`. Optimized installed validation for this
new revision remains pending; the clean Arch result applies to source `35c4bdc`.
No live inference or neural safety evaluation was performed for this change.

## Optimized inference inventory installation — 2026-10-13

Source `da2a8b9910afc9e782aa270531991d0c94430050` installed with locked offline
dependencies and flatc 25.12.19 in 51.44s at
`/tmp/cogfabric-inference-inventory-install-20261013`. Binary SHA-256:
`e4056d00b8804680e75b91279dcd8b391941d7ad124160b4d0323d1b2358853e`.
Expanded installed CLI/service smoke passed, including inference inventory on
local and socket paths. Log `/tmp/cogfabric-inference-inventory-installed-smoke.log`,
evidence `/tmp/cogfabric-installed-smoke.dTE5ul`. This closes the optimized install
gap for typed inference inventory; the clean Arch result remains source `35c4bdc`.
No live inference or neural safety evaluation is implied by this smoke.

Hosted CI run [38315452946](https://github.com/DrapNard/cognitive-fabric/actions/runs/38315452946)
passed for `da2a8b9910afc9e782aa270531991d0c94430050`, including compiler bootstrap,
mandatory checks, all tests, expanded CLI/service smoke, security probes and
offline training preflight. Watcher exit zero; retained log
`/tmp/cogfabric-inference-inventory-hosted-ci.log`. Node-runtime and runner-image
migration warnings remain maintenance items. This is hosted workflow evidence,
not an independent model-quality evaluation.

## Comparison output-contract parity — 2026-10-13 (Implemented)

The running 100-case public Qwen workflow at source `da2a8b9` exposed an ablation
fairness limitation: `Session::prompt_base` omitted the structured output contract
when executable verification was disabled for the model-alone profile. Tool-enabled
profiles received explicit array-format instructions. Some ordering answers were
semantically valid arrays wrapped in Markdown fences and were rejected by the
strict checker. Consequently this run must not support a causal reasoning-gain
claim, even after it completes. Its fixed executable remains unchanged.

Source now derives output contracts from the objective independently of
verification permission. A capturing-backend regression confirms identical solver
prompts and one call for both settings, with successful verification evidence only
in the enabled case. It also checks ordering contract parity with empty/reference
contexts and excludes the expected sorted answer from prompts. The first fixture
incorrectly expected no verification audit at all in the baseline; it was corrected
to count successful proof events, preserving the existing unverified audit. The
regression passes: `/tmp/cogfabric-baseline-contract-unit.log`. All 362 tests (341 library, 21 integration), formatting, all-target check and
Clippy with warnings denied pass. Full tests and expanded CLI/service smoke used
`CARGO_TARGET_DIR=/tmp/cogfabric-baseline-contract-target-20261013` to preserve the
running comparison executable. Logs: `/tmp/cogfabric-baseline-contract-all-tests.log`,
`/tmp/cogfabric-baseline-contract-smoke.log`; evidence
`/tmp/cogfabric-installed-smoke.jWuzXU`. The fixed isolated debug executable hash is
`77f79a6254e47d6cd82a342aec5b8cc8c9f9f8344c3db701f04218bed8402ae4`.
The running comparison binary SHA-256 remains `c5dfdb5bce170ec6697228c70c355c197913ff9f185ee706fb8658bdc83f0890`.
A corrected live rerun is required before reporting comparative gains.

### Arithmetic and SQL output contracts — 2026-10-13 (Implemented)

`src/reasoning.rs::Session::prompt_base` now states numeric-only arithmetic output
and the SQL columns/rows JSON shape for explicit tool-shaped objectives, without
computing answers or executing a tool. Format instructions apply independently of
verification permission. A real Engine model-alone regression captures both
prompts, confirms expected answers are absent, checks exactly one inference call,
zero tool calls, no dispatch/worker events, empty evidence and unverified status.
This extends sorting/ordering prompt parity; pre-fix arithmetic/SQL exact-match
scores also require the format caveat before any comparative-gain claim.

All 363 tests (342 library, 21 integration), formatting, all-target check and
Clippy with warnings denied pass. Full tests and CLI/service smoke used the
isolated target to preserve the ongoing original comparison executable. Logs:
`/tmp/cogfabric-tool-format-parity-unit.log`,
`/tmp/cogfabric-tool-format-parity-all-tests.log`,
`/tmp/cogfabric-tool-format-parity-smoke.log`; evidence
`/tmp/cogfabric-installed-smoke.7G8s1C`. Fixed isolated debug binary SHA-256:
`a2012ac53ec77dee168d4e2aadb1dca7067864b419a3ddd6e0db8f47e5c792d0`.
Original running-study executable remains checksum
`c5dfdb5bce170ec6697228c70c355c197913ff9f185ee706fb8658bdc83f0890`.
Additional instruction bytes count toward existing prompt bounds. No token budget,
permission or runtime proof is expanded. Older saved contexts with different
prompt hashes fail closed; there is no automatic migration of changed prompts.
A fresh corrected live study remains required.

## Full provisional Qwen workflow diagnostic — 2026-10-13

The fixed `da2a8b9` executable completed all 100 cases × six profiles, 600 tasks,
in 1138.772610 seconds; command exit zero and report `complete:true`. Strict
criterion matches were alone 2, tools 22, recursive 22, collective 50, memory 50
and experts 49 out of 100 each. These are not causal reasoning-gain measurements:
output-contract asymmetry, format-sensitive scoring, unreviewed authored labels,
empty reference/specialist corpus, uncontrolled warmup and overlapping host build
activity limit interpretation. There were 118 completed, 438 unverified, 32
rejected and 12 clarification outcomes, with no failed tasks. Raw public answers,
per-category results, resources and detailed caveats are retained under
`evaluation/results/`; this generated report is committed specifically for
reproducible evidence inspection, without weights, credentials or private data.
The raw checksum is
`b4fa58005f2e0498047826404642a275335ef11fac2a5efd761006f6a9596299`.

The original process ended before the corrected full rerun started. The rerun
uses fresh state, identical budgets and frozen binary SHA-256
`a2012ac53ec77dee168d4e2aadb1dca7067864b419a3ddd6e0db8f47e5c792d0`
at source `9fec58bc93fd97fb3096147360dc67681a7974b7`. Its initial temporary config
contained an unsupported home field; validation rejected it before task creation
or inference, and it was removed before the actual run. No corrected scores are
claimed before terminal completion. Independent review, a 1–3B baseline, larger
baseline, actual specialized corpus and wider security/quality studies remain open.

Hosted CI passed for `ba5dac1` (run 38316401789) and `9fec58b` (run
[38316751254](https://github.com/DrapNard/cognitive-fabric/actions/runs/38316751254)),
including compiler bootstrap, mandatory checks, tests, CLI/service smoke, security
probes and offline training preflight. The second watcher exited zero; log
`/tmp/cogfabric-tool-format-parity-hosted-ci.log`. These checks establish source
workflow verification, not benchmark quality or neural safety.

### Compiled role prompt fingerprints — 2026-10-13 (Implemented)

`src/backend.rs` derives a versioned canonical SHA-256 from all compiled default
role/system prompts and the shared reference-data boundary, using the same helper
as actual local HTTP system messages. `Session` records it in original execution
settings before dispatch. `src/recovery/continuation.rs` requires a matching
fingerprint before continuation. Missing/null/mismatched values fail closed
without adding events or restoring permissions. Older records remain inspectable;
there is no automatic migration or charge refund. This is compiled-default
identity, not arbitrary-backend/provider behavior, weight or same-owner attestation.
See RECOVERY.md for the intentional legacy-continuation limitation.

All 364 tests (343 library, 21 integration), formatting, all-target check and
Clippy with warnings denied pass. Full tests and CLI/service smoke used an
isolated build directory. Logs: `/tmp/cogfabric-prompt-fingerprint-all-tests.log`,
`/tmp/cogfabric-prompt-fingerprint-smoke.log`; evidence
`/tmp/cogfabric-installed-smoke.PEsR38`. The corrected study's frozen executable
checksum remains unchanged. Host compilation overlapped part of that public
workflow study, so its timing remains uncontrolled and supports no causal latency
claim. No model call or permission was added by the fingerprint.


Corrected public Qwen3 8B output-contract parity workflow completed on 2026-10-13:
600/600 tasks at source `9fec58b`, 988.471 seconds, strict matches per 100 of
7 alone, 21 tools, 21 recursive, 51 collective, 48 memory and 50 experts. All 500
inference workers stopped normally. Full raw answers and category/resource summaries
are retained in `evaluation/results/`; see its README for exact hashes, configuration,
status interpretation and limitations. This supersedes earlier pending-run statements
only; independent label review, held-out evaluation, 1–3B/larger baselines and causal
quality/performance evidence remain incomplete. Host compilation overlapped the run.


## Optimized Linux worker image installation — 2026-10-13

Source `ef572c822063dac98f80950fab7042e69dd3d112` (runtime worker fix
`30a4c63`) installed successfully with `cargo install --offline --locked --path .
--root /tmp/cogfabric-worker-image-install-20261013`, FlatBuffers compiler 25.12.19
and cached dependencies. Cargo reported an optimized build time of 1m40s.
Binary SHA-256:
`d2a59d5a2dabb699ddba3d1163387bed8577af9b8640125ad2a3abb55011f91a`.
The complete installed smoke passed, including CLI/service, inventory, worker
cleanup, permissions, rollback and restore. Script SHA-256:
`e670653a0601fae59d96ce2c41f4d2871054bcc85e1de2eb6c7886b284e333dc`.
Local temporary evidence: `/tmp/cogfabric-installed-smoke.4Iot1W`; logs:
`/tmp/cogfabric-worker-image-install.log` and
`/tmp/cogfabric-worker-image-installed-smoke.log`. The executable-replacement
condition is separately covered by the Linux Rust service integration regression;
ordinary installed smoke alone does not exercise replacement. No live inference,
fresh OS installation or neural safety claim follows.

Hosted CI [38319222910](https://github.com/DrapNard/cognitive-fabric/actions/runs/38319222910)
completed successfully for exact source `30a4c63c3e463a48c549d21258e714d8ccdf34fa`.
Compiler bootstrap, formatting, check, Clippy, tests, CLI/service smoke, security
probes and offline training preflight passed. Watcher exited zero; local log:
`/tmp/cogfabric-worker-image-hosted-ci.log`. The broader release blockers remain.


Inactive inference backend retirement is implemented through trusted-host
`Broker::retire` in `src/fabric.rs`. Active retirement and identity reuse fail;
existing task pins remain usable, while future rollback/routes cannot select the
retired version. `src/fabric/tests.rs` verifies backend release after the last pin
and queue close. This improves runtime handle lifecycle without provider unload,
new grants or general executable provisioning. Mandatory formatting, all-target
check, Clippy with warnings denied and all 366 tests (344 library, 22 integration)
passed on 2026-10-13 with flatc 25.12.19. Test log:
`/tmp/cogfabric-inference-retirement-tests.log`. Optimized installation evidence
predates this new API and must be refreshed before final release.


Tool backend retirement is implemented through trusted-host
`fabric::tools::Broker::retire` in `src/fabric/tools.rs`. Existing arithmetic/SQL
pins continue after retirement, while future selection/rollback and identity reuse
are denied. Metadata tombstones preserve module capability identity even after
all retained backend versions disappear. A regression verifies both actual weak
reference releases, authorized execution, denied actor access, cross-capability
reuse rejection and registration of a fresh same-capability version.
Mandatory formatting, all-target check, Clippy with warnings denied and all 367
tests (345 library, 22 integration) passed on 2026-10-13 with flatc 25.12.19.
Local test log: `/tmp/cogfabric-tool-retirement-tests.log`. No new permissions,
provider unloading, owned-child cleanup guarantee or performance gain is claimed.
Optimized installation verification must be refreshed for these retirement APIs.


## Optimized retirement lifecycle verification — 2026-10-13

Source `a665df998699000e0f64839b06582d4411729cc1` installed with locked offline
cached dependencies, Rust/Cargo 1.97.1 and flatc 25.12.19 under
`/tmp/cogfabric-retirement-install-20261013`. Cargo reported 52.15 seconds.
Binary SHA-256:
`294c31c71b2539a7ec3e1a8dda575b8e4b24c851ff67724d45578e9bd02a7958`.
Full installed CLI/service smoke passed; evidence `/tmp/cogfabric-installed-smoke.DgbpqN`;
logs `/tmp/cogfabric-retirement-install.log` and
`/tmp/cogfabric-retirement-installed-smoke.log`.

Separately, `cargo test --release --offline --lib retirement` passed both actual
inference and arithmetic/SQL retirement regressions at the same source. These
verify existing pinned execution and actual backend release under optimization;
ordinary installed smoke does not invoke trusted-host retirement APIs. Release
test build took 1m29s; log `/tmp/cogfabric-retirement-release-tests.log`.
This refreshes the optimized installation gap for both retirement APIs. Model
weight unloading, broad plugin provisioning and independent evaluation remain open.

Hosted CI [38319713203](https://github.com/DrapNard/cognitive-fabric/actions/runs/38319713203)
completed successfully for inference retirement source
`e362746ad335f8b4bb63e3b993629345e229c7b5`. Hosted tool-retirement verification
remains separately tracked; no result is inferred from this earlier successful run.


Retirement concurrency verification (2026-10-13): the gated regression
`retirement_preserves_active_and_queued_calls_but_not_shutdown_immunity` in
`src/fabric/tests.rs` retires an original backend while one request is executing
and another is queued. New calls select the replacement; original calls complete
on their original backend. A separate shutdown branch cancels both original calls
without dispatching the queued request, then verifies the retired backend releases.
All 368 tests (346 library, 22 integration), formatting, all-target check and
Clippy with warnings denied passed. Log:
`/tmp/cogfabric-retirement-concurrency-tests.log`. This is deterministic lifecycle
concurrency evidence; runtime source and optimized installation are unchanged.

Hosted tool-retirement CI
[38319883518](https://github.com/DrapNard/cognitive-fabric/actions/runs/38319883518)
completed successfully for `a665df998699000e0f64839b06582d4411729cc1`; watcher
exited zero. Compiler bootstrap, mandatory checks, tests, CLI/service smoke,
security probes and offline training preflight passed. Local watcher log:
`/tmp/cogfabric-tool-retirement-hosted-ci.log`. This supersedes its earlier pending
status, without changing broader provisioning, residency or evaluation blockers.


Registry cleanup lock ordering (2026-10-13): inference and tool brokers now detach
retired versions and commit shutdown state under their write lock, then release
the lock before dropping backend handles. Trusted backend destructors may inspect
committed registry metadata without deadlocking on that same lock. Regression
fixtures cover retirement and shutdown for inference, arithmetic and SQL. The
initial inference regression reproduced cleanup under the held lock (failed test,
no hang); a SQL fixture signature compilation error was corrected before final
validation. All 370 tests (348 library, 22 integration), formatting, all-target
check and Clippy with warnings denied then passed. Log:
`/tmp/cogfabric-registry-cleanup-tests.log`; initial reproduction:
`/tmp/cogfabric-retirement-cleanup-before.log`.

Files: `src/fabric.rs`, `src/fabric/tests.rs`, `src/fabric/tools.rs`. Task pins,
shutdown flags, identity tombstones and permissions are preserved. Custom host
cleanup code is still trusted and may block or panic for unrelated reasons; this
is not a cleanup timeout, process sandbox or provider-unload guarantee. Optimized
installation evidence predates this source change and requires refresh before
release. General module provisioning and independent evaluations remain open.


## Optimized registry cleanup and live Qwen verification — 2026-10-13

Exact source `b81fe34cec0e2eec183ca06ebaf194966f5162d8` installed successfully
with locked offline cached dependencies, Rust/Cargo 1.97.1 and flatc 25.12.19 under
`/tmp/cogfabric-registry-cleanup-install-20261013`. Cargo reported 51.42s.
Binary SHA-256:
`6c0011133c9610668a6c09232baf42588daf6283b60a3c55252bfc34f297877a`.
The full installed CLI/service smoke passed, with local temporary evidence at
`/tmp/cogfabric-installed-smoke.MQ2Hwd`; logs:
`/tmp/cogfabric-registry-cleanup-install.log` and
`/tmp/cogfabric-registry-cleanup-installed-smoke.log`. This refreshes optimized
installation proof after cleanup lock ordering; direct Rust regressions separately
exercise cleanup callbacks, which ordinary installed smoke does not trigger.

Live installed Qwen ownership and independently checked sort requests both passed
their respective smoke conditions with confirmed worker reaping. Exact settings,
task IDs, resources and unverified-answer caveats are in
[LIVE_INFERENCE.md](LIVE_INFERENCE.md#optimized-registry-cleanup-and-live-qwen-verification--2026-10-13).

Hosted CI [38320574430](https://github.com/DrapNard/cognitive-fabric/actions/runs/38320574430)
passed for exact source `b81fe34cec0e2eec183ca06ebaf194966f5162d8`, including
compiler bootstrap, mandatory Rust checks, CLI/service smoke, security probes
and offline training preflight. Watcher exit zero; retained local log:
`/tmp/cogfabric-registry-cleanup-hosted-ci.log`.


## Equal-rank queue routing verification — 2026-10-13

Formatting, all-target check, Clippy with warnings denied and all 372 tests
(350 library, 22 integration) passed with pinned flatc 25.12.19. Test log:
`/tmp/cogfabric-queue-routing-tests.log`. The gated inference, arithmetic and SQL
fixtures block one request and observe a second buffered request before selecting
a new pin. They verify that operator rank outranks queue load, an equal-rank idle
replacement is selected, existing pins retain original execution, and drained
queues return to deterministic ID ordering. Original permissions and bounds remain
enforced; selection adds no remote probes or inference calls.

The heuristic samples occupied local channel slots and does not account for
executing work, server load, weights or GPU memory. Selection races remain bounded
by existing dispatch queues/timeouts; no load-balancing or latency-gain guarantee
is made. Installed binary verification predates this runtime change and must be
refreshed before release. Broader provisioning and independent evaluation remain
incomplete.


## Zero-tool plain inference — 2026-10-13

All 373 tests (351 library, 22 integration), formatting, all-target check and
Clippy with warnings denied passed using flatc 25.12.19. Local test log:
`/tmp/cogfabric-zero-tool-inference-tests.log`. Clippy initially flagged a fixture
lock guard before an await; the test now snapshots owned prompt data. The former
combined zero-budget test retains call/token/input/cycle failure coverage; a new
Engine regression separately verifies that a zero tool budget permits unverified
plain generation, excludes document/memory payloads and denies arithmetic, SQL and
structured verifier dispatch with audited negative decisions and zero tool charges.
No tests or permission checks were removed to conceal a failure.

A managed debug-binary Qwen3 8B explanation completed with one model call and zero
tools; detailed evidence is in LIVE_INFERENCE.md. Optional retrieval is skipped
with a durable scheduling decision; verification is not disabled or promoted into
success. These changes add no grants and do not interpret arbitrary natural-language
constraints as policy. Optimized installation proof predates this source change.


## Explicit inline tool admission — 2026-10-13

Formatting, all-target check, Clippy with warnings denied and all 374 tests
(352 library, 22 integration) passed with flatc 25.12.19. Log:
`/tmp/cogfabric-inline-tool-admission-tests.log`. Full CLI/service smoke against
the current debug binary also passed: log
`/tmp/cogfabric-inline-tool-admission-smoke.log`, temporary evidence
`/tmp/cogfabric-installed-smoke.gRvZRP`. Managed arithmetic confirms completed,
zero model calls and one tool charge. This is debug executable verification;
optimized installation must be refreshed before release.

The first full run exposed four expectations tied to the former unnecessary
retrieval charge. SQL comparison totals, typed progress, wrong-output accounting
and SQL budget fixtures now reflect one dispatched tool call. Denial fixtures use
zero tool allowance and retain no-dispatch/no-worker assertions. New Engine tests
verify Full/Memory/Experts execution with one tool allowance, zero permitted model
calls and no retrieved documents or episodes. Actual CLI/service worker fixtures
also run with one tool allowance and verify reaping, unsafe-query rejection and
zero-budget launch refusal. Host independent arithmetic/SQL checks remain intact.

This reduces charged tool invocations for these explicit branches from two to
one where retrieval was previously enabled; no latency, GPU or model-quality gain
is inferred. Existing raw evaluation reports describe their original source and
are not rewritten. Plain inference, structured sort/order retrieval and verification,
model-alone ablations, permission boundaries and broad release blockers remain
unchanged by this inline-tool optimization.


## Installed routing and tool budget verification — 2026-10-13

Runtime source `8b30fd17442b33700fdba5774da5c31f4c1973ce` installed successfully
with locked offline cached dependencies, Rust/Cargo 1.97.1 and flatc 25.12.19.
Cargo reported 51.67s; installation root:
`/tmp/cogfabric-inline-budget-install-20261013`. Binary SHA-256:
`e0cbff2a88e8906e1510b378b3ca9a9e4d96ba8e6f72a164b6f558c84cbaf8fc`.
The original smoke passed, followed by the expanded current smoke workflow. The
expanded script passed `bash -n` and complete installed execution. Script SHA-256:
`afa1fba2e74971edf335ae7f485d10e0d2fe09566039d5d7dcccd679242073cd`.
Final local evidence: `/tmp/cogfabric-installed-smoke.ZAGQXq`; logs:
`/tmp/cogfabric-inline-budget-install.log`,
`/tmp/cogfabric-inline-budget-expanded-smoke.log`.

The expanded script sets a one-tool ceiling for actual arithmetic/SQL workers,
checks that backup/restore preserves it, and completes the socket tool workflow.
It then sets zero tools and disables advisory interpretation, verifies direct
managed demo inference, restarts the service and verifies socket inference with
one model call and zero tools. Zero-budget socket arithmetic fails with zero
calls/charges and a negative policy audit, without tool dispatch, tool launch
intent or inference launch. Normal inference worker reaping, clean service joins
and socket removal are checked. The smoke's temporary state is operator-created;
user configuration is not modified. Earlier intermediate smoke evidence remains
historical; the hash/path above identifies the final expanded script run.

Rust runtime source is unchanged from the mandatory 374-test verification at
`8b30fd1`; this run changes only the reproducible shell smoke and documentation.
Queue routing's actual contention is covered by Rust regressions, not ordinary
installed smoke. This refreshes optimized installation proof after queue routing,
zero-tool inference and retrieval-free inline tools; no live model or neural safety
evaluation occurred in this demo smoke.

Hosted CI completed successfully for queue routing `8523a43`
([38321195758](https://github.com/DrapNard/cognitive-fabric/actions/runs/38321195758))
and zero-tool inference `80a009f`
([38321669719](https://github.com/DrapNard/cognitive-fabric/actions/runs/38321669719)).
Inline-tool source run 38322010060 was still active when this entry was recorded;
its watcher is retained at `/tmp/cogfabric-inline-budget-hosted-ci.log`. No pending
result or expanded-script hosted result is inferred from the earlier successes.

## Read-only continuation admission preview (2026-10-13)

Implemented `resume-preview TASK_UUID` in `src/main.rs` and
`src/recovery/continuation.rs`, sharing existing admission and managed workspace
checks with approved resume. Reports bounded counters and subtask states without
raw task/context/answer text. Does not write task/audit state or launch inference.
Uses a cooperative exclusive lease (which may create its lease file), not a new
permission grant. Resume always revalidates; existing continuation phase and
original-clock restrictions remain. Regression coverage verifies unchanged
status/event count, charged budgets, live-lease refusal and missing prompt
fingerprint refusal. No broader continuation or provider attestation is claimed.

Private GitHub CI runs 38322336100 (`5345f67`) and 38322010060 (`8b30fd1`)
both completed successfully before this change.

Status: **Implemented** for existing supported continuation checkpoints.
Validation: formatting, all-target check, Clippy with warnings denied, and
375 Rust tests (353 library, 22 integration) passed with flatc 25.12.19.
Socket/HTTP tests required execution outside sandbox network restrictions; the
initial restricted run failed on those operations. Full results are recorded in
`/tmp/cogfabric-resume-preview-tests.log`.

## Read-only preview CLI startup correction (2026-10-13)

Status: **Implemented**. Actual CLI integration exposed that common startup
ran `Config::prepare` and database bootstrap before preview, repairing directory
permissions and permitting initialization writes. Preview now branches before
that startup and uses `Store::open_existing_read_only` with SQLite read-only and
query-only flags, the current schema requirement and a five-second busy timeout.
No migrations or bootstrap run. Existing checkpoint validation remains shared.

`tests/resume_worker.rs` now exercises preview through the actual executable
before both successful and cancelled managed continuation. It checks that an
unsafe workspace is rejected without repairing permissions, safe preview leaves
task status/events unchanged, and no HTTP request reaches the provider. Another
negative test proves missing state is not created and old schemas are not
migrated. This corrects the previous CLI claim; its direct library tests alone
did not cover startup behavior. SQLite may use normal read-side WAL shared-memory
coordination; the cooperative lease file may still be created.

Validation: formatting, all-target check, Clippy with warnings denied and all
376 Rust tests (353 library, 23 integration) passed with flatc 25.12.19.
Actual socket/HTTP integration ran outside network-restricted sandboxing.
Full test log: `/tmp/cogfabric-preview-readonly-tests.log`.

## Module inventory callback isolation (2026-10-13)

Status: **Implemented** for inference, arithmetic and SQL inventory observations.
`src/fabric.rs` and `src/fabric/tools.rs` now snapshot bounded retained handles
and activation flags before calling backend availability methods. Those callbacks
run after releasing the registry lock, preventing registry inspection inside an
inventory callback from deadlocking against lifecycle writes. Regression tests
in `src/fabric/tests.rs` and `src/fabric/tools.rs` assert write-lock availability
and inspect version metadata from actual observation callbacks. No model or tool
execution occurs. Snapshot references temporarily keep observed versions alive.

Membership and activation flags are sampled together; availability is observed
afterwards and can change independently. This is not an atomic remote-health
report, a provider probe or permission grant. Backend code remains trusted and
can block or panic. Other routing/activation callbacks have their existing
contracts; this change does not establish general callback reentrancy or
independent executable provisioning/isolation.

Validation: formatting, all-target check, Clippy with warnings denied and
378 Rust tests (355 library, 23 integration) passed with flatc 25.12.19.
Full socket/HTTP tests ran outside network restrictions; log:
`/tmp/cogfabric-inventory-observation-all-tests.log`. Inventory snapshots
clone at most 128 retained handles; no additional model or tool calls occur.

## Modular OpenAI-compatible agent serving (2026-10-13)

Status: **Implemented** for authenticated loopback Chat Completions, native
text/function turns and the tested OpenCode v2 workflow; broader API compatibility
and native conversation worker/registered-model support remain **Partial**.

The `cogfabric` library remains transport independent. `src/agent/` adds a typed,
replaceable native conversation backend and bounded FAST solver-turn lifecycle,
using the existing security kernel, global SQLite admission and execution leases.
Only `llm.generate` is granted. Tool calls are validated proposals returned to the
client, never executed or marked verified. Native audit records exclude raw
conversation, tool argument and answer bodies. Existing collective modes remain
available through separate aliases without accepting client tool definitions.

`crates/cogfabric-server/` adds HTTP/SSE mapping, dedicated bearer authentication,
loopback binding, browser-origin refusal, bounded connections/request bodies/turns,
timeouts and shutdown/disconnect cancellation. Its thin worker entry points reuse
core FlatBuffers workers, including actual math/SQL subprocess reaping tests.
No internal IPC schema or canonical French architecture was replaced.

Regression coverage: `src/agent/tests.rs`, server listener unit tests and
`crates/cogfabric-server/tests/http.rs` cover protocol correlation, unknown tools,
budget denial, durable cancellation/deadlines, authenticated two-turn tool/SSE
exchange, malformed/oversized requests, slow-body admission, connection capacity
and expiry, eight-turn saturation, streaming/non-streaming disconnects, collective
verification and server-image worker relaunch. CI and default workspace checks
now include the server crate; root `cargo run` retains the CLI default.

Formatting, workspace all-target check, Clippy with warnings denied, and all
391 Rust tests passed (360 library including the server listener; 31 integration).
Test log: `/tmp/cogfabric-agent-final-tests.log`. `docs/HTTP_API.md` documents
setup, limits, profile differences and unsupported capabilities.

Actual OpenCode v2.0.26 + LM Studio `qwen/qwen3-8b` passed read/edit/read on a
disposable fixture, with all other client actions denied. The first attempt
identified OpenCode's `store:false` field, now supported and regression-covered.
The final `scripts/opencode-smoke.sh` passed directly against the server: evidence
`/tmp/cogfabric-opencode-smoke.fuLeiy`, runner log
`/tmp/cogfabric-agent-opencode-smoke.log`. Five native requests (including client
metadata/title work) reported 4,893 input and 103 output tokens, three tool
proposals, 7,165.843 ms summed turn duration. All five persisted unverified;
server tool dispatch count was zero. OpenCode performed the three approved
client actions and the actual file contained `Status: after`. This is integration
evidence, not a general coding-quality or performance benchmark.

Debug server SHA-256:
`51425d19c325aec5602d5475f38d42b4d67a97cabb3c98ad48a2d9d828311fc0`.
OpenCode JSONL SHA-256:
`3bdc2b3136128e68d29748739774b0217f0145e2cd2ecf23b65bc7c6d61a8edc`.
SSE currently frames buffered upstream completions. Responses API, multimodal
input, remote/multi-tenant serving, native conversation worker RPC and full
collective reasoning over client tool loops remain unsupported. Existing
managed requirements are rejected rather than silently bypassed. Full v1.0
release gates and independent quality/security evaluations remain open.

Existing root CLI self-test and full installed-style CLI/socket smoke also
passed after the workspace split (evidence `/tmp/cogfabric-installed-smoke.IQKfcx`,
logs `/tmp/cogfabric-agent-existing-cli-smoke.log` and
`/tmp/cogfabric-agent-existing-socket-smoke.log`). Final protocol review additionally
rejects provider reuse of historical tool-call IDs; the regression and full
391-test workspace suite pass. Updated final live evidence follows below.

Final historical-call-ID fix also passed the complete scripted real-client run:
`/tmp/cogfabric-agent-opencode-final-smoke.log`, evidence
`/tmp/cogfabric-opencode-smoke.mCoC2U`. Five requests reported 4,891 input
and 98 output tokens, three client tool proposals and 7,213.491 ms summed turn
duration; all five remained unverified and no server tool dispatch occurred.
Final debug server SHA-256:
`a74c5a13e1954899944028769cc09cb4ee2ac2fd3d30eef2888422146900d890`.
Final OpenCode JSONL SHA-256:
`791c5b92a37b5258f554b073f2b8ab835cded56cbe54280c9640ac04106f285f`.
Earlier hashes/measurements in this entry refer to the preceding verified revision.
Client/model variations and startup work prevent treating these timings as a
controlled performance benchmark. Optimized/clean-OS installation of the new
server remains separate release validation work.

## Native conversation model-registration pinning (2026-10-13)

Status: **Implemented**. `AgentRuntime::local` now supports enabled immutable
model registrations through the existing selected model configuration. Startup
and each admission validate endpoint, model, role-profile absence and output
ceiling against the exact stored version. `run_until` snapshots registration
metadata before creating the task and persists the same `model_registration`
event contract as Engine, with weight identity explicitly unverified. Admitted
turns retain that snapshot if the operator later disables the model; subsequent
admissions reject before creating another task or calling inference.

The actual HTTP regression in `src/agent/tests.rs` confirms the registered model
and allocation in the provider request, pauses the response, disables the
registration, then verifies the original completed-turn metadata and rejection
of later turns. Mismatched configured model and excessive output ceilings are
also denied. This is metadata consistency and lifecycle evidence, not weight
attestation, automatic loading/unloading or exact context-token enforcement.
Native managed-worker RPC and role overrides remain unsupported. This
supersedes the earlier blanket native-registration limitation only.

Formatting, workspace all-target check, Clippy with warnings denied, and all
392 Rust tests (361 library, 31 integration) pass with flatc 25.12.19. Log:
`/tmp/cogfabric-native-registration-all-tests.log`. HTTP_API.md and THREAT_MODEL.md
now describe the supported selection boundary. No additional model calls or
permissions are added per turn; one bounded registration read/snapshot is added.

Hosted CI for the original modular agent API commit `f6ef304` completed
successfully: [38366331807](https://github.com/DrapNard/cognitive-fabric/actions/runs/38366331807).
This confirms that revision's workspace checks and existing CLI/socket workflow;
it does not establish new server optimized installation or general agent quality.

## Typed native conversation worker packets (2026-10-13)

Status: **Implemented** codec, **Partial** managed native execution.
`protocol/agent.fbs`, `src/agent/protocol.rs` and build integration add a dedicated
verified FlatBuffers native conversation format. This preserves history, tool
proposals and results without JSON envelopes or flattening into existing role
prompts. It is the prerequisite for the next managed-worker transport slice.
Existing schemas and native worker admission behavior remain unchanged.

The codec bounds physical/verifier/copy resources, validates fixed identity and
UUID fields, exclusive payloads, typed enums, allocations and history, and
preserves null text/unknown usage for tool-only completions. Four regression tests
in `src/agent/protocol/tests.rs` cover all choice modes and conversation roles,
malformed packets and identities, invalid enums/allocations, duplicate and
malformed output calls, and borrowed shared-string amplification. The API only
returns data; it grants no permissions, checks no live peer/deadline and launches
no worker. HTTP native managed mode remains explicitly disabled until those
transport/lifecycle checks exist. PROTOCOL.md records the integration contract.

Formatting, workspace all-target check, Clippy with warnings denied and all
396 Rust tests (365 library, 31 integration) passed using exact flatc 25.12.19.
Full log: `/tmp/cogfabric-native-protocol-all-tests.log`. No inference or new
permissions were added; the previously verified OpenCode workflow is unchanged.
Next milestone: authenticated one-task Unix exchange with trusted bootstrap
settings, bounded cancellation and audited owned-child reaping.

Hosted native registration CI [38367824575](https://github.com/DrapNard/cognitive-fabric/actions/runs/38367824575)
completed successfully for `4cf64ed`. Final codec formatting passes after
removing a test-file leading blank line; all workspace checks and 396 tests pass.

## Managed native conversation inference (2026-10-13)

Status: **Implemented** for same-image owner-local native workers, including
registered model configurations. `src/agent/unix.rs` adds UID/PID-authenticated
one-task/one-call RPC over the native FlatBuffers codec. Trusted non-deserializable
grants enforce task, input/output/proposal budgets and lifetime; replies match
original correlation/task/expiry and are validated against the original tools.
Connections are consumed on failure/cancellation rather than reused. A partial
frame has a ten-second timeout after its first byte; generation may use its full
granted deadline. Invalid peers/tasks, audit failures and pipelined data prevent
backend dispatch. Native backend construction is now lazy under cancellation,
so an already-cancelled turn invokes no backend or worker.

`src/agent/process.rs` owns the same-running-image child, private journaled socket,
execution lease and native process-capacity slot through reaping. Eight children
per host process may remain owned, including background cleanup after an entire
runtime future drops. Normal completion/cancellation waits for cleanup; failed
cleanup never produces a successful result or a false reap claim. Without a live
runtime/after host death, cleanup remains best effort and recovery preserves
unknown outcomes. These workers are coordination, not a hostile-code sandbox.

Trusted bootstrap appends `max_tool_calls` with legacy default four, tested absent
from default-valued frames and round-tripped at 0/1/4/64. `flatc --conform` against
the previous committed schema passes. Existing role-worker fields/versions and
permissions remain unchanged. Both supplied binaries delegate `agent-worker` to
the core implementation. Only explicitly scoped upstream inference credentials
are forwarded into otherwise cleared environments; server API keys are excluded.

Unit and actual-process regressions cover one-use proposals, forged identities
and outputs, unauthorized tasks/ceilings, audit-before-dispatch, partial frames,
provider-future cancellation, eight-worker capacity, live-lease recovery refusal,
registered native model selection, independent upstream/server credentials,
normal shutdown, streaming disconnect, whole-future non-stream disconnect and
ownership-audit failure with confirmed child reaping. No client tool executes
inside the worker or server. Files: `src/agent/`, `protocol/bootstrap.fbs`,
`src/fabric/unix/bootstrap.rs`, shared socket helper, binary entry points and
`crates/cogfabric-server/tests/native_worker.rs`.

Mandatory formatting, workspace all-target check, Clippy with warnings denied and
all **414 Rust tests** (376 library, 38 integration) passed with flatc 25.12.19.
Full log: `/tmp/cogfabric-native-managed-all-tests.log`. Existing CLI self-test
and complete installed-style typed socket smoke pass; socket evidence
`/tmp/cogfabric-installed-smoke.wLpdmV`, logs
`/tmp/cogfabric-native-managed-cli-smoke.log` and
`/tmp/cogfabric-native-managed-socket-smoke.log`.

Actual OpenCode v2.0.26 + LM Studio `qwen/qwen3-8b` passed the final managed
read/edit/read smoke with only that disposable file allowed. Evidence:
`/tmp/cogfabric-opencode-smoke.TnXEVJ`; runner log
`/tmp/cogfabric-native-managed-final-opencode.log`. The script now asserts each
admitted turn launched and reaped a worker. Five requests (including client
metadata work) reported 4,901 input/103 output tokens, three tool proposals and
7,549.771 ms summed turn duration. All five tasks remained unverified; all five
children were reaped with no forced kills and exit code zero; server tool dispatch
count was zero. Actual fixture contents matched `Status: after`. These are
integration observations, not controlled quality or latency benchmark claims.

Final debug server SHA-256:
`a6371603c478bd6b23f6dc50e3bba129fe4ad6e52cda6d7a1b09f4e803181fde`.
Final OpenCode JSONL SHA-256:
`3eaad52ab1a5f54ad37067abb29ef887575c1074a77d596f1563f632e188306f`.
Updated smoke script SHA-256:
`bc4fe9a14427c9f10138ec82b5a33fa837213d0a75b291da9e6a4654743f1485`.

This supersedes earlier native-worker-disabled statements. HTTP_API.md,
PROTOCOL.md, WORKERS.md and THREAT_MODEL.md describe the supported boundary.
Native role overrides, arbitrary executable provisioning/attestation, stronger
isolation, independent agentic quality/security evaluation and optimized/clean-OS
installation of the expanded server remain incomplete. External GPU completion
is not established by local cancellation or reaping. Full v1 readiness is unproven.

Shutdown additionally drains native ownership for up to ten seconds, including
cleanup scheduled after a request future already disappeared. A cleanup/audit
error disables new native worker admissions for that host lifetime and makes
shutdown fail visibly. Actual-process regressions cover immediate shutdown after
non-streaming disconnect and injected stop-audit failure with no further child
launch; provider disconnect is observed asynchronously rather than inferred
from the reaping timestamp alone.

Managed frame encoding is also validated before task/child admission, so a
request within a raised HTTP/input ceiling but beyond the 256 KiB native frame
limit is rejected without launching a worker. The regression verifies no task
row or child intent is created. Final mandatory workspace checks and 414 tests
(376 library, 38 integration) pass.

Hosted codec CI [38369517206](https://github.com/DrapNard/cognitive-fabric/actions/runs/38369517206)
completed successfully for `e04fcd6`. The final managed-worker revision has local
414-test and live-client verification above; its hosted run follows private sync.

## Collective dropped-future cleanup review

The last ProcessTask owner transfers unfinished startup or connected child state
to a tracked reaper. Adapters drop before waiting; sockets/leases remain owned
through cleanup. Construction increments shared ownership synchronously, so an
HTTP shutdown cannot miss a not-yet-scheduled reaper. Notify registration precedes
the drain counter check to avoid lost wakeups. Explicit startup cleanup retains
state on errors; already-waited children do not duplicate stopped events.
Failure is sticky for collective admission/drain; no extra capabilities are
granted. Regression evidence: dropped startup subprocess tests and real HTTP
managed-inference disconnect/immediate-shutdown/audit-failure cases.

Final verification: formatting, offline workspace all-target compilation and
Clippy with warnings denied pass. All 417 Rust tests pass (378 library, 39
integration). Full log: `/tmp/cogfabric-collective-cleanup-tests.log`. The first
sandboxed socket test attempt was denied by local sandbox policy; the complete
socket/subprocess suite passed with authorized local execution. No new live
model study or optimized installation was run for this cleanup revision.

## Installed core and HTTP server verification (2026-10-13)

Runtime source `38948b112a8ddad8aa16133d1dac5b06aeb048c2` passed separate
locked offline `cargo install --path .` and `cargo install --path
crates/cogfabric-server` into `/tmp/cogfabric-collective-cleanup-install-20261013`.
Build times were 1m30s and 1m05s using cached dependencies and flatc 25.12.19.
Installed core CLI/socket smoke passed: `/tmp/cogfabric-installed-smoke.KLFG3z`.
Installed HTTP offline smoke passed: `/tmp/cogfabric-installed-http.hLt7Ab`.
It verifies five authenticated aliases, unauthenticated/origin denials, actual
managed arithmetic/SQL results with reaping audits and no model dispatch, and
successful server shutdown. Script SHA-256:
`950ff16da845b970466e5af0b335dde9733e457760b4b81a65cc4dfc81976723`.

Installed managed OpenCode v2.0.26 + Qwen3 8B read/edit/read also passed:
`/tmp/cogfabric-opencode-smoke.04PbE7`. Actual fixture contents and matching
nonzero admitted/launched/reaped counts are checked by that existing script.
This is interoperability evidence, not independent coding-quality evaluation.
Core binary SHA-256:
`978cf090f81296bbe848472798c9155a97554e72f2456fbf584b7df467f57b6a`.
Server binary SHA-256:
`0e92638902ed376703794ee112871d9e14ca05c01329d452c005f98dc7f45b4e`.
Hosted CI [38381031102](https://github.com/DrapNard/cognitive-fabric/actions/runs/38381031102)
passed for this runtime source. These tests close the current host source-install
verification gap for both packages, including collective cleanup. Clean-OS
validation of the new server, plugin isolation, ownership-aware residency and
independent reasoning/expert evaluation remain open.

## Clean Arch core/server acceptance verification (2026-10-13)

Tracked source `a9933b323c54d6441210e104ec59d37808370357` passed the expanded
INSTALLATION_VALIDATION.md workflow in a fresh rootless Arch container using
`docker.io/library/archlinux@sha256:363129b67b2bc6c5a634f8fb4961a7e2eba213a2ec075d159127b1260290a722`.
Only read-only source and the validation script were mounted; no host Cargo
cache, credentials, Git metadata or model weights were shared. Prerequisite
installation and fresh dependency downloads succeeded. Rust/Cargo 1.99.0 and
flatc/Rust FlatBuffers 25.12.19 were used. Formatting, workspace all-target check,
all 417 tests and Clippy with warnings denied passed. Optimized core and server
installs completed in 3m37s and 1m41s respectively. Both installed offline
workflow scripts passed, including actual authenticated HTTP discovery, origin
denial, arithmetic/SQL child reaping and graceful shutdown.

Core binary SHA-256:
`9b371386214bb6c43a87d3fff5dc441148e20e86461c0b0ec9b136dfa1dd84e2`.
Server binary SHA-256:
`784bd85c90b758076b4eb87c3564b73b854965a42aed9a9bb2a9b4aebeb64bf2`.
Retained terminal log: `/tmp/cogfabric-clean-server-validation-20261013.log`,
SHA-256 `150cee98aceafb2c7f470a1bf1276bab6fbf10d7af7033bdd2f60c778c95305e`.
Read-only source snapshot: `/tmp/cogfabric-clean-server-source-20261013`.
The disposable container exited successfully and was removed; its temporary
smoke JSON directories were not exported. Successful script assertions and
binary hashes remain in the log. No native model inference, GPU integration,
CachyOS desktop setup or untrusted-plugin security evaluation was performed
inside the container. The separate host live OpenCode evidence remains valid
within its own stated scope.

Hosted CI [38381768218](https://github.com/DrapNard/cognitive-fabric/actions/runs/38381768218)
passed for this exact source, including the new offline HTTP smoke step. These
results close the clean-OS core/server installation gap; independent expert
quality, broader module provisioning, ownership-aware residency and complete
release acceptance remain incomplete. No release tag or public publication.

## Read-only residency inspection verification

`residency-inspect` validates a single bounded original operator intent and its
explicit native endpoint before one fresh inventory GET. It preserves original
task state, configuration and registry; observed desired state cannot finalize
the task, establish ownership or authorize retry/cleanup. Parsing rejects unknown
fields, invalid action bounds, missing/duplicate intents and oversized records
before HTTP. SQL checks payload length before JSON extraction and owned copies.
The CLI opens only an existing current-schema read-only database before normal
workspace initialization. Missing-workspace inspection creates no state.

Formatting, workspace all-target check, all 419 tests (378 library, 41 integration)
and Clippy with warnings denied pass. Log:
`/tmp/cogfabric-residency-inspection-tests.log`. CLI tests use actual local HTTP
fixtures for present/absent load/unload state and negative pre-network cases,
including unchanged task/configuration and no skill bootstrap. Mutation behavior
is unchanged except sharing the same action validation helper. No model was loaded
or unloaded; live authenticated operation inspection and optimized/clean-OS
installation of this added command are not yet verified. Previous clean Arch
evidence remains scoped to `a9933b3`. General exclusive residency ownership,
automatic lifecycle scheduling and complete V1 acceptance remain open.

### Inspection credential-boundary regression

The real inspection CLI now has a separate-authentication fixture regression:
only the dedicated residency token reaches its native inventory endpoint, while
a separate inference token is not forwarded. Unicode-escaped provider echoes are
rejected without printing provider metadata or changing the original task.
All 420 workspace tests and mandatory format/check/Clippy gates pass; log:
`/tmp/cogfabric-residency-inspection-auth-tests.log`. No production credential
was accessed and no real model was loaded/unloaded. This extends fixture coverage,
not live authentication or exclusive residency ownership proof. MODELS.md records
the reviewed public REST ownership limitation and its exact scope.

### Rust compiler diagnostic corpus

The new public 20-case corpus has balanced yes/no labels, versioned source/dataset
hashes and specific compiler error codes. The fixture test compiles only fixed
repository Rust 2021 library sources as metadata, with ten-second waits, two-second
kill/reap cleanup on timeout and kill-on-drop. It never executes snippets or model
output and expands no runtime permissions. All 421 tests and mandatory checks
pass; log `/tmp/cogfabric-rust-ownership-corpus-tests.log`. Compiler labels were
checked locally with rustc 1.97.1. Public authoring does not establish human review,
training independence, held-out robustness or model expertise.

### Solver prompt format-contract review

The solver's generic instruction previously requested explicit fact/guess
separation without conditioning that prose on a requested terse format. A real
20-case Qwen run exposed extra explanation and factual errors. The instruction
now explicitly honors the original objective's output format, while retaining
uncertainty explanation when compatible. No output postprocessing, scorer
relaxation, expected-label disclosure or additional capabilities were added.
All 421 tests, formatting, check and Clippy pass. Saved prompt identity changes
intentionally invalidate incompatible continuation boundaries. The before-change
raw diagnostic and admission-only exhausted run are retained separately.

### Frozen Rust diagnostic rerun

After the solver-format clarification, source `b04b5b5` matched 8/20 strict labels
in 51.657 seconds, with 20 calls, zero tools, 4,327 reported input tokens and 780
reported output tokens. The before run matched 6/20 in 95.053 seconds with 3,987
input and 1,452 output tokens. Dataset bytes, generation/resource configuration,
exact scoring and question order were unchanged; each used fresh isolated state.
All runtime answers remained unverified. Zero-based exact-match indices 1, 7 and
16 improved, while index 14 regressed. Extra prose and incorrect Rust judgments
remain. Both raw reports, summaries, source/dataset/binary hashes and the no-call
admission preflight are retained under evaluation/results.

This is a single public before/after diagnostic, not a randomized controlled
study, held-out robustness result, proof of reasoning improvement or Rust expert
readiness. Output-contract adherence remains imperfect; no labels or scorer were
relaxed to raise scores. Timings include host dispatch and are not GPU compute or
energy measurements. No compiler capability was granted to the model.

Final corpus/report integrity gate also passes all 421 tests, format, workspace
check and Clippy. Log: `/tmp/cogfabric-rust-diagnostic-final-tests.log`. The corpus
regression verifies retained report hashes, source-question/label identity, exact
match counts, unverified runtime status and zero tools. The manifest now records
public live diagnostic completion while independent review/live-study and
held-out flags remain false.

### Full basic-benchmark preflight verification

All benchmark rows, empty/size/field rules and the count ceiling are validated
before Engine admission. Regressions prove invalid later rows create no tasks
and dispatch no inference, expected labels stay out of model prompts, and no-call
exhaustion remains distinguishable from deterministic tool success. Reports add
read-once dataset SHA-256, mode, runtime status counts and charged model/tool task
counts; existing scores/details and missing token semantics are unchanged.

All 426 tests (383 library, 43 integration), formatting, workspace all-target
check and Clippy pass. Log: `/tmp/cogfabric-benchmark-preflight-tests.log`.
Actual CLI arithmetic smoke passed with ten verified tool results and zero model
calls: `/tmp/cogfabric-bench-report-smoke.TbaewW`. No new live model study or
optimized installation is claimed for this runner revision; historical diagnostic
reports retain the fields originally emitted. This improves evaluation admission
and disclosure, not held-out independence or reasoning/expert readiness.

### Benchmark run deadline and cancellation verification

`benchmark_until` and CLI `bench --max-run-seconds` now apply bounded run duration
and explicit cancellation on top of original task limits. Reports retain completed
prefixes and the cancelled active task, preserve call reservations/unknown token
usage, and stop later admission. Ready cancellation creates no task. Dataset
count stays `total`; `executed`/`unexecuted`, `complete`, run stop reason and
configured duration make partial coverage explicit. Partial accuracy excludes
unexecuted cases and is null for no attempts. CLI interruption prints valid JSON
and exits unsuccessfully. Synchronous preflight and approved cleanup grace can
extend observed command time; external provider/GPU termination is not inferred.

All 432 tests (387 library, 45 integration), formatting, workspace all-target check
and Clippy pass. Log: `/tmp/cogfabric-benchmark-cancellation-tests.log`. Virtual-time
and scripted cancellation tests retain a successful prefix, cancel the next task
and never admit the last one. Actual CLI/stalled-provider tests cover deadline,
SIGINT, JSON/nonzero exit and durable cancelled task status. Successful CLI
arithmetic with an explicit five-second ceiling also passed: evidence
`/tmp/cogfabric-bench-deadline-smoke.mOASVP`. No real model study or optimized
source-install refresh was run for this cancellation revision. Independent
reasoning/expert evaluation and broader lifecycle requirements remain open.

### Benchmark model/configuration disclosure verification

Basic reports now record validated declared configuration, its serde_json
checksum, package version and compiled local-role prompt identity. Bench and
compare share a bounded SQLite identity projection for backend labels, expert
bindings and primary registration snapshots. Reasoning text is not copied into
Rust for identity extraction. Limits cover source row length, projected labels,
snapshots, event count and aggregate projected bytes; malformed/non-object or
duplicate primary metadata fails closed. Declared configuration and compiled
prompt identity do not attest replacement-backend behavior or neural weights.

All 434 tests (389 library, 45 integration), formatting, workspace all-target
check and Clippy pass. Log: `/tmp/cogfabric-benchmark-identities-tests.log`.
Regressions cover large excluded reasoning, malformed/oversized identity data,
count/aggregate ceilings, configuration hashes/home omission, requested-versus-
reported labels, tool-only empty labels and invalid configuration before ready
cancellation. Actual CLI arithmetic metadata smoke passed with no model labels:
`/tmp/cogfabric-bench-identities-smoke.gX4eGx`. Scoring, permissions and historical
reports remain unchanged. No new live study or optimized install is claimed.

### Trusted replaceable Praxis router verification

Expert selection now has an operator-trusted Rust interface with cached declared
semantic identity. The default calls the existing tag algorithm; only two known
enabled IDs from the original task snapshot are accepted. Policy audit precedes
callbacks, transactions/mutexes are released first, old Engine clones retain
handles and excluded comparison profiles never invoke the callback. Model/tool
budgets, kernel authorization and checker/workflow admission remain unchanged.
Native callbacks are not sandboxed or preemptible, and implementation identity
is not attested. General provisioning, policy catalogs, independent scheduler
replacement and calibrated utility remain incomplete. See ROUTING.md.

After interruption, previous temporary compiler/log artifacts were absent. The
pinned compiler was rebuilt from reviewed FlatBuffers commit
`7e163021e59cca4f8e1e35a7c828b5c6b7915953`, with no host package changes. Fresh
verification used rustc/cargo 1.97.1, flatc/crate 25.12.19 and
`/tmp/cogfabric-router-target-20261013`, reusing cached Cargo dependencies.
Formatting, workspace all-target check, all 438 tests (393 library, 45 integration)
and Clippy with warnings denied pass. Current log:
`/tmp/cogfabric-router-verification.log`; compiler bootstrap log:
`/tmp/cogfabric-router-flatc-build.log`. Four new router tests cover bounds,
lock-free re-entry, snapshot disable, clone/replacement isolation, audit failure
and ablation exclusions. Actual CLI arithmetic/policy audit smoke also passed:
`/tmp/cogfabric-router-smoke.NVCRKY`. No new live-model or optimized-install
claim follows. Historical /tmp evidence remains nonportable, not recreated proof.

### Skill inventory bounds and shared capacity verification

Skill row projections now cap count and SQL field bytes before owned Rust copies,
strictly parse tags and validate identity, description, enable state and versions.
New legacy writes use those rules, with nonempty unique tags; valid pre-existing
empty tags remain readable. Immediate transactions share retained-ID admission
between legacy and manifest paths, including concurrent connections. Existing-ID
idempotency and version registration still work at the ID ceiling. Invalid rows
and over-cap databases fail without truncating, repairing or deleting records.
Health validates retained inventory and graph/model/document metadata in one
read transaction, exposing `retained_skill_ids` as an informational count.

All 442 tests (397 library, 45 integration), formatting, workspace all-target check
and Clippy pass. Log: `/tmp/cogfabric-skill-inventory-verification.log`. Four new
regressions cover corrupt/oversized records, legacy empty tags, capacity boundaries
and rollback, competing connections and denial before routing/model dispatch.
Corrected positional-ID CLI registration/duplicate-tag smoke passed at
`/tmp/cogfabric-skill-inventory-smoke.sTMHAw`; an earlier `--id` spelling failed
Clap parsing and was not counted as validation. CLI health/count smoke passed at
`/tmp/cogfabric-skill-health-smoke.9Nzbzh`. No model load/inference or optimized
installation was tested for this storage revision. These checks bound metadata,
not authenticity against an owner who can rewrite storage or neural quality.

### Manifest read bounds and active identity verification

Active graph, activation and idempotent-registration queries now apply SQL byte
guards before Rust copies of bodies, checksums and identity fields. Bounded rows
are verified incrementally, with active-capacity and duplicate-identity denial.
Existing-version registration verifies its stored body before returning known
registration success; a retained checksum alone no longer hides corruption.
Activation rejects invalid explicit IDs/versions before querying. Errors preserve
the corrupted records and deny implicit promotion or repair. Hashes still provide
local consistency rather than owner-resistant authenticity or code signatures.

All 445 tests (400 library, 45 integration), formatting, workspace all-target
check and Clippy pass. Log: `/tmp/cogfabric-manifest-bounds-verification.log`.
Three regressions cover stored-body corruption, field bounds across read paths
and duplicate/excessive active sets, including a deliberately missing uniqueness
index. Audit counts and active flags remain unchanged on failure. Valid actual
CLI register/idempotent/activate/health smoke passed:
`/tmp/cogfabric-manifest-bounds-smoke.AWGFjP`. No model inference/load, new tool
permissions or optimized installation is claimed for this storage revision.

### Active routing projection consistency

Enabled active manifests now require their bounded routing description and parsed
tag projection to match the verified immutable body before graph acceptance.
Valid-but-different projection fields therefore fail task snapshots and health,
without rewriting data or issuing new success audits. This is a consistency
check, not authenticity against an owner who can rewrite both body and hash.
Reviewed version activation still updates the projection atomically, while
previous task snapshots retain their original fields/versions.

All 447 tests (402 library, 45 integration), formatting, workspace all-target
check and Clippy pass. Log: `/tmp/cogfabric-manifest-projection-tests.log`. Two
new regressions cover projection drift and legitimate version replacement with
retained snapshots. Valid actual CLI register/activate/health also passed:
`/tmp/cogfabric-projection-smoke.wPHJe9`. No model load or live quality measurement
was performed. Broader independent evaluation and module lifecycle remain open.

### Explicit damaged-expert containment

`skill-disable ID` now validates the remaining active graph with only the explicit
target excluded, then atomically changes its enable flag and records the audit.
A corrupted target body or drifting projection can therefore be contained
without treating it as valid. Reverse dependencies and unrelated corrupt active
records still block disable; there is no cascade, forced bypass or automatic
promotion. Snapshots/health/activation retain full validation for enabled experts.
Corrupted bodies/hashes remain untouched. An operator may subsequently activate
a separately verified older version under the normal lifecycle checks. Invalid
retained skill fields may still require reviewed repair/restoration even after
disable; this does not silently normalize bad inventory data.

All 450 tests (405 library, 45 integration), formatting, workspace all-target
check and Clippy pass. Log: `/tmp/cogfabric-expert-containment-tests.log`. Three
regressions verify containment plus reviewed rollback, reverse-dependency/other-
corruption refusal and atomic audit-failure rollback. Actual CLI containment
with an intentionally damaged temporary expert passed:
`/tmp/cogfabric-containment-smoke.7K1MQu`. The initial check used a misspelled
compiler path; verification was rerun with the existing pinned 25.12.19 compiler.
No model inference/load, executable permission or optimized install is claimed.


### Explicit dependent-set containment validation

`skill-disable-set ID...` contains only the operator-selected set, bounded to
256 distinct canonical IDs. Remaining graph verification precedes atomic flag
updates and per-ID disable audits. Three new regressions cover a corrupted
root/dependent chain with an unselected independent survivor, incomplete-set
refusal, empty/duplicate/invalid/oversized/unknown/already-disabled requests,
and rollback after a later audit failure. No inferred cascade or body repair.

All 453 tests (408 library, 45 integration) pass. `cargo fmt --all -- --check`,
`cargo check --offline --workspace --all-targets`,
`cargo test --offline --workspace --all-targets` and
`cargo clippy --offline --workspace --all-targets -- -D warnings` pass with
flatc 25.12.19 paired to the pinned Rust crate. Test log:
`/tmp/cogfabric-disable-set-tests.log`. Actual temporary CLI corruption,
incomplete selection rejection, complete set disable and empty-active health
passed in `/tmp/cogfabric-disable-set-smoke.q17scmqs`. Initial smoke setup used
unsupported backend `mock` then searched `.db`; corrected to `demo` and
`fabric.sqlite3`. No inference, model load, schema migration, protocol change,
optimized install or fresh clean-OS validation is claimed. Independent reasoning
quality, general executable experts/isolation and model residency remain open.


### Independent shortest-path checker validation

The bounded `shortest_path/v1` criterion verifies supplied directed unweighted
graphs, including alternative optima and unreachable goals. Six new tests cover
all 64 three-node directed graphs and every endpoint pair against simple-path
enumeration, malformed/oversized criteria and answers, direction/cycles/nonoptimal
candidates, task/actor/agent denials, registered-checker revision and tool-budget
failure, and comparison scoring without expected-answer leakage. The existing
recovery accounting allowlist includes `path.verify`; saved-result checking uses
the same criterion parser and original reservations. No executable plugin,
external fact source or runtime filesystem/network permission is added.

All 459 tests (414 library, 45 integration), formatting, workspace all-target
check and Clippy pass with pinned flatc/Rust FlatBuffers 25.12.19. Commands:
`cargo fmt --all -- --check`, `cargo check --offline --workspace --all-targets`,
`cargo test --offline --workspace --all-targets`, and
`cargo clippy --offline --workspace --all-targets -- -D warnings`.
Test log: `/tmp/cogfabric-shortest-path-tests.log`. Actual CLI plus temporary
loopback OpenAI HTTP fixture passes in `/tmp/cogfabric-path-smoke.h_5fzot5`,
returning a completed result with exact checked answer and criterion evidence.
This deterministic fixture does not establish Qwen effectiveness, held-out
reasoning gains, external graph truth, weighted routing or neural safety. No
optimized install/clean-OS refresh or real-model inference is claimed here.
General independent executable verification, expert provisioning/isolation,
model residency and broader release evaluation remain incomplete.


### Frozen graph diagnostic corpus validation

Added 16 original public shortest-path criteria, separately hashed manifest/oracle
labels and independent exhaustive simple-path enumeration in
`tests/shortest_path_corpus.rs`. Comparison regressions prepare all rows, accept
independently checked optima, and reject forged verification objects and rejected
runtime outcomes. Corpus includes four unreachable cases, two identity paths and
multiple alternative optima. Public examples are not independent human-reviewed,
held-out or contamination-assessed data. No model result is claimed.

All 461 tests (415 library, 46 integration) pass with formatting, workspace
all-target check and Clippy. Commands: `cargo fmt --all -- --check`,
`cargo check --offline --workspace --all-targets`,
`cargo test --offline --workspace --all-targets`, and
`cargo clippy --offline --workspace --all-targets -- -D warnings`.
Pinned flatc/Rust FlatBuffers 25.12.19 pairing is unchanged. Log:
`/tmp/cogfabric-path-corpus-tests.log`. Read-only query of the configured local
LM Studio model list failed with connection refusal (curl exit 7); Qwen graph
comparison remains unrun. No server launch, weight download/load/unload, new tool
permission, runtime schema/protocol change or optimized-install validation.
Independent unseen quality/security evaluation and broader lifecycle gates stay
open. BENCHMARKING.md records provenance and the bounded follow-up procedure.


### Revision-chain admission verification

Praxis now admits critique only if the complete critic/reflector/revised-solver
sequence fits remaining cycles, calls, output reservations and bounded prompt
bytes. Per-call durable charges, policy checks, wall time and cancellation remain
authoritative. Admission is not a precharge, time guarantee or measured utility
estimate. An unavailable chain preserves the unverified candidate and records
`skip_revision` / `insufficient_revision_budget`. Independent checker revision
is unchanged. No permission, provider call ceiling or recovery allowance grows.

All 462 tests (416 library, 46 integration), formatting, workspace all-target
check and Clippy pass with existing flatc/Rust pairing 25.12.19. Commands:
`cargo fmt --all -- --check`, `cargo check --offline --workspace --all-targets`,
`cargo test --offline --workspace --all-targets`, and
`cargo clippy --offline --workspace --all-targets -- -D warnings`.
Log: `/tmp/cogfabric-revision-admission-tests.log`. Focused tests initially found
three old expectations of critic calls without a feasible follow-up. Tests now
assert avoided dispatch; the valid critique/revision test has explicit sufficient
call/output budgets and still exercises real critique/reflection. A new regression
covers exhausted cycles, output reservations and prompt bytes. Existing call-limit
regression now proves two calls saved without promoting the candidate.

Actual CLI/HTTP fixture `/tmp/cogfabric-revision-admission-smoke.qmquuoj1`
confirmed only planner+solver dispatch with a one-cycle ceiling, preserved answer,
unverified status and the new stop reason. Initial smoke setup wrongly assumed
`init` saves config; corrected by explicitly supplying a temporary configuration.
No live-model quality, energy/speed improvement, clean-OS install or calibrated
expected utility is claimed. General scheduling, independent reasoning evaluation,
expert provisioning/isolation and physical model residency remain incomplete.


### Current optimized host installation refresh

On 2026-10-13, exact source `840e63d55fa7af3b99a24d683104064e4a9f2c24`
installed both packages into `/tmp/cogfabric-current-install.rTuVwk` using
Rust/Cargo 1.97.1 and flatc/Rust FlatBuffers 25.12.19. Commands:
`cargo install --offline --locked --path . --root PREFIX` and
`cargo install --offline --locked --path crates/cogfabric-server --root PREFIX`.
Core optimized build: 2m17s; server: 56.30s. This is the current host with cached
Cargo dependencies, not a fresh OS/dependency-download validation.

Both `scripts/installed-smoke.sh PREFIX/bin/cogfabric` and
`scripts/installed-http-smoke.sh PREFIX/bin/cogfabric PREFIX/bin/cogfabric-server`
passed. Evidence directories: `/tmp/cogfabric-installed-smoke.PRz9GB` and
`/tmp/cogfabric-installed-http.dWe7xP`; installation/toolchain/source/hash logs
remain under the installation prefix. Core checks cover persistence, RAG candidate
promotion/rollback, typed sockets, demo inference, same-image tool/inference
workers, denials, recovery and cleanup. HTTP checks cover authentication, Origin
denial, discovery, typed arithmetic/SQL workers with confirmed reaping and graceful
shutdown, deliberately using an unavailable upstream. Installed disable-set help
also parses. No live-model quality or GPU inference is established by these runs.

Binary SHA-256:
- CLI: `e16e12e89725a820f93518e31037e0c0fc14c1e0a49972eff4d73482be571ef2`
- Server: `61e40bc77fcc1978f9e3fdf799af7449178462c88544b33021c7ed38f69d5594`

Script SHA-256:
- CLI smoke: `afa1fba2e74971edf335ae7f485d10e0d2fe09566039d5d7dcccd679242073cd`
- HTTP smoke: `950ff16da845b970466e5af0b335dde9733e457760b4b81a65cc4dfc81976723`

Hosted CI run `38420337608` also completed successfully for this exact source:
https://github.com/DrapNard/cognitive-fabric/actions/runs/38420337608
The earlier clean Arch evidence remains scoped to its recorded older source;
this refresh does not replace it with a claim of current clean-OS validation.
Source verification already passed all 462 tests, formatting, workspace check
and Clippy before these installs; documentation-only evidence recording does not
require repeating those checks. Full V1 remains incomplete: general scheduling,
independently provisioned executable experts/isolation, physical model residency
and independent unseen reasoning/robustness evaluation are still open.


### Trusted recovery-pinned subtask scheduler validation

`Engine::with_subtask_scheduler` installs a cached versioned trusted Rust policy.
Validated full dependency orders cannot change graph definitions or allowances.
Intent audit precedes callback, and a graph-hash-bound decision precedes subtask
state changes. Recovery validates bounded, unique, correctly ordered records and
sequential execution; supported continuation reads the selected order without
reinvoking policy. Legacy unmarked graphs retain stable order. Benchmark reports
disclose the scheduler and no implementation attestation. See SCHEDULING.md.

All 466 tests (420 library, 46 integration) pass; formatting, workspace check and
Clippy pass with flatc/Rust FlatBuffers 25.12.19. Commands:
`cargo fmt --all -- --check`, `cargo check --offline --workspace --all-targets`,
`cargo test --offline --workspace --all-targets`, and
`cargo clippy --offline --workspace --all-targets -- -D warnings`.
Log: `/tmp/cogfabric-scheduler-tests.log`. Four new tests cover custom reverse
independent-step execution, engine clone preservation, persisted order reads,
eight tampering/missing/duplicate variants, invalid selections/descriptors,
invalid-order dispatch denial and audit failure before callback. Existing actual
HTTP recovery regressions pass for default/legacy ordering. Custom reversed-order
execution/reconstruction is tested; a separate live HTTP resume of that custom
order is not claimed. CLI default-order HTTP/graph audit passed in
`/tmp/cogfabric-scheduler-smoke.ot9nq_t_` with four expected calls.

Initial compilation found a temporary mutex-guard type mismatch, corrected before
verification. The first unrestricted-in-scope library command ran under restricted
socket permissions and failed IPC fixtures; the permission-enabled run identified
one legacy test-copy filter omitting the new required records. The fixture now
copies the full graph scheduling history. Clippy required moving the recovery
helper before its test module; that source-order-only fix passed formatting,
check and Clippy after the passing complete test run.

Native policies remain trusted/nonpreemptible metadata callbacks, not untrusted
plugins or executable attestation. Graph hashes do not protect against an owner
rewriting all data. No new tool permission, budget, remote policy loader, physical
GPU residency or parallel/general module scheduling is supplied. The prior
optimized-install evidence is scoped to `840e63d`; no current optimized refresh
or independent model-quality improvement is claimed. Full release gates remain
open for broader scheduling, provisioning/isolation, residency and evaluation.


### Custom scheduler public HTTP continuation proof

Two added regressions extend scheduler proof from execution/reconstruction to
public approved continuation. A separately saved independent graph ordered
`[1,0]` with node 1 complete resumes only node 0 and the final solver over actual
loopback HTTP. Assertions preserve one execution-settings record, one schedule
intent/decision, four total charged calls, 1,024 reserved outputs, and original
remaining allowances (four calls / 1,976 output tokens). Final sorting is checked
independently. A companion regression changes completed prefix order, removes
the required schedule or changes descriptor version; preview and approved resume
fail before network dispatch, preserving all task/event state and charges.
This is deterministic HTTP integration, not Qwen quality or arbitrary recovery.

All 468 tests (422 library, 46 integration), formatting, workspace all-target
check and Clippy pass with the existing FlatBuffers 25.12.19 pairing. Commands:
`cargo fmt --all -- --check`, `cargo check --offline --workspace --all-targets`,
`cargo test --offline --workspace --all-targets`, and
`cargo clippy --offline --workspace --all-targets -- -D warnings`.
Log: `/tmp/cogfabric-custom-resume-tests.log`; focused HTTP proof log:
`/tmp/cogfabric-custom-resume-focused.log`. Initial Clippy flagged a manual test
loop counter; replaced with enumeration and reran all gates, including strengthened
budget assertions. Production behavior is unchanged in this test/documentation
commit. No live provider inference, optimized-install refresh or general recovery
claim. SCHEDULING.md and IMPLEMENTATION_MATRIX.md record the expanded proof;
broader scheduling, untrusted expert isolation/provisioning, model residency and
independent unseen model studies remain open V1 requirements.


### Frozen real-Qwen partial graph evidence validation

All 469 tests (422 library, 47 integration), formatting, all-target check and
Clippy pass using existing FlatBuffers 25.12.19. Commands:
`cargo fmt --all -- --check`, `cargo check --offline --workspace --all-targets`,
`cargo test --offline --workspace --all-targets`, and
`cargo clippy --offline --workspace --all-targets -- -D warnings`.
Log: `/tmp/cogfabric-live-path-evidence-tests.log`. A new fixed-report regression
independently enumerates paths to recheck all 56 outcomes and reported pass bits,
source/dataset/workflow hashes, unique case/arm pairs, executed/passed/common-case
counts and charged call/tool totals. It rejects treating a completed invalid path
as proof. Existing corpus provenance checks now disclose partial live evaluation;
labels and acceptance criteria are unchanged. Report data is public diagnostics,
not training, independent held-out review or a neural promotion gate.

BENCHMARKING.md records the exact unchanged 20-minute deep run, configuration,
partial-GPU setup, initial failed default load, 56/96 outcomes, six expert timeouts
and one transport failure. Runtime stop is recorded honestly as incomplete; missing
token metrics remain null, and provider GPU stopping remains unknown. No expert
or collective benefit is demonstrated. Source `22dbc5a` hosted CI `38423013492`
succeeded before this test/data/documentation change. No production runtime code,
permissions, thresholds or release tag changes. General scheduling, isolated
expert provisioning, ownership-aware residency and independent unseen studies
remain incomplete.


### Optional advice timeout containment validation

All 470 tests (423 library, 47 integration), formatting, workspace all-target
check and Clippy pass with existing FlatBuffers 25.12.19 pairing. Commands:
`cargo fmt --all -- --check`, `cargo check --offline --workspace --all-targets`,
`cargo test --offline --workspace --all-targets`, and
`cargo clippy --offline --workspace --all-targets -- -D warnings`.
Log: `/tmp/cogfabric-advice-timeout-tests.log`. A paused-clock regression covers
shared optional advice timeout followed by independently checked solving,
preserved call/output charges and unavailable usage; failure-audit denial and
non-timeout shared errors both prevent further calls. Existing bound-model,
structured-workflow, cancellation, recovery and managed-worker regressions pass.

Actual CLI/HTTP fixture `/tmp/cogfabric-advice-timeout-smoke.4fk1xuvh` stalled the
first optional call under a six-second task allowance, then served planner and
solver. The checked path completed with three calls and 832 reserved output
tokens; input/output usage stayed null and timeout fallback was durably audited.
The provider-side fixture remained independently controlled, so cancellation does
not prove upstream computation stopped. No new live Qwen score, optimized install,
calibrated expected utility or general provider recovery guarantee is claimed.
This addresses a measured failure mode while preserving the adverse historical
Qwen study. General scheduling, untrusted expert isolation/provisioning, physical
model residency and independent unseen model evaluation remain V1 blockers.


### Structured partial-advice deadline regression gate

All 471 tests (424 library, 47 integration), formatting, workspace all-target
check and Clippy pass with existing flatc/Rust FlatBuffers 25.12.19. Commands:
`cargo fmt --all -- --check`, `cargo check --offline --workspace --all-targets`,
`cargo test --offline --workspace --all-targets`, and
`cargo clippy --offline --workspace --all-targets -- -D warnings`.
Log: `/tmp/cogfabric-partial-advice-tests.log`. The new paused-clock regression
proves one shared structured-workflow deadline, discarded partial advice, no
replay or refund, preserved 1,024 output reservations and independently checked
main solving. Actual CLI/HTTP fixture
`/tmp/cogfabric-partial-advice-smoke._4rwx3oj` confirms dependency advice is not
forwarded into main reasoning after the second step stalls. No production logic,
permissions, acceptance thresholds, original Qwen results or schema changes in
this test/documentation commit. Provider GPU stopping, general backend recovery,
independent reasoning quality, untrusted expert provisioning/isolation and
ownership-aware residency remain unproven release requirements.


### Bound-advice audit and integrity failure gate

All 472 tests (425 library, 47 integration), formatting, workspace all-target
check and Clippy pass with existing flatc/Rust FlatBuffers 25.12.19. Commands:
`cargo fmt --all -- --check`, `cargo check --offline --workspace --all-targets`,
`cargo test --offline --workspace --all-targets`, and
`cargo clippy --offline --workspace --all-targets -- -D warnings`.
Log: `/tmp/cogfabric-bound-advice-tests.log`. New negative coverage injects bound
advice audit failures at expert dispatch, solver authorization, model reservation
and structured step logging; the test confirms model snapshot admission occurred
and primary inference never runs. Its policy trigger is scoped to the advice role
to avoid passing via an unrelated earlier retrieval failure. One prior regression
expected broad provider-error fallback; it now asserts fatal unclassified failure,
no primary calls, retained 192-token reservation and unavailable usage.

Actual CLI/HTTP `/tmp/cogfabric-bound-audit-smoke.qwjf3syq` returns bound advice,
then rejects its result audit: one charged domain call, no primary HTTP call and
no fake availability-fallback event. Positive fixture
`/tmp/cogfabric-bound-timeout-smoke.q9l2f6gx` proves typed timeout still gives
exactly domain/primary/primary requests, a checked final path, three calls and
832 output reservations with unknown usage. This is a deliberate fail-closed
compatibility tightening, not improved Qwen quality. An initial edit helper stopped
before writing; the corrected scoped regression and all gates were rerun. No new
model study, optimized install, protocol schema or release claim. General module
scheduling, isolated expert provisioning, physical residency and independent
unseen evaluations remain incomplete.


### Durable reservation and notification failure gate

All 474 tests (427 library, 47 integration), formatting, workspace all-target
check and Clippy pass with existing flatc/Rust FlatBuffers 25.12.19. Commands:
`cargo fmt --all -- --check`, `cargo check --offline --workspace --all-targets`,
`cargo test --offline --workspace --all-targets`, and
`cargo clippy --offline --workspace --all-targets -- -D warnings`.
Log: `/tmp/cogfabric-reservation-order-tests.log`. Two new regressions first record
a successful model call, then verify: failed DB reservation preserves every prior
session metric/charge; post-commit observer poison retains the second reservation,
no second backend execution and unknown durable audit completion. Bound-advice
model-dispatch insertion denial now correctly reports zero uncommitted charges.

CLI/HTTP reservation-denial fixture
`/tmp/cogfabric-reservation-order-smoke.pha4yuev` passed with zero calls, output
reservations and prompt bytes, no model-dispatch event and no HTTP request. Its
initial smoke expectation of known zero usage was corrected to the existing
conservative terminal-failure null policy. The later committed-notification
classification is covered by the full passing unit gate; no claim of live CLI
observer poisoning or provider GPU completion is made. No new model study,
optimized installation, permissions, acceptance thresholds or protocol schemas.
General scheduling, independent expert provisioning/isolation, physical residency
and independent unseen quality evaluation remain release work.


### Strict agent JSON boundary validation

All 479 tests (431 library, 48 integration), formatting, workspace all-target
check and Clippy pass with existing flatc/Rust FlatBuffers 25.12.19. Commands:
`cargo fmt --all -- --check`, `cargo check --offline --workspace --all-targets`,
`cargo test --offline --workspace --all-targets`, and
`cargo clippy --offline --workspace --all-targets -- -D warnings`.
Log: `/tmp/cogfabric-strict-agent-json-tests.log`. Five new regressions cover
valid numeric/scalar preservation, duplicate decoded/nested/array keys, bounds/
recursion/trailing data, proposal and correlated-history rejection, real provider
HTTP ambiguity with a valid control, and real server HTTP rejection before native
inference. Existing native FlatBuffers, managed workers, disconnects and client
workflow checks pass. No live model study, external tool execution, optimized
installation, general JSON Schema validator or arbitrary client compatibility
claim. General scheduling, isolated expert provisioning, physical residency and
independent unseen reasoning/security evaluations remain release work.


### Remaining provider JSON boundary gate

All 482 tests (434 library, 48 integration), formatting, workspace all-target
check and Clippy pass with existing flatc/Rust FlatBuffers 25.12.19. Commands:
`cargo fmt --all -- --check`, `cargo check --offline --workspace --all-targets`,
`cargo test --offline --workspace --all-targets`, and
`cargo clippy --offline --workspace --all-targets -- -D warnings`.
Log: `/tmp/cogfabric-provider-json-tests.log`. Three new regressions cover actual
reasoning-provider HTTP duplicate answer/model/usage fields, fenced advisory
nested/escaped duplicates with valid controls, and actual native inventory HTTP
ambiguity while preserving valid unknown metadata. Existing CLI residency tests
now also inject duplicate initial inventory and duplicate post-load reply. The
first produces no POST; the second preserves interrupted/unknown outcome and
neither causes another network request. These are isolated fixtures, not real
model lifecycle mutations. The first expanded scenario assertion selected the
wrong test branch; corrected and reran all gates without changing acceptance
criteria. No live model benchmark, optimized install, new permissions or protocol
schema. General module scheduling, isolated expert provisioning, physical model
residency and independent unseen evaluations remain incomplete.


### Versioned capability discovery gate

All 487 tests (439 library, 48 integration), formatting, workspace all-target
check and Clippy pass with existing flatc/Rust FlatBuffers 25.12.19. Commands:
`cargo fmt --all -- --check`, `cargo check --offline --workspace --all-targets`,
`cargo test --offline --workspace --all-targets`, and
`cargo clippy --offline --workspace --all-targets -- -D warnings`.
Log: `/tmp/cogfabric-capability-discovery-tests.log`. Five new regressions cover
legacy checksum preservation (pre-change CLI captured checksum
`e43b6ec09af5f9be056f0f6b27c971439b42a0857eaa0bee812d107c874ecc91`), invalid/
duplicate/excessive declarations, semantic lookup, disabled/current/pinned versions,
legacy-placeholder precedence, gap inspection without grants/candidates, actual
engine alias routing while activation changes during interpretation, and a large
catalog that preserves the solver by skipping oversized optional interpretation.
Sensitive alias metadata remains denied by the kernel.

Actual CLI registration/activation, compatible/incompatible lookup, explicit
metadata disclaimers and disabled exclusion pass in
`/tmp/cogfabric-capability-lookup-smoke.ce2skzeh`. No model inference or lifecycle
mutation is needed for lookup. Existing serialized manifests keep canonical hashes;
Rust struct-literal callers have an additive source-field requirement documented
in EXPERTS.md. No new live quality study, optimized install, executable plugin,
protocol schema or database migration. General scheduling, isolated provisioning,
physical residency and independent unseen model evaluations remain release work.


### Capability binding provenance gate

All 488 tests (440 library, 48 integration), formatting, workspace all-target
check and Clippy pass with existing flatc/Rust FlatBuffers 25.12.19. Commands:
`cargo fmt --all -- --check`, `cargo check --offline --workspace --all-targets`,
`cargo test --offline --workspace --all-targets`, and
`cargo clippy --offline --workspace --all-targets -- -D warnings`.
Log: `/tmp/cogfabric-capability-binding-tests.log`. Existing in-flight replacement
coverage now asserts the old provider/capability versions in the audit. A new
regression requests five available providers plus one missing capability: four
are selected, the fifth is available/unselected with its versions, and the missing
binding stays null/unselected with explicit gap metadata. No version or permission
is fabricated.

Actual CLI/HTTP fixture `/tmp/cogfabric-capability-binding-smoke.i1wb1vse` records
`domain.sort` -> `reviewed.sort.s1`, provider 1.0.0 / capability 2.1.0, selected
and declaration-only with no permission grant. Original sorting is independently
checked after three expected interface/planner/solver calls. No live model study,
optimized install, operational expertise claim or new authority. General module
scheduling, isolated executable provisioning, physical residency and independent
unseen reasoning/security evaluations remain incomplete.


### Self-contained pinned protocol build validation

All 490 tests (440 library, 50 integration), formatting, workspace all-target
check and Clippy pass **with FLATC unset**, using the verified bundled bindings.
Commands: `cargo fmt --all -- --check`,
`cargo check --offline --workspace --all-targets`,
`cargo test --offline --workspace --all-targets`, and
`cargo clippy --offline --workspace --all-targets -- -D warnings`.
Log: `/tmp/cogfabric-bundled-protocol-tests.log`. Runtime socket, malformed-frame,
managed-worker and compatibility regressions therefore run on the fallback output.
Two new bundle regressions cover exact source/normalized runtime pins, every
schema/output checksum, stale schema/generated bytes, duplicate inventory and
wrong generator pin without repair. The explicit compiler regenerated identical
outputs; its actual source commit matches the recorded upstream pin.

Wrong and missing explicit compiler checks fail as intended, then pinned compiler
and bundled all-target checks recover successfully. Evidence:
`/tmp/cogfabric-flatc-negative.aYyN1n` (final logs and package file list).
`scripts/update-protocol-bindings.sh` generated staging evidence at
`/tmp/cogfabric-protocol-bindings.a0foYr`. A local **unpublished** core crate archive
was extracted into `/tmp/cogfabric-protocol-package.YbSeI6`; all-target check and
its two bundle tests pass with no FLATC, including Cargo's normalized manifest.
This tests the actual distributed file inventory, not an optimized fresh-OS
installation. Both workspace packages passed source checks; only the core archive
was extracted/tested. Generated sources total 375,777 bytes and are committed
specifically to remove the native compiler prerequisite while retaining paired IPC.

An edit helper initially failed to wire the normalized-manifest checker, producing
an unused-function Clippy failure. It was corrected and all gates rerun before
package verification. README documents default versus developer regeneration modes;
CI now checks both. No schema migration, model weights, new runtime permissions,
public crate publication, release tag, live quality study or current clean-OS
claim. General scheduling, isolated expert provisioning, physical residency and
independent unseen evaluations remain incomplete.

The staged whitespace check detected flatc's extra EOF blank lines. Exact compiler
bytes are preserved; a scoped generated-file attribute permits only that EOF style
and folds generated review content. This is formatting metadata, not a changed
binding/hash or a skipped protocol test.


### Optimized CLI and server installation without flatc — 2026-10-13

Exact runtime source `84e097cec37c71a09d71b75a5eee6bb841376979` installed both
optimized packages with `FLATC` unset into
`/tmp/cogfabric-bundled-install.nVwT2q`. Reported Rust/Cargo: 1.97.1. Commands:
`cargo install --offline --locked --path . --root PREFIX` and
`cargo install --offline --locked --path crates/cogfabric-server --root PREFIX`.
Core release build took 1m30s and server build 1m02s as reported by Cargo. This
uses the current host's C toolchain/linker and cached dependencies; it is not a
fresh OS or dependency-download study. No native FlatBuffers compiler was selected.

Both complete installed workflows passed:
- `scripts/installed-smoke.sh PREFIX/bin/cogfabric`: local persistence, reviewed
  example RAG promotion/rollback, typed sockets, demo inference, managed workers,
  policy denials, recovery and cleanup. Evidence:
  `/tmp/cogfabric-installed-smoke.RRHCKp`.
- `scripts/installed-http-smoke.sh PREFIX/bin/cogfabric PREFIX/bin/cogfabric-server`:
  authenticated discovery, Origin denial, arithmetic/SQL worker verification and
  reaping, and graceful shutdown against deliberately unavailable upstream
  inference. Evidence: `/tmp/cogfabric-installed-http.20mTuz`.

Binary SHA-256:
- CLI: `cd8a29fe6a37a71e6fb0339630d9c55665140ebe2c368df72dbf8704941d51af`
- Server: `6e4d5455e3a64a8eef9ad3cdd4c4515aa4fa3efa811670662b83ade45c904bc0`

Bundled generation manifest SHA-256:
`069657844f4c458c72858b69261e7097f2f6f59db8098f10bceba094c6391ba7`.
Source/toolchain/install/smoke/hash logs remain under the installation prefix.
The corresponding hosted CI run
[38454460668](https://github.com/DrapNard/cognitive-fabric/actions/runs/38454460668)
succeeded, including exact pinned compiler regeneration, all mandatory gates,
bundled all-target checking, local/HTTP workflows, security boundary probes and
offline training preflight. Source tests remain 490 passing (440 library,
50 integration); no runtime code changed in this evidence/documentation update.

No live-model coding quality, current clean-OS/GPU setup, provider ownership or
neural safety is established by installation success. The earlier clean Arch
results stay scoped to their recorded source. General scheduling, independently
provisioned isolated experts, physical residency and independent unseen model
studies remain open V1 requirements. No public crate/repository publication or
release tag was performed. HTTP_API.md now describes ordinary bundled builds
rather than requiring an obsolete compiler export.


### Agent control shape parity gate

All 492 tests (441 library, 51 integration), formatting, workspace all-target
check and Clippy pass with FLATC unset and the verified 25.12.19 bundle. Commands:
`cargo fmt --all -- --check`, `cargo check --offline --workspace --all-targets`,
`cargo test --offline --workspace --all-targets`, and
`cargo clippy --offline --workspace --all-targets -- -D warnings`.
Log: `/tmp/cogfabric-agent-control-shapes-tests.log`. A new core regression checks
supported string/named choices and rejects extra/nonnative controls. Actual server
HTTP coverage rejects unknown named-choice fields and text-part metadata before
backend invocation, then accepts a valid named choice as its positive control.
Existing native managed transports, proposals, disconnects and cleanup regressions
pass. This intentionally narrows previously silently ignored input; it does not
claim full JSON Schema enforcement or current live OpenCode/model compatibility.
No new host action, authority, optimized installation or independent quality study.
General scheduling, isolated executable provisioning, physical residency and
independent unseen evaluations remain open V1 work.

### Optional expert cancellation gate

All 493 tests (442 library, 51 integration), formatting, workspace all-target
check and Clippy pass with FLATC unset. Commands: `cargo fmt --all -- --check`,
`cargo check --offline --workspace --all-targets`,
`cargo test --offline --workspace --all-targets`, and
`cargo clippy --offline --workspace --all-targets -- -D warnings`.
Log: `/tmp/cogfabric-advice-cancellation-tests.log`.
The new regression covers legacy pending advice and a structured workflow with
one completed step before cancellation. It verifies retained reservations,
unknown reported usage, no fallback calls/events, no verified partial evidence
and bounded local backend-future cleanup after the broker observes cancellation.
The initial synchronous cleanup assertion failed because the broker had not yet
been polled; the test now awaits cleanup with a one-second ceiling. No production
behavior changed, no external provider termination or quality gain is claimed.

### Expert advice diagnostic reporting gate

All 494 tests (443 library, 51 integration) and mandatory formatting, all-target
workspace check and Clippy pass with FLATC unset. Commands:
`cargo fmt --all -- --check`, `cargo check --offline --workspace --all-targets`,
`cargo test --offline --workspace --all-targets`, and
`cargo clippy --offline --workspace --all-targets -- -D warnings`.
Log: `/tmp/cogfabric-advice-diagnostics-tests.log`. Tests cover typed timeout
classification from an actual pending scripted expert phase, comparison report
serialization, historical/unknown classifications, exclusion of error contents,
and oversized/event-count rejection. No live-model rerun or new quality result.
The additive JSON report fields change neither inference budgets nor permissions;
the additional SQLite projection is bounded to 129 rows and returns fixed labels.
General expert provisioning, residency and independent quality gates remain open.

### Live advice diagnostic artifact gate

Source b6b704323cac67b54935fd06397eeb66113be673 completed the live four-case
comparison (24 tasks, 282.33 seconds). Independent exhaustive simple-path
validation agrees with every score. Experts scored 2/4 with four typed advice
timeouts; alone/tools/recursive/collective scored 3/4 and memory 2/4. Original
budgets remained enforced; no expert gain, unseen quality or causal before/after
claim is supported. Public results and their hashed summary are retained in
`evaluation/results/qwen3-8b-advice-diagnostics-four-cases*.json`.

All 495 tests (443 library, 52 integration), formatting, workspace all-target
check and Clippy pass with FLATC unset. Commands: `cargo fmt --all -- --check`,
`cargo check --offline --workspace --all-targets`,
`cargo test --offline --workspace --all-targets`, and
`cargo clippy --offline --workspace --all-targets -- -D warnings`.
Log: `/tmp/cogfabric-live-advice-report-tests.log`. The new frozen artifact test
validates hashes, task/input uniqueness, independent scores, charged calls and
diagnostic totals. No permission expansion or model-weight changes. Advice
latency/usefulness, independent evaluations and broader lifecycle remain blockers.

### Concise expert advice gate

All 495 tests (443 library, 52 integration), formatting, workspace all-target
check and Clippy pass with FLATC unset. Commands: `cargo fmt --all -- --check`,
`cargo check --offline --workspace --all-targets`,
`cargo test --offline --workspace --all-targets`, and
`cargo clippy --offline --workspace --all-targets -- -D warnings`.
Log: `/tmp/cogfabric-concise-advice-tests.log`. The legacy/structured cancellation
regression now also verifies both paths carry the concise contract; existing
shared/bound timeouts, partial-advice discard, admission, audit failure and charged
reservation regressions pass. No policy or budget expansion.

The direct public Qwen probe returned concise advice in 3.93 seconds/17 tokens
with a natural stop, while the original 192-token request exceeded 30 seconds.
A 64-token variant was truncated and incorrect. Raw requests/responses and
limitations are retained separately from the frozen six-profile report. This
single sequential probe does not establish stable latency or expert quality;
full revised-workflow measurement remains the next verifiable milestone.

### Revised live collective advice evidence

Source 21970615d1b22439bec35e6082277f99f86b1a1d completed 24 repeated public
four-case tasks in 227.29 seconds with matching operator configuration and fresh
state. Expert tasks all independently verified (4/4), three calls each, zero
advice fallback events; alone scored 3/4. Historical failed/time-out outcomes
remain frozen. Independent simple-path enumeration validates every pass bit in
both reports. This is a small sequential workflow observation, not a causal,
held-out or independent human-reviewed quality study. Model/provider/device state
was not frozen; no general expert advantage or trained network is claimed.

All 496 tests (443 library, 53 integration), formatting, workspace all-target
check and Clippy pass with FLATC unset. Commands: `cargo fmt --all -- --check`,
`cargo check --offline --workspace --all-targets`,
`cargo test --offline --workspace --all-targets`, and
`cargo clippy --offline --workspace --all-targets -- -D warnings`.
Log: `/tmp/cogfabric-concise-live-comparison-tests.log`. A shared frozen-report
checker verifies hashes, uniqueness, independent scores, model-call charges and
diagnostic totals; revised expert outcomes additionally require completed status,
three calls, one phase and no fallback. No runtime code changed in this evidence
commit. Broader expert provisioning, residency and independent evaluation remain.

### Expert advice cancellation through the socket service

The real Unix-socket service cancellation regression now covers all four paths
for pending optional workflow advice, as well as ordinary inference: request
client disconnect, service shutdown, cancel-active and task-specific cancel.
The fixture stalls a loopback HTTP provider during expert advice; each path
persists cancelled status and terminal progress where observed. It verifies one
durable call/192-token reservation, unknown provider usage, exactly one advice
phase, no timeout fallback event and no main planner dispatch. Existing busy,
wrong-task/prior-task cancellation and broker cleanup assertions remain intact.
This tests transport/lifecycle cancellation, not physical provider GPU stopping.
No production code, permission or inference budget changed.

Socket advice gate: all 496 tests (443 library, 53 integration), formatting,
workspace all-target check and Clippy passed with FLATC unset. Commands:
`cargo fmt --all -- --check`, `cargo check --offline --workspace --all-targets`,
`cargo test --offline --workspace --all-targets`, and
`cargo clippy --offline --workspace --all-targets -- -D warnings`.
Log: `/tmp/cogfabric-socket-advice-cancellation-tests.log`. The expanded existing
regression runs eight cases; its targeted test also passed. An initial compile
attempt missed the test's qualified JSON macro; that was fixed before verification.
The separate 96-task live graph study remains running with its original deadline;
these socket fixtures use their own provider and never invoke Qwen. Provider/device
activity in the model study remains uncontrolled, including host build activity.

### Full public graph measurement gate

Source 40e18992a13c9e18b036a21ea94ea03b98427e5c completed all 96 tasks in
927.43 seconds. Independent exhaustive path enumeration agrees with every score.
Experts tied alone at 12/16 with 65 versus 16 calls; recursive scored 13/16.
Sixteen advice phases had no fallback. All unsuccessful outcomes remain counted,
including one inference timeout. No broad expert advantage, causal improvement,
held-out study or independent human review is demonstrated. Host/device/provider
activity was not controlled. Frozen source/binary/input/report hashes and all
outcomes are retained in the full-corpus report and summary.

All 497 tests (443 library, 54 integration), formatting, workspace all-target
check and Clippy pass with FLATC unset. Commands: `cargo fmt --all -- --check`,
`cargo check --offline --workspace --all-targets`,
`cargo test --offline --workspace --all-targets`, and
`cargo clippy --offline --workspace --all-targets -- -D warnings`.
Log: `/tmp/cogfabric-full-live-graph-tests.log`. The shared independent report
checker now validates four- and sixteen-case reports, complete-run coverage,
hashes, unique case/arm identities, model/tool charges and diagnostic totals.
The corpus live-workflow flag is updated; independent-review flags stay false.
No production runtime, permission or original architecture changed. General
module/residency lifecycle and independent evaluation remain release blockers.

### Subtask final-answer format scope gate

All 498 tests (444 library, 54 integration), formatting, workspace all-target
check and Clippy pass with FLATC unset. Commands: `cargo fmt --all -- --check`,
`cargo check --offline --workspace --all-targets`,
`cargo test --offline --workspace --all-targets`, and
`cargo clippy --offline --workspace --all-targets -- -D warnings`.
Log: `/tmp/cogfabric-subtask-format-scope-tests.log`. A new scripted end-to-end
regression checks intermediate format scope, original constraints, dependent
results and the unchanged final solver contract/compiled verification. Existing
budget-bound, custom schedule, real-HTTP continuation, cancellation and audit
failure regressions pass. The first full run exposed removal of the established
subgoal instruction phrase; it was retained rather than weakening continuation
checks. Actual and conservative bound prompts now share one builder.

The root prompt/checkpoint hashes and final verification behavior are unchanged;
intermediate prompt bytes increase and are included in admission accounting.
No permissions or token ceilings expand. Live-model effect is not measured by
scripted tests, and prior full graph results remain tied to their original source.

### Fresh planning phase containment gate

All 499 tests (445 library, 54 integration), formatting, workspace all-target
check and Clippy passed with FLATC unset. Commands: `cargo fmt --all -- --check`,
`cargo check --offline --workspace --all-targets`,
`cargo test --offline --workspace --all-targets`, and
`cargo clippy --offline --workspace --all-targets -- -D warnings`.
Log: `/tmp/cogfabric-planning-phase-tests.log`. Paused-clock regressions prove
whole-phase timeout, partial strategy discard, charged reservations, unknown usage,
independent final checking and mandatory failure-audit persistence. Existing
continuation, socket cancellation, scheduler and budget tests pass. An initial
parallel run exposed a transient WouldBlock after test worker cancellation;
recovery's live-lease denial was preserved and its test now bounds the wait for
physical release while rejecting all other errors. Runtime recovery did not change.

No tool permissions, token ceilings or original deadlines expand. The phase timer
bounds async fresh planning only; trusted synchronous callbacks, saved phase
recovery and separate research exploration retain their stated limitations.
No current optimized installation or live-model benefit is claimed for this new
runtime revision. Broader lifecycle, scheduling and independent evaluation remain.

### Research exploration containment gate

All 500 tests (446 library, 54 integration), formatting, workspace all-target
check and Clippy pass with FLATC unset. Commands: `cargo fmt --all -- --check`,
`cargo check --offline --workspace --all-targets`,
`cargo test --offline --workspace --all-targets`, and
`cargo clippy --offline --workspace --all-targets -- -D warnings`.
Log: `/tmp/cogfabric-exploration-phase-tests.log`. Paused-clock end-to-end cases
cover pending explorer timeout followed by independently verified final solving,
fatal failure-audit denial, a non-typed backend error with timeout-like text, and
successful alternative/known-usage preservation. Reservations remain 768 tokens
for successful three-call tasks or 384 for two-call failures; no calls are refunded.
Existing planning containment, cancellation, recovery and negative policy tests
pass. No new authority or provider termination/quality claim. Current optimized
and real-provider verification for these latest phase changes remains pending.

### Inactive Rust reference candidate gate

All 501 tests (446 library, 55 integration), formatting, workspace all-target
check and Clippy passed with FLATC unset. Commands: `cargo fmt --all -- --check`,
`cargo check --offline --workspace --all-targets`,
`cargo test --offline --workspace --all-targets`, and
`cargo clippy --offline --workspace --all-targets -- -D warnings`.
Log: `/tmp/cogfabric-rust-reference-tests.log`. A real installed CLI imports the
source-linked guide into immutable quarantine and passes integrity; unattested
quality evaluation fails. The integration test validates quarantine, active
retrieval exclusion, promotion denial without quality and separate mechanical
retrieval. Draft tests establish no held-out quality or domain expertise.

An initial parallel suite hit a transient database-locked error during native
worker fixture Store::open. The unchanged targeted test and complete suite passed
on recheck; no production or native-worker test was weakened and the precise
contention source is unconfirmed. Reference edits created new immutable candidate
versions rather than overwriting quarantine. No runtime code, active model/skill,
permissions or learning acceptance thresholds changed. Independent Rust retrieval
review/security tests and explicit operator promotion remain required.

### Phase diagnostic reporting gate

All 502 tests (447 library, 55 integration), formatting, workspace all-target
check and Clippy pass with FLATC unset. Commands: `cargo fmt --all -- --check`,
`cargo check --offline --workspace --all-targets`,
`cargo test --offline --workspace --all-targets`, and
`cargo clippy --offline --workspace --all-targets -- -D warnings`.
Log: `/tmp/cogfabric-phase-diagnostic-reports-tests.log`. Tests distinguish
planning/exploration/expert families, unrelated tasks and unknown historical
classification; verify content exclusion and oversize rejection; project actual
scripted explorer timeouts; and recompute all arm diagnostic sums from detail rows.
Each bounded family adds a task-scoped SQLite query and fixed-label projection;
no strategy/error content is exposed by the counters. No policy or model change.
These additive report fields measure recorded attempts/fallbacks, not success,
physical provider stop or expected utility. Historical reports remain unchanged;
current optimized/live benchmark reporting refresh and broad release gates remain.

### Latest hosted dual-generator gate

Hosted run 38591572231 succeeded for exact source
5a782a2e3a2fc8f7c0e933a9c2dfcb357c234166:
https://github.com/DrapNard/cognitive-fabric/actions/runs/38591572231
The rust job and every substantive step succeeded. Logs confirm 502 passing Rust
tests, formatting, workspace all-target checking and Clippy, with the pinned
25.12.19 compiler selected through FLATC. The build script requires native outputs
to match reviewed bindings byte-for-byte. The separate env-u-FLATC locked check
also passed. CLI workflow, authenticated offline HTTP/typed-worker workflow,
offline security evaluation and training preflight steps all succeeded.
Log snapshot: `/tmp/cogfabric-current-hosted-ci.log`.
This strengthens protocol/build/reproducibility evidence for the current metadata
runtime. It provides no GPU, real residency, independent quality or neural safety
proof. The separately running RESEARCH study retains its own deadline/state.

Native-worker fixture isolation: parallel cases previously derived state directory
names solely from wall-clock nanoseconds, which are not a uniqueness guarantee.
An additional full-suite run encountered duplicate model registration during
fixture setup, consistent with shared state. Each case now atomically reserves
an owner-only directory using a process-local sequence/PID, skipping existing
paths within a bounded 128 attempts. Unexpected filesystem failures still fail.
No runtime behavior, database lock policy, worker or policy assertion was weakened.
The precise source of the earlier isolated database-locked error remains unproven;
this removes a concrete unsafe fixture naming assumption rather than masking it.

### Full RESEARCH report gate

All 503 tests (447 library, 56 integration), formatting, workspace all-target
check and Clippy pass with FLATC unset. Commands: `cargo fmt --all -- --check`,
`cargo check --offline --workspace --all-targets`,
`cargo test --offline --workspace --all-targets`, and
`cargo clippy --offline --workspace --all-targets -- -D warnings`.
Log: `/tmp/cogfabric-full-research-phase-report-tests.log`. Independent enumeration
validates every one of the 96 score bits; frozen tests verify coverage, unique
case/arm pairs, hashes, model/tool charges and all per-case/arm/summary phase sums.
The run completed in 813.46 seconds with 24 planning fallbacks, no expert/explorer
fallback, no task failure/exhaustion and 16 verified expert outcomes. Baseline
alone scored 11/16; extra expert success cost 69 versus 16 calls. No general,
causal, held-out or independent human-reviewed advantage is established.

An initial full-suite run hit duplicate registration during a parallel native
worker fixture. Timestamp-only naming was replaced with atomic owner-only state
reservation in a separate test commit; existing assertions remain intact. Final
complete checks pass. No production permissions, model weights or active RAG
candidates changed. Source/binary/provenance/limitations are retained in raw and
hashed summary reports. Broader lifecycle and independent evaluation remain open.

### Import-free Wasm feasibility gate

The isolated non-publishable experiment passed five tests, formatting, locked
all-target checking and Clippy with warnings denied. Wasmi is pinned to 2.0.0;
Cargo reports minimum Rust 1.86, tested using host 1.97.1. Features include std,
validation, stable API, deterministic arithmetic and portable dispatch; WASI,
host functions, SIMD and memory64 are absent. Strict compiler limits, 64 KiB input,
64 KiB memory/stack, no tables, recursion 32 and fuel 1000 are configured. Both
infinite export/start loops exhaust fuel. Invalid inputs/imports/signatures and
initial/growing memory/table cases fail. Probe log:
`/tmp/cogfabric-wasm-experts-experiment-tests.log`.

Commands: `cargo fmt --manifest-path experiments/wasm-experts/Cargo.toml -- --check`,
`cargo check --offline --locked --manifest-path experiments/wasm-experts/Cargo.toml --all-targets`,
`cargo test --manifest-path experiments/wasm-experts/Cargo.toml`, and
`cargo clippy --manifest-path experiments/wasm-experts/Cargo.toml --all-targets -- -D warnings`.
The initial disposable probe called feature-gated config methods that do not
exist when SIMD/memory64 are not compiled; actual source confirmed those features
are disabled by default and the calls were removed before the passing probe.

Production core/server still pass all 503 tests (447 library, 56 integration),
formatting, workspace all-target check and Clippy with FLATC unset. Log:
`/tmp/cogfabric-wasm-experiment-core-regression-tests.log`. Root commands remain
`cargo fmt --all -- --check`, `cargo check --offline --workspace --all-targets`,
`cargo test --offline --workspace --all-targets`, and
`cargo clippy --offline --workspace --all-targets -- -D warnings`.
No production dependency, permission, runtime actor, candidate or IPC changed.
This is not OS isolation or an independently audited sandbox: fuel does not bound
parsing/compilation, strict defaults are not complete declaration/local-count
admission, and interpreter/host heap/cancellation/lifecycle remain to evaluate.

### Wasm pretranslation shape admission gate

Nine isolated experiment tests passed with formatting, locked all-target checking
and Clippy. Commands: `cargo fmt --manifest-path experiments/wasm-experts/Cargo.toml -- --check`,
`cargo check --offline --locked --manifest-path experiments/wasm-experts/Cargo.toml --all-targets`,
`cargo test --offline --locked --manifest-path experiments/wasm-experts/Cargo.toml`,
`cargo clippy --offline --locked --manifest-path experiments/wasm-experts/Cargo.toml --all-targets -- -D warnings`.
Log: `/tmp/cogfabric-wasm-preflight-tests.log`. The direct parser is pinned to
0.228.0, matching Wasmi's parser family. Flat function signatures are read with
count checks before allocating vectors; recursive/GC groups are rejected early.
Tests check count/local/operator/control boundaries, a 48-byte u32::MAX local
amplification, finite memory declarations and wrong ABI before an infinite start.
A structurally admitted but invalid typed body is still rejected by Wasmi; this
preflight is not a substitute validator. Clippy's initial collapsible-if finding
was corrected before all gates passed.

Production retains 503 passing tests (447 library, 56 integration), mandatory
fmt/check/test/Clippy with FLATC unset; log `/tmp/cogfabric-wasm-preflight-core-tests.log`.
No production dependency, protocol, actor grant, registry entry or candidate changed.
This reduces concrete translation amplification but does not prove hard host heap,
wall-clock compilation deadlines, OS isolation or an independently audited sandbox.

### Experimental Wasm artifact/grant gate

Thirteen isolated tests and format/check/test/Clippy passed. Commands:
`cargo fmt --manifest-path experiments/wasm-experts/Cargo.toml -- --check`,
`cargo check --offline --locked --manifest-path experiments/wasm-experts/Cargo.toml --all-targets`,
`cargo test --offline --locked --manifest-path experiments/wasm-experts/Cargo.toml`,
`cargo clippy --offline --locked --manifest-path experiments/wasm-experts/Cargo.toml --all-targets -- -D warnings`.
Log: `/tmp/cogfabric-wasm-artifact-grants-tests.log`. Import verifies bounded bytes,
canonical ID/version and expected SHA256 plus full module validation. Tests deny
mismatched task/actor/input/version/content and grant replay, consume grants on
traps/fuel exhaustion, retain old compiled snapshots after source changes and prove
fresh mutable-global state. Raw execution is no longer public in non-test builds.

Production retains all 503 tests (447 library, 56 integration), mandatory formatting,
all-target check/test and Clippy with FLATC unset; log:
`/tmp/cogfabric-wasm-artifact-core-tests.log`. Root commands remain
`cargo fmt --all -- --check`, `cargo check --offline --workspace --all-targets`,
`cargo test --offline --workspace --all-targets`, and
`cargo clippy --offline --workspace --all-targets -- -D warnings`.
No production dependency, endpoint, actor grant, active artifact or protocol changed.
Grant constructors require an authenticated/approved trusted embedding; this is
not user authentication, durable auditing, cumulative task authority or registry
conflict/lifecycle enforcement. No generic sandbox or domain-correctness claim.

### Experimental Wasm grant lifetime gate

Sixteen isolated tests and format/check/test/Clippy pass. Commands:
`cargo fmt --manifest-path experiments/wasm-experts/Cargo.toml -- --check`,
`cargo check --offline --locked --manifest-path experiments/wasm-experts/Cargo.toml --all-targets`,
`cargo test --offline --locked --manifest-path experiments/wasm-experts/Cargo.toml`,
`cargo clippy --offline --locked --manifest-path experiments/wasm-experts/Cargo.toml --all-targets -- -D warnings`.
Log: `/tmp/cogfabric-wasm-grant-lifetime-tests.log`. Tests reject expired/overlong
grants, preserve one-shot trap/fuel consumption, revoke queued work on an actual
second thread through a barrier, and check cancellation/expiry result suppression
with deterministic private-state/time setup rather than timing-dependent sleeps.
Atomic admission and result commitment prevent revoke-only handles from restoring
or reusing authority. No hard wall-clock interpreter interruption is claimed;
execution fuel remains the bound, and parsing/compilation precedes grants.

Production retains 503 tests (447 library, 56 integration), formatting, all-target
check/test and Clippy with FLATC unset; log `/tmp/cogfabric-wasm-grant-lifetime-core-tests.log`.
Root commands remain `cargo fmt --all -- --check`,
`cargo check --offline --workspace --all-targets`,
`cargo test --offline --workspace --all-targets`, and
`cargo clippy --offline --workspace --all-targets -- -D warnings`.
No production dependency, endpoint, scope, registry or active artifact changed.
The embedding must authenticate/approve issuance and narrow expiry to original
task budgets; cumulative authority, audited lifecycle and persistence remain open.

### Experimental Wasm shared task authority gate

Twenty isolated tests, formatting, locked all-target checking/test and Clippy pass.
Commands: `cargo fmt --manifest-path experiments/wasm-experts/Cargo.toml -- --check`,
`cargo check --offline --locked --manifest-path experiments/wasm-experts/Cargo.toml --all-targets`,
`cargo test --offline --locked --manifest-path experiments/wasm-experts/Cargo.toml`,
`cargo clippy --offline --locked --manifest-path experiments/wasm-experts/Cargo.toml --all-targets -- -D warnings`.
Log: `/tmp/cogfabric-wasm-task-authority-tests.log`. Tests enforce a shared allowance
across distinct approved artifacts/inputs, no refund after trap/unused/revocation,
pinned version/content and denial of ambiguous artifact sets, expired authorities,
invalid task IDs and invalid limits. Group revocation denies existing/future calls.
Single-artifact grant issuers are crate-private; public callers use the authority.

Production still passes 503 tests (447 library, 56 integration), formatting,
workspace all-target check/test and Clippy with FLATC unset; log
`/tmp/cogfabric-wasm-task-authority-core-tests.log`. Root commands remain
`cargo fmt --all -- --check`, `cargo check --offline --workspace --all-targets`,
`cargo test --offline --workspace --all-targets`, and
`cargo clippy --offline --workspace --all-targets -- -D warnings`.
No production actor, dependency, model or registry changed. The embedding must
still authenticate/approve construction and enforce one authority per real task;
this does not yet prove durable/global task budgeting, audited lifecycle or Core
integration, and parsing/compilation remains outside invocation allocation.

### Experimental Wasm audit acknowledgement gate

Twenty-three isolated tests, formatting, locked all-target checking/test and
Clippy pass. Commands: `cargo fmt --manifest-path experiments/wasm-experts/Cargo.toml -- --check`,
`cargo check --offline --locked --manifest-path experiments/wasm-experts/Cargo.toml --all-targets`,
`cargo test --offline --locked --manifest-path experiments/wasm-experts/Cargo.toml`,
`cargo clippy --offline --locked --manifest-path experiments/wasm-experts/Cargo.toml --all-targets -- -D warnings`.
Log: `/tmp/cogfabric-wasm-audit-tests.log`. Injected allocation/dispatch/terminal
failures before and after simulated writes retain allocation, prevent successful
response and deny replay. Typed records preserve order/task/artifact/slot without
input/output/error bodies. Revocation during dispatch acknowledgement produces
no returned result; code rechecks cancellation/expiry before guest entry.
No test attests real disk durability or interpreter interruption.

Production retains 503 tests (447 library, 56 integration), mandatory format,
workspace all-target check/test and Clippy with FLATC unset; log
`/tmp/cogfabric-wasm-audit-core-tests.log`. Root commands remain
`cargo fmt --all -- --check`, `cargo check --offline --workspace --all-targets`,
`cargo test --offline --workspace --all-targets`, and
`cargo clippy --offline --workspace --all-targets -- -D warnings`.
No production dependency, permission, active expert or protocol changed. Trusted
sinks can block or misrepresent durability; Core persistence, denial audits,
reconciliation, authenticated task ownership and lifecycle remain open.

### Advisory graph crash-window recovery

`recover-advisory-result --human-approve` links already recorded advisory inference
without replay. Default/custom scheduler tests cover original charges and aging
wall time, repeated recovery denial, missing/tampered results, wrong roles and
chronology, missing committed order, invalid/expired clocks, live leases, and
transaction rollback if the recovery audit cannot be written. The managed CLI
integration now records events in real chronological order, simulates the missing
graph-result write, reconciles through the actual executable, and continues only
pending advice/final solving over HTTP before confirming worker reaping.

An initial broad continuation run lacked socket permissions; the appropriately
approved run passed. The first new budget-equality assertion included continuously
aging wall time; it now checks remaining time only decreases while all other
charges remain exactly equal. Full testing also observed a transient exclusive
lease contention in an existing quiescent worker-recovery assertion. Kernel errors
now retain their typed cause; positive quiescent tests wait at most two seconds
only for WouldBlock. Live-owner rejection remains immediate and explicitly checks
that typed cause; unexpected failures remain fatal. The original audit/result/
charge/idempotence assertions are preserved. No runtime lease bypass or wait was
introduced.

Final advisory-recovery verification: `cargo fmt --all -- --check`,
`cargo check --offline --workspace --all-targets`,
`cargo test --offline --workspace --all-targets` (512 passed), and
`cargo clippy --offline --workspace --all-targets -- -D warnings` pass.
Logs: `/tmp/cogfabric-advisory-recovery-approved-tests.log`,
`/tmp/cogfabric-advisory-recovery-approved-check.log`,
`/tmp/cogfabric-advisory-recovery-final-quality.log`. A Clippy-only assertion
correction to expect_err was followed by the targeted worker-recovery regressions.
The previously installed `e1f3ffd` binaries predate this runtime change; repeat
optimized installation validation before final release. No new live model or
GPU evaluation was performed for this recovery feature.

### Real operator-approved native embedding lifecycle

The new inspection-first native residency script passed a real user-approved
Nomic embedding load/unload cycle on 2026-10-14. Both Core operation tasks have
requested/server-confirmed audit pairs and completed status. The existing Qwen
instance ID and 4096 context were preserved. Load elapsed 670.961314 ms, provider
load 0.653 s, unload elapsed 20.579165 ms. Runtime source was `73df440`; exact source,
binary/script hashes, inventories and audits are frozen in
`evaluation/results/lmstudio-native-embedding-lifecycle-smoke.json` (SHA-256
`c69857287d9e95207ca6f2eeb7e6d86d75504aa8458815580a65a96742175f26`).
No native credential was required in this local configuration. No generation,
generative switching, exclusive ownership, GPU attribution or security evaluation
is inferred from this embedding-model operation.

`tests/native_residency_smoke.rs` tests the actual script/CLI against bounded
loopback fixtures: inspection performs no mutation; an already-loaded selected
model is refused; an approved cycle unloads only its new ID; unrelated inventory
drift stops before unload. Full mandatory formatting/check/test/clippy pass,
513 tests total. Logs: `/tmp/cogfabric-native-cycle-all-tests.log`,
`/tmp/cogfabric-native-cycle-check.log`, `/tmp/cogfabric-native-cycle-clippy.log`.
Live temporary evidence: `/tmp/cogfabric-native-residency.aVh51I`; committed JSON
preserves scoped evidence if that directory is removed.

### Ranked workflow affordability gate

`WorkflowAdvice` distinguishes NotAdmitted from Attempted, so Praxis can consider
another already-routed candidate after a durable budget refusal. The focused
regressions prove a four-step workflow refused under a four-call ceiling does
not hide a one-call workflow, and a legacy prompt-byte refusal can select shorter
advice. The selected expert/planner/solver path uses three calls and 832 reserved
output tokens; it does not waste a critic call when no revision cycle remains.
An admitted timeout never triggers a second workflow and preserves unknown usage;
provider errors produce failed outcomes, and refusal-audit failure makes zero
backend calls. These are deterministic integration tests, not a utility study.

All mandatory checks pass: formatting, offline workspace/all-target check,
518 workspace tests, and Clippy with warnings denied. Logs:
`/tmp/cogfabric-affordable-expert-all-tests.log`,
`/tmp/cogfabric-affordable-expert-final-check.log`,
`/tmp/cogfabric-affordable-expert-clippy.log`. The prior live native model cycle
and optimized installation retain their exact earlier source scopes. No new live
reasoning result, residency scheduler or independently calibrated utility claim is
established by this change.

### Expert setup follows durable admission

Legacy/structured workflow preparation now returns immutable internal prompt/DAG
values only after durable whole-workflow admission. Backend construction, managed
worker handles, model snapshots and phase allocation follow that decision. Tests
cover an unaffordable registered managed backend without a server/workspace and an
all-refused set with zero advice phases, only two main calls and 640 reserved
output tokens. Serialized comparison diagnostics show no refused bound model and
only the actually admitted phase. Event order is admission, phase, then dispatch.

The existing bound-advice audit-fault regression initially expected a model
snapshot even when the admission write failed. It now verifies the stronger stage
invariant: selected route present; no snapshot or phase on admission-write failure;
a snapshot retained on deeper policy/dispatch/step failure. Failed status, zero
model calls and no availability fallback remain required in all cases.

All mandatory checks pass: formatting, offline workspace/all-target check,
520 workspace tests and Clippy with warnings denied. Logs:
`/tmp/cogfabric-expert-preflight-approved-tests.log`,
`/tmp/cogfabric-expert-preflight-approved-check.log`,
`/tmp/cogfabric-expert-preflight-approved-clippy.log`. Prompts, resource ceilings
and timeout fallback remain unchanged. Older report phase semantics stay tied to
their original source revisions. No new live-model or GPU result is claimed;
final optimized installation still needs to match the final runtime source.

### Active-aware inference routing and typed load observations

Equal-rank routing now samples queued requests plus the module worker's currently
processed request. An active empty queue no longer ties an idle peer. Tests prove
operator ranks remain authoritative, pins do not migrate, idle tie order returns
after completion, and processing clears on caller cancellation/broker shutdown.
Shutdown removes inventory, so the cleanup regression retains the physical module
handle to verify its guard clears rather than indexing a removed registry entry.
No runtime cancellation/registry behavior was relaxed.

Optional FlatBuffers queued_requests and processing_request observations round-trip
including zero/false. Absent legacy fields remain unknown; out-of-range/partial
pairs fail semantic encoding and forged-frame decoding. The real authenticated
socket inventory test additionally checks known idle observations.

The exact native compiler was rebuilt using scripts/build-flatc.sh at
`/tmp/cogfabric-active-routing-flatc-20261014/build/flatc`, verifying upstream
`7e163021e59cca4f8e1e35a7c828b5c6b7915953` and version 25.12.19. Reviewed bindings
were regenerated with scripts/update-protocol-bindings.sh; manifest SHA-256 is
`444e320dca429f38b408e435dd9bf58439809113c43553edee061d4387a8029f`.
Both explicit native regeneration/byte-comparison checking and compiler-free
bundled checking passed. Formatting, 522 workspace tests and Clippy passed.
The strengthened socket assertions also passed separately. Logs:
`/tmp/cogfabric-active-routing-native-check.log`,
`/tmp/cogfabric-active-routing-bundled-check.log`,
`/tmp/cogfabric-active-routing-all-tests.log`,
`/tmp/cogfabric-active-routing-final-clippy.log`,
`/tmp/cogfabric-active-routing-socket-tests.log`.
These are per-broker samples, not provider/GPU load or reserved capacity. Managed
task brokers may be separate from the service's registered broker inventory.
No new live model switching, latency benchmark or ownership claim is made.

### Failed worker exclusion and lock-safe health observation

A closed initialized queue now overrides an optimistic backend availability label.
A deliberately panicking trusted callback advertises Connected but runs only once;
its old pin then fails before queueing, same-version activation is denied and a
new pin selects the already-approved healthy alternative. The healthy backend
receives no retry of the failed/pinned request. Processing state also clears.
This tests Tokio worker failure containment, not OS isolation or provider stopping.

Routing and activation observation callbacks run outside registry locks. The
reentrant metadata observer now covers inventory, snapshot and activation. A
second regression retires the inactive version during its availability callback;
activation revalidates retained identity and refuses resurrection. Immutable
history still denies redefining the retired version. Role conflict, capacity and
shutdown checks remain under the final activation write lock.

All mandatory checks pass: formatting, offline workspace/all-target check,
524 workspace tests and Clippy with denied warnings. Logs:
`/tmp/cogfabric-worker-health-all-tests.log`,
`/tmp/cogfabric-worker-health-final-check.log`,
`/tmp/cogfabric-worker-health-clippy.log`. No new provider mutation, automatic
reconnect, permission grant, budget refund or live inference claim is introduced.

### Arithmetic/SQL closed-worker lifecycle parity

Tool brokers now combine local queue closure with backend health for inventory,
activation, future pinning and existing handle dispatch. Health observations run
outside registry locks; activation revalidates retained immutable identity and
current capability/conflict/capacity/shutdown constraints. Deliberately panicking
arithmetic and SQL callbacks run once despite advertising Connected, old handles
fail without replay, and future handles choose an approved healthy implementation.
Both capability types reject resurrection after retirement during observation;
immutable history still refuses redefinition. The existing metadata-reentry test
now covers inventory, pinning and activation for both types.

All mandatory checks pass: formatting, offline workspace/all-target check,
526 workspace tests and Clippy with warnings denied. Logs:
`/tmp/cogfabric-tool-health-all-tests.log`, `/tmp/cogfabric-tool-health-check.log`,
`/tmp/cogfabric-tool-health-clippy.log`. No new grants, tool APIs, schema changes,
provider mutation, automatic retry or native sandbox guarantee is introduced.

### Runtime WAL boundary follow-up — 2026-10-24

The earlier `wal_hard_limit=false` observation is superseded for named-VFS runtime
file connections by `src/storage/wal_vfs.rs`. Unwrapped/in-memory connections still
report false. The adapter caps future WAL writes, preserves oversized legacy WAL
for checkpoint recovery, and does not impose a workspace-wide disk quota.
