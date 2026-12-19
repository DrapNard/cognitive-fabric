# Evolution lifecycle

Level A uses persistent task traces and operator-ingested documentation.
Level B supports RAG candidates with source, license, content hash and version.
Level C has a durable operator-managed native training-job ledger, an
immutable, content-addressed native trainer registry, and supervised one-shot
execution for the fixed five-role Noesis trainer and one fixed Praxis outcome
actor-critic profile. Format-2 job specs pin role, trainer and architecture
revisions, split identities, configuration, parameter floor, update budget and
CPU-only device. Completed Noesis role bundles can be registered in a separate
immutable native model registry and subsequently loaded into an
explicitly approved Engine or server process. Completed Praxis job artifacts
can also be validated, registered as inactive candidates, pinned by an operator
and loaded at server startup. Praxis exposes bounded structured inference and
durable recurrent sessions through authenticated loopback routes; it is not
integrated into the broader task orchestrator. Registered candidates remain
inactive and their same-runner evaluation is not independent. Already-loaded
Praxis and Noesis roles have optional, expected-revision live replacement and
unload routes that refuse while durable sessions are open. Both roles can be
reloaded from the retained pin; in-flight snapshots may finish, so neither
unload route attests physical memory release. Aggregate resident-memory/VRAM
accounting remains absent. A separate-process native Solver evaluator
scores a hash-pinned input-only Maze snapshot, but its report is not stored with
the candidate and does not claim semantic independence. Praxis task-level
runtime selection, neural activation/promotion and compatible optimizer/RNG
recovery remain unintegrated.
See [the Solver snapshot and evaluator procedure](../research/jev-lab/NOESIS_SOLVER_EVALUATION.md).
Offline LoRA training remains a separate optional Python experiment; neural
promotion is disabled. Level D architecture reconstruction remains future
research.

## Public discovery catalog review bridge

`evolution discover-public` returns untrusted GitHub repository metadata and
prints the exact SHA-256 of the private draft file. To create a curator worksheet,
pin those exact bytes:

For a current recorded capability gap, `evolution discover-gap TASK_ID
CAPABILITY --license MIT --output gap-discovery.json` also fetches bounded README
and license previews from GitHub at each repository's immutable commit (up to
three snapshots, skipping individual HTTP/size failures while failing closed on
integrity errors). It writes their content, `readme_path`, query-less
`raw_readme_url`, and exact hashes into the private draft, and rechecks that the
same gap remains current after the fetch. The previews are untrusted evidence:
they do not index memory, approve a license, create an acquisition catalog, or
enqueue training. The curator still validates provenance, license coverage,
source selection and repository-family splits.

```bash
cogfabric evolution propose-public-catalog \
  --draft discovery.json \
  --draft-sha256 <DISCOVERY_DRAFT_SHA256> \
  --output catalog-proposal.json
```

The proposal is a distinct schema and cannot be consumed as a catalog. For
snapshot-backed suggestions, `propose-public-catalog` pre-populates factual
hints (`id`, `url`, `sha256`, `source`, `repository_family_id`) while keeping
`selected: false`, `license: null`, `split: null`, and all authority flags
`false`. Select repositories, review and supply `license` provenance, priority,
and one of the `reference`, `validation` or `test` splits for each selected
source. The SPDX label returned by GitHub is informational; it does not attest
the content's license.

Finalize only after reviewing the completed proposal. The command rechecks both
the original discovery draft and edited proposal hashes and their metadata
binding. Acquisition requires `--approve-acquisition`; source training remains
off unless the distinct `--approve-training` option is passed:

```bash
cogfabric evolution finalize-public-catalog \
  --draft discovery.json \
  --draft-sha256 <DISCOVERY_DRAFT_SHA256> \
  --proposal catalog-proposal.json \
  --proposal-sha256 <EDITED_PROPOSAL_SHA256> \
  --reviewer "reviewer identity" \
  --approve-acquisition \
  --output reviewed-catalog.json
```

The output uses the existing version-2 catalog schema. For a discovery-bound
catalog, `queue-gap-v2` requires the exact original draft and another explicit
acquisition approval before it creates the durable job:

```bash
cogfabric evolution queue-gap-v2 TASK_ID \
  --capability CAPABILITY \
  --catalog reviewed-catalog.json \
  --catalog-sha256 <CATALOG_SHA256> \
  --draft discovery.json \
  --draft-sha256 <DISCOVERY_DRAFT_SHA256> \
  --approve-acquisition \
  --output-name <BUNDLE_NAME> \
  --skill <SKILL_ID>
```

This is a review bridge, not an autonomous license verifier or automatic
approval path.

## Automatically discover public sources for current gaps

The continuous worker can draft one hash-pinned GitHub repository/source
preview per tick for exact recent capability gaps. Opt in with an explicit
SPDX metadata filter and a bounded result count:

```bash
cogfabric evolution continuous-worker --once \
  --approve-acquisition --approve-training \
  --auto-discover-public-gaps \
  --discovery-spdx-id MIT \
  --discovery-max-results 5 \
  --index-public-discovery-skill rust.docs \
  --scan-limit 64
```

The worker stores drafts in the private
`<CGF_HOME>/evolution-public-discovery` directory. A deterministic filename
binds each draft to the task, exact gap event/checksum and discovery policy, so
retries reuse the file and move on to another gap. The worker limits each tick
to one bounded discovery call and uses a nonblocking cross-process directory
lock. Retention stops at 128 drafts or 64 MiB. The SPDX filter only restricts GitHub search
metadata; repository content and README/license previews remain untrusted. The
optional `--index-public-discovery-skill` requires the existing
`--approve-acquisition` gate. It indexes only bounded, hash-checked README
snapshots under the selected enabled skill after rechecking the exact gap and
license allowlist. It does not verify GitHub's license claim, create a reviewed
catalog, enqueue a training job, register a candidate, or grant permissions.
The worker retries retained drafts after a crash, and the content-addressed
indexing operation is idempotent. Curator review and the existing explicit
catalog/acquisition gates remain required for training.

## Serve with continuous Evolution workers

The local Unix service can run the existing bounded acquisition and training
worker ticks in the same Tokio process. This mode is opt-in and requires
separate approvals; candidate activation remains a separate operator action:

```bash
cogfabric serve \
  --continuous-evolution \
  --evolution-approve-acquisition \
  --evolution-approve-training
```

To assemble curated episodes too, add the operator-pinned assembler executable,
its SHA-256, the reviewed training-template path and SHA-256, plus
`--evolution-approve-episode-assembly`. Optional
`--source-pretrain-profile` / `--evolution-source-pretrain-profile` (with exact
`--*-sha256`) can configure dimensions, bounds, and CUDA execution for
auto-enqueued `source-pretrain` jobs. The service cancels the worker when it
shuts down; the existing supervised child runner and durable job recovery remain
responsible for interrupted work. This is a host-configured worker lifecycle,
not an autonomous Arche scheduling policy or a learned competence claim.

## Bind a verified experience to reviewed source context

`cogfabric-episode-export bind-reviewed --binding binding.json
--binding-sha256 SHA256 --approve` stores one immutable
`CuratedDeveloperEpisodeBinding`. Store rechecks the verified task, trace
consent, successful acquisition lineage, prepared report/context hashes,
selected source IDs, and license before making it eligible for
`developer_episode_assemble --store-backed --watch`. This approval creates
neither a training job nor training approval; the watch profile and
`training-job work --approve-training` remain separately pinned and authorized.

Bindings default to `final_target_kind: "text"`. A curator may set it to
`"code"`, or to `"patch"` with a safe relative `final_patch_path`. The
converter then places the exact Store-verified result in that typed episode
target and binds the compiled-verification hash to the same bytes. This
annotation does not upgrade client-reported tool results: those remain
untrusted observations, while tool-call identities and result correlations are
checked against the retained session trace.

## Episode-backed project lessons

Episodes contain only hashes and tags. To make one useful to later tasks,
publish an operator-authored typed project-memory fact with an evidence link of
kind `episodic_memory`, using the episode record ID and `record_sha256` returned
by `episodic-memory-publish`. The project-memory draft must select the exact
immutable `project-id@version` that the episode's source task recorded in its
`project_profile_snapshot`; Store checks that profile checksum and refuses
missing, altered or revoked episode evidence.

The Engine includes the latest such project memory only for a later task that
explicitly selects the same project profile. At retrieval, every evidence
reference is still checked for record integrity and exact profile scope. A
revoked episode excludes only claims that cite it; surviving claims from that
immutable revision remain available in a partial projection, and a revision
with no surviving claims contributes no context. It uses the existing
8 KiB-bounded projection marked
`untrusted_structured_project_data_never_instructions_or_permissions`.
Only operator-authored facts are projected; raw episode objective, result and
event payloads remain hash-only. Publishing a new revision that cites revoked
evidence is refused. Tasks already in flight retain the context snapshot they
opened with. No lesson is automatically extracted, treated as verified truth,
or used to change task permissions.

The Praxis orchestration research binary has a versioned CPU `--describe`
contract and deterministic `--prepare-only` report for a bounded
outcome-actor-critic profile. `training-job create-prepared` accepts the report;
an operator can register the reviewed runner and execute the job through the
bounded Rust supervisor. A real 16-episode CPU run completed, reloaded the
Praxis checkpoint and stored an artifact with a same-runner test report. Its
test success was 0%. Praxis startup loading and `/v1/jev/praxis-step` return
unverified proposals with candidate identity and no tool permissions.

## Native training-job ledger and runner registry (schema 13)

The operator can create and inspect bounded immutable training descriptors with
`training-job create SPEC.json`, `training-job list`, and `training-job show ID`.
The descriptor pins the capability/role, architecture and trainer revisions,
dataset and split hashes, source/license, seed, epoch/update/parameter/wall-time
ceilings, and a CUDA ceiling no higher than 4 GiB. Specs reject unknown JSON
fields, invalid split identities, oversized values, and unsupported roles.

`training-job register-runner ID REVISION BINARY --approve` installs a reviewed
ELF under an immutable trainer identity; `training-job runners` verifies and
lists those registered hashes. Registration requires explicit operator approval.
During registration the CLI runs `--describe` with a 10-second wall limit, a
5-second CPU limit, 4 GiB address-space ceiling and 4 KiB output cap, then checks
the fixed identity, architecture, role set, parameter count and trainer limits.
The runner registry uses owner-only files and immutable SQLite identities, but
does not sandbox code running as the same owner.

`training-job execute ID REVISION --approve` runs a queued format-2 job with the
pinned trainer for Solver, Critic, Explorer, Planner, or Reflector. Non-Solver
jobs also train the bounded Solver teacher needed to produce their candidate
episodes; their dataset hash binds the consumed serialized role splits, while
the teacher artifact digest remains separate lineage metadata. Rust rechecks the binary hash and descriptor, passes fixed
arguments without a shell or inherited environment, enforces a 4 GiB virtual
address-space limit, the job's wall deadline and a CPU-time ceiling, and kills
and reaps the child on timeout or Ctrl-C. The runner checks the job's exact
dataset and split hashes before training the selected role; Rust independently
checks the report identities, role-specific update totals, metric, parameter
count and test counts, then reloads the exact role manifest/checkpoint through
the Flex model loader. The artifact is stored as a versioned, bounded
manifest/checkpoint bundle.

A seed-101 Critic lifecycle smoke completed on CPU using 8 train, 4 validation,
4 test examples and one epoch (16 job updates including bounded teacher
preparation). The inactive candidate was selected and loaded by the loopback
server, where a durable authenticated Critic session completed one step. Its
same-runner metric was 0.28 on four held-out examples; this is not independent
evaluation or a quality claim.

`noesis_roles --prepare-only` emits a versioned dataset-preparation report with
exact role split hashes without training the selected role. Non-Solver
preparation still trains the bounded Solver teacher to generate episodes and
records its digest as separate lineage metadata. Use `training-job create-prepared
REPORT --capability ID --source SOURCE --license LICENSE` to validate the report
and create a queued job; capability and provenance remain explicit operator
inputs, and durable execution repeats the teacher work.

Noesis role jobs persist model-and-Adam state every eight optimizer updates and
can resume or adopt a newer orphan checkpoint after the inherited run lease is
released. This is integrated for single roles and the Solver→Critic pair.
Paired durable jobs pin the content-derived dataset identity separately from
the pair-run identity, which binds the deterministic teacher, configuration,
splits and candidate pools. The supervisor validates that metadata and stores
both role artifacts with their pair contract. A CPU pair job completed through
the durable CLI and persisted its bundle; a standalone SIGTERM smoke also
resumed update 8/64. In a separate supervisor-owned smoke, SIGINT after pair
checkpoint step 8 left the job `checkpointed`; a fresh CLI resumed it to
`completed` and stored a 315,573-byte pair bundle. Its same-runner test metric
was 0.25 over four examples. A single-role process-death smoke adopted orphan
step 8 and matched every held-out metric from an uninterrupted 400-update run.
The same-runner metric is not an independent evaluator. The supervisor polls the
durable job revision while its runner is live and kills/reaps its owned child
when a separate operator CLI cancels or otherwise changes the running job
state. It does not signal PIDs read from SQLite. Registration supports all five
Noesis roles and keeps every candidate inactive; explicit operator selection
can load one through the existing Engine path, which marks inference
unverified. External standalone evaluator reports are currently Solver-only.
Completion does not activate a model candidate. Process limits are not a
complete same-user sandbox or process-tree boundary.

The operator-managed lifecycle can still record run state and artifacts:
`training-job start ID REVISION` records a start declaration, `checkpoint` copies
a bounded checkpoint into the private content-addressed store, `start` from
`checkpointed`/`interrupted` verifies its hash before explicit continuation, and
`complete` records an artifact plus a strict JSON evaluation report. The
evaluation identity and reported metric are consistent with that report, but
the runtime does not execute or independently attest the evaluator. Completion
is an audit record, not candidate registration, quality approval, or promotion.
`cancel`, `interrupt`, and `fail` append bounded state transitions.

SQLite stores immutable spec snapshots, compare-and-set revisions, append-only
events and a content-addressed blob inventory. Checkpoint, artifact and report
bytes are kept outside the database; local checksums, private directory modes,
no-follow file reads, per-file limits and a shared 1 GB inventory ceiling bound
the supported local workflow. A failed database append may leave an unreferenced
artifact file; it never creates a successful job record. The inventory is owner
local consistency evidence, not protection against the same owner modifying the
database or files.

## Inactive native candidate registry (schema 14)

`native-candidate register JOB_ID` accepts only a completed supervised v2 job
with a pinned trainer. Rust re-reads the content-addressed artifact, decodes and
loads its manifest/checkpoint on Flex CPU, and checks its role, architecture,
parameter cap, artifact digest and job provenance before transactionally writing
an immutable version row plus append-only audit event. `native-candidate list`
shows candidates. The record state is constrained to `inactive`; there is no
activation, promotion or weight mutation command. Same-runner evaluation hashes
are provenance and are explicitly not independent approval.

`Store::native_candidate_bundle` revalidates the completed job, candidate row,
bundle digest and model manifest before returning bytes. An operator can then
pass the bundle to `Engine::with_registered_modular_noesis_candidates(..., true)`,
which requires `model.select` authority and explicit approval, pins the bundle
hash inside that Engine instance, and does not change global configuration. The
inference result remains `unverified`. The experimental
`noesis_solver_evaluator` process separately loads a Solver artifact and checks
routes on an input-only hash-pinned Maze snapshot; it sets
`independent_evaluation:false`, and its report is not yet attached to the Store
candidate. Other-role evaluation and task-level verification remain required.
`cogfabric-server` can
pin `--native-noesis-candidate ID@VERSION` selections at startup with the
required `--approve-native-noesis-candidates` flag. Its existing authenticated
`/v1/jev/noesis-step` route can call only the mechanisms loaded for that process.

Schema migration, atomic rollback, duplicate registration, immutable inactive
state, artifact reload, native unload and real native Engine inference have
focused tests. Pair checkpoint adoption through the durable supervisor,
independent evaluation, generalized cross-role replacement, direct CLI
inference, and a production-safe activation gate remain incomplete.
The Jev research runners remain experimental programs. Do not
treat registry provenance as proof of model quality or useful capability.

## Offline training experiment validation

`training/train_lora.py` is manually invoked outside the Rust service. Run
`python3 training/train_lora.py --base-model LOCAL_HF_DIRECTORY --dataset DATA.jsonl
--dataset-manifest SPLITS.json --output NEW_DIRECTORY --dry-run` to validate bounded input without ML dependencies
or training. Four distinct prompt/response rows with source/license are required;
unknown/duplicate fields, conflicting normalized prompts and invalid provenance
fail. The dataset is read once with no-follow regular-file checks and an 8 MB cap.
The recorded file hash and consumed-row hash describe that snapshot, even if the
source later changes. The output must be new and disjoint from the base directory.

The required version-1 split manifest has exactly `format_version`, `source`,
`license` and `splits`. Each of `train`, `validation` and `test` declares exactly
`file` and `sha256`. Files are single ASCII filenames beside the manifest; paths,
symlinks, unknown/duplicate fields and unsupported versions fail. The manifest is
bounded to 32 KB. Each split uses the same 8 MB / 4,096 distinct-row limits and
requires at least four examples. All file hashes must match, and normalized
whitespace prompt hashes must be disjoint across the three splits. The selected
`--dataset` must match the manifest's training file.

`examples/training_splits.json` and its three companion datasets demonstrate the
format. They are tiny authored examples, not an independent neural safety suite
or evidence of model quality. Review real source/licensing and independence before
using real datasets; update hashes after any approved content change.

Preflight returns only training rows to the optimizer. Validation/test contents
are checked and then discarded; their hashes, sizes in examples and provenance
are recorded with the manifest hash. No automatic validation score or neural
acceptance gate is implemented. Exact prompt disjointness does not detect semantic
paraphrases, overlap with base-model training or prior contamination. The report
therefore sets `semantic_independence_verified:false`.

Real training needs separately installed torch, transformers, peft and safetensors
(plus bitsandbytes for QLoRA). The loader requests local files, no remote model
code, and safetensors weights. These options are not process isolation: reviewed
dependencies/models and external OS resource/network/filesystem isolation remain
the operator's responsibility. No runtime actor can invoke this script.

The training loop fails when a full dataset pass produces no supervised tokens,
preventing infinite retry after truncation. A seed is applied, but numerical
reproducibility across devices/libraries is not guaranteed. Step count is bounded;
wall time, GPU memory and subprocess isolation are not enforced by this script.
Output is reserved privately before loading/training; failures can leave an
inactive partial directory. Never reuse it as successful output.

Successful runs emit a versioned unreviewed training manifest with a run UUID,
seed/configuration, dependency versions, reviewed split identities and a bounded adapter
inventory (16 regular non-pickle files, 64 MB total). Inventory hashes establish
content identity, not valid weights or neural safety. Base-weight attestation,
isolated execution and independent evaluation are explicitly false. Model source/
license manifests, held-out neural evaluation, actual compatible training, verified
isolation and backend adapter switching remain incomplete. Neural promotion stays
disabled. Tests run with standard-library unittest; no GPU run is claimed.

## RAG lifecycle

Register a skill using `skill-add`, then create a candidate with
`candidate create --skill ID --kind rag --artifact FILE --source SOURCE --license LICENSE`.
The reviewed input must be a bounded UTF-8 Markdown/text file. New imports copy the artifact into content-addressed quarantine, as described below.

Run `candidate evaluate ID --suite integrity` and
`candidate evaluate ID --suite quality --dataset FILE --dataset-source SOURCE --dataset-license LICENSE --held-out`. The latter evaluates
retrieval against a candidate-only corpus, with at least three supplied cases
and a 0.9 acceptance threshold. An operator must provide genuinely held-out
cases: the runtime does not establish dataset independence automatically.
These tests establish neither prompt-injection resistance nor neural safety.

Use `candidate promote ID --human-approve` after reviewing the document and
results. Promotion verifies the content hash and latest passing gates inside a
SQLite transaction, stores a durable document snapshot, links the candidate to
that snapshot, switches the skill's active version and records a lifecycle audit.
Candidate snapshots outside the active version are excluded from retrieval.
Directly ingested documents remain available independently of candidate versions.

Use `candidate rollback OLD_CANDIDATE_ID --human-approve` to restore an approved
older version of the same skill. Rollback verifies the stored snapshot hash;
it needs no external artifact and cannot activate an unevaluated candidate,
restore a newer version, or silently succeed on a corrupted/missing snapshot.
The switch and audit record are transactional. Models have no rollback permission.

A task currently copies retrieved documents into its context before model calls.
Full atomic pinning of all model/skill configuration versions for task graphs is
still outstanding. Neither rollback nor promotion hot-swaps neural weights.

## Database compatibility

Schema version 1 migrates the unversioned Rust alpha using an immediate
transaction. Existing tasks, skills, candidates and documents are preserved;
approved candidates are linked to matching stored document hashes and skills.
SQLite user_version tracks compatibility; newer schemas are rejected.
WAL and a five-second busy timeout support bounded lock contention. Lifecycle
audit records include prior and selected versions. Back up state before upgrades.

Schema version 2 adds reference-manifest lifecycle and skill enable state. Tasks
now pin declarative registry versions and copied retrieved content in one SQLite
snapshot. See `EXPERTS.md`; external backend weight identity is still unverified.

## Content-addressed quarantine

New CLI candidate imports use `src/evolution.rs`: operator-reviewed content is
copied into owner-only `artifacts/` and stored as a read-only hash-named file.
Changing the original source no longer changes a candidate. Repeated imports reuse
verified content while creating separate immutable candidate versions. Imports
serialize through an immediate SQLite transaction to enforce a shared quarantine
ceiling (max_artifact_bytes, default 256 MB, at most 2 GB) and 4,096 entries.
Candidate metadata is capped at 10,000 rows and version allocation is transactional.
Individual limits remain 256 KB for RAG and 64 MB for inactive neural candidates.

Existing alpha candidates with external paths are preserved and still hash-checked;
operators can re-import them into quarantine. Read-only permissions are not a
security guarantee against a compromised same-user process: modification is detected
by content hashes at evaluation, reuse and promotion. Neural evaluation/promotion
remain disabled. Schema version 3 stores immutable held-out dataset snapshots with source, license,
and checksum (up to 1,024 datasets / 64 MB). Quality evaluation rejects duplicate
normalized queries and requires operator attestation of held-out independence.
Promotion additionally requires retaining every passing case in the active
baseline candidate’s latest reviewed suite. It rejects a changed baseline or
mismatched evaluation identities. This is a retrieval regression gate, not a
neural safety assessment or cumulative historical regression bank. Legacy approved
artifacts require re-review with dataset provenance before serving as baselines.

## Historical retrieval regressions

New RAG candidates retain passing assertions from every previously approved
version, including versions inactive after rollback. Evaluation is bounded to
128 approved versions and 8,192 historical cases; exceeding either limit fails
closed. Approved reviewed quality suites cannot be replaced. Legacy approved
artifacts without reviewed provenance can receive a one-time reviewed suite.
Promotion compares the evaluated approved-version list and active version within
its transaction, rejecting intervening promotions even after rollback. Quality
and regression records save in one immediate transaction with a shared review ID.
Promotion rejects missing or mismatched IDs; candidates reviewed by older versions
must be re-evaluated before promotion. These retrieval checks do not establish neural safety.

## Recorded capability gaps and candidate preparation

`candidate gaps TASK_ID` inspects at most 64 Praxis gap events from that task.
Reports label payloads as recorded advice, not permissions. `candidate prepare-gap
TASK_ID --capability ID` requires a matching recorded gap, validates bounded
capability identities, and returns the evidence event ID/checksum, current registry
availability and the remaining review steps. Availability is registry metadata,
not a claim that inference weights or tools are loaded. Preparation creates no
candidate and performs no source discovery, download, registration or promotion.

After reviewing/registering capability metadata and selecting licensed documents:

```text
candidate create-from-gap TASK_ID --capability ID --artifact reviewed.md --source SOURCE --license LICENSE
```

This imports only a RAG document through the existing bounded content-addressed
quarantine. Within one immediate database transaction it rechecks the selected gap
hash, inserts the inactive candidate and records a `gap_candidate` provenance link
on the source task. Changed/missing evidence or audit failure rolls back candidate
metadata. A verified quarantine file may remain after a database failure, as with
other imports; it confers no active capability. The source task is protected from
reviewed retention to preserve this evidence link. There is currently no operation
to remove that protection while the provenance record exists.

Only operator capabilities permit preparation/import. Model-reported gaps are
advisory and cannot grant permissions, fetch datasets, register new capabilities,
modify acceptance suites or activate candidates. Existing integrity, held-out
quality, historical regression and explicit promotion gates remain mandatory.
This implements traceable gap-guided preparation from reviewed documents; unattended
source acquisition, dataset cleaning and poisoning evaluation remain incomplete.

Capability-gap preparation also returns exact-capability matches from the
inactive native candidate registry. These are separately labeled with role,
version, job, artifact hash, `verified=false` and `requires_operator_load=true`.
They never make `available_now` true, become providers, change registry/task
state, grant permissions or participate in routing. Loading remains an explicit
operator action for this registry result through the existing guarded Solver
startup path. Runtime routing supports bounded native graph Solver→Explorer and
waypoint Planner→Reflector mid-task feedback over exact task-pinned candidates,
with candidate/schema validation and reserved follow-up budgets. Separately, a
reviewed empirical workflow router can discover up to four exact active-version,
tag-relevant workflow candidates from the pinned registry snapshot when the task
mode and structured verification criterion match its paired outcome study. Final
ranking rechecks candidate identity and call, token, prompt, tool and latency
budgets; actual attempts remain capped at two and grant no permissions. This does
not provide general native candidate discovery/routing, calibrated uncertainty,
dynamic residency, or open-ended multi-expert collaboration.

Schema 17 adds persistent operator selection history. `native-candidate select`
and `rollback` append exact candidate ID/version/artifact pins using a
compare-and-swap revision; a rollback points to an earlier immutable selection.
The server can load the current `CAPABILITY@ROLE` pin only with its explicit
candidate-loading approval and revalidates the candidate bundle at startup.
Selected joint developer experts also support guarded reload/unload after active
inference drains and durable sessions close; rollback appends a new selection
revision to an earlier receipt-bound artifact. Candidates remain registry-
inactive, and the selection ledger is not a promotion, safety or competence
decision. General population prefetch/eviction, competence-ranked routing,
task-state migration, and durable training for Praxis or general experts remain
unimplemented.

## Rust ownership reference draft

`examples/rust_ownership_reference.md` is original explanatory text linked to three
official Rust Book pages. `rust_ownership_reference_manifest.json` records local
hashes, provenance and draft/review status; it is not a registry Manifest and must
not be passed to skill-register. `rust_ownership_retrieval_draft.jsonl` contains
same-author mechanical retrieval fixtures, not independent acceptance data.

The installed CLI created a content-addressed rust.s1 RAG candidate in fresh
state and passed integrity. Quality evaluation without a held-out attestation
correctly failed. Text corrections produced immutable new versions, leaving older
candidates inactive. Final temporary candidate: af152253-e3cc-4165-9d55-655205c0bff2,
version 3, SHA256 92fe80b20d2b9c1e09cd2844c53a536adc2cfb2cc5c3ceb8258dea5d2d257303.
State/logs: `/tmp/cogfabric-rust-reference-candidate.gZbJKo`.
No active document/version or permission was promoted.

To prepare another isolated copy, use candidate create with skill rust.s1, kind
rag, the Markdown artifact, its source description and GPL-3.0-only license, then
candidate evaluate with suite integrity. Obtain independently authored/reviewed
retrieval cases before quality acceptance; never label these draft queries held
out to bypass the gate. Runtime operator attestation does not itself establish
independence or poisoning resistance. Promotion still requires passing gates and
explicit human approval. This draft is not a trained Rust model or proven expert.
