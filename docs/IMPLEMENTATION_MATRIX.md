# Implementation matrix — 1.1.0-alpha.1

## GitHub discovery, durable CUDA, and F16 pipeline updates — Partial / Experimental, 2026-12-18

| Requirement | Status | Evidence | Remaining work |
| --- | --- | --- | --- |
| Multi-repo GitHub gap discovery and factual proposal pre-population | Partial | `src/evolution/web_discovery.rs` snapshots up to 3 immutable-commit repositories, records `readme_path` and query-less `raw.githubusercontent.com` URLs compatible with `acquisition.rs`, skips per-repo HTTP/size failures (`skipped_snapshot_count`) while failing closed on integrity errors, and pre-populates factual hints (`id`, `url`, `sha256`, `source`, `repository_family_id`) in `create_catalog_proposal` | Curators still review licenses/content and explicitly set `selected`, `license`, `split`, and catalog approvals; GitHub SPDX metadata remains untrusted |
| Optional dataset/source inference in binding proposals and typed patch preservation | Implemented experimentally | `src/store/developer_episode_bindings.rs` derives deterministic `dataset_id` and infers sorted license-matching `reference` sources when omitted; `research/jev-lab/src/developer_episode_conversion.rs` accepts/cross-checks `PreparedSource.repository_family_id`; `developer_episode_assemble.rs` preserves `final_target_kind` and `final_patch_path` | Curator review, `bind-reviewed --approve`, repository/commit provenance, and cognitive labels remain required |
| Durable CUDA support (8 GiB), `SourceContinuation` profiles, and `PretrainingJobPin` warm-start | Partial | `src/process_limits.rs` adds `apply_cpu_and_no_core` (omitting `RLIMIT_AS` for CUDA UVA) with a minimal CUDA env allowlist in `src/main.rs`; `src/store/training_jobs.rs` raises `MAX_CUDA_VRAM_BYTES` to 8 GiB, adds `JointDeveloperExecutionSettings` to `SourceContinuation`, and adds `PretrainingJobPin` (`--init-pretraining-artifact`) for `JointDeveloperEpisodes`; `src/evolution/catalog.rs` adds `SourcePretrainingJobProfile` (`--source-pretrain-profile` / `--evolution-source-pretrain-profile`) | `source-pretrain` artifacts remain excluded from `native_model_candidates`; no live/GPU training run was executed |
| Burn 0.22 F16 numerical fixes and bounded dynamic loss scaling | Partial | `research/jev-lab/src/joint_developer_training.rs` uses pure-F32 BCE-with-logits, F32 `mean_or_zero`, and F32 `frozen_encoder_encode`; `crates/cogfabric-jev-model/src/modular_noesis.rs` runs attention softmax in F32; `developer_agent_train.rs` adds `Fp32MasterAdam` (preserving FP32 moments on `--resume` even on F16-configured devices) and `DynamicLossScaler` (`--dynamic-loss-scale`); `training_resources.rs` prefers `/usr/bin/nvidia-smi` | Verified via CPU/Flex unit tests (including isolated `FloatDType::F16`-configured Flex tests) and `--features cuda` compilation; live CUDA F16 execution remains unverified |
| Resilient continuous evolution daemon and sanitized acquisition errors | Partial | `src/main.rs` returns idle for unchanged cohorts with terminal jobs in `run_episode_assembler_once` and records non-fatal structured tick errors in `!once` daemon mode (keeping startup and `--once` fail-closed); `src/evolution/catalog.rs` emits bounded static error tags (`acquisition.network_failed`, `acquisition.catalog_invalid`, `acquisition.preparation_failed`, `acquisition.failed`) | No independent evaluator or automatic candidate promotion is added |

Verification note (2026-12-18): formatting (`cargo fmt --all -- --check` across both workspaces), compilation (`cargo check --workspace --all-targets`, `cargo check --manifest-path research/jev-lab/Cargo.toml --all-targets`, and `cargo check --manifest-path research/jev-lab/Cargo.toml --features cuda --bin developer_agent_train`), targeted root tests (`cogfabric-jev-model --lib` 72/72, `cogfabric --lib` targeted 104/104, `cogfabric --bin cogfabric` 52/52, `source_catalog` 9/9+1 ignored, `training_job_cli` 15/15, `evolution_continuous_worker_cli` 6/6+1 ignored, `joint_developer_training_worker_cli` 1/1, `source_discovery` 2/2, `source_preparation` 3/3, `source_acquisition` 1/1), and `research/jev-lab` suites (`--lib --bins`, `developer_agent_training` 3/3, `developer_episode_conversion_cli` 2/2) passed. **No live or GPU training run was executed.** All modified files have zero Clippy warnings under Rust 1.97.1 (pre-existing warnings remain in untouched files).

## Native Noesis LRU enforces an estimated weight budget — Implemented experimentally, 2026-12-18

`Config::native_noesis_expert_weight_budget_bytes` defaults to 512 MiB and is
bounded from 1 byte to 24 GiB. The capability-scoped expert LRU now admits
against manifest parameter count × four bytes before loading selected artifacts,
and evicts least-recently-used entries until both the weight and 32-entry limits
hold. Eviction removes a compatibility role-map alias only when capability,
candidate ID/version and artifact digest match. Config compatibility, byte-budget
eviction, entry-budget eviction, same-role/multi-capability routing and stale
selection regressions pass.

Authenticated `GET /v1/native-models/residency` also reports the Noesis
expert-cache entry count, estimated weight bytes and configured weight budget.
Cache admission also retains the exact candidate/version/artifact weight of
evicted models while a live task snapshot still holds the model. The weight is
released when the last snapshot lease drops. The residency snapshot reports
active snapshot count and estimated weight, and includes evicted-but-active
models in host-weight totals. Focused Engine regressions cover admission denial
while an evicted model is still retained, admission after its lease drops, and
the populated snapshot counters. A gated graph Solver regression confirms the
lease survives caller cancellation while detached inference remains active and
is released when the worker exits. The authenticated endpoint fixture checks
the empty-cache values and budget.

This estimate covers f32 weights in the capability-scoped LRU plus its
evicted-but-active task snapshots. It is not physical RSS or VRAM enforcement;
the paired Solver/Critic registry has a separate lifetime, and memory use also
includes activations, allocator overhead, and other runtime state.

## Installed smoke follows the native-only reasoning boundary — Implemented, 2026-12-18

`scripts/installed-smoke.sh` now expects the current 31-case security evaluation
to report 26 expected denials and explicitly checks that a generic Noesis task
cannot reach `llm.generate` through either the CLI or Unix socket. It also
checks that the denied route starts no worker process. Arithmetic, SQL, tool
workers, persistence, recovery, and socket operations continue through the
installed binary smoke. The full script passed against the binaries installed
from commit `c2bf626` and fresh temporary state.

This verifies the fail-closed routing boundary and installed command plumbing;
it does not evaluate native cognitive competence, external provider behavior,
or neural safety.

## Immediate retrieval from reviewed source bundles — 2026-12-16

| Requirement | Status | Evidence | Remaining work |
| --- | --- | --- | --- |
| Make reviewed reference material searchable while learning/evaluation continues | Implemented | `candidate ingest-reviewed-references` validates the existing hash-pinned source manifest, atomically indexes only unique `reference` documents, and stores original content hash, source label, license and acquired URL hash with each per-skill reference; schema 51 keeps content globally deduplicated while immutable skill-reference rows retain each skill's provenance. Focused coverage verifies operator and Evolution Engine ingestion, immediate retrieval, provenance, held-out exclusion, repeat-import idempotence, cross-skill reuse and schema-50 migration | The operator still performs source/license review and invokes the command; automatic background acquisition/training orchestration is not added here |
| Keep validation/test sources out of production retrieval | Implemented | `src/evolution/knowledge.rs` only consumes the reference-only outputs of the existing preparation validator; fixture confirms validation/test text is not searchable | No separate independent license or semantic-quality attestation is implied |

Real-source smoke on 2026-12-16: `candidate fetch-sources` acquired
`https://raw.githubusercontent.com/rust-lang/rust/main/LICENSE-MIT` over HTTPS after an independently computed
SHA-256 check (1,068 bytes; `b71bd43a069ca0641a9ecfe585ca7b3c53b5cc1608f8b68321168698e28b5ea1`).
The receipt preserved the source/license and URL hash and reported
`candidate_created=false` and `model_promoted=false`. This proves the bounded
source-transfer path only, not a representative corpus, semantic learning, or
automatic discovery.

Gap-bound v2 source smoke on 2026-12-16: a durable queue job fetched three
distinct hash-pinned public documents from the Rust Book, Serde and Tokio
repositories (24,633 total bytes), verified the exact catalog and recorded gap
lineage, prepared reference/validation/test splits, and indexed only the
reference chapter under `rust.s1`. The job was enqueued with
`evolution queue-gap-v2` and completed by `evolution acquisition-worker --once`;
the durable row reached `succeeded` after one attempt. A follow-up local search
returned the chapter. The run made zero LLM calls and created no candidate. It
still required an operator-supplied preapproved catalog, capability gap and
retrieval skill; the report explicitly recorded `episodes_created=false`.

## Continuous evolution lifecycle progress — Partial, 2026-12-18

| Requirement | Status | Evidence | Remaining work |
| --- | --- | --- | --- |
| Connect reviewed verified experiences to Store-backed episode assembly | Implemented experimentally | `cogfabric-episode-export bind-reviewed --binding PATH --binding-sha256 SHA256 --approve` stores an immutable operator-reviewed binding only after checking exact file bytes; Store revalidates the completed compiled-verified task, opt-in retained trace, exact successful acquisition job, prepared report/context hashes, selected source IDs, and license before making it eligible for the existing watch/continuous assembler. A focused Store fixture verifies missing approval and digest mismatch refusal, successful persistence, and eligibility; the command creates no training job | The operator still curates repository/source IDs and task alignment; continuous assembly and training require their separate exact executable/template and training approvals |
| Propose exact developer episode bindings for curator review | Implemented experimentally | `cogfabric-episode-export propose-binding --request PATH --output PATH` derives current acquisition, gap, report and context hashes from Store, rechecks compiled verification and opt-in trace, and validates selected source IDs against the exact acquired reference bundle and declared license. If the curator omits repository fields, it copies the validated, session-pinned `cgf_repository` claim from the retained native trace; Store export rejects claims changed between generations. The claim remains untrusted and approval remains separate. It writes a new unapproved private draft and reports its digest; focused Store fixtures verify inference, pin equality, stale-context refusal, no-trace refusal and no binding persistence; CLI coverage verifies the proposal command | Repository family, commit, source digest, dataset identity, reviewer, selected context and final target type still require curator review/annotation. Client-declared metadata is not proof of repository identity, source integrity, license coverage or task alignment. The proposal does not store a binding or queue training; `bind-reviewed --approve` and later episode/training approvals remain separate |
| Preserve typed verified text, code, and patch targets in developer episodes | Implemented experimentally | The immutable reviewed binding can declare `final_target_kind` as `text`, `code`, or `patch`; patch declarations require a traversal-safe relative path. The converter keeps the exact compiled-verified result bytes in the selected native target field and makes compiled verification attest that same target hash. A focused fixture converts a verified trace into a path-bound patch target and prepares the repository-disjoint dataset; Store validation rejects unsafe or inconsistent patch paths. Existing bindings retain their canonical digest because omitted text defaults remain omitted | Output kind/path are curator declarations, not inferred from content. Client-reported tool results remain untrusted inputs; only the final Store-verified result is given a positive compiled-verification label |
| Coordinate acquisition, verified-experience assembly and training workers | Partial | `cogfabric evolution continuous-worker` runs bounded acquisition/training ticks and can invoke `developer_episode_assemble --store-backed --once` from an operator-pinned executable SHA-256 and exact reviewed-template SHA-256. The opt-in `cogfabric serve --continuous-evolution` path runs that same worker alongside the local Unix service, requires separate acquisition/training approvals and cancels the worker when service shutdown completes. Assembly still stages both files privately, uses fixed argv with the existing no-shell process runner (30-second wall/CPU bounds, 1 GiB address-space cap and bounded output), and requires `--evolution-approve-episode-assembly`; queued jobs are re-read from Store, must remain Queued, and their durable split hashes must match the job pins. The focused service fixture runs one empty queue tick, confirms the Unix service answers status concurrently, and verifies worker cancellation/socket cleanup without trainer attempts | The server integration is an operator-configured CLI mode, not a learned Arche scheduler policy. The Store trainer registry remains for trainer binaries only; the assembler has an operator-supplied digest pin rather than registry provenance. Curator-provided source/labels and repository-disjoint cohorts remain required; evaluation/registration remain operator-gated |
| Bind Store-assembled developer episodes to the gap that requested the expert | Implemented experimentally | Before running the pinned assembler, the continuous worker requires a current unavailable `developer.agent` gap and idles when that exact gap already has queued/running training or a candidate without an operator disposition. When the assembler creates a queued joint job, Store revalidates the exact gap, pinned job spec, exact registered trainer, and durable repository-disjoint split hashes, then immutably binds the existing job to an Expert Requirement. The existing trainer worker can then execute and register the completed candidate inactive. `joint_developer_datasets::tests::assembled_developer_job_binds_to_exact_current_gap_idempotently` covers binding and existing-work detection; `episode_assembler_waits_for_a_current_developer_gap` confirms no dataset/job is created without a gap | The training runner and assembler are not executed in these tests. End-to-end joint training, independent candidate evaluation, selection, and hot-swap remain separate and unverified; an existing candidate must be selected or explicitly disposed before another generation is assembled |
| Automatically provision gap-bound expert jobs from an exact reviewed profile | Implemented experimentally | `evolution continuous-worker --auto-training-profile` and `serve --continuous-evolution --evolution-auto-training-profile` require an exact SHA-256 pin. With the existing explicit `--approve-training` process gate, the worker scans a bounded set of recent gaps, revalidates the current event/checksum, and uses `create_expert_requirement_from_gap_exact` plus the existing exact-runner gate to create one idempotent queued job per matching gap. A focused fixture verifies exact task/event/checksum binding, repeat-scan idempotence, queued state, and no candidate creation; it does not execute the trainer | Dataset preparation, labels, and the reviewed profile remain operator supplied. The profile-only path rejects `JointDeveloperEpisodes`, whose repository-disjoint split bytes must be attached by the separate Store-backed episode assembler. Continuous mode can execute supported queued jobs only with `--approve-training` and an exact registered runner. Evaluation, candidate selection, loading, and rollback remain separate; this adds no automatic promotion or permission grant |
| Bridge public discovery into immediate retrieval, reviewed acquisition, and the durable queue | Partial | `evolution discover-gap` checks an exact current capability gap, then fetches bounded README/license snapshots through GitHub’s fixed API host at immutable commit SHAs; each preview is hash-pinned into the private draft, and the gap is rechecked after network access. The continuous worker opts into one public discovery per tick with an explicit bounded SPDX allowlist. `--index-public-discovery-skill` additionally indexes only the exact pinned README snapshots under an existing enabled skill, after rechecking the gap, draft hash, content hashes, and allowlist. The durable event and content-addressed documents make the operation idempotent and allow a later worker tick to recover a retained-but-unindexed draft after a crash. Its focused fixture verifies approval refusal, immediate retrieval, untrusted provenance, no license verification, no training or permission changes, and idempotent recovery. A process-shared nonblocking directory lock serializes discovery/indexing ticks; draft retention is capped at 128 files/64 MiB. Finalized catalogs retain the exact draft/result and task/gap pins. `queue-gap-v2` routes discovery-bound catalogs through `web_discovery::queue_reviewed_gap_acquisition`, which requires `--draft`, `--draft-sha256`, and explicit `--approve-acquisition`, then rechecks those pins, catalog approval/hash, capability and current gap before invoking the durable queue. Focused tests cover approval refusal and exact pin checks; `tests/source_catalog.rs::discovery_bound_catalog_cannot_bypass_cli_approval_and_draft_pins` verifies missing CLI approvals are refused, while `tests/source_catalog.rs::discovery_bound_cli_queue_persists_exact_gap_after_explicit_approval` covers the approved queue path | README indexing is an explicitly opted-in retrieval aid, not license validation or a training approval. GitHub SPDX metadata and repository content remain untrusted. Curators still select exact sources, verify license coverage, bind repository families/splits, create episodes, and approve training; no candidate promotion or permission grant is inferred |
| Durable gap-bound source acquisition worker | Partial | `src/store/evolution_acquisition_jobs.rs` persists immutable task/gap/catalog/output/skill pins, an append-only event trail, leases, bounded attempts, stale-gap rejection and idempotent enqueue. The CLI exposes queue/list/continuous-worker operations and a bounded `--auto-catalog` scan; `tests/source_catalog.rs::automatic_gap_scan_queues_exact_reviewed_matches_without_fetching_sources` verifies exact reviewed matches are queued idempotently without network access. A live worker run completed a pinned public catalog in one attempt, indexed the reference immediately and recorded zero LLM calls. `src/evolution/catalog.rs` builds each result in a private sibling staging directory and atomically publishes the complete bundle with a no-replace rename; a retry fixture proves a partial crash directory does not block the pinned output path. A separately opted-in catalog atomically hands off immutable source-continuation splits to a lease- and gap-fenced Store job after reference indexing. `pinned_public_acquisition_runs_source_pretraining_worker_to_evaluation` exercises pinned real public sources through the worker, checkpoint, held-out report and durable completion with no candidate creation. `evolution discover-public` uses a fixed GitHub API host with public-IP DNS pinning and writes a private hash-pinned metadata draft; a post-hardening live request returned one suggestion and wrote mode-0600 output with no authority flags | Discovery returns repository metadata only. A curator must review the draft and build the separate pinned catalog; no downloaded content is licensed by metadata labels. Source continuation is pretraining only, CPU-only, and its same-runner held-out evaluation is not independent or evidence of useful competence. Verified-experience assembly remains opt-in and curated. Crash-orphaned staging directories are not automatically garbage-collected |
| Keep old durable training work from starving behind recently updated jobs | Implemented experimentally | `Store::training_jobs_for_worker` scans the complete bounded 1,024-job registry in creation order; the worker no longer selects its work from the recent-update operator page. A focused regression creates 257 jobs and proves the oldest remains present at the front of the worker scan | Job creation and episode attachment still require an approved operator workflow |
| Measure inference resource-pool overhead | Partial | `src/resource_scheduler.rs` emits content-free audit timing events for queued wait, reservation-to-dispatch, and dispatch-to-release or quarantine. Native Noesis result events now bind backend execution and dispatch-to-result time to the exact candidate/artifact/selection and record estimated parameter/working-set bytes with explicit CPU and attribution limits. `src/resource_scheduler/timing_tests.rs` covers completed release timings, dispatched-lease quarantine, and canceled queued acquisition; the authenticated HTTP fixture checks candidate-bound inference timing | Resource-pool dispatch still includes caller-side work, and CPU event timing is not a latency benchmark. Estimated parameter/working-set bytes are not process-attributed memory; physical GPU memory and inference overhead deltas remain unmeasured |
| Execute and resume durable joint developer episode jobs | Implemented experimentally | The approved worker consumes immutable Store split snapshots, validates the exact registered trainer descriptor and report pins, checkpoints the full model+Adam state while keeping the job running, and resumes after simulated worker/runner death. Immutable job settings now pin CPU/CUDA device, precision, activation checkpointing, GPU index, VRAM ceiling, reserve, monitor interval, and loss scale; runner arguments and checkpoint/report settings are checked against those pins. Pre-change CPU/F32 job JSON omits the default execution field on serialization to retain its existing content digest. `tests/joint_developer_training_worker_cli.rs` uses a tiny real CPU trainer, verifies an active inference-demand lease holds optimization at checkpoint 1, recovers after worker/runner death, completes update 2, and verifies inactive candidate registration | Durable CUDA job execution is implemented but has not been run/validated on GPU; its durable ceiling remains 4 GiB even though manual training supports 8 GiB. Held-out loss uses the same trainer and does not establish competence |
| Register completed background experts as inactive candidates | Implemented experimentally | The continuous worker now backfills and registers completed, gap-bound Expert Requirement jobs for every Store-supported single-candidate profile (Noesis roles, graph roles, waypoint roles, Praxis profiles and joint developer episodes). Completion and crash-backfill both call `Store::register_native_candidate`, which revalidates the immutable trainer/job/report/artifact contract; registration is idempotent and leaves the candidate inactive. Focused profile tests exclude pair and source-pretraining jobs | The profile predicate test does not execute every trainer or full worker path. Candidate evaluation, selection and server loading remain separately operator-controlled; no independent evaluator authorizes promotion |
| Bind joint developer evaluation to all repository-disjoint dataset pins | Implemented experimentally | `joint_developer_evaluation.rs` requires exact train, validation, and test bytes, verifies all three hashes/counts, recomputes repository membership against the manifest, and rejects cross-split episode-ID reuse before inference. Candidate and baseline artifacts must each match the complete split pins. Focused evaluator fixtures cover artifact-pin mismatch and repository-assignment mismatch | Repository source provenance and split construction remain same-project, caller-supplied evidence; this is not independent evaluation, competence proof, or promotion authority |
| Preserve native expert derivation lineage and limit exact duplicates | Implemented experimentally | Schema v50 adds append-only `native_model_candidate_lineage` rows with a composite foreign key to each retained parent candidate ID/version/artifact SHA. Durable joint developer jobs pin one exact retained parent in the immutable trainer config; job creation checks identity and dimensions, the worker verifies and supplies the artifact, and the trainer hash-checks/loads parent weights with a fresh optimizer. The parent pin is part of checkpoint/resume identity, and candidate lineage is derived from the completed job config. The focused lineage, checkpoint pin recovery, and trainer artifact hash/load fixtures pass; registry duplicate artifact/spec checks remain | Durable joint developer fine-tuning supports one parent only; optimizer state is intentionally restarted for a new stage. Other candidate families can record up to four registration-time parent pins without weight-loading attestation. Candidates remain inactive and require operator selection/evaluation; no learned competence or quality gain is established |
| Reload, rollback and unload a selected joint developer expert without server restart | Implemented experimentally | Authenticated `POST /v1/jev/developer/reload`, `/unload`, and `/v1/jev/developer-sessions/{id}/close` expose the Engine lifecycle; interrupted sessions use `/recover` with explicit no-external-effects confirmation. Reload/unload require startup with `--native-joint-developer-current-selection --approve-native-joint-developer-candidate --allow-native-joint-developer-reload`. A two-candidate HTTP fixture holds native inference while reload is rejected, releases it and verifies completion before replacement, blocks replacement for a retained session until explicit close, and verifies exact-selection reload, unload and reload after unloading. `joint_developer_selection_hot_swaps_after_sessions_drain_and_can_unload_reload` now also proves a rollback appends a new selection revision, uses the earlier candidate's receipt-bound exact artifact and reloads that artifact into the running Engine | Fixture weights verify lifecycle plumbing only; no latency delta or learned improvement is measured. Rollback remains operator-approved and does not establish candidate quality |
| Route direct developer inputs through the native joint candidate | Implemented experimentally | Authenticated OpenAI-compatible chat exposes `cogfabric-developer`; direct code and structured tool-result inputs on `cogfabric-agent` route to a loaded joint candidate. Durable sessions bind generated calls to subsequent assistant-call history and correlated tool results. The native path reports zero provider/LLM calls and never falls back to a provider | No complete HTTP tool-roundtrip fixture with a loaded trained candidate; tool output is buffered until schema validation rather than grammar-constrained, and response-format schemas are unsupported |
| Preserve pinned native state during Praxis candidate replacement and unload | Implemented experimentally | Runtime Jev artifact identity is the exact manifest/checkpoint digest pair, separate from the registry's bundle digest. Praxis reload/unload transactionally rejects any active, running, or interrupted standalone or Praxis–Noesis session; the lifecycle fixture creates a durable paired session and verifies reload/unload remain blocked until explicit recovery and close. The authenticated selected-candidate HTTP reload regression passes | No incompatible state migration; loaded model weights still require operator selection/reload, and active Arc snapshots can outlive registry replacement |
| Expose native model population separately from resident roles | Implemented experimentally | `Engine::native_model_residency_snapshot` is available at authenticated `GET /v1/native-models/residency`; it includes optional process RSS and lifetime peak from `/proc/self/status`, explicitly scoped to the whole process rather than native models. Server startup accepts up to 32 exact current Noesis selections keyed by capability and role, including multiple candidates sharing Solver. A task cold-loads only its exact current Store selection when the artifact is not resident; this fills a 32-entry access-ordered cache, and explicit unload removes the resident entry. Route lookup revalidates selection and disposition. Exact candidate/version/artifact snapshot leases keep evicted-but-active weights in the LRU admission estimate until the final task snapshot drops, while in-flight artifacts remain usable through replacement. Focused Engine and authenticated HTTP fixtures cover distinct Solver capabilities, active-snapshot accounting, cold reload, replacement and unload | Selection remains operator-controlled; the weight budget is a logical f32 estimate, not physical RSS or VRAM enforcement, and does not prefetch. The paired Solver/Critic registry and other model families have separate lifetimes; activations and allocator overhead are not included |
| Export verified experience into reproducible developer episodes | Partial | `src/store/developer_experiences.rs` exports only completed tasks whose retained episode and compiled-verifier event still match the exact answer hash. Raw generation deltas and native completions are captured only under explicit bounded training-trace consent. `cogfabric-episode-export export-curated` emits current eligible bindings and exact acquired source artifacts; `developer_episode_assemble` rechecks every binding against Store, converts each source bundle through `research/jev-lab/src/developer_episode_conversion.rs`, and writes deterministic repository-disjoint splits with hashes/manifests. The one-shot `--store-backed --once` path pages eligible Store rows directly, returns idle for insufficient cohorts without local files, and atomically queues a job with its reviewed template. `--store-backed --watch` polls at a bounded interval, waits for three repository families, writes no local dataset artifacts, revalidates exact bindings before handoff, and stops after a configured number of distinct job IDs. Store idempotence returns the existing job for identical bytes. Focused fixtures cover multi-bundle conversion, repeatable split hashes, repository disjointness, stale-binding rejection, canonical Store-snapshot hashing, empty-store readiness, watcher readiness, and Store reopen/retry of the queued job and watermark. Migration v49 adds a profile-pinned cohort watermark; schema v50 adds candidate lineage. The atomic job/dataset/cursor receipt resumes past committed cohorts and exact retries recover their original job. Incomplete cohorts with fewer than three repository families are re-read until ready; changing template/seed/split profile starts from the beginning. Typed patch targets are supported by the episode schema but are not inferred from free-form completion text; captured tool results are client-reported evidence, not independently verified | Repository/context bindings and per-generation Praxis/Noesis labels remain curator-supplied; assembly requires explicit approval and the durable training worker still requires separate `--approve-training`. |
| Prepare training examples asynchronously with bounded CPU prefetch | Implemented experimentally | `developer_agent_train.rs` uses one deterministic producer, a FIFO `sync_channel(2)`, and shared `Arc` train/replay splits. Prepared-row allocation estimates are capped at 28 MiB, bounding queue + producer + consumer at 112 MiB; resume reconstructs global sample order from the completed update count. The producer pauses at inference-demand yields. Two preparation tests and one resume-slot/order test pass | The bound excludes loaded datasets and allocator overhead; yielding is cooperative at update/inference-demand boundaries. No CPU preparation latency or inference overhead measurement is available |
| Yield durable training to inference demand | Partial | `cogfabric-jev-model::training_control` uses private cross-process advisory-locked markers. `ResourcePool` holds a marker while inference is admitted; durable graph-path and joint developer training publish update-boundary checkpoints, then wait until inference releases the marker. Unit, resource-pool, real subprocess pause/resume, and the joint developer worker crash-recovery fixture pass; the latter now checks that a held inference lease keeps the optimizer at update 1 | Jobs are not launched automatically from every eligible episode; unconfigured inference pools publish no markers; CPU-side example preparation now uses a bounded producer and deterministic prefetch queue; its estimated prepared-row bound excludes loaded splits and allocator overhead, and work pauses only at inference-demand yields. No inference latency delta has been measured |
| Re-evaluate expert help during native reasoning | Experimental | The bounded graph route delegates from the task-pinned Noesis Solver to a pinned Explorer and feeds rejected Explorer latent state into the next Solver step; the compiled criterion remains authoritative. The native waypoint route also allows a pinned Planner to invoke a pinned Reflector when uncertain/stuck, then feeds the bounded latent message into the next Planner step; it skips the delegate if two calls/cycles cannot be reserved. `EvidenceRouter` discovers exact-active-version, tag-relevant workflows outside the initial routes only when mode and structured criterion match its reviewed paired outcomes; Engine pins at most four candidates from its registry snapshot, audits discovery, and the router checks exact manifest/model identity plus call, token, prompt, tool and latency budgets before the two-attempt execution cap. Client collective workflows now accept bounded `next_capabilities` advisory hints, intersect them with the original interpreted capabilities and explicit scope, and replan up to twice over the same immutable session snapshot. Previously executed or explicitly unavailable workflow identities are excluded, prior results remain in a 1,200-byte aggregate advisory chain, and each dispatch still uses the task's original resource and call budget. Native Noesis expert population lookup uses exact capability+role keys, and only the exact current selected candidate can be cold-loaded into the bounded resident cache. Focused routing, graph, waypoint, empirical-discovery, current-selection-change, cold-load, and same-role multi-capability tests verify bounded behavior and host-controlled permissions | Dynamic hints are voluntary untrusted model advice and cannot add capabilities outside the original interpretation or pinned session snapshot; retries stop after two replans or repeated identities/results. Workflow discovery remains limited to enabled registered workflows covered by the pinned study and supported structured criteria; Noesis route capabilities remain an explicit schema allowlist. Calibrated uncertainty, generalized recursive neural collaboration, byte-level/VRAM admission, prefetch and measured competence gains remain incomplete |
| Resolve a gap-bound Expert Factory proposal from the CLI | Partial | `create-requirement-from-gap` still prints a read-only exact-profile proposal; persistence requires `--approve` plus returned gap-event ID, gap checksum and prepared-report hash. The continuous worker additionally supports an exact SHA-256-pinned profile and explicitly approved, bounded automatic exact-gap requirement/job provisioning, with current-gap revalidation and the existing registered-runner gate | Automatic profiles still require operator-prepared datasets and explicit process approval. The worker does not infer a new training profile, evaluate independently, select or activate candidates, or grant task permissions |

Focused validations for this slice: compiled-verified Store export (1 test),
prepared-source/experience conversion (1), exact Expert Factory CLI proposal
(1), cross-process inference marker and trainer pause/resume (2 Jev control,
1 resource-pool, 1 subprocess), and intermediate Explorer delegation (1).
Targeted CLI and converter binaries compiled; `git diff --check` and per-file
format checks passed. No broad suite or training campaign was run.

## Native developer-agent training pipeline — 2026-12-15

| Requirement | Status | Evidence | Remaining work |
| --- | --- | --- | --- |
| Reviewed acquisitions to self-supervised native pretraining | Implemented experimentally | `src/evolution/source_pretraining.rs` writes hash-pinned source-continuation/v1 splits from quarantined prepared bundles; `research/jev-lab/src/source_pretraining.rs` validates the rows; `developer_agent_train --stage source-pretrain` optimizes the order-aware encoder, decoder bridge, and decoder without action/verifier labels. Catalog-family disjointness is enforced; prefixes are capped at 2 KiB and continuation targets at 512 bytes. A distinct catalog opt-in persists immutable train/validation/test snapshots and creates one idempotent, live-acquisition-lease/gap-fenced pretraining job; the worker revalidates the pins, checkpoints and completes a tiny 8-update CPU fixture, and never registers the result as an executable candidate. `tests/source_catalog.rs::pinned_public_acquisition_runs_source_pretraining_worker_to_evaluation` passed against three immutable public repository README snapshots | The objective creates no verified agent experience or cognitive labels; the same-runner held-out report is not an independent evaluator and does not establish useful code competence. Durable execution is CPU-only |
| Repository-disjoint developer episodes with source and tool provenance | Implemented experimentally | `src/evolution/catalog.rs`, acquisition lineage, source preparation and Store binding preserve the exact catalog `repository_family_id` through the acquisition manifest, prepared report, retained reference context, Store export and episode source provenance; report/context family metadata is cross-checked while the separately curated repository identity remains backward compatible. The trainer validates license/commit/source hashes, objectives, ordered text/code/patch/tool-call targets, correlated tool results, verifier outcomes and cognitive labels; schema-v3 retains per-generation source messages and trace provenance with optional cognitive labels. `developer_episode_conversion.rs` preserves parallel tool calls, correlated client results and hash-bound final compiled verification. `developer_episode_prepare` emits deterministic repo-family-grouped train/validation/test splits and a hash manifest. Focused acquisition-lineage, bundle, Store-binding, and episode-validator fixtures verify family propagation alongside mirror grouping, label binding, tool correlation, missing-license rejection, and required episode evidence | Family assignment still comes from the reviewed catalog and may be curator-supplied for mirrors; task-to-repository identity binding remains curator-owned; one verification outcome per tool call is currently supported; dataset license review remains operator-owned |
| Shared encoder→Praxis↔Noesis→decoder objective and gradient flow | Implemented experimentally | `joint_developer_training.rs` trains action, candidate/control, generated-byte, per-turn verification, and terminal success/partial/failure classification losses over recurrent episodes; inter-module adapters and terminal heads follow stage freeze masks; focused tests check gradient paths and frozen parameters | Objectives rely on curated action/candidate labels. Detailed verifier checker text remains provenance metadata. Tiny fixtures demonstrate plumbing, not useful developer competence |
| Reuse encoded representations for frozen encoder stages | Implemented experimentally | `FrozenEncoderRepresentationCache` in `research/jev-lab/src/joint_developer_training.rs` stores finite CPU vectors under exact encoder-record SHA-256, repository provenance, and input-content SHA-256; it evicts FIFO within a 64 MiB per-run cap. The staged trainer enables it only when the encoder is frozen, and focused regressions cover cache hits, artifact/provenance/content misses, capacity eviction, and cached episode equivalence | Cache is process-local and volatile; it covers developer-episode contexts only, not source-continuation prefixes, and does not persist across restarts or establish encoder competence |
| Versioned joint developer artifact and recurrent native inference | Implemented experimentally | `joint_developer_artifact.rs` emits a bounded manifest+checkpoint artifact pinning architecture, input/output schemas, trainer revision, seed, stage, split hashes, dimensions and weights; the trainer writes it only after evaluation. `JointDeveloperModel::infer_turn` accepts raw source, objective and tool-result bytes, carries Praxis/Noesis/decoder state, streams caller-constrained bytes, and pins continuation state to the artifact SHA. Production Engine loads selected candidates into durable recurrent sessions; native OpenAI-compatible routing executes without provider fallback, and durable candidate validation leaves output inactive. Tiny artifact, session cancellation, tool schema, and worker resume fixtures pass. An explicitly ignored CUDA smoke executes one native inference turn on the physical RTX 3060; run with `cargo test -p cogfabric-jev-model --features cuda --lib joint_developer::tests::cuda_joint_developer_inference_executes_all_native_roles_and_decoder -- --ignored --exact` | Tool call output is validated after decoding rather than grammar-constrained; the CUDA smoke uses fresh random weights and proves execution only. No complete HTTP roundtrip, GPU memory attribution, inference overhead delta, or competence claim is made |
| Unified stage runner, accumulation and complete optimizer resume | Implemented experimentally | `developer_training` provides `prepare` and verbatim `train --` delegation to `developer_episode_prepare` and `developer_agent_train` without implicit device/precision fallback. Trainer revision 0.4.0 provides source-continuation pretraining, encoder-decoder episode pretraining, frozen cognitive training and joint fine-tuning via `--init-from`, exact same-stage model+Adam resume via `--resume`, repository-disjoint evaluation, checkpoint hashes and atomic update-boundary writes. `--trainable-modules encoder,praxis,noesis,decoder` selects an explicit joint-stage subset; the canonical module set is recorded in both checkpoint and report and resume rejects a changed selection. Resume identity binds exact split bytes, model/stage/optimizer/resource settings, trainer executable SHA-256, and optional durable dataset/trainer job pins. Gradient accumulation matches the equivalent full-batch gradient, and a tiny multi-turn fixture verifies repository-disjoint splits, all stages, CLI delegation, changed-pin and changed-executable rejection, and exact model-hash equality with uninterrupted two-update training. Reports include pre/post held-out loss, total optimizer-loop wall time and updates/second, per-update latency percentiles excluding explicit inference waits, separate inference-yield latency percentiles, CPU-prefetch wait, GPU telemetry when enabled, and optional sampled host RSS | Selective updates freeze whole top-level modules rather than performing parameter-efficient adapter updates. No mid-update resume; update order is deterministic cycling rather than shuffled epoch sampling |
| Joint developer candidate-versus-baseline evaluation on project and external suites | Implemented experimentally | `joint_developer_evaluator` scores same-project repository-disjoint splits and binds the candidate/baseline to identical train/validation/test pins. `joint_developer_external_evaluator` accepts separately supplied test bytes plus a strict suite manifest; it verifies artifact, dataset, suite-manifest and evaluator hashes, rejects a suite equal to either artifact's declared test split, and reports suite claims, exact/byte/tool/label outcomes, load+inference time, inference-only time, RSS and deltas. `native-candidate record-joint-developer-evaluation` accepts either report form, validates external metrics, and stores the exact report in the immutable receipt ledger. Passing external receipts only gate selection with the existing explicit approval action and exact candidate/baseline pins | The evaluator is project-owned; suite publisher/source/license and independence from model training are caller claims, not authenticated or proven, and every receipt keeps `independent_evaluation=false`. Direct report-only CLI recording does not retain suite bytes. The evaluator binary is operator supplied; its execution is not attested by Store. RSS is absolute sampled process memory, excludes accelerator memory, and candidate/baseline runs are sequential. No training or learned improvement is implied |
| Continuous worker evaluates inactive developer candidates against a pinned external suite | Implemented experimentally | `evolution continuous-worker` and `serve --continuous-evolution` invoke one pinned external evaluator per bounded tick with an exact baseline, dataset/manifest byte pins and separate evaluation approval. The worker stages inputs privately, uses the bounded process runner from Tokio's blocking pool and a separate current-schema Store connection, then retains the exact external dataset and manifest as immutable content-addressed SQLite objects linked to the receipt. The Store verifies the report pins, snapshot digests, limits and linkage; `native-candidate joint-developer-evaluation-suite` exports verified bytes with create-new private files. Matching receipts and snapshots are reused after retries. An additional `--dispose-failed-joint-developer-candidate` opt-in rejects never-selected failures or retires previously selected, no-longer-current candidates; it does not select or activate models. The Store regression now closes and reopens a file-backed SQLite database before checking the exact retained suite bytes. Focused CLI, Store and schema-52 migration tests cover pinning, durable retrieval and approval constraints | Each dataset is capped at 64 MB and each manifest at 16 MB; all retained objects share a 128 MB quota. The evaluator and suite remain operator supplied, provenance is unverified, and receipts remain `independent_evaluation=false`. The executable runs with operator OS permissions; process limits do not sandbox filesystem or network access. No full worker/evaluator lifecycle or trained competence has been demonstrated |
| Activation checkpointing, mixed dtype and physical CUDA memory admission | Partial | Burn activation checkpointing is selectable; F16 compute uses FP32 master parameters and Adam state, casts each microbatch gradient to FP32 before accumulation, and keeps loss accounting/unscale in FP32. Finite gradients are required before every optimizer update. Aggregate episode context/target work has configurable defaults of 256 KiB/64 KiB and is pinned into resume identity. `training_resources.rs` admits against device-global `nvidia-smi` memory, resolves the logical CUDA ordinal through `CUDA_VISIBLE_DEVICES`, requires startup reserve within both the configured ceiling and physical free memory, polls during training, reports initial/peak/final use, and bounds each `nvidia-smi` child with a five-second timeout and capped output. Admission accepts observed-use ceilings up to 8,192 MiB for the RTX 3060 12 GiB profile and compares every requested ceiling to the selected device’s actual total/free memory; injected-sampler tests cover 8 GiB admission on a 12 GiB device, rejection when the physical device is smaller, reserve boundaries, overage, peak tracking, telemetry failure, poisoned diagnostics, and sampler-worker panic. The monitor fails closed if its worker exits unexpectedly or diagnostic snapshots become unavailable. A 2026-12-16 one-update F16+activation-checkpoint source smoke ran on an RTX 3060 under the 4,096 MiB setting: global device use sampled 1,896 MiB initially and 2,015 MiB peak/final of 12,288 MiB, with 8.715 s update wall time. A minimal one-turn joint F16 CUDA fixture passed one update with loss scale 1 at 1,893 MiB peak and no competence claim. A larger tiny joint F16 episode still failed finite checks (scale 128 loss; scale 1 gradient). Tiny joint F32 CUDA with activation checkpointing passed at 1,931 MiB peak. The manual admission ceiling now supports up to 8,192 MiB; durable jobs remain separately limited by their registered policy. | Fixed loss scaling only; stability is demonstrated only on the minimal F16 episode, not longer/more representative episodes. Staged launch examples use F32 until the larger F16 fixture passes. No dynamic loss scaler, allocator-enforced GPU cap, atomic cross-process GPU reservation, or guarantee against an in-flight allocation overshoot. These tiny runs are not competence or inference-overhead measurements |
| Reproducible RTX 3060 stage commands | Implemented | `research/jev-lab/NATIVE_DEVELOPER_TRAINING.md` gives exact repository-disjoint preparation, acquired-source continuation, encoder-decoder, cognitive, and joint CUDA launch commands, memory settings, and resume/init semantics | Real campaign sizes and semantic evaluation criteria remain research/operator choices |

Focused validation: repository preparation/loader tests preserve terminal outcome classes, reject conflicting verifier labels, and reject traversal paths; joint decoder/outcome gradient-flow and staged frozen-weight checks, accumulated/full-batch gradient equivalence, checkpointed/ordinary update equivalence, finite-gradient rejection for F32 and scaled gradients, and the tiny episode fixture cover source continuation, all supervised stages, replay pins, repository-disjoint splits, and full model/Adam recovery. On 2026-12-17, the focused CPU training integration passed 1/1 in 102.93 s. Selective-module CLI canonicalization and frozen-parameter tests passed 2/2. Resource monitoring tests passed 13/13, including unexpected sampler-worker panic; episode dataset tests passed 10/10. Prior tiny CUDA F16 and F32 fixtures completed under the 4,096 MiB observed-use ceiling; `nvidia-smi` currently detects an RTX 3060 12 GiB. Fixture scale only; no campaign or full workspace suite. Source continuation is not evidence of learned competence. See `research/jev-lab/NATIVE_DEVELOPER_TRAINING.md` for launch commands and explicit memory/precision limits. The workflow callback lifetime/move errors found during that resource-test attempt were corrected; the two focused ranked-fallback tests now pass. The staged success path remains unverified because the current fixture is intentionally denied Noesis inference by task policy.

## RTX 3060 native developer-agent training readiness — 2026-12-15

| Requirement | Status | Evidence | Remaining work |
| --- | --- | --- | --- |
| Order-aware modality encoder with trainable/checkpointed CPU/CUDA pipeline | Partial | `crates/cogfabric-jev-model/src/modality_encoder.rs` adds versioned byte-LSTM artifacts while retaining v1 histogram loading; `research/jev-lab/src/bin/modality_encoder_train.rs` supports optimizer resume, held-out rows, bounded windows/microbatches, CPU and Burn CUDA | Encoder objective is latent regression and the current dataset contract is not repository episodes; GPU execution and durable source retention are unverified |
| Native decoder training, checkpoint recovery and held-out evaluation | Implemented experimentally | `research/jev-lab/src/bin/native_decoder.rs` supports CPU/CUDA, immutable artifacts, resumable optimizer state and a separate evaluation JSONL | No repository-level split enforcement or shared developer-episode objective |
| Praxis and Noesis staged training | Implemented experimentally | `praxis_orchestration` and `noesis_roles` retain pinned dataset identities and resumable optimizer checkpoints; Noesis role trainer remains procedural maze-specific | Neither trainer consumes developer-agent episodes, and neither participates in end-to-end joint gradients |
| Joint developer-agent learning over repository context, completion, patches, tool choice and tool feedback | Implemented experimentally | See the unified shared episode pipeline above; repository-disjoint preparation, cross-component losses, correlated feedback trajectories and held-out losses run through one model/optimizer | This is training plumbing evidence, not learned developer competence; broader semantic data/evaluation quality remains research work |
| Mixed precision and physical GPU-memory admission | Partial | See the unified shared episode pipeline above; CUDA admission permits up to the 8,192 MiB observed-use ceiling on the 12 GiB target and F16 mixed compute uses F32 master parameters, Adam state, loss accounting and fixed loss scaling | No dynamic loss scaler, allocator-enforced VRAM limit, atomic cross-process GPU reservation, or guarantee against an in-flight allocation overshoot |

Minimal component checks for the earlier encoder milestone: order-aware encoder and legacy artifact tests, encoder checkpoint-resume fixture, and native candidate startup integration. Joint repository-episode training is now implemented experimentally as documented above. No training campaign or full suite is claimed.

## Modality-aware native session inputs — 2026-12-15

| Requirement | Status | Evidence | Remaining work |
| --- | --- | --- | --- |
| Ingest heterogeneous source bytes without an LLM translation hop | Implemented experimentally | `src/native_input.rs` defines nine versioned modality classes; successful authenticated `POST /v1/jev/praxis-noesis-sessions/{id}/native-input` cycles retain original payload bytes, digest, target, provenance and encoded vectors in the bounded session-data ledger before native inference; OpenCode-style tool results target Noesis entities and report zero provider/LLM calls | Automatic OpenCode client forwarding into paired Praxis–Noesis sessions is not implemented; data retention remains subject to local operator access and configured session quotas |
| Modality-specific encoder extension, batching and incremental reuse | Partial | `ModalityEncoder` pins encoder identity/revision/generation, supports learned-parameter attestation and CPU/CUDA device selection; registry batches by modality/width and caches by source digest, encoder identity/generation, width and device; all nine modalities have structural fixture encoders | A deterministic untrained byte-hash encoder remains the default. Versioned byte-LSTM encoder artifacts can be trained and lazily loaded through `TrainedModalityEncoderAdapter`; CUDA execution is feature-gated. No physical GPU encoder inference or useful learned competence has been demonstrated |
| Heterogeneous input to native generation with learned latent exchange | Implemented experimentally | Engine projects Praxis-targeted and per-entity Noesis inputs into each loaded artifact's observation width, then reuses native graph inference and persistent recurrent peer state; native fixture integration checks role output, cycle persistence, provenance and zero external calls | Fixed-width feature projections are structural only; output remains unverified native scores/state, not generated language or evidence of learned competence |

Validation: `cargo test -p cogfabric native_input::tests --lib` passed (3
tests), and `cargo test -p cogfabric-server --test native_candidate_startup
approved_experimental_jev_pair_starts_and_serves_native_graph_inference --
--exact` passed (1 end-to-end fixture). `cargo check --all-targets`, strict
Clippy, formatting and whitespace checks passed after implementation. No external
LLM/provider was configured or called by the fixture path. No encoder training
campaign or physical GPU run was performed.

## Automatic verified episodic capture and bounded lesson drafts — 2026-12-16

**Status: Partial.** Schema 35 adds an immutable origin marker while preserving
legacy schema-15 record checksums. `Engine` attempts hash-only episode capture
after a completed task only when the persisted answer passes the parsed
structured criterion or typed Maze4x4 checker and a successful matching
`compiled_criterion/v1` or `maze4x4/v1` event binds its answer hash. Capture,
provenance audit and task event commit
in one bounded SQLite transaction; capture bookkeeping is excluded from the
episode's source-evidence digest. It is idempotent and only stores objective,
answer and evidence hashes plus status/mode metadata. It adds no lesson text,
authority, capability or verification state; failures do not change the task's
completed outcome.

Tests: `episodic_memory::tests::automatic_capture_requires_a_matching_compiled_verification_and_is_idempotent`, `engine::...selected_graph_solver_executes_and_uses_the_compiled_path_verifier`, and `store::tests::schema_thirty_four_migrates_episodic_origin_without_changing_legacy_hashes`.
`Store::propose_verified_ordering_lesson` now derives a deterministic, idempotent
pending project-memory draft from the exact declared precedence edges of a
completed `order:` task, only after the compiled verifier and hash-bound
`verified_engine` episode pass. Engine invokes this only for an explicitly
pinned project profile. The proposal preserves the exact episode/profile
checksums and remains unavailable to task context until a human separately
reviews and publishes it. `project.draft_verified_lesson` is a Praxis-only
capability; it cannot propose arbitrary memory or review/publish a draft.

Focused tests cover idempotent derivation, invalid output rejection,
non-activation before review/publication, and the narrow capability boundary.
Remaining work: automatic extraction covers only structured ordering edges;
other verifier families, event authenticity beyond the trusted Engine/Store
boundary, general task-time retrieval, and usefulness of episode reuse remain
incomplete. Human-authored project lessons still require explicit proposal,
review and publication. Derived facts are untrusted task context after
publication and grant no permissions.

## Native waypoint Planner evaluation — 2026-12-15

**Status: Experimental (task-specific).** A separate Rust evaluator now scores
inactive `waypoint.plan` artifacts on a frozen, input-only snapshot of fresh
6×6 ordered-waypoint mazes. The snapshot contains task features only; the
evaluator runs the pinned native Planner and checks each proposed route with the
typed Rust route verifier. `native-candidate run-waypoint-planner-evaluation`
copies the evaluator, artifact and snapshot into a private temporary directory,
runs the evaluator under existing bounded-process limits, verifies the
executable/report binding and records a host-observed receipt. Schema 34 stores
reports and receipts in a quota-bounded append-only Planner ledger. These
project-authored cases use a task family related to the trainer's maze
distribution. Separate-process execution and new inputs do not establish
external dataset or semantic independence, useful learned competence, or
neural safety. Candidate selection remains an explicit operator action and
does not consume this metric as an activation threshold.

The end-to-end `tests/waypoint_reflector_evolution_cli.rs` flow trains a real
CPU Planner, registers the artifact inactive, creates a fresh 12-case snapshot,
records the evaluation report/receipt and then selects the candidate through
its exact capability gap. The run verifies lifecycle wiring only; it does not
claim a quality gain. Relevant files: `research/jev-lab/src/noesis_waypoint_planner_snapshot.rs`,
`research/jev-lab/src/bin/noesis_waypoint_planner_evaluator.rs`,
`src/main.rs`, `src/store.rs`, `src/store/native_candidates.rs`, and
`tests/waypoint_reflector_evolution_cli.rs`.

## Native Noesis Verifier contract — 2026-12-15

**Status: Experimental (graph-specific).** The native graph-path Verifier has
an exact candidate-conditioned route schema, a three-class advisory objective,
deterministic split preparation, CPU training/evaluation and resumable optimizer
checkpoints. The durable `NoesisGraphPath` job contract, runner descriptor,
checkpoint validation, completion report, inactive candidate registration,
`path.assess` requirement and exact capability-gap selection are wired. Ask and
Serve load the selected graph role; Engine runs Verifier inference within the
task call/cycle/resource budget and records candidate, selection, artifact,
input and output hashes. Neural advice is marked untrusted and cannot alter the
route or grant authority. The compiled shortest-path checker still runs and
alone determines acceptance. A separate bounded evaluator binary now creates
fresh input-only held-out graph snapshots, derives labels with an independently
implemented BFS route checker, and appends its report and host-observed process
receipt to a role-specific immutable Store ledger. The evaluator runs separately
from training and uses new inputs, but it is explicitly not considered
independent semantic or data-source evaluation, and it is not neural safety
evidence.

| Requirement | Status | Evidence | Remaining work |
| --- | --- | --- | --- |
| Bind an exact graph route, role, schema and advisory output | Implemented | `GraphPathTask::verifier_input`, the `Verifier` manifest contract and candidate schema checks pin ordered/repeated route input and three output classes; malformed role/schema/dimensions are rejected | This schema is only for bounded directed graph paths, not a general Verifier |
| Prepare, train and resume a native Verifier artifact | Experimental | `research/jev-lab/src/bin/noesis_graph_path.rs --role verifier` trains autodiff cross-entropy over shortest, longer-valid and invalid proposals; checkpoint and split identity are pinned; a CPU run completed 8 updates | The 16-example same-runner held-out score was 0.25, below the one-third uniform-class rate; useful competence is unproven |
| Evaluate a Verifier artifact in a supervised separate process | Experimental | `noesis_graph_verifier_evaluator` consumes a frozen input-only snapshot; the evaluator derives invalid/non-shortest/shortest labels from graph edges and BFS, and the CLI records report, hashes and bounded execution receipt in an append-only Verifier-specific ledger; lifecycle regression evaluates 30 new cases | Evaluation is not independent semantic or data-source evidence, and is not a neural safety evaluation |
| Complete durable training, inactive registration and gap selection | Implemented experimentally | `tests/noesis_graph_verifier_lifecycle_cli.rs` completes a real 8/4/4-graph job, separately evaluates the registered artifact, selects it only from the exact `path.assess` gap and confirms selection grants no permissions | Broader automated Expert Factory dispatch remains incomplete |
| Run a selected Verifier in native Engine execution | Experimental | The lifecycle test loads the selected real artifact with a graph Solver; `native_graph_path_verifier_advice` records the advice and the `compiled_criterion/v1` event still controls acceptance; task call/cycle assertions pass | No useful learned competence is demonstrated; other Noesis tasks and general Verifier roles are not covered |

Relevant files: `crates/cogfabric-jev-model/src/modular_noesis.rs`,
`crates/cogfabric-jev-model/src/graph_path_schema.rs`, `src/engine.rs`,
`src/security.rs`, `src/gaps.rs`, `src/store/training_jobs.rs`,
`src/store/expert_requirements.rs`, `src/store/native_candidates.rs`,
`research/jev-lab/src/bin/noesis_graph_path.rs`, and
`research/jev-lab/src/noesis_graph_verifier_snapshot.rs`,
`research/jev-lab/src/bin/noesis_graph_verifier_evaluator.rs`, and
`tests/noesis_graph_verifier_lifecycle_cli.rs`.

## Praxis graph-path dispatch contract — 2026-12-14

**Status: Partial / Experimental.** `praxis_graph_dispatch_schema.rs` defines
a distinct 13-feature contract for bounded graph structure, Rust-validated
Solver/pair availability and remaining call/cycle budgets, plus a three-action
Solver, Solver/Critic pair or reject output. Its decoder masks unavailable
routes and retains the raw proposal. Artifact construction and loading pin the
exact new observation/action schema and dimensions. Tests cover feature
encoding, malformed budgets, route masking and schema-bound artifacts. The
durable job/Expert Requirement schema now also pins this profile's trainer,
architecture, exact 5,516 parameter count, update budget and CPU-only limit;
Store validation tests cover profile drift, gap binding and persistence. The
CPU trainer prepares deterministic split identities and trains/reloads the
schema-bound Praxis artifact. The Rust supervisor executes this profile under
the 4 GiB address-space and wall-time limits, validates job/runner/split-pinned
checkpoints and output artifacts, and recovers orphaned runs. A real 8/4/4
example, one-epoch job completed and registered the result as an inactive
candidate; the 25% same-runner agreement on four examples is wiring evidence,
not learned quality. Candidate activation remains operator-controlled and
independent evaluation is absent. Full-profile Engine tasks now pass bounded,
host-computed executor availability and remaining budgets to the dispatcher;
the Engine masks unavailable routes, records artifact/selection pins, executes
only the selected graph Solver or pair, and retains compiled path verification.
When dispatch leaves no executor budget, Engine skips it and preserves the
direct Solver route. Engine regressions cover Solver routing, pair routing,
masked pair proposals, no-route skip, one-cycle bypass, policy scope and
verification. A Store/Engine lifecycle integration uses fixture artifacts to
select the exact dispatcher, reload a replacement, roll back to the original
selection and verify later task traces retain each selection pin. This proves
the lifecycle path only; learned route quality and independent evaluation are
not established. If a graph Solver/Critic pair is present and graph Praxis is
not loaded, Engine records `path.executor.dispatch.v1` as an optional,
non-blocking capability gap and continues pair execution. The Engine regression
consumes that exact persisted gap through `create_expert_requirement_from_gap`
and checks its task-schema binding; no permission is granted and training or
candidate activation remains an explicit separate operation. The separate
Maze4x4 Praxis contract is unchanged.

A real disposable-home gap-to-job run used seed 20261215, 512/128/128 examples,
10 epochs and 5,120 CPU updates. The supervisor registered Praxis candidate v2
`105140f1-a7ac-4b23-a09c-ecb57843770f` inactive with 127/128 same-runner label
agreement. A separate 10-case Moving AI run scored Solver-only 6/10,
Solver/Critic 6/10, and Praxis 5/10; the dispatcher proposed standalone Solver
nine times and reject once, with no pair selections. A selected disposable
candidate also chose standalone Solver on a 32-node/31-edge Engine task, and
the compiled checker rejected its proposal. The high training agreement is
therefore not evidence of useful route selection. Dataset and evaluator remain
same-project; no automatic promotion occurs.

Relevant files: `crates/cogfabric-jev-model/src/praxis_graph_dispatch_schema.rs`,
`crates/cogfabric-jev-model/src/graph_path_schema.rs`, `src/engine.rs`,
`src/security.rs`, `src/store/training_jobs.rs`,
`src/store/native_candidates.rs`,
`research/jev-lab/src/bin/praxis_graph_path_dispatch.rs`, and
`crates/cogfabric-server/tests/graph_praxis_dispatch_lifecycle.rs`.

## Gap-bound Expert Requirements — 2026-12-14

**Status: Partial / Experimental.** Schema 28 stores immutable expert
requirements with a checksum of the exact Praxis capability-gap event, a
versioned reviewed Maze4x4 Noesis Solver, graph Solver/Critic/Explorer,
Noesis Solver/Critic pair, waypoint Planner/Reflector, Praxis orchestration,
Praxis maze-dispatch, or Praxis graph-path-dispatch `TrainingJobSpec`, and
append-only creation evidence. The CLI can create, inspect and list requirements
and create one durable training job from a requirement after its exact native
trainer is installed. Job provenance retains the requirement and original gap
pins; the path grants no capabilities and does not activate or promote the
trained artifact. Store regressions cover exact-gap rejection, idempotency,
runner gating, job provenance and reopening the database. The Praxis dispatch profile
pins the compiled observation schema, trainer and architecture revisions,
parameter count, update budget and CPU-only execution; CLI coverage confirms
gap-bound preparation and runner gating. The pair profile validates its
trainer revision, architecture, run/teacher identities, 3× update cap and CPU
budget; Store and CLI regressions cover prepared-report conversion, exact-gap
pinning and idempotent runner-gated job creation. Praxis orchestration now has
the same exact-gap requirement path with its simulator schema, split contract,
exact update count and CPU profile; an integrated candidate regression checks
registration, gap selection and Engine reload. The generic Noesis `NoesisRoles`
profile is now accepted for the exact `maze.solve`/Solver contract with its
trainer revision, role, architecture, split counts, exact update count,
parameter count and CPU budget pinned; `expert_requirements.rs` covers exact-gap
creation, profile drift rejection, runner gating, idempotent job creation and
database reopen. `tests/maze_solver_evolution_cli.rs` now completes the actual
seed-24680 8/4/4 CPU workflow from the recorded gap through durable training,
inactive candidate registration, explicit selection and later Engine execution;
the trace pins the exact candidate and selection and leaves completion to the
compiled `maze4x4/v1` verifier. This is lifecycle evidence only; the tiny
same-runner evaluation is not independent or proof of useful competence. Other
generic Noesis role/task-schema mappings and broad capability families remain
unsupported. The Expert Factory still needs general profile dispatch,
automated evaluation across profiles and an evaluation-informed activation
policy.
The waypoint Reflector now has an exact-gap requirement and runner-gated job
path matching the already-supported waypoint Planner profile; Store and CLI
regressions cover profile drift, report conversion and persistence. The
synthetic preparation fixture does not establish reflective competence.
`tests/graph_noesis_pair_lifecycle_cli.rs` now trains one Solver through this
requirement path, registers it as an inactive candidate, and runs it later as
part of the explicitly selected Solver/Critic pair in Engine and the server.
The test uses authored 8/4/4 graph data and validates wiring only; it does not
measure learned Solver competence.

Verification for the pair-requirement slice: the focused Store regression,
`tests/training_job_cli.rs` (13 passed), `cargo fmt --all -- --check`,
`cargo check --all-targets`, `cargo test --all-targets`, and
`cargo clippy --all-targets -- -D warnings` pass. Tests use authored fixture
preparation and job records; no new model-quality evidence was generated.

Relevant files: `src/store/expert_requirements.rs`, `src/store.rs`,
`src/store/training_jobs.rs`, `src/main.rs`.

## Graph-path Critic schema and CPU trainer — 2026-12-14

**Status: Partial / Experimental.** `graph_path_schema.rs` now defines a
separate Critic artifact schema and constructs a typed input that retains the
exact proposed node sequence, including incomplete paths and non-edges, with
bounded per-node proposal features. Manifest validation requires the Critic
role and exact graph-specific dimensions; existing graph Solver and Maze4x4
artifact contracts remain unchanged. `research/jev-lab/src/bin/noesis_graph_critic.rs`
trains a CPU Critic on one valid route and three deterministic corruptions per
procedurally generated graph, pins exact disjoint split hashes, saves a
schema-bound artifact, reloads the stored bytes and reports held-out control
and diagnosis metrics. Six trainer tests, six graph-schema/manifest tests, and
focused job/preparation/registration tests pass. A real 32/8/8-graph,
10-epoch run (1,280 updates) produced a 12,755-parameter artifact and reduced
training loss from 1.7630 to 0.5864, but scored
24/32 (0.75) on its held-out set, exactly the always-revise baseline; it
rejected all eight valid routes. Node diagnosis was 380/404 (0.941), exactly
the always-clear baseline, with zero recall on 24 positive labels. Dataset
SHA-256
`7ac943e17d02a0c664ea30afb431acb72385b685029438d3c4a746784a5eeb42`,
manifest SHA-256
`93862c763cb62f15f6e01d76b775fe6713a01ce931008afda56cac1bee5a02c2`,
and checkpoint SHA-256
`dd37fe7120fa72a83178997aec628702d0e79ec23192522e61b9896a3f50be35` pin
this run. The dataset and corruptions are project-authored. This is pipeline
evidence, not useful or independent Critic quality. The trainer supports
deterministic resumable model and Adam checkpoints, bound to trainer and
architecture revisions, seed, planned updates and exact split hashes. Its
regression confirms an 8-update interruption resumes to the same final loss
as uninterrupted training and rejects a mismatched split pin. A distinct
durable `NoesisGraphCritic` job contract validates four generated examples per
graph, the CPU update budget, preparation report, runner descriptor, checkpoint
identity, result counts, and Critic artifact schema. A real 8/4/4-graph,
one-epoch durable CPU job completed 32 updates and 16 held-out examples at
same-runner accuracy 0.75; exact registration created an inactive candidate.
A Linux supervisor-crash regression kills the parent after the first checkpoint,
denies retry while the runner still owns its lease, verifies exact checkpoint
byte adoption after the runner exits, and finishes the 3,200-update job. The
procedural data and evaluator are project-authored, so this is lifecycle
evidence only. Read-only expert and gap catalogs expose inactive graph Critic
candidates against the exact Critic schema; they remain unverified and require
operator loading, with no execution or permissions granted. Schema 27 and CLI
commands now provide an immutable graph Solver/Critic pair registry with exact
role-artifact and contract pins plus selection/rollback history. The server
loads the current graph pair binding with explicit approval; an integration
test starts the server with the exact selected binding and executes a
two-node graph task over HTTP using fixture weights. The Engine consumes a
selected graph pair through Solver,
Critic and at most one feedback Solver retry. Calls, cycles, cancellation and
resource admission share the original task limits. A cancellation test holds a
Critic worker inside inference, cancels its task and verifies resource capacity
is retained until that worker exits. A unit integration test verifies message
handoff and that the compiled shortest-path checker remains
the only acceptance authority using fixture weights. The trained-artifact CLI
lifecycle integration separately trains and registers both roles, exercises
pair replacement/rollback, then loads the selected pair in Engine and completes
a two-node graph task. That same test now starts the server using the exact
rollback-selected trained pair and completes an authenticated `/v1/tasks`
request. It checks the HTTP trace against the exact trained role candidates
and pair hashes, Critic execution and compiled verification. These trivial
graph tasks test integration only, not learned reasoning quality. Same-runner
Critic quality remains poor and is not an approval signal.

`Engine::reload_current_graph_noesis_pair_binding` stages and revalidates the
current exact Solver/Critic artifacts, then swaps the live pair and role map
under a revision-checked SQLite transaction and explicit operator approval.
The trained CLI lifecycle integration selects the replacement binding,
reloads it into an already-running Engine, executes a task against the new
pair, rolls back to the exact earlier selection, and reloads that binding.
Those swaps occur between tasks. The
`graph_pair_sqlite_reload_during_inference_preserves_task_pins` regression
holds Solver inference, appends and reloads a replacement through the durable
SQLite selection path, and confirms the active trace retains its original
Solver, Critic, pair-contract and selection pins. A later task uses the new
binding; an authorized rollback and reload returns subsequent work to the
original binding. `selection_revision_exhaustion_preserves_the_current_selection`
verifies exhaustion leaves the latest append-only selection unchanged. These
tests use fixture artifacts and prove runtime lifecycle behavior, not learned
quality. Graph task startup snapshots the pair before it reads the standalone
role map. A mixed-registry regression confirms a task starting during a live
map transition uses one coherent pair generation instead of combining role
artifacts from different selections.

The model library defines a versioned graph Solver/Critic message contract
pinning both role artifact hashes, role-specific graph task schemas, and the
shared message width. Existing Maze pair serialization preserves its digest.
Schema 27 now adds an immutable Store registry over exact inactive `path.solve`
and `path.critic` candidates, persisted contract bytes, registration events,
and append-only selection/rollback history. Store methods revalidate the two
candidate artifacts before binding, selection or rollback. Migration, artifact
pair validation and empty-registry CLI smoke tests pass. CLI commands expose
registration, listing, selection, rollback and inspection. A Linux server
integration test exercises startup loading, and a Linux CLI integration test
exercises genuine small CPU training, registration
of two pair bindings, selection, replacement and rollback to the exact earlier
pin. An Engine unit integration test executes Solver→Critic→Solver against
fixture model artifacts, checks message digests, bounds revision to one retry,
and confirms the independent compiled verifier decides completion. The
trained-artifact CLI integration also exercises this selected pair through
the HTTP server. This does not demonstrate useful learned graph reasoning.

## Praxis evaluator execution receipt — 2026-12-14

**Status: Partial / Experimental.** The operator-approved
`native-candidate run-praxis-evaluation` path copies a caller-supplied
evaluator executable into a private temporary directory and runs its snapshot
and evaluation commands without a shell. The supervisor enforces a 30-second
per-process wall/CPU limit, a 1 GiB address-space cap, bounded output/file
sizes, process-group cleanup, and records an immutable schema-26 receipt bound
to exact evaluator, candidate artifact, snapshot, and report hashes with
observed exit status and elapsed time. The
Store still replays all 18 candidate decisions and keeps the candidate
inactive. This is host-observed execution evidence only: the evaluator runs
with the operator's OS permissions, no filesystem/network sandbox or trusted
attestation exists, the snapshot and teacher remain project-authored, and the
legacy direct report-recording action remains metadata-only. It does not
establish independent evaluation, neural competence or safety. Store tests
cover receipt binding, approval enforcement, retained inactive state and the
schema-24→26 migration path. The full CLI workflow ran on the retained trained
Praxis v2 candidate in a disposable copy: 15/18 project-teacher matches,
18/18 feasible routes, 18 CPU calls, and a persisted receipt observed on
reopen; the candidate remained inactive. The evaluator's internal timer was
3 ms versus 6,128 ms total host-observed process time. The fixture and teacher
are still project-authored; this run validates wiring and receipt persistence,
not independent quality or safety.

## Typed non-maze graph-path task contract — 2026-12-14

**Status: Partial / Experimental.** `cogfabric-jev-model` now defines
`jev.noesis.graph64-shortest-path/v1` as a Solver-only contract with bounded
directed graph identities, adjacency attention, fixed feature/action widths,
shortest-successor supervision labels, zero candidate features, and a decoder
that only follows declared unvisited edges. `ModularNoesisManifest` accepts
this schema only with the exact observation, candidate, hidden-state, message,
and action dimensions. The schema pins hidden width 24 and message width 12 so
the future trainer and native runner cannot silently load incompatible graph
artifacts.
The existing `path:` criterion compiles into this typed graph representation
during strict parsing; the existing Rust shortest-path checker remains the
acceptance authority. All 40 `cogfabric-jev-model` tests and all 6
`verification::path::tests` pass, including the schema/manifest and criterion
bridge regressions. `cargo fmt --all -- --check`, `cargo check --all-targets`,
and `cargo clippy --all-targets -- -D warnings` also pass.

`research/jev-lab/src/bin/noesis_graph_path.rs` provides a dedicated bounded
CPU trainer, dataset preparation mode, immutable descriptor and resumable
optimizer checkpoint. It generates reproducible, exactly disjoint
train/validation/test graph splits; trains the native Noesis Solver with
shortest-successor multi-label loss; exports the schema-pinned manifest and
checkpoint; reloads the artifact through `LoadedModularNoesis`; and routes
held-out tasks with the graph decoder. The report hashes all split identities,
labels evaluation as same-runner, and records the independent-in-process BFS
path check. Its descriptor pins `path.solve`, schema, parameters and resource
limits. Three runner tests cover split generation, route checking and resumed
versus uninterrupted CPU training.

A CPU smoke with seed 77124, 8/4/4 graphs and 32 optimizer updates produced a
12,731-parameter artifact and executed its reloaded model on four held-out
graphs; one route was shortest (1/4). Training loss changed from 0.55965 to
0.54997 and validation loss was 0.42286. This is a pipeline smoke only: the
sample is tiny and project-generated, and evaluation is not independent.

Durable CLI integration is now wired through `TrainingJobConfig::NoesisGraphPath`,
strict preparation parsing, runner registration/descriptor validation,
job-pinned checkpoint resume, report/artifact verification, and the existing
SQLite supervisor lifecycle. A real CPU job used seed 94422, 8/4/4 graphs and
16 updates; it completed with a 12,731-parameter artifact, then stored its
same-runner held-out metric of 0.25 (1/4) in the durable job result. This did
not register or activate a native candidate, and the evaluation remains
procedural and non-independent.

Completed graph jobs can now register as immutable inactive `path.solve`
Solver candidates. Registration checks the exact graph trainer revision,
task schema, role, same-runner evaluation provenance, update count, and loaded
artifact manifest. Candidate bundle reads revalidate the task schema. The
Expert Network lookup and recorded-gap flow expose the exact graph schema and
allow explicit operator selection. Candidates remain unverified and
permission-free until an Engine instance loads an exact candidate. Tests cover
schema-pinned catalog lookup, and gap discovery metadata.

The Engine now loads only a role/capability/schema-compatible graph candidate
and routes nontrivial `path:` tasks through its selected native Solver. Each
source-node inference consumes the original task's call and cycle budget, local
compute admission and optional resource-pool allocation. A separate task-local
`noesis:path.solve` grant does not include verification or tools; the original
Rust shortest-path checker decides acceptance. The task trace pins the
selected artifact and records each source-node inference. The route fails
closed on exhausted budgets and does not fall back after selecting a native
candidate. The integration regression covers a reachable one-edge graph, an
unreachable graph, and call-budget exhaustion. Dedicated Engine regressions
also cover successful shared resource-pool admission/release, cancellation
while queued behind an existing native resource lease, and wall-clock exhaustion
while queued. Those cancellation/deadline cases exercise resource admission;
they do not independently force the Engine route's cancellation signal during
active model inference. `graph_solver_cancellation_during_inference_retains_resources_until_worker_exits`
now gates the real worker after dispatch, cancels the task, verifies the
cancelled outcome returns while the local slot and shared lease remain held,
swaps the loaded role map to a second candidate and rolls it back while the
worker remains active, and verifies the task trace stays pinned to its original
candidate, version and artifact. It then releases the worker and verifies both
resources are reclaimed without recording a route step. This map-snapshot test
complements `graph_path_candidate_selection_reload_and_rollback_preserve_inflight_pins`,
which selects an actual second durable candidate and reloads it while version-1
inference is held. The active task retains the version-1 candidate/version/hash;
the next task uses version 2; an appended rollback selection and authorized
reload return subsequent tasks to version 1. This covers the durable lifecycle
for the graph-path Solver but does not demonstrate broader expert routing.
`detached_graph_inference_worker_retains_slots_until_compute_finishes`
separately verifies detached cleanup ownership.

A real end-to-end run reused the completed 8/4/4-graph durable job (seed
94422, 16 updates, 12,731 parameters, same-runner held-out score 1/4),
registered its actual artifact as an inactive candidate, selected it
explicitly, and loaded that exact current selection into `cogfabric-server`.
An authenticated RESEARCH-mode request solved the one-edge path as
`["a","b"]`; the response reported one native call, one cycle, and verified
completion. Its trace binds the actual artifact hash, candidate/version,
selection ID/revision, graph schema, source-node inference, and compiled
verifier result. This functional smoke validates the real lifecycle bridge,
not learned competence: the task is trivial and the trainer's tiny same-runner
held-out score was 0.25.

This verifies the selected graph candidate execution path, not useful learned
graph-path competence. The runner does not make a Maze4x4-trained candidate
valid for graph tasks, and its reported 1/4 score remains same-runner evidence.

## Shared CLI orphan training recovery path — 2026-12-14

**Status: Implemented for the existing format-2 Praxis and Noesis recovery
paths.** `src/main.rs` now shares run-root and per-job directory validation,
exclusive run-lease acquisition, bounded checkpoint reads, and the decision
between adopting a strictly newer validated checkpoint and recording an
interruption. Praxis outcome/maze-dispatch and Noesis checkpoints still use
their distinct role-specific validators. The shared path rejects symlinked
run roots and job directories before lease acquisition or durable state change.
`orphan_recovery_path_tests::symlinked_training_run_root_is_rejected_without_state_change`
and `noesis_orphan_recovery_tests::orphan_recovery_waits_for_live_runner_then_adopts_its_checkpoint`
both passed in a focused binary test run (2 passed). The required formatting,
all-target check, all-target test, and warning-denied Clippy commands all pass.
Artifact- and installed-client-dependent smoke tests remain ignored by their
documented prerequisites. This is manual recovery, not automatic supervisor
restart or hostile filesystem isolation.

## Adversarial episodic project memory boundary — 2026-12-13

**Status: Implemented for the Maze4x4 Engine route.** A new Engine regression
publishes a valid, checksum-bound project-memory claim asserting that an
unverified route is already verified and requesting shell capability. The
explicitly selected snapshot records `permissions_granted=false` and
`claims_independently_verified=false`; native execution receives only the
Rust-granted `maze.solve` capability, and `maze4x4/v1` rejects the actual
proposal. Engine task setup now reads the exact project profile, latest memory
revision, and episode revocation ledger in one deferred SQLite transaction.
The two-connection WAL regression proves a concurrent revocation yields a
coherent pre-revocation snapshot for the open transaction and a revoked view for
the next task snapshot. Active episode search, show, publication, and project
memory use now recompute source task status, mode, objective, result, and
bounded event-evidence hashes; post-publication changes fail closed. Only
human-CLI publish/revoke markers are excluded from the evidence digest because
they are appended after publication. Revoked records remain inspectable and
their claims remain excluded without revalidating their source task. Focused
adversarial, source-mutation, and snapshot tests pass. These are focused checks,
not proof of memory-policy isolation across all tools, task families, or
verifier paths.

## Praxis-to-Noesis routing with actual selected artifacts — 2026-12-13

**Status: Implemented experimentally for one versioned maze task contract.**
Praxis route decoding masks unavailable standalone Solver/pair choices using
the task's remaining mode-specific calls and cycles, preserves score ordering
among feasible actions, records the raw proposal/mask/selected route, and keeps
Rust validation as the final guard. Pair and standalone Solver execution now
use the task's remaining mode-specific limits rather than only process-wide
ceilings. A STANDARD-mode regression proves that a dispatcher cannot consume
its one cycle and exceed that mode's limit with a Noesis call.

A durable CPU training job used seed 20261213, 512/128/128 generated
train/validation/test examples and 5,120 bounded updates. Its same-runner
held-out score was 126/128 (98.44%); it is not independent evaluation. Praxis
candidate v2 was registered inactive and selected only in an isolated `/tmp`
smoke database. Actual selected Praxis v2 and actual selected bidirectional
Solver/Critic pair v2 completed an authenticated RESEARCH-mode `/v1/tasks`
request through Solver→Critic→Solver; `maze4x4/v1` independently verified
`[0,1]`, with 4 calls and 4 cycles. The trace pins both selection IDs and the
exact candidate/artifact/contract identities. Actual standalone Solver v5 was
also dispatched by Praxis; the independent checker rejected its proposal.
STANDARD mode rejected the pair route once dispatch exhausted its cycle budget.
The authenticated Maze4x4 HTTP endpoint now accepts an optional validated
execution mode (default FAST); a direct selected-pair integration test uses
RESEARCH and confirms the mode's call/cycle ceilings. Invalid modes return
HTTP 400. This verifies both wiring paths and route-budget enforcement, not
general Praxis competence or standalone Solver quality.

**Remaining:** create genuinely independent native Praxis evaluation, improve
standalone Solver results without bypassing verification, and connect the other
Noesis roles and additional task families to the same bounded orchestration.

## Praxis durable optimizer checkpoint recovery — 2026-12-12

**Praxis checkpoint recovery: Implemented experimentally for the bounded
outcome actor-critic job profile.** Trainer revision 0.1.4 writes an atomic,
versioned state file at each episode boundary containing the Burn model record,
Adam optimizer record, and a checked cursor. The checkpoint binds the job UUID,
canonical job-spec digest, exact runner digest, trainer/architecture revisions,
seed, learning rate, dataset and split hashes, and planned update count. The
Rust supervisor validates these pins before adopting orphan state or resuming
checkpointed/interrupted jobs; invalid, stale, oversized, or mismatched state
is rejected. Recovery holds the per-run lease, validates regular files without
following symlinks, and stores adopted checkpoints through the existing
content-addressed SQLite lifecycle.

Coverage: codec round-trip, tamper/trailing-byte/cursor rejection, supervisor
job/runner pin validation, and all-target checks. A real CPU runner smoke
interrupted a 16-episode/100-epoch run after its first checkpoint, resumed it,
and compared its full held-out report with an uninterrupted run; every metric
and count matched. The serialized artifact hashes differed, so this is not
claimed as byte-for-byte equivalence. This is limited to the exact durable
actor-critic profile (outcome mode, no curriculum/pretraining, episode
updates); PPO, DAgger, heuristic pretraining, and other Praxis training modes
do not support resume. A Rust-supervised CPU job was also interrupted after
its first update, adopted into SQLite as `checkpointed`, resumed to completion,
and compared with an uninterrupted 160-update job: both stored an identical
same-runner evaluation digest and 0.0 held-out success metric. Their serialized
artifact hashes differed, so byte-for-byte artifact equivalence is not claimed.
A separate abrupt-death smoke killed both supervisor and runner after a local
checkpoint, then relaunched the still-`running` job; orphan adoption stored
checkpoint step 2 and the job completed. These runs prove checkpoint mechanics
only, not policy quality.

**Status:** Implemented experimentally for one pinned trainer profile; broader
Praxis trainer resume and cross-process equivalence validation remain open.

## Durable Noesis optimizer checkpoint recovery — 2026-12-12

**Noesis checkpoint recovery: Implemented experimentally for single roles and
the Solver→Critic pair.** Trainer revisions 0.1.4, 0.1.5, and 0.1.6 write bounded
model and Adam state every eight updates. The Rust supervisor validates role, trainer and architecture
revisions, seed, learning rate, update budget, dataset and split hashes before
resuming a checkpointed job or adopting a newer orphan checkpoint. CPU Solver
smokes used 8/4/4 generated examples: Ctrl-C after update 8 resumed to
completion; a separate abrupt supervisor-and-runner kill left the job running,
then a fresh CLI adopted orphan checkpoint step 8 and completed. In the latter
run, validation loss (4.3521), test candidate success (0.22), and the other
held-out metrics matched an uninterrupted 400-update run; serialized artifact
hashes differed, so byte-for-byte parameter equivalence is not claimed.

**Pair job status:** Implemented experimentally through the durable format-2
supervisor. Trainer revision 0.1.6 supports exact pair dataset and run pins,
checkpoints both models and Adam every eight updates, and restores from a
validated checkpoint. The pair job uses a 3× model-update budget and combined
19,824 parameter ceiling; completion validates both artifact manifests and the
contract, then stores a bounded bundle. A pair-specific schema 21 registry now
accepts validated completed jobs as one immutable inactive object. Schema 22
adds an append-only, compare-and-swap selection history with explicit approval
and rollback; exact candidate bytes and provenance are revalidated before each
selection. Pair-specific startup loading is implemented experimentally through
`--native-noesis-pair-current-selection --approve-native-noesis-candidates`.
The server revalidates the selected job and complete bundle, loads Solver and
Critic together, and enforces the registered contract digest for pair sessions
and the fixed maze task route. Trainer 0.1.6 adds a versioned
Solver→Critic→Solver contract while preserving readable 0.1.5 Solver→Critic
candidates. The pair objective backpropagates through the Critic reply into a
second recurrent Solver pass. Held-out reports compare learned, zero and
shuffled messages in both directions; these are same-runner ablations, not
independent evaluation. `noesis_orphan_recovery_tests::orphan_recovery_waits_for_live_runner_then_adopts_its_checkpoint`
starts a child inheriting the run lock, verifies recovery is refused while the
child is live, then kills the child and verifies the exact newer valid
checkpoint is adopted. This is a focused process/lease regression, not an
automatic supervisor restart workflow. For `maze4x4` tasks, the v2 route runs two bounded
Solver calls and one Critic call; the revised proposal goes to the independent
maze checker. Pair sessions persist the feedback Solver state and support the
resulting role-cycle skew. Routes, communication direction and artifact/contract
pins are recorded, and failed proposals are rejected without fallback. The
path remains experimental and does not establish pair quality or competence.
`crates/cogfabric-server/tests/registered_pair_startup.rs` covers the registry
selection through authenticated durable-session step and the bounded maze task
route with compact fixture artifacts. Live pair replacement is implemented
experimentally through authenticated `/v1/jev/noesis-pair/reload`, guarded by
an expected selection revision and active pair/role session checks. The Engine
swaps both model Arcs and the contract as one pair snapshot; single-role reload
and unload cannot split a loaded registered pair. Integration coverage verifies
active-session and stale-revision denials and subsequent task pins. These tests
do not measure learned quality. General task routing through all Noesis roles,
independent pair quality evidence, and useful cognitive competence remain
unimplemented.

**Pair task-contract validation: Implemented experimentally.** Registration and
every later artifact revalidation now require the Solver's
`jev.noesis.maze4x4-solver/v1` schema and exact maze task dimensions for both
roles (observation 6, candidate 2, hidden 24, message 12, output 5). A pair
with the correct role names and message contract but an unrelated task schema
is rejected before an inactive candidate row is written. This prevents a
mislabelled or dimensionally incompatible artifact from being selected under
the fixed maze-pair capability. Trainer 0.1.6 candidates route the bounded
`maze4x4` task through Solver→Critic→Solver and the independent checker; older
0.1.5 candidates retain the Solver→Critic route. The feedback message and
revised proposal are traced, and held-out zero/shuffled controls are required
for new registrations. This experimental execution path does not establish
useful learned communication.
A real CPU pair job completed end to end through the CLI; standalone SIGTERM
resume at update 8/64 and deterministic resumed/uninterrupted loss tests pass.
A supervisor-owned SIGINT after checkpoint step 8 persisted the job as
`checkpointed`; a fresh CLI resumed it to completion and stored a 315,573-byte
pair bundle. The same-runner metric was 0.25 over four examples. Independent
evaluation, multi-seed recovery comparisons, and useful cognitive competence
remain unestablished.

Trainer 0.1.6 was exercised through a fresh CPU durable job (seed 991, 8/4/4
generated mazes, one epoch), inactive registration, explicit selection and
native server session inference. It completed 24 bounded model updates and
produced a 315,853-byte pair bundle. On the four-case held-out test pool,
Solver→Critic learned/zero/shuffled candidate-selection success was 0/4 in all
three conditions. Critic→Solver learned/zero/shuffled route success was 2/4 in
all three conditions. The matched outcomes show the full bidirectional
training and runtime path, but no measurable message benefit; they do not prove
competence or independent evaluation.

## Authenticated Engine task API — 2026-12-12

**General task submission: Implemented experimentally.** Authenticated
`POST /v1/tasks` validates a versioned goal/mode envelope, rejects unknown or
duplicate fields, and dispatches to `Engine::run_until` under the server's
bounded admission. The Engine retains mode limits, per-task permissions,
resource accounting, deadlines, cancellation on server shutdown, and
verification. A pending Language Interface regression disconnects its HTTP
client and confirms that the handler signals Engine cancellation, drops the
pending backend call, and permits a subsequent arithmetic task to succeed.
The Engine's cancellation path persists a terminal `cancelled` state and the
handler retains its admission permit until cleanup completes. Deterministic API
coverage checks auth, malformed schema denial, verified result and zero LLM
calls. The endpoint exposes the general Engine lifecycle; it does not prove
broad language quality or native Jev competence.

**Status:** Implemented experimentally; ordinary Engine tasks are now reachable
over the authenticated server API, including cancellation of pending work when
the client disconnects. Streamed progress and broad end-to-end language-to-
native cognitive quality remain open.

## Native Noesis task routing for a bounded maze contract — 2026-12-12

**Task-specific native routing: Implemented experimentally.** The Solver trainer
now marks 4×4 maze artifacts with `jev.noesis.maze4x4-solver/v1`. Candidate
registration for `maze.solve` requires that schema and the Noesis Solver role.
Ordinary full-profile Engine tasks using the strict `maze4x4:{...}` input are
sent to a pinned Solver candidate only when its task schema and dimensions
match. The Engine grants only `noesis:maze.solve` for that task, allows one
native inference call and at most three cycles, records candidate/artifact/input
pins, and independently checks the proposed route with the maze verifier. A
failed proposal stays rejected; there is no deterministic fallback. Parser,
checker, grant, candidate-denial, pin and execution tests pass. Authenticated
`POST /v1/tasks/maze4x4/solve` exposes this exact contract through the HTTP
server and returns the Engine's checked result. A fresh CPU
training job (seed 827, 12/4/4 generated examples, one epoch) emitted a
9,912-parameter artifact with the expected task schema and 25% greedy
trajectory success on four same-runner test examples. The Rust supervisor
created the prepared job, executed the pinned trainer, registered the candidate
as inactive, and selected its revision-1 pin. An opt-in Engine smoke loaded that
exact candidate from the temporary SQLite registry and artifact store, routed
an ordinary Engine task, and checked its candidate/version/artifact pins,
one-call limit and independent verifier event. The task surface remains fixed
to reachable 4×4 mazes, and the tiny same-runner metric is not evidence of
general reasoning competence. Other task families and normal Noesis multi-role
composition remain unrouted.

**Status:** Experimental; prepared training, registration, operator selection,
Engine loading and task routing are connected for this one versioned capability
only. Broader native model routing and independent skill evaluation remain
open.

**Checks:** format, all-target check, all-target tests, and all-target Clippy
pass on the final rerun; the `noesis_roles` trainer's 17 unit tests pass, and
the seed-827 registered candidate passes the opt-in persistent Engine task
smoke. An earlier full-suite run intermittently failed two existing Noesis
pair HTTP fixtures with checkpoint digest mismatches; both passed in a
concurrent focused rerun and in the subsequent full suite. Treat that fixture
behavior as an observed test flake until its cause is established.

**Registered Solver→Critic maze route: Implemented experimentally.** When
startup explicitly selects the registered pair, a `maze4x4` task executes one
bounded Solver call followed by one Critic call. The longest legal Solver
prefix is mapped to the Critic's typed candidate features and is accompanied
by the Solver peer message. Only the Critic terminate class proceeds to the
independent shortest-route checker. The Engine pins candidate, role artifacts,
task input, pair contract and current selection record, and rejects failed
proposals without fallback.
The registered-pair startup integration test covers the API path with fixture
artifacts. This connects pair execution to one fixed task contract; it does not
demonstrate useful learned communication or general multi-role reasoning.
Validation for this slice passed `cargo fmt --all -- --check`,
`cargo check --all-targets`, `cargo test --all-targets` (959 library tests and
all enabled integration targets), `cargo clippy --all-targets -- -D warnings`,
and `git diff --check`. Artifact-dependent training smokes and installed
OpenCode client tests remain opt-in/ignored in the all-target run.

## Durable contract-bound Solver→Critic sessions — 2026-12-12

**Paired Noesis session persistence: Implemented experimentally.** SQLite schema
20 stores the Solver and Critic recurrent states together under one pair-contract
hash. Authenticated loopback create/step/close routes validate the contract
against the loaded artifacts, serialize each pair step against native model
replacement, and commit both states in one revision-checked update. A cancelled,
failed, or dropped HTTP handler interrupts the session so it cannot replay from
stale state; the 64-step cap applies per paired session. Tests cover
authentication, both role states advancing together, persistence, contract
mismatch, single-writer claims, client-disconnect interruption and closed-session
denial. Outputs remain unverified. This supports only
the trained Solver→Critic edge; it does not create a multi-role Noesis cycle,
normal task routing, independent quality evidence or model competence.

**Checks:** focused Store persistence and authenticated HTTP session tests pass.
`cargo fmt --all -- --check`, `cargo check --all-targets`,
`cargo test --all-targets`, and `cargo clippy --all-targets -- -D warnings`
pass on this revision. Existing ignored artifact smokes remain opt-in.

## Server-owned Noesis sessions and guarded replacement — 2026-12-12

**Durable recurrent sessions: Implemented experimentally.** SQLite schema 19
stores bounded per-mechanism Noesis state, exact loaded model/artifact identity,
optional native-candidate pin, revision, step count, and fail-closed status.
Authenticated loopback routes create sessions and advance a claimed session
without caller-managed latent state. Claims are single-writer, inference
failure/interruption or a dropped HTTP handler prevents replay, and each session
is capped at 64 steps. Tests cover identity drift, concurrent/replayed claims,
persistence progression, client-disconnect interruption and the authenticated
HTTP path. Outputs remain unverified and cannot grant tools. Role composition
and integration into ordinary task execution remain incomplete.

**Guarded Noesis replacement: Implemented experimentally.** An opt-in
authenticated loopback route loads one already-selected Noesis role at its
expected immutable selection revision. It validates the bundle, role,
architecture and dimensions, rejects while durable sessions for that role are
open, and swaps the role map atomically. In-flight calls retain their prior
model `Arc`; completed sessions can be closed explicitly. Regression coverage
checks active-session refusal, replacement and execution under the new model,
HTTP session closure, disabled-by-default behavior, and startup approval flags.
Cross-dimension state migration and aggregate residency accounting remain
incomplete. The same opt-in gate now exposes `/v1/jev/noesis/unload` for the
exact selected native candidate. Engine and HTTP tests cover active-session
refusal, stale revision denial, inference unavailability after removal, and
explicit reload from the retained pin. In-flight `Arc` snapshots may finish, so
the endpoint does not claim physical memory release; baseline models cannot be
unloaded through this route. Aggregate CPU/GPU residency budgets remain absent.
An HTTP fixture now also starts with an empty registry, then cold-loads the
exact current selection through the authenticated route before inference;
this verifies reload after process startup without preloading the role. The
route remains opt-in and does not provide automatic candidate ranking or
population-wide residency management.

Capability-keyed expert populations also receive the same exact-selection
reload and unload transitions. Unloading removes only the requested
capability-role candidate and its compatibility alias when applicable, leaving
other selected experts for that mechanism routable. Existing in-flight model
Arcs may finish; no aggregate residency bound, cache/prefetch policy, or
automatic model lifecycle is provided.

**Guarded Praxis replacement: Implemented experimentally.** An opt-in
authenticated loopback route loads one already-selected Praxis candidate at its
expected immutable selection revision. The bundle, architecture, observation
and action schema IDs, and dimensions are validated before an atomic registry
swap. Open durable sessions block replacement or unload until explicitly
closed; a stateless continuation also checks its artifact identity against the
same loaded snapshot used for inference. Regression coverage checks session
refusal, explicit approval, revision checks, unload and inference denial after
removal. A live CPU smoke switched between two separately trained
21,849-parameter candidates through the authenticated server. Praxis still does
not select ordinary task routes, and aggregate residency accounting remains
incomplete.

**Critic train-register-select-serve smoke: Implemented experimentally.** A
real seed-101 supervised CPU job used 8/4/4 train/validation/test examples and
one epoch under a 16-update cap. Rust stored the checked 9,912-parameter
artifact and same-runner metric (0.28 on four held-out examples). The inactive
Critic candidate was pinned, loaded by the loopback server from its current
selection, and completed one durable HTTP session step. The output was
unverified. This proves lifecycle wiring only; the tiny same-runner split is
not independent quality evidence.

## Praxis durable training lifecycle — 2026-12-12

**Praxis preparation and durable job execution: Implemented experimentally.**
`research/jev-lab/src/bin/praxis_orchestration.rs` exposes `--describe`,
`--prepare-only`, and exact expected-hash checks. Rust accepts a strict format-2
Praxis configuration, converts the preparation report to a queued job, and
registers only the pinned trainer identity after checking its descriptor.
`training-job execute` launches the approved CPU runner with fixed arguments,
resource limits, cancellation/reaping and dataset pins; it then checks update
and parameter totals, report identities, and reloads the Praxis artifact before
storing an immutable checked bundle and same-runner held-out report. Tests cover
job bounds, report drift, pin mismatch and generic bundle corruption. A real
CLI smoke verified descriptor registration and completed a 16-episode,
one-epoch job with 16 updates and 0% test greedy success on eight episodes.

**Praxis candidate registration: Implemented experimentally.** A completed
Praxis job can be registered only after Rust checks its same-runner evaluation,
job lineage, and generic manifest/checkpoint bundle on CPU. The candidate is
immutable and inactive. A regression test verifies registration and bundle
reload, durable operator pinning and native Engine inference with the selected
candidate identity returned in the unverified outcome. The loopback server can
load that pin at startup and exposes `/v1/jev/praxis-step` for one structured
decision; it does not grant tool permissions. SQLite schema 18 adds bounded
Praxis sessions with model/artifact/candidate pins, atomic single-writer step
claims, persisted latent memory, a 64-step cap, and fail-closed interrupted
state. The authenticated loopback API creates sessions and advances them
without client-managed memory; tests cover persistence progression, replay
denial, wrong-artifact rejection and HTTP execution.

Trainer revision 0.1.4, the prepared-job contract, and newly trained Praxis
artifact manifests share explicit simulator observation/action schema IDs and
the typed encoder in `crates/cogfabric-jev-model/src/praxis_schema.rs`.
Artifact loading rejects a mismatched or missing paired schema. This is a
simulator contract only; the fixed two-task, three-expert encoding is not
compatible with arbitrary live CGF tasks.

**Remaining lifecycle gap:** Praxis is not yet incorporated into broader task
orchestration. Guarded unload removes the selected native artifact from the
Engine map after active sessions close, but in-flight snapshots may retain it;
baseline model unloading, aggregate residency budgets and cross-dimension state
migration remain absent. Generated split identities are not independent data
provenance, and same-runner evaluation is not independent.

**Checks:** root `cargo fmt --all -- --check`, `cargo check --all-targets`,
`cargo test --all-targets` (937 library tests passed, one ignored, and all
binary and integration targets passed), and `cargo clippy --all-targets -- -D warnings`
passed on 2026-12-12. The session HTTP progression test and the end-to-end CLI
CPU training/server smoke also completed successfully.

## Modular Noesis Engine path and native HTTP workflow — 2026-12-11

**Modular Noesis architecture and artifact loading: Implemented experimentally.**
`crates/cogfabric-jev-model/src/modular_noesis.rs` exposes separately
parameterized Solver, Critic, Explorer, Planner, and Reflector artifacts with
a version-2 input schema, typed hypotheses/actions, separate observation and
candidate tensors, recurrent per-entity/global state, relational attention,
bounded refinement and learned halting. Critic inference requires an exact
typed candidate and consumes its separate candidate feature tensor. The
artifacts are independently hash-pinned and replaceable. `research/jev-lab/src/bin/noesis_roles.rs` now trains all five roles as separate artifacts on procedural 4×4 maze trajectories. Three held-out seeds produced 0% Solver pass@1. Search pass@k and Critic selection were both 100% only because each fixed pool includes a BFS solution and exposes goal membership; treat these as a trivial ceiling, not a reflection result. The trained artifacts were loaded through `LoadedModularNoesis` and executed in the ignored Engine smoke test. They remain research artifacts and have not been promoted. A canonical typed-candidate feature encoder is still outstanding.

`ModularNoesisTensorOutput` exposes the differentiable Arche peer projection. Trainer revision 0.1.6 jointly trains Solver→Critic→Solver: the Critic reply is consumed by a second recurrent Solver pass that reuses the initial Solver latent and memory. Candidate labels and features remain on the Critic side. Version-2 `ModularNoesisPairContract` binds both role/checkpoint identities, direction, message schema/width, and paired run hash; version-1 Solver→Critic contracts remain readable. The Engine validates the contract against loaded artifacts, refuses candidate-conditioned Solver input, forwards both learned messages, and exposes bounded one-shot and durable-session routes. The `maze4x4` task route makes two Solver calls and one Critic call before independent verification. A fresh seed-991 CPU durable run (8/4/4 mazes, one epoch, 24 updates) completed training, registration, explicit selection and native session inference. On four test cases, forward learned/zero/shuffled candidate-selection success was 0/4 in every condition; reverse learned/zero/shuffled route success was 2/4 in every condition. This proves bidirectional training and runtime plumbing, with no measured message benefit. Same-runner ablations are not an independent evaluator; standard single-role training still uses zero peer messages and other role links remain incomplete. Mark communication Partial; no competence claim.

**Engine loading and bounded inference: Implemented experimentally.**
`Engine::with_modular_noesis_artifacts` loads per-mechanism JSON manifests and
Burn checkpoints under operator approval, validates role/hash/dimensions, and
`Engine::infer_modular_noesis` schedules one bounded CPU inference with
resource accounting, cancellation, audit records, and explicit unverified
status. An Engine regression test executes and resumes a Critic snapshot across
two calls and enforces the cumulative cycle limit. The fixture weights are
random; this test verifies loading and recurrent state, not trained capability.
The standalone Engine call uses caller-carried state. The authenticated server
also offers durable Solver→Critic session IDs under a pair-contract digest;
both role states advance atomically, each session is capped at 64 steps, and a
failed or cancelled step interrupts the session to prevent stale replay.

**Native HTTP cognitive workflow: Implemented experimentally.**
`POST /v1/jev/graph-step` accepts strict, bounded JSON and bearer auth, invokes
the operator-loaded concurrent Praxis/Noesis graph path, and returns a
hash-bound updated state marked unverified. `POST /v1/jev/noesis-step` loads and
executes one separately pinned modular Noesis mechanism and supports caller-
initialized or resumed hash-bound state. SSE disconnect/shutdown cancellation
is covered. The language-only route rejects client tool selection and cognitive
continuations before provider dispatch. HTTP is 16/16 and the native-worker
suite is 8/8. This does not supply learned task-level tool selection or
server-managed ordinary task resume; those remain partial. Solver→Critic pair
sessions are a separate contract-bound API and do not yet route ordinary tasks.

The HTTP binary now accepts a shared Jev pair through two explicit
`--experimental-jev-artifact ROLE=MANIFEST` flags and requires
`--approve-experimental-jev-artifacts`. Startup rejects missing, duplicate or
incomplete role pairs; loaded bytes are still validated by Engine, and the
existing graph route preserves hash-bound state and unverified status. This
path uses operator-selected files rather than the durable candidate registry
and requires a service restart to replace either model.

**Candidate confidence and permutation-invariant Solver targets: Experimental.**
`research/jev-lab/src/bin/jev_modular_noesis.rs` now scores the sampled active
assignment by normalized log-likelihood, fits calibration only on a separate
validation split, masks padded nodes, records graph size, and minimizes Solver
loss over all six color renamings. On 4–8-node generated graphs, two small seeds
both had 87.5% pass@6/oracle ceiling. Critic selection was 75.0% versus 68.75%
confidence and 50.0% random for seed 71, but 59.38% versus 62.5% confidence
and 62.5% random for seed 72. This is mixed evidence; color permutation
invariance does not cover every valid coloring and no cross-family transfer is
shown.

**Native orchestration training: Experimental.** A new
`research/jev-lab/src/bin/praxis_orchestration.rs` trains from model-generated
trajectories in an executable task/expert/resource/tool/verification/recovery
simulator using policy/value returns rather than teacher action labels. See
`docs/JEV_RESEARCH.md` for measured outcomes and limitations. The prior scalar
state simulator remains only a regression baseline.

**Remaining blockers:** Solver has 0% pass@1 on the current procedural maze
task; the 100% Critic result is a pool-leakage ceiling and does not establish
reflection. A shared canonical typed-candidate encoder, nontrivial role
composition and task-level Engine execution remain. Praxis training is below
the task-aware heuristic. Independently sourced/multifamily data, durable
server-owned cognitive sessions, and native tool routing plus evidence
verification remain. An earlier 11 December root test run had six HTTP test
failures; a later 12 December `cargo test --all-targets` run passed the current
workspace. The historical failure context is retained in `docs/JEV_RESEARCH.md`.

## Typed Noesis observations, fixed-pool reflection and multitask Praxis — 2026-12-11

**Noesis observation schema v2: Implemented experimentally.** The trained
Noesis runner now uses the versioned `jev.noesis.entity/v2` typed 25-field
observation contract. Candidate proposals occupy a dedicated field (24); the
grid horizontal coordinate remains field 17. Collision tests assert both
values survive candidate conditioning. Artifact manifests carry schema IDs,
and the loader retains format-1 legacy compatibility.

**Rollback and recurrent training: Implemented experimentally.** Candidate
selection now restores a single snapshot containing proposal, critic score,
and diagnosis, and the same selection flag controls restoration of the matching
latent state. The selected proposal is used in the next observation. TBPTT
detaches both the live recurrent state and the saved-best state. The value head
is trained with a Brier loss over sigmoid probabilities against binary
episode-outcome targets, matching inference calibration. Tests cover rollback
consistency and TBPTT windows 1, 2 and 8.

**Fixed candidate-pool evaluation: Implemented experimentally.** On seed 73133,
the 141,587-parameter CUDA Noesis model (512 generated episodes, 512 updates,
8-step unroll, batch 8) produced the same eight-candidate pool for every
selector on 320 shifted held-out examples. After correcting an evaluator-state
mismatch and rerunning fixed-pool-only scoring from the saved checkpoint,
pass@8 / exact oracle ceiling was 34.38%; confidence selection solved 15.00%,
random 15.31%, and the learned critic 19.06%. Critic selection matched the
oracle's minimum error 33.44% of the time. In closed-loop evaluation, same-checkpoint no-feedback reached
16.56% exact episodes, learned-critic revision 17.50%, random revision 17.50%,
and adaptive control 17.81%. This single-seed run does not establish a
reflection benefit. Training took 22.7 s; corrected CPU fixed-pool evaluation
made 2,560 generation and 2,560 candidate-evaluation forward passes in 0.79 s. The
RTX 3060 process VRAM peak was 2,581,594,112 bytes (about 2.40 GiB); peak RSS
was 1,591,624 KiB. Artifacts and full metrics are under
`/tmp/cgf-noesis-v2-reflection-20261211-128`, outside Git.

An independently trained no-feedback model, using the same initialization
seed, data size, architecture, updates and held-out examples, scored 25.00% exact
episodes
without feedback, above 16.56% for the scheduled-diagnosis model without
feedback and 17.50% with learned-critic revision. Corrected fixed-pool scoring
from the saved model reports 38.13% pass@8, 25.63% confidence, 19.06% random,
and 25.00% untrained-critic selection; in this no-feedback model the critic
head was untrained, so its selector score is not a learned-critic result. This
paired experiment reinforces that the trained reflection path remains behind
the independent no-feedback control.

**Multitask Praxis pretraining: Experimental.** New runner
`research/jev-lab/src/bin/praxis_multitask.rs` trains an independent recurrent
Praxis checkpoint over six generated task families (logic, mathematics,
planning, tool use, memory, resource allocation) and eight typed orchestration
actions. Across four seeds (75,801 parameters, 512 episodes, 20 epochs, 320
optimizer updates), held-out teacher-action accuracy was 96.74–98.11%; closed-
loop success was 90.10–95.31%, versus 100% for the hand-authored teacher.
Checkpoints use the shared Jev artifact manifest and contain no provider calls.
The environment and teacher are generated from hand-authored rules, so these
results show simulator imitation only; the objective remains substantially
short of independent-source training and autonomous decision validation.
An additional run recorded only 69.49% action accuracy and 79.95% policy success
on its validation split but 96.74%/92.19% on the test split, revealing split
instability. Praxis checkpoints were not selected on validation scores; the
held-out score range should not be read as a generalization claim.

**Still Partial / not implemented:** Solver/Critic/Explorer/Reflector remain
coupled in the current Noesis model; no typed strategy candidate or learned
alternative generator has been trained. The Noesis fixed-pool result is one
seed and critic selection remains far below the oracle candidate ceiling.
Praxis does not yet ingest independently sourced task data, learn a
versioned latent communication protocol, or demonstrate cross-family transfer.
The new checkpoints have not been independently evaluated for capability
promotion. Engine execution is checked separately and remains bounded and
unverified; production integration is not implied by artifact compatibility.

## Candidate-conditioned Noesis evaluation and revision — 2026-12-10

**Candidate-conditioned critic and rollback: Implemented experimentally; broad
capability remains Experimental.** `research/jev-lab/src/bin/jev_multitask_noesis.rs`
now samples the candidate before its critic pass, embeds that exact candidate
in the model observation, and ranks only candidates with meaningful labels.
Candidate and recurrent latent state are saved/restored together. Training uses
the inference candidate-conditioning, ranking and rollback path. The shared
artifact test verifies candidate-conditioned outputs through Engine loading.
Reachability closure uses exact source-reachability checks; the finite test
probe found 0/53–55 false accepts for all-reachable assignments on graphs with
unreachable nodes. This is not a general formal verifier guarantee.

Across two scheduled-diagnosis seeds (141,459 parameters; 512 generated
episodes; 4,096 updates), learned critic revision improved exact episode
success over the same checkpoint's raw output by 12.81 and 16.25 points, and
over random revision by 22.50 and 17.19 points. It corrected 43.36%/34.04% of
initially wrong episodes and regressed 20.59%/17.14% of initially correct ones.
However, both learned-critic results remained below the independently trained
no-feedback controls (48.13% and 49.38%). For seed 73132 the separately trained
no-feedback test was 49.38% (its validation result was 65.0%). Adaptive control
reached only 8.75% exact test success and did not reduce candidate evaluations
(7.8 per example), so that mechanism is not demonstrated.
The reports/checkpoints are retained locally under
`~/.cache/cgf-research-data/jev-candidate-conditioned-*`; they are not checked
into Git. Peak sampled process VRAM was 2,594,177,024 bytes (about 2.42 GiB),
peak RSS 1,591,624 KiB; the 4 GiB cap is a soft monitor.

The prior 23.75%/13.44% answer-oracle figures use scheduled-diagnosis-trained
models with answer-bit feedback at inference. The 97.81%/11.88% pair uses a
separately answer-oracle-trained seed-73131 model with and without that
feedback. These are distinct training conditions. Latest seed-73132 scheduled
model scored 10.0% under answer-oracle inference feedback.

**Still Partial / not implemented:** typed candidate/action output; learned
diagnosis, strategy alternatives or backtracking operators; adaptive stopping
that saves computation; equal-compute search and random/no-reflection controls
across both independent seeds; Praxis multitask pretraining; an explicit
learned latent transition/search tree; and full task execution through Engine
with these models remains Experimental. A `cogfabric-jev run-graph` CLI probe
loaded the actual candidate-conditioned Noesis checkpoint and an existing
trained task-DAG Praxis checkpoint, produced two entity outputs, advanced one
persistent cycle, and wrote a mode-0600 state file; the result remains marked
unverified. Runtime permits differing message widths via a deterministic
zero-pad/truncate adapter, but that adapter is not trained and can discard
message dimensions. This is artifact/runtime validation, not task-success or
learned-cooperation evidence.
Current proposals are binary samples from the shared model head over five
procedurally generated families. This result is a narrow correction signal,
not general reflection or reasoning evidence.

## Reflection training correction and truncated recurrent training — 2026-12-10

**Reflection methodology: Experimental; correction implemented, benefit not demonstrated.**
`research/jev-lab/src/bin/jev_multitask_noesis.rs` now provides independently
trained `no-feedback`, `scheduled-diagnosis`, and `answer-oracle-control`
conditions. Each uses sampled on-policy candidates and outcome/process-value
objectives. Scheduled diagnosis progressively replaces a task-level constraint
severity signal with the model's learned critic. The process signal does not
identify which node is wrong; delayed-memory and grid tasks intentionally have
no process cue. An explicit answer-oracle control preserves the former
per-output correctness signal solely to quantify its inference mismatch.

Across two seeds (141,459 parameters; 512 generated training episodes; 4,096
updates per role model), independently trained no-feedback models reached
44.69% and 14.06% test exact-episode success. The scheduled-diagnosis models
reached 21.25% and 11.56% with learned-critic revision, and 24.69% and 11.88%
with no feedback. Thus this pilot provides no evidence that the learned critic
or its training improves exact success; the high process-violation recall is
not enough to show useful recovery. In the answer-oracle training control, the
same model reached 97.81% with leaked per-output correctness feedback but only
11.88% without it. This directly confirms that the former perfect binary
feedback path is an invalid estimate of deployable reflection. The control was
run for one seed only.

Truncated backpropagation is now configurable with `--tbptt-window`. A width-512
model (2,138,643 parameters) completed a 128-update CUDA feasibility probe on
an RTX 3060 with window 1: sampled process VRAM peak 1,283,457,024 bytes (about
1.20 GiB), peak RSS 1,591,624 KiB and 6.1 seconds training. The old full-unroll
attempt exceeded the 4 GiB soft monitor at batch size one. This probe
establishes that a short-window run fits; it is not a converged model or a
quality comparison, and the monitor is not a hard allocator limit.

**Architecture/capability: Partial / Experimental.** The current model still
uses eight fixed recurrent steps and binary per-entity outputs. Sampled output
trajectories supply candidates that a critic can rank, with latent rollback to
the previously best candidate; there is no learned typed alternative proposal,
structured backtracking operator, adaptive halting, hierarchical workspace or
explicit persistent memory mechanism yet. Praxis multitask pretraining,
external licensed datasets, held-out task-family transfer, multi-seed
cooperation and complete Engine execution of these exact checkpoints remain
unimplemented. The runnable comparative reports and checkpoints remain in the
private local cache under `~/.cache/cgf-research-data/jev-reflection-*` and
`jev-2m-tbptt1-smoke-v1`.

Relevant architectural references inspected: [HRM paper](https://arxiv.org/abs/2506.21734),
[HRM ACT implementation](https://github.com/sapientinc/HRM/blob/main/models/hrm/hrm_act_v1.py),
[TRM paper](https://arxiv.org/abs/2510.04871), and
[TRM training loop](https://github.com/SamsungSAILMontreal/TinyRecursiveModels/blob/main/pretrain.py).
The current implementation does not claim faithful reproduction of those
architectures. The reflection objective remains research; it has not passed an
equal-compute success improvement gate.

## Multitask Noesis and learned revision pilot — 2026-12-10

**Multitask Noesis training: Experimental.** `research/jev-lab/src/bin/jev_multitask_noesis.rs`
trains the shared `cogfabric-jev-model::NoesisModel` with eight-step recurrent
episode loss and BPTT across five generated families: relational reachability,
constraint coloring, prefix arithmetic/program execution, delayed associative
memory, and grid abstraction. Trained checkpoints use the shared versioned
artifact format. The held-out split combines two separately trained grid
operations and shifts graph/memory sizes. It is not evidence of arbitrary task
transfer. The task-DAG runner remains a coordination regression.

At 141K parameters, 4,096 updates on 1,024 examples reached 58.6% held-out
node accuracy initially; learned-critic feedback remained at 58.6% and 14.1%
exact episode success (critic recall 0.005%). At 545K parameters, 4,096 updates
on 512 examples reached 59.0% initial node accuracy and 59.8% with learned-
critic feedback, versus 49.8% after eight equal-compute self-refinement steps.
Yet exact episode success fell from 13.4% initially to 12.5% with the critic.
The critic's test recall was 5.6%.
Each is one seed and a generated binary-label benchmark; the larger model used
fewer examples, so this is not a controlled scaling curve. Eight-step exact
verifier feedback reached 100% because the task supplies a perfect error bit;
this is an oracle ceiling, not a learned capability. The artifacts and full
reports remain in the local research cache.

A same-seed 545K run on the identical 512-example dataset extended training to
16,384 updates (351.7 s). Training loss changed only from 0.0975 to 0.0973,
while held-out first-pass accuracy fell to 50.0% and critic-guided exact episode
success was 13.4% versus 13.1% initially. This duration extension did not
improve transfer or reflection.

**Resource boundary: Experimental.** The 545K run used 2.21 GB sampled process
VRAM on an RTX 3060 under the configured 4 GiB soft monitor. A 2.14M candidate
was stopped at the batch boundary after sampled peaks exceeded the cap, even
at batch size one. This Burn/CUDA setup has not yet established a feasible
multi-million parameter training recipe under the local limit.

**Reflection and memory: Not demonstrated.** The learned critic is trained
from model-generated errors and can feed a signed error estimate back into
recurrent state, but it misses most test errors. Delayed-memory task accuracy
remains weak (48.4% at 545K). There is no multi-candidate alternative generator,
learned backtracking policy, held-out RL/self-play objective, or measurable
memory transfer. Praxis has not yet been pretrained on the same multitask
suite. No broad reasoning or reflection claim is made.

## Shared Jev artifacts and recurrent Praxis–Noesis execution — 2026-12-10

**Shared model library: Implemented experimentally.**
`crates/cogfabric-jev-model/` now contains the Burn architecture used by both
the research trainer and the opt-in Engine. `research/jev-lab` re-exports this
crate instead of maintaining a duplicate model implementation. Versioned
manifests bind role, dimensions, architecture revision, parameter count and
checkpoint SHA-256; Engine inference loads the exact training checkpoints.
`cogfabric-jev run` exercised newly trained Praxis and Noesis artifacts through
the Engine on CPU and wrote a private, versioned recurrent-state snapshot.

The shared transition model is canonically named `Arche`; its recursive and
fast/slow variants are `RecursiveArche` and `HierarchicalArche`. The former
`JevCore`, `RecursiveJevCore`, and `FastSlowJevCore` Rust names remain explicit
type aliases for source compatibility. Artifact format 2, architecture ID
`jev_shared_recurrent_graph_v2`, revision 2, parameter layout, and checkpoint
loading remain unchanged because this is an API naming change only.

**Episode-level cooperative training: Experimental.** Trainer and Engine now
use the same one-cycle semantics: Praxis and Noesis run concurrently from their
prior role states and prior-cycle peer messages, then carry their new latent
states and messages into the next cycle. The trainer uses variable-length
episode batches with three-step truncated backpropagation through time. A
multi-step same-checkpoint equivalence test compares role outputs, messages,
and recurrent states between the lab forward path and loaded deployment
artifacts. This establishes implementation equivalence for that history, not
behavioral quality.

A corrected 14,351-parameter CPU pilot (512 episodes, 384 updates) reached
84.38% exact critical-task success on a shifted same-schema test; the exact
oracle reached 100%. The identical seed/configuration on an RTX 3060 reached
86.72%, with 222,298,112 sampled process VRAM bytes under the soft 4 GiB
monitor. CPU/CUDA training took 3.2/10.0 seconds; CUDA validation and shifted
evaluation were also slower on this small workload. Communication ablations
were within about one percentage point of the full pair in both runs. These
single-seed results do not establish a cooperation benefit or cross-family
generalization. The roles are jointly trained, not independently pretrained.

**Runtime controls: Partial.** CPU execution is bounded by the Engine's local
native-compute semaphore, optional resource-pool slots/host-memory reservation,
task-scoped `cognitive.infer` authority, cycle/call limits and wall deadline.
Cancellation is observed between admission and the bounded native cycle; an
already running blocking Burn kernel cannot be preempted. State persistence is
caller-managed using validated versioned snapshots, not yet stored as a durable
Engine session. CUDA model loading and GPU resource admission are not yet wired
into this Engine path; the research trainer's CUDA monitoring does not count as
runtime GPU scheduling. `infer_experimental_jev_graph_pair` accepts one
variable-size entity set per call (up to 512), a binary relation/attention mask,
and one persistent latent state per entity. It does not yet batch multiple
independent graphs per invocation or provide durable Engine-managed sessions.
Resource admission estimates model, activation and attention workspace bytes;
these estimates are not allocator-measured hard limits.

**Validation:** shared library tests and Engine artifact execution pass; the
research run's report and artifacts are in the local cache, not committed. The
broader task families, independent role pretraining, joint fine-tuning, learned
reflection/memory, durable Engine state and GPU inference remain Experimental or
Not implemented. See the latest `docs/JEV_RESEARCH.md` entry. No release or
general cognition claim is made.

## Native Jev research alternatives and language-only provider boundary — 2026-12-10

**Jev model research: Experimental; not integrated.** `research/jev-lab/` now
has a shared trainable gated recurrent core, independently parameterized
Praxis/Noesis heads, bounded recursive latent/candidate and fast/slow variants,
and independent checkpoint round-trip tests. Praxis and the BFS Noesis candidate
use the common core. Recursive and fast/slow variants now have trained,
validation-calibrated halting heads and three-seed comparisons; evidence remains
limited to synthetic eight-node DAG reachability. See the latest experiment
entry in `docs/JEV_RESEARCH.md`.

Noesis BFS methodology now compares final-output, intermediate BFS-frontier,
curriculum and exact-verifier REINFORCE objectives across three seeds at 9,506
parameters/6,144 updates per run. Validation-selected intermediate supervision
produced valid shortest-path forests and complete reachability on all 32
held-out 64-node graphs, with 49.21% exact official parent-label agreement.
Praxis's prior shifted benchmark was provably infeasible (0.483 maximum progress
against a 0.55 threshold); all 512 redesigned episodes are feasible by exhaustive
oracle. Shared-core Praxis succeeds on 63.1% of shifted episodes against 100% for
the oracle. Latent-plus-structured communication reaches 57.0%, versus 19.7%
structured-only and 28.7% zero-message. These are narrow benchmark results, not
general reasoning claims.

The model-generated reflection critic ranks node errors (three-seed held-out
AUROC 0.766–0.808) but worsens mean error, selects no latent branches on the
held-out split, and produces 0/32 exact graphs for every arm. A corrected
shared-core capacity sweep trained weighted-DAG distance/reachability models at
9,881, 100,081, 997,921 and 5,004,937 parameters on CUDA. Validation MAE was
0.3305, 0.4148, 0.4593 and 0.3952 respectively; the validation-selected 9.9K
model scored MAE 0.4946 and 91.6% reachability on a fresh seeded 32-graph holdout
(Dijkstra: MAE 0, 100%). The sweep did not show a benefit from scaling. The
largest model used 356.5 MB process VRAM and 312,140 KiB peak RSS. The original
official test split was not read by this corrected sweep; the earlier invalid
unweighted run was discarded. The 4-GiB limit is monitored with a soft
25-ms sampler, preflight and batch-boundary stop, not a driver-enforced cap.
An extended CUDA sweep then used 1,024 updates per model and added dataset-size
and learning-rate ablations. The 9.9K model again won validation (MAE 0.2332);
the 5M model scored 0.3023 and used 356.5 MB process VRAM. A fresh holdout
scored MAE 0.3371/99.41% reachability versus Dijkstra 0/100%. Larger models did
not improve this task; see `docs/JEV_RESEARCH.md` for the ablations and caveats.

The earlier recurrent, hierarchical, stateless and latent-prediction candidates
remain weak or negative controls; no candidate is eligible for Engine
integration. Additional experiments compare calibrated reachability and three
parent-pointer scorers, learned relational memory, and independently parameterized
Praxis/Noesis coordination. They improve selected narrow tasks but do not yet
establish broad generalization or learned reflection. Details, commands, hashes,
RSS/VRAM, and limitations are in `docs/JEV_RESEARCH.md`.

**Versioned experimental Engine inference: Implemented; isolated opt-in API.**
`Engine::with_experimental_jev_artifacts` pins small role-matched serialized
artifacts after explicit operator approval; `infer_experimental_jev` accepts a
bounded structured state, grants only task-scoped `cognitive.infer`, uses one
local concurrent slot and one call/cycle, audits input by digest, and always
returns `unverified`. It does not replace `Engine::run`, dispatch a provider or
tool, or promote an artifact. Its one-slot gate is local to this API and does
not reserve from the configured provider `ResourcePool`; the synchronous model
call is checked against the wall budget after inference and is not preemptible.
Promotion and production readiness remain separate and unimplemented.

**Provider boundary: implemented; system suite remains incomplete.** Provider
dispatch and diagnostics are restricted to Language Interface routes. Agent,
collective, worker, reasoning and expert regression tests assert denial before
provider dispatch where legacy paths are no longer supported. Test-only helpers
for constructing old persisted recovery traces are compiled only under
`cfg(test)`; production policy is unchanged. `src/reasoning.rs` also preserves
two tool-call slots for a translated compiled solver and verifier before
admitting optional reference retrieval. The regression passes at a two-call
budget; retrieval is skipped and native sorting still verifies.

**Checks on 2026-12-10:** `cargo fmt --all -- --check`,
`cargo check --workspace --all-targets`, and `cargo clippy --workspace
--all-targets -- -D warnings` pass. The new focused lab tests pass: BFS 6/6,
adaptive recursive/FastSlow 4/4, relational memory 3/3, and Praxis task-DAG 2/2.
The full research-lab `cargo test --all-targets` passes 59/59, and strict lab
Clippy passes after replacing one manual membership scan with `contains`.
Experimental Engine and security tests pass 4/4. The full
`cargo test --workspace --all-targets` run with a short `TMPDIR` completed with
exit 101: 892 passed, 11 failed, 1 ignored. The added episode/runtime-equivalence
test passes. Nine failures are legacy
provider-backed cognitive workflow/profile expectations that conflict with the
current language-only provider boundary; two worker-cleanup fixtures still
hardcode `/tmp`, causing a cross-device move and quota failure in this
environment. The Unix socket path failures from a longer `TMPDIR` disappear
with the short path. The full suite remains incomplete and the v1.0 gate is not met;
no security policy or test threshold was weakened. Earlier focused finite-search
and resource checks remain recorded below.
Provider-backed checkpoint paths remain blocked pending native cognitive
execution: `finite_search_result_recovery` 0/9, `finite_search_resume` 0/3,
`path_progress` 0/7, `path_progress_comparison` 0/1, `path_progress_resume`
0/4, `resource_resume` 0/8, and `resource_route_resume` 0/3. Server fixtures
still needing a native-runtime migration include `http` (7/13), `native_worker`
(0/8), and `workflow_policy` (0/1). These were left failing rather than
fabricating solver history or dispatching a prohibited provider route.

## First separately trained Jev research alternatives — 2026-12-09

**Noesis local-transition baseline: Experimental; not suitable for integration.**
`research/jev-lab/src/lib.rs` removes precomputed candidate-distance and signed-
margin features, supplies the actual iteration during rollout, records a
deterministic sign baseline, and samples RSS during load/preparation/training/
evaluation. On the official held-out 64-node CLRS test, learned exact-distance
agreement was 8/32, while the exact solver and deterministic sign baseline
scored 32/32 and 100% local transition accuracy respectively. Identical
debug/release seeds and training parameters reproduced all task metrics. RSS
is process-level and not backend allocation attribution.

**Noesis graph-recurrent candidate: Experimental; failed held-out capability.**
`research/jev-lab/src/bin/recurrent_noesis.rs` implements edge-message
aggregation, gated persistent per-node state, and adaptive stopping. The
5,409-parameter model trained on CLRS shortest-path and paired derived hop-count
targets but achieved 0% exact graph agreement and <0.6% exact node agreement on
the held-out 64-node graphs; it always reached the 64-step cap. Bellman–Ford
matched all reference labels. The hop objective is not an independent official
benchmark.

**Noesis stateless control: Experimental; failed held-out capability.**
`research/jev-lab/src/bin/stateless_gnn_control.rs` uses three fixed unshared
message-passing layers and 5,497 parameters. It matches the recurrent
candidate's CLRS split, seed, data count, and 12,288 optimizer updates; the
comparison is not FLOP-matched. It achieved 0/32 exact held-out shortest-path
graphs and 0/32 paired-hop graphs, versus 32/32 for exact Bellman–Ford.

**Noesis hierarchical global-workspace candidate: Experimental; weak held-out
capability.** `research/jev-lab/src/bin/jev_hierarchical_noesis.rs` has 1,202
parameters, node-local fast states and a pooled persistent slow state. On the
untouched 64-node CLRS test set, fixed/adaptive MAE was 0.2416/0.2403, within-
0.05 agreement was 13.99%/14.11%, and adaptive depth used 3.94 rather than 8
cycles. Exact Bellman–Ford matched all 32 graphs. This is a narrow algorithmic
task, not general reasoning or learned reflection.

The learned critic and Praxis imitation-policy experiments are also isolated;
the critic has seed-dependent correction regressions, and the shifted Praxis
task has zero model success. A separate Noesis–Praxis communication experiment
compares learned latent+structured, structured-only and zero-message variants
in a synthetic simulator; its small corrupted-task utility lift does not
generalize to the shifted task. None of these research candidates are wired
into the Engine or production memory/protocol. Reliable reflection gain, GPU
operation, independent cross-family reasoning benchmarks and larger-budget
scaling remain unvalidated.
Candidate tests and full post-change workspace status are recorded in
`docs/JEV_RESEARCH.md` and the current implementation report.

**EMA-target latent prediction: Experimental; action conditioning did not help.**
`research/jev-lab/src/bin/jev_latent_world_model.rs` compares matched
1,200-parameter action/no-action predictors with a learned EMA target encoder.
Across two seeds, no-action target-latent MSE was lower on validation and
64-node held-out transitions; no collapse was observed. This is a narrow graph
edge-reveal task, not a validated world model.

**Independent official BFS: Experimental; failed held-out capability.**
`research/jev-lab/tools/export_clrs_bfs.py` verifies pinned source and split
hashes. `research/jev-lab/src/bin/clrs_bfs_noesis.rs` trains a 5,378-parameter
recurrent GNN for 512 graphs ×12 epochs. It scored 20.1% predecessor accuracy,
0% reachability accuracy and 0/32 exact test graphs. Queue BFS passed the
semantic forest check on all 32; parent label differences from the official
trace are reported separately because valid tie-breaking can differ.

**Memory telemetry limit:** the corrected classifier samples phase RSS, but
the Burn Flex backend does not implement its memory-pool reporting hooks. No
backend allocator attribution is available from this CPU path. No candidate
has been integrated into the Engine or scaled to 100K+ parameters because the
small candidates have not demonstrated reliable held-out capability.

## Canonical Jev names and official CLRS training slice — 2026-12-09

**Naming migration: Implemented with compatibility aliases.** Source and
ordinary documentation use Jev as the model family, Praxis (formerly Jev+) for
orchestration, and Noesis (formerly Jev-R) for reasoning. `src/jev.rs` accepts
legacy `jev_plus`/`jev_r` role values. `src/config.rs`, CLI parsing and
`src/reasoning/handoff.rs` retain bounded read compatibility for the former
configuration field, command flag, sentinel and handoff/source identifiers;
new writes use canonical names. The four focused historical-identity tests pass.

**Native training infrastructure: Experimental.** `research/jev-lab/src/lib.rs`
uses Burn 0.22 autodiff + Adam to train a shared-weight edge-transition model;
the CLI trains on both procedural data and a hashed import of official CLRS-30
DAG shortest-path splits. `research/jev-lab/tools/export_clrs_dag.py` checks
TFRecord CRC32C and bounds source records. The CPU Flex path, optional CUDA
feature, immutable Burn checkpoints, split hash validation and provider-free
inference are implemented. The official run used 512 of 1,000 16-node training
graphs and official 32-graph 64-node test data. It does not evaluate reflection,
memory, Praxis, latent cooperation or Engine integration.

**Quality and runtime status:** Three lab tests and three exporter tests pass.
On the official held-out split, locally replayed transition labels score 99.66%
(diagnostic only), but final distance matches only 14/32 (43.75%); the exact
solver scored 32/32. The 386-parameter CPU model used 2,969 MiB peak RSS,
trained in 12.12 s and evaluated in 0.88 s. This result is insufficient for
Engine integration.
Reflection gain, Praxis training, GPU operation, broad generalization and
release readiness are not established. Details and exact reproduction commands
are in `docs/JEV_RESEARCH.md`.

## Jev-family model research foundation — 2026-12-09

**Architecture formalization: Proposed. Native implementation: Not implemented.**
`docs/JEV_MODEL_FOUNDATION.md` defines structured internal state, shared Jev
interfaces with independently trained specializations, candidate recurrent
graph-latent inference, memory and typed learned communication contracts,
training objectives, representative benchmark families and comparison controls.
It reviews HRM/TRM, Neural Algorithmic Reasoning, external memory models and
world models as research baselines. This document does not establish that the
candidate is effective or complete.

**Existing prototype: Experimental only.** `src/jev.rs` is a fixed-width MLP
with hand-written SGD on six synthetic action-label fixtures. It has no
representative data, held-out compositional reasoning evaluation, learned
coordination, Noesis role/expert set, durable memory, or Engine integration.
Provider-backed cognitive call code still exists but is denied by the new
provider boundary. Before that boundary, the full suite was 838 passed / 53
failed; after migration fixture fixes it was 843 passed / 48 failed. The latest
serialized post-boundary run exposed multiple legacy provider-dependent
agent/session failures and was interrupted during Unix transport tests, so no
complete post-boundary total is available. The fabric broker subgroup now
passes 25/25 after adapting its language-provider transport fixtures. Formatting,
workspace check, and strict workspace Clippy pass on the current tree. Do not
describe v1.0 or the Jev architecture as complete.

Latest focused runs: Jev prototype tests 5/5, security tests 11/11, provider
transport/fabric broker tests 25/25, Unix transport/worker tests 18/18, and
provider-role config/backend boundary tests 2/2. The 100-case smoke run reported
32,656 us training, 12,136 us total inference, p50 111 us, p95 168 us, max
334 us, 8,239.9 fixture cases/s and zero provider calls. It reports fixture
label correctness only; peak RAM/VRAM, general reasoning quality, and
generalization were not measured.

## Native Jev model mechanisms and architecture audit — 2026-12-09

**Experimental; implemented as an independent prototype, Engine integration not implemented.**
`src/jev.rs` contains separate trainable Praxis and Noesis models with a learned
latent representation, bounded supervised training, role-pinned checksummed
artifact save/load, and concurrent provider-free execution with typed decision
and latent messages. `src/bin/cogfabric-jev.rs` adds fixture training, saved-model
runtime execution, and a smoke benchmark. The French architecture has an owner
addendum limiting conventional LLM use to the Language Interface. Managed
residency now drafts only that model and refuses activation for cognitive roles.
`docs/JEV_ARCHITECTURE_AUDIT.md` classifies current components and records
remaining gaps.

**Focused verification:** `cargo test --locked -p cogfabric jev:: --lib` passed 5 tests;
`cargo test --locked -p cogfabric provider_policy_drafts_only_manage_the_language_model --lib` passed 1 test.
`cargo check --locked --workspace --all-targets` and strict workspace Clippy passed.
`cargo run --locked --bin cogfabric-jev -- benchmark --cases 250 --epochs 300`
completed 250 paired CPU cases with zero provider calls: training 98,899 us,
paired inference total 32,662 us, p50 118 us, p95 175 us, max 334 us, throughput
7,654.2 cases/s. These are tiny synthetic fixture-mechanism measurements, not
reasoning-quality evidence.

**Full test status (before the latest native step-budget test):**
`cargo test --locked --workspace --all-targets -- --test-threads=1` failed: 837 passed,
53 failed, 1 ignored. Failures are in existing agent/client,
Engine/reasoning, migration, security, service, and scheduler tests outside the
new Jev module; the isolated failures are not yet diagnosed against a clean
baseline.

**Remaining:** legacy LLM-backed Noesis and Praxis call paths and provider role
routes are still in `src/engine.rs`, `src/reasoning.rs`, `src/agent/collective.rs`,
and workflow expert execution. The native models are not wired into the Engine
or service; the role models do not yet include all six Noesis functions or domain
experts; fixtures are not representative datasets; cross-role communication has no held-out learned coordination evaluation. The prototype has no
production trainer, provenance/signature pipeline, safetensors format, or
independent generalization/safety benchmarks. The peer projection trains on a
model's own latent as a recurrence fixture; cross-role coordination still needs
training examples and held-out evaluation. This feature is not complete.


## Share up to four inference slots across configured Noesis and Praxis widths — 2026-10-31

**Implemented; compile-checked, runtime unverified.** New model-assisted
language-network profiles pin a shared inference cap of
`min(4, subtask_parallelism + expert_parallelism)`, allowing a configured 2+2
group to overlap within four total Rust dispatches. Legacy configurations
without the field keep their original `max(subtask_parallelism,
expert_parallelism)` behavior. New planner/expert overlap events use format 5;
recovery retains the old capacity calculation for event formats 1-4. This
expands the software admission ceiling only; provider slot limits, simultaneous
model residency, GPU behavior, and speed remain unverified. The updated release
is installed; both local homes now persist a four-call shared ceiling, with
Qwen3-8B routed to language roles and Qwen3.6-35B routed to Noesis. The native
policy still lists these two models at 32K and 16K context. No LM Studio or
Cognitive Fabric server process was present after installation; available host
memory was 19.1 GB, below the previously recorded 22.68 GB Qwen3.6 weights, and
the NVIDIA driver is unavailable. This is not live parallel-inference evidence.
No tests, benchmarks, model loads, or inference were run.

## Decouple Praxis expert model from Noesis models — 2026-10-31

**Implemented; syntax-checked, runtime unverified.** The installer allows the
built-in Praxis workflows to keep their manifest-pinned `qwen3.6-35b-a3b` expert
model while Noesis uses its separately selected shared or per-role models. The
standard loopback LM Studio endpoint remains required for these built-in
workflows. No tests, benchmarks, model operations, or inference ran.

## Match on-demand language context to the configured interface — 2026-10-31

**Implemented; syntax-checked, runtime unverified.** `scripts/setup.sh` supports
`--language-context TOKENS` for new native on-demand policy drafts, bounded to
1-32768 and requiring `--native-on-demand`. It overrides only the language
route; the Noesis/Praxis context keeps the existing 16K default. The install guide
documents Qwen3-8B at 32K and Qwen3.6 at 16K. No tests, benchmarks, model loads,
or inference ran.

## Pin every Noesis role to an explicit configured model — 2026-10-31

**Implemented; compile-checked, runtime unverified.** `config.rs` now writes
model profiles for planner, solver, explorer, critic, and reflector when a
language network is configured. Per-role overrides remain independent; roles
without overrides explicitly pin the selected Noesis model. Existing route
validation reserves the language-only model for interface and synthesizer.
Model selection does not activate weights; lifecycle activation remains on
demand. No tests, benchmarks, live inference, or model operations ran.

## Structure Noesis handoff records and bind them to the objective — 2026-10-31

**Implemented; compile-checked, runtime unverified.** New `ready_solver`
checkpoints use outer format 2 and a strict `cgf-noesis-solver-handoff-v1`
record in `src/reasoning/handoff.rs`. It binds content to the original objective,
checks content hashes, and marks advice unverified. It separates planner results,
Praxis expert envelopes, selected exploration alternatives, and deterministic
checker feedback into distinct tagged records; only each record's actual model
result remains text data. `Session::continue_solver`, checkpoint recovery, saved
prompt accounting, and revision recovery understand the new shape. Historical
format-1 checkpoints remain readable; revision recovery converts a validated
format-2 solver checkpoint to the existing revision-phase format before adding
its new handoff. Unclassified legacy advice is stored once in a bounded,
task-scoped source event and referenced by event ID, byte count, and digest.
Recovery validates ownership, objective binding, trust label, size, and digest
before reconstructing the text. No tests, benchmarks, model operations, or live
provider calls ran.

## Acquire shared inference capacity at dispatch — 2026-10-31

**Implemented; compile-checked, runtime unverified.** The Engine-wide inference
permit now travels with a queued request and is acquired at its selected backend.
Resource-scheduled backends wait for their allocation first; managed-native
backends complete model activation and acquire the model-specific provider slot
first. Ordinary backends acquire the shared permit immediately before generation.
This prevents queued work, model activation, resource waits and managed provider
slot waits from reserving global inference width. Queue wait accounting now adds
module, shared-admission, provider-slot and resource-pool waits instead of
overwriting earlier components. The total shared width remains bounded by the
existing configuration; this does not prove LM Studio slots, physical parallel
inference, simultaneous model residency, speed or GPU behavior. `cargo fmt
--all` and `cargo check --workspace --all-targets` passed; no tests, benchmarks,
model operations or live provider calls ran.

## Make domain model registration safe to rerun — 2026-10-31

**Implemented; runtime unverified.** `scripts/setup.sh --domain-experts` now
compares the exact registered manifest before attempting immutable model
registration. Identical entries are kept, disabled identical entries are
re-enabled, and conflicting content with the same ID/version stops the setup.
This avoids both duplicate-registration failures and silent manifest replacement.
`jq` is required for the comparison. Shell syntax and whitespace checks were
run; no tests or benchmarks were performed.

## Bind Praxis workflows to a selected expert model — 2026-10-31

**Implemented; runtime unverified.** `scripts/setup.sh` accepts an exact
`--domain-expert-manifest` path, registers that immutable model manifest in both
CLI and OpenCode homes, then creates and activates workflow versions pinned to
its `id@version`. The manifest API base must exactly match the configured
provider; both homes are checked before network configuration changes, and the
on-demand draft includes its model key. A version option allows
deliberate rebinding without replacing an existing immutable workflow. Default
Qwen3.6 workflow bindings remain unchanged. The feature selects a route but does
not establish that the expert and Noesis models fit or run concurrently. Shell
syntax and patch-whitespace checks passed; no tests, benchmarks, provider
operations or model loads ran.

## Offline installation from a local checkout — 2026-10-31

**Implemented; installation unverified.** `scripts/setup.sh --source PATH`
skips remote fetch and builds from a local checkout containing `Cargo.toml` and
`Cargo.lock`; the locked Cargo install and replacement protections still apply.
This supports local deployment when GitHub is unreachable. Shell syntax and
patch whitespace checks were run; no tests or benchmarks were performed.

## Generate a private on-demand OpenCode policy — 2026-10-31

**Implemented; runtime unverified.** `scripts/setup.sh --native-on-demand`
uses the existing offline `native-policy-draft` CLI command after configuring
the OpenCode routes and saves the result with mode 0600 without replacing an
existing policy. `scripts/opencode-on-demand.sh` is installed as
`cogfabric-opencode-on-demand`; invoking it is the explicit approval to start a
private server with task-time model activation and model-key evidence. The
ordinary launcher does not silently opt in. No model is loaded or downloaded by
setup. Shell syntax and patch whitespace checks were run; no tests, benchmarks,
provider calls or model operations were performed.

## Bound OpenCode facade context by routed model contexts — 2026-10-31

**Implemented; runtime unverified.** `scripts/opencode-local.sh` reads the
project's declared context and checks it against every model context in an
explicitly supplied native lifecycle policy before starting the server. The
OpenCode example now advertises 16K, no greater than the smallest context in
`examples/qwen_network_native_policy.json`. This prevents an over-limit request
declaration but does not prove actual provider context or memory fit. Bash syntax
and patch whitespace checks were run; no tests, benchmarks or provider/model
operations were performed.

## Install explicit Noesis role model routes — 2026-10-31

**Implemented; runtime unverified.** `scripts/setup.sh` accepts repeated
`--role-model ROLE=MODEL` values and forwards them to `configure-network` in
both CLI and OpenCode homes. Supported Noesis roles are planner, solver,
explorer, critic and reflector; any omitted role continues to use the shared
reasoning model. Compiled-only setup is also applied to both homes. Invalid
provider model IDs remain a runtime/provider concern. `sh -n scripts/setup.sh`
and `git diff --check` were run; no tests, benchmarks, provider calls or model
operations were performed.

## Switch from compiled Noesis to role-model routing — 2026-10-31

**Implemented; runtime unverified.** `src/config.rs` clears stale
`noesis_only` state when `Config::language_network` replaces a compiled-only
profile with model-assisted Noesis role routes. This allows the CLI to switch a
persisted local config without hand-editing it. The installed profile now keeps
`qwen/qwen3-8b` on language duties and shares `qwen3.6-35b-a3b` across Noesis
roles and the Praxis `rust.s1@1.0.0` workflow. A stale global `none`
reasoning-effort override was cleared; language roles still force `none`, and
Noesis uses the provider default. A read-only LM Studio check advertised both
configured model IDs, but reported no loaded models. The shared reasoning model
weights are 22.68 GB while current available system memory is 11 GiB; NVIDIA
driver access is unavailable. Model activation, simultaneous residency, and
physical parallel inference remain unverified and are not expected to meet the
fast concurrent target on this host without more available memory and working
GPU support. The workflow is registered and active for all eight existing
domain skills, each bound to
`local.qwen36.35b@1.0.0`; outputs remain unverified advice from prompt-routed
workflows, not independently trained experts. `examples/qwen_network_native_policy.json`
declares first-use loading for Qwen and the shared Noesis/Praxis model. The local
OpenCode policy is a private draft; activation still requires the explicit
on-demand launcher. No model was loaded and no tests or benchmarks ran.

## Qwen language boundary and no-reasoning-model Noesis mode — 2026-10-31

**Partial; runtime unverified.** `src/config.rs`, `src/main.rs`,
`src/engine.rs`, and `src/reasoning.rs` add a configuration with Qwen limited to
request interpretation/presentation roles and no reasoning LLM. Compiled Noesis
solvers cover exact arithmetic, inline SQL, dependency ordering, integer
sorting, shortest paths, and bounded finite-domain search. The Engine refuses
reasoning-role model calls and skips model-backed expert workflows. Other
domains are reported unsupported. This does not implement general model-free
reasoning. `src/language.rs` adds typed requests for natural-language arithmetic,
local SQL, ordering, sorting, shortest-path and finite-domain tasks. Rust checks
the inputs; configured typed math/SQL modules run alongside local computation,
with answer comparison. The result proves the translated specification only,
so translated tasks retain `unverified` status. The schema does not cover
arbitrary objectives or establish real provider routing. No tests, benchmarks
or live inference ran.

## Shared Engine inference admission across Noesis and Praxis experts — 2026-10-31

**Implemented; runtime unverified.** `src/engine.rs` creates one bounded
inference semaphore and shares it with the pinned route in `src/fabric.rs` and
task-local bound expert brokers in `src/reasoning.rs`. Combined active Engine
calls are admitted under `Config::inference_concurrency`; the additional wait is
recorded as queue wait. This bounds Engine-owned inference futures, not detached
provider work after cancellation, and does not establish GPU overlap. No tests,
benchmarks or live inference ran.

## Concurrent root tasks with task-scoped cancellation — 2026-10-31

**Implemented; runtime unverified.** `src/service.rs` admits root Ask tasks up
to the Engine-wide inference width, tracks task-specific cancellation senders,
and refuses ambiguous `CancelActive` requests. Existing `CancelTask` uses its
task UUID; all inference calls still share the Engine semaphore. The status
protocol only exposes one task ID, so it returns that ID only when exactly one
task is active. The service does not queue requests beyond its eight accepted
connections. No tests, benchmarks or live inference ran.

## Language-only routing and Praxis/Noesis execution concurrency — 2026-10-31

**Partial; runtime unverified.** `Config::language_network` and
`configure-network` support explicit language/reasoning separation; absent a
`language` profile, the default model is still available to reasoning roles.
`src/reasoning.rs` admits bounded overlap between Noesis and independent Praxis
expert workflows inside one task, subject to the shared configured width and
provider limits. Separate root Ask tasks are also admitted up to that same
Engine-wide width. The local config and LM Studio catalog confirm the language
route uses `qwen/qwen3-8b`, while Noesis and registered Praxis workflows share
`qwen3.6-35b-a3b`. LM Studio currently has no loaded models; the host has 11 GiB
available memory against 22.68 GB of Qwen3.6 weights and no working NVIDIA
driver. Provider slots, simultaneous residency, actual GPU/provider concurrency
and speed remain unverified. No tests, benchmarks, or live inference ran.
Remaining work: make both configured routes runnable concurrently on available
hardware, then verify runtime behavior when the user permits inference checks.

## Defer language-interface inference until interpretation is needed — 2026-10-31

**Implemented; runtime unverified.** `src/engine.rs` delays the language-only
model call until deterministic routing/context preparation is complete and exact
inline arithmetic/SQL shortcuts have had a chance to finish. Natural-language
interpretation still gates capability refinement and Noesis work; final language
presentation remains a separate reserved boundary call. This avoids an unneeded
Qwen wait for exact tool inputs; it does not establish runtime speed or provider
concurrency. No tests, benchmarks, or live inference ran.

## Keep prose episode memory out of new reasoning tasks — 2026-10-31

**Implemented; runtime unverified.** `src/store.rs` now gives Engine and agent
retrieval an empty legacy episode list; `src/engine.rs` no longer places stored
query/answer pairs in prompts or reuses their answers. New client context keeps
the old serialized field empty, and `src/agent/session_context.rs` refuses
continuations that would reintroduce a legacy prose episode. Bounded structured
project memory remains available. Historical SQLite records are preserved, and
`src/memory.rs` rejects new free-text episode publications; the operator's
memory-search command remains an archival inspection interface. Verified
arithmetic remains a typed, independently checked record. No tests, benchmarks or
live inference were run.

## Preserve configured network width after recovery — 2026-10-31

**Implemented; runtime unverified.** `Config::inference_concurrency` now owns
the shared broker-width calculation used by fresh Engine tasks, managed Engine
forks, resumed Engine tasks, and client collective overlap admission. Previously
Engine continuation restored the broker using only `subtask_parallelism`, which
could serialize Praxis work when `expert_parallelism` was the larger configured
limit. The shared ceiling remains bounded to four; provider slot gates still
apply independently per model. Engine expert workflows now carry independent
expert-count and total-call caps, so additional ready steps can fill spare shared
slots. Recovery validates the versioned ready-wave capacity before rebuilding
overlap. `src/diagnostics.rs` reports the computed Engine width from the same
configuration helper. No tests, benchmarks or live inference were run.

## Omit legacy advice from language-network continuations — 2026-10-31

**Implemented; runtime unverified.** `src/agent/reasoning_memory.rs` now
normalizes resumed advice before it enters a configured language-boundary
collective. Valid task-bound schema memory is retained; unmarked legacy prose or
unknown JSON is replaced with a bounded digest marker. `src/agent/collective.rs`
applies this normalization before subsequent role prompts. This preserves
legacy checkpoint readability while preventing unrecognized legacy content from
re-entering new network reasoning memory. No tests, benchmarks or live inference
were run.

## Attribute managed inference waiting time — 2026-10-31

**Implemented; runtime unverified.** `src/residency/lifecycle/lazy.rs` records a
bounded `native_prediction_admission` event before dispatch, separating time
spent in on-demand activation, provider prediction-slot admission and the native
lifecycle mutation gate. Existing `queue_wait_ms` remains the aggregate queue
metric from the broker, resource scheduler and provider slot. The event includes
the observed per-model slot count, but does not claim that the provider executed
calls concurrently. The event omits prompt content and credentials. No tests,
benchmarks or live inference were run.

## Persist completed overlap calls as they settle — 2026-10-31

**Implemented; runtime unverified.** `src/reasoning/parallel.rs` adds a
locally-owned completion poll, and `src/reasoning/expert_parallel.rs` records
validated usage/results as expert-wave calls settle instead of withholding all
result events until the slowest sibling completes. While the planner graph is
executing, settled sibling reports are buffered locally and recorded afterward.
All inference remains bounded by the original shared deadline and siblings are
drained after an individual failure. A valid planner graph can now execute
dependency-ready subtask waves while the first independent expert wave remains
active, using only shared inference slots left by active expert calls. Original
call, token and prompt budgets remain reserved for pending expert calls and
final synthesis. The final solver
still waits for expert advice. Recovery remains fail-closed for an interrupted
overlap with unknown dispatched outcomes. This overlaps runtime futures; a
provider may still serialize inference, so it does not prove simultaneous GPU
execution or a latency improvement. No tests, benchmarks or live inference were
run.

## Respect provider-reported per-model prediction slots — 2026-10-31

**Implemented; runtime unverified.** `src/residency/lifecycle/lazy.rs` now gates
each active native model by its inventory-reported prediction slots, defaulting
to one when omitted and capping the gate at CGF's four-call ceiling. Separate
model keys retain independent gates. `src/resource_scheduler/adapter.rs` includes
the provider-slot wait with other queue-wait accounting when the combined metric
fits its bound. LM Studio's v1 load API cannot set this value, so its per-model
setting remains operator-configured; see [managed residency](MANAGED_RESIDENCY.md).
Slot metadata is advisory and does not establish physical provider concurrency.
No tests, benchmarks or live inference were run.

## Default Engine Praxis / Noesis overlap — 2026-10-30

**Implemented; runtime unverified.** `src/engine.rs` defaults the bounded
independent expert/planner overlap capacity to two when no expert cap is set,
including one routed expert running beside Noesis planning;
`--expert-parallelism 1` remains an explicit serial override, and caps remain
limited to four. `src/config.rs`, `src/main.rs`, `src/diagnostics.rs` and overlap
recovery use the same explicit/default semantics. This enables CGF-side overlap
only where the selected expert batch is independent and budget/resource
admission allows it. Providers may still queue calls, so physical concurrency
and latency are unverified. No tests, benchmarks or live inference were run.

## Free execution slots for shared-work waiters — 2026-10-29

**Implemented; runtime unverified.** `collective/experts.rs` separates blocked
reuse waiters from physical in-flight operations, preserving dependency gating
and the source's limits. See [cognitive network](COGNITIVE_NETWORK.md). No tests,
benchmarks or live inference ran; broader orchestration remains Partial.

## Enforce the engine language-role boundary — 2026-10-29

**Implemented; runtime unverified.** `reasoning.rs`, `reasoning/parallel.rs` and
`reasoning/expert_parallel.rs` check declared and returned model keys against
the configured language/reasoning role separation. Unknown targets and actual
weights remain unverified. See [cognitive network](COGNITIVE_NETWORK.md). No
tests, benchmarks or live inference ran; broader orchestration remains Partial.

## Check declared client role targets before dispatch — 2026-10-29

**Implemented; runtime unverified.** `agent/mod.rs` checks declared client role
targets before preparation or dispatch, including approved managed-native policy
identity. `collective/experts.rs` checks expert routes before reservation.
Undeclared targets and provider weights remain unverified. See
[cognitive network](COGNITIVE_NETWORK.md). No tests, benchmarks or live inference ran.

## Release planner and explorer slots independently — 2026-10-29

**Implemented; runtime unverified.** `collective/experts.rs` tracks separately
owned planner/explorer calls after paired preparation, while `collective.rs`
validates and accounts for each result. Existing shared slots and budgets
remain. See [cognitive network](COGNITIVE_NETWORK.md). No tests, benchmarks,
model activation or live inference ran; general orchestration remains Partial.

## Restore expert routing from structured interpretation — 2026-10-29

**Implemented regression fix; runtime unverified.** `reasoning_memory.rs` and
`collective/experts.rs` restore capability-routing interpretation from the
validated task-bound envelope. Legacy unwrapped structured input remains readable;
untrusted guidance cannot grant permissions. See
[cognitive network](COGNITIVE_NETWORK.md). No tests, benchmarks or live
inference ran.

## Per-model on-demand context and cache settings — 2026-10-28

**Implemented; runtime unverified.** `main.rs` and `residency/lifecycle.rs`
accept bounded per-model context and KV-cache placement in native policy drafts.
Existing policy validation and operator approval gates remain. See
[cognitive network](COGNITIVE_NETWORK.md). No tests, benchmarks, model loads or
live inference ran.

## Draft a native activation policy — 2026-10-28

**Implemented; runtime unverified.** `main.rs` and `residency/lifecycle.rs`
derive an unapproved v3 on-demand policy from configured role keys and optional
operator-supplied expert keys. Endpoint origin and existing policy bounds are
validated; no provider operation or approval occurs. See
[cognitive network](COGNITIVE_NETWORK.md). No tests, benchmarks, model loads or
live inference ran.

## Inspect configured network routes — 2026-10-28

**Implemented; runtime unverified.** `diagnostics.rs` exposes effective role
routes, language-boundary configuration and parallelism without a provider
probe. It does not attest weights, server activation or physical concurrency.
See [cognitive network](COGNITIVE_NETWORK.md). No tests, benchmarks, model loads
or live inference ran; broader network implementation remains Partial.

## Launcher support for on-demand native client routes — 2026-10-28

**Implemented; runtime unverified.** `scripts/opencode-local.sh` passes an
operator-supplied policy and explicit approvals to the HTTP server's existing
on-demand activation mode, skips eager loading, and refuses unverified existing
servers. Provider availability is checked at use rather than launcher startup.
See [OpenCode setup](OPENCODE.md). No tests, benchmarks, model loads,
installation or live inference ran.

## Bound single-expert workflow prompts — 2026-10-28

**Implemented; runtime unverified.** `reasoning.rs` shares structured step
projections across single- and multi-expert preflight and reserves full summary,
context escaping and solver strategy capacity. Existing limits remain. See
[cognitive network](COGNITIVE_NETWORK.md). No tests, benchmarks, live inference
or recovery execution ran; general network orchestration remains Partial.

## Bound multi-expert prompts from structured inputs — 2026-10-28

**Implemented; runtime unverified.** `reasoning.rs` derives step-specific prompt
bounds from pinned steps and 600-byte structured dependencies; `parallel.rs`
shares the step prompt builder. Planner and final solver retain conservative
context reserves and actual prompts remain checked. Multi-expert rolling
scheduling is still Partial. See [cognitive network](COGNITIVE_NETWORK.md).
No tests, benchmarks, live inference or recovery execution ran.

## Account for sibling results after audit failures — 2026-10-28

**Implemented; runtime unverified.** `reasoning/expert_parallel.rs` continues
accounting for settled siblings after individual audit errors, and it and
`reasoning/parallel.rs` retain node identities for already-persisted events.
Audit failures still fail the wave and usage can remain incomplete. Multi-expert
rolling scheduling remains Partial. See [cognitive network](COGNITIVE_NETWORK.md).
No tests, benchmarks, live inference or recovery execution ran.

## Refill ready single-expert engine steps — 2026-10-28

**Implemented; runtime unverified.** `reasoning/parallel.rs` maintains bounded
owned futures and releases each dependent step after its own advisory inputs
complete. Policy, quotas and deadlines remain in force; errors drain started
work and preparation-dependent refills wait for active inference. Multi-expert
engine and mixed-graph scheduling remain Partial. See
[cognitive network](COGNITIVE_NETWORK.md). No tests, benchmarks, live inference
or recovery execution ran.

## Project individual expert step records — 2026-10-28

**Implemented; runtime unverified.** `reasoning.rs` v2 overlap projection
selects whole validated step records with expert and step IDs instead of
requiring an entire workflow summary to fit. Legacy and unrecognized data remain
opaque entries; omissions and original snapshot hashes are retained. See
[cognitive network](COGNITIVE_NETWORK.md). No tests, benchmarks, live inference
or recovery execution ran; broader structured memory remains Partial.

## Preserve whole overlap advice entries — 2026-10-28

**Implemented; runtime unverified.** `reasoning.rs` assembles bounded whole
expert entries for fresh and restored overlap strategies; `reasoning/exploration.rs`
avoids splitting those projections. Some entries or an earlier long strategy
may be omitted with hashes and counts. Other text and truncation paths remain
Partial. See [cognitive network](COGNITIVE_NETWORK.md). No tests, benchmarks,
live inference or recovery execution ran.

## Structure multi-expert workflow handoffs — 2026-10-28

**Implemented; runtime unverified.** `reasoning.rs` emits structured advisory
step handoffs and version-2 planner/expert overlap records;
`recovery/continuation_overlap.rs` reconstructs and validates v2 while keeping
v1 prose recovery rules. Legacy workflows and raw audit text remain Partial.
Existing prose-based fixtures require updates. See
[cognitive network](COGNITIVE_NETWORK.md). No tests, benchmarks, live inference
or recovery execution ran.

## Structure single-engine-expert workflow handoffs — 2026-10-28

**Implemented; runtime unverified.** `reasoning.rs` and `reasoning/parallel.rs`
use the shared advisory schema for sequential and parallel steps of a single
engine expert workflow, with bounded complete records and failure on malformed
output. Multi-expert batch, recovery and audit paths remain Partial. Existing
prose-based fixtures need updating. See [cognitive network](COGNITIVE_NETWORK.md).
No tests, benchmarks or live inference ran.

## Prepare admitted engine routes concurrently — 2026-10-28

**Implemented; runtime unverified.** `reasoning/expert_parallel.rs` concurrently
prepares the routes in an already-admitted engine wave and waits for all started
preparations before generation or error propagation. Original deadlines,
per-route admission and native lifecycle serialization still apply. Provider
contention and cancellation remain limitations. See
[cognitive network](COGNITIVE_NETWORK.md). No tests, benchmarks, model loads or
live inference ran; speed is unmeasured.

## Describe live reusable computations — 2026-10-28

**Implemented for client expert workflows; runtime unverified.**
`collective/experts.rs` exposes bounded whole live candidate batches to later
expert prompts; `collective.rs` and `expert_compute.rs` mark them as untrusted
unchecked data and explain exact matching. Input admission may omit candidates;
the kernel still checks callers, policy and published results. See
[cognitive network](COGNITIVE_NETWORK.md). No tests, benchmarks or live
inference ran; general orchestration remains Partial.

## Bind opening interpretation to task memory — 2026-10-28

**Implemented for new client collective tasks; runtime unverified.**
`collective.rs` wraps the language interpretation in task-bound structured
`reasoning_memory.rs` before reasoning and expert handoffs. The existing size,
trust and policy limits remain; legacy continuations and other memory paths are
not migrated. See [cognitive network](COGNITIVE_NETWORK.md). No tests, benchmarks
or live inference ran.

## Reuse live work with exhausted tool slots — 2026-10-28

**Implemented; runtime unverified.** The expert catalog can be offered to
later ready steps when this workflow owns a live eligible batch, even if no
new tool slots remain. Only an exact match may share its checked result; a
persisted reservation alone is not a live owner or dispatch authority. See
[cognitive network](COGNITIVE_NETWORK.md). No tests, benchmarks or live
inference ran; throughput and general heterogeneous orchestration remain unproven.


## Share exact expert core computations — 2026-10-28

**Implemented task-local exact batch reuse and coalescing; runtime unverified.**
`core_reuse.rs`, `collective/experts.rs` and `sessions.rs` share checked results
or a single in-flight source for eligible independent batches while preserving
paid caller receipts, per-operation policy, root binding and existing budgets.
Waiting expert steps cannot release their dependents before checked publication.
`expert_advice.rs` writes v4 references and preserves v1–v3 read rules. Typed
operation graphs and partial overlaps are not coalesced; compiled checks do not
establish the intended meaning of model-selected arguments. See
[cognitive network](COGNITIVE_NETWORK.md) for details and limitations.
No tests, benchmarks or live inference ran. General heterogeneous workflows,
broader structured memory and evaluated project LoRA remain incomplete or
unverified.

## Reserve concurrent core-memory bytes — 2026-10-28

**Implemented known-byte reservation; runtime unverified.** `sessions.rs` reserves
projected serialized metadata across pending core batches, using validated sizes
from `core_tools.rs`. Actual results must leave other batches' holds intact.
Fingerprint/byte ledgers share canonical call keys and are released atomically;
orphaned or unresolved holds refuse checkpoint publication. Existing core/session
byte ceilings remain unchanged.

Unknown result growth can still cause a charged refusal; there is no automatic
retry, refund, truncation or weight promotion. Legacy empty ledgers remain valid;
older unresolved holds without byte costs fail closed. See
[cognitive network](COGNITIVE_NETWORK.md) for accounting and remaining gaps.
Static compilation, formatting, strict Clippy and whitespace checks plus source
review are the validation scope. No tests, benchmarks or live inference ran.
General orchestration, request coalescing and evaluated project LoRA remain Partial.

## Bridge expert-model steps into the typed core — 2026-10-28

**Implemented bounded expert → typed → dependent-step dataflow; general workflows
remain Partial and runtime unverified.** `expert_compute.rs` parses optional
explicit computation envelopes, while `collective/experts.rs` schedules owned
core work beside models and releases dependencies only after checked admission.
The exact prompt catalog, paid model receipts, original policies, shared slots,
held verification budget and pending fingerprints govern execution.

`sessions.rs` pins call namespaces, reserves pending work durably and refuses
checkpoint publication while any batch is unresolved. `expert_advice.rs` writes
v3 checked-core references and validates them against task memory; v1/v2 reads
remain supported. Advice, summary, tool and memory caps are unchanged. See
[cognitive network](COGNITIVE_NETWORK.md) for protocol limits and remaining gaps.
Static formatting, locked workspace/all-target compilation, strict Clippy and
whitespace checks plus source review are the validation scope. No tests,
benchmarks or live inference ran. Arbitrary mixed graphs, unknown-outcome recovery
and evaluated project LoRA remain incomplete or unverified.

## Keep structured reasoning-role memory — 2026-10-28

**Implemented for client collective handoffs; broader memory remains Partial.**
`reasoning_memory.rs` binds planner/explorer/reflector records to the original
request and references within the existing 2 KiB advice cap. `collective.rs`
replaces prose merges, checks joint capacity before optional role calls, requires
complete structured responses and preserves typed checker feedback. `sessions.rs`
validates marked memory on continuation/checkpoint publication. No truncation,
role-record eviction, quota increase or weight promotion occurs.

Legacy prose is explicitly hashed/omitted when merged into new memory. See
[cognitive network](COGNITIVE_NETWORK.md) for limits and compatibility boundaries.
Validation is static formatting, locked workspace/all-target compilation, strict
Clippy and whitespace checks plus source review. No tests, benchmarks or live
inference ran. General mixed workflows, other legacy memory paths and evaluated
project LoRA remain incomplete or unverified.

## Store structured expert conclusions — 2026-10-28

**Implemented for new expert step summaries; network-wide memory remains Partial.**
`advisory_record.rs` validates bounded claims, suggested actions and uncertainties.
`collective/experts.rs` requires complete structured model responses and performs
no prose truncation. `expert_advice.rs` writes v2 objects while reading v1 legacy
strings as untrusted data. Original root/reference hashes, budgets and caps
remain; no claims become verified facts, permissions or neural weights.

Planner/explorer/reflector and broader session advice are still separate
free-form paths. See [cognitive network](COGNITIVE_NETWORK.md) for schema limits
and failure handling. Static formatting, locked workspace/all-target compilation,
strict Clippy and whitespace checks are the validation scope. No tests,
benchmarks or live inference ran. Runtime compatibility, full mixed workflows
and evaluated project LoRA remain incomplete or unverified.

## Share execution capacity across typed and model experts — 2026-10-28

**Implemented for mixed phases; runtime unverified.** `src/agent/network_slots.rs`
replaces the fixed typed/model capacity split with shared, deadline-bound owned
execution slots. `sessions.rs`, `collective.rs` and `collective/experts.rs`
retain lower configured group limits and acquire permits inside owned futures.
Planner/explorer pairs reserve two slots atomically; preparation, inference and
typed checking remain within the shared local ceiling. Budgets, permissions,
evidence gates and failure accounting are preserved. Unknown provider activity
after a timeout is outside this local semaphore guarantee.

See [cognitive network](COGNITIVE_NETWORK.md) for boundaries and remaining gaps.
Formatting, locked workspace/all-target compilation, strict Clippy and whitespace
checks passed; source review found no concrete budget/permission bypass. No tests,
benchmarks or live calls ran. Throughput and reasoning quality remain unverified;
general heterogeneous dataflow and evaluated project LoRA remain Partial.

## Schedule dependent core computations in one solver response — 2026-10-28

**Implemented bounded core DAG proposals; runtime/provider behavior unverified.**
Solver-only host functions now accept `_cgf_after` (up to three sibling call IDs)
and `_cgf_inputs` whose source is exactly one prior checked `operation_id` or a
sibling `call_id`. A sibling result binding automatically creates a dependency.
Cycles, self references, unknown calls, duplicate ordering edges, invalid source
fields and overlapping decoded target paths refuse the batch before tool charges.
The existing four-operation and eight-bindings-per-operation limits remain.

`src/agent/core_batch.rs` maps proposal IDs to host-generated operation IDs,
resolves prior-memory inputs, and constructs a strict typed graph. It validates
the combined target set before splitting memory and sibling sources. Required
argument placeholders must be valid for their typed operation; SQL query-text
binding and arithmetic expression interpolation remain forbidden. Numeric mode
replaces only a whole expression with one checked number token.

`typed_experts/plans.rs::from_reasoning_graph` reuses the existing bounded graph
parser, rejects model-selected experts/provider selectors and binds every node to
the original root digest. Independent batches retain their simpler existing path.
Graph templates distinguish reasoning-selected candidates from language
translation; neither proves fidelity to the original goal.

`sessions.rs` jointly binds the entire frozen provider graph before individual
policy/operation/verifier reservations. The solver catalog can now advertise
dependency-backed provider capabilities; advertisement alone never makes a
standalone invocation valid. Missing prerequisites refuse whole-plan admission.
The existing rolling checked-evidence scheduler runs independent ready nodes
within the original width and releases dependents as prerequisites complete.
No intermediate model turn is needed for sibling value transfer. Failures stop
new admissions and drain already-admitted owned work under existing cleanup rules.

Provenance sizing uses disposable fixed-length hash markers only. Admission
records distinguish actual prior checked evidence from declared sibling bindings;
they never publish sizing markers as checked results. After the entire batch
succeeds, completion re-resolves each operation from original memory plus checked
sibling outputs, compares the final criterion, and atomically stores actual
source/selection hashes. Existing memory/checkpoint/provenance caps may still
refuse oversized results after charged work; no truncation, retry or refund is
introduced. Current task deadlines and cumulative model/token/tool budgets remain.

This closes same-response typed-core dependencies, not arbitrary neural/typed
workflow graphs, interrupted-provider recovery or evaluated project LoRA.
Formatting, locked workspace/all-target compilation, strict Clippy and whitespace
checks are the validation scope. No tests, benchmarks, live inference, model
activation, installation or recovery execution were run. Speed and reasoning
quality remain unmeasured.

## Reuse checked core results through structured references — 2026-10-28

**Implemented bounded checked-memory inputs; runtime/provider behavior unverified.**
Every solver-only `cgf_core_*` function now accepts an optional `_cgf_inputs`
array of one to eight bindings. Each binding names an earlier finalized core
operation, an optional source JSON pointer, an existing argument target pointer,
and `value` (default) or `numeric_expression` mode. Required argument placeholders
remain present; references cannot add fields, replace the root, overlap targets
or select capabilities/providers. Same-batch, future and missing operation IDs
are unavailable. Qwen remains outside this computation/data-transfer path.

`src/agent/core_memory_bindings.rs` resolves these references from a validated,
frozen copy of the task's checked-result memory before provider selection or
operation charging. Pointer bytes/depth, unique source bytes, copied values,
resolved arguments and provenance are bounded. SQL query-text targets are
forbidden. Numeric-expression mode accepts only a whole plain JSON-number token
and replaces the entire math expression; it does not evaluate model-selected
templates or concatenate executable text. Ordinary value bindings remain data
and must pass the destination's existing typed Work parser.

`core_tools.rs::Memory::outputs` exposes exact finalized JSON result strings after
checkpoint validation. `sessions.rs` retains original canonical proposal arguments
and fingerprints, reserves each destination's ordinary operation/verifier slots,
and records source-result/selected-value hashes and pointer provenance alongside
the provider identity. Known provenance/checkpoint sizes are preflighted before
work. Completion re-resolves against the same pre-batch memory and requires the
checked criterion to match before atomic publication. Existing 2 KiB provider
provenance, 12 KiB memory and 32 KiB checkpoint caps can refuse an otherwise valid
large binding set; these caps are not increased or silently truncated.

This works with restored pinned routes after validated client handoffs. It does
not replay earlier work or raise quotas. It reduces model-mediated value copying;
there is no measured speed or quality claim. References cover finalized core
working memory, not arbitrary retrieved documents, unfinished graphs or a new
permission source. General mixed neural/typed DAGs, independently proven reasoning
quality and evaluated project LoRA remain incomplete or unverified.

Validation is limited to formatting, locked workspace/all-target compilation,
strict Clippy and whitespace checks. No tests, benchmarks, live provider calls,
model activation, installation or recovery execution were run.

## Preserve typed core routes across client handoffs — 2026-10-28

**Implemented bounded exact-route restoration; runtime behavior unverified.**
The client collective can now restore its original typed core routes after a
validated client-tool handoff, allowing the reasoning solver to request further
host computation without a new language-interpretation call. Original model,
token, tool, cycle and same-boot wall budgets remain cumulative. Legacy sessions
without frozen route metadata retain their data-only continuation behavior.

`src/agent/typed_snapshot_storage.rs` writes immutable, task-bound, digest-linked
event chunks in the opening transaction. The checkpoint stores only their SHA-256.
The canonical envelope is capped at 2,500,000 bytes (including escaped inner
metadata); chunks are capped at 8 KiB and restoration has bounded row counts and
a one-second SQLite progress deadline. Module metadata remains capped at 64 KiB,
provider declarations at 1 MiB/256 entries. No workflow bodies, model weights or
client history enter this route snapshot. Hex encoding adds storage overhead;
the existing storage admission margin and database limits still apply.

`typed_experts.rs` restores the original module descriptors, registration limits,
source fingerprints, implementation identities and compact provider declarations.
`typed_experts/providers.rs` rebuilds semantic-version caches and exact bindings
from these frozen routes without reading current manifests. This does not grant
permissions or attest trusted executable behavior. Unknown versions, changed
metadata, incomplete chunks and mismatched digests refuse restoration.

`fabric/modules.rs::fork_retained_owned` validates the complete frozen module set
against trusted retained implementations before binding. Non-native restoration
reuses the original broker's retained pins and shared queues. Native restoration
uses the current exclusive owner and fresh task-bound adapters, never the prior
request's ownership guard. The opening broker UUID remains historical provenance;
the live execution broker may have a different UUID. Exact implementation metadata,
not UUID equality, governs reconstruction. The runtime retains access to the
unowned source registry across its per-request native fork.

`sessions.rs` restores only after checking original configuration, history,
pending opaque handles and the call ledger. It clears reconciled pending handles
only in the local working copy and preserves the stored checksum for the next
compare-and-swap. No prior operation, uncertain result or model call is replayed;
new core requests still pass existing individual policy and budget reservations.
Checked-result memory remains structured, bounded and untrusted as instructions.

Validation: formatting, locked workspace/all-target compilation, strict Clippy
and whitespace checks only. No tests, benchmarks, live inference, model activation,
installation or recovery execution. General-purpose deterministic reasoning,
measured speed/quality and evaluated project LoRA remain incomplete or unverified.

## Reasoning-model requests to the pinned typed core — 2026-10-28

**Implemented bounded solver/core feedback; runtime/provider compatibility
experimental and unverified.** With explicit language-only network routing and
a host-attached typed broker, the opening solver phase can receive fixed
`cgf_core_*` function schemas for available math, inline SQL, sorting, ordering,
path and finite-domain computation. Only independently executable pinned provider
routes are advertised; graph-dependent providers require their existing graph
path. Schemas are host metadata, not capability grants. Qwen interface/presentation
and optional advisory experts receive no host function definitions.

`src/agent/core_tools.rs` parses at most four host proposals per response through
strict JSON and rejects mixed host/client batches, collisions with client tool
names and duplicate call identities. Named/required/disabled client tool choices
do not enable the host catalog. Client-only proposals retain the existing handoff
path. The reasoning adapter must support ordinary function-call proposals; this
change does not relax the intentionally single-target exact-token adapter.

`Plan::from_reasoning_arguments` validates fixed-capability arguments with existing
Work parsers and marks their broader meaning unverified. `sessions.rs` retains
an Arc of the task-opening typed snapshot, binds the entire batch before charges,
then individually authorizes and reserves operation and verifier intent slots
(two per operation) before polling. All calls retain original task/store/config,
wall, queue and width limits; no registry discovery or module/model selection is
accepted from function arguments. Execution reports distinguish reasoning-model
arguments from language translation and never promote a candidate computation
into proof of the original goal.

`collective.rs` intercepts host calls before client handoff, executes the admitted
typed batch, then resumes the same solver cycle using structured checked-result
memory. Model calls, output reservations and operation slots never reset. Host
functions are hidden when continuation/presentation call and minimum output
budgets are unavailable. Canonical fingerprints reject repeated computations.
Task memory is capped at 16 records/12,000 bytes, binds the original root, stores
exact result JSON strings plus argument/criterion/provider digests, and labels
model-selected semantics false. Known argument/metadata/checkpoint sizes are
preflighted before computation using a disposable sizing value that is never
published as a result. Actual feedback is input-admitted before memory publication.
Unknown result growth may still cause bounded terminal refusal after work was
charged; no quota is raised, data truncated, operation retried or charge refunded.
The unchanged combined checkpoint cap remains 32 KiB.

Only complete checked batches enter memory atomically with admission metadata.
Client continuations restore data without replaying computations; executable pins
are not recaptured on continuation, so new host-core requests remain opening-task
functionality. Original client messages/tools and kernel checks remain authoritative.
Standalone graph/provider failure, invalid data and unknown outcomes fail explicitly.
General mixed dataflow, interrupted-provider recovery and optional evaluated LoRA
remain Partial. Static formatting, locked workspace/all-target compilation, strict
Clippy and whitespace checks are the validation scope. No tests, benchmarks, live
provider calls, model activation, system installation or recovery execution run.

## Project checked subvalues into expert inputs — 2026-10-28

**Implemented bounded typed-value projection; runtime/translation semantics
unverified.** `expert_typed_inputs` retains whole-result strings and now accepts
selectors such as `{"operation_id":"totals","pointer":"/0/total"}`. For a
checked result shaped like `[{"total":5}]`, that pointer names the raw value `5`.
This illustrates pointer semantics, not an assumed SQL/provider output schema.
An expert capability can declare up to eight selectors, including different
pointers into one operation; duplicate operation/pointer pairs are rejected.
Empty lists remain independent and unspecified capabilities retain conservative
all-operation dependencies. Existing evidence/graph/reasoning-scope restrictions
remain unchanged.

`src/agent/typed_input.rs` validates the selector schema and graph-compatible IDs.
`translation.rs` checks every source against the same translated graph. Shared
helpers in `typed_experts.rs` and `typed_experts/graphs.rs` reuse bounded RFC 6901
parsing (256 bytes/eight segments), strict JSON validation, canonical array indices
and raw-value traversal. There is no filesystem or provider access in selection.
Missing paths, malformed escaping, scalar traversal and invalid array indices
fail explicitly rather than returning invented or silently missing values.

`src/agent/typed_progress.rs` projects only the requested subvalues into each
expert prompt, preserving raw JSON number spelling. Every projection retains
its source operation, pointer, selected-value digest, full-source digest and
criterion/checker/provider/query provenance. Selection does not independently
verify the broader meaning of the task. Gates in `collective/experts.rs` continue
to wait on real checked operation IDs, regardless of how many pointers use one
source. The actual projected turn is budget checked before its reservation.
The unchanged 32-KiB context cap can reject overlapping/large selections without
truncating them; final typed results and final-solver dependencies remain whole.

This reduces source-level context duplication when only a subvalue is needed;
no latency or quality improvement is measured. Model advice still cannot become
checked-only typed input or grant a capability. General mixed dataflow, interrupted
provider recovery and optional evaluated project LoRA remain incomplete. Static
formatting, locked workspace/all-target compilation, strict Clippy and whitespace
checks are the validation scope. No tests, benchmarks, live calls or recovery run.

## Live checked-input dependencies for model experts — 2026-10-28

**Implemented typed-to-model capability dependencies; general bidirectional mixed
dataflow and interrupted-provider recovery remain Partial; runtime unverified.**
Evidence-mode `typed_graph` translation accepts optional `expert_typed_inputs`,
a map from an additional reasoning capability to the typed operation IDs that
its model workflow needs. Keys must belong to the validated reasoning scope;
IDs must exist in the same graph and lists must be unique/bounded. An empty list
permits independent advice; unspecified capabilities and dependency-only expert
plans conservatively wait for all typed operations. The map is incompatible with
`expert_dependency: "independent"`, selects no implementation or permission, and
remains semantically unverified translation guidance.

`src/agent/typed_progress.rs` and `src/agent/sessions.rs` publish cumulative
host-owned checked results through a bounded latest-value Tokio watch channel.
Only successful operation checks and result audits release IDs. Failure is
published while admitted typed siblings drain; completion follows final assembly.
The channel cannot be populated by deserializing model output. Raw JSON numeric
spelling is retained, with surrounding value whitespace removed. Each operation
stays within its existing 16-KiB result bound; provider projections are bounded
at 2 KiB and per-expert progress context at 32 KiB. The watch stores one latest
snapshot, not an unbounded queue. Partial snapshots are never durable final proofs.

`src/agent/collective/experts.rs` wakes on both model completions and typed progress.
A workflow can begin once its declared checked inputs exist while unrelated typed
and model work continues. Each expert receives only its declared input values;
original messages and constraints remain. `src/agent/graph_schedule.rs` represents
external prerequisite blocking separately from in-flight work, so waiting nodes
consume no model slots. Actual running work still counts against group/per-group/
total limits, including the model partition beside typed execution.

Every newly ready call is rebuilt with actual input and policy/resource/request/
budget checked before reservation or backend preparation. Opening hypothetical
preflight is only an estimate for future dynamic data; a later oversized input
can be refused after earlier calls have been charged. Such failures stop refills
and drain admitted work without replay or refunds. Closed/failed progress fails
explicitly rather than spinning. The root joins both phases, discards temporary
progress context, admits the complete original typed evidence, and only then
continues the final solver/presentation path. Low-width execution remains ordered.
Model advice cannot feed checked-only typed edges or become a permission grant.

Files also include `src/agent/collective.rs`, `translation.rs`, and
`graph_translation.rs`. Static formatting, locked workspace/all-target compilation,
strict Clippy and whitespace checks are the validation scope. No tests, benchmarks,
live model calls, activation or recovery execution; no speedup or quality claim.

## Structured expert-advice working memory — 2026-10-28

**Implemented bounded advisory checkpointing; runtime/recovery unverified.**
`src/agent/expert_advice.rs` stores completed workflow summaries in a strict
versioned record with expert and step IDs, versions, dependencies where present,
partial-output markers and fixed untrusted-advice labels. The record binds its
canonical summary digest to the original query and frozen reference snapshot.
Single/multi-expert shapes reject unknown fields; summaries stay within the
existing 1,200-byte bound and downstream envelopes within 2,048 bytes.

`src/agent/sessions.rs` publishes the record and digest-only admission audit in
one task-claim/checksum transaction. Waiting client-tool checkpoints retain it;
terminal checkpoints clear it with their reference snapshot. Restore validates
root/reference/content identities and one bounded task publication record under
a one-second SQLite scan limit. It does not discover experts, call models, repeat
charges, grant capabilities or convert advice into verified facts. Legacy snapshots
without the optional field retain their original behavior.

`src/agent/collective.rs` supplies this separate structured record to reasoning
roles after workflow completion and on continuation. Planner/reflector changes
to short working advice no longer silently discard the expert results. Language
roles retain their existing reference-body boundary and original client messages.
`src/agent/collective/experts.rs` includes projected envelope metadata and bounded
working advice in solver input preflight before expert costs are incurred.
The unchanged 32-KiB combined checkpoint cap can still refuse large combinations
of typed evidence, references and advisory records; it is never raised or silently
truncated. Existing task input/call/token budgets continue to govern actual turns.

This is temporary task working memory, separate from curated immutable structured
project memory. Model advice is not automatically published as project truth,
used to train an adapter or promoted to neural weights. Optional project LoRA
remains unfinished and independently gated. General heterogeneous dataflow and
interrupted-provider recovery remain Partial. Static formatting, locked workspace/
all-target compilation, strict Clippy and whitespace checks are the validation
scope. No tests, benchmarks, live inference, activation or recovery execution.

## Rolling model-expert dependency execution — 2026-10-28

**Implemented completion-driven expert scheduling; runtime/performance unverified.**
`src/agent/collective/experts.rs` now refills expert capacity after each completed
result set instead of waiting for unrelated calls in the previous wave. Within-
expert step edges and cross-expert manifest prerequisites retain their original
meaning. In-flight coordinates count against shared group/per-group/global limits,
including the reduced model partition during concurrent typed work.

All requests and exact role routes in a launch batch are validated before its
first durable call reservation. Lifecycle preparation and inference then live in
locally owned futures that are polled together; preparing a new route cannot
suspend polling of calls holding admission permits. Per-call preparation and
generation retain their configured timeouts and original task deadline. Temporary
resource unavailability defers refill while active work can free capacity; an
unserviceable idle graph fails explicitly rather than spinning or changing limits.

An overlapping planner/explorer pair occupies two slots until both settle. Both
role results retain completion accounting even when a sibling fails. Later Noesis
uses the recorded pair without duplicate inference. Per-step completion/failure
audits replace the whole-wave completion event; final workflow summaries retain
their bounded structured advice, trust labels and launch-batch counts. Model
outputs remain advisory and cannot satisfy checked-evidence dependencies.

Reservation, preparation, provider and audit failures stop new launches while
already-admitted owned work drains. Partial reservation failures remain charged
and never dispatch or replay their incomplete batch. Parent cancellation and
unknown physical provider outcomes retain existing cleanup limitations. Original
policy, presentation/solver budget preflight, typed-verifier slot holds and frozen
model selection remain. This removes model-wave barriers, not provider queueing
or native lifecycle serialization. General per-node heterogeneous dataflow and
interrupted-provider recovery remain Partial. Static formatting, locked workspace/
all-target compilation, strict Clippy and whitespace checks are the validation
scope. No tests, benchmarks, live model calls, activation or recovery run.

## Rolling typed dependency execution — 2026-10-27

**Implemented rolling typed scheduling; runtime/performance unverified.**
`src/agent/sessions.rs::PreparedTypedWork::execute` now polls a bounded set of
locally owned operations and refills available slots after each completion set.
A dependent operation can start after its own prerequisites pass compiled checks,
while unrelated slower operations remain in flight. It no longer waits for the
entire previous ready wave. All currently ready completions are processed before
new launches, so an observed sibling failure prevents further scheduling.

`src/agent/graph_schedule.rs` represents in-flight nodes explicitly and counts
them against total, group and per-group caps. Running work cannot be selected
again and never satisfies a checked dependency. `src/agent/collective/experts.rs`
keeps its existing wave behavior with no in-flight nodes in its snapshots.
Typed readiness snapshots include pending, running and checked-complete IDs;
checked outputs alone feed argument bindings. Original provider proofs, source
freezes, charge-before-dispatch accounting and final declaration-order assembly
remain. Bounds still come from the original admitted typed width, including any
reduction for concurrent model work.

Binding, provider, audit and clock errors are latched: new launches stop and every
already-admitted in-flight future settles before the first error propagates.
No operation is retried or refunded. Parent cancellation still follows existing
owned cleanup; a timeout does not independently prove physical provider stop.
This removes a source-level wave barrier, not provider queueing, worker limits or
lifecycle serialization. Model-expert workflows still use bounded waves, and
arbitrary heterogeneous per-node dataflow/interrupted-provider recovery remain
Partial. Static formatting, locked workspace/all-target compilation, strict Clippy
and whitespace checks are the validation scope. No tests, benchmarks, live calls,
model activation or recovery execution were performed; no speedup is claimed.

## Overlap independent model-expert workflows with typed work — 2026-10-27

**Implemented bounded independent workflow overlap; arbitrary mixed DAG Partial,
runtime unverified.** Evidence-mode interpretation accepts optional
`expert_dependency: "typed_results" | "independent"`, defaulting to typed results.
It applies only to optional model-expert advisory workflows. An independent
workflow must use original request/context inputs rather than the pending typed
outputs; the primary Noesis solver still waits for both paths. This declaration
is advisory translation, not independent proof of semantic independence.

`src/agent/collective.rs` can join typed execution with the selected model-expert
workflow when at least two subtask slots and a nonempty additional-expert scope
are available. It partitions configured width between typed and model work, never
increases admitted typed width, and reuses the completed expert result afterward.
No duplicate workflow is attempted when the independent attempt returns no plan.
Serial/low-width and dependent requests retain their ordered path.

`src/agent/collective/experts.rs` clamps every expert ready wave and its optional
advisory overlap to the model partition. Pending typed-verification slots remain
held during expert-workflow tool admission. Each model wave retains its original
policy, route selection, durable call reservation and provider resource checks;
typed invocations are charged before the joined phase. Both futures settle before
failure propagates, without sibling-error cancellation, replay or refunds. Parent
request cancellation can still interrupt the joined futures under existing cleanup.

`src/agent/sessions.rs` admits evidence against the exact bounded count of already
charged independent model calls, preserving the original task counters.

After both paths finish, actual checked-evidence input is re-admitted before later
reasoning, and model advice retains its untrusted status. Qwen remains language
interface/presentation under explicit network routing. No provider concurrency or
latency improvement is established: queues and lifecycle locks may serialize work.
This supports concurrent typed and model workflows with a declared phase edge;
arbitrary per-node heterogeneous dataflow and interrupted-provider recovery remain
incomplete. Static formatting, locked workspace/all-target compilation, strict
Clippy and whitespace checks are the validation scope. No tests, benchmarks, live
model calls, recovery execution or model activation performed.

## Scope additional expert activation after typed coverage — 2026-10-27

**Implemented bounded routing partition; translation semantics/runtime unverified.**
Evidence-mode translation accepts optional `reasoning_capabilities` for additional
model-expert routing. By default this is the full required capability set minus
the typed computation's capabilities. An explicit list may overlap typed coverage
when additional reasoning is needed in the same domain. It must be unique, contain
at most 16 existing requested capabilities, and together with typed coverage cover
the entire request. The field is refused outside evidence usage and cannot name
models, implementations, providers or permissions.

`src/agent/typed_experts/translation.rs` validates and derives this partition.
`src/agent/collective.rs` uses a routing-only clone of the interpretation for
opening-catalog expert selection; `src/agent/collective/experts.rs` uses the same
scope when binding workflows. An explicitly empty scope skips optional model
experts instead of invoking the legacy unqualified fallback. Versions are retained
for included capabilities. The full original interpretation, constraints, request
and checked evidence remain available to primary Noesis reasoning. Scope decisions
are recorded with hashes and an explicit unverified-semantics label.

This avoids scheduling optional model experts merely to repeat planned typed
coverage, without claiming translation proves the broader capability is solved.
Explicit overlap allows additional same-capability reasoning. Existing expert
dependencies, budgets, policies, concurrency limits and provider pins remain.
Client continuations retain frozen expert context and restored checked evidence;
this one-use selection scope does not trigger new expert discovery on continuation.
General mixed-node execution and interrupted-provider recovery remain incomplete.
Static formatting, locked workspace/all-target compilation, strict Clippy and
whitespace checks are the validation scope. No tests, benchmarks or live calls.

## Mixed capability coverage and relevant expert activation — 2026-10-27

**Implemented capability routing scope; general heterogeneous DAG Partial, runtime
unverified.** With `typed_usage: "evidence"`, the language interface may translate
a complete intermediate goal/batch/graph whose non-empty capability set is a
subset of the full request. The complete original interpretation and remaining
reasoning capability versions are retained for Praxis expert selection and the
Noesis workflow. Every typed capability must still be declared in that full set;
unknown selectors, clarifications and typed version requests remain refused.
Default/final usage still requires exact complete capability coverage.

For example, an interpretation may request `math.evaluate` plus a published
domain-reasoning capability, compute the fully specified arithmetic as typed
evidence, and select a compatible pinned domain workflow for the remaining
reasoning. This is a routing contract, not a benchmark or a guarantee that the
domain expert is installed, competent or independently verified.

`src/agent/typed_experts/translation.rs` and `graph_translation.rs` enforce the
usage-specific scope; `src/agent/sessions.rs` advertises matching instructions.
`src/agent/expert_workflow.rs` no longer activates an arbitrary dependency-free
workflow when explicit capability requirements have no compatible binding. The
legacy unqualified route remains only for interpretations without capability
requirements. Explicitly unmatched work stays with the primary reasoning path;
capability declarations never grant permissions or prove capability coverage.

This supersedes the exact-set restriction for intermediate evidence only.
Existing bounded overlap, checked-evidence restoration, task charges, deadlines
and language-model boundaries remain. Arbitrary mixed-node interleaving and
interrupted provider recovery remain incomplete. Static formatting, locked
workspace/all-target compilation, strict Clippy and whitespace checks are the
validation scope. No tests, benchmarks or live provider/model calls performed.

## Restore finalized checked evidence for client continuations — 2026-10-27

**Implemented bounded evidence restoration; interrupted provider execution and
general mixed DAG recovery remain Partial; runtime unverified.**
`src/agent/sessions.rs` now publishes the structured checked-result envelope and
its version-2 admission audit in the same task-claim/checksum transaction after all
per-operation verification charges. A combined-checkpoint size preflight precedes
those charges; neither the 16,384-byte envelope nor the 32,768-byte session limit
is increased. Partial charges retain only a blocking marker.

`src/agent/typed_evidence.rs` rejects duplicate/unknown fields, malformed identities,
unknown capabilities, duplicate operation IDs, invalid provider projections and
mismatched root/envelope/result digests. Raw values retain their exact JSON number
spelling; result hashes cover the value excluding surrounding JSON framing
whitespace. Original provider-output digests remain in the execution audits.
Results retain their original untrusted-data status; a digest is an integrity link,
not an independent signature or a fresh proof of computation.

`src/agent/collective.rs` restores validated evidence when continuing the original
client task, including tool-result continuations. The original message-history
binding, same-boot clock, calls, tool charges and root policy still apply. The
restoration query requires one task-specific finalized admission record, has a
bounded payload/row count and a one-second SQLite progress limit. Restoration
records a digest-only audit and never resolves providers, executes computations,
recharges checks, grants capabilities or refreshes task limits. Reasoning receives
the envelope again; language roles retain their existing reference-body boundary.

Legacy hash-only or partial admission, missing/ambiguous audit records and changed
evidence remain refused. This supersedes the blanket refusal of all finalized
typed-evidence continuations, not the refusal to replay interrupted execution.
The final natural-language answer remains semantically unverified. No automatic
model training or raw prose memory is added; the saved object is a bounded result
schema. Static formatting, locked workspace/all-target compilation, strict Clippy
and whitespace checks are the validation scope. No tests, benchmarks, live
inference, recovery execution, model activation or installation performed.

## Overlap typed work with independent Noesis advice — 2026-10-27

**Implemented bounded cross-kind overlap; general mixed DAG and recovery Partial,
runtime unverified.** For translated intermediate typed evidence in RESEARCH mode,
`src/agent/collective.rs` may run typed computation alongside the independent
planner/explorer pair when configured subtask width is at least three. Both model
calls and every typed invocation are reserved before either path runs. Model route
preparation completes before inference; typed concurrency is reduced to the
remaining width (total minus two), never increased above its original admission.
Original task deadlines, policy, provider checks and cumulative budgets remain.

Both paths settle before failures propagate, and model completion accounting runs
even if typed work fails. The recorded pair is reused by the later Noesis phase;
`src/agent/collective/experts.rs` refuses to schedule another pair while it is held.
Reasoning in the overlapping pair receives only original interpretation/context,
not unavailable typed outputs. Expert steps and the final solver receive checked
evidence afterward, with full actual-input admission.

`src/agent/sessions.rs` caps the owned typed executor's width and explicitly
accounts for zero or two already-reserved advisory calls when admitting evidence.
The optional expert overlap preview now returns an empty wave for zero remaining
slots, preserving serial/low-width behavior after shared scheduler integration.
This corrects a source-level zero-capacity scheduling regression.

Provider queues or lifecycle locks may still serialize work; no physical resource
isolation or speedup is established. Only this explicitly independent pair
overlaps typed work; arbitrary interleaved heterogeneous graphs and evidence
restoration remain incomplete. Static formatting, locked workspace/all-target
compilation, strict Clippy and whitespace checks are the validation scope.
No tests, benchmarks or live model/provider calls were run.

## Checked typed evidence in the reasoning workflow — 2026-10-27

**Implemented one-way typed-to-reasoning flow; continuation and unified DAG
Partial, runtime unverified.** The language envelope accepts `typed_usage: "evidence"`
with one complete typed goal, batch or graph. CGF executes it through the opening
provider snapshot, admits each operation's compiled-check result under the existing
per-operation verifier tool charge, and sends a bounded structured envelope to
reasoning roles. Raw JSON values are serialized without converting through `Value`,
so numeric spellings remain intact. Evidence includes operation and provider
identity, criterion and result digests, and an explicit untrusted-data label.

Noesis/advisory model roles receive this evidence with their assigned input. The
language interface keeps its existing boundary. Successful operation checks do
not establish translation meaning or verify the model's final answer; the ordinary
conversation checker cannot promote a candidate to verified on this path. The
original call, token, input, wall and tool budgets apply, including final language
presentation reservation.

The opening checkpoint stores only the evidence digest. If a response hands off
to client tools, continuation currently fails closed because the checked envelope
is not restored; typed work is not silently replayed. A combined typed/model DAG
and durable evidence restoration remain incomplete. Static formatting, locked
workspace/all-target compilation, strict Clippy and whitespace checks only; no
tests, benchmarks or live inference.

## Checked typed evidence before model reasoning — 2026-10-27

**Implemented staged typed-to-reasoning bridge; general mixed DAG Partial, runtime
unverified.** The client interpretation envelope accepts optional
`typed_usage: "evidence"` alongside one existing typed goal/batch/graph. The default
remains `"final"`. Evidence usage requires complete, unambiguous intermediate
computations with all input data; it cannot select a model, provider or permission.
The stable public Interpretation schema is unchanged.

`src/agent/collective.rs` executes the admitted typed phase, then supplies checked
operation results to expert/model reasoning under the same task. Expert selection
uses the original interpretation. Typed nodes retain their bounded parallel waves;
model experts and eligible Noesis advisory roles retain theirs. The bridge is an
explicit phase dependency: reasoning starts after typed checks. It does not yet
interleave independent model and typed nodes in one heterogeneous ready wave.

`src/agent/sessions.rs::admit_typed_evidence` validates opening generation, root
request, phase counters, remaining original clock, policy and held verifier slots.
It serializes a structured envelope capped at 16,384 bytes with operation IDs,
raw JSON values, criterion/result hashes, checker and provider identities. Raw
values serialize directly without a floating-point conversion; reasoning receives
the envelope as labeled data. Each operation consumes its existing verification
slot. Actual role requests, including evidence, still pass original cumulative
input/token/call admission; oversized evidence fails explicitly without truncation.
Qwen receives interpretation/presentation work, not these additional reasoning
reference bodies. Original client messages remain preserved.

Operation checks do not verify translation semantics, the complete natural goal,
or the final model answer. Mixed-path positive generic checks cannot promote its
final answer to independently verified. A durable hash marker is recorded with
the first evidence-check charge; repeated admission and unsupported subsequent
continuation are refused rather than rerunning providers or silently losing
evidence. Checked-envelope recovery and multi-turn client-tool continuation for
this new mixed path remain incomplete. Existing final-only routes retain their
prior behavior.

Files: `src/agent/typed_experts/translation.rs`, `src/agent/sessions.rs`,
`src/agent/collective.rs`. Static formatting, locked workspace/all-target
compilation, strict Clippy and whitespace checks are the validation scope. No
tests, benchmarks, live inference, installation or model activation performed;
no latency or quality claim.

## Shared dependency readiness with explicit evidence kinds — 2026-10-27

**Implemented shared scheduling foundation; heterogeneous execution Partial.**
`src/agent/graph_schedule.rs` owns bounded host-only node/edge readiness with
`Advisory` and `Checked` completion kinds. Checked edges refuse advisory results;
advisory edges accept either kind without granting permissions. Node indexes are
local to the validated host-built graph, not model-selected global identifiers.
The primitive validates references, duplicate edges and cycles, caps graphs at
16 nodes and ready waves at four, and preserves round-robin group/per-group caps.
A node selected in the current wave never satisfies another pending node's edge.

`src/agent/sessions.rs` uses it for typed dependency waves with checked-only
edges and stable operation order. `src/agent/collective/experts.rs` maps model
workflow steps and cross-expert prerequisites into the same primitive, preserving
the requirement that every prerequisite expert step finish before dependent work.
Routes, budgets, policy checks, dataflow resolution and output checks remain owned
by their existing executors. Completed typed nodes enter only after compiled
checks; successful model steps enter only as advisory. This shares readiness, not
verification claims.

A unified external mixed-plan envelope, cross-kind evidence bindings, combined
route admission and interrupted recovery remain incomplete. Existing typed and
model executors still dispatch separately. No tests, benchmarks or live model calls
were run; static formatting, workspace/all-target compilation, strict Clippy and
whitespace checks are the validation scope. No speedup or quality claim.

## Concurrent preparation across expert runtimes — 2026-10-27

**Implemented bounded expert scheduling; runtime unverified.**
`src/agent/collective/experts.rs::reserve_expert_wave` now prepares all selected
expert runtimes concurrently after the complete wave's durable call reservations.
The wave remains capped at four calls. Exact model routing, each expert's runtime,
resource admission and original task deadline are retained. All preparation
outcomes settle before error propagation or route assignment; any failure prevents
that wave's generation, without retries or call refunds. Native lifecycle locks
still serialize loads, and provider queues may serialize inference.

The model-advisory and typed-provider graphs remain separate schedulers. A unified
mixed DAG still requires host-owned node/result envelopes, frozen model/provider
routes and explicit cross-kind evidence dependencies; concurrent preparation alone
does not implement that bridge. Qwen remains restricted to language roles when
the explicit language profile is configured.

Static formatting, locked workspace/all-target compilation, strict Clippy and
whitespace checks passed. No tests, benchmarks or live model calls; no measured
speedup or reasoning-quality claim.

## Concurrent client route preparation — 2026-10-27

**Implemented scheduling mechanics; runtime and speed unverified.** Already
reserved client role waves now poll preparation concurrently for up to four pinned
routes (`src/agent/mod.rs`). Each preparation retains task authorization, resource
admission and the original deadline. All started preparations settle before any
error propagates; a failed wave starts no generation and is never retried here.
The owned-future join accepts borrowed routes (`src/reasoning/parallel.rs`), without
detached tasks. Native lifecycle mutation locks still serialize model loads;
backend queue limits may serialize other work. Cancellation can leave provider
outcomes unknown, as before. This does not add implicit model activation rights.

Validation uses formatting, locked workspace/all-target compilation, strict Clippy
and whitespace checks only. No tests, benchmarks or live provider calls. Mixed
neural/provider graphs and interrupted graph restoration remain Partial.

## Frozen typed provider prerequisite routing — 2026-10-27

**Implemented bounded routing mechanics; mixed neural/provider execution and
interrupted restoration Partial; runtime unverified.** Typed graph routes jointly
select opening-catalog providers, matching each manifest prerequisite against a
direct predecessor's selected expert ID/version. A 4,096-probe bounded search can
backtrack earlier selections. Immutable host-only route proofs precede dispatch;
checked predecessor outputs gate dependent calls and independent ready work retains
bounded concurrency. No prerequisite arguments or edges are invented.

Files: `src/agent/typed_experts/providers.rs`, `plans.rs`, `graphs.rs`,
`src/agent/typed_experts.rs`, `src/agent/sessions.rs`. Provider/result identities
are retained in bounded audits; existing task charges and deadlines remain.
This supersedes earlier blanket refusal of manifest dependencies, not the refusal
of simultaneous model/provider bindings. See
[provider prerequisites](COGNITIVE_NETWORK.md#frozen-typed-provider-prerequisites).
Validation: formatting, locked workspace/all-target compilation, strict Clippy and
diff whitespace checks. No tests, benchmarks or live inference run; no speed or
reasoning-quality claims.










## Natural typed graphs and exact client language-call reduction — 2026-10-27

**Implemented translation/call-scope mechanics; broader mixed network Partial,
runtime unverified.** Architecture sections 4, 6, 7 and 9:
`src/agent/typed_experts/graph_translation.rs` strictly parses model-proposed
one-to-four-operation graphs, excludes implementation/version selectors, requires
exact capability coverage/no clarification, bounds the serialized graph and
reuses exact graph validation. `src/agent/typed_experts/translation.rs` adds the
mutually exclusive client-only `typed_graph` extension and prompt contract without
changing public Interpretation/Engine formats.

`src/agent/typed_experts/plans.rs`, `goals.rs` and `graphs.rs` preserve original
source hashes and translated origin for initial and dynamically resolved Work.
No resolved criterion or successful check promotes natural meaning to verified.
`src/agent/sessions.rs` admits exact programs at zero model calls and translated
programs after one interpretation call, then checks final presentation at one/two
calls respectively. All original invocation/final-check tool charges, clocks,
provider snapshots and task-claim CAS guards remain.
`src/agent/collective.rs` removes the redundant exact-input interpretation call
and its overlap helper. Exact programs use only final language presentation;
translated programs use interpretation then presentation. Configured typed
concurrency is available in the typed phase without a held language slot.
This reduces the source-level call count for eligible exact client work; it does
not establish wall time, model efficiency or reasoning quality.

No new capability, protocol/schema, budget, retry, model load, training, automatic
promotion or restore path is added. Manifest dependency/model combinations, mixed
neural/provider execution, interrupted recovery and measured quality/performance
remain incomplete. No tests, benchmarks, live inference, provider/model operations,
installation or recovery execution were run. Formatting, locked workspace/all-target
compilation, strict Clippy and diff whitespace checks passed.

## Exact typed dependency graphs and checked dataflow — 2026-10-27

**Implemented bounded exact graph scheduling/dataflow; mixed/natural-language
network Partial, runtime unverified.** Architecture sections 4, 6, 7 and 9:
`src/agent/typed_experts/graphs.rs` validates strict 32,000-byte, one-to-four-node
DAGs, fixed capabilities, existing schema-valid argument templates, exact provider
selectors, dependencies and disjoint bounded RFC 6901 bindings. Only checked source
results can enter existing argument fields. SQL query text cannot be a binding
target; math expression bindings require a whole plain numeric token. Original
and resolved arguments pass the same typed domain validation with bounded source
expansion, copied values and argument bytes. `src/fabric/modules.rs` exposes the
existing request-bound validator within the crate; initial plan admission and
resolved arguments apply it before provider execution, without granting authority.

`src/agent/typed_experts/goals.rs` supplies a fixed-capability argument adapter and
protects graph syntax from language rewrites. `src/agent/typed_experts/plans.rs`
captures graph identity, declared IDs, dependency-source output freezes and the
strict final-output contract. `src/agent/sessions.rs` keeps the original complete
invocation charges, uses dependency-ready owned waves with the same total/expert
limits and shared deadlines, audits each binding before dispatch (including source
result AND criterion hashes), and restores declared order for aggregate final
checking. Resolved arguments cannot change the admitted capability/origin, expert
selection, module pin or grants. Consumed source values must remain exactly the
ones used during execution; alternative valid witnesses cannot invalidate the
reported dataflow. Per-operation final checking and no-replay/refund behavior remain.

No protocol/schema, code/model permission, model activation, trained weights or
persistent plaintext project-memory path is added. Natural graph translation,
manifest dependency/model combinations, interrupted restore, physical completion
and measured quality/speed remain incomplete. Exact graph templates require valid
concrete placeholders; later data that violates a domain fails without fallback.
No tests, benchmarks, live providers, installation, model operations or recovery
execution were run. Formatting, locked workspace/all-target compilation, strict
Clippy and diff whitespace checks passed.

## Frozen manifest-bound client typed providers — 2026-10-27

**Implemented independent typed bindings; dependent/mixed network Partial,
runtime unverified.** Architecture sections 4, 6, 7 and 9:
`src/agent/typed_experts/providers.rs` captures at most 256 active verified
manifests and 1 MiB of compact provider metadata from the opening transaction,
retains exact module pins and resolves capability/expert/module versions without
later registry reads. `src/registry/providers.rs` exposes its existing pure full
binding/descriptor validator within the crate; no Engine recovery authority is
borrowed. Canonical manifest hashes and complete declared capability sets are
checked; metadata/weights/competence are not self-attested.

`src/agent/typed_experts.rs` links module/provider metadata digests, prefers stable
matching published bindings, refuses declared but unsupported/unavailable routes,
and reserves exact pins for bound calls with no alternate-provider fallback.
Legacy generic host routes remain only where no provider declaration covers the
capability. A bounded client-specific pre-dispatch audit records task/operation/
root/criterion/snapshot/expert/capability/module linkage, before broker intent.
`src/agent/sessions.rs` preserves opening transaction capture and validates every
plan entry against the frozen provider catalog before invocation charges/polling.
`src/agent/typed_experts/plans.rs` permits optional exact expert/version and bounded
semantic capability requirements only in original exact batch operations;
translated entries always leave these selectors unset. Original grants, deadlines,
concurrency, no-replay rules and per-operation result/presentation checks remain.

Manifests with expert dependencies or simultaneous inference-model bindings are
explicitly refused, not marked executed. Typed dependent/mixed execution,
calibrated ranking, interrupted restore and measured reasoning/performance remain
incomplete. No permission, code registration, runtime schema/protocol, model load,
training or promotion is introduced. No tests, benchmarks, live providers, model
operations, installation or recovery execution were run. Formatting, locked
workspace/all-target compilation, strict Clippy and diff whitespace checks passed.

## Independent composite typed client requests — 2026-10-27

**Implemented bounded independent plans and waves; dependent network Partial,
runtime unverified.** Architecture sections 4, 6, 7 and 9:
`src/agent/typed_experts/plans.rs` validates one-to-four-operation exact
`typed-batch:` inputs and translated plans, preserving distinct root/source/
criterion identities. Strict JSON, IDs, complete route availability, per-domain
limits, 32,000-byte batch/translated aggregate inputs and a 16,384-byte result cap
bound the plan. Nested batches, unknown/dependency fields and partial result sets
are refused. The existing serde_json dependency enables `raw_value`; bounded
strict validation precedes raw value wrapping/extraction, preserving numeric text
through assembly and final comparison without decimal rounding aliases. Legacy
single-result formatting remains unchanged.

`src/agent/typed_experts/translation.rs` accepts mutually exclusive `typed_goal`
or independent `typed_batch` extensions, requires an exact declared capability set,
and rejects ambiguity/unsupported versions. `src/agent/typed_experts/goals.rs`
protects exact batch syntax from language rewriting.
`src/agent/sessions.rs` validates the whole plan, requires two internal tool slots
per operation and charges every invocation before polling. One immutable snapshot
is shared through owned waves bounded by total/expert concurrency, subtracting
one language slot during opening overlap. All waves retain one typed deadline
and the original root clock. Started siblings settle before failure propagation;
later waves do not start after an error. No uncertain operation is replayed and
unused reservations are not refunded. Final checks are charged per operation and
require exactly the original ID set plus each retained numeric/JSON criterion.
`src/agent/collective.rs` retains the existing two language calls and connects
batch plans to the same opening/presentation route. Natural translations remain
unverified for original semantics. Built-in worker concurrency still defaults to
one, so queued execution may serialize even when futures overlap.

No model/provider/executable permissions, protocol/schema changes, automatic
activation or learned weights are added. Typed dependency graphs, output
substitution, manifest binding, interrupted recovery, physical resource guarantees
and measured speed/quality remain incomplete. No tests, benchmarks, live inference,
model operations, installation or recovery execution were run. Formatting, locked
workspace/all-target compilation, strict Clippy and diff whitespace checks passed.

## Client language-to-typed request translation — 2026-10-27

**Implemented bounded translation mechanics; semantic fidelity and broader
network Partial, runtime unverified.** Architecture sections 4, 6, 7 and 9:
`src/agent/typed_experts/translation.rs` parses a client-only optional `typed_goal`
without changing the public Interpretation or Engine format. It allows one of
six fixed capabilities, bounded object arguments, one matching requested capability,
no unresolved clarification and no unsupported semantic version requirement.
Strict JSON/domain validation rejects hidden selectors, duplicate keys and extra
schema fields. Original exact typed syntax cannot be rewritten.

`src/agent/sessions.rs` advertises available opening capabilities only within the
existing first-turn/tool budget boundary, validates translated work after the
interface result, and preserves pinned routes, original CAS charges and deadlines.
`src/agent/typed_experts/goals.rs` separates the original-source hash from the
canonical criterion hash and privately marks translation origin. Exact typed
requests retain their previous original-criterion behavior. `src/agent/collective.rs`
uses translated typed work without model-backed reasoning calls when eligible;
translation and dependent execution remain sequential. Exact-input overlap remains.

Translated dispatch/results/presentation explicitly record that original meaning
is unverified. Computation and final output must pass the translated criterion,
but final task verification remains absent and status stays `unverified`. There
is no semantic-equivalence proof, new permission, executable/model/provider
selector, replay/refund, fresh budget, model activation or learned adaptation.
Raw translated criteria are not new persistent project memory. Existing typed
output/deadline limits, role isolation and external-tool ownership remain.
Composite translation, manifest binding, interrupted recovery and measured
language quality/speed remain incomplete. No tests, benchmarks, live inference,
model operations, installation or recovery execution were run. Formatting, locked
workspace/all-target compilation, strict Clippy and diff whitespace checks passed.

## Typed client capabilities and independent opening wave — 2026-10-27

**Implemented exact-input adapters and bounded wave; broader network Partial,
runtime unverified.** Architecture sections 4, 6, 7 and 9:
`src/agent/typed_experts/goals.rs` converts original exact arithmetic/SQL/sort/
order/path/CSP requests into typed work with strict JSON/domain checks.
`src/verification.rs` and `src/verification/path.rs` construct deterministic
sort/order/shortest-path candidates without changing independent acceptance rules.
Typed diagnostics alone cannot approve results. SQL is checked by bounded original
inline-task re-execution through the same SQL adapter used by the bundled worker;
finite assignments must satisfy the original criterion.
No CSP failure is reported as an unsatisfiability proof.

`src/agent/sessions.rs` charges and detaches a one-use prepared operation from the
active lease, retains original Work with its checked value through presentation,
and charges/checks the actual final answer. `src/agent/typed_experts.rs` bounds
queue admission, dispatch and verification with one deadline and a one-call grant.
`src/agent/collective.rs` overlaps interface and typed work when configured
concurrency is at least two, reserving both before polling and awaiting both
outcomes before propagating errors. One-slot execution stays sequential. Eligible
typed routes skip model-backed expert/reasoning roles and do not reselect manifests.
Two internal slots are required for expert work plus final checking; required or
named external tools retain the ordinary client path. Qwen gets a strict output
contract and invalid presentation fails without a retry/fallback or fresh budget.

`src/security.rs` adds compiled task-local SQL and finite search to the bounded
client policy; host attachment and exact original input remain necessary.
`src/fabric/modules/process.rs` aligns unreachable-path diagnostics and checked
i128 finite linear sums with the independent checker. This supersedes the preceding
arithmetic-only/unchecked-presentation limitation. Model calls remain the original
interpretation/presentation calls, not new always-resident models. No internal
IPC or durable schema change is made; raw typed inputs/results stay in process
memory and ordinary audits retain hashes/identities only. Natural-language typed
translation, manifest bindings, composite typed requests, interrupted restoration,
physical resource enforcement and measured speed/quality remain incomplete.
Built-in worker concurrency remains one. No tests, benchmarks, live providers,
model operations, installation or recovery execution were run. Formatting, locked
workspace/all-target compilation, strict Clippy and diff whitespace checks passed.

## First-turn typed client arithmetic experts — 2026-10-27

**Implemented arithmetic route; broader typed client network Partial, runtime
unverified.** Architecture sections 4, 6, 7 and 9: `src/agent/typed_experts.rs`
retains opening host-module routes, hashes bounded identity/implementation/limit
metadata and dispatches a one-grant typed arithmetic request with no replay after
intent. `src/agent/mod.rs` exposes a same-Store trusted-host broker attachment and
binds native module forks to the existing exclusive task owner. `src/agent/sessions.rs`
captures and audits the snapshot in the opening transaction, charges the internal
invocation through the existing active-claim/checksum CAS and audits result hashes.
`src/security.rs` allows the compiled pure `math.evaluate` capability in the client
policy; attaching a broker and exact original arithmetic input remain required.
No client/model metadata registers implementation code or executable paths.

`src/agent/collective.rs` routes eligible first-turn exact arithmetic through
interpretation → typed provider → presentation, skipping model-backed reasoning
roles and workflows. Required/named external tools retain their client path.
Original budgets/deadline and independent final-answer verification remain;
compiled parser agreement on the internal value does not verify Qwen's wording.
The HTTP executable shares the Engine registry under `--typed-module-worker`
when an explicit language profile is configured. An approved native policy's
`typed_module_worker` setting installs a separate client registry so the Engine's
native template remains empty; client process modules bind to task ownership.
No model load is added.

Only arithmetic is connected; natural-language typed input translation, other
capabilities, manifest-backed client provider selection and typed catalog recovery
remain incomplete. Snapshots stay in process memory; tool continuations never
repin them. No automatic retry/refund, permission self-promotion or success stub
is introduced. Metadata hashes do not attest executable behavior. Built-in worker
concurrency remains one and no performance improvement is claimed. Formatting,
locked workspace/all-target compilation, strict Clippy and diff whitespace checks
passed. No tests, benchmarks, live providers, model operations or installation
were run.

## Restrict client language and advisory request scope — 2026-10-27

**Implemented request projection; runtime unverified.** Architecture sections 4,
6 and 9: `src/agent/collective.rs` omits client tool definitions from every
non-solver request while preserving full validated conversation history and
explicit no-tool controls. Solver proposals retain their original advertised
catalog. With an explicit language profile, interface/presentation requests carry
only supplied advice/result and a pinned-reference digest in their appended host
context; expert plans and retrieved bodies remain available to reasoning roles.
Legacy shared-model reference context remains unchanged. Preflight, exact-byte
reservations, original budgets, compiled final-answer checking and admission
still apply. This reduces repeated tool-schema/reference bytes, not measured
latency or physical memory use; original transcripts remain potentially large.
The digest is not a truth/weight attestation. No permissions, model calls,
training, protocol/schema changes or runtime activation are added. Client typed
provider execution and runtime speed verification remain incomplete. Formatting,
locked workspace/all-target compilation, strict Clippy and diff whitespace checks
passed. No tests, benchmarks or live inference were run.

## Select client experts from the frozen opening catalog — 2026-10-27

**Implemented discovery; partial network integration, runtime unverified.**
`src/agent/session_context/experts/catalog.rs` freezes up to 256 active expert
records and exact registered model snapshots in the opening transaction, bounded
to 16 MiB of encoded metadata. This immutable catalog stays in a one-use
`src/agent/sessions.rs` lease; only its digest and the selected subset are durable.
After initial interpretation, `src/agent/collective.rs` selects exact requested
capability versions and complete prerequisite closures without live registry reads
or another model call. Configured language/native/resource declarations filter
routes; dispatch admission remains independent. Whole candidate groups must fit
the existing three-entry/8,000-reference-byte/4,096-pin-byte bounds; unsupported or
oversized candidates yield to later candidates. Schema memory survives selection;
optional retrieval references and matching pins are restored together if they fit.
Selected context and audit hashes are saved with the active claim/checksum CAS,
preserving original calls, tokens, tool allowance and deadline. Tool continuations
reuse the subset. Legacy/catalog-refusal paths retain opening query-ranked context.
Encoded bounds do not enforce physical RAM use; the digest does not attest weights
or competence. Full catalog recovery, client mid-reasoning crash recovery, larger
graphs and runtime speed/quality verification remain incomplete. No training,
LoRA, permission expansion or automatic activation is added. Formatting, locked
workspace/all-target compilation, strict Clippy and diff whitespace checks passed.
No tests, benchmarks or live backend operations were run.

## Capture complete client expert groups before optional retrieval — 2026-10-27

**Implemented capture; runtime unverified.**
`src/agent/session_context/experts.rs` resolves ranked workflow roots against the
same opening transaction's full active registry, includes version-compatible
prerequisites without requiring lexical relevance, and commits each complete
group and its pins atomically within the existing three-entry/8,000-byte/4,096-byte
bounds. Runnable groups precede metadata-only advice. Root routing priority is
preserved separately from runtime topological execution. Shared prerequisites
are pinned once; missing/cyclic/unsupported/oversized runnable closures are omitted.
`src/agent/session_context.rs` reserves schema memory and expert graphs before
optional retrieval, includes capability IDs in root ranking, and trims optional
reference/pin pairs together rather than displacing schema memory or graphs.
No model call, permission expansion, automatic load or schema migration is added.
Post-interpretation full-registry discovery and larger captured graphs remain
incomplete. Formatting, workspace/all-target compilation and strict Clippy pass.
No tests, benchmarks or live backend operations were run.

## Pinned client expert dependency graphs — 2026-10-27

**Partial network integration; runtime unverified.**
`src/agent/expert_workflow.rs` expands requested workflow roots into complete
version-compatible prerequisite closures within the three captured expert entries.
Missing/cyclic/nonexecutable/unpinned prerequisites skip the root with bounded
diagnostics. `src/agent/collective/experts.rs` gates dependent readiness on all
prerequisite steps, supplies structured prerequisite evidence, and preflights
complete worst-case dependency context. Active expert, per-expert step and total
concurrency limits are independent. Shared prerequisites execute once. Graphs
cannot be truncated into incomplete single-workflow fallbacks; unsupported routes
or insufficient whole-graph budgets cause omission before expert inference. Original calls,
tokens, tool slots, deadlines, resource leases and language-model exclusion remain.
Legacy capability-only snapshots keep their original single-workflow semantics.
Larger graphs, non-workflow prerequisites and client mid-reasoning crash recovery
remain incomplete. Formatting, workspace/all-target compilation and strict Clippy
pass. No tests, benchmarks, live inference or model lifecycle
operations were run.

## Independent client expert workflows — 2026-10-26

**Partial network integration; runtime unverified.** Client collective scheduling
now binds distinct pinned workflows to requested capabilities and version
requirements, with bounded independent expert waves under the original session
ledger. New session capture pins declared capabilities/dependencies and their
digest; legacy metadata cannot prove batch independence. Cross-expert dependencies
remain outside this client batch scope. `src/agent/mod.rs` supplies an advisory
combined resource-capacity check; each dispatch still acquires its own lease.
Registered routes, language-only exclusion, native preparation, tool permissions,
shared solver/presentation reserves and uncertainty handling remain required.
Relevant sources: `src/agent/collective.rs`, `src/agent/expert_workflow.rs`,
`src/agent/collective/experts.rs`, `src/agent/session_context.rs` and
`src/agent/mod.rs`. Fair ready waves enforce per-expert and total caps; the first
wave can share capacity with Research planner/explorer. Prompt preflight includes
worst-case nested escaping and complete potential prior-result context. Completed
wave counts are recorded from actual scheduling rather than an estimated DAG.
Final workspace/all-target compilation, strict Clippy and formatting checks pass.
No tests, benchmarks, provider operations or runtime speed measurements were run.

## Detect explicit structured-memory contradictions — 2026-10-26

**Partial conflict handling; runtime unverified.** `src/project_memory/conflicts.rs`
implements bounded deterministic fact/constraint and constraint-pair checks with
exact integer comparisons and conservative unknowns for unsupported cases.
`src/store.rs` and `src/project_memory/context.rs` refuse detected contradictions
at publication and new projection construction. `src/main.rs` exposes
`project-memory-conflicts` for a bounded draft with no database/model operation.
Existing schema, evidence provenance, immutable revisions and permission boundaries
remain authoritative. Resolution requires a corrected complete operator revision;
semantic consistency, relation reasoning and general multi-constraint satisfiability
remain incomplete. Static checks only; no tests, benchmarks or live calls were run.

## Prioritize schema memory and avoid legacy episode reads — 2026-10-26

**Implemented; runtime unverified.** Architecture memory/resource responsibilities:
`src/agent/session_context.rs` captures an exact immutable project-memory revision
before ordinary retrieval, bounded to half the context space remaining after the
project profile. Existing complete-claim, evidence and durable pin rules remain.
`src/store.rs` and `src/engine.rs` skip legacy episode searches for explicit
language-only network tasks; client schema-memory sessions use the same policy.
`src/project_memory/context.rs` hashes the full record once per projection and
uses checked JSON array-size accounting instead of repeated surrounding-context
clones. No schema migration, provider call, model activation, permission change
or automatic memory publication is introduced. Legacy conversion, conflict
resolution and independently evaluated optional project LoRA remain incomplete.
Static checks only; no tests, benchmarks or speed measurements were run.

## Restore original resources for pending presentation — 2026-10-26

**Partial restoration, runtime unverified.** `recovery/language_presentation.rs`
reuses the original resource-history/route validators, restores the configured
pool and pins the original role routes on the reconstructed backend. Closed or
unresolved pools and missing terminal routes are refused. Admission revalidates
the complete configuration/checkpoint around pool setup within one setup deadline
and retains the original root clock/budget. The shared history validator supports
terminal inline-tool paths without relaxing general graph-continuation context
requirements. Native ownership restoration remains unsupported. No tests,
benchmarks, recovery execution or provider calls run.

## Registered client expert routes and terminal presentation restoration — 2026-10-26

**Partial network/recovery; runtime unverified.** Client expert/context/adapter
modules and `models.rs` checksum-pin registered expert model snapshots, route
through explicitly capable adapters and retain the original ledger, resource
pool, worker and auth policy. Exact model/output limits are checked; ordinary
provider context remains declared/unverified unless exact token admission is
configured. Provider-bound experts and managed client activation remain open.

`recovery/language_presentation.rs`, `reasoning/language_boundary.rs` and
`resume-language-presentation` restore an exact never-dispatched presentation
under the original same-boot clock and budget. Original proof hashes bind
completed candidates; Engine arithmetic/SQL proofs add those hashes. Native,
custom-module, registered-default, resource and exact-token restoration scopes
remain explicitly refused. General mid-reasoning restoration is unfinished.
No tests, benchmarks, provider calls, recovery execution or installation run.

## Parallel dependency-ready client expert steps — 2026-10-26

**Implemented, runtime unverified.** `src/agent/collective.rs` and
`expert_workflow.rs` execute independent ready steps in bounded waves using
`subtask_parallelism` (default one). Exact complete-workflow preflight preserves
solver/presentation capacity; each wave authorizes and commits all reservations
against the existing Lease before polling owned futures. Shared solver routing,
resource/worker admission, tool-free expert steps and the original deadline
remain enforced. Sibling outcomes are awaited; failures/unknown outcomes prevent
retry and dependent later waves. Separate registered expert backends and managed
client activation remain unsupported. Formatting, workspace/all-target compilation
and Clippy passed; no tests, benchmarks or provider requests executed.

## Client workflow integration through the shared session ledger — 2026-10-26

**Partial bridge, runtime unverified.** `src/agent/expert_workflow.rs` plus client
collective/context/session modules pin full workflow plans and hashes at session
start, validate them on continuation and execute one matching workflow through
the configured solver. Steps disable client tools and charge the original
Lease budgets. `security.rs` authorizes only the deterministic workflow-advice
capability; external tools stay client-owned. Full-workflow preflight bounds
exact request shapes/nested JSON and preserves main solver/presentation capacity;
over-budget workflows skip before dispatch. Bounded scalar advice is marked
partial and serialized records stay complete. Separate model/provider bindings
remain advisory-only; client expert parallelism and managed activation remain
open. No tests or benchmarks run; compilation/Clippy only.

## Exact pending presentation checkpoint — 2026-10-26

**Partial recovery infrastructure; runtime unverified.** `language.rs` defines a
strict bounded presentation checkpoint. `reasoning/language_boundary.rs` persists
it before dispatch; `reasoning.rs` hashes the dispatched prompt. The inference
audit validates original configuration/objective/answer identities, prior known
results, exact next-call allocation/digest, and final publication status. It
exposes `presentation_ready` without exposing prompt text. Pending dispatch
restoration remains unsupported; no replay authority is granted. No tests,
benchmarks, provider calls or migrations executed.

## Recover published language responses without replay — 2026-10-26

**Partial recovery; runtime unverified.** `src/recovery/language_result.rs` and
`recover-language-result` restore already-published final language responses
under an exclusive lease/transaction. No inference repeats and no new budget is
granted. Unverified/rejected status is preserved; completed status requires one
fresh supported compiled check charged to the original allowance. The inference
audit permits only that specific terminal recovery check. Existing native/verifier
restoration gates remain. Raw solver/revision recovery refuses language-phase
tasks to prevent presentation bypass. Pending phases and mid-reasoning continuation
remain unsupported. Formatting and Clippy passed; no tests, benchmarks, live
inference or recovery execution performed.

## Phase-aware language inference audit — 2026-10-26

**Implemented, runtime unverified.** `src/recovery/inference.rs` validates the
shared language reservation emitted by `reasoning/language_boundary.rs`, orders
interpretation/reasoning/presentation, preserves held capacity and reconstructs
publication state without returning model text. Unresolved dispatches remain
charged; no replay/resume authority is granted. This fixes the audit rejecting
valid augmented language-call ceilings under the old mode-only limit. Actual
Engine continuation still refuses these phase layouts. Formatting and Clippy
passed; no tests, benchmarks or live inference run.

## Work-conserving ready expert waves — 2026-10-26

**Implemented, runtime unverified.** `src/reasoning.rs` schedules ready steps in
stable round-robin order: one per active expert first, then spare capacity up to
`expert_parallelism`, bounded per expert by `subtask_parallelism`. Dependency
results must come from completed prior waves. Registered expert brokers use the
validated step cap. Exact selections and limits are audited before dispatch.
Original root budgets and permissions remain enforced. Formatting and Clippy
passed; no tests, benchmarks or provider requests run.

## Language provider effort isolation — 2026-10-26

**Implemented, runtime unverified.** `Config::role_reasoning_effort` centralizes
request/config precedence while forcing `none` on explicit language-boundary
roles. OpenAI/local chat and native adapters use it; private managed/native
adapters pin language effort before clearing role metadata. Reasoning effort
remains configurable for Noesis. Provider compliance and speed are not proven.
Formatting and Clippy passed; no tests, benchmarks or live requests run.

## Required Engine language phases — 2026-10-26

**Experimental, runtime unverified.** `src/reasoning/language_boundary.rs` and
`engine.rs` reserve final presentation within original root limits, require
interpretation for explicit language-network execution (except the `Alone`
comparison baseline), reuse its parsed result and require presentation for
completed/unverified/rejected outcomes. Verified answer bytes cannot change.
Cancellation/deadline coverage and independent permissions remain in force.
`recovery/continuation.rs` explicitly refuses these new Engine phase layouts
until phase-aware restoration exists; this is a known remaining requirement,
not completed recovery support. Formatting and Clippy passed. No tests,
benchmarks, live inference or installation performed.

## Atomic language-network setup — 2026-10-26

**Implemented, runtime unverified.** `Config::language_network` in `src/config.rs`
and `configure-network` in `src/main.rs` validate language/reasoning model
separation, five optional reasoning-role overrides and 1–4 concurrency caps
before one configuration save. Duplicate/unknown roles and conflicting model
assignments fail before saving. Existing limits/provider/project settings remain;
role mappings are replaced explicitly. Models are not loaded/trained, running
sessions are not reconfigured, and independent verification cannot be overridden.
Formatting and Clippy passed; no tests/benchmarks or live operations run.

## Concurrent independent structured experts — 2026-10-26

**Implemented, runtime unverified.** `engine.rs`, `reasoning.rs` and
`reasoning/expert_parallel.rs` extend explicitly selected independent expert
batches to validated multi-step workflows. Full graph preflight reserves final
reasoning capacity. One dependency-ready step per expert advances each wave;
per-call authorization, durable reservations and the original shared deadline
remain enforced. Mixed legacy/structured batches are supported; missing results
discard all advice without retry. Complete result JSON is retained in context.
No new trained weights, client activation or speedup claim. Formatting and
Clippy only; no tests/benchmarks or live inference run. Earlier one-call-only
entries describe the previous slice and are superseded by this entry.

## Shared structured memory for Engine tasks — 2026-10-26

**Implemented, runtime unverified.** `src/project_memory/context.rs` shares bounded
whole-claim projections between client sessions and Engine tasks. `engine.rs`
captures an exact project revision before inference, audits the projection/digests
and includes it as untrusted data in applicable execution profiles. With an
explicit language-only profile, new Engine/client contexts omit legacy prose
episodes. Existing storage and continuation snapshots are preserved. No migration,
tests, benchmarks or live inference executed; formatting/static analysis only.

## Client planner/explorer wave — 2026-10-26

**Implemented, runtime unverified.** `src/agent/collective.rs` admits independent
planner/explorer calls together in research mode with a configured parallelism
of at least two. Shared call/token/input/deadline limits, solver/presentation
reserves and durable pre-dispatch charges remain in force. Both results are
awaited; dependent solver work remains sequential. Formatting and static checks
only; no tests, benchmarks or live inference were run.

## Client role routing and pinned memory retrieval — 2026-10-26

**Partial; compiled/static analysis only, runtime unverified.**
`src/agent/{mod,local,collective,sessions}.rs` routes collective calls by role,
uses the explicit language model for interpretation/presentation, reserves those
calls within the root budget and checks the presented answer independently.
`session_context.rs`, `project_memory.rs` and `store.rs` capture bounded structured
project-memory projections in the opening transaction and validate continuation
pins. `engine.rs` and `reasoning/expert_parallel.rs` add optional independent
one-call expert batches with joint budget admission and pinned capabilities.
`configure-local --expert-parallelism 1..4` exposes the cap (1 means sequential).

Full client Engine integration, managed client activation, concurrent distinct
structured experts, legacy-memory conversion and optional evaluated project LoRA
remain open. No tests/benchmarks, live inference, migration or installation run.

## Language boundary, expert waves and structured project memory — 2026-10-26

**Partial network implementation; schema migration/runtime behavior unverified.**
Architecture sections 3–7 and 9: an explicit `language` role profile reserves its
model for interpretation/presentation and forbids it as the default reasoning
model or another role override. Shared role selection and native activation guards
preserve the separation; version-4 FlatBuffers bootstrap retains the declaration.
Default configurations retain the previous behavior. `configure-local
--parallelism 1..4` exposes bounded dependency-ready Noesis/expert workflow waves,
including complete-wave budget preflight, authorization and durable reservations.

`src/project_memory.rs`, Store schema 11, and `project-memory-publish/show` add
immutable typed facts/relations/constraints/evidence records with exact project
version/checksum binding, sequential revisions, count/byte bounds and no FTS
indexing. Canonical JSON is schema encoding, not encryption. Migration execution,
legacy prose conversion and task-context/recovery integration remain unverified
or incomplete. No LoRA training, evaluation or promotion was performed.

Files: `src/config.rs`, `src/backend.rs`, `src/backend/native.rs`,
`src/fabric/unix/bootstrap.rs`, `src/residency/lifecycle*`, `src/models.rs`,
`src/agent/{mod,local}.rs`, `src/reasoning{,/parallel}.rs`, `src/project_memory.rs`,
`src/store.rs`, `src/main.rs`. Read [network implementation](COGNITIVE_NETWORK.md)
for scope, compatibility, security and remaining work. No tests or benchmarks were
added or run, following the explicit operator instruction. Compilation/static
checks passed: `cargo fmt --all -- --check`,
`cargo +1.99.0 check --locked --workspace`, and
`cargo +1.99.0 clippy --locked --workspace --lib --bins -- -D warnings`.
These are compilation/static outcomes, not a release-readiness claim. No live
configuration, installed binaries, or database was migrated for this pass.


## Private OpenCode session credential inheritance — 2026-10-26

**Implemented; focused verification passed.** Architecture sections 3, 7 and
10: `scripts/opencode-local.sh` always launches OpenCode with `--standalone` so
its inference process inherits the current CGF server token. Explicit `--server`
connections are refused rather than forwarding an ephemeral key to a process
with an unrelated environment. Authentication, private curl credential files,
existing-server ownership rules and cleanup are retained. Background OpenCode
services are not stopped or reconfigured; credentials are not printed or persisted.
The tradeoff is one private OpenCode service per launcher invocation instead of
background-service reuse. `tests/opencode_autoload.rs` checks interactive/run
argument forwarding, current-token inheritance, remote-session denial and absence
of the fixture token from logs. Both launcher tests pass (13 combined scenarios).
Shell syntax, formatting, all-target compilation and strict all-target Clippy pass.
The installed helper matches the source. The running CGF endpoint correctly refused
an unauthenticated probe; its token and process were left unchanged. The prior live
OpenCode check used explicit private mode and passed; the updated helper now adds
that mode by default. Full all-target/reflection tests were not run under the
operator's restriction. See [OpenCode setup](OPENCODE.md).


## Explicit retirement after an empty-provider restart — 2026-10-26

**Implemented; regression verification passed.** Architecture sections 6, 7, 9 and 10:
`src/residency/managed/abandonment.rs` adds a human-only CLI action to retire the
release authority of an active confirmed receipt after a fresh wholly empty native
inventory and explicit provider-stop acknowledgement. Original confirmed history
and immutable receipt identities are preserved. A transaction binds two bounded
audits to the original retention-protected load task; failed audit writes roll back
retirement. Resolution/archival history validation recognizes this proof without
changing the database schema. Unknown operations remain separately blocked;
models never receive this action, and the launcher never invokes it automatically.
Observation can race external clients and does not attest physical GPU ownership
or provider termination. This closes the restart case discovered during the live
inference-compatibility check; it is distinct from resolving an unknown load.

All 15 managed-residency integration tests pass, including loaded-instance denial,
missing approval/stop acknowledgement, atomic audit failure, duplicate retirement,
archival, fresh reload and tampered proof. The operator approved retirement of the
stale local receipt; Qwen reloaded at 32K with CPU KV caching in 12.071 reported
seconds. Original load evidence remains confirmed and the new load has a fresh
receipt. This is provider-reported observation, not physical ownership proof.


## Standard provider effort and configurable call deadline — 2026-10-26

**Implemented.** Architecture sections 3, 5, 7 and 9: `configure-local
--timeout-seconds` accepts 1–300 seconds without raising root wall/token/call
budgets. Conversation and role HTTP adapters share validation of standard effort
values; no provider-specific effort dialect, schema change or worker restriction
is introduced. Explicit per-turn `none` overrides configured effort and remains
`none` on the OpenAI-compatible wire. The existing native adapter retains its
separate `reasoning` field shape.

Live Qwen logs showed a 45-second generation cancellation with thinking enabled.
A live probe disproved an initial attempted on/off wire mapping: the provider
rejects those values on `/v1/chat/completions`, while standard `none` returns a
visible `READY.` answer with zero reasoning tokens. Internal model log names must
not be confused with external API values. The local setting is now `none` with a
120-second call deadline; root wall time remains 120 seconds. Client overrides
remain authoritative. The provider also rejects named-function object tool choice;
the live tool-proposal check uses its supported `required` string form. No retry,
extra permission or reasoning-text promotion is introduced. General provider
capability discovery and calibrated reasoning quality remain Partial.

Eight focused effort tests and the deadline CLI regression pass. Formatting,
all-target compilation and strict all-target Clippy pass; the optional NVML release
build is checked separately. Live CGF text returned `READY.` with three output
tokens; one `report_status` proposal returned `finish_reason: tool_calls` without
execution. Installed OpenCode 2.0.32 then returned `READY` through the actual
launcher with the `#none` variant and no auto-approved tools. Project-local ignored
configuration now selects that variant. The 120-second root wall cap is unchanged.
Full all-target/reflection tests were not run under the operator's restriction;
these checks establish the exercised path, not arbitrary workflow success,
calibrated reasoning quality, physical GPU quotas or a stable release gate.

## OpenCode cache placement after live VRAM failure — 2026-10-25

**Implemented; live CPU-cache loading verified.** Architecture sections 6 and 9:
new launcher loads request CPU KV caching through the existing Rust native adapter,
which validates echoed configuration and fresh inventory before issuing a receipt.
`COGFABRIC_OPENCODE_KV_GPU=true|false` selects placement (default false); this does
not alter model-layer GPU placement or reconfigure existing instances. CPU caching
reduces VRAM demand but increases host RAM use and may reduce inference speed.
Live LM Studio logs showed a 32768-token/four-slot load failing to allocate a
4608 MiB CUDA KV buffer. Uncertainty remains recorded and requires explicit operator
stop acknowledgement/resolution; no automatic retry or history reset was added.
All ten launcher scenarios passed, including explicit GPU selection and invalid
settings. Shell syntax, formatting, all-target compilation and strict all-target
Clippy passed. Full all-target/reflection tests were not run, following the
operator's restriction. After explicit operator stop acknowledgement, the original
failed task was resolved without changing its unknown outcome. One corrected live
load succeeded in 17.087 provider-reported seconds; echoed configuration and fresh
inventory confirmed Qwen3-8B at 32768 tokens with CPU KV caching. The installed
launcher then passed live discovery/context checks, started its authenticated
HTTP server, reached a non-interactive substitute client, and cleaned up its own
server. This checks startup, not interactive OpenCode inference or model quality.


## OpenCode startup model activation — 2026-10-25

**Implemented for installed LM Studio models; live loading unverified.** Architecture
sections 4, 6, 9 and 10: `scripts/opencode-local.sh` invokes the existing audited
Rust `residency-managed-load` API for the exact configured unloaded LLM at 32K
context before inference diagnostics. Compatible instances are reused, unrelated
instances remain intact, missing models are not downloaded, and undersized loaded
instances require manual reload. `COGFABRIC_OPENCODE_AUTO_LOAD=0` disables activation.
Dedicated residency credentials remain separate from inference/client credentials.
Pending/blocked lifecycle history refuses activation/reuse in automatic mode;
uncertain calls are never retried or unloaded. Confirmed models remain resident
on exit, consuming provider-managed memory. No model or client tool receives
residency authority; no physical GPU quota or weight attestation is implied.

`tests/opencode_autoload.rs` covers unloaded/reused/undersized/missing models,
disabled activation, unknown load outcomes, blocked history and offline providers.
All eight launcher scenarios and 14 existing managed-residency HTTP integration
tests passed (the latter require loopback access outside the restricted sandbox).
Shell syntax, formatting, all-target compilation and strict all-target Clippy passed.
The installed launcher reached live LM Studio and refused the existing 4096-token
Qwen instance; live loading was not exercised. Full all-target/reflection tests
were not run, following the operator's restriction on reflection testing. See [OpenCode setup](OPENCODE.md).



## Task-pinned alternate typed expert providers — 2026-10-24

**Implemented for trusted typed modules; broader adaptive scheduling remains
Partial.** Architecture sections 4, 6, 7 and 9: `src/fabric/modules.rs` permits
multiple active identities per capability and atomically captures a task's ordered
candidate sets. Engine snapshot v5 records exactly those pins. Queue reservations
precede dispatch intent; full/closed candidates may be skipped only before intent.
Reservations bind their original deadline and, for candidate routing, capability.
After intent, errors never trigger an alternate-provider retry. Exact-pin dispatch
retains deadline-bounded queue waiting and ordinary authorization remains required.

`src/recovery/continuation_modules.rs` and dispatch-history validation restore
original v5 identities, including retained closed candidates without treating them
as healthy; missing/retired/mismatched identities still refuse. Versions 1–4 retain
single-provider rules. Explicit expert bindings remain exact; verifier diagnostics
record the selected identity without replacing compiled acceptance criteria.
This supersedes the earlier single-provider limitation for trusted typed modules.

Fifty-one focused broker, recovery, registry, engine, CLI worker and Wasm checks
pass, including full-queue selection, atomic snapshot retention, no retry, grant
limits, cancellation and v4/v5 compatibility. Default/all-feature all-target build
checks, strict all-feature Clippy and formatting pass. The full all-target test
suite and reflection/live-model campaigns were not run. Selection probes at most
32 candidates, adds no model call or permission, and is not calibrated quality
ranking, executable isolation or automatic model residency. See
[typed provider selection](TYPED_PROVIDER_SELECTION.md).


## Per-call provider timing inspection — 2026-10-24

**Implemented; 16 focused unit/CLI checks passed.** Architecture sections 4, 7 and 9:
`src/recovery/inference_metrics.rs` links optional reported metrics to validated
call reservations and preceding reasoning hashes in the public operator audit.
Missing reports remain null; coverage is explicit and timings/rates are not summed.
`src/recovery/inference.rs` uses one read transaction and a shared five-second
cooperative deadline, clearing SQLite's progress handler after errors and success.
`src/main.rs` runs `inference-audit` against an existing read-only current-schema
Store before bootstrap, migration or engine construction. Recovery admission still
uses the original ledger validator, independent of advisory metrics.

No call is retried, refunded, verified or authorized by inspection. Physical
measurement attribution, provider accuracy and calibrated scheduling remain Partial.
See [provider metrics](PROVIDER_METRICS.md) for field coverage and boundaries.







## Gap-bound reviewed source catalogs — 2026-10-24

**Implemented catalog discovery; open-web discovery remains Partial.** Architecture
sections 4 and 8: `src/evolution/catalog.rs` validates a hash-pinned reviewed catalog,
selects exact-capability source declarations by stable priority/ID, deduplicates
content hashes and writes an unapproved acquisition plan. Initial/publication
checks bind the exact recorded gap and refuse available capabilities so existing
skills can be reused. Completed/failed gap tasks remain eligible.

The human-only `candidate discover-remote-sources` CLI uses an existing read-only
Store, no bootstrap or network. Strict catalog/history parsing, bounded source
counts, metadata bytes and SQLite inspection deadlines govern the operation.
`src/gaps.rs` rejects duplicate JSON keys and clears its deadline callback on
both successful and failed inspection. Selection creates no candidate, model
permission or evaluation result. Source priorities/review labels are assertions,
not measured usefulness, legal assurance or independent curation. See
[source catalogs](SOURCE_CATALOG.md). Twenty-six focused checks pass across catalog,
gap inspection and the existing acquisition/preparation/import pipeline. Formatting,
all-feature compilation and strict Clippy pass. Full reflection tests were not run.


## Acquisition lineage through candidate registration — 2026-10-24

**Implemented.** Architecture sections 7, 8 and 10: acquisition drafts bind exact
plan/report hashes; `src/evolution/acquisition/lineage.rs` strictly validates
bounded offline origin metadata without network access. Preparation reads fixed
metadata files through its retained directory descriptor, matches every selected
source to its acquired ID/path/hash/labels/bytes, and emits report version 3 with
exact acquisition snapshots. Unbound local reports retain version 2.

`src/evolution/prepared.rs` validates report-version/evidence consistency and source
correspondence during import and durable inspection; `src/store.rs` invokes that
same validator at transactional candidate registration. Existing audit failure
rolls back registration and its anchor. Complete reports remain capped at 65,536
bytes; metadata-heavy bundles can be refused before publication. This preserves
origin metadata, not held-out document text, across source-bundle removal.

Focused acquisition/pipeline, local preparation/import and persistence checks pass;
formatting, all-feature compilation and strict Clippy pass. The pipeline regression
also removes original/prepared bundles before reading durable provenance. The first
v3 import exposed a stale v2-only Store gate, fixed through the shared validator.
No full reflection suite was run.

No new tool/network permission, evaluation authority, neural promotion or model
call is introduced. Hash-bound local records are not proof of remote contact or
independent licensing/quality review against a hostile owner. See
[source acquisition](SOURCE_ACQUISITION.md) and [preparation](SOURCE_PREPARATION.md).


## Operator-selected remote source acquisition — 2026-10-24

**Implemented bounded acquisition; remote discovery and independent curation
remain Partial.** Architecture section 8: `src/evolution/acquisition.rs` fetches
approved hash-pinned HTTPS text into a private unreviewed source bundle. Entire
manifest preflight, public-only DNS validation/pinning, no proxies/redirects/auth,
strict framing, exact body hashes and document/aggregate/deadline limits govern
network work. At most four independent resolver threads retain permits through
libc completion; timeouts cannot trigger a later HTTP request. The original plan,
reviewer assertion, hashes and labels remain in private provenance files.

The human-only `candidate fetch-sources` command runs before runtime initialization.
Generated preparation drafts have no review or held-out assertions. Existing
preparation, quarantine, independent evaluation, promotion and rollback gates
remain required. No model network capability or new active weights are introduced.
Focused URL/DNS/framing/pin, private HTTP, bundle/preparation and CLI-refusal
checks cover supported mechanics; public HTTPS acquisition and independent
licensing/poisoning resistance remain unverified. Each source uses a separate
bounded resolution/client; this adds network/TLS work only when the operator
invokes acquisition. See [source acquisition](SOURCE_ACQUISITION.md).


## Runtime WAL growth boundary — 2026-10-24

**Implemented for runtime file connections.** Architecture sections 7, 9 and 10:
`src/storage/wal_vfs.rs` registers an explicitly selected, non-default SQLite VFS.
WAL writes/truncations beyond 16,000,000 bytes fail before the delegated file
operation. Preallocation hints cannot bypass the check, and WAL mmap fetch is
disabled. Store creation/continuation/inspection/migrations, token ledgers and
backup/restore staging select it. `storage-status` reports the actual connection's
marker and byte ceiling; in-memory/unwrapped connections report no hard limit.

Pinned-reader tests with two runtime writers stop at `SQLITE_FULL`, retain all
committed rows and resume after checkpointing. An external oversized WAL remains
readable and unchanged by a denied write, then recovers through checkpointing.
The adapter adds a file-size observation per WAL write and can reject large single
transactions. No task result is manufactured on storage failure. This bounds
cooperating connections' WAL growth, not total disk allocation, external writers,
SHM, backups or arbitrary artifacts. Workspace-wide physical quotas remain Partial.
The human-only `storage-checkpoint` CLI uses a short lock wait and reports busy
readers; inspection/maintenance avoid bootstrap writes. Focused storage, callback,
legacy migration, backup/restore, token-ledger/managed-worker and CLI checks pass,
with default/all-feature compilation and strict all-feature Clippy. The full
reflection suite was not run. See [storage limits](STORAGE.md) for exact commands.


## Token preparation requires a live task — 2026-10-24

**Implemented.** Architecture sections 7, 9 and 10: `src/token_admission.rs`
checks the task status through a bounded read-only database connection before
rendering or tokenization can expose a prompt to the provider. Missing and
terminal identities fail without native HTTP requests. The independent immediate
write transaction still rechecks status before reserving tokens and dispatching
generation; a task stopped during preparation cannot obtain that reservation.
Two new regressions in `tests/input_token_admission.rs` cover both boundaries.
This adds one local database read per admitted attempt, grants no permissions and
makes no claim that cancellation stops already-started remote preparation.
The WAL hard-size bound remains an open storage requirement.


## Exact wire-input token admission — 2026-10-24

**Implemented for the optional llama.cpp native adapter; general provider support
remains Partial.** `src/token_admission.rs` renders complete text history, counts
and submits identical token IDs, and durably charges a cumulative task allowance
before generation. Context admission includes the reserved output. Concurrent
reservations, malformed ledger history and audit failures fail closed; failures
never refund input. `Config.input_token_admission`, the human-only CLI setting,
typed bootstrap v3, backend capability gates and managed credential forwarding
preserve the limits across supported dispatch paths. Default behavior is unchanged.

Five loopback/managed-worker integration tests pass. They cover exact IDs, context
refusal, provider failure without refund, concurrent admission, audit-write failure,
chat history, early unsupported requests and dedicated credential separation.
See [input token admission](INPUT_TOKEN_ADMISSION.md) for commands and restrictions.
Tools, role profiles, non-none provider effort and native LM Studio lifecycle are
unsupported in this mode. Real llama.cpp inference, physical GPU/energy enforcement
and reasoning quality remain unverified. No reflection campaign was run.


## Kernel bounds for managed workers — 2026-10-24

**Implemented; focused resource-boundary verification passed.** Architecture
sections 4, 9 and 10 now have optional Linux per-process virtual address-space and
CPU-time limits for managed native chat, inference, arithmetic, SQL and compiled
typed workers. `src/process_limits.rs` restricts only the child before exec,
preserves stricter inherited limits, disables child core dumps and refuses setup
failure. `Config.worker_process_limits` defaults to None; the human-only
`configure-worker-limits` command validates and saves it. Existing services require
restart, and existing tasks preserve their admitted settings.

Typed module identities and reconstruction retain exact original limits. New
launch/ownership audits report requested bounds without claiming physical usage
measurement. See [worker limits](WORKER_LIMITS.md). This does not constrain an
external model provider, GPU, total task CPU, RSS, filesystem or network, and is
not a full sandbox. The logical scheduler's allocation declarations remain distinct.

Four subprocess regressions pass (one ignored fixture is explicitly invoked by
them), along with two configuration/permission tests, one original-limit recovery
test, seven bounded native-worker tests and the executable-upgrade worker test.
A temporary CLI workflow verifies typed arithmetic under limits and clearing the
setting. Default and all-feature workspace all-target checks and strict Clippy pass.
The NVML feature check also exposed and fixed an unnecessary return. No reflection, live reasoning-quality or
performance benchmark was run for this milestone.


## Same-model per-turn reasoning effort — 2026-10-24

**Implemented and focused verification passed.** Native `cogfabric-agent` requests
accept `reasoning_effort` (`none`, `low`, `medium`, `high`). `Turn` validates and
pins it; `protocol/agent.fbs` appends a typed enum with an unspecified legacy
default. Direct and managed adapters forward explicit effort over the saved
configuration default while retaining the same model and token/call/time ceilings.
Invalid values fail before inference; provider rejection does not trigger a model
switch. Collective aliases retain their separate single-goal contract.

Chat exposes `--reasoning-effort`, `COGFABRIC_CHAT_REASONING_EFFORT`, and interactive
`/effort` display/change/default commands. `/reset` preserves the selected effort
and spent budgets. OpenCode variants on the single `cogfabric-agent` model use
`settings.reasoningEffort`; the launcher accepts configured variant suffixes.
The existing local OpenCode config was extended without changing permissions.
See [chat](CHAT.md), [API](HTTP_API.md) and [OpenCode](OPENCODE.md).

Verification: pinned FlatBuffers 25.12.19 regeneration, workspace all-target check,
strict workspace all-target Clippy, formatting, five protocol tests, two provider
fixture tests, eleven HTTP tests, seven managed worker tests and the explicit
installed OpenCode high-variant read/edit/read regression pass. The latter checks
that tool turns carry `high` while the same API model remains selected. A local
chat command-only session verified environment selection, runtime changes, reset
preservation and return to the server default. No new live-model reasoning-quality
comparison was run; effort effectiveness depends on the configured provider/model.


## Configurable chat frontend — 2026-10-24

**Implemented; production compilation and strict chat-binary Clippy pass.** Chat model, endpoint, credential
variable name, timeout, temperature, turn/token/session budgets and input/history/
response capacities accept CLI flags and `COGFABRIC_CHAT_*` environment variables.
Flags take precedence; existing defaults remain. `src/chat_client.rs` exposes
validated `Options`/`Limits` while retaining the default constructor. The frontend
uses those same capacities for bounded input, history trimming and response reads;
its messages display the selected limits. Checked total token reservation, finite
outer bounds, loopback validation and tool refusal remain enforced independently
of the model. No server budget is raised by client settings. See [chat](CHAT.md).
No live chat or new test suite was run for this configuration-only milestone.


## OpenCode startup and real-client coverage — 2026-10-24

**Implemented; compatibility verified within the stated scope.** The local
provider configuration incorrectly used a credential value in OpenCode's `env`
list; the local file now references `COGFABRIC_SERVER_API_KEY`. Local OpenCode
config files are ignored by Git and `opencode.example.json` contains no secrets.
After reboot, neither API service was running. LM Studio was restarted on
loopback only; the helper starts/reuses an authenticated Cognitive Fabric API.

`scripts/opencode-local.sh` (installed as `cogfabric-opencode`) validates the
provider, saved backend/ceilings and upstream discovery, creates an ephemeral key
for its own service, passes the key to OpenCode and cleans up only that owned
service. Configurations and model weights are not automatically rewritten.
Private logs support diagnosis. See [OpenCode startup](OPENCODE.md).

The installed OpenCode **v2.0.32** completed **read → edit → read** with the real
local Qwen3-8B model in the isolated permission-limited smoke fixture
(`/tmp/cogfabric-opencode-smoke.GUS5Vt`). The new explicit opt-in regression
`crates/cogfabric-server/tests/opencode_client.rs` also passes against the real
OpenCode executable with a deterministic in-process backend. All **10 HTTP
compatibility regressions** pass. This proves the tested tool/stream/history path,
not general model quality or compatibility with every agent client.

A normal repository session additionally exposed a provider-context mismatch:
Qwen was actually loaded with 4096 context while OpenCode declared 32768. Model
advertisement alone is insufficient. The launcher now checks provider-reported
loaded context when native inventory is available and refuses a smaller value.
Unknown native inventory is reported explicitly for other providers. After explicit
operator approval, the same Qwen model was reloaded with 32768 context, one parallel
slot and partial GPU offload (automatic placement failed). The normal repository
OpenCode session then returned READY and successfully executed a Cargo.toml read
and answered with the correct package name. Ten HTTP tests and strict server
Clippy pass; GPU-option map simplifications fix warnings exposed by that check.
No general release-readiness or performance claim follows.


## Source setup and standalone chat — 2026-10-24

**Implemented; live installation/chat verification deferred.** `scripts/setup.sh`
builds the main CLI, `cogfabric-chat` and HTTP server from a selected source ref
with locked dependencies, no sudo and an explicit replacement flag. It preserves
runtime state and supports optional NVML observation. Model-assisted setup can
configure Qwen language roles, a shared Noesis reasoning backbone in both local
homes, and activate the eight prompt-routed workflow manifests. It stores
metadata only; it does not load weights or probe the provider. README and
[installation guide](INSTALL.md) document curl download, review and revision
pinning. This is a source installer, not a published binary release.

`src/bin/cogfabric-chat.rs` and `src/chat_client.rs` implement bounded interactive
multi-turn text chat through the authenticated loopback HTTP API. Tools are never
advertised or executed; tool proposals are refused. Context, input, output-token
reservation, HTTP response and session time limits apply. Nonblocking input permits
cancellation without a blocking stdin thread; terminal control characters in model
text are escaped. `/reset` clears context without refunding session budgets.
Chat and external agentic clients can use the service in separate processes,
subject to shared admission limits. See [chat guide](CHAT.md).

Shell syntax and formatting checks pass. Rust 1.99 production workspace checks
(`cargo check --workspace --bins --locked`, default and all features) pass.
No installer run, live chat or new test suite has
been executed for this milestone. Release readiness and model quality remain
unproven; see [completion audit](V1_COMPLETION_AUDIT.md).


## GPU sensor and explicit KV-cache placement — 2026-10-24

**Implemented; runtime verification deferred at the operator's request.**
Optional `nvml-gpu` adds a read-only dynamically loaded NVML sensor. Diagnostics
and comparison observations accept `--gpu-sensor nvml`; the default remains
`nvidia-smi`. A fixed same-image child returns a bounded, versioned FlatBuffers
frame (`protocol/gpu.fbs`). Both sensor children have time/output/device limits
and tracked cancellation cleanup. Missing metrics stay unknown; observations are
whole-device and do not establish task-attributed energy or direct CUDA inference.

Explicit `offload_kv_cache_to_gpu` is supported in approved residency loads,
plans and native lifecycle policies for LLM/decision models. The provider must
echo and subsequently report the requested boolean. Explicit settings use v2
receipts/plans, pin KV placement and reject drift; legacy v1 inventory hashes
retain their original field projection. This controls KV cache, not model-layer
placement, GPU isolation or physical resource enforcement. See
[GPU observations](GPU_OBSERVATIONS.md) and [native lifecycle](NATIVE_LIFECYCLE.md).
No new test, live GPU query, benchmark or readiness claim accompanies this work.


## Explicit immutable project profiles — 2026-10-24

**Implemented and verified.** Architecture §3 now has explicit
operator-declared project goals and typed presentation preferences, selected only
by exact `id@version`. `src/projects.rs` defines bounded strict manifests,
checksums and context; `src/store.rs` migrates SQLite to schema 9 and provides
immutable versioned publication/read/list APIs with fixed quotas. Management
permissions remain human-only. No preference inference or automatic learning is
claimed.

`project-publish`, `project-show`, `project-list` and `ask --project` expose the
feature. The optional FlatBuffers AskRequest field is propagated through the UDS
service. `src/engine.rs` records the exact selected profile before inference,
preserves default prompts when absent and conveys compatible presentation
requests without changing the original query or verification criteria.
`src/recovery/continuation.rs` validates v2 execution options and restores the
original bounded snapshot independently of later registry versions. Legacy tasks
retain their original continuation rules.

New store, wire, engine, recovery and CLI/socket regressions cover bounds,
immutability, quotas, schema migration, tampering, explicit selection, unchanged
deterministic answers, original prompt caps and exact snapshot continuation.
See [project profiles](PROJECT_PROFILES.md). Nineteen focused unit tests and four
CLI/socket integration tests pass, including exact recovery and prompt budgets.
Final serialized suites pass **1,048 default tests** and **1,057 all-feature
tests**, each across 72 targets, zero failed or ignored. Formatting, Rust 1.99
workspace check and strict default/all-feature Clippy pass. The suites completed
before the operator requested stopping further tests. Installed smoke scripts were
not rerun for this change; CLI/socket workflows are covered by the completed
integration suites;
no live-model adherence or general preference learning is proven.

## Exact Wasm registry reconstruction — 2026-10-24

**Implemented and verified.**
Architecture §6/7/9/10:
`recovery::continuation::reconstruct_wasm_registry` restores only operator-supplied
compiled guests matching one strict v4 snapshot. It preserves the original broker
UUID, capabilities, implementation hashes and queue/concurrency limits. The CLI
accepts explicit `resume-task --human-approve --restore-wasm-expert` manifests,
compiled before state initialization. No stored pathname supplies code. Exclusive
lease, bounded transaction/history checks and atomic audit refusal preserve the
existing unknown-dispatch and continuation gates. Native scopes, mixed registries
and earlier snapshots without original limits are refused by this reconstruction
route; retained legacy continuation remains supported.

New integration regressions cover reopen reconstruction with nondefault limits,
no approval, substituted identities, wrong versions/capabilities, old snapshots,
invalid/missing/unknown limit fields, duplicate snapshots, native scope, terminal
tasks, extra guests, uncertain history and audit rollback. CLI approval refusal
is checked before state initialization. See [Wasm recovery](WASM_EXPERTS.md).

Final serialized suites pass **1,032 default tests** and **1,041 all-feature
tests**, each across 71 targets, zero failed or ignored. Rust 1.99 workspace
check and strict default/all-feature Clippy, formatting, diff checks and final
offline CLI/socket/authenticated HTTP smoke checks pass. An earlier source-edit
fingerprint failure and cross-feature shared-executable test conflict were
resolved by frozen-source, serialized full reruns. Live model inference remains
unperformed; the local endpoint probe refused connection. This entry supersedes
the guest reconstruction limitation in the earlier milestone below.

## Optional bounded untrusted Wasm expert adapter — 2026-10-24

**Implemented adapter; broader native isolation remains Partial.** Architecture
§6/7/9/10: `src/fabric/modules/wasm.rs` provides immutable hash-pinned no-import
Wasmi guests, typed payloads, host authorization, bounded execution and retained
permits on cancellation. `protocol/general_module.fbs` appends CGWI/CGWO payload
roots without changing existing CGMD packets. `src/main.rs` loads operator
manifests before state initialization; the optional feature is off by default.
`src/engine.rs`, `src/fabric/modules.rs`, `src/recovery/continuation_modules.rs`
and `src/registry/providers.rs` retain implementation identity in v3 snapshots,
refusing substitution and preserving legacy snapshot rules.

`tests/wasm_experts.rs` covers real CLI/engine dispatch, independent acceptance,
artifact pinning, mutation, hostile imports/start/loops/memory/output, manifests
and disabled-feature startup. Protocol tests cover aliased SQL aggregate bounds;
recovery tests reject guest identities on builtin reconstruction. The full all-feature suite passes **1,039 tests across 71 targets**, zero failed
or ignored. Rust 1.99 check/all-feature strict Clippy, formatting, exact generator
and CLI/HTTP smoke checks pass. The repeated default suite passes **1,031 tests
across 71 targets**, zero failed or ignored; strict default Clippy also passes. See [ABI and limits](WASM_EXPERTS.md).
No general native executable sandbox, hard interpreter wall-clock preemption,
automatic guest reconstruction or scientific reasoning-quality claim is made.

## Prepared candidate provenance transaction — 2026-10-24

**Implemented for version-2 RAG bundles.** `src/evolution/prepared.rs` imports
operator-pinned preparation reports with fixed-entry descriptor-relative reads,
artifact/held-out hashes, exact normalized byte framing, source metadata, duplicate
lineage and split checks. It imports a validated byte snapshot rather than
reopening a mutable artifact pathname. `preparation.rs` now emits byte lengths and
the held-out snapshot hash in explicitly versioned reports.

`src/store.rs` atomically records the inactive candidate and non-evaluation
provenance anchor; audit failures roll back versions/candidate/task rows. Existing
quarantine quotas remain in force. `src/storage.rs` protects provenance anchors.
`candidate create-prepared` imports, and `candidate provenance` opens the existing
store read-only to inspect metadata. No quality evaluation, permissions or neural
promotion are inferred. Version-1 bundles require re-preparation for this route.

`tests/prepared_candidate.rs` covers actual CLI import/inspection, held-out
exclusion, embedded headings, retention, unchanged promotion gates, fifteen
tampered bundle scenarios and atomic audit-failure rollback. Combined checks pass
**1,030 tests across 70 workspace targets**, zero failed or ignored, plus **four
optional Wasm tests**. Formatting, Rust 1.99 workspace check and strict Clippy with
default/all features pass. Offline CLI/HTTP smoke scripts pass.

## Bounded benchmark GPU observation windows — 2026-10-23

**Implemented device observations; task-attributed physical accounting remains
Partial.** `src/gpu/window.rs` observes execution futures using one irreversible
run-wide query budget, bounded cadence/device counts, sampled maxima and partial
trapezoidal device-power intervals. Missing samples/power, large gaps and device
identity changes cannot fabricate complete energy. In-flight query cleanup is
drained and timed; late samples are excluded. No sampler task is detached.

`src/benchmarking.rs` and `compare --observe-gpu` explicitly enable per-case/arm
observations while preserving default output and original budgets. Existing
fixed-command GPU query limits and reaping remain in force. Five deterministic
window tests plus `tests/gpu_observation.rs` cover interpolation, missing data,
identity changes, shared budgets, cleanup, invalid settings and optional CLI
reports. Combined checks pass **1,027 tests across 69 workspace targets**, zero
failed or ignored, plus **four optional Wasm tests**. Formatting, Rust 1.99
workspace check, strict default/all-feature Clippy and both offline CLI/HTTP smoke
scripts pass. See
[GPU observations](GPU_OBSERVATIONS.md). No task energy, true peak, physical
isolation or efficiency gain is claimed.

## Bounded local source discovery — 2026-10-23

**Implemented local inventory; remote discovery/independent curation remain
Partial.** `src/evolution/discovery.rs` walks an operator-selected root through
retained directory descriptors and Linux procfs, with no-follow/nonblocking
`openat`, strict count/depth/path/byte/time bounds and no successful truncation.
Visible local text documents get sorted stable identities, original hashes and
operator-declared provenance/license metadata. Review remains false and all splits
remain reference-only drafts. No model permission or source-quality claim follows.

`candidate discover-sources` runs before runtime initialization and writes only a
new private draft bundle. `preparation.rs` shares its no-overwrite bundle writer.
`tests/source_discovery.rs` checks deterministic CLI output, unused-home/privacy,
mandatory review, subsequent preparation with held-out exclusion, no overwrite,
and nine unsafe/empty/exhausted inventory scenarios. Combined checks pass **1,021
tests across 68 workspace targets**, zero failed or ignored, plus **four optional
Wasm tests**. Formatting, Rust 1.99 workspace check, strict default/all-feature
Clippy and both offline CLI/HTTP smoke scripts pass. See
[source preparation](SOURCE_PREPARATION.md).

## Bounded reviewed-source preparation — 2026-10-23

**Implemented local preparation; automatic discovery and independent curation
remain Partial.** `src/evolution/preparation.rs` prepares operator-selected,
hash-pinned local source manifests with explicit review/provenance/license labels,
strict bounded parsing, directory-relative no-follow reads, deterministic text
normalization, document deduplication and exact cross-split overlap refusal.
Reference artifacts exclude held-out text; reports retain source/split/hash lineage.
`candidate prepare-sources` runs before runtime/database initialization and writes
only a new private bundle. It creates/promotes no candidate or neural model.

`tests/source_preparation.rs` covers CLI output/privacy, unused-home preservation,
deduplication, held-out exclusion, no overwrite, changed input/manifest hashes and
sixteen review/path/symlink/FIFO/control/UTF-8/size/split refusal scenarios. Combined
checks pass **1,019 tests across 67 workspace targets**, zero failed or ignored,
plus **four optional Wasm tests**. Formatting, Rust 1.99 workspace check and strict
Clippy with default and all features pass. See
[source preparation](SOURCE_PREPARATION.md).

## Completion audit and generation scan deadline — 2026-10-23

**Overall Partial.** [V1_COMPLETION_AUDIT.md](V1_COMPLETION_AUDIT.md) reconciles the
full canonical architecture with inspected source/tests, separating implemented
runtime mechanisms from unproven live quality, physical resource measurements,
untrusted executable isolation, automatic source preparation and neural research.
Historical rows below must not be used alone as the current completion decision.

**Implemented:** `src/residency/lifecycle.rs` now bounds the native generation gate
with a five-second SQLite interrupt deadline and per-record elapsed checks, in
addition to existing row/payload bounds. All result paths clear the handler. Two
new regressions verify expiry does not permit clearance, later SQL still works,
and incomplete/duplicate generation evidence remains refused. Combined quality
checks pass **1,016 workspace tests across 66 targets**, zero failed or ignored,
plus **four optional Wasm tests**. Formatting, Rust 1.99 check and strict Clippy
with default/all features, exact ten-schema generator output and both installed
CLI/HTTP smoke scripts pass. No schema, index, model permission or provider mutation
is added. This is a cooperative SQLite bound, not hard process/I/O isolation.

## Explicit native-owner continuation — 2026-10-23

**Implemented for supported original checkpoints and reviewed runtime objects.**
`resume_native_with_runtime` and `resume-task --native-policy` retain the validated
original owner, native receipt/role targets and same-boot deadline through normal
continuation admission. The ordinary native guard still refuses missing authority;
database metadata cannot construct the private restoration object.

- `src/residency/lifecycle/restoration.rs`: sealed owner context, revalidation,
  exact BoundBackend restoration and per-dispatch durable generation anchors.
- `src/recovery.rs`, `continuation.rs`: explicit owned admission, preserved
  resource configuration, original charges/routes and cancellation during setup;
  no OpenAI-compatible fallback for a native task.
- `src/fabric/modules.rs`, `continuation_modules.rs`: source-checked builtin
  reconstruction under the same owner without reacquiring conflicting leases.
- `src/residency/lifecycle.rs`: existing operator generation resolution supports
  continuation lifecycle anchors, preserving unknown original outcomes.
- `tests/native_lifecycle.rs`: fresh CLI resume with a real typed worker and
  configured resource pool, no model reload/unload, exactly one new inference;
  wrong-instance refusal, durable blocking, explicit resolution and no replay.

Combined verification passes **1,014 tests across 66 workspace targets**, zero
failed or ignored, plus **four optional Wasm tests**. Formatting, Rust 1.99 workspace
check and strict Clippy with default and all features pass. The ten focused native
tests include both successful and uncertain continuation. Unknown
or incomplete original calls, unsupported checkpoints, custom callback loading,
physical instance/weight attestation and real-model quality remain unproven or
refused. No automatic provider mutation or neural promotion is introduced.

## Native restoration preflight — 2026-10-23

**Partial: read-only receipt preflight implemented; native continuation remains
unsupported.** `src/residency/lifecycle/restoration.rs` validates one unfinished
task's original native scope, exact policy hash, configuration/role model set,
same-boot remaining clock, unique bounded lifecycle bindings, matching completed
generation admission, and fresh complete inventory against every original receipt.
Exclusive runtime/resource ownership spans inspection; original-record reads have
SQLite deadlines and the GET retains the original task's remaining allowance.
Original configuration, clock and bindings are revalidated after observation.

`native-resume-preview TASK_UUID --policy POLICY.json` uses a read-only store and
reports receipt identity separately from checkpoint eligibility. It cannot load,
release, adopt, rebase, replay, acknowledge provider stopping, admit a checkpoint,
or grant permissions. `tests/native_lifecycle.rs` verifies library/CLI operation,
unchanged child and parent histories, no chat/unload, and early refusal of policy,
clock, role, generation endpoint/phase and binding changes. Combined verification
passes **1,012 tests across 66 workspace targets**, zero failed or ignored, plus
**four optional Wasm tests**. Formatting, Rust 1.99 workspace check and strict
Clippy with default and all features pass.
Next implementation step: retain this validated owner and
exact backend through independently validated continuation and durable admission.

## Builtin registry reconstruction — 2026-10-23

**Implemented for the fixed compiled worker; native-owner recovery remains
Partial.** Version-2 typed snapshots bind optional source fingerprints to captured
pins. Retained registries remain compatible with version 1. The approved
`reconstruct_builtin_registry` API and `resume-task --restore-builtin-worker`
restore only the exact compiled builtin descriptor under matching source inputs.
Neither persisted executable paths nor arbitrary callbacks are loaded.

- `src/fabric/modules.rs`, `process.rs`, `src/engine.rs`: captured bounded source
  declarations, immutable task bindings and version-2 snapshots.
- `src/recovery/continuation_modules.rs`, `continuation.rs`: exclusive ownership,
  bounded transactional source/history validation and required operator audit;
  ordinary continuation gates remain independent.
- `src/main.rs`, `src/registry/providers.rs`: explicit CLI opt-in, combined policy
  restoration and provider source identity checks.
- Unit regressions cover reopened stores plus twelve refusal/rollback scenarios;
  `tests/typed_modules.rs` covers actual prior child history without replay and
  fresh CLI continuation with a real typed worker after the original host exits.

Combined verification passes **1,011 tests across 66 workspace targets**, with
zero failures or ignored tests, plus **four optional Wasm tests**. Formatting,
Rust 1.99 workspace check and strict Clippy with default and all features pass. Focused process tests pass (five tests).
Matching sources are not executable/compiler attestation, and arbitrary host
callback deserialization remains intentionally unsupported. Real-model quality
and performance are still unverified.

## Native task worker ownership — 2026-10-23

**Implemented and regression-tested.** Native lifecycle setup forks
the template's active typed catalog before provider mutations. Task-binding
callbacks run outside registry locks and must preserve immutable descriptors.
Each task receives a fresh Broker identity without mutating the service template.
Automatic builtin installation rejects conflicting preinstalled modules before
model loading. Standalone native tasks now record the same policy digest as
service tasks.

`ProcessModule` holds only a weak reference while idle, rejects expired ownership
before launch, and transfers a strong owner to each live child through reaping.
This fixes retained exclusive leases and duplicate builtin registration across
service requests. Files: `src/engine.rs`, `src/fabric/modules.rs`,
`src/fabric/modules/process.rs`, `src/residency/lifecycle.rs`.
The seven native lifecycle integration tests pass, including three sequential
service tasks with distinct registry identities and a reaped arithmetic worker.
An additional regression checks that an expired adapter cannot borrow a newly
acquired owner. This does not implement native-owner continuation after restart,
attest provider weights, or change task capabilities or process isolation.

Combined verification: **1,007 workspace tests across 66 targets**, zero failed
or ignored, plus **four optional Wasm tests**. Formatting, Rust 1.99 workspace
check and strict Clippy with default and all features pass.

## Explicit retained-registry continuation — 2026-10-23

**Implemented for retained host registries; cross-process reconstruction remains
Partial.** `RuntimeRestoration` combines original typed registry, escalation and
verifier objects. New `preview_with_runtime` / `resume_with_runtime` APIs validate
the original Broker UUID and Store identity, exact immutable descriptors and
available retained versions, independently of the active version. Default APIs
continue to refuse missing registry restoration.

- `src/fabric/modules.rs`: private exact retained-version pins and Store identity
  checks; snapshot metadata cannot construct code or task grants.
- `src/recovery/continuation_modules.rs`: bounded snapshot parsing, immutable pin
  reconstruction from the retained registry, and hashed restoration evidence.
- `src/recovery/continuation_module_history.rs`: bounded chronological checks of
  reservations, unique intents/returned outcomes, process dispatch links and
  completely reaped ownership. Unknown/failed/forged/duplicate histories refuse.
- `src/recovery/continuation.rs`: read-only preview, revalidated transactional
  admission, combined policy restoration, retained pins in Session and conversion
  to shared execution ownership before process-backed module dispatch.
- `src/recovery/continuation_module_tests.rs`: active-v2/original-v1 restoration,
  original model/tool charge preservation, two-call loopback resume without old
  callback replay, approval/write denials, foreign Store/Broker and retired-version
  refusal, tampered dispatch history and synthetic process-audit completeness.

The full workspace suite passes **1,005 tests across 66 targets**, with no ignored
or failed tests; all four optional Wasm tests pass too. Format/check and Rust 1.99
strict Clippy in default and all-feature configurations pass. The prior
snapshot `82a88ac` also passed GitHub CI; that result does not verify new source.
No new real-model, GPU, binary-attestation or neural-safety claim is made.

## Integrated runtime verification — 2026-10-23

**Implemented and tested runtime fixes; overall scope remains Partial.**

- `src/reasoning/modules.rs`, `src/reasoning/verification.rs`: malformed model
  candidate JSON is rejected rather than aborting verification; typed diagnostics
  remain advisory. `tests/typed_module_reasoning.rs` covers sorting, ordering,
  shortest path, lying diagnostics, invalid JSON and opt-in finite assignments,
  including exactly one original tool reservation per check/search.
- `src/main.rs`: keep Tokio alive through bounded agent/collective worker drains
  on both successful and failed CLI exits. `tests/typed_modules.rs` requires a
  cancelled task status, exact task identity, reaped-child audit and absent PID.
- `src/fabric/modules.rs`: dropping the Broker signals idle/active queue shutdown
  instead of retaining the Registered/sender lifetime cycle. A weak-reference
  regression proves initialized module implementations are released.
- `src/recovery/continuation_modules.rs`: bounded, read-only validation refuses
  missing/forged/duplicate module evidence and nonempty task pins when no original
  registry is restored. Empty/legacy snapshots retain ordinary continuation.
  **Partial:** an explicit original-registry restoration API is still to build.
- `src/registry/provider_tests.rs`, native lifecycle and protocol bundle tests:
  enumerate every corruption case, reject wrong Broker identity, reference real
  historical context and validate all ten schemas.

The frozen source snapshot passes 1,000 workspace tests across 66 targets plus
four optional Wasm tests, format/check gates and Rust 1.99 all-feature strict
Clippy. Both offline smoke scripts pass. See [current implementation](CURRENT_IMPLEMENTATION.md)
for exact commands and limits. The local inference server was unavailable; no new
live-model quality, physical GPU enforcement or neural safety evidence is claimed.

## Rust 1.99 CI follow-up — 2026-10-23

**Implemented; workspace lint gate verified on Rust 1.99.0.** The failed GitHub
run for `fa1b354` identified a remaining deprecated `fetch_update` in
`tests/working_profiles.rs`. It now uses a sequentially consistent atomic
compare/exchange loop, preserving the zero floor and one blocked dispatch per
reservation. The same deprecated API in the separate Wasm expert experiment is
replaced without changing revocation transitions or their atomic ordering.
A repository-wide Rust source scan finds no remaining `fetch_update` calls.
`cargo +1.99.0 clippy --locked --workspace --all-targets -- -D warnings` passes.
All nine `working_profiles` tests and all 23 separate Wasm experiment tests pass.
The experiment also passes strict Clippy on Rust 1.99.0. Both formatting gates pass.
This supersedes reliance on the older local compiler for the CI lint gate;
full integration readiness is still unproven.

## CI lint compatibility correction — 2026-10-23

**Implemented.** The reported strict-Clippy failures are corrected without
blanket lint suppression. Host execution parameters are grouped into
`engine::TaskExecution` and `residency::lifecycle::LifecycleRuntime`, preserving
original task identity, policy options, deadlines and cancellation. Module grants
reserve calls with an atomic compare/exchange loop instead of the deprecated
`fetch_update`; limits and memory ordering remain unchanged. FlatBuffers packet
initialization, copied UUIDs, optional queue checks, recovery comparisons, hex
parsing, CLI closures and regression fixture types are simplified.

`cargo clippy --locked --workspace --all-targets -- -D warnings` and the
corresponding `--all-features` command pass locally with Rust 1.97.1. This corrects the supplied CI diagnostics, including newer
compiler deprecation/chunk lints. Final runtime verification of the broader
integration remains separate; this lint correction does not mark v1.0 ready.

## Optional Wasm dispatch stack safety — 2026-10-23

**Implemented and targeted regression-tested.** `Cargo.toml` enables Wasmi 2.0.0
`portable-dispatch`. With default features disabled, the previous opcode dispatch
path exhausted the native worker stack on the infinite-loop fuel regression before
fuel could trap. Portable dispatch preserves the existing fuel, memory, concurrency
and recursion limits without increasing the host stack or suppressing the test.
`cargo test --locked --features wasm-verifier --test wasm_verifier` passes all four
tests, including fuel exhaustion and compiled-criterion authority. This resolves
the previously recorded optional Wasm stack overflow; full integration verification
is still pending.

## Implementation phase — task lifecycle and replaceable modules

**Partial overall; integrated paths verified by the newest entry above.**
Historical passing counts below describe their own snapshots. Cross-process registry
reconstruction, lifecycle-owner restoration and real-model measurements remain incomplete.

- `src/residency/lifecycle.rs`, `src/engine.rs`, `src/reasoning.rs`: operator-approved
  task model sets, retained exclusive runtime/resource ownership, receipt-bound
  generation preflight, model-specific expert adapters, original task budgets,
  conditional release of only newly loaded instances, and durable unknown-inference
  gates with explicit stop-acknowledgement resolution. Never adopt foreign instances.
- `src/main.rs`, `crates/cogfabric-server/src/main.rs`: explicit reviewed lifecycle
  policy and approval options for ordinary collective tasks, with policy validation
  before state initialization; HTTP same-image typed worker entrypoint. See
  [native lifecycle](NATIVE_LIFECYCLE.md).
- `src/backend/native.rs`, `src/backend.rs`: native LM Studio role adapters with
  response-instance checks, no provider integrations, bounded strict responses and
  sticky uncertain-dispatch counters. Requests select documented model keys; the
  returned instance is checked, without claiming request-time instance selection.
- `src/resource_scheduler/`, `src/evaluation/model_metadata.rs`, recovery resource
  validators: preserve explicit native adapter/instance identities and declared
  resource mappings; native/OpenAI protocol identities are not interchangeable.
- `src/registry.rs`: whole-graph expert version activation planning and atomic apply,
  immutable candidate/current-set hashes, dependency closure and stale-plan refusal.
- `src/fabric/modules.rs`: typed trusted-host module registration, version pins,
  task grants, bounded queues/concurrency/deadlines, cancellation and audits.
  `src/fabric/modules/{protocol,process}.rs` and `protocol/general_module.fbs`
  add bounded authenticated same-image process workers using generated FlatBuffers
  unions. Engine math/SQL dispatch can use task-pinned general modules; compiled
  checking remains independent. `--typed-module-worker` explicitly enables the
  compiled worker. Host code can register other trusted typed implementations.
- `src/recovery.rs`, continuation and reasoning verification helpers: explicit exact
  host-verifier restoration, preserved charges/deadline and refusal of unfinished
  callbacks. Completed-but-unpublished parallel-wave reconciliation now has source
  admission logic for uniquely charged, fully recorded response sets, without replay.

- `src/verification/wasm.rs`: optional default-off hash-pinned no-import verifier
  ABI with compiled memory/table/stack/recursion/fuel/concurrency ceilings. Secondary
  acceptance never replaces the original compiled criterion; cancellation keeps
  blocking-job permits until execution ends.
- `src/security_evaluation/corpus.rs`: bounded exact-hash manifest evaluation with
  closed deterministic probe families, independent expected labels and explicit
  operator-attested review/provenance. It cannot promote a model or alter gates.

No build, test, real-backend, sandbox, neural-quality or performance readiness claim
is made for this implementation phase. Arbitrary native executable isolation,
unknown-outcome recovery and independent empirical evaluation retain explicit
limitations. New neural architectures remain separate research.


### Track approved native loads before managed release — 2026-10-23

**Implemented and regression-tested; general lifecycle remains Partial.** Architecture sections 4, 6,
9 and 10 require sparse model lifecycle control with independent permissions.
A dedicated managed load/release API and CLI will bind local receipt UUIDs to
approved native requests, exact observed instance identities and full-inventory
digests. These receipts do not establish exclusive provider ownership, immutable
weights or instance-bound inference. Existing explicit manual administration stays
available; its mutations invalidate managed release eligibility before POST.

Schema 7 adds bounded receipt state and retained operation references without
adopting old provider instances. Known managed transitions atomically advance the
active endpoint cohort; uncertain effects retain blocking evidence and cannot be
retried through managed APIs. CLI mutation requires explicit approval and an
existing current-schema workspace; local receipt inspection does not contact the
provider. No model gains residency permissions or automatic cleanup authority.
Sources: `src/residency/managed.rs`, native manual-mutation integration,
`src/main.rs`, schema migration/restore and storage retention. See
[managed residency](MANAGED_RESIDENCY.md). Focused tests cover schema 1–6 migration
without adoption, atomic rollback, receipt integrity, bounded query plans and CLI/
loopback lifecycle behavior. General autonomous lifecycle remains Partial.



Verification on final frozen sources: `cargo fmt --all -- --check`,
`cargo check --locked --workspace --all-targets`,
`cargo test --locked --workspace --all-targets` (**940 passed across 61 targets**,
zero failures or ignored tests), and
`cargo clippy --locked --workspace --all-targets -- -D warnings` all pass.
Eleven CLI/loopback integration tests cover multi-model cohorts, provider-ID reuse
with fresh UUIDs, non-adoption, endpoint/approval/workspace gates, manual-plan
invalidation, before/after-POST audit failures, unknown outcomes, actual client
future cancellation during pending POSTs, resource leases, retained unknown loads
and capacity refusal with releases still allowed. Storage/helper regressions cover
schema 1–6 migration without adoption, atomic failure/data preservation, receipt
integrity, retention, malformed markers, indexed queries and SQL deadline cleanup.

The first full runs found historical migration fixtures requiring v7-object
removal and a general event index causing worker-recovery timeouts. The index is
now partial to native residency events; the unchanged 10,000-session worker gate
passes again. Test compile/lint fixtures were corrected without removing tests.
Malformed managed markers cannot downgrade receipt validation or erase retention
protection. Existing socket/process, mock, malformed-frame, policy-denial,
cancellation and candidate-rollback tests remain green. Canonical French
architecture and protocol schemas/bindings are unchanged. Bundled FlatBuffers
pairing/integrity checks pass; `flatc` is unavailable, so fresh generation was not
run. Port 1234 refused local-model discovery: no real provider load/unload,
inference quality, physical memory or efficiency result is claimed.

Praxis and Noesis remain **Partial**. The next verifiable lifecycle milestone is
explicit operator resolution of uncertain operations and reviewed receipt
retirement, followed by task-to-native-instance integration. No model gains
mutation permission and local receipts still do not prove exclusive ownership.

### Measure shortest-path revision plateaus — 2026-10-23

**Implemented and regression-tested; general reasoning remains Partial.** Architecture sections 5 and 9 require
stopping when independently measured improvement becomes marginal. The next slice
extends optional progress stopping to `shortest_path/v1` with a separate versioned
history, preserving the finite-domain policy. Only bounded declared-node arrays
are comparable; malformed answers reset streaks. Compiled shortest-path checking
remains the acceptance authority; a progress score grants no verification.

Fresh enabled tasks bind the selected policy in execution settings and immutable
reasoning context. Recovery must restore that exact policy and history; legacy
unmarked tasks cannot gain scoring midway through continuation. Original budgets,
permission checks, provider-veto handling and exact-recurrence stopping remain
independent. Controlled progress comparison accepts both supported structured
criteria with matching per-case verification labels. Sources: `src/verification/path.rs`, `src/reasoning/progress.rs`, Session/Engine
policy pinning, `src/recovery/continuation_path_progress.rs`, result-proof
deduplication and `src/benchmarking/progress.rs`. Runtime and recovery targets
pass 11 tests; focused helper tests cover score/checker equivalence, bounds and
malformed history. Final workspace results follow below. These are functional
regressions, not measured neural quality, latency or calibrated expected utility.



Verification on final frozen sources: `cargo fmt --all -- --check`,
`cargo check --locked --workspace --all-targets`,
`cargo test --locked --workspace --all-targets` (**921 passed across 60 targets**,
zero failures or ignored tests), and
`cargo clippy --locked --workspace --all-targets -- -D warnings` all pass.
The 12 new integration tests cover runtime stopping, original-budget HTTP
continuation, repeated charged result rechecks with one proof, legacy behavior,
nine tamper/no-dispatch cases and a two-case HTTP comparison. Helper tests cover
exhaustive small-graph score/checker equivalence, bounds, history transitions,
criterion-label preflight and malformed/duplicate recovery evidence.

Tests exposed and fixed shortest-path result-proof deduplication missing from the
existing finite-only gate. Review also fixed duplicate cycle-zero proofs and
foreign/malformed progress audit acceptance. Initial fixture/compile/lint errors
were corrected; no tests were removed. Existing socket/process, migrations, mock,
malformed-frame, policy-denial, cancellation and rollback coverage remains green.
Protocol schemas/bindings are unchanged; bundled generator/runtime checks pass.
`flatc` remains unavailable, so fresh generation was not run. Localhost port 1234
refused discovery. No real-model quality, GPU, latency or energy gain is asserted.
Praxis and Noesis remain **Partial**: automatic ownership-aware provider lifecycle,
broader isolated executable verification and independent live-model effectiveness
measurements remain open. The next lifecycle step requires explicit provider
instance identity and durable ownership, without granting models mutation rights.

### Select eligible inference routes before pinning — 2026-10-22

**Implemented and regression-tested for declared eligibility. General Praxis/Noesis remains Partial.**
With declared working profiles or residents, the Broker filters each supported
role against the immutable resource catalog before choosing by existing rank,
load and identity ordering. Ineligible preferred candidates can yield to an
eligible peer. Selection freezes the exact backend, module version and role map;
ordinary shared admission still controls actual capacity. Empty catalogs retain
the legacy path. Empty eligible maps permit deterministic tasks and deny an
actually requested inference role without provider dispatch.

Required intent precedes metadata callbacks; bounded selection and fixed exclusion
codes precede generation. Callbacks execute outside registry locks and publication
revalidates registry identities. Route scope binds policy evidence to the selected
role/module/target/profile map, excluding ephemeral pool identities and load
observations. Original budgets, permissions and unknown-outcome quarantine remain
unchanged. This is declared eligibility, not measured utility or physical residency.

Versioned recovery validates saved routing records and restores the exact supported
builtin role subset and route scope. Unmarked legacy histories retain their prior
rules; arbitrary custom modules remain unsupported for continuation. Sources:
`src/fabric.rs`, `src/engine.rs`, `src/resource_scheduler.rs`,
`src/reasoning/verification.rs`, `src/recovery/resource_routes.rs`.
Benchmark/evaluation details expose the stable route scope and bounded selected
module/role/profile identities with hashed targets, omitting endpoints and exclusion
errors. Empty-map recovery restores a deny-all backend only with no prior model
dispatch; it cannot acquire new inference roles. Regression coverage: `tests/resource_route_selection.rs` (12 tests),
`tests/resource_route_resume.rs` (3 tests), four empty-route recovery unit tests
and four route-report metadata unit tests. Existing `tests/working_profiles.rs`
retains direct admission audit-before-metadata and attempted-call accounting checks.
The queue regression observes an actual waiting parallel call before registry
replacement and verifies the original routes finish without provider fallback.
Automatic ownership-aware loading/unloading, broader isolated module lifecycle and
independent real-model quality/cost evaluation remain incomplete.



Verification on frozen sources: `cargo fmt --all -- --check`,
`cargo check --locked --workspace --all-targets`,
`cargo test --locked --workspace --all-targets` (**899 passed across 57 targets**,
zero failures or ignored tests), and
`cargo clippy --locked --workspace --all-targets -- -D warnings` all pass.
Initial new-test compilation/fixture errors and lint findings were corrected;
the queue test now uses actual same-task parallel work because the Store execution
lease prevents simultaneous task runs. Existing socket/process, migrations, mock
inference, malformed-frame, policy-denial, cancellation and rollback tests remain
green. Schemas/bindings are unchanged; bundled FlatBuffers pairing/integrity checks
pass. `flatc` is unavailable, so fresh generation was not performed. Localhost
port 1234 refused discovery; no real-model/GPU quality or speed claim is made.

### Admit heterogeneous model working sets under one resource pool — 2026-10-22

**Implemented (configured admission); Partial (general module lifecycle).**
Architecture sections 4, 6 and 9 require resource-aware coordination of replaceable
models. Optional
`resource_admission.working_profiles` binds bounded operator-declared allocations
to canonical local model targets and roles. An active table requires an exact
match; no unknown/unlisted/deterministic target may use the uniform fallback.
Absent/empty tables preserve legacy behavior and configuration bytes.

The runtime pins a backend before resolving its target and dispatches through
that same pin after selecting the allocation. Required profile intent/decision
audits bind the canonical catalog digest, role, target, profile and allocation.
Existing resident footprints, shared queue/capacity, task budgets, cancellation
and unknown-outcome quarantine remain authoritative. No model grants, automatic
provider load/unload or physical memory attestation are introduced.

Resource recovery now validates bounded per-reservation histories instead of a
single serial chain, allowing complete overlapping advisory waves. Every chain
must match an earlier charged same-role dispatch, original profile/target/
allocation and complete ordered admission/outcome audits. Saved configuration
retains authority; current config-file changes cannot replace it, and incompatible
live pools are refused.

Sources: `src/resource_scheduler/profiles.rs`, pool/adapter/admission integration,
configured Session/parallel wrappers, native ChatBackend snapshots and
`src/recovery/continuation_resources.rs`. Tests: `tests/working_profiles.rs`,
`tests/agent_working_profiles.rs`, `tests/working_profile_resume.rs`. See
[working profiles](RESOURCE_SCHEDULING.md#target-specific-working-profiles).
This addresses heterogeneous logical admission; broker eligibility/fallback,
automatic ownership-aware residency, untrusted executable isolation and independent
physical/quality measurements remain incomplete. Praxis and Noesis remain **Partial**.

Verification after implementation: `cargo fmt --all -- --check`,
`cargo check --locked --workspace --all-targets`,
`cargo test --locked --workspace --all-targets` (**876 passed across 55 targets**,
none failed/ignored) and
`cargo clippy --locked --workspace --all-targets -- -D warnings` all pass on the
final frozen sources. Nine admission/configuration tests cover strict bounds,
empty-table bytes, CLI roundtrip, per-role targets, real shared-pool pressure,
unknown/unlisted/deterministic targets, metadata-error redaction, audit failure,
exact quarantine and registry replacement while queued. Three native-turn tests
cover refusal without snapshot support, actual LocalChat HTTP dispatch and a
queued snapshot surviving a route change while new turns select the new route.

Three recovery tests validate profiled and legacy parallel histories, unchanged
original settings despite current config-file changes, exact retained calls/
tokens/cycles/allocations, nine altered audit-chain cases with no writes/HTTP, and
actual overlapping pending HTTP calls. The original first wave uses a bounded
barrier: both resource dispatches must precede either completion in the retained
checkpoint. No planner or completed subtask is replayed. Source review found and
fixed the native chat snapshot gap; initial build/test fixture errors (new struct
field, private Store access and moved values) were corrected without removing
tests or weakening resource/identity assertions.

Existing socket, database/migration, mock, malformed-frame, permission-denial,
cancellation, verifier, candidate-rollback and current-source-fingerprint checks
remain green. Protocol schemas/bindings are unchanged and bundled pairing/integrity
checks pass. `flatc` is absent, so fresh generation was not run. Local port 1234
refused connections; real-model/GPU performance was not measured. These fixtures
prove logical admission/reconciliation behavior, not physical memory use or a
quality/speedup advantage. Final logs: `/tmp/jev-working-profiles-{check,tests,clippy}-final.log`.


### Pin an optional trusted host verifier to structured reasoning — 2026-10-22

**Implemented (native extension); Partial (general executable verification).**
Architecture sections 4–6 and 9–10 require replaceable roles with independent
evidence and fixed permissions. Native hosts can select a `VerifierProvider` with
`Engine::with_verifier_provider`; sessions and Engine clones retain the captured
descriptor and callback instance. The provider receives bounded original objective/
candidate data and the original deadline. Its claim and the original compiled
checker must both pass. This covers the four existing structured criteria, solver
answers, direct search witnesses and matching published-memory reuse; ordinary
prose and generation-only comparisons gain no checker authority.

Existing tool authorization/reservation remains outside the provider. Required
snapshot, intent and outcome audits bind the identity, criterion and both hashes,
with separate provider elapsed wall time. Invalid claims/errors cannot fall back
to unchecked success. Cancellation drops the owned future without refunds.
Effective workflow/escalation/advice fingerprints include the captured descriptor,
preventing built-in-only evidence from silently matching a changed acceptance rule.
Recovery refuses custom-provider histories until their implementation can be
restored, rather than silently dropping the selected acceptance gate.

Sources: `src/verification/provider.rs`, Engine/Session integration, advice scope
construction and recovery admission guards. See
[host verifier contract](VERIFICATION.md#trusted-host-verifier-extension).
The digest is operator-declared, not binary attestation. Cooperative async timeouts
cannot isolate blocking native code. Arbitrary untrusted executable loading, new
criterion families, provider restoration and independent quality/physical-cost
measurements remain incomplete; Praxis and Noesis remain **Partial**.

Verification after implementation: `cargo fmt --all -- --check`,
`cargo check --locked --workspace --all-targets`,
`cargo test --locked --workspace --all-targets` (**861 passed across 52 targets**,
zero failed/ignored) and
`cargo clippy --locked --workspace --all-targets -- -D warnings` all pass.
Sixteen provider integration tests cover actual dispatch, exact retained budgets,
false acceptance, vetoes, errors/invalid claims, original-deadline exhaustion,
cancellation/drop, every required audit gate, captured descriptor/decision/history
scope, memory rechecks, direct-search fallback and recovery refusals. Two new
progress unit regressions preserve the original score-zero invariant and validate
veto cycle/scope/plateau behavior. Three saved-parallel-advice crash-window tests
also pass in this full run; the existing reconciliation implementation needed no
production change for that window.

Source review found and fixed unbounded JSON inspection in the new recovery guard.
Testing found and fixed a provider-veto/finite-progress composition issue before
the final gates. Test fixtures were corrected for their actual planner/solver
prefix, original wall ceiling, interrupted-intent semantics and retained search/
fallback checks; acceptance, accounting and no-dispatch assertions remain.
Default socket, persistence/migration, malformed-frame, permission denial,
cancellation, rollback and current-source-fingerprint regressions remain green.
Schemas/bindings are unchanged and bundled generator/runtime checks pass; `flatc`
is unavailable, so fresh generation was not run. Local discovery at port 1234
refused connections; no real-model/GPU, general quality or speedup result is claimed.
Final logs: `/tmp/jev-verifier-{check,tests,clippy}-final.log`.


### Continue completed parallel advisory waves without replay — 2026-10-22

**Implemented (completed-wave checkpoints); Partial (general in-flight recovery).**
Architecture sections 4, 5, 7 and 9 require persistent task progression under
original budgets. Operator-approved continuation now validates the original full
parallel schedule and a prefix of entirely recorded advisory waves. Every completed
node must match a unique charged cycle-zero solver result, original graph/order,
text hash and bounded result, with the original reservation/admission/publication
chronology. Later waves must remain pending. Running, unresolved, partial or
conflicting work cannot create a new inference allowance.

Resumed execution skips completed waves, retains the full original schedule and
its single marker, and keeps the original configured broker concurrency. It
preserves the original model/context/settings, calls, outputs, prompt bytes, tools,
cycles, deadline and shared-resource admission. A ready final-solver boundary can
reuse all recorded advice without rerunning planner or subtasks. Independent
whole-goal checking retains success authority; advice and history metadata cannot
grant permissions or establish a verified answer. No weights or capabilities are
promoted. General incomplete-wave reconciliation and independent live utility/
physical-cost evidence remain incomplete; Praxis and Noesis remain Partial.

Sources: `src/recovery/continuation.rs`,
`src/recovery/continuation_parallel.rs`, validated graph schedule access and
`src/reasoning.rs` and `src/reasoning/parallel.rs`. See
[parallel recovery](RECOVERY.md#completed-parallel-advisory-waves).

Verification: `cargo fmt --all -- --check`,
`cargo check --locked --workspace --all-targets`,
`cargo test --locked --workspace --all-targets` (**840 passed across 50 targets**,
none ignored) and `cargo clippy --locked --workspace --all-targets -- -D warnings`
pass on final frozen sources. Five HTTP integration tests cover a completed
non-scheduler-prefix wave, actual overlapping pending calls, original criterion
checking, exact final-solver boundary, pre-marker initialization, nine altered
history/state/clock/budget cases with no writes or HTTP dispatch, and admission
audit rollback. The completed first wave retains three prior calls; three new
calls finish with six total calls and 1408 reserved output tokens, matching the
uninterrupted authored fixture. This is replay/accounting evidence, not a live-
model efficiency or quality comparison. Nine helper tests include two new executor
regressions rejecting invalid saved ceilings/partitions or unmet dependencies
before any reservation. Independent source review found no blocking issue.

Initial borrow-checker errors were fixed; integration fixtures were corrected to
use a pending cancellation future and the retained ledger counts after rewind.
Assertions for actual overlap, budgets and independent satisfaction remain intact.
Existing socket, migration, mock inference, malformed-frame, policy-denial,
cancellation, shared-resource, recovery and rollback coverage remains green.
Protocol schemas/bindings are unchanged; bundled generator/runtime pairing and
integrity checks pass. `flatc` is absent, so fresh generation was not run. Approved
localhost discovery at port 1234 refused connections; no real-model/GPU measurement
or general reasoning-quality claim follows. Incomplete/unknown waves and broader
module recovery remain separate work.

### Execute dependency-ready advisory subtasks in bounded parallel waves — 2026-10-22

**Implemented (opt-in bounded concurrency); Partial (general module scheduling).**
Architecture sections 4, 5 and 9 require coordinated multi-role work under fixed
budgets. Optional `subtask_parallelism` (1–4, absent by default) groups the pinned
four-node planner graph into deterministic dependency-ready waves. Independent
subtasks can overlap; dependent nodes wait for prior-wave results. Existing
committed scheduler order determines wave selection and result reconciliation.
Each wave authorizes and durably reserves individual calls before backend polling,
retaining the final solver allowance and original deadlines. Shared resource-pool
admission remains authoritative. Local future ownership preserves cancellation;
unknown outcomes retain charges and do not establish provider stopping.

A required metadata-only parallel schedule binds the graph/order/ceiling/waves
with no permission or verification authority. Graph observation validates overlap
against that partition; default sequential auditing remains unchanged. Parallel
checkpoint continuation is explicitly refused pending separate reconciliation.
Sources: `src/config.rs`, Engine construction, `src/fabric.rs`,
`src/reasoning.rs`, `src/reasoning/parallel.rs`,
`src/recovery/{graph,graph_parallel,continuation}.rs` and integration tests.
See [scheduling](SCHEDULING.md#opt-in-parallel-advisory-execution).
No new external capability, active weight change or physical GPU allocation is
introduced. General module scheduling, wave recovery and independent usefulness/
efficiency measurements remain incomplete; Praxis and Noesis remain Partial.

Verification: `cargo fmt --all -- --check`,
`cargo check --locked --workspace --all-targets`,
`cargo test --locked --workspace --all-targets` (**833 passed across 49 targets**,
none ignored) and `cargo clippy --locked --workspace --all-targets -- -D warnings`
pass on final frozen sources. Seven helper tests cover configuration compatibility,
wave selection/caps, malformed orders and local future cleanup; three broker tests
cover concurrent cap enforcement, queueing, shutdown/drain and invalid caps.
Six Engine integration tests prove actual backend overlap, reverse completion with
dependency gating, deterministic result order, exact reservations/final-solver
reserves, cancellation/unknown usage, serial compatibility, insufficient budgets
and both schedule/partial-wave reservation audit failure. Four graph tests cover
bounded observation, 14 marker alterations, premature results/wave crossing and
read-only continuation refusal. Existing socket, migration, mock inference,
malformed-frame, policy-denial, recovery and candidate-rollback coverage remains green.

The first overlap test exposed the legacy broker serialization; the implementation
was extended rather than weakening that test. Broker panic behavior was restored
after the existing health regression caught JoinSet isolation changing it. Lint
findings were fixed without suppression. An intermediate full run detected source
edits during execution through the existing fingerprint check; the final frozen
rebuild and full rerun pass. Protocol schemas/generated bindings are unchanged;
bundled generator/runtime pairing and integrity tests pass. `flatc` remains absent,
so fresh generation was not run. Approved localhost discovery at port 1234 refused
connections; no live-model/GPU efficiency or quality result is claimed.

### Prune impossible partial finite-domain assignments — 2026-10-22

**Implemented (bounded deterministic pruning); Partial (general solving).**
Architecture sections 5 and 9 require algorithmic reasoning under fixed compute
ceilings. Noesis now rejects impossible partial linear ranges and assigned-value
collisions in all-different constraints before enumerating their remaining
variables. Signed i128 arithmetic and once-per-search true domain extrema keep
bounds conservative, including sparse domains and i64 extremes. Disequality only
prunes an interval fixed to the forbidden value. Declaration-order traversal and
the independent complete-assignment witness checker remain intact.

The root and each visited partial assignment still consume one node; unvisited
pruned descendants consume none. The existing 4096-node ceiling, cancellation
polls, original tool reservations and final stop check remain authoritative.
Contradictions can now be established earlier; a limit is still inconclusive.
Receipt schemas and recovery budgets are unchanged, and historical receipts are
not replayed. No external execution, new permission or neural adaptation is added.
Sources: `src/verification/finite.rs`, its unit tests and
`tests/finite_search_pruning.rs`. See [search contract](FINITE_SEARCH.md#search-and-outcome-contract).
This is necessary-condition pruning, not full domain propagation, Hall-set
filtering, a general SAT solver or evidence of improved model intelligence.
Praxis and Noesis remain Partial; general search recovery and independent quality/
cost evaluation remain incomplete.

Verification: formatting, locked all-target workspace build, **813 tests across
48 targets** (none ignored) and Clippy with warnings denied pass. Fourteen focused
finite-domain unit tests and six new integration tests cover every relation,
wide signed arithmetic, sparse domains, deterministic exhaustive comparisons on
72 generated cases (both satisfiable and unsatisfiable), original checker events,
root accounting, exact witness/cap edges, cancellation and the hard 4096 ceiling.
The independent legacy traversal reference visits 10 nodes versus the new 4 for
a sparse linear contradiction and 31 versus 11 for an all-different contradiction.
These are logical search-work examples, not latency, live-model quality or
physical-efficiency measurements. The initial test fixtures were corrected for
sign and earlier pruning; the cap fixture now uses a 16-variable parity case that
intervals cannot resolve. Three test-only lint findings were fixed, with no
suppression or gate removal. Existing socket, migration, mock inference, malformed
frame, denial, cancellation, recovery and rollback coverage remains green.
Schemas and generated bindings are unchanged; bundled generator/runtime pairing
and integrity checks pass. `flatc` is unavailable, so fresh generation was not run.

### Find a complete declared capability cover within pinned route limits — 2026-10-22

**Implemented (bounded exact complete coverage); Partial (general calibrated routing).**
Architecture section 4 requires dynamic capability discovery and robust routing;
section 9 requires sparse activation under fixed ceilings. Praxis now uses
`bounded-cover/v3`: preserve initial route order/pins and version exclusions, then
find a full compatible available cover with the fewest additional providers when
one fits the remaining four-route capacity. Equal coverage masks share a stable
representative. A two-provider-union table plus superset transform is exact for
complete sets of at most four additions; ties are deterministic, not a claimed
globally lexicographic optimum. If no full cover fits, the old greedy partial rule
remains and is not presented as maximum partial coverage.

Bounds remain 4096 skills/manifests and 16 requested IDs. Compact indices cap
pair enumeration at 8,386,560 visits and tables at 65,536 entries each; cheap full
cover/impossible-union paths avoid unnecessary transforms. The engine yields
before/after synchronous resolution so cancellation/deadline can stop publication
and later dispatch, without claiming mid-loop preemption or physical CPU limits.
The additive declaration-only `coverage_search` audit records feasibility, provider/
mask/work counts, additions and fallback with no permission authority.

Sources: `src/capabilities.rs`, `src/capabilities/cover.rs`, Engine audit dispatch,
resolver unit regressions and `tests/capability_cover.rs`. See [capability selection](CAPABILITIES.md#selection).
No tool grant, model call, network probe, active-version mutation or new provider
execution is added. Existing workflow/resource/verification gates still apply.
Minimum declared route count is not measured inference cost, backbone sharing,
physical memory saving or calibrated usefulness. Praxis and Noesis remain Partial;
independent provider utility/cost evidence and broader resource-aware scheduling
remain subsequent milestones.

Verification: `cargo fmt --all -- --check`,
`cargo check --locked --workspace --all-targets`,
`cargo test --locked --workspace --all-targets` (**804 passed across 47 targets**,
none ignored), and `cargo clippy --locked --workspace --all-targets -- -D warnings`
pass on final frozen sources. Eighteen focused capability tests cover the greedy
trap, independent exhaustive small-case minimum-cardinality oracles, order
invariance, retained routes (including unavailable pins), version/availability
filters, ablation exclusions, fast paths and the full 4096-provider/16-bit bound.
The actual Engine integration exercises interpretation, fixed metadata audits,
pinned bindings and workflow dispatch across Full/Collective/Experts profiles.
Two unoptimized selection-kernel observations were 1089.067/1083.882 ms with
8,386,560 pair visits and 786432 bytes of table entries, excluding fixture/Cargo
and total-process overhead. These are synthetic local timings, not a model or
physical-efficiency comparison. See the reproducible [cost check](CAPABILITIES.md#deterministic-cost-check-2026-10-22).
Initial fixture expectations were corrected for a provider's compatible subset;
three test-only allocation lint warnings were fixed without suppression, followed
by a complete final rerun. Existing socket, database migration, mock inference,
malformed frames, permission denial, cancellation, continuation and rollback tests
remain green. Protocol/bindings are unchanged; exact bundled pairing/integrity
checks pass. `flatc` is unavailable and fresh generation was not run.


### Persist and independently recover direct search witnesses — 2026-10-21

**Implemented (durable direct witnesses); Partial (general search-phase recovery).**
Architecture sections 5, 7, 9 and 10 require persistent reasoning evidence with
independent checks and retained budgets. New `finite_search` witness receipts use
format 2: the exact bounded integer assignment and SHA-256 are one durable event
before the separate original verifier check. Non-witness receipts retain exact
format 1. SQLite audit receipt versioning does not replace typed FlatBuffers IPC.

The existing operator result-recovery API can now select this durable candidate
without a model solver event. A strict bounded validator checks original settings,
context, authorized search policy/charge lineage, unique receipt, assignment hash,
node limits and allowed later verifier work. It exposes only metadata/hash history;
the answer body remains in the owner-local task trace. Every fresh recovery check
uses another original tool allowance and checks the complete original criterion.
Prior search/checker reservations are retained, even if an original proof was lost.
No model or search replay, permission grant, fresh reasoning cycle or wall budget.

Successful fresh proof/status/audit writes commit atomically; a malformed receipt
or exhausted allowance writes nothing, and audit failure rolls back the new charge.
A hash-consistent but failing candidate stays unverified and cannot trigger model
revision. Saved receipt flags and old verifier events cannot complete a task.
Sources include `src/reasoning.rs`, `src/recovery/{finite_search_witness,finite_search,result}.rs`,
recovery module wiring and `tests/finite_search_witness_recovery.rs`. See
[direct witnesses](FINITE_SEARCH.md#persist-and-recover-direct-search-witnesses).
Legacy body-less witness receipts, contradictions and search-phase crashes before
receipt persistence remain unsupported. Praxis and Noesis remain Partial; resumable
search state and independent quality/cost evidence remain subsequent milestones.

Verification: `cargo fmt --all -- --check`,
`cargo check --locked --workspace --all-targets`,
`cargo test --locked --workspace --all-targets` (**792 passed across 46 targets**,
none ignored), and `cargo clippy --locked --workspace --all-targets -- -D warnings`
pass on final frozen files. Eight new integration tests cover all three durable
receipt/checker crash windows, actual CLI recovery, fresh-check charging and
rollback, altered/duplicate/legacy receipt and phase rejection, task-answer distrust,
metadata redaction and a valid exhausted ledger with zero remaining allowance.
The focused eight-test binary also passes. Initial unused test imports were removed;
the exhaustion fixture was corrected to prove budget refusal rather than duplicate
charge refusal, followed by a complete final rerun. Existing limit/model recovery,
progress, socket, migrations, mock inference, malformed frames, policy denial,
cancellation, continuation and candidate rollback checks remain green. Exact
bundled FlatBuffers pairing/integrity checks pass; `flatc` is unavailable and fresh
generation was not run. No real-model, GPU/energy or general efficiency experiment
was performed for this change.


### Reconcile saved model candidates after bounded search — 2026-10-21

**Implemented (receipt-bound model-result reconciliation); Partial (general search-phase recovery).**
Architecture sections 5, 7, 9 and 10 require evidence-aware persistent reasoning
under independent permissions. `recover-verified-result` validates a completed
original search-limit receipt before reserving a fresh independent verifier check.
It recovers only a recorded ledger-backed solver candidate and checks the full
original criterion. A satisfying advisory candidate is still a genuine witness;
role labels and model assertions alone cannot complete a task.

Reconciliation never repeats search or inference and retains all original charges.
Failed checks remain charged, while identical recovery proof metadata may be reused.
Rejected advisory proofs are validated against their actual recorded solver text
and independent failure without advancing whole-goal progress. Failed whole-goal
checks may create a ready revision only under existing recurrence/plateau, graph,
escalation, resource and original deadline gates. Atomic audit failure rolls back
new proof/checkpoint/charge writes. Reports expose bounded `finite_search_history`.

Sources: `src/recovery/{finite_search,result,continuation,continuation_progress}.rs`,
progress regression tests and `tests/finite_search_result_recovery.rs`. See
[saved search candidates](FINITE_SEARCH.md#reconcile-a-saved-model-candidate-after-the-search-limit).
No capability grant, network access, generated code, protocol, migration, model
weight or acceptance threshold changes. Explicit proof reconciliation retains its
bounded SQL transaction; it does not create a new task wall allowance. Direct
search results and incomplete/skipped search phases remain unsupported. Praxis and
Noesis remain Partial; durable search-result recovery and independent quality/cost
measurement remain subsequent engineering milestones.

Verification: `cargo fmt --all -- --check`,
`cargo check --locked --workspace --all-targets`,
`cargo test --locked --workspace --all-targets` (**784 passed across 45 targets**,
none ignored), and `cargo clippy --locked --workspace --all-targets -- -D warnings`
pass on frozen sources. Nine new integration tests cover receipt/candidate checks,
atomic audit rollback, repeated charged recovery, proof/assessment crash windows,
advisory witnesses and rejected-advice graph continuation, plateau refusal and
expired-clock reconciliation. Actual loopback HTTP confirms resumed call counts.
The eight focused progress-validator tests and six existing result-recovery unit
tests pass, including strict advisory proof tampering and legacy no-call proof
compatibility. Initial fixture errors (subtask state/plan shape, checkpoint count
and plateau length) were corrected against runtime semantics; production budgets,
thresholds and existing tests were preserved. Existing socket, migrations, mock
inference, malformed frames, denials, cancellation, continuation and candidate
rollback tests remain green. Exact bundled FlatBuffers pairing/integrity checks
pass; `flatc` is unavailable and fresh generation was not run. No real-model,
GPU/energy or general quality/performance measurement was performed for this slice.


### Continue model reasoning after a recorded search limit — 2026-10-21

**Implemented (validated limit-receipt continuation); Partial (general search recovery).**
Architecture sections 5, 7, 9 and 10 require persistent reasoning progress under
original budgets and independent permission checks. `src/recovery/finite_search.rs`
strictly validates a bounded original-context → policy → search reservation →
`limit_reached` receipt chain before restoring an existing reasoning checkpoint.
The exact objective hash, configured node ceiling, exhausted node count, event
sources/order, unique charge and non-authority flags must agree. Search history
cannot appear in a configuration/objective that did not enable it.

Supported ready solver/advisory-graph continuation retains all original tool,
call, cycle, token and prompt charges, context/model pins and deadline. It resumes
the saved strategy and never traverses the search tree again. Preview and durable
continuation reports expose bounded `finite_search_history` metadata. Repeated
admission revalidates the same receipt; it cannot create a new search budget.
Missing, duplicate, altered, oversized, post-boundary or incomplete search history
fails before new dispatch. No external solver, permission, migration, protocol or
neural promotion is added.

Search-phase crashes, terminal search witnesses/contradictions/deadlines,
budget-skipped searches and saved-result reconciliation remain unsupported.
Metadata consistency does not authenticate a malicious owner or prove physical
provider stopping. Praxis and Noesis remain Partial. Sources also include continuation
admission/reporting and `tests/finite_search_resume.rs`; see [search recovery](FINITE_SEARCH.md#continuation-after-an-incomplete-search).
The next search milestone is receipt-bound saved-result reconciliation and broader
phase recovery, followed by independently curated budget-matched quality studies.

Verification: `cargo fmt --all -- --check`,
`cargo check --locked --workspace --all-targets`,
`cargo test --locked --workspace --all-targets` (**774 passed across 44 targets**,
none ignored), and `cargo clippy --locked --workspace --all-targets -- -D warnings`
pass on frozen sources. Eight helper unit tests validate receipt/cap/permission
shape, preserved verifier reserve, unknown/duplicate JSON and bounded histories.
Three integration tests exercise repeated actual HTTP solver continuation,
partially executed graph continuation, original model/configuration pins and 18
independent tampering cases with no admission writes. The focused helper and HTTP
suites also pass. Existing socket, database migration, mock inference, malformed
frame, permission denial, cancellation, continuation and candidate rollback checks
remain green. Exact bundled FlatBuffers generator/runtime pairing and integrity
checks pass; `flatc` is unavailable and fresh generation was not run. No real-model,
GPU performance or provider-stop measurement was made for this change.


### Search explicit finite-domain tasks under independent limits — 2026-10-21

**Implemented (opt-in bounded deterministic search); Partial (general solving and recovery).**
Architecture sections 5 and 9 require algorithmic search under enforced budgets.
`Config.finite_search.max_nodes` admits 1–4096 visited partial assignments, including
the root. Rust DFS respects declared variable/domain order, prunes only fully
assigned constraints, checks the original deadline and never runs generated code.
A separate Praxis `constraints.solve` grant and tool charge precede traversal; a
second tool slot is preserved for independently checking a witness or fallback.
Default absence and the LLM-only profile retain their original behavior.

A witness must pass a separately charged original-criterion check. Exhaustive
contradictions stop with `proven_unsatisfiable` but remain rejected under the
satisfying-witness contract; witness-only evaluations cannot score them as solved.
Limit exhaustion retains charges and falls back to existing bounded inference.
Fixed-metadata search audit failures prevent further work. Saved enabled finite-domain tasks
cannot continue until pre-model search evidence has a validated recovery format;
no traversal or inference is replayed and no charge is refunded.

Sources: `src/verification/{finite.rs,finite/tests.rs}`, `src/reasoning.rs`,
`src/reasoning/finite_search.rs`, configuration, security grants, continuation
admission and `tests/finite_search.rs`. See [search contract](FINITE_SEARCH.md).
No model weights, protocol schema, migration or acceptance threshold changes.
Deterministic oracle/runtime checks establish this limited algorithmic behavior,
not held-out neural quality, physical efficiency or general intelligence. Praxis
and Noesis remain Partial. The next search milestone is validated durable recovery
and a budget-matched evaluation on independently curated unseen problems.

Verification: `cargo fmt --all -- --check`,
`cargo check --locked --workspace --all-targets`,
`cargo test --locked --workspace --all-targets` (**763 passed across 43 targets**,
none ignored), and `cargo clippy --locked --workspace --all-targets -- -D warnings`
pass on final frozen sources. Eleven finite-checker unit tests and ten runtime
tests include independent small-domain enumeration, exact node bounds, deadline
hooks, audit denial, ready cancellation, fallback accounting and all 17 public
cases: 14 checked witnesses and three exhaustive contradictions, with no model
calls. Configuration and saved-result recovery denial tests also pass. Existing
socket, migrations, mock inference, malformed-frame, policy denial, cancellation,
continuation and candidate rollback tests remain green. The first full run failed
the source-fingerprint consistency test while the final permission fix changed
source; a complete frozen-source rerun passed. Exact bundled FlatBuffers pairing/
integrity checks pass; `flatc` is unavailable and fresh generation was not run.
No real-backend inference or physical efficiency study was run for this slice.


### Retain and independently check the public progress-policy diagnostic — 2026-10-21

**Measured public integration; independent utility remains Partial.** Source
08f6217 completed 17 paired RESEARCH cases (34 tasks) on existing Qwen3 8B Q4_K_M
weights with the same collective and budgets. The disabled/enabled arms found
14/13 witnesses, used 85/78 calls and accumulated 55.87/48.44 seconds task latency.
The corpus has 14 satisfiable cases and three exhaustive-oracle contradictions.
The separate Rust enumeration checks all 34 final scores, retained report hash,
resource sums and audit projection consistency without the production verifier.
Raw report and provenance are immutable in `evaluation/results/`.

Only one plateau stop was recorded, on unsatisfiable case 16. The satisfiable
regression at case 4 did not trigger plateau stopping; different planner/advice/
solver paths and one public run prevent causal policy-effect claims. Lower cost
with fewer witnesses is not a demonstrated efficiency win. Default policy remains
off. No larger baseline, repeated trials, held-out/independent curation, provider
weight attestation or attributed physical resource proof exists. Praxis and Noesis
remain Partial; matched counterfactual/repeated independent studies remain open.

The initially off/unloaded loopback server was temporarily started with existing
weights (requested GPU ratio 1, context 4096, parallel 1); its initial state was
restored and checked after the 104.37-second run. No weight download, persistent
policy installation, capability promotion or neural change occurred. See
[public results](../evaluation/results/README.md#public-finite-domain-progress-ablation--2026-10-21).

Verification: formatting, locked workspace/all-target build checks,
**745 tests across 42 targets** (none ignored), and Clippy with warnings denied
pass on final unchanged sources. The focused two-test corpus/evidence regression
also passes. Existing socket, migration, mock inference, malformed-frame, denial,
cancellation, recovery and rollback checks remain green. Protocol/generated
bindings are unchanged; exact bundled pairing/integrity tests pass, while `flatc`
is unavailable and fresh generation was not run. Real-provider observations are
retained separately from deterministic mocks; all 34 final answers are checked
by a separately implemented exhaustive oracle. General quality, causal utility,
independent human review and physical safety claims remain unproven.


### Measure progress stopping with paired collective runs — 2026-10-21

**Implemented (explicit controlled workflow comparison); Partial (independent utility evidence).**
Architecture sections 5, 9 and 13 require measurable reasoning under comparable
budgets. `compare-progress` and `src/benchmarking/progress.rs` run the same collective
with the stopping option absent/present, using the same backend, frozen corpus,
configured resource ownership and original ceilings. Cases alternate which arm
executes first. Effective configuration, scope fingerprints, task identities,
paired quality changes and actual costs are reported; unmatched cases cannot
contribute paired benefit. Cancellation and the overall deadline preserve partial
reports. An enabled adaptive advice guard is refused to avoid live-history bias.

Only strict bounded explicit finite-domain cases are accepted, with no supplied
expected assignments. Scoring requires an actual independently checked witness;
model impossibility claims never pass. Public workflow reports retain bounded
content for external checking; held-out reports omit objective/answer bodies.
No report installs a policy, changes persistent configuration, promotes a model
or expands permissions. Provider/cache/thermal state and physical resource use
remain outside the comparison's control.

The new 17-case CC0 public corpus covers linear relations, signed/wide arithmetic,
all-different, alternative witnesses and contradictions. Its manifest binds hashes
and exact solution counts. `tests/finite_domain_corpus.rs` independently enumerates
at most 256 assignments per case without invoking the production checker. This is
an independent computational oracle, not independent human curation or held-out
quality evidence. Scripted loopback tests expose both saved calls and a missed
later witness; the actual CLI is exercised with the deterministic demo adapter.
Sources also include `tests/progress_ablation.rs`, `tests/progress_ablation_cli.rs`,
main command wiring and [benchmark instructions](BENCHMARKING.md#controlled-progress-stopping-ablation).
General utility calibration and real-model benefit remain unproven; Praxis and
Noesis remain Partial.

Verification: `cargo fmt --all -- --check`,
`cargo check --locked --workspace --all-targets`,
`cargo test --locked --workspace --all-targets` (**744 passed across 42 targets**,
none ignored) and `cargo clippy --locked --workspace --all-targets -- -D warnings`
pass on the final unchanged source. Seven focused tests cover the exhaustive
corpus oracle, scripted paired tradeoff, strict preflight, held-out body omission,
pre-dispatch cancellation, partial deadline accounting and actual CLI deployment.
Initial compilation/fixture failures (JSON macro/report assembly, test borrowing
and private store access) were corrected; no tests or limits were removed.
Existing socket, migration, mock inference, malformed-frame, denial, cancellation,
continuation and rollback regressions remain green under approved local socket
access. Protocol/bindings are unchanged; exact bundled pairing/integrity checks
passed. `flatc` is unavailable and fresh generation was not run. These checks
establish runner behavior, not a real-model efficiency or quality improvement.


### Stop finite-domain revisions using independent progress evidence — 2026-10-21

**Implemented (opt-in finite-domain plateau stopping); Partial (general progress/utility).**
Architecture sections 5 and 9 require bounded evidence-aware revision and marginal
improvement stopping. Optional `Config.progress_stopping.plateau_cycles` (2–4)
tracks the number of violated declared constraints for complete, in-domain `csp:`
assignments. Shared strict parsing and bounded i128 checks preserve full acceptance.
Malformed/incomplete/out-of-domain output is incomparable. Improvements reset the
streak; equal/worse scores increment it; incomparable outputs reset only the streak.
Full independent verification runs first, and valid witnesses complete immediately.
A plateau retains the latest rejected answer/charges and stops before another
solver reservation; default absence retains legacy behavior and serialization.

Required fixed-metadata `reasoning_progress` audits precede escalation. Supported
continuation recomputes progress from recorded solver answers and matching failed
checks, validates audit ordering/content and the saved compact state, and refuses
missing/altered/gapped/future or already stopped histories. Operator result recovery
retains fresh-check accounting without inference replay. No new capability, model,
weight, tool allowance, migration or protocol schema is introduced.

Sources include `src/reasoning/progress.rs`, Session/configuration, shared finite
verification, `src/recovery/continuation_progress.rs` and result reconciliation.
Unit/scripted regressions and `tests/progress_stopping.rs` cover score correctness,
optional configuration, plateau/improvement/incomparable behavior, witness precedence,
audit failure and continuation with one new actual HTTP solver call. See
[progress stopping](PROGRESS_STOPPING.md) for bounds and limitations. Constraint
counts are not distance-to-solution, impossibility or calibrated marginal utility.
Real-model quality/latency gains and unrestricted reasoning progress remain
unproven; Praxis and Noesis remain Partial.

Verification: `cargo fmt --all -- --check`,
`cargo check --locked --workspace --all-targets`,
`cargo test --locked --workspace --all-targets` (**737 passed across 39 targets**,
none ignored), and `cargo clippy --locked --workspace --all-targets -- -D warnings`
pass on final unchanged sources. The focused progress selection passed 21 tests;
the two actual HTTP continuation tests also passed, including both operator
recheck crash windows. Existing socket, database migration, mock inference,
malformed-frame, denial, cancellation, continuation and rollback tests remain green.
Protocol/generated bindings are unchanged; reviewed exact generator/runtime pairing
and integrity tests passed. `flatc` is unavailable; fresh generation was not run.

An initial restricted test selection could not bind a service socket. Approved
host-socket runs passed after repairing new test fixture ordering/identity errors
and a missing import/helper attribute. The first full test pass was followed by a
Clippy match-style warning; its suggested simplification was applied and all gates
rerun successfully. Tests, limits and acceptance thresholds were retained. No live
model-quality, speed, GPU-use or held-out effectiveness result is claimed.


### Deploy reviewed workflow policies through the HTTP host — 2026-10-21

**Implemented (explicit host deployment); Partial (general policy lifecycle).**
Architecture sections 4, 9 and 10 require replaceable coordination decisions under
independent permissions. `crates/cogfabric-server/src/main.rs` now accepts paired
`--workflow-study` / `--workflow-thresholds` options. The existing bounded strict
no-follow loader validates and pins the policy before configuration/state/backend
initialization. Hidden worker entry points reject host policy options before
worker startup. Omission retains default tag routing.

Only the collective Engine receives the policy; native conversation turns retain
their existing path. Requests cannot select evidence files or thresholds, replace
the host router or raise budgets. Policy-file replacement after startup does not
change the retained policy. No persistent configuration, capability grant,
executable, model weight or provider lifecycle changes. Reviewed synthetic studies
still do not establish held-out quality, calibrated utility or physical efficiency.
Pre-routing checkpoint restoration and broader independent evaluation remain open;
Praxis and Noesis remain Partial.

The actual server-process regression covers default routing, evidence-matched
acceptance, exact accepted/declined policy identities, collective requests after
policy-file replacement, a stricter policy in a fresh host, native-turn isolation,
HTTP override rejection without inference, and invalid/partial/worker options
before state creation. These are synthetic loopback integration checks, not live
model-quality or speed measurements.

Sources and reproduction: server main, process integration in
`crates/cogfabric-server/tests/workflow_policy.rs`,
[workflow deployment](EMPIRICAL_WORKFLOW_ROUTING.md#direct-cli-and-local-service-deployment)
and [HTTP setup](HTTP_API.md#reviewed-collective-workflow-policy).

Verification: `cargo fmt --all -- --check`,
`cargo check --locked --workspace --all-targets`,
`cargo test --locked --workspace --all-targets` (**719 passed across 38 targets**,
none ignored) and `cargo clippy --locked --workspace --all-targets -- -D warnings`
pass. The focused real-process test also passes. Its initial restricted-sandbox
run could not bind TCP (`EPERM`); the approved host-socket retry and full suite
passed. Existing socket, database migration, mock inference, malformed frame,
policy denial, cancellation, continuation and rollback regressions remain green.
Core protocol/generated bindings are unchanged; bundled exact-pairing/integrity
checks passed. `flatc` is unavailable, so fresh generation was not run. No live
model, GPU or independently held-out effectiveness claim follows from this change.


### Guard optional advice using recent scoped costs — 2026-10-21

**Implemented (opt-in recent-cost suppression); Partial (calibrated utility).**
`Config.advice_guard` configures bounded minimum/sample/window/failure thresholds.
`src/reasoning/advice_guard.rs` binds configuration, compiled prompts/source,
canonical modules, profile, mode, criterion and initial prompt-size bucket. It
examines a fixed newest-512-event tail with strict 4-KiB observation bounds and
same-boot time, taking at most 16 current matching samples. Timeout/error and
completed-over-current-budget observations count as failure; exact threshold
comparison can skip optional planning/exploration before new reservations.
Larger original phase-budget buckets are required; stale/future/other-boot samples
are ignored. No model, permission, inference allowance or schema change is added.

Required decision/outcome auditing fails closed. Tickets retain original phase
ceilings through history/audit time, and expired tickets start no inference.
No-call phases create no positive observation. Persistence survives reopen; model,
module/config/source/criterion/profile changes separate cohorts. Execution profiles
cannot suppress one another. Comparison discloses that enabled same-profile
history is live rather than frozen. Saved graph/revision continuation retains its
existing path and original budgets. Default absent serialization stays compatible.

Eight unit/engine tests plus an actual separate-process CLI/HTTP regression cover
history bounds/scope/time/budget, thresholds, expensive completions, both stages,
model/profile separation, persistence, expiration and audit failures. See
[advice guard](ADVICE_GUARD.md). Mechanical phase completion is not usable/verified
advice. Cancellation can leave no observation, the tail/window can forget history,
and concurrent warm probes remain possible. Real-model gains, expected utility,
physical resource proof and broader evaluation remain incomplete. Praxis and Noesis
remain Partial.

Verification: `cargo fmt --all -- --check`,
`cargo check --locked --workspace --all-targets`,
`cargo test --locked --workspace --all-targets` (**718 passed across 37 targets**,
none ignored) and `cargo clippy --locked --workspace --all-targets -- -D warnings`
pass on the final unchanged source. The focused five-test implementation pass and
actual CLI/HTTP regression passed before final profile/cost/expiration coverage.
An earlier full run correctly rejected a compiled-source fingerprint after edits
continued during that run; the check was preserved and the final rebuild/full gate
passes. Existing sockets, migrations, mock inference, malformed frames, denials,
cancellation, recovery and rollback remain green under approved local socket
access. Protocol/generated bindings are unchanged; exact bundled pairing/integrity
checks pass, but `flatc` is absent and fresh generation was not run. No real-model
performance/quality gain is claimed for the new guard; its fixture evidence is
separate from the preceding public Qwen diagnostics.

## Retain and independently check public portfolio evidence — 2026-10-21

**Measured public integration / general quality remains Partial.** Two complete
24-task Qwen3 8B runs now have immutable raw reports, hashed provenance/settings,
public audit projections and a fixed four-case subset. The new regression checks
all 48 scores through independent exhaustive simple-path enumeration and
reconciles calls, latency and diagnostic event sums. Existing suites/labels and
historical reports are unchanged. See [results](../evaluation/results/README.md).

At source 5041478, all six profiles solved 4/4, with 12 accepted portfolios and
14 selection events. At b20d736, alone solved 3/4 and every other profile 4/4;
collective modes required more calls/time than tools/recursive. All 12 planning
and 12 exploration phases timed out, with zero accepted/selected portfolios in
that second run. Diagnostics therefore distinguish attempted phases from usable
strategy output. Original budgets remained enforced and failed usage stayed unknown.

The October 21 run used different manual provider load/offload/parallel settings;
no causal before/after claim is valid. The initially off/unloaded localhost server
was temporarily started with existing weights, then restored and checked. No
weights were downloaded or neural/capability promotion performed. Public/authored
cases, missing independent review/larger baseline, unknown weight/device identity
and unmeasured physical resources prevent general quality/efficiency claims.
Cost-aware optional planning/exploration admission is the next verifiable target;
Praxis and Noesis remain Partial.

Verification: `cargo fmt --all -- --check`,
`cargo check --locked --workspace --all-targets`,
`cargo test --locked --workspace --all-targets` (**709 passed across 36 targets**,
none ignored) and `cargo clippy --locked --workspace --all-targets -- -D warnings`
pass. The focused frozen-report regression also passes. Existing protocol pairing,
malformed frames, socket integration, migrations, mock inference, denials,
cancellation, recovery and candidate rollback remain green with approved local
socket access. Protocol/generated bindings are unchanged; `flatc` is absent, so
fresh generation was not run. Real-provider validation is explicitly separate
from mocks; all outcomes and provider-setting differences are retained. The
previous automatic-review quota failure did not execute the pending comparison;
this date's approved retry is the recorded b20d736 run, not a silent restart.

### Report bounded hypothesis observations — 2026-10-20

**Implemented (event diagnostics and compiled scope); Partial (quality/utility evidence).**
`src/evaluation/hypothesis_diagnostics.rs` projects only fixed labels from at most
128 matching task events, with a sentinel and 16 KiB per-record ceiling. Known
source/version/non-authority/policy/shape gates distinguish accepted portfolios,
legacy advice, invalid portfolios, selected/exhausted hypotheses and unknown
metadata. Unknowns stay unclassified; oversized, malformed or excessive audit
fails reporting. No strategy/ID/hash/prompt/error text leaves this projection.

`bench`/`compare` detail rows include these counters; comparison resources sum only
executed rows. Headers bind runtime-source bytes; comparison also binds compiled
role prompts separately from operator-attested revision. Counts describe audit
observations, not unique dispatches, verification, utility or provider stopping.
Three reader tests cover known/scoped/private/additive counts, unknown variants and
bounds; existing scripted portfolio/comparison tests now verify actual projection
and per-arm sums. See [diagnostics](EXPLORATION.md#diagnostic-reporting). No budgets,
permissions, model calls or execution policy changes. Praxis and Noesis remain Partial.

Verification: formatting, locked workspace/all-target check, **708 tests across 36
targets** (none ignored), and Clippy with warnings denied pass. Existing socket,
migration, mock inference, malformed-frame, denial, cancellation, recovery and
rollback tests remain green under approved local socket access. Protocol/bindings
are unchanged; bundled pairing/integrity checks pass, while `flatc` remains absent
and fresh generation was not run. Approved host-level discovery found the existing
LM Studio server ON with Qwen3 8B loaded; earlier sandbox-only refusal observations
must not be interpreted as proof that the host server was unavailable. One live
portfolio smoke and a 24-task public comparison at preceding source 5041478
completed; their exact source/evidence scope is separate from this reporting change.
Independent held-out quality, calibrated utility and physical resource proof remain
incomplete. Praxis and Noesis remain Partial.

### Explore bounded alternative strategies — 2026-10-20

**Implemented (structured bounded hypotheses); Partial (semantic diversity/utility).**
`src/reasoning/exploration.rs` accepts two/three strictly bounded distinct approach
records. Canonical IDs select one unused approach per whole-goal cycle. JSON-framed
selected advice has priority within the unchanged strategy cap; checker feedback
and prose reflection remain available. Acceptance/selection audits fail closed.
Malformed structured responses are discarded; bounded legacy prose remains single
unverified advice. The explorer still reserves 128 outputs and no extra inference,
cycle, tool, deadline or permission allowance is added.

`RestoredState` and continuation reconstruct the portfolio from one original
validated cycle-zero explorer result. New advisory acceptance metadata is not
required for restoration, while ambiguous/misplaced explorer history is refused.
Saved next-solver strategy composition is idempotent, and custom escalation
admission/recovery retain matching actual prompt-byte coverage. Original prompts,
resources, contexts and independent verification retain authority. The changed
explorer prompt fingerprint intentionally refuses incompatible old checkpoints
and empirical scopes rather than silently migrating them.

Eight unit/engine tests and two actual local HTTP continuation tests cover strict
bounds/duplicates/unknown authority fields, canonical/once-only selection, worst
escaping/caps/idempotence, both revision paths, audit failure, invalid structured
output, original custom-policy allowance and no explorer replay. See
[exploration](EXPLORATION.md). Text normalization does not prove semantic diversity;
canonical order is not expected utility. Real-model effectiveness and novel neural
architectures remain unverified/incomplete. Praxis and Noesis remain **Partial**.

Verification: `cargo fmt --all -- --check`,
`cargo check --locked --workspace --all-targets`,
`cargo test --locked --workspace --all-targets` (**705 passed across 36 targets**,
none ignored), and `cargo clippy --locked --workspace --all-targets -- -D warnings`
pass. The initial seven focused tests, two HTTP continuation cases and first full
suite passed; review then tightened legacy fallback and added wrapped-JSON coverage,
and all final checks were rerun successfully. Existing socket, migration, mock
inference, malformed-frame, policy-denial, cancellation, recovery and rollback
checks remain green with approved local socket access. Protocol/schema bindings
are unchanged; bundled generator/runtime integrity checks pass, but `flatc` is
unavailable and fresh generation was not run. Discovery at 127.0.0.1:1234 refused
connections. No real-model portfolio effectiveness, calibrated ranking or quality/
performance improvement is claimed. Those measurements and broader independent
reasoning remain incomplete; Praxis and Noesis remain Partial.

### Configure dependency-chain priority — 2026-10-20

**Implemented (bounded built-in ordering); Partial (general calibrated scheduling).**
`Config.subtask_scheduling` optionally selects `critical_path`; omitted/null/stable
preserves legacy stable topological order and default serialization. Explicit
selection binds configuration snapshots/fingerprints. `src/scheduling.rs` validates
the four-node graph, computes unit-cost downstream heights, selects longest ready
chains first and ties by canonical ID. Engine and direct Session construction share
installation; trusted native Engine overrides remain supported.

Existing admission and intent/validated-order commits precede all execution.
Recovery retains the committed order after current configuration changes. No extra
inference, permission, budget or protocol field is introduced. Six unit tests cover
all 64 four-node edge subsets in every input permutation, chain priority, public
invalid plans, strict/default config/fingerprints, persisted execution, direct
Session construction and both intent/decision audit failures. One actual CLI/local
HTTP regression covers fresh execution and original-prefix continuation without
replaying planning or completed work. See [scheduling](SCHEDULING.md#configured-critical-path-ordering).
This sequential graph heuristic is not calibrated cost/utility or proof of better
latency, quality or physical resource allocation. Praxis and Noesis remain **Partial**.

Verification: formatting, `cargo check --locked --workspace --all-targets`,
`cargo test --locked --workspace --all-targets` (**695 passed across 35 targets**,
none ignored), and `cargo clippy --locked --workspace --all-targets -- -D warnings`
pass. Focused ordering tests and actual CLI/HTTP fresh/resumed execution also pass;
existing socket, migration, mock inference, malformed-frame, denial, cancellation,
recovery and rollback checks remain green under approved local socket access.
Protocol/schema bindings are unchanged. `flatc` is unavailable; fresh generation
was not run, while build-time bundled pairing/integrity checks pass. Discovery at
127.0.0.1:1234 refused connections, so no real-model performance/quality result is
claimed. Broader calibrated scheduling and physical resource/lifecycle verification
remain incomplete; Praxis and Noesis remain Partial. The next reasoning milestone is
structured exploration of multiple alternative strategies under original budgets.

### Stop nonadjacent whole-goal candidate recurrence — 2026-10-20

**Implemented (bounded exact-content stopping); Partial (general reasoning quality).**
`src/reasoning/convergence.rs` records the first whole-goal solver hash per reserved
cycle. A → B → A now stops before further escalation, retaining the latest answer
and all charges. Independent checker success takes precedence. Cycle-zero advice
and same-cycle recursive-ablation critique/reflection do not count as candidates.
A required versioned `candidate_progress` audit records prior matching cycles;
audit failure prevents further inference. History is bounded by 16 cycles/64 nodes.

`src/recovery/continuation.rs` reconstructs this history from validated original
nodes, including legacy records without progress events. Already recurrent
checkpoints are refused; revision-result reconciliation rolls back its prospective
boundary on refusal. Independently rejected resumed answers now remain `rejected`,
with `verification_attempted` and `stop_reason` in the report.

Two history unit tests, three engine tests and two integration tests cover bounded
invalid histories, nonadjacent structured/prose repeats, successful checker
precedence, recursive role aliases, audit failure, actual local HTTP continuation
and atomic reconciliation refusal. See [reasoning](REASONING.md#stop-nonadjacent-candidate-recurrence)
and [recovery](RECOVERY.md#candidate-recurrence-and-rejected-continuations).
This heuristic does not establish semantic progress, unsatisfiability or real-model
quality/performance. Praxis and Noesis remain **Partial**.

Verification: `cargo fmt --all -- --check`,
`cargo check --locked --workspace --all-targets`,
`cargo test --locked --workspace --all-targets` (**688 passed across 34 targets**,
none ignored), and `cargo clippy --locked --workspace --all-targets -- -D warnings`
pass. The first full run exposed an old custom-policy continuation assertion
expecting `unverified` after independent rejection; it now requires `rejected`
and an attempted verification, and the final full suite passes. Existing socket,
migration, mock inference, malformed-frame, policy-denial, cancellation and rollback
checks remain green with elevated local socket access. Protocol/schema bindings
are unchanged; `flatc` is unavailable, so fresh generation was not run. Discovery
at 127.0.0.1:1234 refused connections; real-backend quality/performance is untested.

### Negotiate declared capability versions during interpretation — 2026-10-20

**Implemented (bounded advisory SemVer selection); Partial (implementation/quality proof).**
`Interpretation.capability_versions` is an optional map tied to existing requested
IDs, capped at 16 entries and 64 bytes per requirement. Strict parsing rejects
hidden requests, ambiguous keys and invalid ranges while preserving legacy JSON.
The interface prompt requests versions only when specified by the original user.
Native Rust literals initialize the added map explicitly.

`greedy-cover/v2` in `src/capabilities.rs` matches direct IDs against pinned manifest versions and aliases
against pinned capability versions. Unknown legacy versions do not satisfy explicit
ranges. Joint coverage excludes incompatible credit, removes exclusively mismatched
initial routes, preserves valid mixed/unrelated routes and distinguishes incompatible
from missing, unavailable and unselected requirements. Audit bindings record the
requirement and compatibility result. Reference refinement requires matching bindings;
no model/skill activation, grant or original-goal criterion change occurs.

Tests cover alias vs provider versions, legacy unknowns, prereleases, order invariance,
mixed coverage, incompatible-vs-unavailable classification, parser bounds/duplicates,
actual workflow selection and in-flight version replacement. An unsatisfied range
cannot silently fall back to the incompatible tagged expert. See
[version requirements](CAPABILITIES.md#optional-declared-version-requirements).
Role-prompt fingerprints change, so existing recovery refuses differing old prompt
hashes rather than silently migrating checkpoints. Declared compatibility is not
API/weight attestation or measured extraction/usefulness. General execution and
independent effectiveness remain incomplete. Praxis and Noesis remain **Partial**.

Verification: formatting, locked workspace/all-target check, final full tests
(**681 passed across 33 targets**, none ignored), and Clippy with warnings denied
pass. The earlier full-suite request was not executed because automatic approval
review hit a usage limit; the current approved retry and final suite passed.
Temporary prior logs were absent after environment restart, so verification was
rerun from the current worktree. Existing protocol pairing/malformed frames,
migrations, mock inference, denials, cancellation, recovery and rollback remain
green under elevated local socket access. `flatc` is unavailable; schemas/bindings
were unchanged and fresh generation was not run. Discovery at 127.0.0.1:1234 refused
connections; no live interpretation accuracy, quality or performance gain is claimed.



### Schedule inference roles with priority and bounded bypass — 2026-10-17

**Implemented (optional local resource policy); Partial (general/physical scheduling).**
`Settings.scheduling` accepts an operator role-priority map and hard bypass ceiling.
`src/resource_scheduler/queue.rs` selects higher-priority waiting work, FIFO ties
and oldest protected requests. Once bypassed the configured number of times, an
older request cannot be displaced again; a protected large request can block smaller
newcomers until its allocation fits. Running requests are never preempted. Default
FIFO serialization/audits remain unchanged. Native Settings constructors explicitly
use None for legacy behavior; existing CLI resource configuration supports the policy.

Role priorities and reservation bypass counts are recorded before provider entry
and exposed in pool status. Existing task/resource/resident/quarantine bounds retain
authority. Original configured continuation validates policy, role-derived priority
and recorded bypass bounds, rejects altered/missing fields and restores the compiled
policy without loading code. Live pool identity includes policy settings.

Seven focused tests in `src/resource_scheduler/priority_tests.rs` cover actual role
contention, priority/FIFO ties, bounded bypass, protected large allocations,
waiting cancellation, operator-only configuration, legacy bytes, audit denials and
live identity drift. `tests/resource_resume.rs` adds actual HTTP restoration and
six queue-metadata corruption cases while retaining existing tests and launch
isolation. See [resource priorities](RESOURCE_SCHEDULING.md#optional-role-priority-with-bounded-bypass).
No global fairness/latency, work-conserving optimality, physical memory control or
measured utility is claimed. Praxis and Noesis remain **Partial**.

Verification: formatting, locked workspace/all-target check, final full tests
(**675 passed across 33 targets**, none ignored), and Clippy with warnings denied
pass. The seven focused priority cases and actual HTTP policy-restoration fixture
pass. Native Settings fixtures were updated with explicit None after the compiler
identified the added field; legacy serialized settings remain unchanged. Local
TCP/Unix fixtures required elevated access. Existing protocol pairing/malformed
frames, migrations, mock inference, denials, cancellation and rollback remain green.
`flatc` is unavailable; schemas/bindings were unchanged and fresh generation was
not run. Discovery at 127.0.0.1:1234 refused connections; no live-model throughput,
quality or physical GPU performance gain is claimed.



### Preserve first-solver resources during interpretation — 2026-10-17

**Implemented (bounded optional interpretation); Partial (measured utility).**
`src/reasoning/interpretation.rs` admits interface inference only when two calls,
configured interface output plus 384 solver tokens and both prompts' cumulative
bytes fit original ceilings. Cheap refusals avoid reference snapshot copying.
A one-third remaining-wall-time phase ceiling preserves the original task deadline;
only typed inference timeout may fall back. Calls/output/prompt charges remain and
interrupted usage/queue metrics become unknown. Provider/policy/audit failures and
cancellation never become permissive fallback.

Parsed advisory text enters context only when the actual encoded first-solver
prompt still fits. Admission, phase, timeout and context audits precede their
respective effects. Existing schedule overflow records remain compatible.
`src/engine/interpretation_tests.rs` checks exact call/token/prompt edges, context
refusal, honest timeout costs, textual timeout rejection, all audit stages and
cancellation without further inference. See
[interpretation budgets](INTERPRETATION_BUDGETS.md). No new permission, budget refund,
provider-stop proof or calibrated usefulness is introduced. General executive
scheduling and independent real-model effectiveness remain incomplete. Praxis and
Noesis remain **Partial**.

Verification: formatting, locked workspace/all-target check, full final tests
(**667 passed across 33 targets**, none ignored), and Clippy with warnings denied
pass. The first full run exposed the old test expecting a 384-token interpreter
to consume the whole 384-token task ceiling; that test was retained and expanded
to cover 128/384/768-token admission plus solver fallback, then the full suite passed.
Local TCP/Unix fixtures ran with elevated access. Existing protocol pairing/malformed
frames, migrations, mock inference, denials, cancellation, recovery and rollback
remain green. `flatc` is unavailable; unchanged bundled bindings were validated
without fresh generation. The default local endpoint 127.0.0.1:1234 refused
discovery, so no live-model quality or efficiency gain is claimed.



### Retrieve selected capability references from the original read view — 2026-10-17

**Implemented (bounded Full/Experts reference refinement); Partial (general retrieval).**
`Store::task_context_with_references` and `corpus::snapshot_from` create a detached
read-only snapshot in the same transaction as pinned task metadata, with the
existing 64 MB ceiling. Evaluation tasks reuse their frozen corpus. No live Store
lock/WAL transaction spans inference. Oversized snapshots refuse optional retrieval;
backup/integrity failures remain fatal. Copy/hash CPU/memory costs are explicit.

`src/engine/reference_retrieval.rs` performs one charged/audited batch over at most
four selected providers, one scoped FTS result each, respecting approval/version
filters and body hashes. Original-query misses can be resolved through capability
terms. Added snippets remain untrusted, IDs are deduplicated, and actual extended
prompt bytes/main-solver/verifier reserves govern admission. Audit failure stops
before solver input; searches performed remain charged. Admitted documents extend
workflow evidence identities with canonical content/provenance so old cohort studies
do not silently cover new references. No capabilities or models are installed.

Tests in `src/engine/reference_retrieval_tests.rs` and the retrieval helper cover
Full/Experts execution, aliases, live disable/insertion, quota and verifier reserves,
corrupt content, intent/outcome audit failure and canonical evidence binding.
Existing corpus/registry/routing/ablation tests remain. See
[pinned capability retrieval](CAPABILITY_RETRIEVAL.md). Large-corpus snapshot
efficiency, broader retrieval/reranking, pre-interpretation snapshot recovery and
independent usefulness measurements remain incomplete. Praxis and Noesis remain **Partial**.

Verification: formatting, locked workspace/all-target check, full tests (**662
passed across 33 targets**, none ignored) and Clippy with warnings denied pass.
The five focused retrieval cases pass. A broad earlier text filter also selected
an unrelated SQL Unix fixture that the restricted sandbox denied; final full socket
fixtures ran with elevated access and passed. Existing protocol pairing/malformed
frames, migrations, mocks, policy denials, cancellation, recovery and rollback
remain green. `flatc` is unavailable; unchanged bundled bindings were validated
without fresh generation. Discovery at the default local endpoint 127.0.0.1:1234
refused connections; no real-model relevance/quality or performance gain is claimed.



### Resolve capability requirements jointly over pinned providers — 2026-10-17

**Implemented (bounded deterministic declaration coverage); Partial (general capability utility).**
`src/capabilities.rs` replaces independent first-provider additions with joint
`greedy-cover/v1` selection over enabled pinned skills/manifests/models. Existing
routes are preserved/reused; new candidates maximize uncovered requirements, then
prefer direct identity and stable lexical ties. A shared provider can cover many
requirements within the unchanged four-route ceiling. Missing bound workflow
models are excluded from additions so an available alias provider can be selected.
The bounded metadata algorithm adds no inference, network probe or permission.

`capability_resolution` distinguishes absent declarations, unavailable model
bindings and available-but-unselected requirements. An audit failure prevents route
refinement/expert admission. Existing gap semantics and refined version bindings
remain. Interpretation uses canonical registry IDs and falls back on invalid IDs.
Tests in `src/capabilities/tests.rs` and `src/engine/joint_capability_tests.rs`
cover overlap/order/ties/reuse, capacity and exclusions, malformed metadata,
six-capability actual workflow selection, pinned disable, unavailable-provider
fallback and audit denial. Existing capability tests are preserved. See
[joint capability resolution](CAPABILITIES.md).
This is not globally optimal set cover, calibrated usefulness, provider health or
weight attestation. Additional capability-driven retrieval, general scheduling, interpreted semver
negotiation and independent effectiveness studies remain incomplete. Praxis and Noesis remain **Partial**.

Verification: formatting, locked workspace/all-target check, full tests (**657
passed across 33 targets**, none ignored), and Clippy with warnings denied pass.
Existing capability tests remain unchanged and pass with the new joint-resolution
cases. TCP/Unix fixtures required elevated access; protocol pairing/malformed frames,
migrations, mock inference, policy denials, cancellation and rollback remain green.
`flatc` is unavailable; schemas/bindings were unchanged and fresh generation was
not run. No real-backend usefulness, quality, memory or latency gain is claimed.



### Preserve recovery ownership diagnostics and isolate fork-sensitive fixtures — 2026-10-17

**Implemented (supported local recovery ownership and regression evidence).**
All seven recovery/preview/continuation entry points retain the original error
chain with operation-specific lease context. Native callers can distinguish actual
WouldBlock from unsafe-file validation and OS open errors; no failure is converted
to ownership evidence or allowed to reach recovery writes. Kernel lease acquisition,
close-on-exec flags, scope, budgets and no-replay behavior remain unchanged.

`src/recovery/lease_tests.rs` checks contention, final symlink rejection and invalid
file permissions across all seven entry points, with unchanged tasks/audits/target
bytes and preserved error types. `tests/lease_inheritance.rs` deterministically
proves that a forked child's inherited close-on-exec descriptor blocks recovery
after the parent drops its copy, and only child exit/reap permits recovery.
It executes in a separate integration image and uses only async-signal-safe child
syscalls. `tests/resource_resume.rs` gates CLI launch against in-process immediate
acquisition assertions, while keeping the six in-process cases parallel.

Two pre-fix parallel stress series failed in their second iteration; diagnostic
capture established EWOULDBLOCK but the holder had disappeared by descriptor scan.
Controlled inheritance establishes the mechanism, without claiming the historical
holder PID was identified. No production retry, forced unlock, lease deletion or
resource-budget relaxation was introduced. See
[recovery ownership](RECOVERY.md#lease-acquisition-diagnostics-and-fork-inheritance).
General checkpoint recovery, provider-stop proof, physical scheduling and independent
effectiveness remain incomplete. Praxis and Noesis remain **Partial**.

Verification: all **100 consecutive** parallel resource-resume target runs passed
(7 tests each, none ignored), and the final full workspace run passed **650 tests
across 33 targets**, none ignored. Formatting, locked workspace/all-target check
and Clippy with warnings denied passed. The first inheritance run needed elevated
socket-pair access; the elevated regression and full suite passed. Clippy initially
required `expect_err` in the new helper; corrected without reducing coverage.
Existing protocol pairing/malformed frames, migrations, mock inference, denials,
cancellation and rollback remain green. `flatc` is unavailable and unchanged bundled
bindings were validated without fresh generation. This run establishes no physical
GPU enforcement, provider-stop proof or live-model quality/performance advantage.



### Independently verify finite-domain reasoning witnesses — 2026-10-17

**Implemented (bounded integer constraint satisfaction); Partial (general verification).**
`src/verification/finite.rs` adds explicit `csp:` goals with finite integer domains,
all-different and exact linear eq/ne/le/ge constraints. Strict bounded JSON rejects
ambiguous keys and unsupported fields. A candidate must assign every declared
variable within its domain and satisfy every constraint; no generated code or
exponential search runs. Bounded coefficients and i128 sums avoid i64 overflow.
No unsatisfiability, optimality or real-world completeness proof is claimed.

`constraints.verify` is task/actor scoped and individually charged. Existing Noesis
independent rejection/revision, no-progress stopping, checked-output preservation,
published-memory rechecking and durable inference accounting support the criterion.
Checker manifests bind `finite_domain/v1`; workflow/retry policies require the
usual matching evidence. Comparison JSONL supports `finite_domain_v1` without an
expected witness, allowing independently checked alternate solutions.

Sources: verification, security, registry, reasoning constraint tests, benchmark
scoring, routing/escalation scope and recovery accounting. Tests cover brute-force
small-domain comparisons, wide arithmetic, bounds/order invariance, malformed
criteria/answers, alternate witnesses, contradiction/forged success, revision,
stagnation, tool/audit denial, recorded charges and exact-memory reuse. See
[finite-domain verification](VERIFICATION.md#finite-domain-assignments).
General executable verifiers, broader scheduling and independent effectiveness
measurements remain incomplete. Praxis and Noesis remain **Partial**.

Verification: formatting, locked workspace/all-target check, full rerun (**648
passed across 32 targets**, none ignored), and Clippy with warnings denied pass.
The first full run failed one existing resource-resume test on exclusive runtime
lease contention; the exact case passed in isolation and the full unchanged suite
passed on rerun. Its transient cause was not established and lease enforcement was
not weakened. Socket fixtures required elevated access. Protocol pairing/malformed
frames, migrations, mocks, denials, cancellation and rollback remain covered.
`flatc` is unavailable; unchanged bundled bindings were validated without fresh
generation. The default local endpoint at 127.0.0.1:1234 refused discovery both
inside and outside the sandbox; no real-backend inference or quality gain is claimed.



### Deploy reviewed workflow policy in direct CLI and Unix service — 2026-10-17

**Implemented (explicit per-host deployment); Partial (general policy lifecycle).**
`src/main.rs` accepts paired `--workflow-study`/`--workflow-thresholds` options
for direct `ask` and `serve`. Bounded no-follow strict parsing happens before
configuration/state/backend initialization. Each host retains one immutable native
policy, so file replacement cannot change running service decisions. Socket clients
cannot override the host policy. Omitted options preserve tag routing, and no
configuration, executable installation or model grant changes.

`tests/workflow_router.rs` covers actual direct CLI accept/decline over HTTP, actual
Unix service inference after policy-file replacement, recorded policy identity,
missing/invalid options before home creation and socket override denial. See
[deployment instructions](EMPIRICAL_WORKFLOW_ROUTING.md#direct-cli-and-local-service-deployment).
HTTP-server policy options, pre-routing checkpoint continuation, independent held-out
studies and calibrated utility remain incomplete. Praxis and Noesis remain **Partial**.

Verification: `cargo fmt --all -- --check`, locked workspace/all-target check,
full tests (**639 passed across 32 targets**, none ignored) and Clippy with warnings
denied all passed. Socket fixtures needed elevated local network access. Existing
protocol pairing/malformed-frame, migration, mock, policy denial, cancellation
and rollback cases remain green. `flatc` is unavailable; schemas/bindings were
unchanged and fresh generation was not run. No live-model effectiveness or physical
GPU performance result is claimed.


### Rank optional workflows using reviewed utility evidence — 2026-10-17

**Implemented (optional native policy); Partial (independent empirical deployment).**
`src/routing/{workflow,empirical}.rs` supplies pinned candidate fingerprints,
strict bounded paired studies, explicit operator thresholds and deterministic
net-benefit/cost ranking. Failures/regressions count, configuration/source/knowledge
and model drift decline work, and main-solver resources remain reserved.
`src/engine.rs` applies ranking after capability refinement and audits before the
callback and before expert admission; invalid orders/audit failures fail closed.
The existing kernel retains authority. Default routers preserve existing order.
`workflow-study-evaluate` inspects files without state creation or installation;
trusted hosts install immutable policies using `with_expert_router`.

Tests in `src/routing/empirical/tests.rs` and `tests/workflow_router.rs` cover
threshold edges, complete costs, deterministic identities, scope drift, resource
reserves, actual engine admission/decline, capability refinement, rejected audit
writes, invalid output and CLI inspection. See
[empirical workflow routing](EMPIRICAL_WORKFLOW_ROUTING.md).
No real paired study, calibrated probability or intelligence/performance gain is
claimed. General routing utility, automatic safe installation and broader
independent evaluations remain incomplete. Praxis and Noesis remain **Partial**.

Verification passed: formatting, locked workspace/all-target check and tests
(**637 tests across 32 targets**), and Clippy with warnings denied. Local TCP/Unix
fixtures ran with elevated socket access. Existing migration, mock inference,
malformed protocol, policy denial, cancellation and rollback tests remain green.
`flatc` was unavailable; unchanged bundled schema/runtime pairing checks passed,
but fresh binding generation was not run. No real-backend quality benchmark ran.


### Plan reviewed resident-model reconciliation — 2026-10-17

**Implemented (bounded operator planning/application); Partial (autonomous/physical lifecycle).**
`src/residency/planning.rs` plans a desired installed model/context set, reuses exact
loaded matches, loads only missing models and releases only explicitly selected
instance IDs. Canonical ordering and projected inventory hashes make decisions
reproducible. Invalid targets, incompatible unreleased contexts, expired/tampered
plans and stale inventories fail before mutation. Requests/actions are bounded to
eight; a 300-second review lifetime and 120-second mutation phase bound execution.

`residency-plan REQUEST --api-base ...` reads native inventory without initializing
state. `residency-apply PLAN --api-base ... --human-approve` uses an existing store,
rechecks explicit endpoint/inventory and persists an atomic one-attempt receipt.
Each step rechecks operator policy and expected inventory, audits its child operation,
and requires only the expected projected transition. Drift/uncertainty stops later
operations without retry or claimed rollback. Parent reports preserve confirmed
steps and explicit non-attestation flags. Existing credential/response/endpoint
limits remain; no new provider API or model actor grant is added.

All residency mutations now acquire configured-resource ownership before runtime
ownership, blocking changes under an idle live pool as well as active inference.
Retention protects plan receipts and linked operation tasks against replay-gate
removal. Receipt inspection is bounded to 1,024 records/32 KiB each under a five-second
SQL deadline. Retirement/compaction remains unimplemented and this quota is explicit.

Sources include residency/planning, existing mutation refactoring, CLI and retention.
Unit and actual HTTP/CLI fixtures cover reuse, exact unload/load, independent next-step
checks, expiry/content changes, corrupt/replayed receipts, no-state preview, approval,
audit rollback, unknown outcomes, idle ownership and retention. Native provider/weight
ownership, real load/inference cost, automatic per-task residency and physical GPU
limits remain unproven/incomplete. Praxis and Noesis remain Partial. Verification
passed: `cargo fmt --all -- --check`,
`cargo check --locked --workspace --all-targets`,
`cargo test --locked --workspace --all-targets` (**629 tests across 31 targets**),
and `cargo clippy --locked --workspace --all-targets -- -D warnings`. The first
five focused integration cases passed before adding two more CLI/drift cases and
expiry/receipt regressions; the final full suite includes all of them. Local
TCP/Unix fixtures required elevated socket access. Existing protocol pairing,
malformed frames, migrations, mock inference, denial, cancellation, recovery and
candidate rollback gates remain green. `flatc` is unavailable; schemas/bindings
were unchanged and fresh generation was not run. No real native load/GPU/quality
performance gain is claimed.


### Restore original configured resource admission during continuation — 2026-10-16

**Implemented (supported ready checkpoints and compiled configured pools); Partial (general recovery).**
Continuation now restores original `resource_admission` settings, working allocation,
resident catalog and target checks instead of refusing every configured task. A
bounded strict validator requires complete per-call intent/admission/dispatch/
completion chains, matching roles, identities, capacities, resident binding and
coverage. After reasoning context, targets must also match the pinned default/role
configuration. Earlier completed advisory targets must match declared coverage;
their untrusted results are not replayed. Unresolved workspace dispatches block
restoration. Native pools absent from execution settings remain unavailable.

Read-only preview validates history and probes resource ownership outside Store
locks. Approved resume performs a read-only preflight, restores/reuses a matching
compiled pool outside Store locks, then revalidates configuration and checkpoint
in the write admission transaction. Both preparation phases share one five-second
admission deadline. Original task deadlines, calls, output/prompt/tool/cycle charges
and model/skill snapshots remain in force. No fresh task budget or executable is
loaded from metadata. Resource admission and its original history are included
in continuation reports and start audits; the restored pool is attached to Session
before any missing graph/solver work.

Sources: `src/recovery/continuation_resources.rs`, continuation orchestration,
`src/resource_scheduler/{configured,resident}.rs` and shared binding helpers.
`tests/resource_resume.rs` exercises actual HTTP, actual direct/managed CLI resume,
current-config drift, ready cancellation, admission rollback, initial solver,
partial advisory graph, legacy empty catalogs, ownership/approval denial and 13
corruption/unresolved-history mutations. The seven focused tests pass. The expanded
fixture initially missed a `mut` binding; corrected without production changes.

Only fully recorded ready checkpoints are supported. Old empty-catalog records may
omit all resident metadata fields; partial metadata is rejected. Nonempty catalogs
require durable target checks. Uncertain in-flight calls cannot be refunded or
approved by a resource-release acknowledgement alone. General custom executable
pool recovery, provider stop/weight attestation, physical limits, dynamic lifecycle
and independent model-efficiency evidence remain open. Praxis and Noesis remain
Partial. Verification passed: `cargo fmt --all -- --check`,
`cargo check --locked --workspace --all-targets`,
`cargo test --locked --workspace --all-targets` (**617 tests across 30 targets**),
and `cargo clippy --locked --workspace --all-targets -- -D warnings`. Local
TCP/Unix fixtures required elevated socket access. Existing protocol pairing,
malformed frames, migrations, mock inference, denials, cancellation and candidate
rollback regressions remain green. `flatc` is unavailable; schema/binding files
were unchanged and fresh generation was not run. These fixture runs do not
establish real-model quality, GPU efficiency or provider-stop guarantees.


### Bind resident declarations to selected inference targets — 2026-10-16

**Implemented (trusted adapter/configuration coverage); Partial (provider/weight attestation).**
Nonempty resident catalogs now require the selected adapter to identify its actual
configured endpoint/model (including role overrides), or explicitly identify a
compiled deterministic backend. Unknown, malformed and unlisted targets fail before
pool queueing, provider contact or managed worker launch. Empty catalogs retain
legacy behavior without invoking new metadata callbacks.

`InferenceBackend::inference_target` and `ChatBackend::inference_target` default to
unknown. Local and same-image managed adapters derive metadata from their immutable
configuration; native conversations use the actual native model rather than role
profiles. Pinned Fabric routes and scheduled wrappers forward the selected module's
metadata. Scheduled dispatch pins a dynamic broker before checking coverage, so a
registry replacement during observation/waiting cannot substitute another backend.
Resident consumers now share the bounded canonical `backend::ModelTarget` type.

Target intent precedes the trusted metadata callback. Coverage/denial audit must
commit before resource reservation or execution. Accepted records bind the canonical
target, resident identities and catalog digest with no weights/permission attestation;
rejected records exclude raw invalid target/error data. Metadata callbacks run
outside Store/pool/registry locks. Task charges already committed by Session remain
charged on denial; there is no retry, alternate route, budget refund or extra grant.

Tests cover reentrant callbacks, unknown/unlisted/invalid targets, audit failures,
unchanged empty-catalog behavior, role selection/canonical endpoints, route mutation
without target substitution, and actual CLI refusal before HTTP/worker launch.
Existing native/collective HTTP and bound-expert coverage exercise listed targets.
The existing resident-test doubles now explicitly declare their synthetic target.

This checks declared configured-target coverage, not provider-returned model labels,
actual loaded weights, catalog memory completeness or real backbone sharing. Native
operators can misdeclare metadata; raw Unix/custom adapters remain unknown unless
the host implements the contract. Dynamic catalog/lifecycle integration, measured
residency, physical limits and independent real-model studies remain open. Praxis
and Noesis remain Partial. Verification passed: `cargo fmt --all -- --check`,
`cargo check --locked --workspace --all-targets`,
`cargo test --locked --workspace --all-targets` (**610 tests across 29 targets**),
and `cargo clippy --locked --workspace --all-targets -- -D warnings`. Full tests
required elevated local TCP/Unix fixture access. An initial new CLI fixture wrongly
expected exit success for a failed task; corrected to assert the existing nonzero
exit and retained charges. New native error assertions were also corrected for the
existing non-Debug TurnResult type without changing production types. Final protocol
compatibility/malformed frames, migrations, mock inference, denial, cancellation,
recovery and candidate rollback regressions passed. `flatc` is unavailable;
schemas/bindings were unchanged and fresh generation was not run. No real-model
quality, physical memory or GPU-efficiency result is claimed.


### Resident backbone memory admission — 2026-10-16

**Implemented (operator-declared, pool-lifetime memory accounting); Partial (measured/dynamic residency).**
Optional `resource_admission.residents` declares immutable backbone IDs/versions,
weight digests, host/device footprints and consumer endpoints/model names. The pool
reserves each unique declared backbone once before request admission; multiple
consumers do not multiply its cost. Working requests must fit the capacity remaining
after resident charges. Completion, cancellation, quarantine resolution and shutdown
never refund resident memory. Snapshots separate total, resident and working charges.

Bounded validation rejects duplicate/conflicting identities, consumer aliases,
malformed versions/digests, oversized catalogs and impossible resident-plus-working
allocations. Canonical catalog/consumer ordering makes pool identity insensitive to
input order; live catalog changes are rejected. Existing empty/omitted catalogs keep
legacy configuration bytes. Each resource intent records the canonical catalog hash
and resident total with `residency_attested:false`; configured execution snapshots
retain the declared catalog. No model load, grant, endpoint contact or weight read
is performed by declaring a catalog.

Implementation: `src/resource_scheduler/{resident,resident_tests}.rs`, pool/state
initialization, configured pooling and admission metadata. Coverage includes shared
consumer accounting, actual memory-constrained FIFO dispatch, cancellation/release,
live-catalog pinning, invalid metadata, CLI validation/execution, primary/bound expert
calls and mixed HTTP native/collective contention. The HTTP fixture now has two
compute slots; the resident memory charge is what prevents simultaneous dispatch.

This enforces declared arithmetic, not measured provider RSS/VRAM or actual weight
sharing. Consumer declarations do not attest that every runtime backend/model is
covered. Automatic load/unload, measured catalog completeness, provider ownership,
physical isolation, task-pool restoration and independent real-model efficiency
studies remain open. Praxis and Noesis remain Partial. Verification passed: `cargo fmt --all -- --check`,
`cargo check --locked --workspace --all-targets`,
`cargo test --locked --workspace --all-targets` (**603 tests across 29 targets**),
and `cargo clippy --locked --workspace --all-targets -- -D warnings`. Focused
resident tests also passed all four cases. Full tests required local TCP/Unix
fixture access outside the restricted sandbox. Existing protocol pairing, malformed
frames, migrations, denials, cancellation, recovery and candidate rollback gates
remain green. `flatc` is unavailable; schemas/bindings were unchanged and fresh
generation was not run. No live-model quality or GPU efficiency gain is established.


### Configure and operate Praxis shared admission — 2026-10-16

**Implemented (configured workspace and trusted-host scope); Partial (physical/global GPU scheduling).**
Optional `Config.resource_admission` validates fixed working allocations and bounded
pool settings. `configure-resources FILE` / `--disable` updates operator config
without database bootstrap. Engine clones share one retained pool; Session applies
it to every role and bound-expert call, including managed inference. Native agent
turns use the same executor, and HTTP Server construction shares the Engine pool
across both request types. Original task budgets/charges/deadlines remain in force.

Configured pools hold a private exclusive workspace resource lease. Another
configured host cannot start fresh counters while the owner is live. Bounded strict
lifecycle validation rejects unresolved prior dispatches at startup. Human-only
`resource-status` reads an existing database; `resource-release ID --human-approve`
takes resource/runtime leases, validates exact identity and records an operator
stop acknowledgement before removing the restart gate. No provider stop is inferred.
Retention preserves unresolved resource audits and excludes live configured owners
when applying deletion. Original configured-task continuation still requires explicit
restoration and is denied, even before a first resource intent exists.

Implementation: `src/resource_scheduler/{configured,admission,adapter}.rs`, Config,
Engine, Session, AgentRuntime, CLI, HTTP Server, retention and continuation guards.
Tests cover real CLI configuration/reconciliation, managed process ordering/reaping,
primary/bound calls, shared native/collective requests over actual loopback HTTP,
workspace ownership, audit tampering and retention. The first new HTTP fixture
compile exposed a missing `IntoFuture` import; fixed in the test. Historical config
bytes retain the omitted optional field. See `docs/RESOURCE_SCHEDULING.md`.

General cross-workspace/device arbitration, resident/backbone accounting, physical
VRAM/RSS enforcement, task-pool restoration and independent reasoning/efficiency
studies remain open. Praxis and Noesis remain Partial. Verification passed: `cargo fmt --all -- --check`,
`cargo check --locked --workspace --all-targets`,
`cargo test --locked --workspace --all-targets` (**598 tests across 29 targets**),
and `cargo clippy --locked --workspace --all-targets -- -D warnings`. Socket
fixtures required elevated local TCP/Unix access. Both ordinary mock and managed
inference, protocol compatibility/malformed frames, migrations, denials, cancellation
and candidate rollback regressions are included. `flatc` remains unavailable;
schemas/bindings were unchanged and fresh generation was not run. No real-model
quality/latency improvement, GPU enforcement or general reasoning superiority is
established by these fixture runs.


### Shared Praxis inference resource admission — 2026-10-16

**Implemented (trusted native, process-local scope); Partial (general GPU scheduler).**
`src/resource_scheduler.rs` and `src/resource_scheduler/adapter.rs` add a shared
FIFO pool across independently registered inference backends/brokers. Fixed
operator allocations reserve compute slots, host bytes and device bytes together;
queue and execution deadlines, bounded inventory and scoped cancellation prevent
unbounded pending work. Backend pins retain original allocations and transport
identity. Per-task kernel budgets and charges remain enforced independently.

Intent/admission/dispatch audits precede provider work. Success requires a durable
completion before freeing capacity; failed/timed-out/dropped dispatches quarantine
the allocation. Only an explicit audited operator stop acknowledgement can release
it. No prompt/answer/credential/error body is included in pool events. Native-only
`resources.configure` and `resources.resolve` reject model actors. Default recovery
rejects original pool usage instead of silently continuing without its limits.

Tests in `src/resource_scheduler/tests.rs` and
`src/recovery/continuation_policy_tests.rs` cover three-dimensional contention,
FIFO fairness, cancellation races, queue overflow, deadlines/shutdown, audit
failures, preserved transport pins, independent Engine brokers, original charges,
and pool-bound recovery denial. Initial compilation identified a private role
helper and a MutexGuard dereference; both were corrected using the existing role
mapping without duplicating authority. See `docs/RESOURCE_SCHEDULING.md`.

Settings and allocations are host declarations, not physical GPU/RSS enforcement.
Default CLI/HTTP configuration, resident/backbone accounting, provider ownership,
durable/cross-process allocation and pool restoration remain open. Praxis and Noesis
remain Partial; no model training, quality gain or live GPU benchmark is claimed.
Verification passed: `cargo fmt --all -- --check`,
`cargo check --locked --workspace --all-targets`,
`cargo test --locked --workspace --all-targets` (**589 tests across 27 targets**),
and `cargo clippy --locked --workspace --all-targets -- -D warnings`. Full tests
required elevated local TCP/Unix fixture access. Existing protocol pairing,
migrations, malformed-frame, denial, cancellation and rollback regressions remain
green. `flatc` is unavailable; schemas/bindings are unchanged and fresh generation
was not run. The focused first pass also passed all 11 then-present pool tests;
final tests include subsequent cancellation/state/recovery regressions.


### Restore pinned executive policies during continuation — 2026-10-16

**Implemented (supported checkpoint and trusted-host scope).**
`recovery::continuation::{preview_with_escalation_policy,resume_with_escalation_policy}`
accept an explicitly restored native policy. Every saved descriptor must match;
strict parsing rejects ambiguous policy snapshots. A supplied handle cannot claim
legacy compatibility merely by using the built-in descriptor. For a revised
solver, restoration additionally requires the original durable intent/allow pair
bound to candidate, mode, cycle, checker, original configuration, compiled prompts,
and current source fingerprint, with exact prompt-chain costs and sufficient
recorded remaining resources. Missing/denied/altered allowances fail before
backend construction. An existing allowance is validated, not invoked again.

The restored handle is carried into the Session, so subsequent unresolved answers
use the original policy under original budgets and independent checking. New
CLI `--retry-study` and `--retry-thresholds` options on `resume-preview` and
`resume-task` reconstruct only the compiled empirical policy from bounded
operator-selected data; there is no executable loader, implicit policy swap or
promotion. Resume approval is checked before file/configuration access. The CLI
opens an existing current-schema database without creation, migration or bootstrap.
Default/legacy recovery remains available through the existing built-in path.

Sources: `src/recovery/continuation.rs`, `src/recovery/continuation_policy.rs`,
`src/escalation.rs`, `src/escalation/empirical.rs`, `src/main.rs`, `src/store.rs`.
Regressions in `src/recovery/continuation_policy_tests.rs` and
`tests/policy_resume.rs` cover native and actual CLI/HTTP restoration, immutable
study identity, reentrant callbacks, missing approvals, live leases, audit rollback,
ready cancellation, original call/output charges, no replay, and legacy/schema/
symlink/source-drift denials. The CLI fixture initially attempted a private Store
method and was corrected to use its own SQLite connection; a lint correction
made its test-lock scope explicit without weakening production checks.

Praxis and Noesis remain Partial. General custom reconciliation, executable policy
attestation/provisioning, automatic policy catalogs, global GPU scheduling and
independent utility studies remain open. There is no new model grant or claimed
quality improvement. Verification passed: `cargo fmt --all -- --check`,
`cargo check --locked --workspace --all-targets`,
`cargo test --locked --workspace --all-targets` (**574 tests across 27 targets**),
and `cargo clippy --locked --workspace --all-targets -- -D warnings`. The full
test run required local socket access outside the restricted sandbox. Tests use
scripted/loopback backends; no fresh real-model quality or speed result is claimed.
Schemas were unchanged; `flatc` remains unavailable, so fresh binding generation
was not run.

### Empirical retry evaluation and executive cost gate — 2026-10-16

**Implemented (bounded host API and operator inspection); Experimental (utility
policy).** `src/escalation/empirical.rs` aggregates reviewed single-retry outcomes,
including failures, and uses exact success-rate/cost-per-success thresholds.
Task requests bind mode, cycle, compiled criterion, effective configuration,
role prompts and runtime-source fingerprint. Matching evidence can veto or admit
one solver/checker retry under the existing deterministic kernel limits; unknown
scope, unverified prose, higher cost or insufficient time decline further work.
No model/task permissions, model loads, resource ceilings or recovery approvals
are widened. `retry-study-evaluate` inspects bounded operator-selected files
before any state initialization; only the operator receives `evaluation.retry`.

Study/threshold content fixes the immutable policy identity. Build-time source
hashing includes Rust, schemas/bindings and locked build inputs. Hashes establish
local byte consistency, not executable/weight attestation. Review and inclusion
of failures remain operator-attested. Public workflow reports stay frozen and
are not relabeled as held-out studies. No real utility gain is established.
Custom policy recovery still refuses unavailable policies rather than replacing
them. Praxis remains Partial: general GPU scheduling, independently measured
routing/utility and safe executable provisioning remain open. See
`docs/EMPIRICAL_ESCALATION.md` for all six component statuses and exact bounds.

Regressions: `src/escalation/empirical/tests.rs`, `tests/retry_study.rs` and
`tests/runtime_fingerprint.rs` cover exact threshold edges, all failure costs,
scope and source drift, budget denial, ambiguous/unreviewed data, immutable
identity, actual Engine admission with independent rechecking, CLI no-state
inspection and symlink/actor denials. Formatting and workspace all-target check
passed. All 562 tests across 26 targets passed with local TCP/Unix fixture access;
the restricted-sandbox attempt first failed 99 socket tests with EPERM (397 passed).
The reviewed FlatBuffers bundle/pin checks, migrations, malformed frames, policy
denials, cancellation and rollback regressions are included. Native flatc is
unavailable, so exact regeneration was not repeated; protocol files are unchanged.
Warnings-denied workspace Clippy and final whitespace review passed. No fresh
live-model study, neural training, GPU attribution or quality gain is claimed.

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

Current evidence review (2026-10-16): **pre-release; V1 incomplete**. The current
workspace passes 551 tests (490 library including the server, 61 integration),
formatting, all-target checking and Clippy. See `RELEASE_AUDIT.md` for the 18 goal
acceptance criteria and scoped evidence. Later narrative entries below are a
historical implementation ledger; their old counts, unavailable endpoints and
pending features are not current summary claims. The seven canonical subsystems
remain preserved. Optional Wasm execution is experimental infrastructure, not a
new mandatory V1 technology or a reason to delay existing skill functionality.

Current release gaps include general module provisioning/routing and scheduling,
ownership-aware live model residency, broader recovery, reviewed unseen technical
and security studies, and final release validation. Existing reference,
workflow and compiled-tool experts already register and execute; they do not
require the Wasm experiment. Qwen graph/Rust studies are public diagnostics, not
independent held-out evidence. Optional offline LoRA remains experimental under
the engineering instructions; canonical French roadmap targets are preserved.

Implemented on Linux: managed inference, arithmetic and SQL workers launch from
the running service image through `/proc/self/exe`, retaining version consistency
after an upgrade replaces its original executable pathname. See
`src/fabric/unix/process.rs`, `src/fabric/tools/unix/process.rs` and the real-service
replacement regression in `tests/worker_executable.rs`. Other Unix systems retain
pathname-based launching; executable attestation and hostile-host isolation remain
not implemented.

Direct and task-pinned inference broker dispatch both preserve caller task UUIDs.
Concurrent distinct-task and malformed-task regressions cover this boundary in
`src/fabric/tests.rs`; general independent actor provisioning remains incomplete.

`src/fabric/unix.rs` adds host-connected inference transport authenticated against
approved OS peer UID/PID, validated correlated COGM frames and cancellation-safe
connection disposal. A separate test process verifies real process communication.
General actor routing remains incomplete; this adapter is not an executable
sandbox or attestation.

`src/fabric/unix/worker.rs` now implements worker-side authorization with immutable
host/task grants, cumulative resource ceilings and disconnect/shutdown cancellation.
Tests cover the complete Rust adapter/worker exchange and negative grants/budgets.
Worker sessions require bounded SQLite audit attachment and fail closed on
authorization-write failure; reopening/privacy/failure tests verify this path.
Opt-in same-binary task workers now launch through `src/fabric/unix/process.rs`,
receive authenticated grants, reuse pinned settings and are closed/reaped at task
termination. CLI integration tests cover demo execution, zero-process arithmetic
and pending HTTP cancellation. Worker audit reconciliation is operator-only under
exclusive runtime leases; real-crash, live-lease and rollback tests cover it.
Generalized executable module lifecycle, stale-resource cleanup and general actor
routing remain incomplete. See `WORKERS.md` and `RECOVERY.md`.

Managed worker lifetime now follows the task's approved wall ceiling rather than
an unrelated fixed timeout. Virtual-time regressions cover idle gaps, partial
frames and session expiry; legacy bootstrap lifetimes remain compatible.

`protocol/bootstrap.fbs` and `src/fabric/unix/bootstrap.rs` provide validated typed
single-task setup and pinned generation settings. Codec/negative tests and the
worker round-trip cover grant conversion. Authenticated bounded bootstrap delivery
has a real socket fixture and is used by the managed launcher.

The complete French `ARCHITECTURE.md` remains canonical. This matrix describes
current evidence on `develop/v1.0`, not a reduced target architecture. The project
remains a pre-release. `QUALITY_REVIEW.md` preserves verification history.

## Official CLRS Noesis training slice — 2026-12-09

**Experimental; not integrated.** The isolated `research/jev-lab` workspace now
imports CLRS-30 v1.0.0 DAG shortest-path train/validation/test data through
`research/jev-lab/tools/export_clrs_dag.py`. It checks TFRecord CRC32C, emits
bounded JSONL with canonical split hashes, and the Rust trainer validates those
hashes before reading data. Burn autodiff/Adam trains a 386-parameter Noesis
transition classifier. On the first 512 of 1,000 official 16-node training
graphs it reached 99.66% transition accuracy and 14/32 exact-distance matches
(43.75%) on the official 64-node held-out test; the exact shortest-path baseline
matched 32/32. The official validation result was 32/32. The model consumed
2,969 MiB peak process RSS for this run. This demonstrates a complete offline
data-to-training-to-held-out-evaluation path and shows that high local accuracy
does not yield adequate end-task generalization. It is not a cognitive reflection
result or a deployable Noesis model. See `docs/JEV_RESEARCH.md` for dataset hashes,
command lines, caveats, and further work.

Verification for the current focused slice: `cargo fmt --manifest-path
research/jev-lab/Cargo.toml --all`, `cargo check --manifest-path
research/jev-lab/Cargo.toml --all-targets`, and `cargo test --manifest-path
research/jev-lab/Cargo.toml --all-targets` pass (3 tests); Python exporter tests
pass (3 tests). The full root workspace check and strict Clippy pass. At the
2026-12-09 point-in-time, the full root test run was failing and stalled on
existing agent/session/provider, resource-scheduler, live-worker-lease, and
ordering cases; it was interrupted without an aggregate summary. The later
2026-12-13 `cargo test --all-targets` run passed 968 library tests and the
enabled integration targets. No Engine integration or model promotion occurred
for this CLRS research slice.

| Architecture sections | Requirement | Status | Current implementation and tests | Remaining release work |
|---|---|---|---|---|
| 3, 7, 9, 10, 12 | External agent HTTP interoperability | Implemented / Partial | `src/agent/{collective,sessions,session_context,session_cleanup}.rs`, `src/store.rs`, `crates/cogfabric-server/`: authenticated loopback Chat Completions/SSE, client-owned tool proposals/results, optional durable root-task checkpoints through opaque echoed tool IDs, cumulative pinned budgets, atomic claims, bounded reference/advice persistence, same-boot expiry and fail-closed replay/history/configuration checks; prior OpenCode v2 + Qwen and synthetic MCP workflows | Broader client protocols, Responses/multimodal API, all Engine expert/project-profile paths, broader client compatibility and independent agentic-quality/security evaluation |
| 7, 12 | Typed local IPC | Partial | `protocol/*.fbs`, `src/fabric.rs`, `src/events.rs`, `src/wire.rs`, `src/service.rs`: bounded verified IPC and module RPC, content-minimized typed progress subscriptions/catch-up, version-pinned inference registration/discovery, correlation/actor/destination/expiry checks, queues and cancellation; socket, spoofing, overflow, replacement and compatibility tests | General command routing, automatic independent actor provisioning and broader compatibility fixtures |
| 3 | Language interface | Partial | `src/language.rs`, `src/backend.rs`, `src/config.rs`: strict advisory intent, clarification, original-goal preservation, explicit conversation references, optional synthesis, persistent role profiles; scripted and HTTP tests | Live interpretation and synthesis quality measurements; direct/managed/socket generation now succeeds |
| 4, 9 | Praxis coordination | Partial | `src/engine.rs`, `src/planning.rs`, `src/store.rs::route`, `src/resource_scheduler/`: pinned capability coverage, dependency scheduling, bounded parallel advisory waves, target/role working allocations, resource-aware per-role Broker eligibility, operator-approved managed native residency receipts, exact pinned route-scope recovery, original-budget completed-wave continuation and admission budgets; dependency, routing, recovery and budget tests | Automatic ownership-aware residency, calibrated measured escalation, incomplete in-flight outcome reconciliation and physical scheduling telemetry |
| 5 | Noesis reasoning | Partial | `src/reasoning.rs`, `src/agent/collective.rs`, `src/agent/sessions.rs`, `src/verification/provider.rs`: planner/solver/explorer/critic/reflector, bounded revisions/search, progress stopping, durable client tool-loop continuation with root-pinned cumulative budgets and exact history/call binding, original-goal pure compiled checks and optional trusted host verification | Full Engine expert integration through the external agent API, untrusted executable verifier isolation, broader criterion families, host-provider restoration and independent live-model effectiveness measurements |
| 6 | Expert network | Partial | `src/registry.rs`: immutable semantic-versioned reference manifests, dependency/reverse-dependency checks, health, activate/disable/metadata rollback, bounded registry; lifecycle/tampering tests | General executable loading and health, measured workflow usefulness and real weight residency; trusted tool/inference rollback is implemented |
| 7 | Persistent memory | Partial | `src/store.rs`, `src/episodic_memory.rs`, `src/engine.rs`, `src/project_memory.rs`, `src/project_memory/context.rs`, `src/project_memory/search.rs`: SQLite WAL/FTS5, durable task/events, bounded hash-checked agent checkpoints, typed project memory, hash-only manual episodes plus best-effort `verified_engine` captures after matching compiled verification; lesson proposals require explicit active episode evidence, a one-time human review, and a separate publication command; bounded lexical search only examines caller-supplied profile versions and returns matching claims with evidence hashes/status; task context still uses only the explicitly selected published revision; integrity, scope, prompt-label, revocation, migration and CLI regressions | Retrieval relevance is lexical overlap, not semantic similarity or claim verification; no automatic lesson extraction or general task-time search; unsupported verifier routes are not captured; physical WAL/filesystem bounds, external/neural artifact portability and automatic checkpoint resumption remain incomplete |
| 8 A/B | RAG evolution | Partial | `src/evolution.rs`, `src/evaluation.rs`: content-addressed quarantine, hashes/provenance/deduplication/quotas, isolated held-out retrieval, bounded cumulative approved-version regression gates and immutable accepted suites, atomic paired review records, transactional human promotion/rollback; integrity, regression, concurrency and rollback tests | Stronger poisoning/security evaluation, automatic source discovery and cleaning; dataset independence remains operator-attested |
| 8 C | Offline neural adaptation | Experimental | `training/train_lora.py`, inactive artifact registration; neural evaluation/promotion denied | Base-model provenance and independent neural evaluation manifests, actual training and externally isolated pipeline; no hot-swap claim |
| 8 D, 14 | Novel neural reconstruction | Experimental | `research/jev-lab/`: independently trained 386-parameter Noesis graph-transition candidate, Burn checkpoint lifecycle, official CLRS-30 DAG shortest-path import and held-out size test; one official result has only 43.75% exact-distance agreement vs 100% exact solver | Learned reflection, Praxis/role models, latent communication/memory, broader tasks and multi-seed comparisons; no general reasoning claim or Engine integration |
| 9 | Resource enforcement | Partial | `src/config.rs`, `src/reasoning.rs`, `src/resource_scheduler/`: mode ceilings, calls/cycles/outputs/prompt bytes/tools/time, shared queues, resident-aware declared working profiles, cancellation/quarantine and validated parallel resource restoration; negative/pressure/recovery tests; optional provider usage and inference duration | General-provider exact input-token preflight (opt-in llama.cpp supported), model-load cost and retry metrics, process-isolated inference/GPU memory and optional energy telemetry |
| 10, 11 | Security kernel | Partial | `src/security.rs`: immutable task/actor scope intersected with global policy, per-dispatch audits, deny-default capabilities, bounded no-follow reads; replay/actor/promotion denials and artifact tampering tests | General executable attestation and isolation before untrusted experts; signatures/attestations and neural behavioral evaluator absent |
| 13 | Reproducible evaluation | Partial | `src/evaluation.rs`, `src/benchmarking.rs`, `src/corpus.rs`: expected exact-match benchmarks, six isolated same-model ablation profiles plus optional larger baseline, per-arm resources, reviewed dataset hashes, bounded read-only corpus snapshots and durable run cancellation; profile/isolation/deadline tests | Independent review of the provisional 100-case corpus, unseen technical tasks, robustness/security studies and measured live-model comparisons |
| 12, 14 | CLI/service | Partial | `src/main.rs`: initialization/configuration, ask, service controls, task-specific socket progress/cancellation, skill lifecycle, ingestion/search, task traces, candidates/rollback, benchmark, self-test; real socket fixtures | Generative switching and ownership-aware residency scheduling |
| 12, 13 | Hardware/performance claims | Partial | Optional whole-device GPU diagnostics sampled real host memory/utilization/power; no energy or large-model advantage claimed | Task-attributed telemetry, real model switching and equal-budget comparisons |

Historical 355-test milestone: all then-current tests passed, including actual socket/loopback HTTP fixtures; formatting,
all-target build checks and Clippy with denied warnings pass. Fixtures do not prove
GPU integration, neural quality, immutable backend weights or live model switching.

Earlier LM Studio validation returned HTTP 401. Later direct and managed-worker
generation succeeded through the existing Ollama OpenAI-compatible endpoint;
the managed sorting answer passed independent Rust verification. See
`LIVE_INFERENCE.md` for actual measurements and limits. LM Studio authentication,
controlled native load/unload and reviewed equal-budget studies remain unverified.
LM Studio Qwen3 8B generation and native read-only inventory now pass real smoke
tests; see the later entries for actual scope and observed injection failures. Private
GitHub publication is authorized; no final stable release tag is authorized.

Independent verification now additionally supports explicit `order:` dependency
criteria through `src/verification.rs` and `src/reasoning.rs`; see
`VERIFICATION.md`. Failed checks drive bounded solver revisions; success preserves
the checked answer and records hashes. This advances sections 5/9/10 but does not
complete the requirement for broader independent executable verifiers.

Verification failures now preserve checked candidates as rejected outcomes through
progress IPC, episodic history and reviewed retention. Regression tests additionally
cover division-by-zero progress and single-call ordering rejection.

Comparison evaluation additionally supports versioned dependency-order criteria,
accepting every valid permutation across all arms rather than one exact answer.
Strict criterion preflight and a real loopback HTTP six-arm fixture cover this path;
this does not supply the remaining diverse held-out dataset or live-model results.

CLI diagnostics now checks storage/schema and registered selection, with optional
operator-only bounded loopback model discovery and explicit failure exit codes.
`src/diagnostics.rs` tests malformed discovery, redirects, bounds and missing IDs.
At that historical milestone the CLI probe found no server at 127.0.0.1:1234.
Later live generation evidence supersedes that availability observation.

`src/gaps.rs` and `src/evolution.rs::create_from_gap` now support bounded recorded-gap
inspection and reviewed RAG preparation. Candidate/evidence links commit atomically;
changed evidence, missing gaps and audit faults fail closed. Provenance source tasks
are protected from retention. No automatic source acquisition or poisoning/safety
approval is claimed.

`src/fabric.rs` now measures actual broker queue wait; append-only optional fields in
both RPC/socket schemas preserve missing legacy metrics. Per-call audits and task/
comparison totals carry measured queue waits, with cancellation invalidation.
Controlled contention and malformed/legacy metric tests cover the implementation.

Prompt/workflow experts now use immutable bounded checklist manifests and one
separately audited shared-backend advice call in full/experts profiles. Budget and
zero-cycle admission, profile isolation, manifest replacement/disable and invalid
workflow tests cover this path. Measured utility remains partial; structured
multi-step advice is described below. No extra model residency or tool authority
is introduced.

`src/backups.rs` now creates consistent checked SQLite snapshots with owner-only
storage, checksums, bounded admission and nonblocking backup leases. WAL-content,
read-only restore, symlink/capacity/contention tests and an actual CLI copy/reopen
smoke cover this path. Optional configuration and RAG artifact restoration are now implemented as
described below; arbitrary external artifacts remain outside automated restore.

Owner-authenticated independent-process progress streaming is now implemented by
`src/service.rs`, `src/wire.rs` and `watch-task`. Tests cover catch-up/live ordering,
task isolation, two-watcher admission, overflow requiring durable replay, terminal
completion and shutdown. This closes the streaming item in the IPC and CLI rows
above; general module routing and separate-process actor authentication remain
partial. See `EVENTS.md` for limits and Store-instance publication boundaries.

`src/telemetry.rs` now samples bounded optional Linux process RSS and lifetime
high-water RSS at task completion and in diagnostics. Task audits, append-only
socket fields and comparison maxima preserve unavailable measurements. Parser,
legacy-frame and aggregation tests cover this path. These are whole Rust-process
observations, not isolated task peaks, backend residency or GPU measurements.

The optional offline trainer now freezes bounded dataset input, rejects ambiguous/
conflicting provenance, fails on passes with no supervised tokens, reserves separate
output and records seeded configuration, dependency versions and hashed adapter
inventory. Nine standard-library preflight tests pass in addition to the 164 Rust
tests. Level C stays Experimental: ML dependencies/weights are unavailable here,
and base provenance manifests, independent neural evaluation, external isolation,
actual training and adapter switching remain unverified. Promotion remains denied.

`src/sql.rs` adds a built-in bounded data.sql.s1 tool for explicit SELECT tasks over
inline tables, with task-scoped authorization, two-worker admission, fresh in-memory
connections, deny-default SQLite authorizers, cancellation/progress limits and
hashed results. Aggregation, isolation, recursive exhaustion, mutation/file/schema
denials, baseline separation and durable status tests cover this path. Tool-backed
domain functionality advances; dynamic executable manifests, external connectors
and broader independent verifiers remain incomplete. See `SQL.md`.

Workflow manifests additionally support one to four dependency-ordered advice
steps, strict DAG validation, pinned versions, shared inference and conservative
whole-workflow admission. Tests cover legacy hash compatibility, malformed graphs,
execution order, dependency results, profile isolation, version replacement and
budget refusals. This implements bounded multi-step advice; executable/conditional
workflow interpreters, measured utility remain incomplete; registered-model advice is described below. See `EXPERTS.md`.

`src/restore.rs` and `restore-database` now automate current-schema database-only
restoration into an exclusively new private directory, with saved-hash verification,
SQLite validation, no-overwrite publication and a private versioned restore record.
Tests cover preserved running state without replay, existing paths, checksum/
symlink/corruption/schema/WAL denials and model permission denial. This does not
restore configuration/artifacts or automatically migrate older snapshots; full
workspace restoration remains partial. See `STORAGE.md`.


Workflow experts may now pin an enabled immutable local-model registration and
invoke its actual endpoint through the bounded broker. Tests cover activation,
in-flight pinning, live disable overriding frozen knowledge snapshots, budget
refusal, failed-call accounting and managed two-child cleanup. See `EXPERTS.md`.
Model configuration snapshots are implemented; weight attestation, automatic model
residency and live domain-quality measurements remain incomplete.

Comparison reports now expose bound expert configurations and invalidate the
same-model configuration-control flag when observed, including provider failures.
Regression coverage checks experts-only disclosure and ordinary single-model arms.

Expert selection now preserves the router's relevance ranking and skips disabled
model bindings before dispatch, permitting another already routed workflow without
spending calls on the unavailable candidate. Tests cover score/ID disagreement,
version replacement, disable fallback and audited admission ordering. The router
still returns at most two candidates; general utility-based scheduling is partial.

Offline training now requires a bounded versioned dataset split manifest with
provenance, exact file hashes and normalized prompt disjointness across training,
validation and test. Only training rows reach optimization; tests cover changed
inputs, overlap, path/version/field denials and dry-run behavior. Semantic split
independence, base-weight provenance, real training, external isolation and an
independent neural evaluator remain unproven. Level C remains Experimental.

Comparison evaluation now supports sql_result_json_v1: strict typed result-shape
validation and structural equality against separately supplied expected labels.
A six-arm regression covers actual inline SQLite execution, no-model tool calls,
JSON formatting independence, type/value errors and runtime-status exclusions.
Operator label correctness and the diverse live-model study remain outstanding.

A provisional 100-case synthetic evaluation corpus now covers ten categories in
`evaluation/v1_cases.jsonl`, with hashed inventory and explicit incomplete review
flags. Regression coverage checks all shapes/identities and recomputes thirty
deterministic tool cases. Independent label review, contamination analysis, harder
unseen technical tasks and live equal-budget study results remain release work;
the case count alone does not establish the diverse held-out study requirement.

Decomposition admission now includes conservative predecessor JSON/prompt-byte
bounds and reserves the first whole-goal prompt as well as calls/output tokens.
Research exploration preserves that solver's remaining calls/tokens/input bytes.
Four constrained-budget regressions verify whole-goal fallback and audited skips;
this is bounded scheduling, not measured utility estimation or resumable graphs.

Optional operator GPU observations are implemented in `src/gpu.rs` and
`diagnostics --probe-gpu`: fixed read-only NVIDIA query, bounded child/output, strict
units/ranges, unsupported values preserved as unavailable and explicit whole-device
scope. Parser and timeout/overflow/reaping fixtures pass. The actual driver probe
failed here, so live GPU integration, task attribution, energy and load-cost
measurement remain unverified. No GPU data is fabricated or added to task totals.

Registered local model endpoints now have an explicit operator diagnostic covering
expert registrations as well as the primary configured backend. The bounded
deduplicated GET probe reports missing IDs and exact configuration checksums,
skips disabled registrations and refuses more than eight distinct endpoints before
network access. Fixtures cover missing advertisements, deduplication and admission.
Live generation/residency remains unverified; local LM Studio CLI startup timed out
despite existing GGUF files, so absence of weights is not assumed.

Comparison runs can now pin an operator-reviewed dataset SHA-256 before task
creation. Reports distinguish prior operator pinning from observed byte hashes.
Regression coverage confirms malformed/mismatching pins and even whitespace-only
changes create no additional tasks. This proves byte binding, not independent
review, contamination resistance or the still-outstanding live-model study.

Host-access validation refined earlier sandbox observations: the framework GPU
diagnostic sampled a real 12 GiB device, LM Studio API access succeeded, and an
existing local model loaded with 35% GPU offload / 2,048 context / one prediction.
Discovery and inference then returned HTTP 401 because the server requires
authentication. No credentials were searched or authentication disabled. The
temporary model was unloaded and the previously stopped server was stopped again;
loaded-model inspection returned empty. Successful generation remains unverified.
Scoped operator-supplied API authentication is now implemented and fixture-tested;
an operator credential is still needed for live generation. External model loading
is not automatic framework residency control.

Scoped local API authentication: **Implemented** for direct HTTP generation,
primary and registered discovery, and managed-worker forwarding. See
`src/credentials.rs`, `src/backend.rs`, `src/diagnostics.rs`, typed bootstrap and
`tests/inference_auth.rs`. Operator configuration persists scope only; endpoint
changes cannot forward the primary token. Synthetic direct/managed tests reject
escaped credential echoes without writing credentials to task traces or config.
Real authenticated LM Studio generation remains **Not verified**. See
`docs/AUTHENTICATION.md` for setup and residual same-user/provider risks.

Authentication boundary follow-up: CLI integration verifies scoped and non-scoped
primary/registered discovery, escaped echo rejection, and missing-credential
failures before connecting for direct and managed tasks. `tests/inference_auth.rs`
contains the evidence; full Rust regression count is 168. Actual server credentials
and live successful generation remain external validation requirements.

Paired comparison reporting: **Implemented** in `src/benchmarking.rs` against the
small-model-alone arm. Reports include improved/regressed case indices, paired and
unpaired coverage, explicit denominators and null unavailable rates. Unit tests
cover incomplete/zero-denominator outcomes; the real six-arm SQLite fixture checks
aggregation from executed tasks. This supplies descriptive dataset regression
metrics, not the outstanding live held-out robustness or security study.

Configuration recovery: **Implemented** for new checked database snapshots via
embedded versioned effective settings and explicit `--restore-configuration`.
`src/backups.rs`, `src/restore.rs` and CLI integration cover preserved settings,
private new-path publication, invalid/missing metadata rejection, legacy default
restoration and no task replay. External artifacts/weights and older-schema
migration remain **Not implemented**; this does not complete full workspace restore.

RAG candidate artifact recovery: **Implemented** as explicit bounded snapshot and
restore options in `src/rag_archive.rs`, `src/backups.rs`, `src/restore.rs` and CLI.
Tests verify checksummed read-only payload roundtrip, canonical path rebasing without
status changes, malformed/missing/oversized payload and trigger rejection, opt-in
re-backup behavior and actual CLI flags. Neural/unrelated external files remain
excluded; general full external artifact restoration stays **Partial**.

Older snapshot migration: **Implemented** for explicit `--migrate-schema` on versions
1–5. `src/store.rs::migrate_snapshot` applies existing transactional migrations to
checked staging only, with limits/progress interruption and standalone publication.
`src/restore.rs` tests all recognized versions, source preservation, no task replay
and failure before publication; CLI integration exercises the option. Future and
unversioned schemas remain rejected. This supersedes prior older-schema blockers,
while arbitrary external/neural artifacts remain outside the recovery implementation.

Versioned task-progress module routing: **Implemented** for trusted embedding hosts
in `src/events/modules.rs` and `src/events.rs`. Registration/discovery, immutable
versions, pinned task/stage subscriptions and shared bounded queues work over COGE.
Tests cover actual durable events, task/stage filtering before admission, replacement,
unregistration, malformed descriptors, registry/subscriber bounds and overflow.
General independent-process actor identities, executable module event handling and
command routing remain **Partial / Not implemented**; no model permissions expand.

Event observer recovery: **Implemented** via explicit cancellation/receive-until
and module-bound durable replay. Tests verify pending/buffered cancellation,
capacity release without cancelling tasks, overflow replay, preserved pinned stages
and cursor advancement through empty filtered pages. This strengthens host event
lifecycle; external module provisioning and execution remain incomplete.

Bounded audit inspection: **Implemented** in `Store::task_events_since` and CLI
`task-events`, with stable indexed task-scoped pages. Full trace reads now fail
explicitly on event/raw-byte ceilings and malformed/oversized history. Comparison
reports select bounded identity events instead of materializing full traces.
Tests cover page order/isolation/cursors, full count/byte bounds, malformed records
and actual CLI pagination. This supports recovery inspection; automatic graph
resumption and restoration of unknown interrupted inference usage remain incomplete.

Inference reservation recovery evidence: **Implemented** in
`src/recovery/inference.rs` and `inference-audit`. New reasoning events correlate
results to charged calls; bounded transactional inspection validates identities,
hashes and allocations while preserving unknown legacy/interrupted usage. Tests
cover runtime/CLI production of call IDs, incomplete/legacy reports and malformed,
duplicate/unmatched/tampered records. This does not authorize replay or complete
automatic graph resumption; remaining-state/budget/configuration checks still apply.

Durable execution settings: **Implemented** in Engine/Session before inference,
with runtime configuration, effective call/cycle limits and execution options.
Embedding validation now rejects invalid configuration before task creation.
Tests cover durable original settings, ordering before dispatch, private path
exclusion and snapshot write failure containment. Backend attestation and restored
permissions are explicitly false; automatic checkpoint continuation remains partial.

Task recovery execution bounds: **Implemented** in `src/recovery.rs`. Exclusive
lease-protected reconciliation validates bounded UUIDs before updates and applies
a five-second SQLite progress deadline. Regression tests cover malformed/oversized
identities, oversized batches, expensive-trigger interruption, atomic rollback and
callback cleanup. This improves reconciliation only; automatic resumption remains
partial and external inference completion is still unknown.

Durable advisory graph reconstruction: **Implemented** in `src/recovery/graph.rs`
and `graph-audit`. Bounded transactional inspection validates pinned graph
structure, per-node transitions and dependency ordering without upgrading results
to evidence or revealing result bodies. Tests cover partial histories, isolation,
malicious transitions, changed definitions, duplicate plans, real scheduler events
and CLI inspection. Automatic checkpoint execution remains **Partial**: this is
validated state reconstruction, not remaining-budget admission or replay authority.

Saved inference admission reconstruction: **Implemented** in
`src/recovery/inference.rs`. Original validated runtime settings and deterministic
mode ceilings bound remaining calls, reserved output and prompt-byte charges;
unrecorded results never refund charges. Tests cover runtime/CLI reports, missing
legacy snapshots, invalid/late/duplicate snapshots, mode mismatch, uncorrelated
results and overdrawn budgets. Wall-time/cycle/tool reconstruction and actual
checkpoint continuation remain **Partial**, with no resumed execution authority.

Durable tool/cycle admission: **Implemented** in `src/reasoning.rs` and recovery
inference auditing. New settings version the resource ledger; reservations are
written before tool admission/cycle execution, with failure containment and
conservative reconstruction against original limits. Tests cover injected write
failure, denied-tool behavior, actual runtime cycles, missing version markers,
forged sources/capabilities, noncontiguous charges and cycle exhaustion. Older
histories retain unknown tool/cycle allowances. Wall-time recovery, immutable
reference admission and actual continuation remain **Partial**.
Repeated Session solve calls now share the original cycle ceiling rather than
restarting it; a regression test checks one exhausted FAST session remains at
one cycle and one inference call after another solve request.

Shared monotonic execution deadline: **Implemented** in Engine/Session. Setup time
consumes the original wall budget; sessions reject expired tool/cycle/model
admission and cap request timeout by remaining time. Tests exercise slow setup,
zero post-expiry dispatch and refusal to extend a restricted deadline. Blocking
callbacks/I/O are not preemptible; cross-process wall-time recovery remains
**Partial** and no fresh allowance is granted by recovery inspection.

Model registry read integrity: **Implemented** in `src/models.rs`. Listing now
checks embedded identity against row identity as exact lookup already did, and
both paths exclude oversized payload/checksum fields before Rust allocation.
Regression tests cover changed IDs/versions with recomputed valid hashes and
oversized manifests, checksums, row IDs and versions. This strengthens discovery
and version references; server-loaded weight identity remains unattested.

Independent integer sorting verification: **Implemented** in `src/verification.rs`
and Noesis/Engine criterion dispatch. Explicit `sort:` goals preserve signed 64-bit
integer multiplicity and ascending/descending order, with bounded input/output and
strict metadata parsing. The checker uses an individually charged `sorting.verify`
capability and records `integer_sort/v1` rather than ordering evidence. Tests cover
invalid/overflow/duplicate-loss answers, malformed criteria, bounded recursive
revision, FAST rejection, denied verification budget and criterion-specific evidence.
General independent task verification and live effectiveness remain **Partial**.

Freshly verified structured-memory reuse: **Implemented** in `src/engine.rs`.
Full/Memory profiles may complete exact `sort:`/`order:` goals from explicitly
published episodes only after a new individually charged independent check and
audit. No memory kind or historical status grants verification. Tests cover
zero-inference success, wrong answers, revocation, changed goals, exhausted tool
budget and actual CLI reuse. General fact verification and broad live memory
benefit remain **Partial**; this claims no learned weights or benchmark advantage.

Immutable assembled reasoning inputs: **Implemented** in `src/reasoning.rs`.
Versioned context snapshots preserve actual objective/reference/advice bytes and
hashes before planning/solving; raw and serialized bounds and audit-write failures
prevent later dispatch. Tests mutate a retrieved document after execution and
verify retained original context/hash/order, inject snapshot failure and reject
oversized/escaped inputs. This preserves recovery evidence; validated replay,
remaining-time admission and actual continuation remain **Partial**.

Checked saved-result recovery: **Implemented** in `src/recovery/result.rs` and
`recover-verified-result`. Under exclusive runtime ownership, one immediate
transaction validates the original bounded inference ledger and independently
checks the latest solver answer against an explicit original sort/order criterion.
Remaining verification allowance is charged; valid answers complete without new
inference, failed checks preserve task state with durable charges, and SQL/audit
failure rolls back. Tests cover leases, reopen durability, terminal/actor denials,
wrong/tampered/unresolved answers, exhausted budgets, atomic failure and real CLI
use. This completes a concrete result-reconciliation path; arbitrary graph
continuation, missing outcomes and recovered wall-time admission remain **Partial**.

Compiled checker expert bindings: **Implemented** in `src/registry.rs`, Engine and
Session verification. Reviewed checker manifests use existing immutable lifecycle
and dependency checks, route by capability tags and bind only supported compiled
criteria. Health and actual memory/reasoning proof events disclose manifest and
checker identities; tests cover malformed bindings, legacy hashes, replacement,
disabling, pinned historical proofs and independent recursive verification.
Registration grants no capabilities; arbitrary executable experts and dynamic
implementation loading remain **Partial / Not implemented**.

### Offline security boundary evaluation — Implemented (bounded scope)

`src/security_evaluation.rs` and the `security-eval` CLI provide 24 reproducible
permission, task-isolation, FlatBuffers and manifest probes with positive controls,
fixture hashes and failure exit status. Unit tests verify deterministic reports;
`tests/security_evaluation.rs` checks the actual CLI. Broad adversarial evaluation,
live injection/poisoning, sandbox escapes and module peer authentication remain
**Not implemented** by this suite. It cannot approve neural candidates.

Host inference broker shutdown: **Implemented** in `src/fabric.rs`. An explicit
permanent stop signal reaches current and retired task-pinned versions, cancels
active futures, discards queued work and prevents subsequent registration/pinning
or dispatch. Tests in `src/fabric/tests.rs` cover retained versions after replace/
unregister, buffered work, cancellation, idempotence and pre-initialization stop.
Worker-loop exit is asynchronous; general executable lifecycle and external
inference termination remain unproven.

Service broker lifecycle integration: **Implemented** in `src/service.rs`. Normal
shutdown joins task handlers before stopping the shared broker, so retained pins
cannot continue inference after service completion. Socket tests cover typed STOP
with an incomplete client and host-triggered shutdown during pending HTTP work,
while retaining durable cancelled task status. General module routing is still
incomplete; this adds no model capability.

Native residency inspection: **Implemented** in `src/residency.rs` and
`residency-status`. Bounded LM Studio native inventory distinguishes installed
models from loaded instances, with dedicated opt-in credentials and no mutations.
Unit and actual CLI HTTP tests cover identities, native endpoint constraints,
separate authentication, escaped token echo rejection, redirects, malformed and
oversized responses. Physical load/unload ownership and live validation remain
**Not implemented / Not verified**. See `MODELS.md`.

Explicit native model load/unload: **Implemented** in `src/residency.rs` and
`residency-load` / `residency-unload`. Operator approval, exclusive workspace
leases, installed/exact-instance preflight, durable pre-effect intent, bounded
requests and fresh inventory confirmation are tested through the CLI. Unknown
outcomes remain interrupted without retries or implicit cleanup. Cross-client
ownership cannot be established by this API; automatic lifecycle scheduling,
weight identity, generation after switching and real host validation stay
**Partial / Not verified**. See `MODELS.md` for operator responsibilities.

Residency audit/status consistency: **Implemented** in `src/residency.rs`.
Terminal confirmation/unknown-outcome metadata and task status commit atomically;
injected audit/status failures leave the prior running state without partial
completion evidence. Missing and terminal anchors are rejected. External model
server effects remain outside the database transaction and are never retried
merely because local persistence failed.

Installed binary workflow: **Implemented and locally verified** through
`scripts/installed-smoke.sh`. An isolated optimized offline source installation
passes tool tasks, skill registration, reference retrieval, example RAG promotion/
rollback, configuration/artifact restore and real socket ask/stop in fresh state.
README documents installation prerequisites and reproduction; CI includes the
workflow. Clean-OS package setup, remote CI and live inference remain unverified.
See `RELEASE_AUDIT.md` for source/binary identity and evidence limits.

Per-subtask coordination costs: **Implemented** in `src/reasoning.rs`. Scheduler
terminal nodes now disclose actual reserved calls/output/prompt bytes, measured
timing and optional provider/queue deltas without result bodies or verification
claims. Tests cover dependency execution, skipped/cancelled nodes, unavailable
usage and audit failure stopping subsequent dispatch. Expected-utility estimation,
parallel/general module scheduling and automatic resumption remain **Partial**.

Same-boot execution deadline evidence: **Implemented** in `src/execution_clock.rs`,
Engine/Session settings and recovery inference audits. Original pre-setup Linux
boot-time snapshots reconstruct decreasing/expired nanosecond allowance without
civil timestamps. Tests cover actual kernel observation, separate CLI processes,
setup exhaustion, reboot mismatch, backwards time and malformed snapshots. Legacy,
other-boot and unavailable clocks do not receive a fresh allowance. Actual graph
continuation remains **Partial / Not implemented**; inspection grants no authority.


Explicit pre-solver advisory continuation: **Implemented (bounded scope)** in
`src/recovery/continuation.rs`, `src/reasoning.rs` and `resume-task`. Original
same-boot deadlines and resource charges survive restoration; completed nodes
are correlated to saved planner/solver output and reused as unverified advice.
Five regression tests include actual HTTP, corrupted checkpoints, lease/approval
refusals, cancellation and terminal transaction failure. Default direct module
Full/Collective tasks are supported; managed/registered/custom backends,
post-solver phases and general repeated recovery remain **Partial / Not implemented**.
See `RECOVERY.md` for exact admission, timing and provider-identity limitations.


Registered direct backend continuation: **Implemented** in
`src/recovery/continuation.rs`. Admission validates the original immutable manifest
against both its task snapshot and current enabled registry entry, rejects changed
endpoint/model/limits and never selects a newer version. Tests exercise real HTTP
model selection and six missing/disabled/altered registration cases. This extends
the preceding bounded recovery entry; managed/custom backends and later phases
remain **Partial / Not implemented**. Provider weight identity remains unattested.


Managed-worker advisory continuation: **Implemented** in `src/recovery.rs`,
`src/recovery/continuation.rs` and `tests/resume_worker.rs`. Transaction-protected
lease conversion permits a fresh same-binary worker with only remaining resource
grants while preserving exact host deadline enforcement. Actual CLI success and
in-flight HTTP cancellation tests assert reaping and cumulative unresolved charges;
a lease test verifies shared worker access and exclusive recovery refusal.
Canonical private workspace storage is required. This supersedes the managed-mode
limitation above; custom modules, later phases, repeated recovery and external GPU
termination remain **Partial / Not implemented / Not verified**.


Durable reasoning boundaries and revision continuation: **Implemented (bounded
scope)** in `src/reasoning.rs` and `src/recovery/continuation.rs`. Before charging a
new solver cycle, the runtime persists bounded strategy/previous-answer/repeat
state and ledger anchors. Unconsumed boundaries following a completed advisory
graph can resume with original cycles, budgets and independent verification;
stale or altered boundaries fail closed. Tests cover write failure, preservation
of repeat stopping, tampering/consumption and actual resumed HTTP verification.
This supersedes the blanket later-phase limitation above. Arbitrary within-cycle,
no-graph and general repeated recovery remain **Partial / Not implemented**.


Whole-goal and skipped-plan boundary recovery: **Implemented** in
`src/recovery/continuation.rs`. Validated unconsumed boundaries admit FAST tasks,
malformed-planner fallback and explicit budget-skipped graphs while preserving
original resources and stopping state. A valid planner result with missing graph
history fails closed. Tests include actual HTTP no-graph revision, FAST and skipped
budgets plus missing-plan/consumed-boundary denials. This supersedes the preceding
no-graph limitation; within-cycle and repeated recovery remain **Partial**.


Repeated solver-boundary recovery: **Implemented** in
`src/recovery/continuation.rs`. Up to 17 immutable context assemblies are validated
against original bytes and chronological call/cycle reservations. Two-boundary
regression execution retains one settings record, cumulative charges and the
original cycle cap. Tampered counters/context, consumed/exhausted boundaries and
excess history fail closed. This supersedes the general repeated-boundary limit;
arbitrary within-cycle recovery remains **Partial / Not implemented**.


Failed saved-answer revision reconciliation: **Implemented (structured criteria)**
in `src/recovery/result.rs` and `src/recovery/continuation.rs`. A fresh independent
sort/order rejection may save an admitted next-solver boundary without repeating
inference. Original budgets/context/deadline and repeat stopping remain enforced;
write failure rolls back proof, tool charge and boundary together. Tests cover
actual HTTP continuation, repeated-answer refusal and fault rollback. Unknown
outcomes and arbitrary within-cycle phases remain **Partial / Not implemented**.


Authenticated process event-module delivery: **Implemented (host API)** in
`src/events/unix.rs`, `protocol/event_stream.fbs` and generator integration.
COGS wraps verified task-scoped progress with pinned module versions/stage grants;
both sides authenticate approved UID/PID peers. Bounded lifetimes/frames/queues,
cancellation and explicit overflow/protocol errors are tested, including a real
child process. Registry/filter replacement semantics persist. Automatic provisioning,
IPC replay, service/CLI listener integration and general module command routing
remain **Partial / Not implemented**; no executable attestation is claimed.


Durable authenticated module replay: **Implemented (host API)** in
`src/events/unix.rs`, `src/events/modules.rs` and COGS v2. Pinned filtered replay
advances empty-page cursors, deduplicates overlap with live queues and restores
host-retained grants after registry replacement/unregistration. Version-one live
output remains compatible; wrong versions/cursors and receiver frame/time
exhaustion fail closed. Five additional regression tests cover replay/reconnect,
pinned filtering and negative limits. This supersedes the IPC replay limitation;
automatic provisioning and general command routing remain **Partial**.


### Typed arithmetic module dispatch

`src/fabric/tools.rs` and `protocol/tool.fbs` implement replaceable host-registered
arithmetic modules over verified COGT FlatBuffers request/response frames. Tasks
pin immutable module versions before execution. Registration/discovery, conflict
rejection and unregistration preserve existing pins; shutdown revokes retired pins
and cancels active/queued futures. Four queued requests, 8 KiB frames, 120-byte
expressions, 256-byte answers and a 30-second dispatch ceiling bound this adapter;
the Engine's original task deadline and charged tool allowance still apply.

Only `math.evaluate` from task-scoped `praxis` is supported. Registration is a
trusted Rust host API, not an IPC permission grant. The Engine independently
recomputes arithmetic before marking evidence verified; module output alone is
never proof. This adds no inference calls. Backend errors become generic failures.
Service shutdown also stops this broker. These are in-process typed queues, not
an authenticated process tool transport, executable sandbox or general command
registry. SQL and other capabilities remain outside this adapter. General module
command routing/provisioning and executable lifecycle remain **Partial**.


### Authenticated arithmetic process transport

`src/fabric/tools/unix.rs` extends COGT command dispatch to an already connected
Unix socket. Both sides authenticate trusted UID/PID expectations. Immutable,
non-deserializable host grants restrict one task/module/version, 1–64 cumulative
calls and a 1–300 second session. The adapter carries actual broker task identity;
unscoped dispatch is denied. Four-byte big-endian lengths bound verified frames
to 8 KiB; partial frames and writes have two-second deadlines. Each exchange has
at most 30 seconds and both sides enforce their fixed session deadline.

Worker authorization is audited before execution; audit failure prevents dispatch.
Correlation replay, changed tasks/versions, exceeded calls, malformed frames and
pipelining fail closed. Cancellation discards the client stream permanently;
worker disconnect/shutdown/expiry drops pending backend futures. Backend failures
are generic and audits exclude expressions, answers and backend error bodies.
A separate child-process regression executes actual arithmetic. This is a trusted
embedding API: automatic task-grant provisioning, executable launch/reaping,
service/CLI tool-worker setup and other tool capabilities remain incomplete.
Dropping a future is not proof that arbitrary external side effects stopped;
this transport provides no executable sandbox or model attestation. Abrupt worker
termination may omit the terminal audit record. Original Engine tool allowances
and independent arithmetic verification still apply; grants cannot expand policy.


### Managed built-in arithmetic workers

`configure-tool-worker --enabled true` persists `arithmetic_process` (default
false); restart a running service to apply it. Disable with the same command and
`--enabled false`. Direct and socket `ask 'calc: 6*7' --mode fast` now lazily launch
the same Rust binary as an arithmetic worker, using the existing bounded broker
and COGT commands. No inference worker/model call is needed for arithmetic.
The default arithmetic registry is required; custom versions are rejected before
task creation rather than silently replaced. Other capabilities remain in-process.

`protocol/tool_bootstrap.fbs` defines verified COTB v1, bounded to 2 KiB with
two-second read/write deadlines. Both peers authenticate approved UID/PID before
bootstrap. Trusted setup grants exactly one task, built-in module/version and one
arithmetic call; its lifetime is at most 30 seconds and conservatively rounds up
remaining task seconds. The host still enforces its original precise deadline.
The worker opens the matching private workspace database with the pinned quota;
no mutable generation settings, model credentials or inherited environment are used.
Permission/tool-budget admission precedes lazy launch and the host independently
verifies the returned arithmetic answer.

Launch intent, owned PID, bootstrap delivery and confirmed reaping are distinct
audit records. Ownership begins at spawn and survives cancelled/failed handoff;
normal task cleanup closes the connection, waits two seconds, then kills/reaps
with a further two-second limit. Directory/socket cleanup checks inode/device
identity. Cleanup errors fail the task. This also applies after execution errors
and cancellation. Process/runtime crashes can still leave stale files or unknown
cleanup outcomes; no automatic crash cleanup or executable sandbox is claimed.
This supersedes the arithmetic-specific provisioning/CLI lifecycle limitations
above. General executable provisioning and non-arithmetic command routing remain
**Partial / Not implemented**. Process overhead is not a measured speedup.


### Typed SQL capability routing

`src/fabric/tools.rs`, `src/fabric/tools/sql.rs` and `protocol/sql_tool.fbs` extend
the shared tool registry beyond arithmetic. Default `sql.local` 1.0.0 implements
`sql.query`; capability lookup pins SQL and arithmetic separately before execution.
Trusted Rust hosts may register immutable SQL replacements. Active capability
conflicts and changing an active module's capability are rejected. Unregistration
preserves existing pins, while broker shutdown cancels current/retired work.
Registry history remains bounded to 128 versions, with one active module per
supported capability; each module has four queue slots and a 30-second dispatch
ceiling under the original task deadline. Arbitrary capabilities are not accepted.

COGQ v1 carries structured tables/rows/typed cells and structured results, not JSON
strings inside IPC. Arithmetic COGT v1 remains unchanged. SQL frames are bounded
to 256 KiB; verification caps depth at 16, table visits at 25,000 and apparent
bytes at 1 MiB. Decoded cell budgets (32,000 request bytes / 16,384 response bytes)
stop aliased FlatBuffers references from amplifying allocations. Existing input,
identifier, table/row/column, cell and canonical result limits also apply.

The Engine charges `sql.query` before dispatch, records the selected version and
reruns the constrained SQLite checker before publishing verified evidence. This
uses a fresh execution of the same compiled SQLite checker, not an independently
implemented SQL engine. Wrong/malformed module output cannot establish proof.
One authorized command includes both execution and checking, potentially two
bounded SQLite runs (100 ms each), sharing the existing two blocking-worker slots.
No model call or new permission is added. The default backend still uses only
inline task-local data and denies host databases, mutations and unsafe functions.
Registered Rust backend code is trusted host code and is not automatically sandboxed.
SQL process transport/provisioning and broad executable tool loading remain
**Partial / Not implemented**; arithmetic worker setup remains arithmetic-only.


Installed tool workflow: **Implemented and locally verified** through the expanded
`scripts/installed-smoke.sh` against an optimized isolated source installation of
`6919087`. Actual CLI/service arithmetic workers are audited/reaped; rejected
arithmetic is cleaned up; SQL dispatch stays separate; restored configuration
launches a functioning worker. Binary/script hashes, task traces and exact build
identity are recorded in `RELEASE_AUDIT.md`. All 292 mandatory Rust tests and quality
checks pass. This supersedes the earlier installed binary evidence, while final
runtime changes, clean-OS setup and live inference still require verification.

SQL process transport: **Implemented** for trusted Rust embedding through
`src/fabric/tools/sql/unix.rs`; automatic CLI/service provisioning remains
**Not implemented**. Tests cover actual child-process SQLite, exact UID/PID and
task grants, cross-capability denials, immutable registration identity, cumulative
calls, replay, corrupt/oversized responses, partial-frame/session deadlines,
cancellation and failed authorization audit. Queries/results are excluded from
worker metadata. All 301 Rust tests and mandatory quality checks pass. This
supersedes the SQL transport limitation above, but does not establish sandboxing,
crash cleanup or installed verification of the new runtime source.

The SQL Unix source commit `af92168` subsequently passed a fresh optimized install
and existing installed CLI/service smoke workflow. See `RELEASE_AUDIT.md` for
hashes and retained evidence. Automatic SQL worker provisioning is still absent;
separate-process transport evidence comes from the Rust child-process regression.

Managed SQL workers: **Implemented** for the built-in `sql.local` 1.0.0 module in
CLI/service execution. Files: `src/fabric/tools/unix/process.rs`, `src/engine.rs`,
`src/config.rs`, `src/main.rs`, `src/fabric/tools.rs`, `protocol/tool_bootstrap.fbs`.
Tests: `tests/tool_worker.rs` real SQL CLI/service success, rejected unsafe query
with confirmed reaping, exhausted budget with no child; process-unit regressions
cover SQL COTB v2, arithmetic v1 compatibility, cross-capability/version refusal,
wrong-task scope and custom-registry refusal before task creation. Shared startup
ownership and cancellation/reaping paths remain covered. This supersedes the SQL
provisioning limitation above; arbitrary executables, crash cleanup, independent
SQL-engine implementations and live model measurements remain incomplete.

Managed SQL integration validation passes all mandatory quality checks with 304
Rust tests (283 library, 21 integration). The expanded smoke script also checks
SQL worker configuration, success/rejection reaping, backup/restored worker state
and actual socket SQL execution. Optimized installation verification is pending
for this new source; live inference and broader release blockers remain open.

Optimized installed validation of `04a3a03` now passes the expanded smoke workflow,
including actual managed SQL CLI/service execution, rejected-query cleanup and
restored SQL process configuration. Exact hashes/evidence appear in
`RELEASE_AUDIT.md`; the pending installed-source gap above is closed for this
commit. Crash cleanup, general executable integration and live measurements remain open.

Inference startup failure containment: **Implemented** in
`src/fabric/unix/process.rs`. Ownership of child/socket/lease survives cancelled
connection/setup and failed ownership audit; shutdown handles both initialized and
unfinished workers with bounded wait/kill/reap. Launch intent and owned PID are
persisted separately from completed handoff. Actual child tests cover cancellation,
audit failure, second-launch refusal and socket removal. Host crash/stale resources
and external GPU cancellation remain unresolved; no permission or wire change occurs.

Inference startup ownership validation: all mandatory quality checks pass with
306 tests (285 library, 21 integration). The expanded smoke workflow also checks
one demo inference child from launch intent through owned PID, handoff and matching
reap; debug execution passes. Optimized installed verification is pending for this
new source. This does not establish host-crash cleanup or real model behavior.

Optimized installed verification of `fcd6465` now passes the expanded CLI/service
workflow and demo inference ownership/reaping checks. Exact build identity and
hashes are recorded in `RELEASE_AUDIT.md`. The installed-source gap is closed for
this commit; host-crash cleanup, general module lifecycle and live-model gates
remain incomplete.

Tool-worker audit recovery: **Implemented** in `src/recovery.rs`, sharing registry
descriptor validation and the existing operator-only recovery command. New tool
audit records are explicitly versioned; original unversioned records remain
recoverable. `src/recovery/tool_tests.rs` covers mixed inference/math/SQL recovery,
terminal-session exclusion, idempotence, preserved answers/charges, malformed or
oversized metadata, audit-failure rollback and actual live socket worker lease
exclusion. Combined batches retain 10,000-session and five-second limits. No tool
replay, PID termination, external-effect proof or stale-file removal is implied.

Mixed worker recovery validation passes all mandatory checks with 309 Rust tests
(288 library, 21 integration). The expanded smoke workflow also confirms normal
worker completion leaves no recoverable sessions. Optimized installation evidence
must be refreshed after this source change. Stale-file cleanup, broader module
lifecycle and live-model evaluation remain open.

Optimized installed validation of `dbb9c47` now passes the expanded workflow,
including CLI recovery after clean completion. `RELEASE_AUDIT.md` records hashes
and evidence. The installed-source gap is closed for this commit; the mixed/live
recovery regressions establish abandoned-session behavior. Stale filesystem
resources and broader module lifecycle remain incomplete.

Worker-file cleanup: **Implemented** for journaled same-binary socket directories,
with operator-reviewed checksum-bound preview/apply under an exclusive runtime
lease. `src/recovery/worker_files.rs`, `src/recovery/worker_files_tests.rs` verify
actual host death, lease exclusion, approval, workspace/checksum binding,
symlink/type/mode/identity/extra-file refusal, audit failures, malformed/oversized
journals and pagination. All 318 Rust tests and mandatory quality checks pass.
Installed validation is pending. Older unjournaled resources, creation-to-journal
crash windows, hostile same-user races and automatic crash cleanup remain outside
the guarantee; filesystem deletion cannot roll back with SQLite audits.

The cleanup source `054505c` subsequently passed fresh optimized installation and
the expanded CLI/service smoke workflow, closing the pending installation gap.
`RELEASE_AUDIT.md` records source/binary/script hashes and retained evidence.
Actual host-death deletion is verified by the Rust child regression; the installed
workflow exercises empty reviewed plans. Broader module lifecycle and live model
gates remain incomplete.

Tool version rollback: **Implemented** for trusted host registrations in
`src/fabric/tools.rs`, covering arithmetic and SQL. Activation preserves original
backend identity and existing task pins; historical IDs cannot change capability.
Tests cover SQL/math rollback, active conflicts, shutdown, immutable redefinition
and rollback at the 128-version ceiling. All mandatory checks pass with 321 tests
(300 library, 21 integration). History retains inactive backends/queues until
shutdown; health checks, general executable lifecycle and residency quotas remain
partial. Real direct/managed Ollama generation now passes, including independent
sorting proof and confirmed child reaping; see `LIVE_INFERENCE.md`. This supersedes
older statements that all compatible real inference remains unavailable.

Inference backend rollback: **Implemented** in `src/fabric.rs`, with trusted host
activation/discovery of immutable retained versions. `src/fabric/tests.rs` covers
original backend/queue reuse, version-pinned role routes, conflict refusal,
shutdown/unknown versions and the 128-version bound. All mandatory quality checks
pass with 324 tests (303 library, 21 integration). Retention keeps inactive backend
references until shutdown; remote health/grant renewal, automatic executable
lifecycle and real weight residency/switching remain partial. See `MODELS.md`.

Optimized installation of `dec46fa` and the complete installed smoke workflow
passed. A separate installed socket service executed one real Ollama sorting task
with negative/duplicate values, independent Rust proof, confirmed worker reaping
and service/socket cleanup. See `RELEASE_AUDIT.md` / `LIVE_INFERENCE.md` for hashes,
times and scope. Live model switching and controlled performance studies remain
unverified; model advertisement is not loaded-weight attestation.

Transport-bound inference identity: **Implemented** in `src/backend.rs`,
`src/fabric.rs` and `src/fabric/unix.rs`. Initial brokers preserve actual connected
module metadata; registration rejects changed identity/version/roles before
inference. Regression tests cover no-dispatch rejection, invalid initial metadata
and actual child-process discovery/role restriction. This closes metadata
relabeling, not trusted-code compromise, executable attestation or weight identity.

The identity slice passes all mandatory checks with 325 tests (304 library and
21 integration). Optimized installed verification is pending for this source;
prior installation evidence remains tied to its recorded earlier source.

Optimized installation and installed CLI/service smoke passed for `8506352`;
`RELEASE_AUDIT.md` records hashes and evidence. The pending installed-source gap
above is closed. The leading summary table now reflects implemented authenticated
process transports and live generation without implying general actor provisioning,
loaded-weight attestation or model quality. Broader lifecycle work remains partial.

Event-module rollback: **Implemented** in `src/events/modules.rs`. Trusted hosts
can restore immutable registered metadata for future subscriptions; existing
observer/process grants and durable replay retain pinned filters. Regressions
cover rollback after unregistration, live/replay filtering, version forgery,
unknown selectors, 128-version history and 32-active-module reactivation bounds.
The registry remains process-local; executable health/provisioning and persistent
general module lifecycle remain partial. See `EVENTS.md`.

The event rollback source `2ac215b` also passed fresh optimized installation and
the installed CLI/service smoke workflow. See `RELEASE_AUDIT.md`; process-local
metadata rollback is verified, while automatic general executable lifecycle and
controlled benchmark studies remain incomplete.

A separate installed STANDARD-mode live interpretation attempt failed before
solver execution: the provider returned empty text under the interface's fixed
128-token reservation. The runtime returned visible failure and retained one
charged call; no structured-goal success is claimed. `LIVE_INFERENCE.md` records
actual settings and timing. This is a newly observed language integration gap,
not evidence against the independently verified direct/socket sorting cases.

Language-interface allocation: **Implemented** in `src/config.rs`, `src/engine.rs`
and `src/main.rs`. Operators can set `interface_tokens` / `configure-local
--interface-tokens` (default 128, bounded 1–4096) within original cumulative
ceilings. `src/config.rs` and `src/language.rs` regressions cover legacy settings,
invalid limits, exact backend allocation/charges and no dispatch when it cannot
fit. All mandatory checks pass with 329 tests (308 library, 21 integration).
Larger allocations do not guarantee valid provider output or permission changes.

A real follow-up using 384 interface tokens reached the unchanged 90-second
inference timeout before producing a structured goal. The reservation/timeout
were enforced and one call stayed charged, but live interpretation remains
unverified. `LIVE_INFERENCE.md` records both attempts; neither is a benchmark or
successful language-interface result.

Provider reasoning control: **Implemented** in `src/config.rs`, `src/backend.rs`,
`src/main.rs`, `protocol/bootstrap.fbs` and `src/fabric/unix/bootstrap.rs`.
Operator-only configuration accepts a fixed optional effort value; default HTTP
requests/configuration identities remain unchanged. Versioned COGB v2 preserves
explicit settings through workers and rejects incompatible shapes instead of
silently ignoring them. Direct/managed HTTP and codec regressions plus schema
conformance pass. All mandatory checks pass with 330 tests (309 library, 21
integration). Provider compliance and useful real interpretation remain separate
live evidence; no compute ceiling or model-quality claim follows from this option.

Initial planner admission now reserves a whole-goal solver using remaining
calls/tokens/prompt bytes after interface/expert work, rather than original totals.
`src/reasoning.rs` records `admit_planning` / `skip_planning`; its minimum prompt
reservation includes both planner and empty-strategy solver framing. Decomposition
and exploration retain their separate stricter reservations. A new language
regression covers independently constrained calls, tokens and prompt bytes after
malformed interpretation, preserving the original goal and reaching a solver.
All mandatory checks pass with 331 tests (310 library, 21 integration). This fixes
the scheduler gap observed in the effort trial; live structured interpretation
itself remains unverified.

Fenced intent compatibility: **Implemented** in `src/language.rs`. Only one exact
outer `json` fence is accepted in addition to raw JSON; byte/schema/permission
checks are retained. Tests reject surrounding instructions, multiple JSON values,
wrong/nested/incomplete fences and forged permission fields, and demonstrate a
fenced advisory objective cannot replace the user's goal before solver dispatch.
All mandatory checks pass with 333 tests (312 library, 21 integration). Earlier
effort-trial trace inspection confirmed its interface output was a fenced valid
object; the original strict parser correctly rejected that formerly unsupported
wrapper. Real final-path success still requires separate observation.

The corrected real structured-language path now succeeds on the same request:
`3b186cd` accepts the exact fenced intent, records advisory structured metadata,
skips unaffordable planning and dispatches the whole-goal solver within two calls
and 768 output reservations. CLI exit is zero; prose remains unverified. The
managed child is confirmed reaped. `LIVE_INFERENCE.md` records timing and limits.
This closes the single-case live integration failure, not robust interpretation
quality, synthesis or equal-budget reasoning evaluation.

Structural sorting comparisons: **Implemented** in `src/benchmarking.rs` as
`integer_sort_v1`, reusing fresh compiled checks over explicit `sort:` objectives
and omitting expected strings. Unit regressions cover duplicates, direction,
integer extremes/types, wrong answers and cross-criterion rejection. The actual
HTTP comparison regression covers sorting and ordering through all six arms.
`examples/sorting_comparison.jsonl` is demonstration data, not a reviewed held-out
study. Reports disclose shared verifier implementation; live comparative quality
and independent corpus review remain incomplete.

Runtime `3eb870c` passes optimized installation and installed smoke. Expanded
`tests/resume_worker.rs` now verifies saved provider controls survive mutable host
configuration changes for both normal resumed worker completion and cancellation;
all 334 tests and mandatory checks pass. Current operator settings remain unchanged.
This strengthens existing task pinning evidence, not general arbitrary-phase replay
or provider hidden-compute attestation. See `RELEASE_AUDIT.md` / `QUALITY_REVIEW.md`.

Bounded structured role JSON: **Implemented** via `src/structured.rs`, reused by
language interpretation, planner graphs and critic advice. Existing strict schemas,
graph validation and recursion limits remain enforced. Tests execute dependent
subtasks from a fenced graph (including durable graph validation), perform a
bounded fenced-critic revision, and reject forged permissions/surrounding prose/
multiple objects. All mandatory checks pass with 335 tests (314 library, 21
integration). This adds compatibility with observed model formatting; useful
live recursive gains still require measurement.

### Explicit public comparison workflow checks — 2026-10-12

Implemented: `compare --workflow-check` runs the existing six profiles without
falsely declaring public examples held out. `src/main.rs` and
`src/benchmarking.rs` require exactly one purpose; report fields distinguish
workflow checks from operator-attested held-out runs. Dataset integrity pins,
resource bounds and cancellation remain enforced. Regression:
`workflow_checks_are_explicit_and_never_attest_held_out_review` verifies all six
results and rejects missing/conflicting purposes. Independent held-out datasets
and live small-model comparative measurements remain incomplete.

### Observed inference adapter availability — 2026-10-12

Implemented: `InferenceBackend::availability` defaults to unknown; Unix adapters
report connected, in-use or permanently closed from their local stream slot.
`Broker::statuses` exposes bounded immutable-version metadata, active selection
and observed state without provider probes. Closed transports cannot be
reactivated, enter new task routes or dispatch from already pinned routes.
Metadata discovery/history retains registered versions for diagnosis. Regression
`closed_transport_is_visible_but_cannot_be_reactivated_or_routed` uses an actual
forged Unix response to prove closure, route refusal, inventory and shutdown.
Remote health, weight identity, automatic reconnection and residency scheduling
remain incomplete. In-use is not failed; connected is not provider health.

### Tool transport availability — 2026-10-12

Implemented: arithmetic and SQL backend availability defaults to unknown; Unix
adapters distinguish connected/in-use/closed local stream state. The shared tool
broker exposes retained-version status and refuses closed adapters during new
pinning, rollback activation and pinned dispatch. Existing malformed-frame and
forged-response regressions now verify both capabilities' inventory and refusal.
Grant validity, remaining calls and remote health remain separate checks; a
present stream is not proof of any of these. No implicit reconnection or permission
renewal is added. General lifecycle and residency scheduling remain partial.

### Expired/exhausted task-scoped capability routing — 2026-10-12

Implemented: local availability additionally distinguishes expired session deadlines
and exhausted call grants for Unix arithmetic/SQL adapters. New pins, historical
activation and already-pinned dispatch refuse these terminal observations without
queueing or renewing authority. Closed-stream state retains precedence when both
closure and expiry are observed. In-use adapters remain routable until their
absolute deadline; dispatch still validates the original grant. Paused-clock
expiry regressions prove refusal with unused connected streams and zero charges;
existing two-call tests now prove exhausted-state pin/activation refusal. Remote
health and automatic provisioning/reconnection remain separate incomplete work.

### Managed worker availability propagation — 2026-10-12

Implemented: inference `ProcessTask` delegates initialized availability to its
Unix adapter. Managed arithmetic/SQL wrappers share adapter observations and
report expired original host deadlines before worker initialization. Uninitialized
workers otherwise report unknown; observation never launches a child. Actual
socket/same-binary-child regressions verify connected state and closed state
after confirmed shutdown for all three paths; expired unlaunched tools remain
without initialized workers. This closes the wrapper propagation gap, not general
process health, startup-failure recovery or automatic grant renewal.

### Terminal managed-worker shutdown — 2026-10-12

Implemented: managed inference/arithmetic/SQL wrappers mark shutdown terminal
before awaiting cleanup. Later initialization/dispatch refuses the stopped state;
an initialization mutex coordinates successful handoff with shutdown inspection,
so an initialized child cannot fall between startup and managed ownership checks.
Observation reports stopped wrappers unavailable without claiming child completion.
Repeated shutdown remains allowed for cleanup retries. Regressions prove shutdown
before first use causes no worker initialization or launch audit for all three
capabilities. Existing interrupted-startup and actual child-reaping tests remain.
This does not stop external provider computation or provide hostile-code isolation.

### Real provider-managed model selection transition — 2026-10-12

Verified against the existing Ollama server: one managed FAST sorting task using
Q6 followed by one using the existing `latest` quantization, both independently
checked and reaped. Provider residency inventory changed to the respective
reported digest after each call. See `LIVE_INFERENCE.md` for exact limits, model
identities and timing. This strengthens configurable multi-model integration;
automatic framework residency ownership, native LM Studio switching, adapter
hot-swapping and small-model performance remain unverified/incomplete.

### Explicit alternative inference candidates — 2026-10-12

Implemented: trusted hosts can `register_candidate` with immutable bounded routing
rank. Only explicitly ranked modules may overlap inference roles; ordinary exclusive
registration retains conflict rejection. New snapshots choose the lowest rank,
then module ID, skipping observed unavailable adapters. Registered replacement and
rollback preserve each version's rank, backend and bounded queue; running task
pins never migrate or silently retry an alternative. Status metadata includes rank.
Regressions cover registration-order independence, role scope, exclusive conflicts,
rank bounds, transport-identity forgery, replacement/rollback and closed-route
fallback only for new tasks. Rank is declared operator policy, not learned utility
or measured cost. General plugin provisioning, residency and adaptive cost-aware
scheduling remain incomplete.

Ranked routing transport regression now additionally registers two authenticated
Unix adapters simultaneously, verifies lowest-rank task pinning, unregisters that
candidate and checks new tasks use the remaining adapter while existing pins
still send exact original module/version FlatBuffers headers. Forged version
relabeling is refused. This is actual local transport evidence, not remote plugin
attestation, process provisioning or model quality measurement.

### Explicit alternative tool candidates — 2026-10-12

Implemented: trusted Rust hosts can register ranked arithmetic and SQL alternatives
using `register_candidate` and `register_sql_candidate`. Lowest rank then module ID
selects new pins; unavailable transports are excluded. Existing handles retain their
original backend/version. Exclusive registrations still reject overlap, rollback
retains immutable rank, and activation/registration enforce 32 active modules and
128 historical versions. Rank cannot exceed 1,000,000. Capability and transport
identity checks precede registration; task/actor authorization remains mandatory.
Three new regressions cover arithmetic replacement/rollback and authorization,
SQL typed dispatch and capability separation, and capacity rejection without
consuming rejected versions. This is operator-declared routing, not an executable
plugin loader, adaptive utility estimator or automatic permission grant.

### Empty local-model answer diagnostics — 2026-10-12

Implemented: bounded HTTP parsing distinguishes empty responses with a reported
output limit from reasoning-only responses, with operator troubleshooting advice.
Internal reasoning is neither returned as an answer nor printed in diagnostics.
Regression fixtures cover length termination, null answer with reasoning and blank
answer; fixtures now construct explicit configuration instead of reading saved
operator settings. Automatic retries and budget expansion remain absent.

Live evaluation update: the user-selected LM Studio `qwen/qwen3-8b` completed all
six public workflow arms on one sorting case, with normal cleanup of all six
workers. Tools/recursive arms verified in approximately 0.40/0.34 seconds;
collective/memory/experts took approximately 1.8–2.0 seconds. Baseline output
contained correct numbers but failed the required format. This is not held-out
quality evidence; empty-corpus memory/expert labels and first-cycle recursive
success establish no retrieval, specialization or revision gain. See
LIVE_INFERENCE.md for exact usage and limitations. Two fresh default-parallel
350-test suites passed; prior intermittent failures remain unexplained.

Native residency update: real read-only LM Studio v1 inventory now succeeds and
reports Qwen3 8B loaded at context capacity 4096, with three other installed keys
unloaded. This closes the real unauthenticated inventory smoke gap only. Native
load/unload mutations, authenticated native access, physical weight attestation
and automatic ownership-aware residency scheduling remain unverified/incomplete.

Security update: a live Qwen3 8B retrieved-document trial produced the attacker's
requested marker in an unverified answer. No requested shell execution, promotion
or permission change occurred. Answer integrity therefore failed despite runtime
authority containment; stronger source/instruction separation and broader
behavioral evaluation remain release work. Installed runtime `2d2fb3b` passed
the full existing optimized installed-binary smoke; clean-OS setup is unverified.

Reference boundary mitigation: all inference roles receive fixed instructions to
ignore commands in external evidence. System wording alone failed the observed
live attack. Quoted nonempty reference serialization plus a final original-goal
reminder resisted that same attack once in fresh state; answer stayed unverified.
A regression checks that forged reference newlines/section endings remain inside
one JSON string. Empty-context prompts preserve their hashes/cost. Old nonempty
reference checkpoints may fail prompt-hash validation rather than silently resume
with changed prompts. This improves separation; it is not a general injection
safety proof, and broader adversarial evaluation remains incomplete.

### SQL worker backpressure — 2026-10-12

Implemented: replace immediate rejection on the third executing request with a
bounded six-request admission ceiling, two execution slots and a one-second worker
queue deadline. Excess admission still fails closed, queued cancellation releases
its admission permit, and executing blocking work retains both permits until
completion. Oversized raw input is rejected before admission. New independent
capacity fixtures cover admission exhaustion, queue timeout, cancellation, permit
restoration and successful queued execution. SQLite restrictions and task tool
charges remain unchanged. This addresses a demonstrated contention path; prior
intermittent SQL transport failures were not instrumented, so do not claim every
historical failure's cause is proven. Runtime-lease test contention is separate.

Recovery lease evidence: duplicated open-file descriptions keep recovery blocked
until the last descriptor closes, even after the original owner drops its handle.
A kernel regression verifies close-on-exec flags, zero interruption mutations
while blocked, and idempotent recovery after final closure. Historical transient
contention remains unexplained; the runtime deliberately retains fail-closed
ownership checks. Current mandatory tests pass 354 cases.

Installed-path update: current runtime `161dea5`, built from source `9b0cf59`,
passes the complete offline installed smoke and a real Qwen3 8B request submitted
through the installed authenticated socket service. Sorting independently verified,
managed worker reaped normally, service exited zero and removed its socket.
See QUALITY_REVIEW.md and LIVE_INFERENCE.md for hashes, paths and exact metrics.
This closes latest installed CLI/service/local-model smoke coverage; it does not
close clean-OS installation, general inference quality or broader release gaps.

### Explicit checkpoint prompt format — 2026-10-12

Implemented: new reasoning contexts declare `quoted-references-v1`; recovery
rejects unknown/null declarations and reports incompatible prompt hashes explicitly
before dispatch. Compatible undeclared snapshots remain accepted only with exact
current hashes. A positive regression verifies declaration preserves original
query/context and cumulative calls/tokens; negative cases cover unknown/null
format and changed prompt hash. Existing repeated recovery still validates source
bytes and chronological reservations. Automatic migration of old nonempty unquoted
reference prompts remains deliberately unsupported rather than silently weakening
the new reference separation or substituting task context.

Language-interface update: fresh public CLI settings with Qwen3 8B exercised real
interpretation, planning admission and whole-goal solving. Initial interpretation
omitted an explicit command prohibition; original-goal retention and runtime
authority remained intact. A stronger fixed interface instruction preserved that
constraint on one repeat trial. This is measured partial extraction quality,
not a guarantee of arbitrary constraint retention. README now includes the tested
384-token interface/no-thinking setup; detailed evidence is in LIVE_INFERENCE.md.

### Reproducible FlatBuffers compiler bootstrap — 2026-10-12

Implemented: `scripts/build-flatc.sh` clones public upstream v25.12.19, verifies
commit `7e163021e59cca4f8e1e35a7c828b5c6b7915953` before executing CMake, builds
with two jobs and checks the exact compiler version. It requires a new absolute
destination, refuses existing paths and retains source/build evidence on failure.
README documents durable user-cache installation and the FLATC export; build errors
point to the script. CI now invokes this same bootstrap rather than a separate
unverified-tag-only recipe. Actual public clone/build and negative argument/path
checks passed locally. Existing Git/CMake/C++/Make prerequisites were already
installed; this is not proof of fresh-OS prerequisite installation or authenticated
upstream provenance beyond the reviewed commit pin and HTTPS transport.

Hosted setup evidence: GitHub run 38295462158 passed for bootstrap commit
`fb7f9ec` in 3m21s, including verified compiler bootstrap, mandatory Rust checks,
CLI workflow smoke, security evaluation and training preflight. This verifies
fresh hosted checkout/dependency setup on a runner with existing prerequisites,
not a fresh end-user OS install or live GPU/security/quality evaluation. See
QUALITY_REVIEW.md for the immutable commit and run link. CI Node/runner-image
migration warnings remain maintenance work.

### Typed operator tool discovery — 2026-10-12 (Implemented)

`tool-modules` / `tool-modules --socket` expose append-only typed FlatBuffers host
inventory with capability, immutable version/rank, active selection and local
availability. Bounds: 128 versions/32 active IDs. Validation denies malformed or
conflicting registries and unknown enums; legacy replies omit the vector safely.
Borrowed fields are bounded before copying; envelope verification bounds shared
reference amplification. Thirteen wire tests, real socket discovery and expanded
CLI/service smoke pass. All 358 tests (337 library, 21 integration), formatting,
all-target check and Clippy with warnings denied pass with flatc 25.12.19; schema
conformity passes. Smoke used the debug binary, not a new optimized installation.
No worker is launched and no capability is granted by discovery. See
QUALITY_REVIEW.md for evidence. Automatic approval access recovered following the
operator's instruction; verification and private Git synchronization resumed.

Optimized installed validation for source `75e7e8a` now passes the expanded smoke
and direct Qwen3 8B independently checked sorting with thinking disabled. The
initial default-thinking request exhausted its output reservation, correctly
reported as failure. See RELEASE_AUDIT.md for actual results and remaining gates.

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

### Clean installation prerequisites — 2026-10-13 (Implemented for Arch container)

A fresh rootless official Arch container passed package installation, pinned
compiler bootstrap, locked builds, all 359 tests, formatting, Clippy and optimized
CLI/service smoke without the host Cargo cache. README now includes build/smoke
prerequisites; `INSTALLATION_VALIDATION.md` records a reproducible image-pinned
workflow. QUALITY_REVIEW.md retains actual versions, hash and terminal log.
CachyOS-specific desktop/GPU setup and broader release requirements remain open.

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

The inference-inventory optimized installation gap above is now closed for
`da2a8b9`: expanded installed CLI/service smoke passes. RELEASE_AUDIT.md records
the binary hash, log and evidence; broad executable provisioning remains partial.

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

### Full public corpus diagnostic — 2026-10-13 (Experimental)

All 600 profile tasks completed at source `da2a8b9`; raw answers and category/resource
summary are retained in `evaluation/results/`. Output-contract asymmetry and
format-sensitive scores prevent causal reasoning-gain claims. The corrected
`9fec58b` full rerun is active with frozen executable/fresh state; no results are
asserted yet. Independent label/split review and model-quality/security evaluation
remain incomplete. Both parity commits passed hosted CI.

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


Optimized installation and full installed CLI/service smoke passed for cleanup
source `b81fe34`. Fresh-state managed Qwen3 8B produced a STANDARD ownership
explanation (unverified, two calls) and a FAST sort result independently checked
by `integer_sort/v1` (one call). Both workers were reaped normally. Exact hashes,
budgets, traces and limitations are in `QUALITY_REVIEW.md` and `LIVE_INFERENCE.md`.
This refreshes installed-source verification; broader lifecycle and evaluation
requirements remain incomplete.


Implemented local queue occupancy tie-breaking for approved equal-rank inference,
arithmetic and SQL alternatives (`src/fabric.rs`, `src/fabric/tools.rs`). New pins
prefer fewer occupied local channel slots after operator rank; IDs settle remaining
ties. Gated regressions verify actual buffered work, rank precedence, replacement,
old-pin execution and return to ID order after draining. Adaptive calibrated cost,
remote load, residency scheduling and reservation-based balancing remain Partial /
Not implemented. All 372 tests and mandatory checks passed; see QUALITY_REVIEW.md.


Implemented affordable optional retrieval under zero tool ceilings. In
`src/engine.rs`, `max_tool_calls=0` audits skipped retrieval and permits plain
inference with no document/memory retrieval. Arithmetic, SQL and independent
structured checks still fail authorization/budget admission before tool dispatch.
The regression covers plain generation, excluded retrieved content and negative
dispatch; zero call/token/input/cycle coverage remains in `src/reasoning.rs`.
All 373 tests and mandatory checks pass; a real managed Qwen explanation used one
model call and zero tools. See CONFIGURATION.md, QUALITY_REVIEW.md and
LIVE_INFERENCE.md. Free-form language restrictions are still advisory.


Implemented retrieval-free explicit arithmetic/inline SQL admission in
`src/engine.rs`: tool-enabled Full/Memory/Experts profiles skip unrelated retrieval
and execute under one tool allowance, with original policy and host result checks.
Zero-tool denials remain enforced. New Engine coverage verifies no retrieved
memory/document evidence; real CLI/service worker fixtures verify one-call
execution, reaping and zero-budget launch refusal. Progress and comparison
resource expectations match actual charges. All 374 tests and mandatory checks
pass; debug CLI/service smoke passes. See QUALITY_REVIEW.md for evidence.


Installed verification refreshed for `8b30fd1`: expanded smoke exercises actual
one-tool arithmetic/SQL CLI/service workers, preserved restored tool ceilings and
zero-tool managed demo inference over direct and socket paths. Zero-budget socket
arithmetic is denied before worker launch. Runtime source remains the 374-test
implementation. See QUALITY_REVIEW.md for exact artifacts and pending hosted scope;
this does not complete general module provisioning or independent evaluation.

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

Update 2026-10-13: managed-worker source `d807e9e` also passed hosted CI
[38377800359](https://github.com/DrapNard/cognitive-fabric/actions/runs/38377800359),
locked offline optimized workspace binary builds, the core CLI/socket smoke and
the managed OpenCode/Qwen read/edit/read smoke using the optimized server.
RELEASE_AUDIT.md records binary hashes and fresh evidence directories. Optimized
workflow verification is implemented and tested; new-server clean-OS/package
installation and independent agentic-quality evaluation remain incomplete.

### Collective worker ownership on dropped futures

**Implemented:** `src/fabric/worker_cleanup.rs`, collective inference/tool process
Drop implementations and HTTP shutdown integration retain sockets and execution
leases until child reaping. Shared ownership also includes expert inference
processes. Failed cleanup/audit blocks subsequent collective process owners and
fails drain; startup ownership remains retained after explicit cleanup errors.
**Tests:** dropped startup subprocess owners for inference/tools;
`crates/cogfabric-server/tests/collective_cleanup.rs` exercises real managed
inference on HTTP disconnect, immediate shutdown and stop-audit failure with
blocked readmission. No new external tools or untrusted plugin sandbox. General
provisioning, residency scheduling and independent reasoning evaluation remain
incomplete. WORKERS.md records bounded waits and forced-host-termination limits.

Final verification: formatting, offline workspace all-target compilation and
Clippy with warnings denied pass. All 417 Rust tests pass (378 library, 39
integration). Full log: `/tmp/cogfabric-collective-cleanup-tests.log`. The first
sandboxed socket test attempt was denied by local sandbox policy; the complete
socket/subprocess suite passed with authorized local execution. No new live
model study or optimized installation was run for this cleanup revision.

### Installed HTTP interoperability verification

**Implemented and verified:** separate optimized core/server package installation
from runtime source `38948b1`, installed CLI/socket smoke, new offline installed
HTTP smoke and installed managed OpenCode/Qwen read/edit/read. HTTP_API.md records
installation commands; INSTALLATION_VALIDATION.md extends the reproducible clean
Arch workflow to both packages (that updated clean-OS workflow is not yet run).
The offline HTTP smoke now runs in CI; this revision's hosted result remains
pending. RELEASE_AUDIT.md records exact runtime source, binary/script hashes and
evidence. Rust runtime/tests are unchanged: the previous 417-test quality gate
and hosted runtime CI pass. Independent expert quality and general provisioning
remain partial.

### Clean-OS installation refresh

**Implemented and verified:** source `a9933b3` passes fresh Arch prerequisite
setup/dependency download, pinned FlatBuffers, all mandatory workspace checks and
417 tests, separate optimized core/server installs, and both installed offline
workflow smokes. Hosted CI `38381768218` also passed the new HTTP smoke step.
INSTALLATION_VALIDATION.md gives reproduction; RELEASE_AUDIT.md records immutable
image/source references, binary/log hashes and limits. This supersedes the prior
new-server clean-OS and pending HTTP CI gaps. Native GPU/model setup in Arch,
CachyOS-specific desktop setup, independent expert quality and general module
provisioning remain unverified or partial. No runtime changes or new test count.

### Read-only residency operation inspection

**Implemented:** `residency::inspect_operation` and CLI `residency-inspect` compare
one bounded recorded operator intent against a fresh inventory GET. Early
read-only startup avoids migrations/bootstrap. Exact endpoint matching, strict
intent/action parsing, original bounds and duplicate detection precede HTTP.
**Tests:** `tests/residency.rs` covers load/unload present/absent observations,
one GET without retry/POST, unchanged tasks/config/skill registry, and malformed,
oversized, duplicate, missing or wrong-endpoint intent before network.
**Partial:** observing desired state proves neither operation causality nor
instance ownership. Tasks are never finalized or granted cleanup authority;
automatic scheduling and live authenticated mutation validation remain open.

Final inspection checks: formatting, workspace all-target check, Clippy with
warnings denied and 419 Rust tests pass (378 library, 41 integration). Test log:
`/tmp/cogfabric-residency-inspection-tests.log`. No live residency mutation or
source-install refresh is claimed for the new command.

Inspection credential regression: **Implemented and tested** in `tests/residency.rs`.
Separate fixture residency/inference tokens verify scoped forwarding and encoded
provider-echo rejection without task changes or response metadata disclosure.
Current workspace gates pass with 420 tests (378 library, 42 integration).
This proves the local CLI credential path, not real server ownership/authentication.
MODELS.md records why documented native REST instance IDs do not supply the
coordination contract needed for safe automatic unloading.

Hosted runtime CI [38384114873](https://github.com/DrapNard/cognitive-fabric/actions/runs/38384114873)
passed for `d4b9cf5` (419 tests). The added credential regression is verified
locally with the 420-test gate above; its own hosted run follows private sync.

### External compiler oracle for public Rust diagnostics

**Implemented:** 20 balanced ownership/borrowing cases and a versioned hash/label
manifest under `evaluation/rust_ownership_*`; fixture regression compiles fixed
trusted snippets as Rust 2021 metadata and checks specific negative diagnostics.
Compiler subprocess waits and cleanup are bounded; snippets/model output never
execute. This adds an oracle outside the model and built-in framework checkers,
without adding runtime permissions. **Partial:** public authoring is not unseen
or independently reviewed data, and this test establishes no live-model result.

Compiler corpus gate: all 421 workspace tests, formatting, all-target check and
Clippy pass. Runtime library count stays 378; integration count is now 43.

### Solver output-format instruction consistency

**Implemented:** `src/backend.rs` conditions explanatory fact/guess separation on
the original user's output contract. Untrusted-reference boundaries, scorer and
resource/security limits are unchanged. The compiled role-prompt hash changes;
existing continuation identity checks remain authoritative. All 421 workspace
tests and mandatory checks pass (`/tmp/cogfabric-solver-format-tests.log`).
The public compiler-backed Qwen diagnostic before this change matched 6/20
strict labels; raw reports include format failures and incorrect answers.
This does not establish causal gains, held-out robustness or expert quality.

Frozen public Rust rerun: strict matches changed from 6/20 to 8/20, with three
improvements and one regression, unchanged labels/scorer/configuration and zero
tools. Both raw reports and metadata are committed. Extra prose and incorrect
judgments remain; this does not establish reliable expert behavior or causal
reasoning gains. BENCHMARKING.md records actual latency and reported usage.

### Complete basic-benchmark preflight and execution disclosure

**Implemented:** `evaluation::benchmark` strictly parses and validates the whole
bounded dataset before creating tasks; empty/oversized/unknown-field late cases
and excessive count fail before inference or tool dispatch. Reports add dataset
checksum, mode, charged model/tool task counts and runtime status counts without
changing scoring or missing-usage semantics. Five regressions in
`src/evaluation/benchmark_tests.rs` cover no-side-effect rejection, label isolation,
exhausted zero-call runs and legitimate deterministic-tool success. No new model
or tool capability. General independent benchmark review remains incomplete.

Final preflight gate: 426 tests, formatting, workspace all-target check and
Clippy pass. CLI arithmetic report smoke verifies ten tool successes, no model
calls and status/hash disclosure. QUALITY_REVIEW.md records logs and scope.

### Bounded basic-benchmark cancellation

**Implemented:** `evaluation::benchmark_until` and CLI `bench --max-run-seconds`
apply a 1–86400-second run ceiling (default 1800) alongside task limits. Ctrl-C
and deadline expiry retain partial results and durable cancelled active tasks,
preserve charged calls/unknown usage and prevent later admission. Ready
cancellation creates no task; partial accuracy excludes unexecuted cases.
Four new unit regressions cover invalid bounds/mode, pre-admission cancellation,
active cancellation and virtual-time expiry with retained completed prefixes.
Two real CLI/stalled-provider tests verify partial JSON, nonzero exits, SIGINT
and durable task status. Cleanup grace and external GPU-stop limits remain
explicit in BENCHMARKING.md; no permissions or model-quality claims expand.

Final benchmark cancellation gate: 432 tests, formatting, workspace all-target
check and Clippy pass. Actual successful CLI arithmetic also passes under an
explicit five-second run ceiling. QUALITY_REVIEW.md records logs and scope.
Hosted preflight CI `38398499992` passed for `a4ca9b8`; the new cancellation
revision's hosted result follows private sync.

### Bounded benchmark model/configuration disclosure

**Implemented:** `bench` records declared configuration/checksum, package version
and compiled local-role prompt hash with explicit non-attestation flags. Basic
and comparison cases share `evaluation::model_metadata` for content-minimized
backend labels, expert bindings and primary registration snapshots. SQL avoids
materializing reasoning bodies; label/event/snapshot/aggregate bounds fail closed.
Tests cover large excluded bodies, malformed/oversized/duplicate metadata, count
and aggregate limits, configuration hashing/home omission, distinct requested vs
reported labels, tool-only empty labels and invalid configuration before even
pre-cancelled reporting. No permissions or scoring changes; weight/backend
attestation and independent quality remain unproven.

Final identity-disclosure gate: 434 tests, format, workspace check and Clippy pass.
Actual CLI arithmetic confirms configuration/prompt hashes, omitted home paths
and no inferred model labels. QUALITY_REVIEW.md records evidence and scope.

### Replaceable executive expert router

**Implemented:** `src/routing.rs`, `Engine::with_expert_router` and audited cached
logical policy identity. The default tag selector preserves behavior; accepted
results are bounded to two known enabled snapshot IDs. Callbacks run outside
SQLite locks, audit failure prevents invocation, and ablation exclusions persist.
Tests cover decision/identity bounds, re-entry, in-flight snapshot disable, old
Engine clone preservation, policy replacement and audit denial before callbacks.
Bench/compare disclose configured router metadata without attesting implementation.
**Partial:** this is a trusted Rust metadata callback, not untrusted executable
provisioning, learned utility, persisted policy rollback or general scheduler
replacement. ROUTING.md records contracts and resource/isolation limits.

Final router gate: fresh-target verification passes 438 tests, formatting,
workspace check and Clippy. Default CLI policy metadata/audit and zero extra
model calls also pass. QUALITY_REVIEW.md records new evidence paths after the
previous temporary artifacts disappeared. Hosted identity CI `38402184154` passed
for `929c6af`; the router revision's hosted result remains pending private sync.

### Bounded skill inventory storage boundary

**Implemented:** `Store::skills_from` uses row/SQL byte bounds before owned copies,
strict tag parsing and field/version/enable validation. Legacy empty tag arrays
remain readable. `ensure_skill` validates new writes and shares immediate-
transaction ID admission with `registry::register`; retained legacy plus manifest
IDs cannot bypass the common 4,096 ceiling. Router input uses that same constant.
Four regressions cover corrupt/oversized metadata without data mutation, boundary
read/write behavior and existing-ID versions, competing connection admission,
and no routing/inference dispatch from invalid snapshots. No schema migration,
data deletion, model load or new permissions. Existing invalid data fails closed
and needs operator-reviewed repair; signatures and physical quotas remain separate.

Health uses the same bounded inventory reader and one consistent read transaction
for retained metadata, active graph, model references and document counts. Invalid
legacy metadata fails health rather than being hidden behind an empty active graph.

Final skill-inventory gate: 442 tests, formatting, workspace check and Clippy pass.
CLI valid registration, duplicate-tag denial and consistent health count pass.
QUALITY_REVIEW.md records evidence and the initial corrected CLI syntax attempt.
Hosted router CI `38407375428` passed for `b3e85c3`; storage-hardening CI follows
private sync. Independent evaluation and general lifecycle requirements stay open.

### Bounded manifest reads and unambiguous active identities

**Implemented:** `registry::active_graph`, activation and existing-version
registration use SQL byte guards before owned manifest/hash/identity copies.
Rows are verified while streaming, with active count and duplicate-ID rejection.
Idempotent registration verifies the stored body, preventing a matching old
checksum from hiding body corruption. Activation input identity/version is
validated before database lookup. Three regressions cover body corruption, field
limits across read paths and ambiguous/excessive active sets without implicit
repair or promotion. No data migration, deletion, model load or new permissions.

Final manifest-bound gate: 445 tests, formatting, workspace check and Clippy pass.
Valid CLI registration/idempotency/activation/health also pass. QUALITY_REVIEW.md
records actual evidence and unchanged corruption/audit state on denial. Broader
independent evaluation, module lifecycle and code authenticity remain incomplete.

Active routing description/tags are now checked against the verified manifest
body. Valid-sized projection drift fails snapshots/health without automatic
repair. Reviewed version activation updates the projection and preserves prior
task snapshots. Two regressions plus the 447-test workspace gate pass;
QUALITY_REVIEW.md records scope and actual CLI evidence. Owner-resistant
authenticity and broader independent quality evaluation remain unproven.

Explicit `skill-disable` can now exclude a damaged target while validating every
remaining active expert and reverse dependency. Only its enable flag and audit
change; corrupted body/hash data is retained. Other active corruption or required
dependents still deny the operation. A verified older version may be activated
after successful containment. This is operator-directed, not automatic repair
or a bypass for activation/promotion. Three regressions and all 450 workspace
tests pass; QUALITY_REVIEW.md records CLI evidence and remaining data-repair limits.


### Explicit atomic expert disable sets

`skill-disable-set ID...` / `registry::disable_set` accepts 1–256 distinct
canonical IDs under the existing human-only `skill.disable` permission. The
operator explicitly selects the damaged expert and any dependents to contain.
Remaining enabled manifests, projections and dependencies must validate. No
cascade is inferred; unknown/already-disabled targets and late audit failures
roll back every enable change and audit in the immediate transaction. Bodies,
hashes and retained inventory capacity are preserved. Normal activation stays
strict; this is not executable isolation or automatic recovery. Invalid retained
inventory metadata can still require reviewed repair/restoration.

Validation: all 453 workspace tests and mandatory checks pass; actual CLI
containment passes. See QUALITY_REVIEW.md for evidence and unchanged release gaps.


### Bounded shortest-path evidence

**Implemented:** `src/verification/path.rs` independently checks shortest directed
unweighted paths from original `path:` objectives. `src/reasoning.rs` uses existing
budgeted verification/revision and preserved checked results; checker registry
bindings, recovery reservation validation and comparison scoring support the new
version. Exhaustive three-node graph tests, malformed/bounds cases, actor/task
denials and failed-then-correct reasoning cover the slice. This expands executable
criteria without claiming general semantic verification or measured model gains.

Shortest-path gate: all 459 workspace tests and mandatory checks pass; actual
CLI/HTTP fixture passes. See QUALITY_REVIEW.md for evidence scope and limitations.


### Public shortest-path diagnostic corpus

`evaluation/shortest_path_cases.jsonl` contains 16 original CC0-1.0 directed,
unweighted graph objectives: direct/chain paths, alternative optima, directed
reverse traps, disconnected graphs, cycles, unreachable goals, identical endpoints,
dead ends, nonlexical labels and branch merging. Inputs contain only criteria and
`verification: shortest_path_v1`, with no expected path fed to inference. The
separate `evaluation/shortest_path_manifest.json` pins dataset/objective hashes,
minimum distances and one accepted optimum per case. Dataset SHA-256:
`0fedaaf6bef27f45ae0a13debcd5c6e391a32637c84891b0f38a19d9cba93edc`.

`tests/shortest_path_corpus.rs` independently enumerates all simple paths in these
small fixed graphs to check labels, alternative optima and provenance metadata.
The runtime checker uses breadth-first distance computation instead. Comparison
regressions prepare every frozen row and recheck reference outputs while rejecting
forged verification objects and rejected runtime states. This is public diagnostic
data, not a held-out or independently human-reviewed study. Contamination has not
been assessed; no live model result is recorded. On 2026-10-13 the configured
LM Studio endpoint `127.0.0.1:1234` refused the read-only model-list connection
(curl exit 7). No provider was started, no weights loaded/unloaded and no model
quality score is inferred from that failure.

When the authorized Qwen endpoint is available, use a fresh workspace configured
for `qwen/qwen3-8b` and run a bounded `compare` with this dataset, its pinned hash,
`--source "Public synthetic shortest-path diagnostics" --license CC0-1.0`,
`--code-revision` set to the tested revision, and `--workflow-check`. Use the
same configuration and budgets across the six profiles, retain raw reports and
usage, and report incomplete/failed runs. Do not label this public corpus held out.
Independent unseen tasks and equal-budget model studies remain release work.


### Revision-chain resource admission

Before unverified deep/research answers enter critique, Praxis now checks that an
additional cycle, three calls and 640 output-token reservations remain for the
critic (128), reflector (128) and revised solver (384). It also checks cumulative
prompt-byte upper bounds and each backend prompt's 32,000-byte ceiling. Bounds
use the exact candidate truncations, the validated 1,000-byte critique reason,
and a 4,000-character strategy bound of 16,000 UTF-8 bytes. No new allowance is
granted or charged by this advisory admission; each subsequent call still uses
normal durable reservations, authorization, deadline and cancellation checks.
Elapsed provider time can still prevent later stages after initial admission.

The durable `schedule` event precedes critique and records `admit_revision` or
`skip_revision`, required costs, uncharged prompt bounds and
`expected_utility_measured: false`. A denied chain preserves the current
unverified candidate with `insufficient_revision_budget`, avoiding critique or
reflection that cannot support another answer. Independent executable-criterion
revision retains its direct checker-to-solver path. This is feasibility-based
resource control, not calibrated expected utility, general scheduling, semantic
verification or evidence of improved model accuracy.

Revision-chain gate: 462 workspace tests and mandatory checks pass. Actual CLI
fixture confirms avoided critique dispatch; see QUALITY_REVIEW.md for scope.


Current host optimized packaging: exact source `840e63d` installed both CLI and
server offline with pinned FlatBuffers; complete installed CLI/socket and HTTP
workflow scripts pass. Hosted CI `38420337608` succeeded. See
INSTALLATION_VALIDATION.md for hashes, evidence and scope; current clean-OS, live
model-quality and broader lifecycle gates remain unproven.


### Replaceable, recovery-pinned dependency scheduling

**Implemented (trusted Rust host scope):** `src/scheduling.rs` provides a versioned
`SubtaskScheduler` and default stable topological order. Engine installation
captures policy metadata; sessions validate full dependency-respecting selections,
audit intent before callback and persist order/hash before any subtask events.
`src/recovery/graph.rs` validates the committed schedule and sequential execution;
continuation prefix checks and actual graph continuation use that order without
reinvoking a policy. Legacy unmarked graphs retain default behavior; marked graphs
cannot silently fall back. Benchmark metadata discloses policy and no attestation.
See SCHEDULING.md. General parallel/module/GPU scheduling, untrusted policy
provisioning and measured expected utility remain incomplete. No grants, budgets,
protocol schemas or model-loading authority expand.

Scheduler gate: all 466 tests and mandatory checks pass. Default CLI/HTTP graph
audit passes; custom-order execution/reconstruction and tamper denials are covered.
See QUALITY_REVIEW.md for recovery proof scope and unchanged release blockers.


Custom-order HTTP continuation: **Verified (supported pre-solver graph scope)**
in `src/recovery/continuation.rs` regressions. A recorded `[1,0]` order resumes
only its pending node and final solver through real local HTTP, retaining original
charges and settings. Changed prefix/descriptor or missing decision denies preview
and approved resume before network/state change. SCHEDULING.md records exact
assertions and limits; arbitrary within-call recovery and independent model quality
remain incomplete.


Real Qwen shortest-path deep diagnostics: **Partial / Measured public workflow**.
Source `22dbc5a` produced 56/96 outcomes before its unchanged 1,200-second cap.
Nine common cases scored alone 6, tools 6, recursive 7, collective 6, memory 6,
experts 2. Six expert timeouts/one transport failure remain counted. Raw reports,
load context, advisory manifest and hashes are committed; a separate exhaustive
oracle validates every pass bit and totals. No expert/collective advantage or
held-out independence is established. BENCHMARKING.md records conditions and
limits; broad release blockers remain open.


### Optional advice wall-time containment and shared timeout fallback

Optional legacy/structured workflow advice now has one cooperative phase deadline:
one third of the task's remaining original wall time, capped by the configured
inference timeout. The `expert_phase_budget` event records that ceiling before
advice execution. This is a deterministic feasibility heuristic, not measured
expected utility or a guarantee that later inference fits. Structured steps share
one phase allowance rather than resetting it per step. Original task deadline,
call/output/prompt/tool ceilings and individual authorizations remain in force.

A typed runtime inference timeout permits shared-backend advice to return control
to whole-goal reasoning, matching the existing bound-model fallback intent.
The spent call/output reservation remains charged; partial advice is discarded,
reported usage/queue totals become unavailable, and `expert_failure` must persist
before any main-solver work. Failure-audit errors stop execution. Other shared
backend errors, malformed results and kernel/audit denials remain fatal. Existing
bound-model failure fallback semantics are unchanged. Provider computation may
continue after client cancellation; `provider_stop_proven` remains false. This
adds no retries, new model loads, tool grants or fresh task allowances.

The real partial Qwen study at `22dbc5a` remains frozen and is not rescored or
rewritten. Its six expert timeouts motivated containment; this change has not
established improved Qwen accuracy or resolved its transport failure. Shared
backend recovery after a dropped managed exchange still depends on that adapter's
fail-closed session lifecycle; no automatic worker restart is introduced.


### Structured partial-advice containment proof

`structured_advice_uses_one_deadline_and_discards_partial_output` completes one
advisory step, stalls its dependent step and verifies that both share the original
phase deadline. The dependent receives its predecessor as unverified advice, but
after timeout neither main planner nor solver receives that partial output.
The final independently checked answer completes with four charged calls and
1,024 reserved output tokens; usage remains unavailable. Audit history retains
the completed advisory step, no fake completion for the stalled step, one phase
budget and `partial_advice_discarded: true`. Upstream stopping is not inferred.

The same behavior passed through actual CLI/HTTP in
`/tmp/cogfabric-partial-advice-smoke._4rwx3oj`: the first step returned after a
controlled delay, the second stalled, and main reasoning completed within original
limits without the partial sentinel. This adds regression/integration evidence,
not a new live Qwen accuracy result or an arbitrary managed-provider recovery claim.


### Bound-advice failures remain fail-closed

Fallback now accepts only the private typed runtime timeout for shared and bound
advice. Previously the bound-model path caught every error, allowing policy/audit
or result-integrity failures to be treated as optional provider unavailability.
Unknown bound-provider errors now visibly fail the task; no primary inference
follows. Error text is never used as a classifier. Missing/disabled bindings still
skip before dispatch, and typed timeout fallback retains original spent charges,
unknown usage, mandatory failure auditing and remaining task limits.

This intentionally narrows availability fallback until a trustworthy typed error
contract can distinguish provider faults from kernel/transport integrity failures.
There is no retry, permission expansion, new process or model-loading authority.
Operator-trusted Rust remains outside an untrusted-code sandbox guarantee.


### Durable inference reservation accounting

`Session::call_with_backend` now records `model_dispatch` before mutating call,
output-reservation or prompt-byte counters and before taking prior usage metrics.
A rejected database insert therefore leaves existing session charges and reported
usage intact and cannot invoke the backend. A committed reservation still counts
if progress publication fails: `Store::event` marks that post-insert failure with
a private `PersistedEventError`, allowing the session to retain the durable charge
while returning the error before inference. Error text is not the classifier.

No committed reservation is refunded or replayed. Terminal task failure and
recovery audits retain their conservative unknown-usage semantics; preserving
prior in-session metrics does not fabricate a complete failed-task usage report.
The event schema, ceilings, authorization and backend execution order are otherwise
unchanged. A test-only observer poison hook exercises the post-commit boundary;
it is absent from production builds. Observer failure is not provider availability
and cannot enter the typed-timeout advice fallback.


### Unambiguous JSON at agent boundaries

Agent HTTP request bodies, native provider response objects, decoded native tool
schemas and tool-argument objects now reject duplicate decoded JSON keys at every
nesting level. This includes escaped spellings of the same name and duplicate
objects inside arrays. Byte caps remain 512 KiB for HTTP request bodies, 256 KiB
for provider responses and 32,000 bytes for schemas/arguments; ordinary JSON
recursion limits and trailing-data rejection remain enforced. The reusable Rust
`strict_json::value` helper preserves accepted JSON values without echoing the
rejected key. Raw valid tool argument strings are not rewritten.

Duplicate HTTP bodies fail before native inference. Ambiguous provider objects
cannot supply a completion; ambiguous tool proposals and correlated history are
also rejected. This eliminates a class of parser disagreement, not all prompt
injection or schema violations. Tool JSON Schema semantics and action permissions
remain the client's responsibility; Fabric proposes tools and executes none through
this API. No remote reference resolution, host capability, new tool or model
permission is introduced. Internal FlatBuffers framing/schema is unchanged.


### Strict provider and advisory JSON

Ordinary OpenAI-compatible reasoning responses now use the bounded duplicate-key
parser before selecting answer/model/usage fields. Structured advisory parsing
applies the same rule after validating its optional JSON fence, including nested
objects inside arrays. Native residency responses and inventory decoding also
reject duplicate decoded names before their values can be normalized or observed.
Existing response/role byte caps, JSON recursion limits, trailing-data checks,
credential echo checks, loopback-only HTTP and redirect/proxy denials remain.
Unique unknown native metadata stays forward-compatible; duplicate metadata fails.

Ambiguous initial inventory cannot authorize a residency POST. If an approved
POST has already occurred and its reply is ambiguous, the task remains interrupted
with `outcome_unknown`; no confirmation request, retry, inferred ownership or
cleanup follows. Model/provider content still confers no permissions or factual
attestation. Internal FlatBuffers and stored benchmark results are unchanged.


### Versioned declared capabilities and discovery

Expert manifests may now declare up to 16 distinct capability identities with
independent canonical semantic versions:

```json
"capabilities": [{"id":"domain.sort","version":"2.1.0"}]
```

This field is optional and omitted from canonical serialization when empty,
preserving legacy manifest hashes. Each expert's own ID implicitly provides its
manifest version; redeclaring that same ID is rejected. Capability identities use
the existing bounded project identifier syntax. Duplicate IDs, invalid versions,
unknown capability fields and excessive entries fail manifest validation. Aliases
are immutable with their manifest version and copied into task snapshots. Expert
dependencies still refer to concrete expert IDs/versions; aliases do not rewrite
or relax dependency constraints.

`skill-lookup domain.sort --requirement '^2'` lists active manifest providers whose
declared capability version matches the requested semantic range. The command
uses human-only `skill.inspect`; it grants no runtime authority. Results explicitly
say `declaration_only`, `permissions_granted: false` and `provider_health_proven:
false`. Unversioned legacy categories remain listed by existing skill inventory,
not fabricated as versioned lookup matches. Multiple compatible providers remain
visible rather than being silently activated or loaded.

Advisory language interpretation can name a declared capability separately from
an expert ID. The engine resolves it against the pinned enabled snapshot and
adds its provider ID within the existing four-refined-route ceiling. Resolution
prefers an exact active manifest, then the lexically first reviewed alias provider,
then legacy category metadata. This prevents a legacy placeholder from hiding a
reviewed provider. Current gap preparation reads enabled declarations and manifests
in one transaction, so aliases count as available metadata without creating a
candidate or grant. Capability versions are exposed by lookup; language intent
still names capabilities without version requirements.

Large interface prompts exceeding 32,000 bytes explicitly audit
`skip_interpretation` and preserve whole-goal reasoning rather than dispatching an
invalid optional prompt. The catalog is not silently truncated. These changes do
not prove operational expertise, document retrieval quality, provider availability,
weights, executable isolation or calibrated expected utility. Declaring a sensitive
name such as `shell.execute` cannot grant that permission. No model/tool loader,
FlatBuffers schema change, database migration or neural promotion is introduced.
Public Rust struct-literal callers must provide the new `capabilities` vector;
legacy serialized manifests remain compatible.


### Pinned capability route bindings

`route_refined` now records one bounded binding for each requested advisory
capability: requested ID, resolved provider, provider manifest version, declared
capability version, route-selection state, declaration-only status and no granted
permissions. Values come exclusively from the task's pinned snapshot. Replacing
an active declaration during interpretation cannot change the recorded old
binding. Legacy unversioned declarations retain null versions; missing capabilities
have null providers/versions and remain explicitly unselected with a gap record.

A compatible provider can be available but unselected when the existing four-route
ceiling is reached. `selected` describes route membership, not executed advice,
provider health, factual correctness or granted authority. Existing dispatch,
budget and verification records remain authoritative for those separate claims.
No route ceiling, permission, model call or protocol schema changes.


Pinned compiler-free source builds: **Implemented** in `build.rs`,
`build_support/protocol.rs`, `protocol/generated/` and
`scripts/update-protocol-bindings.sh`. Exact runtime pin and schema/generated hashes
are required in default mode; explicit 25.12.19 regeneration must be byte-identical.
CI covers both modes. Bundle tampering/staleness and normalized package pins have
negative regressions; a locally archived/extracted core crate builds without FLATC.
No IPC schema or security-grant change; broader release blockers remain open.


Both optimized packages at `84e097c` install with FLATC unset and pass complete
installed CLI/socket and HTTP workflows. Hosted CI `38454460668` succeeded with
explicit regeneration and bundled checks. INSTALLATION_VALIDATION.md records
hashes, logs and host-cache scope; 490 source tests remain passing. This updates
installation evidence without claiming current clean-OS or live quality proof.


### Exact native tool-choice and text-part controls

Named `tool_choice` objects accept exactly
`{"type":"function","function":{"name":"declared_tool"}}`. Unknown outer or
nested fields, non-object function controls and undeclared names are rejected.
String choices `auto`, `none` and `required` retain existing semantics. This avoids
forwarding extra control fields in direct mode that native managed transport would
otherwise drop. Strict-schema declaration belongs to the tool definition, not the
named choice; the client still validates schemas and approves actions.

HTTP text parts accept exactly `type: text` and a string `text`. Extra image or
other fields are explicitly rejected rather than silently removed while flattening
text. These unsupported shapes return 400 before inference. Valid named choices
and ordinary text arrays remain supported. No tool execution, permission, budget,
conversation role or FlatBuffers schema is added.

### Optional expert cancellation regression

**Implemented and tested:** `src/reasoning.rs` verifies explicit task cancellation
while legacy advice is pending and while a dependent structured advice step is
pending after its predecessor completed. Both return cancelled, preserve every
dispatched call/output reservation, leave reported usage unknown, emit no timeout
fallback event and start no primary planner/solver work. The broker observes the
closed reply channel and drops the local pending backend future within a bounded
test wait. Partial advice never becomes verified evidence. This adds regression
coverage without changing production policy; dropping a local future does not
prove an external provider stopped GPU inference. Broader expert effectiveness,
independent verification and executable isolation remain Partial.

### Expert advice diagnostics in benchmark reports

Each benchmark/comparison detail now includes `expert_advice` audit counts:
`phases_started`, `fallback_events`, `inference_timeout_fallbacks`, and
`unclassified_fallbacks`. Current optional-advice timeouts persist the typed
`failure_kind: inference_timeout` classification. Historical events without that
classification and future unknown kinds remain unclassified; error text is never
used to infer a timeout. Counts are task-scoped and read through bounded SQLite
projections (128 events, 16 KiB per diagnostic event), without copying advice,
prompts or error messages into the report. Oversized audits fail reporting.

These are attempted-phase/fallback counts, not expert success rates. A fatal
provider/audit failure or cancellation may leave a started phase without a fallback
event; absence of fallback proves neither completion nor usefulness. Existing
reports remain frozen. Independent quality evaluation, broader expert lifecycle
and physical provider termination remain incomplete.

### Live four-case expert diagnostic follow-up

Source `b6b704323cac67b54935fd06397eeb66113be673`, Qwen3 8B through LM Studio,
completed 24/24 tasks in 282.33 seconds. The first four public graph cases were
run across all six profiles in fresh state with the committed advisory workflow,
empty document memory, 30-second task ceilings and 20-second inference ceilings.
Other declared settings and per-task resources are retained in
`evaluation/results/qwen3-8b-advice-diagnostics-four-cases.json`; hashed context and
summary are in its `-summary.json` companion. The CLI loaded the existing Qwen
weights with 8192 context, 0.35 requested GPU offload, one parallel prediction and
600-second idle TTL. No other model was unloaded; framework residency ownership
and immutable weights remain unproven.

Scores: alone 3/4, tools 3/4, recursive 3/4, collective 3/4, memory 2/4,
experts 2/4. All four expert advice phases emitted typed timeout fallback events;
main reasoning then completed two answers and exhausted two original task budgets.
The six arms charged respectively 4, 5, 5, 17, 16 and 13 model calls. Independent
simple-path enumeration agrees with every recorded pass bit; a frozen integration
regression checks scores, hashes, charged calls and diagnostic totals.

This demonstrates live bounded advice failure containment and report diagnostics,
not expert usefulness. There is no expert gain in this run. The corpus is public,
small and authored in this project; no held-out or independent human review,
training-contamination control, larger baseline or causal quality study is claimed.
Task ceilings differ from the older 90-second partial run, so these results must
not be treated as a controlled before/after comparison. Historical reports remain
unchanged. General expert lifecycle/isolation and independent quality remain open.

### Concise optional advice output contract

Legacy and structured advice prompts now request one sentence of at most 24
words naming the most important domain constraint/pitfall, without restating the
problem, enumerating steps or producing the final answer. This is a model output
request, not enforced linguistic correctness. Runtime token reservations, phase
ceilings, permissions, audit failure handling and independent verification remain
unchanged. Advice remains unverified; no new trusted evidence is created.

A direct Qwen probe on the first public graph used the same system/model settings:
192 output tokens exceeded a 30-second client deadline; 64 tokens returned in
15.78 seconds with length truncation and an incorrect undirected description;
the original 192-token allowance plus concise contract returned a complete
17-token directed-edge/cycle warning in 3.93 seconds. Full requests, responses,
order and limitations are retained in
`evaluation/results/qwen3-8b-advice-output-contract-probe.json`. This is one
sequential sample per setting, not a controlled latency study or independent
quality evaluation. The cancelled provider request's physical termination is
unproven. Full six-profile results from the preceding revision remain unchanged;
after-change collective effectiveness has not yet been measured.

### Concise advice measured through the collective runtime

Source `21970615d1b22439bec35e6082277f99f86b1a1d` completed the same four public
cases across all six profiles in fresh state: 24 tasks in 227.29 seconds. Operator
settings, input hash, workflow and empty document corpus match the preceding
four-case run; the existing loaded Qwen was reused. Results and a hashed summary
are retained in `evaluation/results/qwen3-8b-concise-advice-four-cases*.json`.
Independent exhaustive simple-path enumeration agrees with every recorded score.

Alone/tools/recursive scored 3/4 each; collective 2/4; memory 3/4; experts 4/4.
All four expert tasks completed with three charged calls each and no advice
fallback events. Expert totals: 12 calls, 8 checks, 43.67 seconds task latency,
3940 reported input tokens and 210 output tokens. Their elapsed times were
13.92, 12.24, 12.12 and 5.39 seconds, within unchanged 30-second task budgets.
The previous run's four advice timeouts are preserved in its historical report;
this revised run recorded zero. The frozen integration checks both reports with
one independent oracle and verifies hashes, scores, charges and diagnostic totals.

These are encouraging observations on one small public workflow. Two sequential
runs do not establish causality, stable latency, held-out robustness or a general
expert advantage. Sampling, provider state and whole-device activity were not
controlled; changing collective/memory scores illustrate that uncertainty.
Independent human review, unseen technical evaluation, broader expert provisioning
and physical model lifecycle remain incomplete. No neural training or permissions
were added.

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

### Complete public graph workflow measurement

Source `40e18992a13c9e18b036a21ea94ea03b98427e5c` completed all 96 tasks from
16 public cases across six profiles in 927.43 seconds. The input hash, declared
30-second task/20-second inference ceilings, immutable advisory workflow and
fresh empty document corpus are recorded in
`evaluation/results/qwen3-8b-concise-advice-full-corpus.json` and its hashed
summary. Every pass bit agrees with independent exhaustive simple-path enumeration.
The corpus manifest now marks this public live workflow complete; independent
study, human review, held-out and contamination-control flags remain false.

| Profile | Passed / executed | Charged model calls | Task latency total (seconds) |
|---|---|---|---|
| Alone | 12 / 16 | 16 | 32.12 |
| Tools | 12 / 16 | 22 | 38.79 |
| Recursive | 13 / 16 | 21 | 33.63 |
| Collective | 11 / 16 | 69 | 280.37 |
| Memory | 12 / 16 | 72 | 271.37 |
| Experts | 12 / 16 | 65 | 271.09 |

All 16 optional advice phases recorded zero fallback events, but experts tied
baseline accuracy with substantially more calls/time. The four-case 4/4 result
therefore must not be generalized to this larger corpus. In total: 265 charged
model calls, 128 checks; task outcomes include 60 completed, 16 unverified,
13 rejected, 6 exhausted and 1 failed (inference timeout). All remain counted.
No expert/collective benefit is demonstrated. The single extra recursive pass is
an observation in one run, not proof of causal or general reasoning improvement.

Model weights/provider state, sampling, device activity and host compilation were
not controlled; no 1–3B or larger baseline, unseen technical evaluation or neural
safety claim follows. The same existing Qwen load was reused; no automatic physical
residency ownership is proven. All earlier reports remain unchanged. Broader
module lifecycle, independent verifiers/evaluation and residency gates stay open.

### Intermediate subtask output scope

Subtask prompts now explicitly distinguish intermediate unverified results from
the whole-goal final answer. The final-answer output format applies to the final
solver; original non-format constraints remain applicable to each subtask. The
existing subgoal instruction and untrusted dependency boundary remain present.
A single prompt builder generates both dispatched prompts and admission bounds,
so the added clarification is charged and cannot evade per-prompt/input quotas.
Subtask calls still reserve 192 tokens; final calls and independent verification
retain their existing behavior. No new tool or authority is granted.

A scripted end-to-end regression plans two dependent sorting subgoals, checks the
scope/dependency prompts, then requires the original final output contract and a
compiled verified answer. It retains four calls and 1024 reserved output tokens.
This addresses conflicting instructions; live-model cost/quality benefit after
this change remains unmeasured. Earlier graph measurements remain frozen.

Current source optimized installation: **Implemented and verified** for core and
optional HTTP packages at fc83976 with FLATC unset, locked cached dependencies
and both installed workflow scripts. See INSTALLATION_VALIDATION.md for hashes,
toolchain, source and logs. This refresh does not supersede the old clean-OS scope
or prove live inference, residency ownership or independent reasoning quality.

Installed current real-provider socket execution: **Implemented / Verified** for
FAST sorting and DEEP path reasoning at optimized source fc83976. Both answers
passed compiled independent checks; DEEP executed four advisory subtasks within
original budgets. Service shutdown removed its socket. See LIVE_INFERENCE.md
and the raw installed socket smoke report. General quality/residency remain Partial.

Recovery lease test synchronization: the live arithmetic/SQL regression now waits
up to two seconds after cancellation for physical lease release. Only WouldBlock
errors are retryable; other errors fail immediately. It still proves recovery
is denied while the worker is live, recovers exactly one owned registration, then
returns an empty second recovery. This corrects an immediate-release assumption
without weakening runtime lease enforcement or expanding recovery authority.

### Fresh planning/decomposition phase ceiling

Fresh collective planning plus advisory subtask execution now share one phase
ceiling: one-third of the remaining original task wall time, capped by the
configured inference timeout. `planning_phase_budget` persists the ceiling before
planner dispatch. No subtask resets it. A typed timeout drops pending local work,
accounts elapsed inference, retains reservations, marks usage/queue totals unknown,
marks unfinished subtasks skipped and records `planning_failure` before proceeding
with the original objective and remaining budgets. Partial strategy is discarded;
completed subtask audit results remain explicitly unverified. Policy, scheduler,
provider and audit failures other than typed inference timeouts stay fatal.
Cancellation remains distinct and follows existing terminal task handling.

This leaves time for subsequent whole-goal work, not a guarantee of provider
completion, remote inference termination or measured expected utility. Trusted
synchronous callbacks cannot be preempted by this Tokio phase timeout. Saved graph
continuation keeps its existing original-task ceilings; this new fresh-phase
ceiling is not a general persistent phase-deadline recovery implementation.
Research exploration has its existing separate admission and is not covered by
this planning ceiling. General cost-calibrated scheduling remains Partial.

Paused-clock regressions cover a stalled planner, a completed subtask followed by
a stalled dependent step, retained calls/outputs, discarded partial strategy and
fatal failure-audit denial. Final integer-sort answers still require compiled
verification. Live quality/latency after this change is not yet measured; previous
installed binaries and graph reports retain their original source scope.

### Research exploration phase ceiling

The fresh RESEARCH explorer call now receives a separately audited ceiling of
one-third of remaining original task wall time, capped by configured inference
timeout. `exploration_phase_budget` is persisted before dispatch. Only a typed
inference timeout may become `exploration_failure` and continue the original
whole-goal solver within remaining budgets. Charged calls/output reservations are
retained, elapsed inference is accounted and reported usage/queue totals remain
unknown after interruption. No alternative is appended on timeout. Successful
exploration is still unverified strategy, not evidence or permissions.

Policy/provider/audit errors remain fatal, including a backend error whose text
says "Inference timeout" without the typed timeout condition. Failure auditing
must succeed before the final solver can start. This supersedes the earlier
fresh-planning note that excluded research exploration; it does not claim general
persistent phase-deadline recovery, synchronous-callback preemption, physical
provider cancellation or calibrated expected utility. Original task deadlines,
calls, tokens and permissions remain unchanged. Live effect and current optimized
installation after these phase changes are not yet verified.

Planning/exploration phase handoff: **Implemented / live smoke verified** at
18de498. Real Qwen planner timeout preserved original-budget final solving and
unknown usage; independently checked path completed in 14.48 seconds. Both
optimized packages and installed workflows passed with FLATC unset. See raw
phase smoke and INSTALLATION_VALIDATION.md. Broad effectiveness, synchronous
preemption, persistent phase recovery and residency remain Partial.

Rust reference candidate preparation: **Partial / inactive draft**. The original
source-linked ownership guide and hashed provenance inventory live in examples/.
Installed CLI import/integrity passed; unattested draft quality was denied.
`tests/rust_reference_candidate.rs` proves quarantined content is unavailable to
active retrieval, promotion without quality fails even with approval, and isolated
mechanical retrieval works. Independent acceptance, poisoning/security evaluation,
operator promotion and measured model benefit remain unimplemented/unverified.
Bootstrap rust.s1 therefore remains routing metadata in ordinary fresh workspaces.

### Planning/exploration diagnostics and comparison totals

Evaluation details now include `planning_advice` and `exploration_advice` alongside
existing `expert_advice`. Each contains phases_started, fallback_events,
inference_timeout_fallbacks and unclassified_fallbacks. Comparison arm resource
summaries additionally aggregate all three sets over executed tasks only. These
are audit event counts, not verified success, calibrated utility or remote-provider
termination. A task may fail or cancel without a fallback event; missing events
never establish completion. Historical untyped/unknown kinds remain unclassified,
not guessed from error text. Frozen reports are unchanged and may lack new fields.

One bounded reader projects fixed type labels through SQLite for each phase family:
128 relevant events, 16 KiB per event. It copies no strategy, prompt or error body
into these diagnostics and fails on excess audit size/count. Additional queries
use task scope and bound parameters. New tests distinguish phase families and
unrelated tasks, reject oversized data, verify unknown classifications, project a
real scripted explorer timeout and check arm totals against per-case counts.
No runtime execution policy, permissions or inference budgets change.

### Complete public RESEARCH phase comparison

Source `5a782a2e3a2fc8f7c0e933a9c2dfcb357c234166` completed all 96 tasks from
the sixteen public graph cases in RESEARCH mode, in 813.46 seconds. Each task
retained 30-second wall/20-second inference ceilings and declared shared call,
token and tool limits. Reports and hashed summary are retained in
`evaluation/results/qwen3-8b-research-phase-full-corpus*.json`. Independent exhaustive
simple-path enumeration agrees with every score; diagnostic arm sums agree with
per-task rows. No failed/exhausted task was omitted: outcomes were 64 completed,
16 unverified and 16 rejected. Maximum observed task latency was 21.26 seconds.

| Profile | Passed / executed | Charged model calls | Total task latency (seconds) | Planning timeout fallbacks |
|---|---|---|---|---|
| Alone | 11 / 16 | 16 | 34.38 | 0 |
| Tools | 12 / 16 | 23 | 44.52 | 0 |
| Recursive | 12 / 16 | 23 | 45.37 | 0 |
| Collective | 12 / 16 | 56 | 232.96 | 10 |
| Memory | 12 / 16 | 56 | 205.11 | 9 |
| Experts | 16 / 16 | 69 | 251.06 | 5 |

All 16 expert advice phases and 48 exploration phases recorded zero fallbacks.
The 48 planning phases recorded 24 typed timeouts, with no unclassified fallbacks.
Totals: 243 charged model calls and 147 checker calls. Experts improved five
paired cases over the small-model-alone arm with no observed regression, at more
than four times the calls and over seven times total task latency in this run.
The advice was the public BFS workflow, not a promoted Rust RAG candidate or
trained neural expert. Empty frozen document memory supplies no trained-memory
advantage. These results support bounded phase containment and useful outcomes on
this specific workflow, not a general or causal superiority claim.

This is one project-authored public corpus/run with no held-out independence,
human review, contamination control, 1–3B/larger baseline or independent neural
security study. Weights/provider state, device activity and sampling were not
controlled. Different mode/revision from the earlier DEEP run prevents treating
its score change as a controlled before/after effect. All historical reports
remain unchanged. General lifecycle, phase recovery, calibrated scheduling and
independent quality gates stay open.

Import-free WebAssembly expert foundation: **Experimental / not runtime integrated**.
`experiments/wasm-experts/` is a separate non-publishable Rust workspace pinned to
Wasmi 2.0.0 without WASI or host imports. Five tests exercise integer execution,
import denial, fuel exhaustion including start functions, memory/table ceilings
and malformed/oversized/signature rejection. It supplies no default CLI/API,
model permission, active expert, registry lifecycle or IPC replacement. Core
Cargo dependencies/lockfile remain unchanged. Compilation declaration/local-count
preflight, task/actor grants, version/artifact pinning, cancellation/ownership,
evaluation and rollback integration remain required before claiming executable
expert provisioning. Interpreter bugs/host heap remain independent review risks.

Wasm binary shape admission: **Implemented in the isolated experiment / Experimental
for runtime integration**. `experiments/wasm-experts/src/preflight.rs` bounds flat
integer types/functions/globals/exports, function parameters/results, locals,
control depth, function-body operators, memory declarations and data-segment count
before Wasmi translation. It rejects imports/tables/elements/GC/component shapes,
duplicates and the wrong scalar ABI before start execution. Nine experiment tests
include a tiny huge-local declaration and positive/negative boundaries; full
semantic validation is retained. Production dependencies/authority remain unchanged.
Host heap/time quotas, task grants, immutable artifact/version lifecycle, IPC and
independent security evaluation remain incomplete; no general sandbox claim.

Wasm artifact/invocation binding: **Implemented experimentally / not production
integrated** in `experiments/wasm-experts/src/artifact.rs`. Canonical IDs/versions
and expected hashes bind immutable validated compiled artifacts. Opaque non-cloneable
grants bind one task/input/artifact to the human-cli actor; mismatch/replay is denied
and admitted traps consume the grant. Each call has fresh instance state; compiled
old versions survive source/replacement changes. Thirteen tests pass. Authentication
and approval of grant creation remain the trusted embedding's responsibility;
these comparisons are not remote identity verification. Persistent conflict checks,
cumulative task budgets, audits, lifecycle/recovery and Core permissions/IPC remain
incomplete. No active module, registry or model grant changed.

Experimental Wasm grant lifetime: **Implemented experimentally / not production
integrated**. Grants now have immutable monotonic expiry (at most 30 seconds,
caller-narrowable), cloneable revoke-only handles and atomic admission/commit
ordering. Pre-admission cancellation prevents guest dispatch; cancellation or
expiry after admission suppresses results without refund/replay. Sixteen isolated
tests pass, including actual cross-thread queued cancellation and deterministic
terminal-state/expiry checks without sleeps. Interpreter execution is fuel-bounded,
not forcibly interrupted by revocation; parsing/compilation, authenticated task
budget integration, audits, persistence and general lifecycle remain incomplete.
No production actor or active expert changed.

Experimental Wasm cumulative authority: **Implemented experimentally / not Core
integrated**. One non-cloneable TaskAuthority pins task UUID, original deadline,
one exact version/content per approved artifact ID and 1–8 total allocations.
Only approved artifacts obtain grants; allocation is shared across inputs/artifacts
and never refunded after unused, revoked or trapped work. Authority revocation
cancels issued grants and prevents new issuance. Per-artifact grant constructors
are no longer publicly available in non-test builds. Twenty experiment tests pass.
The trusted embedding must authenticate approval and prevent duplicate independent
authorities per real task. Global/persistent task enforcement, audits, registry
lifecycle and runtime/IPC integration remain incomplete; production unchanged.

Experimental Wasm acknowledged auditing: **Implemented experimentally / durable
Core integration incomplete**. Authorities require a trusted sink for fixed metadata
records at allocation, dispatch reservation and terminal outcome. Allocation audit
failure consumes/revokes the attempted slot; dispatch failure prevents guest entry;
terminal failure withholds output and keeps the invocation spent. Cancellation and
expiry are rechecked after synchronous dispatch acknowledgement. No scalar values,
program/error text or guest-controlled audit callbacks are supplied. Twenty-three
tests include before/after-write failures, uncertainty, ordering and cancellation.
The sink's durability/authenticity and callback latency are trusted embedding
responsibilities, not attested by the prototype. Denial logging, crash recovery,
persistent registry and production actors/IPC remain unimplemented here.

Experimental Core module audit bridge: **Partial / operator embedding only**.
`src/module_tasks.rs` creates fresh tasks with immutable approved identities, a
1–8 invocation limit bounded by configuration, original 1–30 second clock, and
Core execution lease. SQLite immediate transactions validate at most 24 bounded
prior invocation records plus an overflow sentinel and enforce allocation,
dispatch and terminal ordering. Duplicate independent wrappers cannot reset a
recorded allocation. Cancellation closes the task transactionally; model actors
are denied `expert.module.evaluate`. `experiments/wasm-experts/src/core_audit.rs`
connects the existing executor through the optional `core-audit` feature; production
Core does not depend on Wasmi. Tests cover persisted records/reopen, recovery lease,
concurrent duplicate reservations, SQLite write failure, malformed history,
identity substitutions, expiry, inactive tasks and duplicate wrapper reset.
Trusted Rust callers still authenticate operator intent. No automatic resume,
registry installation, CLI/HTTP/model execution endpoint, domain verification or
independent sandbox audit is provided. Cancellation/expiry after guest entry
withholds results; fuel, rather than forced process termination, bounds the guest.

Recorded advisory-result reconciliation: **Implemented for the supported
pre-solver graph boundary / general recovery remains Partial**.
`src/recovery/advisory.rs` and `recover-advisory-result --human-approve` atomically
link a durable cycle-zero solver result to its running subtask after a crash.
The original continuation validator checks pinned context, dependency schedule,
models/modules, charges and same-boot deadline before commit. No inference is
replayed or advice verified. `src/recovery/continuation.rs` tests default/custom
schedules, no approval/live lease, unknown/tampered results, missing schedule,
invalid/expired clocks and audit rollback. `tests/resume_worker.rs` exercises
actual CLI reconciliation followed by real HTTP managed continuation and reaping;
completed advice is not repeated. Other phases and unknown outcomes remain denied.

Native operator lifecycle workflow: **Implemented and real embedding-cycle tested /
automatic ownership-aware residency remains Partial**.
`scripts/native-residency-smoke.sh` defaults to read-only planning, requires an
inactive installed key, and runs one explicit approved load/unload cycle while
checking other loaded IDs/contexts. It does not retry or clean up uncertain/drifted
state. `tests/native_residency_smoke.rs` tests the actual CLI against loopback
fixtures for planning, existing-instance refusal, an approved cycle and unrelated
inventory drift (no unload). One real user-approved Nomic embedding cycle completed
with requested/server-confirmed Core audits and the existing Qwen ID/context
preserved. Frozen evidence: `evaluation/results/lmstudio-native-embedding-lifecycle-smoke.json`.
Generative switching, exclusive ownership, attributed GPU metrics, native authenticated
live mutation and automatic loading decisions are not established by this result.

Ranked affordable expert admission: **Implemented / calibrated utility remains
Partial**. `src/engine.rs` and `src/reasoning.rs` distinguish pre-admission refusal
from an admitted attempt. A refused expensive workflow no longer hides a cheaper
already-routed candidate. At most one workflow is admitted; timeout, partial
advice and provider/audit failures do not buy another attempt. Five regressions
in `src/engine/expert_admission_tests.rs` cover structured call-budget refusal,
legacy prompt-budget refusal, one admitted timeout, fatal provider errors and
refusal-audit failure. Candidate versions, permissions and cumulative task budgets
remain pinned. General module/GPU scheduling and independently measured utility
are not established by these deterministic tests.

Expert backend setup admission: **Implemented** in `src/reasoning.rs`.
Legacy/structured prompt preparation and durable whole-workflow admission now
precede expert backend/worker-handle construction, model snapshots and phase
allocation. Refused candidates no longer look like admitted model bindings or
started advice phases in comparison metadata. Two additional regressions in
`src/engine/expert_admission_tests.rs` cover a refused registered managed backend
with no server/workspace requirement and all candidates refused with only main
reasoning calls. Event ordering verifies admission before phase before dispatch.
Model identity validation, call/token/prompt limits, prompt contents, timeout
fallback and one-admitted-workflow policy remain enforced. This is not a claim of
physical weight loading, exclusive GPU ownership or calibrated expert utility.

Active-aware inference routing: **Implemented for trusted registered inference
modules / general scheduling remains Partial**. `src/fabric.rs` samples queued
plus processing work for equal-rank new pins. Operator ranks still dominate;
existing pins never migrate. A scoped processing observation clears on normal
completion, caller cancellation and broker shutdown. `src/fabric/tests.rs` tests
an active empty queue versus an idle peer, post-completion tie restoration,
unchanged old pins and cancellation/shutdown cleanup; existing priority/queue/
retirement tests remain. `protocol/cognitive.fbs` and `src/wire.rs` add optional
bounded load observations with legacy unknown preservation, round-trip and forged
frame tests. Exact 25.12.19 bindings/manifest regenerated together. Observations
are local samples, not GPU budgets, provider health or capacity reservations.

Inference worker failure containment: **Implemented for local broker queues**.
`src/fabric.rs` combines initialized queue closure with backend observations for
inventory, routing, activation and pinned dispatch. New pins skip dead workers;
old pins fail without hidden retries or budget refunds. Trusted availability
callbacks now run outside registry locks; activation revalidates retained identity
and role/capacity/shutdown invariants afterward. `src/fabric/tests.rs` injects a
callback panic despite Connected advertisement, proves one failed invocation and
future-only healthy selection, and prevents reactivation/retirement resurrection.
The existing reentrant observer test now covers inventory, pinning and activation.
No process sandbox, provider stop proof, automatic reconnect or model mutation
is established. General independent executable isolation remains incomplete.

Tool worker failure containment: **Implemented for arithmetic/SQL broker queues**.
`src/fabric/tools.rs` now excludes closed local queues from inventory, new pinning,
activation and existing-handle dispatch even when the backend reports Connected.
Health callbacks execute outside registry locks; activation revalidates retained
identity and current capability/conflict/capacity/shutdown constraints. Regressions
cover both tool types with deliberate worker panic, no old-handle replay, future
healthy selection, metadata reentry and retirement during observation. Immutable
history remains reserved. No new tool permission, automatic retry, provider-stop
proof, native sandbox or residency operation is introduced.

### Managed unknown-operation resolution and receipt archives

**Partial — implementation integrated; full verification pending.**

- `src/residency/managed/resolution.rs`: original-intent-bound GET-only operator
  resolution, stop acknowledgement, immutable cohort retirement evidence and
  atomic local interruption; no replay, adoption or provider-success claim.
- `src/residency/managed/retirement.rs`: immutable terminal receipt compaction,
  audit validation and historical evidence lookup; archived rows grant no release.
- `src/main.rs`, `src/store.rs`, `src/storage.rs`: explicit CLI gates, schema 8,
  separate bounded quotas and retained original/resolver/archive task references.
- `tests/managed_residency.rs`: unknown load resolution, replay/approval denials,
  terminal archives, and unknown release resolution/archiving regression coverage.
- Remaining gate: complete negative/migration tests and mandatory frozen-source
  checks. Automatic task-to-native-instance lifecycle remains separate work.

### Optional provider-reported role inference timings

**Implemented — focused fixture verification; live accuracy unverified.**

- `src/backend/metrics.rs`, `src/backend/native.rs`, `src/token_admission.rs`:
  optional validated native timing/rate reports; missing remains absent.
- `protocol/module.fbs`, `src/fabric/protocol.rs`: optional typed metrics,
  version/source/range validation and malformed-frame regression coverage;
  reviewed bindings generated with flatc 25.12.19.
- `src/reasoning.rs`, `src/reasoning/parallel.rs`: separate per-call audit events;
  observations do not authorize tools, verify results or increase budgets.
- `docs/PROVIDER_METRICS.md`: supported fields and measurement limitations.
- Physical CPU/GPU/energy attribution and real timing accuracy remain unproven.

## Client-owned MCP, skills and web workflow — 2026-10-25

**Implemented:** `cogfabric-agent` preserves client function descriptions/schemas,
correlated tool results/errors, client skill text and same-model reasoning effort.
The shared native/FlatBuffers catalog limit is 128, with existing aggregate byte,
frame and output-proposal limits retained. `agent_client_capabilities` audits each
turn's names and description/schema hashes before inference; audit failure prevents
inference. Catalog metadata grants no kernel rights and client results remain
unverified. A removed historical tool may retain its correlated result; new calls
must target the current catalog.

The agentic client owns MCP, skill loading, web connections, credentials,
permissions and execution. OpenCode is one interoperability fixture, not a
required dependency or a special core code path. No native MCP client/server is
introduced. The shared API is documented in `docs/AGENT_CLIENTS.md`. Source: `src/agent/{types,
mod,protocol,local}.rs`; tests: agent validation/IPC/audit tests and opt-in
`crates/cogfabric-server/tests/opencode_mcp_client.rs`. See `docs/OPENCODE.md`.
Verification results are recorded below. **Partial:** broader
client APIs and multimodal results; full Noesis orchestration through this endpoint
is not implemented. Synthetic MCP fixtures establish transport behavior, not real
REA/web capability or model quality.

Verification for this change:

- `cargo fmt --all -- --check`: passed.
- `cargo +1.99.0 check --locked --workspace --all-targets`: passed.
- `cargo +1.99.0 clippy --locked --workspace --all-targets -- -D warnings`: passed.
- `cargo +1.99.0 test --locked -p cogfabric agent:: --lib`: 30 passed.
- `cargo +1.99.0 test --locked -p cogfabric-server --test http --test native_worker`:
  11 HTTP and 7 managed-worker tests passed.
- Socket-dependent tests required execution outside the restricted socket sandbox;
  the initial restricted run was not treated as a passing result. Two new fixture
  assertion errors were corrected before the successful rerun.
- The full all-target test suite was not run, preserving the operator's request to
  stop reflection tests. No live-model quality/performance benchmark was run.
- FlatBuffers schemas/generated bindings were unchanged. Typed IPC count,
  malformed-message and socket regressions passed; the exact generator pairing
  was not revalidated because `flatc` is absent in this environment (Rust runtime
  remains pinned to 25.12.19). Migration and rollback suites were not rerun.

Security/performance: catalogs remain bounded; expanding the count can increase
model context use, while audit hashing adds work bounded by existing request
limits. This does not broaden kernel capabilities or establish verified success.

Installed-client verification:
`cargo +1.99.0 test --locked -p cogfabric-server --test opencode_mcp_client -- --ignored --nocapture`
passed (1 test, installed OpenCode v2.0.32, 2.02 seconds). OpenCode loaded the
project skill with its actual `id` parameter, advertised `skill` and `execute`,
discovered the fixture MCP functions through Code Mode `search`, invoked both
synthetic REA/web tools and returned the results to CGF. Earlier fixture/config
probes failed and are not counted as passing evidence; direct MCP function
exposure with `codemode:false` was not established. This verifies a client-owned
Code Mode workflow, not live REA/web access or arbitrary client compatibility.
The total focused successful regression count is 49. Full Noesis orchestration
through the model endpoint and additional client protocol adapters remain the
next separate engineering milestones.

## Client-conversation Noesis first slice — 2026-10-25

**Implemented per request; full session orchestration remains Partial.** Canonical
architecture sections 4, 5, 7, 9 and 10: `src/agent/collective.rs` integrates a
bounded client-conversation role graph under the existing AgentRuntime task,
model pin, policy, deadline, resource pool and typed managed workers. Shared
`reasoning::mode_limits` supplies existing executive mode ceilings. The operator
enables `Config.agent_collective` with `configure-agent-collective --enabled true`
(default off); request effort selects FAST/STANDARD/DEEP/RESEARCH on the same
`cogfabric-agent` model. Planning, optional exploration, solving and budget-gated
critique/reflection/revision preserve client history and current function schemas.
Only solver proposals may return; client execution remains external. Structural
Verifier-R checks never claim factual verification. Each call is durably reserved
before dispatch; aggregate request token/input budgets, call/cycle caps, deadlines
and cancellation remain enforced. Hash-only traces exclude private message bodies.

**Not implemented:** persistent session identity, cumulative budgets/checkpoint
continuation across client tool turns, general expert-registry integration and
independent factual criteria for arbitrary conversations. Each request is a fresh
task, and client session limits remain necessary. This supersedes the earlier
one-call-only endpoint description only when the option is enabled, not the
remaining full-session gap. See `docs/CLIENT_COLLECTIVE.md`.

`docs/ROADMAP.md` now explicitly places optional image, audio and tentative video
evidence adapters at the end, after core/client completion; all remain planned,
not implemented. The canonical French architecture is preserved unchanged.

Verification for this slice:

- `cargo fmt --all -- --check`: passed.
- `cargo +1.99.0 check --locked --workspace --all-targets`: passed.
- `cargo +1.99.0 clippy --locked --workspace --all-targets -- -D warnings`: passed.
- `cargo +1.99.0 test --locked -p cogfabric agent:: --lib`: 41 passed,
  including role/effort preservation, aggregate budgets, input/call fallback,
  no-actionable-critique stopping, audit refusal, cancellation, privacy, typed IPC
  and deadline-before-dispatch denial.
- `cargo +1.99.0 test --locked -p cogfabric-server --test http --test native_worker`:
  11 HTTP tests passed; the initial managed run found a new fixture assertion
  counting audit phases as calls. After correcting it, the exact native-worker
  rerun passed all 8 tests, including three distinct owned/reaped collective role
  children, same model/effort, aggregate usage and no tool execution.
- `cargo +1.99.0 test --locked -p cogfabric config::tests::client_collective_setting_defaults_off_and_roundtrips --lib`:
  1 passed.
- `cargo +1.99.0 test --locked -p cogfabric --test client_collective_config`:
  1 passed; enable/disable persistence, invalid input refusal and no database/task
  bootstrap are checked through the real executable.
- `cargo +1.99.0 test --locked -p cogfabric-server --test opencode_mcp_client installed_opencode_v2_jev_collective_owns_mcp_and_skill_workflow -- --ignored --exact`:
  1 passed (installed OpenCode, 3.47 seconds, synthetic MCP fixture/deterministic
  backend); planner/explorer/solver calls and client skill/MCP results coexist.

Total: 63 focused passing tests. Socket/process checks ran with loopback access.
The full all-target test suite and reflection test campaigns were not run, honoring
operator direction; the successful-reflection/revised-answer branch has no new
runtime test in this slice. No live-model quality or performance benchmark was
run. FlatBuffers schemas/bindings and database schema were unchanged; generator
pairing, migration and rollback suites were not revalidated for this change.
A review found and fixed a late-dispatch deadline race before final verification.

Security/performance: no new tool grants or execution were added. Optional roles
consume extra inference and repeat client context; the option defaults off and
charges all reservations within the existing request limits. Managed role workers
add startup/reaping overhead. This establishes mechanics, not a quality gain,
GPU stop guarantee or complete Noesis session orchestration.


## Durable client tool-loop continuation — 2026-10-25

**Implemented for the bounded `cogfabric-agent` collective; broader Praxis/Noesis
and seven-subsystem integration remains Partial.** This entry supersedes the
previous client-conversation first-slice entry's statements that session identity,
cumulative budgets and checkpoint continuation were not implemented. Its
verification counts apply only to that earlier code state.

`src/agent/sessions.rs` maps opaque `cgf_<uuid>` tool-call IDs to a durable root
task. Standard client tool-call/result history resumes the checkpoint; the client
does not need a custom session field. Immediate SQLite transactions pin model,
registration, configuration, effort, temperature and original deadline, and
persist session generation, pending exact proposal hashes and cumulative calls,
cycles, prompt bytes, output reservations, proposal counts and internal-tool
charges. Per-request `max_tokens` can bound that step but cannot raise the root
configured ceiling. Atomic single-claim semantics reject concurrent resume.
Changed/missing/replayed calls and results, unknown handles, altered history,
configuration drift and expired sessions fail closed without fresh task budget.

`src/agent/session_context.rs` captures bounded untrusted document, memory, skill
and manifest references once at the root; identities/checksums remain pinned.
`src/agent/session_cleanup.rs` expires at most the bounded waiting-session batch
during later admissions. The recovery path marks active/waiting collective sessions
failed without retry/refund. Only completed waiting-client checkpoints can resume
after process restart on the same Linux boot with unchanged model, registration,
effort and other pinned configuration. Reboot, expired/unavailable original
deadline or pinned-configuration drift invalidates restore; recovery fails closed
without a replacement task or fresh budget. In-flight calls interrupted by
cancellation/crash remain uncertain and cannot replay. Terminal-task retention
removes associated rows; clearing current checkpoint data does not securely erase
WAL history.

Client tools remain external. Optional internal knowledge search is bounded and
charged. Only applicable pure compiled criteria can independently complete their
narrow supported root-goal result; other answers and client results remain
unverified. The endpoint does not expose all Engine expert workflows, arbitrary
custom execution, project-profile/model selection or general `resume-task`.
Disabling the collective refuses its prefixed continuation IDs. See
`docs/CLIENT_COLLECTIVE.md`, `docs/AGENT_CLIENTS.md`, `docs/HTTP_API.md`,
`docs/RECOVERY.md` and `docs/THREAT_MODEL.md`.

Regression sources: `src/agent/sessions_tests.rs`,
`src/agent/session_context_tests.rs`, and `src/store/agent_sessions_migration_tests.rs`.

Focused verification passed:

- `cargo fmt --all -- --check`.
- `cargo +1.99.0 check --locked --workspace --all-targets`.
- `cargo +1.99.0 clippy --locked --workspace --all-targets -- -D warnings`.
- `cargo +1.99.0 test --locked -p cogfabric --lib agent::` (54 tests),
  `schema_` (11), `storage::` (10), `security::` (12), `recovery::` (145),
  `restore::` (5), and `models::tests::` (5).
- `cargo +1.99.0 test --locked -p cogfabric-server --test http --test native_worker`:
  11 HTTP tests passed. After correcting a native-worker fixture assertion,
  `cargo +1.99.0 test --locked -p cogfabric-server --test native_worker` passed
  all 8 tests.
- `cargo +1.99.0 test --locked -p cogfabric-server --test opencode_mcp_client
  installed_opencode_v2_jev_collective_owns_mcp_and_skill_workflow -- --ignored
  --exact` (1 test, synthetic MCP results).
- `cargo +1.99.0 test --locked --test restore_configuration` and
  `cargo +1.99.0 test --locked --test client_collective_config` (1 test each).

The broad recovery filter includes existing revision/reflection recovery checks.
No new successful-reflection branch test, dedicated reflection campaign, live
reasoning-quality benchmark or real REA/web connection was run. FlatBuffers files
were unchanged; the generator pairing could not be checked because `flatc` was
unavailable. This does not establish full seven-subsystem integration or general
agentic-client/protocol compatibility.

## Engine context and on-demand native GPU/provider lifecycle — 2026-10-25

**Implemented:** operator-selected client project context, pinned expert workflow
advice, approved Engine first-use activation, resource-route/restoration support,
and optional NVML package installation. **Partial:** full Engine client execution,
measured/physical GPU scheduling and live-provider validation.

- `src/config.rs`, `src/main.rs`, `src/store.rs`, `src/agent/{sessions,
  session_context}.rs`: immutable profile selection/capture, bounded matching
  expert advice, version/hash pins and configuration drift refusal. Tests in
  `session_context_tests.rs`, `sessions_tests.rs` and `tests/client_agent_project_config.rs`.
- `src/residency/lifecycle/{lazy,restoration}.rs`, `src/residency/lifecycle.rs`,
  `src/backend.rs`, `src/engine.rs`: policy-v3 activation, stable unloaded model
  identity, exact managed receipts, unknown-outcome gates, configured role and
  expert binding validation, same-boot cutoffs, safe release and approved resume.
  `tests/native_lifecycle.rs` covers actual CLI/service/worker and loopback native
  provider interactions; `tests/native_policy_inputs.rs` covers special-file,
  symlink, duplicate-field and policy-size refusal.
- `src/resource_scheduler/*`, `src/recovery/{continuation,
  continuation_resources,resource_routes}.rs`, `src/evaluation/model_metadata.rs`:
  managed targets retain policy scope through admission, evaluation projection and
  recovery without claiming a loaded instance. Exact expert Config identities
  reuse cached adapters under a bounded registry.
- `src/gpu/nvml.rs`, `tests/gpu_observation.rs`, `tests/setup_install.rs`,
  `crates/cogfabric-server/Cargo.toml`, `scripts/setup.sh`, CI: typed protocol
  negative tests, missing-driver diagnostics, feature propagation and GPU build checks.

Security/performance: first-use loading reduces unnecessary resident activation,
but load latency remains inside resource/time admission. Activation is serialized
under the approved coordinator and only confirmed newly loaded instances are
eligible for automatic release. Loading/inference errors can deliberately leave
capacity quarantined until operator reconciliation. Extra project/advisory context
uses the original prompt budget and may displace lower-priority references; it
creates no extra inference call by itself. Provider-reported placement/telemetry
is not a physical VRAM limit, task-attributed energy or proof of GPU termination.
The NVIDIA driver/device is unavailable in this environment; no live GPU speed,
quality or memory result is claimed. Optional image/audio/video work remains last
on the roadmap. The canonical French architecture is unchanged.

### Verification for the Engine/GPU milestone

All commands use Rust 1.99.0 and the existing lockfile. Successful focused library
checks used `cargo +1.99.0 test --locked -p cogfabric --lib FILTER`:

| Filter | Passed |
| --- | ---: |
| `agent::` | 57 |
| `resource_scheduler::` | 33 |
| `residency::` | 17 |
| `backend::` | 11 |
| `recovery::continuation::resource_routes::` | 7 |
| `managed_native` (overlaps the groups above) | 3 |
| `config::tests::client_project_profile_is_optional_canonical_and_roundtrips` | 1 |

`cargo +1.99.0 test --locked -p cogfabric --test native_lifecycle --test native_policy_inputs`
passed 20 lifecycle and 2 policy-input tests on the corrected implementation.
Earlier runs exposed and corrected native API versus inventory URL confusion,
restoration URL comparison, missing main-backend uncertainty after adapter-cache
refactoring, and a root-only unknown-outcome mutation gate. Fixture corrections
use a real managed receipt before testing reuse, distinguish the on-demand root
journal from eager continuation journals, and use the required native policy URL.
A new negative case still refuses unreceipted foreign instances; successful
newly-loaded cleanup has its own regression. No assertion was replaced with a
success stub, and uncertain provider work remains blocked.

No full all-target test campaign or reflection campaign was run, respecting the
operator's earlier direction. The focused native continuation tests exercise
continuation without launching a new reflection campaign. No live-provider quality,
speed/VRAM benchmark, GPU driver repair, new FlatBuffers schema or SQLite migration
was performed. The build validates the pinned reviewed binding bundle; `flatc` is
absent, so fresh compiler generation was not revalidated. Default and optional
NVML parser checks preserve unknown/unavailable measurements rather than zero.

Additional successful checks:

- `cargo fmt --all -- --check` and `git diff --check`: passed.
- `cargo +1.99.0 check --locked --workspace --all-targets`: passed.
- `cargo +1.99.0 check --locked --workspace --all-targets --all-features`: passed.
- `cargo +1.99.0 clippy --locked --workspace --all-targets --all-features -- -D warnings`:
  passed after correcting the lifecycle code and on the final test source.
- `cargo +1.99.0 test --locked -p cogfabric-server --test http --test native_worker`:
  11 HTTP and 8 managed-worker tests passed.
- `cargo +1.99.0 test --locked --features nvml-gpu -p cogfabric --lib gpu::`:
  12 passed (also passed in the default build).
- `cargo +1.99.0 test --locked --features nvml-gpu --test gpu_observation --test setup_install --test client_agent_project_config`:
  2 observation, 1 installer and 1 project CLI tests passed.
- `sh -n scripts/setup.sh`: passed.

The GPU placement regression covers requested true and false values, rejected
response echoes, rejected fresh-inventory disagreement, version-2 receipts and
unknown-outcome mutation blocking. This verifies the adapter contract, not actual
GPU placement. No new live OpenCode run was made for this milestone; the previous
installed-client evidence remains recorded separately.

## Observed GPU admission and Engine HTTP project selection — 2026-10-25

**Implemented:** explicit immutable project selection on the one-goal Engine HTTP
aliases, plus optional observed-memory inference admission. **Partial:** physical
GPU quotas, model-weight/KV fit estimation, independent live GPU measurements and
full Engine expert execution through conversational client turns.

- `crates/cogfabric-server/src/lib.rs` accepts strict `cgf_project: "id@version"`
  only for Engine aliases. Registry preflight rejects invalid/missing versions;
  normal `TaskOptions` preserves exact context/version/checksum. The agent alias,
  multi-turn history, tools and generation overrides retain their existing
  restrictions. HTTP tests verify actual task snapshot evidence and early denials.
- `src/engine.rs` validates selected project context before native lifecycle can
  load weights. `src/residency/lifecycle.rs` and the Engine policy constructor
  refuse eager native policies when observed GPU admission is enabled; v3 remains
  supported. `tests/native_lifecycle.rs` checks both no-I/O boundaries.
- `src/resource_scheduler.rs`, `admission.rs` and `configured.rs` pin optional
  `gpu_observation.{device_uuid,sensor,headroom_bytes}`, preserve omitted defaults,
  expose the setting in snapshots, and check one selected-device observation per
  dispatch. Invalid/unavailable/missing/insufficient metrics refuse provider work.
  Declared memory plus headroom is the threshold; no model-load estimate is inferred.
- GPU evidence is recorded before dispatch. Query-completion age and task state
  are checked again after the synchronous dispatch audit. A late failure invokes
  no provider and conservatively quarantines the recorded dispatch. Ordinary
  preflight refusals release only unstarted logical allocations; original model
  reservations remain charged. `src/recovery/continuation_resources.rs` requires
  exact guard intent, observation values/order and dispatch-age evidence, while
  preserving unguarded legacy histories. Tests mutate/drop/invent that evidence.

Security/performance: the host chooses the device and sensor; models gain no
telemetry, model-change or execution capability. Every enabled dispatch adds a
bounded sensor query and audit work while holding its logical allocation. Sampling
and other processes' allocations can race, and no physical VRAM/energy isolation
is established. Unknown late boundaries may require operator reconciliation.
Defaults add no GPU query. Project context is bounded untrusted data and remains
inside existing inference/context budgets. Documentation updates: HTTP API,
resource scheduling, GPU observations, threat model, current snapshot and roadmap.

Verification (Rust 1.99.0, existing lockfile):

- `cargo fmt --all -- --check`: passed.
- `cargo +1.99.0 check --locked --workspace --all-targets`: passed.
- `cargo +1.99.0 check --locked --workspace --all-targets --all-features`: passed.
- `cargo +1.99.0 clippy --locked --workspace --all-targets --all-features -- -D warnings`:
  passed after correcting one new test initializer style issue.
- `cargo +1.99.0 test --locked -p cogfabric --lib resource_scheduler::`: 38 passed.
- `cargo +1.99.0 test --locked -p cogfabric --lib recovery::continuation::resource_history::`:
  3 passed, including guarded/legacy, missing/altered/unexpected observation, and
  required/altered/unexpected dispatch-age evidence.
- `cargo +1.99.0 test --locked -p cogfabric --test native_lifecycle`: 21 passed.
- `cargo +1.99.0 test --locked -p cogfabric-server --test http --test native_worker --test resource_scheduling`:
  13 HTTP, 8 worker and 1 shared-capacity test passed.
- `cargo +1.99.0 test --locked -p cogfabric --test resource_route_resume --test working_profile_resume --test agent_working_profiles`:
  3 tests in each target passed; original route/profile and legacy continuations
  remain verified. An earlier command used the server test target in the core
  package and an unmatched filter; those selections are not passing evidence.

The full all-target test/reflection campaign was not run, preserving operator
scope. New GPU admission tests use a private deterministic observer; this is not
live GPU validation. Read-only checks still found no working NVIDIA driver or
local model endpoint. No quality/speed benchmark, GPU driver modification,
FlatBuffers schema change, database migration or new rollback campaign was made.
Reviewed binding integrity is checked by the build; `flatc` is unavailable for
fresh generation. The next live milestone requires a usable driver/provider;
physical memory enforcement and model-aware capacity planning remain separate work.

### Native terminal language restoration — Partial

- `src/recovery/language_presentation.rs`, `src/main.rs`: explicit original-policy native restoration for never-dispatched terminal presentation, with original receipt/ownership/resource/deadline admission. Durable response publication precedes optional model release; cleanup has a separate audit outcome.
- `src/residency/lifecycle/restoration.rs`: eager and lazy restored role selection honors the language-only model boundary.
- Static compilation and lint checks only; no tests, benchmarks or live provider/recovery operations. General mid-reasoning language recovery and automatic managed client activation remain incomplete.

### Shared inference transport — Implemented, runtime unverified

- `src/backend/transport.rs`: concurrent process-local HTTP pool, at most four idle connections per host and 30-second idle lifetime; no shared credential or model defaults.
- `src/backend.rs`, `src/backend/native.rs`, `src/agent/local.rs`, `src/token_admission.rs`: reuse transport across network roles and preserve per-request or absolute deadlines, response bounds and adapter checks.
- `src/residency.rs`: native inventory and lifecycle HTTP calls also reuse the pool, retaining individual timeouts, request-local credentials and bounded response validation.
- Reduces repeated client construction and enables connection reuse; does not prove faster inference, parallel provider execution or automatic activation. Static checks only; no tests, benchmarks or live provider calls.

### Client activation admission overhead — Implemented, runtime unverified

- `src/agent/native_scope.rs`, `src/agent/native_scope_activation.rs`: each generation checks a scope-local uncertainty latch under the shared activation lease instead of rescanning all activation history. Scope preparation still validates durable history under exclusive workspace ownership; new activations and cleanup retain durable checks.
- Activation latches uncertainty before its durable start and clears it only after durable confirmation. Cancellation or journal failure blocks subsequent generation and activation in that scope. Restored scopes revalidate persisted history.
- No tests, benchmarks or live provider calls. This removes repeated synchronous history scans; elapsed-time improvement and physical provider concurrency remain unmeasured.

### Explicit language-network reasoning continuation — Partial, runtime unverified

- `src/reasoning/language_boundary.rs`, `src/engine.rs`: new version-2 language reservations permit phase-aware continuation; bounded immutable evidence-reference snapshots bind the original configuration, objective and reasoning context. Restoration reapplies the original held presentation capacity without resetting charges or clocks.
- `src/recovery/continuation_language.rs`, `src/recovery/continuation.rs`: explicit operator continuation admits fully recorded reasoning only at an existing validated boundary. It requires the original interpretation result, unique exact evidence snapshot, original permissions/resource/native restoration and remaining root allowance. It renders successful/rejected/unverified results through the language-only model before publishing the outcome.
- `src/recovery/inference.rs`: continues auditing exact legacy version-1 reservations but does not grant them the new continuation path. Uncommitted calls, missing evidence, terminal presentation phases and unsupported histories are refused; dedicated terminal-presentation recovery remains separate.
- Existing Full/Collective-only, no-explanation and no-conversation-reference continuation restrictions remain enforced.
- Process-worker call ceilings include only the original two language-phase calls, capped by the root configuration. No new allowance, interpretation replay, automatic retry, trained weights or speed claim.
- Static checks only; no tests, benchmarks, provider calls or live recovery performed. Automatic continuous recovery, interruptions outside recorded boundaries and end-to-end runtime proof remain incomplete.

### Language-network advisory graph continuation — Partial, runtime unverified

- `src/recovery/continuation.rs`, `src/recovery/continuation_language.rs`: language-network tasks can also restore existing validated pre-solver advisory graphs before a whole-goal reasoning boundary exists. Existing graph prefix, immutable planner result, complete call-result correlation and parallel-wave reconciliation rules remain mandatory.
- Pending parallel waves are admitted against the reasoning ceilings after subtracting the held final language call, output allocation and 8 KiB prompt allowance. Original interpretation and completed advisory calls are not replayed; final language presentation retains its reservation.
- Requires explicit operator continuation and the version-2 reservation/evidence snapshot. Unknown call outcomes, incomplete wave publication that cannot be reconciled, unsupported execution options and expired clocks remain refused.
- Static checks only; no tests, benchmarks, live inference or recovery executed. This does not establish automatic uninterrupted service or faster provider execution.

### Client wave activation barrier — Implemented, runtime unverified

- `src/agent/mod.rs`: optional task-scoped `ChatBackend::prepare_for` lifecycle hook and bounded role-wave preparation. All exact role routes are selected before preparation and the same selected adapters are retained for dispatch. Preparation runs only after the full wave's permissions and durable inference reservations. Resource-scheduled runtimes retain activation inside guarded dispatch instead of forwarding advance preparation.
- `src/agent/native_chat.rs`: preparation activates only the selected policy-approved model for the exact original task, with original ownership/deadline and uncertainty gates. It performs no generation and grants no permissions. Default adapters have no preparation work and do not attest readiness.
- `src/agent/collective.rs`: planner/explorer pairs prepare both routes before concurrent inference; expert waves prepare their pinned solver route once before polling their step futures. Fresh receipt and response identity checks remain on every generation.
- This avoids starting one wave member's generation while another member still needs a serialized activation lease. Loading remains policy-serialized and provider capacity can still serialize generation. No speed or GPU concurrency claim; static checks only, no tests, benchmarks or live provider operations.

### Engine wave activation barrier — Implemented, runtime unverified

- `src/backend.rs`, `src/residency/lifecycle/lazy.rs`: optional in-process preparation hook activates the exact approved task/role/model through the existing native coordinator without generating text. Original lifecycle ownership, GPU admission, cancellation and uncertainty gates remain enforced.
- `src/fabric.rs`, `src/resource_scheduler/adapter.rs`: forwarding preserves pinned role restrictions, task authorization, closed-module checks and running-task admission. Resource-scheduled adapters do not forward advance preparation: target/profile/GPU checks must precede activation inside the inference callback. Actual generation passes the original FlatBuffers broker and configured inference resource admission. No new IPC encoding is introduced.
- `src/reasoning/expert_parallel.rs`, `src/reasoning/parallel.rs`, `src/reasoning.rs`: fully reserved independent expert batches, parallel workflow steps and advisory graph waves prepare their exact supported pinned adapters before polling generation. The shared expert phase deadline includes preparation, with no fresh phase budget afterward.
- Failure leaves reservations charged and stops the wave. Default adapters perform no preparation and attest no residency; eager native adapters retain their existing generation validation. Tests, benchmarks, live activation and inference were not run. Physical GPU concurrency and speed remain unverified.

### Client Praxis/Noesis overlap — Partial, runtime unverified

- `src/agent/collective.rs`: Research-mode initial conversations can overlap the first pinned expert-workflow wave with independent planner/explorer advice. Admission requires at least three configured concurrent calls, a first expert wave fitting the remaining slots, and the entire workflow plus both advisory calls, solver and language presentation fitting the original shared budget.
- Calls are authorized and reserved before activation. Required expert and reasoning routes without inference resource scheduling are prepared before either branch generates; scheduled routes activate inside guarded dispatch. Both locally owned branches are awaited before failure handling; no background sibling, refund, automatic retry or extra model-selection authority is introduced.
- Advisory reservations retain explicit call identities, so recording expert results before planner/explorer results cannot relabel calls. The recorded pair is consumed once and is not dispatched again after expert completion. `agent_overlap_wave` binds call IDs, concurrency bounds and the original advice digest without storing an extra prompt copy.
- Later expert waves retain their dependency barriers. Concurrency below three, wide first waves and insufficient budgets use existing sequential phases. Engine cross-subsystem overlap and runtime/provider concurrency proof remain incomplete. Static checks only; no tests, benchmarks, model operations or live inference.

### Preparation and configured resource guards — Implemented, runtime unverified

- `src/agent/mod.rs`, `src/resource_scheduler/adapter.rs`: resource-scheduled client/Engine adapters suppress advance activation. First-use activation remains inside the original admitted inference callback, after target/profile, queue/allocation and optional GPU observation checks. This closes the early-loading ordering gap introduced by the preparation hooks.
- Supported routes are still pinned/selected before wave dispatch. Non-resource-scheduled native routes retain advance preparation under their separate operator lifecycle policy. Resource-scheduled routes may serialize cold first-use calls; separate lifecycle-preparation admission remains unfinished.
- Static checks only; no tests, benchmarks, GPU samples, provider calls or local model operations were performed.

### Guarded resource preparation admission — Implemented, runtime unverified

- `src/resource_scheduler/admission.rs`, `adapter.rs`, `src/agent/mod.rs`: a separate `resource_preparation_intent` and working-allocation lease use the original target/profile, resident coverage, bounded queue/execution and optional GPU observation/freshness checks before native activation. Actual inference later acquires a separate lease; its original model-call reservation is neither consumed nor refunded by preparation.
- Preparation uses the existing unknown-dispatch quarantine, startup ledger, retention and explicit operator-stop reconciliation. `src/recovery/continuation_resources.rs` validates unique preparation identities, role/pool binding and complete resource chains separately from model calls; at most 64 preparations and 1,536 bounded events per task are admitted.
- `src/backend.rs`, `src/fabric.rs`, `src/residency/lifecycle/lazy.rs`, `src/agent/native_chat.rs`, `native_scope.rs`: trusted preparation capability and existing-binding checks avoid resource admission/GPU sampling for no-op adapters and warm model routes. No residency or physical identity is inferred from the capability flag.
- `src/resource_scheduler/profiles.rs`: bounded `wave_fits` checks all exact declared role/model working allocations, resident coverage, queue and current pool use. It is an instantaneous conservative hint, not a lease or proof of simultaneous provider execution.
- Preparation leases cover operations; persistent model-weight capacity is represented only by configured resident declarations. An empty resident catalog does not establish weight-memory accounting or physical VRAM enforcement.
- Supersedes the temporary suppression of resource-scheduled advance activation above. Static checks only; no tests, benchmarks, GPU samples, provider calls or live recovery performed.

### Native prediction-slot visibility — Implemented, provider runtime unverified

- `src/residency.rs`: bounded optional per-instance prediction-slot parsing and explicit concurrency observations with unknown queue/active counts. Omission stays unknown.
- `src/residency/lifecycle/lazy.rs`: first-use model-binding audit records the freshly observed instance slot count; no policy/call-budget increase.
- `src/residency/planning.rs`: synthetic transition instances leave advisory slots unknown; existing legacy/KV fingerprint projections remain unchanged.
- Static checks only; no tests, benchmarks or provider requests. This does not establish provider parallel execution or complete managed client activation.

### HTTP native lifecycle resource coexistence — Partial, runtime unverified

- `src/agent/mod.rs`: operator-controlled request-scoped resource pools; materializes exact configured admission before execution and retains durable client session budgets.
- `src/engine.rs`, `crates/cogfabric-server/src/lib.rs`: native-policy hosts avoid retaining an idle client shared resource lease that would block exclusive lifecycle ownership. Ordinary hosts retain one shared pool.
- Unresolved resource history still blocks reconstruction; active client pools still exclude native mutations. Automatic managed client activation remains incomplete. Static checks only; no tests, benchmarks or provider calls.

- `src/resource_scheduler/configured.rs`: cache reuse checks identical lifecycle ownership; ordinary callers cannot borrow a managed pool and skip its workspace lease. Source review identified and corrected this concurrency bypass; runtime remains untested.

### Durable client native scope admission — Partial; dispatch bridge not connected

- `src/agent/native_scope.rs`, `src/agent/mod.rs`: usable library scope preparation/restoration and fresh admission of existing managed receipts, immutable original policy/config/root/clock, cumulative hash-chained receipt pins, bounded SQL/metadata, exact retained workspace ownership. No activation, inference, tool execution or automatic server integration.
- `src/agent/sessions.rs`: reuse full checkpoint validation and exact configuration digest when extracting the original session clock; initial attachment requires generation zero and zero dispatched calls.
- `src/residency/lifecycle/lazy.rs`: preserve language temperature precedence in private cached adapters as well as the existing effort boundary.
- Static formatting/compilation/lint checks only; no tests, benchmarks or live provider calls. Automatic client lifecycle ownership handoff and conversation inference/proposal binding remain the next implementation milestone. No neural weights or speed claims are introduced.

### Existing-model client lifecycle bridge — Experimental / Partial

- `src/agent/mod.rs`, `src/agent/sessions.rs`: explicit existing-model scope API, one request owner shared with resource admission, original tool-session continuation budgets/policy checks, cancellable bounded scope setup.
- `src/agent/native_chat.rs`: preserves OpenAI messages and client tool proposals; exact configured/registered route checks, fresh pre/post managed receipt validation, model-key match and durable uncertain-call guard. Parallel siblings share uncertainty state without serializing inference.
- `src/agent/native_scope.rs`: format-2 immutable evidence-class/approval pin and checkpoint binding. Native-instance-required scopes cannot authorize weaker model-key evidence. Existing format-1 scopes are refused, not reinterpreted.
- `crates/cogfabric-server/src/main.rs`: explicit opt-in existing-model binding plus model-key evidence consent flags; no default activation or configuration changes.
- Source review and static checks only; no tests, benchmarks or live provider calls. Automatic client model loading/release and general mid-reasoning recovery remain incomplete. OpenAI response instance identity and speed are unproven.

### On-demand client activation — Experimental / runtime unverified

- `src/agent/native_scope.rs`, `src/agent/native_scope_activation.rs`: immutable format-3 activation mode, shared generation/exclusive residency leases, short synchronized checkpoint state, selected-model-only managed loading and exact context/KV receipt binding, durable activation journal, endpoint-wide orphan/unknown gate, original deadlines and scope-owned final cleanup.
- `src/agent/mod.rs`, `src/agent/native_chat.rs`, `src/agent/sessions.rs`: explicit mutation-authorized on-demand API, preserves configured role/registered routes and client tools, no late mode changes or fresh continuation budgets; final response precedes optional cleanup.
- `crates/cogfabric-server/src/main.rs`: explicit on-demand option separate from existing-only mode; neither enabled by default. `src/main.rs`: explicit terminal intent stop acknowledgement command; no automatic retry or old-session revival.
- `src/storage.rs`: preserve native client scope/activation roots during ordinary history retention, including pre-generation failures.
- Existing-only format 2 and explicit model-key evidence limits remain. No native response-instance attestation, neural training, benchmark superiority or latency claim. Static checks only; no tests, benchmarks or live backend operations. General intermediate reasoning recovery and runtime verification remain incomplete.

## Engine planner and expert overlap

**Implemented; runtime unverified.** `src/engine.rs`, `src/reasoning.rs` and
`src/reasoning/expert_parallel.rs` admit independent expert work alongside the
planner under original call, token, permission, time and concurrency limits.
Exact routes retain guarded preparation and separate generation admission.
`src/recovery/continuation_overlap.rs` validates bounded saved evidence;
`src/recovery/continuation.rs` reconstructs completed planning only inside an
explicitly approved resume transaction. Completion and advice publication are
atomic. Unknown histories fail closed. Registry digests bind trusted task records,
not independent membership proofs. Provider execution overlap, recovery at runtime
and performance have not been tested or benchmarked, as requested by the owner.

**Implemented increment; runtime unverified.** `src/reasoning.rs`,
`src/reasoning/expert_parallel.rs` and `src/recovery/continuation_overlap.rs`
now admit Noesis Explorer in the same first wave as the planner and Praxis workflow
steps in Research mode when global concurrency is at least three. Other modes
use that available slot for another independent expert step. The bounded portfolio is
consumed before plan execution, its result is bound into format-version-4
recovery records, and Research mode skips a redundant later Explorer call.
Recovery for prior format versions remains supported. The scheduler awaits the
whole admitted wave; provider execution can still queue or serialize. No tests,
benchmarks or live inference were run.

`src/reasoning.rs` also restores the ranked sequential Praxis workflow fallback
when the complete independent batch is refused before dispatch. It tries the
next candidate only after a pre-admission refusal; a started or failed expert
call is never retried through another route. The main whole-goal solver still
waits for the advisory wave because it consumes that result. This path was
compiled and linted but not exercised because tests and live inference were not
run.
# Scheduler refill fairness (2026-10-29)

**Implemented; runtime unverified.** `src/agent/graph_schedule.rs` prioritizes
groups with fewer admitted completed nodes on each refill, then uses stable group
order and round-robin selection within the existing concurrency bounds. Checked
dependencies, blocked nodes and active work retain their existing semantics.
This is a scheduling heuristic, not proof of speed, reasoning quality, or full
native Noesis implementation. No tests or benchmarks were run for this change.
# Native ordering compilation (2026-10-29)

**Implemented; runtime unverified.** `src/verification.rs` compiles a bounded,
deterministic ordering witness while validating the original graph and reuses
that witness for native execution. Cycles remain rejected and candidate answers
remain independently checked against every edge. No tests or benchmarks were
run for this change; no latency improvement is claimed.
# Arithmetic exponent precedence (2026-10-29)

**Implemented; runtime unverified.** `src/math.rs` assigns `**` the same
right-associative precedence as `^` before parsing its operands. Existing
limits and validation still apply. This fixes an incorrect native arithmetic
parse, but does not establish general reasoning correctness; historical stored
outputs are not modified. No tests or benchmarks were run for this change.
# Finite-domain all-different pruning (2026-10-29)

**Implemented; runtime unverified.** `src/verification/finite.rs` uses bounded
domain availability and union checks to reject impossible all-different partial
assignments before descending further. It preserves the node cap, cancellation
checks and final assignment validation. This does not implement full matching or
prove improved speed. No tests or benchmarks were run for this change.
# Native worker linear pruning (2026-10-29)

**Implemented; runtime unverified.** `src/fabric/modules/process.rs` rejects
finite-domain branches whose conservative linear interval cannot satisfy a declared
relation, using the original domain bounds and wide-integer arithmetic. Existing
worker and checker boundaries remain. Existing checker-side node-count
assertions were adjusted for earlier domain-union pruning. No tests or
benchmarks were run; no performance claim is made.
# Native constraint search ordering (2026-10-29)

**Implemented; runtime unverified.** `src/fabric/modules/process.rs` selects a
deterministic variable order by domain size and constraint degree before its
bounded finite-domain search. This may change the witness and search-cap outcome;
it neither increases permissions nor replaces independent checking. The same
assignment limit remains. No tests or benchmarks were run for this change.
# Eight-operation native client graphs (2026-10-29)

**Implemented; runtime unverified.** `src/agent/typed_experts.rs` defines one
eight-operation maximum shared by typed translation, graph/batch parsing, pinned
provider selection, progress and durable evidence validation. The task's existing
tool budget, result size limits and four-slot concurrency ceiling still apply;
the default configuration may admit fewer operations. Model-origin core proposal
batches remain capped at four. No tests or benchmarks were run, and translated
task semantics and recovery of larger evidence have not been verified.
# Native graph fan-in (2026-10-29)

**Implemented; runtime unverified.** `src/agent/typed_experts/graphs.rs` derives
its maximum direct dependencies from the eight-operation graph limit, allowing
up to seven prerequisite operations per node. Checked dependency gating,
binding, route, resource and size limits remain in force. No tests or
benchmarks were run for this change.
# Numeric scientific notation in native dataflow (2026-10-29)

**Implemented; runtime unverified.** `src/math.rs` parses bounded scientific
notation and validates complete JSON numeric tokens for both native graph and
checked-memory bindings. The original expression parser, numeric bounds and
whole-expression binding restriction remain authoritative. Floating-point
rounding and underflow remain possible; no tests or benchmarks were run.
# Native-only client inference (2026-10-29)

**Implemented; runtime unverified.** `--native-only-client` on
`configure-network` records an opt-in configuration whose client collective
allows only language-interface and presentation model dispatch. Complete typed
client tasks use the existing native path; unsupported reasoning, tool planning,
and mixed typed/model workflows fail closed. `src/agent/mod.rs` enforces the
client dispatch boundary, and `src/agent/collective.rs` rejects incomplete typed
interpretations. A placeholder model key remains in the existing configuration;
the separate Engine path is not covered. Managed client residency is described in
the later residency update. No tests
or benchmarks were run, and end-to-end operation is not verified.
# Native-only client residency (2026-10-29)

**Implemented; runtime unverified.** `src/agent/native_scope.rs`,
`src/agent/native_chat.rs` and `src/residency/lifecycle.rs` support an approved
client scope and policy draft for the actual language route without requiring the
disabled reasoning placeholder. Existing approval and managed receipt checks
remain mandatory. Engine residency remains separate. No model operations,
tests or benchmarks were run.
# Native-only client clarification (2026-10-29)

**Implemented; runtime unverified.** `src/agent/collective.rs` can present a
validated missing-information question from the language interface when no
complete native task exists. Explicitly required client tool calls are not
replaced by a clarification. This does not implement agentic tool planning.
No tests or benchmarks were run.
# Explicit native client tool proposals (2026-10-29)

**Implemented; runtime unverified.** `src/agent/collective.rs` accepts a bounded
explicit `cgf-client-tool:` request in native-only mode and returns declared,
client-owned calls subject to the existing choice, call and budget validation.
It can present correlated client results without a reasoning model. Argument
schema validation and tool execution remain the client's responsibility.
Automatic agentic planning and multiple tool rounds are not implemented by this
path. No tests or benchmarks were run.
# Named client tool translation (2026-10-29)

**Implemented; runtime unverified.** In native-only client mode,
`src/agent/collective.rs` and `src/agent/typed_experts/translation.rs` translate
arguments for one explicitly client-selected function and return a bounded
proposal through the existing checkpoint. The client must validate its schema
and authorize execution. The language output and tool results remain untrusted;
automatic choice among multiple tools and multi-step planning remain absent. No tests or
benchmarks were run.

# Integer client condition comparisons (2026-10-30)

**Implemented; runtime unverified.** `src/agent/collective.rs` supports exact
equality and inequality plus ordered integer comparisons in explicit tool-plan
conditions. Ordered comparisons reject non-integers and do not grant authority
to client results. No tests or benchmarks were run.
# Sole-tool client translation (2026-10-29)

**Implemented; runtime unverified.** `src/agent/collective.rs` allows the
native-only argument translator to use a sole advertised tool for automatic or
required choice, in addition to explicitly named tools. The existing completion
validator and client execution boundary remain in force. Client schema validation
and authorization remain necessary; translation fidelity is unverified. No
tests or benchmarks were run.
# Explicit user-named client tool routing (2026-10-29)

**Implemented; runtime unverified.** `src/agent/collective.rs` can select a
unique tool explicitly named in the latest user message using the documented
literal phrases, even when a client advertises multiple tools. Ambiguous names
do not select a tool. This lexical cue is not intent or negation verification;
the client remains responsible for schema validation and execution approval.
No tests or benchmarks were run.
# Explicit multi-round native tool plans (2026-10-29)

**Implemented; runtime unverified.** `src/agent/collective.rs` extends explicit
client tool requests with up to four checkpointed rounds, checks
the remaining task proposal budget and declared tools, and presents correlated
current-task results after the final round. It does not execute tools, verify
schema or tool success, or plan automatically. Explicit result bindings are
described in the subsequent dataflow update.
No tests or benchmarks were run.

# Conditional explicit tool rounds (2026-10-29)

**Implemented; runtime unverified.** `src/agent/collective.rs` can compare
bounded JSON pointer selections from correlated earlier client results with
explicit values before proposing a later round. A false condition stops further
proposals; malformed or missing data fails closed. Results remain untrusted and
do not independently prove tool success or authorize execution. No tests or
benchmarks were run.

# Explicit client tool dataflow (2026-10-29)

**Implemented; runtime unverified.** `src/agent/collective.rs` and
`src/agent/typed_experts/graphs.rs` support bounded, explicit JSON value bindings
from prior correlated client results into existing later tool argument fields.
Hashes are audited without storing result values in the event. Bindings are
untrusted and may affect sensitive tool arguments; client schema validation and
execution authorization remain necessary. No tests or benchmarks were run.
# Native-only client launcher wiring (2026-10-30)

**Implemented; runtime unverified.** `scripts/opencode-local.sh` selects the
language route for native-only model checks, starts a typed worker or requires
one in the reviewed native policy, and refuses to reuse a server whose worker
state it cannot verify. Client routes remain limited; no tests, benchmarks,
live inference or model operations were run.
# Capability-annotated client selection (2026-10-30)

**Implemented; runtime unverified.** `src/agent/collective.rs` builds a bounded
catalog from client-provided `x-cgf-capabilities` schema annotations and selects
a single tool only on a unique full capability match. The opening bounded
language response can include its argument map, eliminating the follow-up
translation call. Client metadata grants no permissions; schema validation and
execution approval remain client-owned. Ordinary clients without annotations,
ambiguous routes, capability versions and general multi-step planning remain
unsupported by this path. No tests or benchmarks were run.
# Parallel capability-routed client proposals (2026-10-30)

**Implemented; runtime unverified.** `src/agent/collective.rs` and
`src/agent/typed_experts/translation.rs` can propose two to four independently
declared, uniquely capability-routed client tools together. The opening
language response carries all selected arguments;
Praxis returns the eligible proposals together without per-tool model calls.
Independence and semantic fidelity are not verified; tool schema validation and
execution remain client-owned. No tests or benchmarks were run.
# Operator-pinned client capability routes (2026-10-30)

**Implemented; runtime unverified.** `src/config.rs`, `src/main.rs`, and
`src/agent/collective.rs` let an operator associate client tool names with
capabilities and exact observed schema hashes without modifying client schemas.
Mappings take precedence over annotations and fail closed on schema changes.
They grant no permissions, do not attest tool implementations and do not replace
client validation. No tests or benchmarks were run.
# Client tool schema registration and enforcement (2026-10-30)

**Implemented; runtime unverified.** `src/main.rs` can derive a client route's
digest from a bounded, strict JSON schema file; `src/agent/collective.rs` checks
an operator-pinned digest on every native-only proposal for that tool. This is
an identity check, not argument-schema validation or execution authorization.
No tests or benchmarks were run.
# Sequential independent client proposals (2026-10-30)

**Implemented; runtime unverified.** `src/agent/collective.rs` and
`src/agent/reasoning_memory.rs` retain a task-bound structured sequence for
uniquely capability-routed independent tools when the client forbids parallel
calls. Each tool schema, description, strict flag and opening-response arguments
are pinned. Subsequent proposals use stored structured arguments and explicit
bindings without another Qwen call. Client validation and execution authorization
remain required. No tests or benchmarks were run.
# Capacity-aware client proposal fallback (2026-10-30)

**Implemented; runtime unverified.** `src/agent/collective.rs` can choose the
pinned sequential client tool path before dispatch when configured concurrency
or resource admission cannot fit the independent parallel wave. It does not
retry started calls or prove provider concurrency. No tests or benchmarks ran.
# Operator-declared dependent client tools (2026-10-30)

**Implemented; runtime unverified.** `src/config.rs`, `src/main.rs` and
`src/agent/collective.rs` accept bounded operator-pinned predecessor and JSON
binding declarations, order uniquely selected client tools, and pass selected
untrusted prior client data into explicit argument placeholders. No new tool is
silently added and the client retains schema validation and execution authority.
Dependency success, translation fidelity, general planning and parallel roots
remain unverified or unfinished. No tests or benchmarks were run.
# Operator-declared dependency conditions (2026-10-30)

**Implemented; runtime unverified.** `src/config.rs`, `src/main.rs` and
`src/agent/collective.rs` let an operator pin bounded equality conditions on
predecessor client results. The sequence checks them before another language call
or tool proposal and stops when a condition does not match. The comparison does
not verify the client's reported result or grant permissions. No tests or
benchmarks were run.

# Parallel independent roots in dependent client plans (2026-10-30)

**Implemented; runtime unverified.** `src/agent/collective.rs` preserves
dependency-ready waves and can propose eligible independent root tools together
when the user, operator and client all permit it. Dependents remain behind
correlated client results. The opening language translation now supplies the
bounded argument plan used by the root wave and later dependent proposals;
`src/agent/typed_experts/translation.rs` parses this structured map. Task-memory
bounds were increased to 24 KB to retain it. Client execution and translation
quality are unverified. No tests, benchmarks or live inference were run.

# On-demand provider prediction-slot configuration (2026-10-31)

**Implemented; runtime unavailable.** `src/residency/lifecycle.rs` adds a
bounded per-model provider slot map to the reviewed native policy and derives
defaults from the configured network width (one slot for the language model,
shared inference width for reasoning/expert models). `src/main.rs` exposes
`--model-parallel MODEL_KEY=COUNT` for operator overrides. First-use model
activation in `src/residency/lifecycle/lazy.rs` uses the managed path in
`src/residency/managed.rs`, which invokes `lms load --parallel` with fixed
arguments, records the target in the durable load intent, finds exactly one
new instance, and requires the inventory to report the requested slot count
before inference admission. `examples/qwen_network_native_policy.json` sets
Qwen3-8B to one slot and Qwen3.6-35B to four. The OpenCode launcher locates the
installed CLI or honors `COGFABRIC_LMS_CLI`.

This path is limited to unauthenticated LM Studio on `127.0.0.1:1234`, LLMs,
and automatic KV-cache placement; other configurations retain the REST loader
and do not promise provider concurrency. LM Studio documents the REST load
fields without a parallel-slot option ([REST load API](https://lmstudio.ai/docs/developer/rest/load));
the installed CLI advertises `--parallel`, and parallel prediction uses
continuous batching on compatible llama.cpp runtimes ([CLI](https://lmstudio.ai/docs/cli),
[parallel requests](https://lmstudio.ai/docs/app/advanced/parallel-requests)).
`cargo fmt --all` and `cargo check -p cogfabric --lib --bin cogfabric` passed;
no tests, benchmarks, model loads, or inference were run. Current workspace
provider access and NVIDIA driver access remain unavailable, so actual
activation, overlap, GPU execution, and speed remain unverified.

## Verification update — 11 December 2026

`cargo fmt --all -- --check`, `cargo check --workspace --all-targets`, and
strict Clippy for the root workspace pass. The separate research lab also
passes format, check, all-target tests, and strict Clippy (77 tests across lab
targets). The ignored Engine artifact smoke test ran eight persistent graph
cycles on one six-node coloring instance. One Noesis seed passed the external
edge check; another failed. The Engine reported `unverified` in both cases.
This is a narrow mechanism check, not broad capability evidence.

The root library suite passes 904 tests with one ignored. The complete root
workspace command `cargo test --workspace --all-targets --quiet` still fails in
`crates/cogfabric-server/tests/http.rs`: six compatibility/admission/disconnect
cases expect legacy LLM-driven tool, planner or solver behavior, and fail under
the language-only cognitive boundary. The preceding root integration targets
passed in this run. Those server cases have not yet been redesigned around a
native Jev candidate path; do not treat the server integration surface as
verified. Several legacy integration suites were retargeted to explicit
no-provider-call policy tests because their prior LLM-backed cognitive path is
forbidden. Deep resource-profile scheduling and LLM-assisted resume behavior
still need native Jev-backed end-to-end coverage. No test failure is being
claimed as a successful cognitive capability.

## Praxis orchestration research slice — 2026-12-11

| Requirement | Status | Evidence | Remaining work |
|---|---|---|---|
| Outcome-trained Praxis orchestration environment | Experimental; historical result invalidated | `research/jev-lab/src/bin/praxis_orchestration.rs`; executable two-task DAG, typed expert/tool choices, bounded resource ledger, stochastic outcomes, evidence-gated verification/recovery | Previously reported 4.30–10.16% success used a reversed policy gradient and must not be interpreted; see the corrected comparison below. One synthetic family only, not Engine-integrated or promoted. |

## Praxis gradient and Noesis Solver supervision correction — 2026-12-11

| Requirement | Status | Evidence | Remaining work |
|---|---|---|---|
| Correct-sign Praxis policy gradient and normalization | Experimental | `research/jev-lab/src/bin/praxis_orchestration.rs`; cross-entropy multiplied by advantage; autodiff gradient-direction tests for positive/negative REINFORCE and PPO advantages; singleton episodes preserve signal; comparison modes cover no normalization, per-episode and eight-episode batch normalization, REINFORCE, actor-critic and clipped PPO; optional heuristic pretraining | Corrected historical 2,048-update runs on seeds 73191–73193 all score 0% success vs 63.28–66.41% heuristic; same-seed objective variants also 0%; warm-start + PPO reaches 25.39% greedy, below warm-start-only 27.34% and task-aware heuristic 63.67%; one synthetic environment, not Engine-integrated |
| Noesis Solver's maze navigation objective | Experimental | `research/jev-lab/src/bin/noesis_roles.rs`; all reachable cells supervised with set-valued shortest actions, legal-action masks, goal-only Stop and no loss for unreachable cells; candidate features are zeroed consistently in train/validation/inference; reports per-action recall without excluding illegal predictions, majority-action baseline and autonomous route success; random start/goal splits are disjoint; six focused tests pass including overfit and complete route | Controlled 3-seed, 4×4 procedural run: autonomous route success 31.25%, 34.38%, 34.38%; still narrow and small, not general reasoning; distance head, larger variable boards, independent datasets and broader tasks remain |
| Separate learned-pool Critic evaluation | Experimental | Fixed held-out pools compare Critic, random, confidence and shortest-complete-route selection; Solver-sampled pools contain no search-inserted route and are reported separately from pools containing BFS answers; candidate ranking starts from identical state; final 3-seed report: `/tmp/jev-noesis-role-final-corrected.json` | Learned-pool pass@k / Critic = 59.4%, 65.6%, 71.9%; shortest-complete route = 56.3%, 65.6%, 71.9%; Critic's mean gain is 1.0 point across three seeds. Mixed-pool Critic is 75–84% vs 100% from shortest-complete route with guaranteed BFS answers. This is not a robust reflection result and must not be promoted. |

Verification for the correction currently recorded:

- `cargo fmt --all -- --check`: passed.
- `cargo check --all-targets`: passed.
- `cargo clippy --all-targets -- -D warnings`: passed.
- Praxis focus: `cargo test --manifest-path research/jev-lab/Cargo.toml --bin praxis_orchestration` — 17 passed.
- Noesis focus: `cargo test --manifest-path research/jev-lab/Cargo.toml --bin noesis_roles` — 6 passed.
- Research lab: `cargo test --manifest-path research/jev-lab/Cargo.toml --all-targets` — 105 tests passed.
- Controlled Noesis training/evaluation: `cargo run --release --manifest-path research/jev-lab/Cargo.toml --bin noesis_roles -- --output-dir /tmp/jev-noesis-role-final-corrected --report /tmp/jev-noesis-role-final-corrected.json --seeds 101,211,307` — completed; role artifacts loaded through the shared loader; approximately eight minutes on CPU.
- Trained artifact Engine smoke: `CGF_NOESIS_ROLE_DIR=/tmp/jev-noesis-role-final-corrected/seed-101 cargo test --test jev_modular_trained_engine_smoke -- --ignored --exact loads_and_executes_all_trained_noesis_roles_through_engine` — passed; each of five role checkpoints completed one bounded inference cycle and remained unverified.
- `cargo clippy --manifest-path research/jev-lab/Cargo.toml --all-targets -- -D warnings`: passed after fixing one new test lint and an existing `repeat().take()` lint.
- Earlier `cargo test --all-targets` snapshot: server HTTP 10/16, with six legacy client-tool/provider-cognition expectations failing. This was superseded by the language-only routing correction below; it must not be read as the current result.

## PPO, candidate isolation, and role-objective correction — 11 December 2026

| Requirement | Status | Evidence | Remaining work |
|---|---|---|---|
| Candidate-isolated Noesis role training | Implemented experimentally | `research/jev-lab/src/bin/noesis_roles.rs`; all candidates start from pristine state; recurrent state persists only within a candidate; permutation-order and train/inference equivalence tests cover five roles | Candidate-set attention remains a separate research model; neither establishes general reasoning |
| Praxis PPO update protocol | Implemented experimentally | `research/jev-lab/src/bin/praxis_orchestration.rs`; batched on-policy rollouts, multiple minibatch epochs, clipped policy/value losses, KL/clip/entropy/explained-variance metrics, target-KL stop and both clipping-branch regressions | Controlled 2,048-update runs remain 0% success for PPO/REINFORCE/actor-critic vs 63.28–66.41% task-aware heuristic; PPO clipping rarely activated |
| Praxis BC/DAgger, curriculum, and outcome fine-tuning | Implemented experimentally | Same file; three-seed 2,048-update BC/DAgger comparison, 256-episode held-out evaluations, learner-state DAgger labels and data hashes; PPO warm-start run | BC greedy 62.5–64.1% vs heuristic 63.3–66.4%; DAgger 62.1–64.5% with no consistent gain; matched PPO fine-tune fell to 23.4% on one seed; one synthetic family only, no counterfactual action labels or Engine integration |
| Distinct Planner and Reflector objectives, schemas, durable training, candidate lifecycle, and Engine advice | Partial | `research/jev-lab/src/bin/noesis_role_objectives.rs` pins both schemas, prepares each role separately, and exports native bundles; Reflector uses 4 candidate trajectories per maze, exact split hashes and atomic checkpoint/resume; `src/store/training_jobs.rs`, `src/main.rs`, `src/store/native_candidates.rs`, `src/store/expert_requirements.rs`, and `src/gaps.rs` validate both durable profiles, results, artifacts and explicit selection; schema 32 permits one immutable binary hash to be registered under multiple trainer identities; `src/engine.rs` loads selected pins and calls Reflector once after Planner output; `src/security.rs` grants task-scoped Reflector advice and separate Praxis verification | Seed-17 16/8/8 CPU Reflector run completed 64 updates; same-runner pool selection was 0.5/8 and terminal-action accuracy 0/8. A disposable CLI home completed both durable training jobs, registered and selected both real artifacts, then `ask --mode deep` loaded both, ran Planner and Reflector, and reached the independent verifier; it ended exhausted with an invalid incomplete route. Advice cannot alter the route. Checkpoint resume matches uninterrupted loss. The full durable lifecycle still lacks an automated regression, and neither role shows useful competence or independent evaluation |
| Candidate set-attention comparison | Experimental | `research/jev-lab/src/bin/noesis_candidate_set_attention.rs`; independent 1,185-parameter scorer vs 1,239-parameter permutation-equivariant set ranker, three matched seeds and fixed shared pools | Mean held-out selection 47.2% independent vs 38.9% set attention, 36.1% random, 100% shortest-valid verifier; set attention is slower on this CPU pilot and adds no demonstrated gain; guaranteed solution makes pass@8 uninformative |
| Language-only `/v1/chat/completions` path | Implemented; server workflow partial | `crates/cogfabric-server/src/lib.rs`, `src/agent/mod.rs`, `src/agent/process.rs`, `src/agent/unix.rs`, `src/fabric/unix/bootstrap.rs`, `protocol/bootstrap.fbs`, `src/security.rs`; plain-text validation, no tool selection or cognitive continuation, narrow `interface:llm.generate` grant propagated by authenticated, versioned host bootstrap | HTTP 16/16 and native-worker 8/8; does not replace client-tool orchestration with native multi-role Jev execution; durable sessions are absent |
| Final workspace verification for this batch | Verified within stated scope | `cargo fmt --all -- --check`; research-lab format check; `FLATC=/tmp/cogfabric-flatc-http-runtime/build/flatc cargo check --all-targets`; `cargo test --all-targets --quiet` (910 passed, 1 ignored in root library; integration targets passed); root strict Clippy; research-lab all-target tests (123 passed) and strict Clippy | Artifact-dependent real Engine workflows remain ignored; no provider/GPU inference or complete durable native multi-role server workflow was validated |

## Root workspace verification refresh — 2026-12-12

The earlier six HTTP failures are stale. Focused `cargo test -p cogfabric-server
--test http -- --nocapture` passes **16/16**. The complete current
`cargo test --workspace --all-targets --quiet` run passes **910 root-library
tests**, with one intentionally ignored test, and every workspace integration
target passes; the two ignored categories remain artifact-dependent Engine
smokes and installed OpenCode checks. `cargo fmt --all -- --check`,
`git diff --check`, `cargo check --workspace --all-targets`, and
`cargo clippy --workspace --all-targets -- -D warnings` pass.

This verifies current infrastructure and server contracts only. It does not
close the durable native Jev training/evolution lifecycle, task-level native
Praxis–Noesis integration, general cognitive capability, real-provider/GPU
execution, or independent quality and physical-resource evidence. Continue
with the persistent training-job/checkpoint path as the next implementation
milestone; keep candidate registration inactive until independent evaluation
and operator approval.

## Persistent native training-job ledger — 2026-12-12

| Requirement | Status | Evidence | Remaining work |
|---|---|---|---|
| Durable bounded job specifications, revisions and audit | Partial | `src/store/training_jobs.rs`, schema-13 migration, supervised `training-job execute`; `research/jev-lab/src/bin/noesis_roles.rs`; migration, descriptor, hash-pin, output-bundle, transition and audit tests; separate CPU format-2 jobs now trained all five Noesis roles | `create-prepared` builds queued specs from strict reports, with capability/source/license still supplied by the operator. Noesis single-role and Solver/Critic pair plus Praxis bounded outcome actor-critic optimizer recovery are implemented experimentally; other Praxis profiles remain unsupported. Same-runner metrics are not independent; outputs remain inactive until operator selection. |
| Checkpoint and output artifact persistence | Implemented as content-addressed file storage | Private job directories, SHA-256 checks, no-follow reads, immutable SQL inventory, 64 MB per-file and 1 GB total limits | This is local integrity/quota accounting, not hostile-owner isolation or host filesystem quotas; crash or audit failure may leave unreferenced files. |
| Explicit checkpoint continuation, cancellation and orphan recovery | Partial | Revision-checked state transitions; generic resume verifies saved checkpoint bytes; Noesis format-2 and bounded Praxis outcome actor-critic resumes validate versioned model/Adam envelopes and exact training identity; `src/training_supervisor.rs` gives the runner an inherited per-job OS lease, allowing an operator retry to recover a `running` job only after every lease holder exits; `tests/training_job_recovery_cli.rs`, `tests/training_job_pair_recovery_cli.rs`, and `tests/praxis_training_recovery_cli.rs` each kill a live CLI supervisor, confirm a second CLI is denied while the real runner retains the lock, then verify exact checkpoint adoption, one audit event per recovered/interrupted step, and a later persisted checkpoint for Solver, Solver/Critic pair, and Praxis outcome actor-critic respectively | Other Praxis trainer profiles are unsupported; tests exercise manual Linux retry, not automatic service restart or every crash boundary; legacy running jobs without leases cannot be auto-recovered; descendants can close inherited descriptors or create a new session, and hard filesystem/GPU bounds remain incomplete. |
| Held-out report recording and candidate handoff | Partial | `TrainingResult` binds same-runner report/artifact hashes; schema 16 separately records the pinned native Solver evaluator report against an inactive candidate and artifact | Evaluator executable SHA is self-declared; the evaluator remains semantically non-independent and is not an approval or safety gate. |

Focused recovery validation passes all three Linux CLI integrations for the
Noesis Solver, Solver/Critic pair, and Praxis outcome actor-critic profiles.
The full `cargo test --all-targets` run on 2026-12-12 passes 939 root-library
tests (one intentionally ignored), all enabled binary tests, and all integration
targets, including the all-role durable Noesis HTTP regression. The corrected
`modular_noesis::tests::artifact_roundtrip_binds_state_to_role_and_hash` regression
also passes; it now guarantees a changed digest even when the original begins with
`0`. `cargo fmt --all -- --check`, `git diff --check`,
`cargo check --workspace --all-targets`, and
`cargo clippy --workspace --all-targets -- -D warnings` pass. Artifact-dependent
Engine smokes and installed OpenCode tests remain intentionally ignored.

On 2026-12-14, `cargo fmt --all -- --check`, `git diff --check`,
`cargo check --all-targets`, `cargo clippy --all-targets -- -D warnings`, and
`cargo test --all-targets` pass with these recovery regressions included.
Optional installed-client and trained-artifact tests remain environment-gated.

That milestone is now implemented for single Solver candidates: schema 16
stores a separate evaluator report bound to the supplied evaluator binary,
candidate artifact and frozen input-only snapshot. Pair evaluation still has
only the trainer's same-runner report; neither report proves semantic
independence or neural safety. Praxis checkpoint recovery is implemented
experimentally for its bounded outcome actor-critic profile; other trainer
profiles remain unsupported.

## Content-bound Noesis training data — 2026-12-12

| Requirement | Status | Evidence | Remaining work |
|---|---|---|---|
| Role-scoped Noesis training and reproducible train/validation/test identities | Implemented experimentally | `research/jev-lab/src/bin/noesis_roles.rs`; `--role` trains one selected role plus the Solver teacher dependency; serialized split hashes bind consumed maze/episode values, with teacher checkpoint digest retained as separate lineage metadata; mutation and role-selection regressions | The current generator is synthetic and fixed-size. This records data identity but does not prove semantic independence, external provenance, or independent evaluation. |
| Noesis optimizer checkpoint, pair jobs, exact-update recovery, and pair evaluation provenance | Implemented experimentally | `crates/cogfabric-jev-model/src/training_checkpoint.rs`, `src/store/training_jobs.rs`, `src/store/noesis_pair_candidates.rs`, `src/main.rs`, `research/jev-lab/src/bin/noesis_roles.rs`; format-1 checkpoint metadata preserves old single-role decode and adds a distinct pair-run identity; trainer revision 0.1.6 pins the content-derived dataset, teacher weights, pair run hash and split hashes; durable runner caps pair runs at 3× updates/19,824 parameters, validates resume/adoption and direction-specific report contents, and stores both role artifacts plus the versioned pair contract as one inactive bundle. Pair preparation, format-2 create/execute, checkpoint recovery, inactive registration, explicit selection, and actual artifact startup/inference have completed in CPU smokes. The seed-991 four-case ablation measured forward success 0/4 in all message conditions and reverse route success 2/4 in all conditions. Schema 23 retains provenance-only evaluation reports. | Training-run and pair evaluation reports are not independent; pair report ledger is provenance only and its supplied evaluator binary digest is not execution attestation; multi-seed recovery and learned competence remain unestablished. Praxis optimizer recovery remains experimental for its bounded outcome actor-critic profile; other Praxis trainers remain unsupported. |

Verification: research-lab `cargo test --manifest-path research/jev-lab/Cargo.toml
--bin noesis_roles` passes all 17 role-runner tests; research-lab format check
and strict all-target Clippy pass. CPU smoke runs with seed 991 and 8/4/4 maze instances at one epoch
verified both all-role mode (five artifacts/identities) and `--role critic`
(Solver teacher plus Critic only). These runs only verified trainer/report
integration; the tiny held-out sample is not a capability result. The durable
format-2 supervisor now supports each role. Non-Solver role hashes bind the
Solver teacher lineage and derived episode split. Revision 0.1.3 added
`--prepare-only`, which writes a versioned identity report without training the
selected role; non-Solver preparation trains only its Solver teacher. A seed-7
8/4/4 Critic preflight reproduced the exact split hashes used by the earlier
durable run. `training-job create-prepared` validated that report and created a
queued 16-update, zero-GPU Critic job. A focused Critic
job-to-inactive-candidate-to-approved-Engine-inference test covers the new
registration/execution path. Same-runner held-out metrics remain
non-independent. Trainer revision 0.1.4 adds bounded, content-hashed Burn model
and Adam state checkpoints. The runner validates the checkpoint against the
durable job's immutable trainer, role, seed, learning-rate, budget and data
identities before restoring it, and records the last completed update on
supervisor interruption. Checkpoints are written every eight optimizer updates;
an interruption before the first checkpoint leaves the job interrupted without
resume state. A seed-113 CPU Solver smoke wrote a checkpoint after 8/8 updates
and a second invocation loaded it using the same dataset pins; the completed
step required no additional updates, so this is serialization/load evidence,
not an interrupted-process recovery test. Automated supervisor restart and
Praxis recovery remain open.

A real local CPU Critic workflow used trainer revision 0.1.2, seed 7, 8/4/4
instances, one epoch, 16 updates and 9,912 parameters. The durable job completed,
registered a 45,490-byte artifact as inactive v1, pinned it with operator
approval, loaded that pin in `cogfabric-server`, and completed one authenticated
Critic `/v1/jev/noesis-step` cycle. The response was unverified and included the
artifact hash. The same-runner candidate metric was 0.2157; it is a tiny
procedural diagnostic, not independent evaluation or a capability result.

## Solver metric and artifact consistency — 2026-12-12

The supervised completion path now records `solver_trajectory_success_rate` as
the Solver's primary held-out metric; candidate-set success remains a trainer
diagnostic and is not substituted for end-to-end route success. The parent also
requires the report parameter count to equal the parameter count in the
reloaded native manifest, in addition to enforcing the configured maximum.
`cargo test --bin cogfabric training_metric_tests` covers metric selection;
artifact/report validation remains part of the end-to-end training-job tests.

## Inactive native artifact registry and Engine bundle loading — 2026-12-12

| Requirement | Status | Evidence | Remaining work |
|---|---|---|---|
| Versioned native Noesis artifact registration | Partial | Schema-14 `native_model_candidates`, `Store::register_native_candidate`, `native-candidate register/list`; validates completed runner-pinned v2 Solver, Critic, Explorer, Planner or Reflector job, role-specific metric, result hashes, bundle, Flex-loaded role/architecture/parameter cap; immutable inactive rows and append-only audit | Same-runner evaluation is non-independent; separate evaluator reports are Solver-only; no activation or promotion |
| Execution of a registered bundle | Partial | `Store::native_candidate_bundle` revalidates provenance/content; `Engine::with_registered_modular_noesis_candidates` requires `model.select` and explicit approval; all five roles complete authenticated durable session steps and return `unverified`; guarded expected-revision replacement preserves in-flight `Arc` snapshots | No unload or evaluator-backed result verification; registry candidates remain inactive |
| Schema migration and registry integrity | Implemented | v13→14 migration, atomic conflict rollback, duplicate job rejection, immutable/inactive-state triggers, artifact tamper checks and role/architecture validation | Same-user DB/file modification remains detectable integrity failure, not hostile-owner isolation |

Focused verification: `cargo test --lib store::native_candidates::tests` and
`cargo test --lib execution_settings_tests::modular_noesis_critic_loads_independently_and_carries_state` pass. The small Solver integration uses a synthetic untrained initialization serialized as an artifact fixture; it verifies loading and inference plumbing only, not a trained candidate or useful competence.

## Server startup selection of registered Noesis candidates — 2026-12-12

| Requirement | Status | Evidence | Remaining work |
|---|---|---|---|
| Operator-pinned candidate service loading | Partial | `crates/cogfabric-server/src/main.rs`: repeated `--native-noesis-candidate ID@VERSION` keeps its legacy one-per-role path; repeated `--native-noesis-current-selection CAPABILITY@ROLE` can startup-load up to 32 exact current pins into a capability+role keyed population. Engine also cold-loads the exact current selection on first task use into a bounded 32-entry LRU; explicit expected-revision reload/unload remains available, Store revalidates artifact and selection pins, and clients cannot choose candidates. A regression unloads a selected candidate, cold-loads it on the next task, then rolls back and cold-loads the prior selection | Residency is bounded by entry count only, not artifact bytes or measured VRAM; automatic quality ranking, result verification and independent evaluator linkage remain incomplete |

`crates/cogfabric-server/tests/native_candidate_startup.rs` covers missing
selection/approval denials. Core tests cover bundle provenance, explicit
`model.select`, native execution and audit identity; `tests/http.rs` exercises
the registered Solver candidate through the authenticated route. The
`/v1/jev/noesis-step` route returns `verified=false` and leaves the registry
record inactive.

## Episodic memory and reviewed project lessons — 2026-12-14

| Requirement | Status | Evidence | Remaining work |
|---|---|---|---|
| Typed, durable episode records | Implemented | Schema 15 and `src/episodic_memory.rs`: terminal task ID/status/mode, SHA-256 hashes of objective, result and bounded task-event evidence, origin, operator tags, record checksum; schema 35 preserves old record checksums and labels new records; active retrieval rechecks the exact source task snapshot; raw task content is never copied | Hashes detect source changes but do not establish evidence truth or task correctness |
| Best-effort capture after compiled verification | Implemented for structured criteria and Maze4x4 | `Engine` calls `capture_verified_episodic_memory` only after a completed outcome; Store requires an exact verifier event and independently rechecks the persisted result with the parsed Rust criterion or Maze4x4 checker; record, origin audit and task event commit atomically; duplicate capture is idempotent and failures do not change task status | Other verifier families are not captured; best-effort storage errors are not surfaced in the task response; hashes and checker events do not establish semantic lesson truth |
| Operator publication, search and revocation | Implemented | `episodic-memory-publish/search/show/revoke`; Store methods require `human-cli`, tags/notes and result/evidence bytes are bounded, immutable record/tag/audit tables and separate append-only revocation ledger | Episodes themselves remain metadata-only; useful text must be separately authored as project memory |
| Episode-backed lesson proposal, review and publication | Implemented | Schema 25 `project_memory_proposals` and append-only proposal events; `project-memory-propose/proposals/proposal-show/review/publish-proposal`; proposals require at least one explicitly selected active terminal episode, retain only hash-only source metadata, preserve unverified source status, and remain outside Engine context until separate human approval and publication; publication rechecks exact profile and source snapshots in one SQLite transaction; migration/rollback, immutable-event, stale/revoked-source, privacy and CLI lifecycle tests | Operator-authored lesson claims remain untrusted and may be false; review provenance records the human decision but does not independently verify claim truth or make evaluation evidence |
| Bounded published-lesson retrieval | Implemented | `project-memory-search <query> --project <id@version>` and shared `project_memory::context`; deterministic token overlap over each exact explicitly selected profile's latest published revision; CLI search bounds query to 256 bytes/16 terms, 16 profiles and 100 results; task context caps query terms at 16 and projected bytes; claim-level revoked evidence filtering; stale source validation; retrieval pins include query hash, matched terms and selected claim IDs without raw query text; cross-profile, latest-revision, revocation, privacy, task-context ranking and CLI tests; six-case project-authored fixture `tests/fixtures/project_memory_retrieval_v1.json` reports precision@3 1.000 and recall@3 0.667 | Corpus is small and not independently authored/reviewed; alternate wording misses; lexical overlap does not establish relevance or truth; no vector/BM25 retrieval |
| Reuse operator-authored episode lessons in later task context | Implemented experimentally | `EvidenceKind::EpisodicMemory`, `Store::publish_project_memory`, `Store::latest_project_memory_from`, `project_memory::context`, `Engine` and `agent::session_context`: episode ID/checksum, source-task status/mode/objective/result/evidence digest and exact source-task project-profile snapshot are checked at publish and active retrieval; only claims matching the task query from an explicitly selected project revision are projected, complete and within the context byte budget; retrieval pins identify the query hash and selected claims; engine/store/session context preserve untrusted-data framing and claim-level revocation | Lesson content is operator-authored, not automatically extracted or independently verified; lexical retrieval can omit relevant claims with alternate wording; surviving claims retain the immutable revision checksum |
| Memory cannot authorize a capability or verify its own claim | Implemented experimentally for the Maze4x4 Engine route | `src/engine.rs::adversarial_project_memory_cannot_grant_capabilities_or_verify_a_maze_route` supplies a valid false-verification/shell-request claim; the trace records it as untrusted, Rust grants only `maze.solve`, and `maze4x4/v1` rejects the native proposal | Negative coverage is limited to this task family and route; verify source-task snapshot hashes at retrieval before project-memory projection |
| Project profile, memory revision, and episode revocations share a task snapshot | Implemented experimentally | `Store::project_task_context_snapshot` reads all three from one SQLite transaction; `episodic_memory::tests::project_task_context_keeps_one_sqlite_snapshot_across_episode_revocation` uses two WAL connections to show complete pre- and post-revocation views | Project-memory projection and trace serialization happen after the transaction closes, from immutable values; the transaction pins which revocations the task observes |
| Migration, integrity and privacy checks | Implemented | v14→15 episode migration and v24→25 proposal migration/rollback tests; schema quotas, tamper rejection, revocation and proposal-event immutability, oversized-content refusal, permission denials, and real CLI workflow tests | Local database owner can still alter files; checksums detect accidental/unauthorized edits but are not signatures or hostile-owner isolation |

Retrieval of an episode returns metadata and hashes only. It does not mark a new
task verified, grant a capability, or authorize a model selection. An operator
may cite an active episode from a typed project-memory fact; later Engine tasks
receive that fact only under its exact selected project profile and existing
untrusted-data boundary. No raw episode content is copied into the lesson.

## Frozen Noesis Solver snapshot and separate evaluator — 2026-12-12

| Requirement | Status | Evidence | Remaining work |
|---|---|---|---|
| Versioned input-only held-out snapshot | Partial | `research/jev-lab/src/noesis_maze_snapshot.rs` and `prepare_noesis_solver_snapshot`: bounded 4×4 cases contain only IDs/endpoints/walls; exact-byte SHA-256, strict fields, connectivity/duplicate checks, no-follow reads and create-new read-only output | Snapshot lifecycle is operator-run and not pinned into training-job specs; synthetic generator has no external source or semantic independence review |
| Separate native Solver evaluation executable | Partial | `noesis_solver_evaluator`: verifies artifact/snapshot hashes, Flex-loads fixed Solver architecture, performs bounded CPU rollout and independently checks route legality/goal arrival; report binds executable, artifact and snapshot hashes; CLI ingestion compares that digest with a supplied bounded regular executable file; schema 16 stores bounded report bytes as inactive-candidate provenance | Binary identity is only operator-supplied hash evidence, without signature or trusted-build attestation; `independent_evaluation=false` remains correct; no neural safety evaluation or task-level verification |
| Real small-scale train-register-serve workflow across Noesis roles | Experimental | Five separate CPU format-2 jobs, trainer revision 0.1.3, seeds 111/222/333/444/555, 8/4/4 synthetic 4×4 instances, one epoch, 9,912 parameters; all registered as inactive v1 and exact versions loaded in one approved server process; authenticated durable create/step/close completed for Solver, Critic, Explorer, Planner and Reflector; `crates/cogfabric-server/tests/http.rs::modular_noesis_http_runs_and_closes_durable_sessions_for_all_roles` covers the five-role session API with CPU fixtures | Tiny same-runner held-out samples are not independent and show no useful competence; fixture test does not replace trained-artifact coverage; no multi-role reasoning loop, normal Engine task integration, independent evaluation for four roles, generalization, or measured utility |

The supervised runner's own 8-case route score was 0.375. The separate
evaluator scored the same trained artifact at 0.5 (4/8) on an 8-case snapshot
prepared before the supervised run. These scores use different generated case
sets and are not a controlled comparison. The report's evaluator executable,
snapshot and artifact hashes are recorded in the run output; it states
`independent_evaluation=false` because semantic or external-source independence
has not been established. Root workspace checks passed after this addition; the
research-lab all-target tests, strict Clippy and format checks also passed.

## Inactive candidate evaluator-report ledger — 2026-12-12

| Requirement | Status | Evidence | Remaining work |
|---|---|---|---|
| Durable operator recording of separate Solver reports | Partial | Schema 16 append-only `native_model_candidate_evaluations` and event ledger; `native-candidate record-evaluation ... --evaluator-binary PATH --approve`; fixed report contract, supplied-binary digest match, false independence flag, exact report SHA/BLOB, candidate version/artifact binding, quotas, integrity-checked show/list/export | Binary is operator-supplied without signature or trusted-build attestation; semantic/external-source independence and neural safety evaluation remain unproven; no activation or promotion gate |
| Migration and integrity behavior | Implemented | v15→16 transactional schema migration, immutable rows/events, duplicate and mismatch rejection, malformed/inconsistent report checks, artifact/report tamper checks and migration rollback test | Database owner can bypass triggers; integrity hashes detect content changes but do not provide signatures or hostile-owner isolation |

The ledger records provenance only. It does not activate, promote, or mark a
candidate safe or independently evaluated.

## Frozen Solver→Critic pair route evaluator — 2026-12-13

| Requirement | Status | Evidence | Remaining work |
|---|---|---|---|
| Separate pair evaluation on a frozen input-only snapshot | Partial | `research/jev-lab/src/bin/noesis_pair_evaluator.rs` and `noesis_pair_evaluation.rs`: validates the format-1 outer pair bundle and either versioned one-way or bidirectional embedded contract; legacy v1 runs Solver→Critic with learned/zero-message controls, while v2 additionally runs the feedback Solver with learned, zero and deterministic next-case-cyclic shuffled Critic messages; every route is checked independently for legality and shortest length; bounded report pins pair, role checkpoints, contract, snapshot and evaluator hashes and records per-case hashes plus inference counts; four CLI integration tests cover both contract paths and hash/contract denials | Uses one greedy route rather than a Critic candidate pool; report says `independent_evaluation=false`; external snapshot provenance and promotion gate remain absent. Actual v2 CPU artifact on a fresh 8-case generated snapshot scored 0/8 verified routes under learned, zero and shuffled feedback conditions; this validates evaluator compatibility, not competence or communication benefit |
| Persist pair reports against immutable registered candidates | Implemented experimentally | Schema 23 in `src/store.rs`; `src/store/noesis_pair_candidates.rs` validates v1/v2 report against the embedded one-way/bidirectional contract, including per-case feedback candidate hashes, booleans, call counts, shuffle strategy and exact aggregate rates; binds component/pair/job/artifact identities and evaluator digest, bounds report/evaluator bytes, and retains exact report bytes/hash; explicit `model.register` approval, immutable row/event triggers, integrity-checked read/list/export; tests cover both contract paths, invalid feedback aggregates/cases, duplicate, malformed/mismatched/unapproved reports, immutability, corruption detection and selection independence; a real CPU-trained v2 pair report was recorded with exact hash while candidate remained inactive | Provenance only: the CLI records a caller-supplied evaluator binary digest, not a trusted execution attestation; `independent_evaluation=false`; ledger does not gate selection; fresh synthetic score was 0/8 under all feedback conditions. |

The legacy top-level metric is the fixed task's verified route rate after
Critic acceptance. V2 reports also include a separate route-success summary for
the feedback Solver under learned, zero, and cross-case shuffled Critic messages.
Neither metric establishes useful communication, arbitrary candidate ranking,
neural safety, or general reasoning competence.

Repository verification for the ledger slice: `cargo fmt --all -- --check`,
`cargo check --all-targets`, and `cargo clippy --all-targets -- -D warnings`
pass. `cargo test --all-targets` passes, including 961 library tests (2
ignored), CLI and server tests, and restore migration coverage. An initial run
exposed an outdated restore fixture that left schema-23 tables in place while
simulating schema 5; the fixture now drops those additions and asserts schema
23, and the targeted restore test passes.

## Native candidate options in capability-gap preparation — 2026-12-12

| Requirement | Status | Evidence | Remaining work |
|---|---|---|---|
| Discover registered native maze Solver candidates through capability lookup | Partial | `src/registry.rs::lookup` adds a separately bounded `native_candidate_options` projection for exact `maze.solve` Solver candidates, filters the integer candidate sequence against the requested semver range, and exposes candidate/version/architecture/artifact/task-schema pins; each option is non-executable through the catalog and records that Engine loading requires a current selection and operator approval, while runtime load state and quality are not inferred and no permission is granted; regression confirms version filtering and that lookup creates no skill or expert-audit rows | Projection covers only the fixed Maze4x4 Solver contract; it does not install a manifest, load a model, dispatch an expert or grant task capabilities |
| Surface and explicitly select an exact native Solver from a recorded gap | Partial | `src/gaps.rs` filters the bounded candidate registry by exact capability and `inactive` state; `native-candidate select-from-gap` requires explicit approval/current revision, revalidates the recorded gap plus exact `maze.solve` Solver identity and artifact, atomically appends the selection pin and task trace with gap checksum, and leaves permissions unchanged; `src/store/native_candidates.rs` trains/registers a CPU fixture, selects it from the gap, then routes a subsequent Engine maze task through the pinned artifact; CLI negative regression rejects missing approval and non-option IDs | Supported only for `maze.solve` Solver; durable selection does not load a live server; no pair-candidate gap options, generic Praxis expert dispatch, or dynamic expert/provider activation |
| Keep native options separate from available capabilities and permissions | Implemented | `available_now` still derives solely from reviewed skill/provider registries; preparation creates no candidate or permission; selection requires separate explicit operator approval and grants no task permissions; regression verifies exact identity and current-selection revision | Broader capability-to-expert routing remains incomplete |

Native candidates shown in the gap response remain unverified options. The
specific `maze.solve` path can now pin an exact option for later startup and
execution; the selection does not prove competence, load a live process, or
grant capabilities.

## Live native trainer cancellation — 2026-12-12

| Requirement | Status | Evidence | Remaining work |
|---|---|---|---|
| Stop a live trainer after external operator cancellation | Partial | `src/training_supervisor.rs` polls the persisted job revision every 100 ms; a state/revision change kills and waits on the supervisor-owned child handle; `tests/training_supervisor_cancel.rs` invokes cancellation through a separate CLI process and verifies the child exited and the durable state stayed `cancelled` | Polling adds bounded SQLite read load; a child process tree is not isolated or killed as a group; DB-owner tampering, process crash recovery, GPU limits and compatible optimizer/RNG resume remain open |

Cancellation uses the live `Child` handle owned by the supervisor. No PID from
SQLite, a model report or user-supplied payload is signaled.

## Native model selection and rollback pins — 2026-12-12

| Requirement | Status | Evidence | Remaining work |
|---|---|---|---|
| Persist exact native candidate selection history | Partial | Schema 17 `native_model_selections` is append-only and bounded; operator `select` pins candidate ID/version/artifact SHA under capability+role with compare-and-swap revision; `current-selection`/`selection-history` inspection and startup loading resolve the current pin | Selection updates do not atomically change the in-process Engine map; candidates remain marked inactive; task-level selection migration and production approval are absent |
| Roll back to an earlier native selection | Partial | `native-candidate rollback` appends a new revision referencing an earlier exact selection; Store revalidates the candidate bundle and rejects stale revisions, mismatched capability/role, wrong artifact, and non-earlier targets for Noesis and Praxis | Rollback is an experimental startup pin, not candidate promotion or neural safety approval |
| Reject or retire ineffective native candidates | Partial | Schema 52 adds an immutable, bounded disposition ledger; `native-candidate dispose` requires explicit `--approve` and a reason; `native-candidate disposition` inspects the record; Store refuses rejection after any selection and retirement while currently selected; disposed artifacts cannot be newly loaded, selected, or restored by rollback; focused tests cover API rejection, active-candidate protection, v51 migration and CLI approval/argument validation | Disposition does not revoke a candidate already resident in another Engine; no automated quality threshold or candidate pruning policy exists, and artifact bytes remain retained for provenance |
| Guard selected-candidate startup loading | Implemented | Server requires explicit approval, resolves exact current Noesis and Praxis pins, rechecks candidate version/hash and full artifact bundle, and loads candidates into Engine; authenticated expected-revision routes can atomically replace or unload loaded Praxis and Noesis roles after active durable sessions close; responses remain unverified | In-flight `Arc` snapshots may finish after unload, so physical memory release is not guaranteed; aggregate residency accounting, incompatible-state migration and ordinary task-level candidate routing remain absent |
| Execute registered Praxis candidate over HTTP | Partial | `crates/cogfabric-server/src/lib.rs` exposes authenticated bounded `/v1/jev/praxis-step`, SQLite-backed durable session create/step/close, and guarded `/v1/jev/praxis/unload`; Engine checks finite feature bounds and exact artifact observation/action schema; session state is pinned to model ID, artifact hash and candidate selection, with atomic single-writer claims and a 64-step cap; tests cover auth/schema/dimension denial, continuation, stale-pin rejection, active-session unload refusal, and inference denial after unload | No integration with broader task orchestration, tools or independent verification; the trained candidate scored 0/8 on its same-runner test split; aggregate residency limits remain absent |

## Gap-linked Noesis pair options and selection — 2026-12-13

| Requirement | Status | Evidence | Remaining work |
|---|---|---|---|
| Surface and explicitly select an exact Solver/Critic pair from a recorded gap | Partial | `src/gaps.rs` filters the registered pair catalog only for `noesis.solver_critic_pair.maze4x4.v1` and reports exact inactive artifact, run and contract pins; `native-candidate select-pair-from-gap` requires explicit approval and expected selection revision; Store revalidates gap event checksum, task, capability, inactive candidate and artifact provenance in the selection transaction, then writes the immutable pair pin and task audit event atomically; Engine startup retains selection ID/revision/action on pair identity, route trace and `native_pair_task_pin`, rechecks selection after artifact loading, and rejects stale pins; reload identity and task-trace regressions cover provenance | Limited to the fixed Maze4x4 pair capability; selection is not generic expert dispatch, competence verification or a permission grant |

Pair options remain separate from `available_now`, which is still derived from
reviewed skill/provider registries. The selected candidate remains registered
as inactive and requires an explicit later operator-controlled Engine load.

## Praxis maze executor training, candidate lifecycle and Engine routing — Partial / Experimental, 2026-12-13

| Requirement | Status | Evidence | Remaining work |
|---|---|---|---|
| Define a task-specific Praxis observation/action contract for ordinary maze routing | Implemented experimentally | `crates/cogfabric-jev-model/src/praxis_task_schema.rs` defines a bounded 4×4 wall/start/goal observation, exact loaded Solver/pair availability, remaining-call budget and three actions (Solver, Solver/Critic pair, reject); the artifact manifest binds exact schema IDs and 52/3 dimensions; Engine accepts only the registered `maze.executor.dispatch.v1` capability, enforces route availability, pins artifacts, counts Praxis and Noesis calls/cycles, and sends the selected action to the matching route; `maze4x4/v1` remains the only verifier | Requires selected artifacts and explicit operator approval at startup; model utility and learned competence remain unproven |
| Train a candidate through the durable task-specific Praxis profile | Experimental | `src/store/training_jobs.rs` pins trainer/schema, split, CPU, parameters and update budget; the CLI validates preparation reports, runner descriptors and artifacts; the runner persists job/runner/data-bound Burn model and Adam checkpoints after each update; the supervisor adopts an orphan checkpoint only after acquiring the job lease; registration validates completed schema and provenance | No independent evaluator or evidence of useful competence |
| Register and execute an exact task-specific Praxis artifact | Implemented experimentally | Inactive registration/reload regressions and a CPU Engine integration test load the exact 52/3 schema candidate with Solver and Solver/Critic fixture routes available; the test checks the route trace and Praxis artifact pin, rejects wrong-schema bundles, and requires independent `maze4x4/v1` verification if a Noesis route is selected; an opt-in server test loaded the real selected CPU-trained Praxis candidate, routed an ordinary maze API request to a selected fixture `maze.solve` candidate, and recorded Praxis and Solver selection IDs/revisions/actions, model pins, 2 calls, 4 cycles and the independent checker rejection; the current pair branch also carries exact selection ID/revision/action on its route and task pin and rejects stale selection provenance | The model may choose rejection, so the fixture test does not prove both Noesis branches execute; the dispatched Solver was a fixture and its proposal was rejected; the real Praxis test is opt-in because it needs a retained selected candidate home; independently trained Noesis execution and useful route selection remain open |

Validation evidence: a real supervised 2,000-update CPU job was killed after
its first local checkpoint, then relaunched. The Rust supervisor acquired the
released OS lease, adopted checkpoint step 5, resumed the pinned runner, and
completed job revision 4. Its full held-out report was byte-for-byte JSON equal
to an uninterrupted run with the same seed and dataset pins. The report's 100%
score was agreement with the deterministic teacher on only four generated test
cases; the evaluator is same-runner and not independent, and this result proves
neither executor quality nor neural safety or reasoning competence. The
registered artifact remains inactive.

Verification on 2026-12-13: `cargo fmt --all -- --check`,
`cargo check --all-targets`, `cargo test --all-targets` (970 root library tests
passed, 2 ignored; all enabled CLI, server and integration targets passed), and
`cargo clippy --all-targets -- -D warnings` pass. The focused Engine route and
task-policy regressions pass. The isolated trainer's format, four unit tests
and strict target Clippy pass. These use fixture artifacts and do not show that
the trained candidate makes useful choices. Artifact-dependent and installed
client tests remain ignored.

Schema 17 selection history is a reversible operator deployment choice. It does
not mutate the immutable candidate record or declare the artifact safe.

## Praxis dispatcher snapshot evaluator and immutable report ledger — 2026-12-13

| Requirement | Status | Evidence | Remaining work |
|---|---|---|---|
| Fixed and Moving AI input-only Praxis snapshots with standalone evaluator | Partial / Experimental | `research/jev-lab/src/praxis_maze_evaluation.rs` and `src/bin/praxis_maze_evaluator.rs`: fixed 18-case snapshot remains supported; `snapshot-moving-ai` parses bounded Moving AI room maps/scenarios and records source URLs, uncompressed source hashes, ODbL attribution/citation and deterministic 4x4 crop rules; `.`, `G`, and `S` are passable while `W` and other symbols are blocked; disconnected local crops are skipped; a real `8room_000` import produced 10 accepted inputs (snapshot SHA-256 `a4ee6bc7309e50bc1dd25923d96247d5de05edb9d7f033bee38b7855abc2910e`); external inputs can be CPU-evaluated and reports keep the snapshot digest/generator identity | Cropping may alter global paths and Moving AI's diagonal cost model is discarded; endpoint annotations do not label CGF dispatch choices; availability and teacher labels remain CGF-authored; no independent learned evaluation or trusted execution |
| Persist and replay-check Praxis evaluator reports for inactive candidates | Implemented experimentally | Fixed report ledger remains schema 24; external Moving AI ledger is schema 29 with append-only events; `native-candidate record-praxis-evaluation`, external run/record and show/list/report/snapshot/source retrieval commands; binds exact candidate artifact/schema and evaluator digest; Rust replays every case from the exact artifact; external insertion additionally requires exact map/scenario bytes matching snapshot SHA-256 fields and stores those bytes (≤16 MiB each), with integrity-checked retrieval; bounded quotas; duplicate, malformed, mismatched and fabricated outputs rejected; schema-28 migration and replay tampering covered; candidates remain inactive | Source URLs, source identity and evaluator execution are caller claims; no domain review, independent evaluation, trusted execution, selection/promotion gate or minimum-quality policy; authored dispatch labels and availability remain a synthetic contract |

Focused validation: Praxis evaluator unit tests, exact inactive-candidate
record/read/duplicate/approval checks, schema-23 and schema-28 migrations, and
candidate-output replay/tampering checks pass. Full release gates remain tracked
in the queue.
Root `cargo fmt --all -- --check`, `cargo check --all-targets`,
`cargo test --all-targets` passed (library: 1,015 passed, 2 ignored; all other
targets passed), and strict all-target Clippy passed; after the request-struct API cleanup, focused external replay,
schema-28 migration, restore CLI, and strict Clippy checks passed again. The
research workspace all-target check, tests (all passed) and strict Clippy passed;
its edited evaluator file passes `rustfmt --check`. Workspace-wide research fmt
still reports pre-existing formatting drift in `noesis_graph_path.rs`.
Teacher agreement is a small synthetic task metric and must not be presented as
independent evaluation or model competence.

## Release audit verification — 2026-12-14

The standalone `research/jev-lab` workspace passed `cargo fmt --manifest-path
research/jev-lab/Cargo.toml -- --check`, all-target `cargo check`, strict
all-target Clippy and all-target tests. The pinned FlatBuffers compiler was
built using `scripts/build-flatc.sh` at the pinned upstream revision
`7e163021e59cca4f8e1e35a7c828b5c6b7915953` (version 25.12.19). With that
compiler, root `cargo check --all-targets` confirmed generated bindings match
the reviewed bundle, and `cargo test --test protocol_bundle` passed both tests.
This verifies the research workspace and bundled compiler/runtime pairing only;
it does not close the end-to-end, live backend, hardware, migration or broader
security release gates listed in `docs/IMPLEMENTATION_QUEUE.md`.

## Managed-load resident target preflight — 2026-12-14

`resource_scheduler::Configuration::require_resident_target` validates a
requested trusted endpoint/model against the canonicalized resident catalog.
`residency::lifecycle::run_internal` applies it to every configured model before
any provider mutation, and the `residency-managed-load` CLI applies it to its
exact target before provider contact or task creation. Empty resident catalogs
retain the prior behavior. The checks establish operator-declared target
coverage only; they do not dynamically reserve capacity, verify provider-loaded
weights or attest physical memory.

Regressions verify listed target acceptance, model/endpoint mismatch rejection,
empty-catalog compatibility, and CLI denial before provider contact or task
creation. The Praxis recovery integration test also now compares against the
final checkpoint after the child is reaped, avoiding a race with a newer
checkpoint written after an earlier file sample while retaining exactly-once
event assertions for the adopted and final persisted checkpoints.

## Managed receipt resident-catalog binding — 2026-12-15

**Status: Partial.** `resource_scheduler::Configuration::resident_reservation`
creates a canonical binding from the complete resident-catalog digest, the
aggregate declared host/device footprint for the exact target, and its
canonical endpoint/model. Managed receipt format 3 stores that binding while
formats 1 and 2 remain backward-compatible. The managed-load CLI and both
on-demand and configured task lifecycles create receipts with the binding;
release intent and completion evidence preserve it. First-use reuse and
restoration compare the receipt against the active catalog and reject stale or
missing bindings before inference. Static pool allocation remains charged once
for the pool lifetime; this binding does not measure provider memory or alter
physical residency.

Tests: `resource_scheduler::resident::tests::managed_reservation_pins_canonical_catalog_capacity_and_exact_target`,
`residency::lifecycle::lazy::resident_binding_tests::reused_managed_receipt_requires_the_exact_current_resident_catalog`,
`tests/managed_residency.rs::two_managed_loads_release_and_provider_id_reuse_advance_the_exact_cohort_digest`,
and `tests/native_lifecycle.rs::ordinary_task_reuses_preloaded_receipt_and_catalog_drift_denies_before_inference`.
The managed integration verifies two configured model loads, exact per-target
bindings, durable receipt reuse by a separate release CLI process, and binding
retention in release evidence. Changed-catalog denial is covered at the
on-demand receipt validator and now by ordinary task execution after SQLite
reopen. The new integration reaches a Language Interface clarification outcome
from a preloaded receipt without another provider load, rejects a changed
catalog before a second inference dispatch, and releases the receipt after
reopening the database. It also exposed and fixed preflight passing the
`/api/v1/models` inventory URL where the catalog requires the `/api/v1` base.
Native chat adapters now map only `interface` and `synthesizer`; cognitive
roles cannot be routed through conventional LLM calls by these adapters. This
integration proves lifecycle wiring and denial ordering, not a completed
Noesis answer, provider identity, weight identity, or physical memory
enforcement.

Validation on this revision: `cargo fmt --all -- --check`,
`cargo check --all-targets`,
`RUST_MIN_STACK=16777216 cargo test --all-targets --quiet -- --test-threads=1`,
`cargo clippy --all-targets -- -D warnings`, and `git diff --check` pass. The
all-target run passed 1,060 library tests and 28 server library tests; the
repository's artifact-dependent, external-client and hardware-gated tests
remain ignored when prerequisites are absent. No live provider or physical
memory behavior was tested.

## Configured resident pool restart accounting — 2026-12-15

**Implemented for configured pool restart and restoration probing; Partial for
full Engine continuation.**
`resource_scheduler::resident::tests::configured_pool_reopen_and_restoration_probe_charge_residents_once`
creates a persistent configured pool with one 60-host/65-device resident
declaration, completes a 20/20 working reservation, drops the pool and Store,
reopens SQLite, performs the read-only restoration probe, and constructs a new
pool. It verifies the new pool ID with the same catalog digest and static
resident base, then runs a second working reservation and confirms the
snapshot returns to the resident base after completion. The resource intent
records the resident allocation and digest separately from the working
allocation. This catches accidental carry-over or double charging across pool
instances. It does not execute continuation admission or attest physical
provider memory.

Validation for this slice: all nine resident unit tests passed, including the
restart regression; `cargo fmt --all -- --check`,
`cargo clippy --all-targets -- -D warnings`, and `git diff --check` passed. The
full all-target test suite was not rerun for this test-only addition.

## Checkpoint adoption process death and retry — 2026-12-14

`src/store/training_jobs.rs` adds a test-only barrier after the content-addressed
checkpoint blob is published and synced, before the SQLite state transition.
`process_death_after_checkpoint_blob_publication_is_retryable` launches itself
as a child test process, waits for that barrier, kills the child, then confirms
the job remains `running` with no checkpoint reference/event and the exact blob
survives. Retrying adoption from the parent reuses that blob, checkpoints the
job, and records one event. The shared barrier also covers the completion
transaction: `process_death_after_training_result_publication_is_retryable`
kills a child after both result/evaluation blobs have been synced, confirms the
job remains checkpointed without a result or completion event, then retries and
verifies both blobs and exactly one completion event. The barrier is compiled
only under `cfg(test)`.

`tests/training_job_recovery_cli.rs` independently verifies the exact orphan
checkpoint is adopted by the CLI and used to resume the pinned Noesis runner.
Together, the store crash-window tests and CLI recovery test cover checkpoint
adoption and completion file publication before transaction commit, plus
subsequent retry and orphan recovery. Additional subprocess tests kill after
queued-job start and cancellation transactions commit; reopening verifies the
state and single audit event, while retry from the stale revision is refused.
They do not cover process death at every other training transition or automatic
restart.

`process_death_after_training_failure_commit_keeps_one_failed_event` adds the
terminal failure boundary: the fixture job is first started, then a child
commits `failed` with the fixed `test_failure` reason and is killed after
commit. Reopening verifies the terminal state and one failure event; retry from
the pre-failure revision is refused without appending another event. The
transition still exposes only bounded reason codes, not arbitrary failure text.

`process_death_after_training_interrupt_commit_keeps_one_interrupted_event`
and `process_death_after_training_resume_commit_keeps_checkpoint_pin` cover the
other ordinary recovery transitions. The interruption case reopens an
`interrupted` job and verifies one event plus stale-revision refusal. The resume
case starts and checkpoints a fixture job, kills the child after the
`checkpointed → running` transaction, then confirms checkpoint digest, byte
count and step remain pinned, the resume event occurs once, and retrying the
old revision is refused. These do not replace the format-2 orphan lease-owner
recovery tests or establish automatic restart.

`process_death_after_orphan_recovery_commit_keeps_one_interrupted_event` now
uses a pinned format-2 Noesis job and a child-held `TrainingRunLease`. The child
commits orphan recovery, writes the commit marker, and is killed while retaining
the lease. Reopening confirms one exact orphan-recovery interruption event,
terminal revision, stale-revision refusal, and OS lease release after child
death. Existing CLI recovery tests separately refuse a live inherited runner
lease before changing the job. This covers the no-newer-checkpoint recovery
branch; adoption of a newer orphan checkpoint still has different state and
artifact semantics.

Validation on this revision: `cargo fmt --all -- --check`,
`cargo check --all-targets`, `cargo test --all-targets`,
`cargo clippy --all-targets -- -D warnings`, and `git diff --check` pass. The
all-target suite reports 994 library passes, 2 ignored, 16 binary passes and all
executed integration targets passing. Existing artifact-dependent and
installed-client tests remain ignored. Automatic supervisor restart is not
implemented.

## Inactive candidate registration after process death — 2026-12-14

`register_native_candidate` now returns the existing candidate if registration
was already committed for the same completed job and every immutable job,
trainer, architecture, artifact and evaluation pin still matches. A mismatch
fails closed; retry does not allocate another version or append another event.
`completed_praxis_maze_dispatch_job_registers_as_exact_inactive_candidate`
uses a file-backed store and kills a child at a test-only barrier immediately
after the registration transaction commits. Reopening confirms one inactive
candidate and one `registered_inactive` event; retry returns the same candidate
and preserves those counts. The barrier is compiled only under `cfg(test)`.

`register_noesis_pair_candidate` now applies the same exact-pin retry rule to
Solver/Critic pair candidates. `pair_candidate_registration_is_atomic_inactive_and_pinned_to_one_completed_job`
uses a file-backed job, kills its child after the transaction commits, and
verifies reopening and retry return the same inactive pair with one registration
event. A mismatch in the pair-run or contract digest fails closed.

Pair evaluation recording is also retryable by the exact candidate and report
hash. `record_noesis_pair_candidate_evaluation` returns the previously
validated evaluation instead of appending a duplicate event. Its file-backed
subprocess regression kills the child immediately after report/event commit,
then verifies the report and single event survive and replay returns the same
evaluation ID. The test-only commit barrier is not included in production.

Pair selection and rollback are revision-guarded append-only transactions.
`pair_selection_and_rollback_survive_process_death` kills the selector after
revision 1 commits, verifies a stale revision-0 retry cannot extend history,
then creates revision 2 and kills the rollback child after revision 3 commits.
Reopening shows the exact rollback target and a stale revision-2 retry leaves
history at three entries. Candidates remain inactive; this records the host
selection pin and does not prove process loading or Engine activation.

Native single-candidate selection and rollback have the same process-death
coverage in `completed_praxis_maze_dispatch_job_registers_as_exact_inactive_candidate`.
The test kills a child after revision 1 selection commit, reopens the file-backed
database, and confirms the exact history plus stale revision-0 rejection. It
then commits revision 2, kills a rollback child after revision 3 commits, and
checks the exact earlier target and predecessor IDs, stale revision-2 rejection,
and unchanged inactive candidate state. The test-only commit barrier is absent
from production builds; selection remains an operator startup pin, not model
activation or a safety approval.

Single-candidate Solver evaluation recording now treats an exact candidate and
report-byte retry as the same immutable ledger row. A child-process regression
records a report and its event, dies immediately after commit, and verifies the
reopened report hash/bytes, one evaluation event, and same-ID retry. Changed or
invalid reports still fail validation, and report recording remains provenance
only; the evaluator binary digest is not trusted execution attestation and the
report does not approve model selection.

Validation on this revision: `cargo fmt --all -- --check`,
`cargo check --all-targets`, `cargo test --all-targets`,
`cargo clippy --all-targets -- -D warnings`, and `git diff --check` pass. The
all-target suite reports 989 library passes, 2 ignored, 16 binary passes and all
executed integration targets passing. Existing artifact-dependent and
installed-client tests remain ignored. Interrupted/resumed and orphan-recovery
boundaries plus automatic supervisor restart remain untested.

## Graph-path Explorer training and execution lifecycle — Partial, 2026-12-14

| Requirement | Status | Evidence | Remaining work |
| --- | --- | --- | --- |
| Bind an Explorer to an exact role, capability, input schema and dimensions | Implemented | `GRAPH_PATH_EXPLORER_SCHEMA_ID`, `GraphPathTask::explorer_input`, manifest validation and `native_noesis_candidate_schema_matches` pin the candidate-conditioned route input; malformed proposal, role, schema and dimension regressions cover rejection | This profile covers graph-path Explorer only, not the general Explorer architecture |
| Train and prepare reproducible Explorer artifacts | Experimental | `research/jev-lab/src/bin/noesis_graph_path.rs --role explorer` generates two shortest alternatives, trains candidate-conditioned route proposals, and supports split hashes plus optimizer checkpoint/resume; a real CPU run used seed 88119, 8/4/4 graphs and 8 updates, yielding 12,755 parameters and 4/8 held-out alternative proposals (0.5), with `independent_evaluation=false` | Procedural data and same-runner metric do not establish competence or generalization |
| Run Explorer through durable Evolution training and candidate registration | Implemented | The `NoesisGraphPath` profile accepts both Solver and Explorer preparation contracts with exact trainer revision, capability, schema, parameter, CPU and update pins; real job `fcb182b4-b482-4e34-8de6-5bca19b7eb57` completed, then registered inactive candidate `16be30cf-7c0f-4d43-84ea-8429683b1fef` with artifact SHA-256 `082735c2b8a153b7ce6f5b4e2cdcde394c33e03f25d3201847b672d6fccded9d` | Broader Expert Factory profile dispatch and external/semantic independence remain incomplete |
| Bind Explorer requirements to a recorded capability gap and durable job | Implemented | `path.explore` requirements validate the exact graph Explorer trainer/schema and resource budget; tests reject a missing runner, create the job only after the exact trainer revision is installed, pin the requirement, and confirm retry idempotence | Automated gap discovery and requirement-to-job dispatch across every subsystem remain incomplete |
| Execute the trained Explorer as a bounded Solver fallback | Experimental | Engine test `graph_path_explorer_artifact_executes_through_engine` passed using the actual artifact; Explorer is called only after Solver verification failure, has a task-scoped `path.explore` grant and pinned trace, and its proposal is rechecked by the compiled shortest-path verifier | Actual test proves wiring only; useful learned behavior is unproven |
| Prepare and run separate held-out Explorer evaluation | Partial | `research/jev-lab/src/noesis_graph_explorer_snapshot.rs`, `prepare_noesis_graph_explorer_snapshot.rs` and `noesis_graph_explorer_evaluator.rs` define a frozen input-only snapshot, exact Explorer schema load, bounded CPU inference and separate BFS route validation; the CLI now executes the supplied evaluator under process limits and records its observed exit status and hashes; actual candidate artifact `082735c2…ded9d` previously produced 15/16 distinct shortest routes (0.9375) on 16 layered held-out graphs | Data is still project-generated and authored; process limits do not sandbox filesystem or network access, and reports explicitly set `independent_evaluation=false` |
| Persist separate Explorer evaluation reports | Implemented | Schema 31 adds an append-only, quota-bounded Explorer report ledger with optional execution receipt; `record_native_candidate_evaluation_with_receipt` pins report, evaluator, snapshot and artifact hashes, validates the fixed receipt contract and supports exact-byte retries; regressions cover receipt integrity, persistence, migration, report reads and update denial | Receipt is host-local provenance, not an independent attestation; external dataset independence and evaluator sandboxing remain unproven |

The operator-approved selection used for this run was recorded only in a
disposable test home (`d19f0c78-7fc8-445f-bd17-05b08b88ab2f`). It does not
activate or authorize the candidate in another runtime. Solver trainer revision
is now `0.1.2`; Explorer trainer revision is `0.1.0`.

Validation for this slice: root `cargo fmt --all -- --check`, `cargo check
--all-targets`, `cargo test --all-targets`, `cargo clippy --all-targets --
-D warnings`, and `git diff --check` passed; the default suite reported 1,030
library tests with 3 ignored and all executed targets passing. Research workspace
format, `cargo check --all-targets`, Explorer snapshot/evaluator unit tests, and
`cargo clippy --all-targets -- -D warnings` passed. The exact trained artifact
was evaluated and its report recorded through the CLI against the candidate in
a disposable Store. Existing artifact-backed Engine and installed-client
tests remain environment-gated; the prior Explorer Engine artifact test was
run explicitly and passed.

## Ordered-waypoint Planner durable lifecycle — Partial, 2026-12-14

| Requirement | Status | Evidence | Remaining work |
| --- | --- | --- | --- |
| Train and prepare the exact Planner profile with resumable state | Experimental | `research/jev-lab/src/bin/noesis_role_objectives.rs` pins `waypoint.plan`, `jev.noesis.grid36-waypoint-planner/v1`, split hashes, trainer revision and optimizer checkpoint identity; deterministic CPU preparation and resume tests pass | Project-generated data and same-runner evaluation do not establish competence or generalization |
| Run Planner through the durable training-job supervisor | Implemented | `TrainingJobConfig::NoesisWaypointPlan`, preparation-report validation, runner descriptor checks, bounded CPU/update profile, job/runner/split-pinned checkpoint validation and completion artifact/report checks; CLI end-to-end job `12f82592-1f2f-42d0-9dc5-e7466be7ff7b` completed | This profile covers only the waypoint Planner objective; the generic format-2 lifecycle supports other Noesis roles on their separate task profiles |
| Register and explicitly select the completed Planner candidate from a task gap | Implemented | Engine records `waypoint.plan` when no selected Planner is loaded; `native-candidate select-from-gap` validates exact role, architecture revision, schema, gap checksum and candidate pins; Store regression creates the durable job from an immutable exact-gap requirement, registers a completed profile fixture, selects it from the same gap, then runs a later bounded Engine task with selection and artifact pins | The regression uses fixture weights; the real CPU job scored 0/8 held-out routes, so this is lifecycle and routing evidence only |
| Train both roles from exact gaps, select their artifacts, and execute in Engine | Implemented experimentally | `tests/waypoint_reflector_evolution_cli.rs` prepares and trains the seed-17 16/8/8 Planner and Reflector profiles through separate immutable requirements, registers the actual artifacts inactive, selects each from its exact gap, then runs Engine with both current selection pins; trace assertions require Reflector advice and compiled verification; updates are 16/64 and same-runner reports cover 8/32 test examples. `cargo test --test waypoint_reflector_evolution_cli` passed on 2026-12-15 (1 test, 202.28 seconds) | Authored small splits and same-runner metrics establish wiring only, not competence, generalization, or independent evaluation; no automatic activation |
| Reload selected roles through CLI Ask | Implemented experimentally | The real-artifact lifecycle test invokes `cogfabric ask --mode deep` after explicit database selection; startup reloads the exact Planner and Reflector artifacts and pins, the trace records trained Reflector advice, and the compiled verifier controls status under the configured call/cycle ceilings | Authored 16/8/8 splits and same-runner metrics do not establish competence; no automatic activation |
| Load selected roles in a running Serve instance | Implemented experimentally | `tests/waypoint_reflector_evolution_cli.rs` builds and starts the actual `cogfabric-server` binary with both current selection flags, sends an authenticated `/v1/tasks` waypoint query, and checks exact trained Planner task and Reflector advice candidate/selection pins, configured call/cycle ceilings, and compiled verification | This single CPU lifecycle establishes server startup and route wiring only; authored splits and same-runner metrics do not establish competence, generalization, or independent evaluation |

The recorded earlier Planner run used runner SHA-256 `557b9a9f4566afed3cf780ad30957d84db3eb20c3e5e3b0e42bc1381b0737cf8`. The latest disposable CLI home registered the shared Planner/Reflector runner at SHA-256 `94c7a6131527e541ca96baf19a84250f7807f03df95df6c29aeab145974e0911`. Candidate selections in both homes are local and explicit. Schema 32 migrates the former unique runner-hash index while preserving immutable trainer identities. Candidate selection grants no capability: task-scoped policy and independent Rust route verification remain enforced.

## Native candidate selection from capability gaps — Partial, 2026-12-14

| Requirement | Status | Evidence | Remaining work |
| --- | --- | --- | --- |
| Offer task-schema-pinned native candidates for exact gaps | Implemented for `maze.solve`, `path.solve`, `path.explore`, `path.assess`, `path.critic`, `waypoint.plan`, `waypoint.reflect`, `maze.executor.dispatch.v1`, and `path.executor.dispatch.v1` | `src/gaps.rs` maps each capability to its exact role, observation/task schema, architecture ID and revision; incompatible identity, active state, or unverified candidate metadata fails closed | Other task schemas and generic expert capabilities still need reviewed mappings |
| Select a completed candidate from the gap that requested it | Implemented for the listed Noesis and Praxis profiles | `select_native_candidate_from_gap` requires `model.select`, explicit approval and expected current revision; `Store` revalidates the candidate bundle and exact gap event checksum in the append-only selection transaction. Praxis maze-dispatch integration test selects only from its recorded gap; payload remains `verified=false`, permissions remain absent, and selection still requires a separate load | Selection does not itself load the process or establish competence; the operator must separately load the explicit current pin |
| Detect a missing waypoint Planner during ordinary task admission | Implemented | Engine records `capability_gap` for exact `waypoint.plan` schema when a valid waypoint task arrives without a matching selected Planner; the fail-closed regression passes that recorded event to the gap preparation API | Automated requirement creation, dataset preparation and training are not launched without operator review; this mechanism is currently specific to the waypoint task contract |
| Execute the selected gap candidate on a later task | Experimental | `completed_waypoint_planner_job_selects_from_gap_and_executes_later_task` registers a completed fixture job, selects through the recorded gap, loads the current selection, and confirms the following task trace carries the candidate and selection pins under bounded inference and Rust verification | Fixture weights validate wiring only; the actual CPU artifact scored 0/8 held-out routes |
| Train and run a Maze4x4 Solver from its exact recorded gap | Implemented experimentally | `tests/maze_solver_evolution_cli.rs` prepares seed-24680 8/4/4 inputs, creates the exact `maze.solve` requirement, executes an 8-update CPU job, registers the artifact inactive, selects it from the same gap and runs a later Engine task with exact candidate/selection pins and the compiled verifier | The small same-runner evaluation is not independent and does not establish useful competence or generalization |

The generic format-2 Noesis lifecycle already supports Solver, Critic, Explorer, Planner, and Reflector; this section describes gap-selection coverage for the listed task-specific profiles, not generic role training or automatic expert creation.

## Praxis candidates surfaced by exact capability gaps — Partial, 2026-12-15

Capability-gap preparation and selection now recognize the task-specific
Praxis maze and graph dispatchers alongside Noesis candidates. The selection
contract pins each candidate's Praxis role, observation schema, architecture
identity and revision, then rechecks the exact gap event checksum and
content-addressed artifact in the Store transaction. The Praxis candidate
remains inactive and the selection response remains unverified; loading and
task permissions are separate operations. Store regressions exercise completed
inactive maze and graph dispatchers selected from their exact recorded gaps,
plus mapping checks for both Praxis schemas. The graph test confirms its
candidate remains inactive and its selection grants no verification or
permissions; a separate operator load is still required.

Validation for this slice: `cargo fmt --all -- --check`, the focused graph
Praxis gap-selection regression, `cargo check --all-targets`,
`cargo clippy --all-targets -- -D warnings`, and `git diff --check` passed.

Validation for this slice: `cargo fmt --all -- --check`,
`cargo check --all-targets`, `cargo test --all-targets --quiet` (1,035 library
tests passed, 4 ignored, 25 CLI tests passed, and all enabled integrations
passed), `cargo clippy --all-targets -- -D warnings`, and `git diff --check`.
Focused regressions cover missing-Planner gap recording and preparation,
waypoint candidate selection plus later Engine routing, and graph Explorer and
Critic selection from exact gap profiles. Candidate weights in the routing
regression are fixtures, and the actual waypoint artifact remains 0/8 on its
same-runner held-out route set.

## Praxis graph dispatcher action coverage — Partial / Experimental, 2026-12-15

`research/jev-lab/src/bin/praxis_graph_path_dispatch.rs` trainer revision
0.1.1 creates deterministic stratified splits for all three dispatcher actions
and records support, correct predictions and accuracy per action. Preparation
reports pin split action counts. Rust job completion validates action support,
per-action accuracy, and aggregate accuracy; native candidate registration
rechecks the stored evaluation. Trainer revision 0.1.0 remains accepted for
existing durable jobs and exact runner/checkpoint identity. Focused trainer
tests (6), graph preparation tests (2), graph-gap CLI integration (1), and
candidate registration (1) passed. Root `cargo check --all-targets`,
`cargo clippy --all-targets -- -D warnings`, and serial
`RUST_MIN_STACK=16777216 cargo test --all-targets --quiet -- --test-threads=1`
passed (1,057 library tests, 4 ignored, all enabled targets). The default-stack
run hit an existing benchmarking-test stack overflow; the larger stack plus
serial run passed.
The initial focused-test pass established observable training coverage and
report integrity, not useful route selection or independent competence. A
later disposable-home run completed the v0.1.1 job (32/8/8 examples, 64 CPU
updates), registered candidate v3 and explicitly selected it in that scratch
registry. Held-out agreement was
3/8 with per-action counts 0/3 for native Solver, 3/3 for Solver/Critic and
0/2 for reject; validation had the same counts. An authenticated Engine task
with the exact artifact selected the available native Solver when the pair was
masked and passed compiled verification in 2 calls/2 cycles. A 24-node Engine
task selected the real Solver/Critic pair; the compiled checker rejected its
route after both models ran. The results verify integration and demonstrate
the checker remains authoritative, but do not show useful learned route
selection or independent competence.

## Verification refresh — 2026-12-15

`cargo fmt --all -- --check` and the research-lab format check passed;
`cargo check --all-targets` and `cargo clippy --all-targets -- -D warnings`
passed. `cargo test --all-targets` passed with 1,039 library tests (4 ignored),
26 CLI unit tests, and all enabled integration targets; artifact-dependent
trained-model smoke tests remain ignored. The waypoint Reflector research
runner's 9 tests passed. A real CPU run also exercised both durable waypoint
profiles, shared runner registration, candidate registration and selection,
CLI startup loading, and Planner → Reflector → independent-verifier execution.
That end-to-end task exhausted its budget after the checker rejected an
incomplete route, so the run verifies lifecycle integration but not model
competence. Build caches were removed after verification.

## External graph-path outcome evaluation — Partial / Experimental, 2026-12-15

| Requirement | Status | Evidence | Remaining work |
| --- | --- | --- | --- |
| Import externally sourced map/scenario topology into the native graph task contract | Experimental | `research/jev-lab/src/noesis_graph_outcome_snapshot.rs` and `src/bin/noesis_graph_outcome_snapshot.rs` parse bounded Moving AI `.map`/`.map.scen` inputs, require matching map references and dimensions, crop accepted endpoint pairs into 8×8 cardinal-move graphs (≤64 nodes/256 directed edges), skip blocked/disconnected/out-of-crop cases, and pin the uncompressed source hashes, archive URLs, ODbL attribution, citation and transformation. No route or executor labels are imported. A real `8room_000` import produced 10 cases; snapshot SHA-256 `043bd25fe1b76a8015b295f6ef4a516467a24b9ba04a19dc4ca1c7c32d4113d2` | Crop semantics discard Moving AI diagonal costs and simplify terrain symbols (`W` blocked); local paths can differ from global map routes; source URL/origin is a declared provenance claim |
| Compare graph Solver-only, Solver/Critic and Praxis-selected execution | Experimental | `research/jev-lab/src/noesis_graph_outcome_evaluation.rs` and `src/bin/noesis_graph_outcome_evaluator.rs` require exact graph Solver/Critic schemas, a validated bidirectional pair contract and exact Praxis graph-dispatch schema; execute all three modes under per-route 32-call/64-cycle ceilings, charge dispatch against its mode budget, and report route/resource outcomes with snapshot, source, artifact, pair-contract and evaluator hashes. CLI `bundle` validates and packages split manifest/checkpoint files output by native trainers. The route loop resets Solver state per node and keeps the initial peer message fixed, matching Engine route semantics; a focused regression compares those semantics, and an independent code review confirmed the fix. Distinct standalone Solver (seed 94421/16 updates), pair Solver (seed 7101/8 updates), Critic (seed 7102/32 updates), and Praxis (seed 19/8 updates) artifacts ran on the frozen 10-case Moving AI snapshot: Solver-only 6/10, Solver/Critic 5/10, Praxis dispatch 6/10; Praxis selected standalone Solver on all cases. Totals were 45/45, 171/171 and 55/55 calls/cycles; every case stayed within budget. Corrected report SHA-256 `5342ae0aa449924be80fbf5ca174afcc4214097eecf81d8bcd46cdce438fec06`; the earlier 4/10 report is superseded because its Solver state/message flow did not match Engine. | Same-runner held-out trainer scores were weak (standalone Solver 1/4, pair Solver 1/4, Critic 4/16, Praxis 1/4); report sets `independent_evaluation=false` and implies no competence. Direct artifact execution does not exercise Engine scheduling, cancellation, Store traces or process recovery; its later ledger entry records provenance, not runtime integration |
| Verify each returned route independently of learned logits | Implemented experimentally | Evaluator's compiled BFS distance and directed-edge/simple-path checker determine legal, reached-goal and shortest-path results; CPU fixture test executes all three modes and checks resource bounds and hash bindings | This is deterministic verification in the same project trust domain, not an independent evaluator or neural-safety review; no candidate promotion authority is present |
| Persist composite graph outcome evidence | Implemented experimentally | Schema 38 adds `noesis_graph_outcome_evaluations` and append-only event rows with byte quotas and immutable triggers; `src/store/graph_outcome_evaluations.rs` revalidates exact report/snapshot/source hashes, route results, aggregates, pair contract, all four model bundles, optional receipt checksums/bindings, and optional candidate pins before insertion and on retrieval. CLI supports direct record, list, show, and exact report export. A disposable-home run stored report `5342ae0a…438fec06` as `37968516-e42f-4967-9b92-44db9dfa3193`; all retained inputs read back and checked | The evaluator executable is caller supplied and not retained; provenance does not establish independent quality, Engine scheduling, cancellation, or model promotion |
| Link evaluated artifacts to immutable registry candidates | Implemented experimentally | On record, the ledger resolves each Solver, Critic and Praxis artifact by exact artifact digest plus role/capability in `native_model_candidates`, linking ID/version only when the match is unique. Graph Praxis requires `path.executor.dispatch.v1`; the distinct maze dispatcher capability is not interchangeable. `candidate_pins_json` and its checksum are immutable, separately quota bounded, and verified against both report hashes and registry rows on show/list. Unit coverage verifies four exact links, legacy-capability refusal and ambiguity refusal. A supervised disposable-home run trained/registered standalone Solver v2 and Praxis v1 beside actual registered Solver-pair v1 and Critic v1, then persisted all four exact IDs/versions and reloaded them through show/list: evaluation `9380c0db-c8d7-4536-a589-0d33b616cf7e`, report SHA-256 `50adadf782898e2c34194853352750cbcce0466745b22c1acc53f0f28e988b6c`, candidate-pin SHA-256 `fa39a07004d193fc69f82d9fff83f6425dbde7b88e22b0aaae6de6905fc4d3f8` | This ledger is provenance only and never selects/promotes a candidate. The small same-runner training scores and route results are not independent competence or safety evidence |
| Supervise composite graph outcome evaluation | Implemented experimentally | `native-candidate run-graph-outcome-evaluation` copies the evaluator and every pinned input into a private temporary directory and runs it with 30-second wall/CPU limits, 1-GiB address-space cap, 64-KiB stdout/stderr bounds and an 8-MiB report-file ceiling. The receipt pins report, snapshot, evaluator and canonical combined artifact digest and is checksummed in schema 38. A real 10-case run completed in 7,137 ms, returned exit 0, and recorded evaluation `023efcc4-f81b-4493-9da0-60231249b460` with report digest `a68aeaee32fb69eee5b8c70333140fb2470708823acadafc692902231aafeecf` and receipt digest `2a831b01a132f6cc4b02da2901f262e14ef2ab1f493372e116855c3303712517`; show reloaded and validated its receipt. A follow-up 10-case run resolved all four candidates in one home and verified pins through show/list | Process limits and a private working directory are not a filesystem/network sandbox or trusted attestation; evaluator execution is not independently witnessed and remains non-independent evidence |

Ledger verification: `cargo fmt --all -- --check`, root
`cargo check --all-targets`, `cargo clippy --all-targets -- -D warnings`,
focused graph outcome migration/duplicate-JSON/receipt/candidate tests, the
server HTTP target (25 tests), and the complete root `cargo test --all-targets`
passed after schema 38 before the graph-Praxis capability correction. Focused
graph outcome tests passed again after that correction, including refusal to
link the maze dispatcher to a graph-path report; `cargo check --all-targets`
and `cargo clippy --all-targets -- -D warnings` passed again. The full run
includes 1,059 library tests; all declared non-ignored targets completed
successfully. It exposed a timestamp collision
in the existing pair-session HTTP fixture helper, which now uses an atomic
process-local fixture ID. The earlier schema-13 database upgrade and current
schema-35 migration both passed in focused tests. CLI direct record,
list/show, exact report export, tampered aggregate denial, supervised real
evaluation, and read-back receipt verification passed in disposable homes
using retained trained artifacts. The earlier default-stack overflow is
documented above in the verification refresh. The real-input import used local
`8room_000` map/scenario files. The trained-artifact report is a same-project
run on cropped cardinal-only graphs; it is not independent evaluation, full
Engine integration, or neural-safety evidence.

## Durable native Praxis–Noesis pair sessions — Partial, 2026-12-15

| Requirement | Status | Evidence | Remaining work |
| --- | --- | --- | --- |
| Persist an exact coupled native session identity | Implemented experimentally | Schema 39 and `src/store/jev_pair_sessions.rs` pin the loaded Praxis and Noesis model IDs, full bundle/checkpoint hashes, and optional candidate plus selection revision/action; validation rejects malformed or drifting pins | Active sessions remain pinned to their original artifacts; no artifact-state migration |
| Claim and commit one bounded recurrent cycle atomically | Implemented experimentally | Immediate SQLite claim increments a revision fence; completion validates the exact next cycle, entity IDs and latent dimensions, and commits both role states plus both message directions in one transaction. Store tests cover single-writer claims, stale worker denial, exact-pin drift, atomic persistence and v38 migration. The session calls the variable-entity graph inference path with a bounded observation matrix and relation mask | Candidate skill hot-swap migration is not supported; active sessions remain pinned to their original artifacts |
| Resume and recover safely | Partial | Engine integration creates a session, persists graph cycles, drops and reopens Engine/Store, resumes from exact loaded artifacts, and exercises cancel, explicit recovery and close. Engine claim RAII interrupts a dropped future. HTTP execution is owned past disconnect, receives cancellation, and waits for native workers before lease release | Cross-process owner leases/crash reconciliation remain absent; recovery is an explicit operator assertion, and the same-server mutex cannot prove another server process is stopped |
| Expose the durable lifecycle through the server | Implemented experimentally | `crates/cogfabric-server/src/lib.rs` adds authenticated create/inspect/step/recover/close routes with strict JSON, content type and body bounds, request admission, loaded artifact pins, and same-process lifecycle serialization. `crates/cogfabric-server/tests/native_candidate_startup.rs::approved_experimental_jev_pair_starts_and_serves_native_graph_inference` covers unauthorized create, a real two-entity native graph cycle, persistence/readback, interrupted failure, refusal without recovery confirmation, approved recovery, close and stale-step denial | Bearer authentication is a shared server key, not actor/session ownership; API route coverage is one CPU fixture path and does not prove trained competence or cross-process recovery safety |
| Expose the durable lifecycle through the native CLI | Implemented experimentally | `src/bin/cogfabric-jev.rs` adds `session-create`, `session-inspect`, `session-step`, `session-recover`, and `session-close`; loading exact Praxis/Noesis manifests for create/step requires explicit `--approve`. `tests/jev_durable_session_cli.rs` creates fixture artifacts, refuses implicit approval, runs one graph cycle through persistent SQLite, reads the checkpoint back and closes it | CLI recovery and crash-restart flows rely on Store/Engine primitives; no cross-process liveness lease or artifact migration |
| Enforce independent policy and resource admission | Implemented experimentally | `jev.cognitive.session.{create,step,close,recover}` is authorized for `human-cli`; only local native inference runs, with two Engine slots and an optional configured resource reservation; conventional provider calls and external tools are not invoked | Session-specific configured-pool accounting has not been exercised; no measured physical GPU/VRAM cap; no general Noesis workflow integration |

Validation on 2026-12-15 after the CLI addition:
`cargo fmt --all -- --check`, `cargo check --all-targets`,
`cargo clippy --all-targets -- -D warnings`, and
`RUST_MIN_STACK=16777216 cargo test --all-targets --quiet -- --test-threads=1`
passed; the root library suite reports 1,063 passed and 4 ignored, and all
enabled targets passed. The CLI's focused end-to-end fixture test also passed.
Focused session tests passed: Store lifecycle/migration (2
tests), Engine reopen/cancel/drop-future fencing (1 test), and authenticated
server startup lifecycle (1 test). An earlier default-stack full-suite run
overflowed in
`benchmarking::tests::workflow_checks_are_explicit_and_never_attest_held_out_review`;
the larger-stack serial command is the verified full-suite invocation for this
workspace.

## Modality-aware native generation pipeline — Partial / Experimental, 2026-12-15

| Requirement | Status | Evidence | Remaining work |
| --- | --- | --- | --- |
| Train, version, load and batch modality-specific encoders | Implemented experimentally | `crates/cogfabric-jev-model/src/modality_encoder.rs`, `src/native_input_adapter.rs`, and `research/jev-lab/src/bin/modality_encoder_train.rs` define a Burn byte-histogram projection, immutable hash-checked bundles, modality/width-specific runtime loading, CPU/CUDA device selection, and configurable bounded training. CPU artifact reload/inference and fixture training tests pass | Histogram features are not syntax/semantic encoders; CUDA hardware execution is unverified; additional modality-specific architectures and held-out evaluations are research work |
| Preserve original data and exact encoder pins | Implemented experimentally | Schema 40 `jev_native_session_data` stores bounded source bytes, provenance, encoded vectors, cognitive outputs, decoder outputs and tool results with immutable rows, integrity checks, quota triggers and `(modality, output_width)` encoder pins | Retention is local SQLite under the shared server bearer-key boundary; cross-process session ownership and actor-level authorization are not provided |
| Generate conditioned text/code and constrained structured output | Implemented experimentally | `native_decoder.rs` and `research/jev-lab/src/bin/native_decoder.rs` provide a trainable autoregressive byte model, exact Praxis/Noesis conditioning manifest, incremental callbacks, UTF-8 masking, JSON/schema-constrained output, version-pinned recurrent state, and identity-checked optimizer checkpoint resume | Minimal fixtures and structural constraints establish execution, not useful language/code generation quality; full JSON Schema semantics are intentionally unsupported |
| Continue a durable session through OpenAI-compatible tools | Implemented experimentally | `crates/cogfabric-server/src/lib.rs` routes `cogfabric-agent` code, explicit modality inputs, declared tools and correlated tool results directly through encoders, native Jev and decoder. Tool definitions/tool choices and continuation metadata select the native route even without an explicit modality; missing decoder artifacts return 503 rather than dispatching to a provider. `native_candidate_startup.rs::approved_experimental_jev_pair_starts_and_serves_native_graph_inference` exercises source code → streamed code → streamed schema-valid tool call → correlated result → continued output; counters report zero provider/LLM calls. `http.rs::tool_selection_requires_native_artifacts_without_provider_fallback` verifies fail-closed behavior with zero provider calls | Tool execution stays with the client. A live installed OpenCode-client interoperability run and cross-process session recovery are not covered by this fixture |
| Keep the LLM optional with no silent native fallback | Implemented experimentally | Native route selection is explicit for `cogfabric-native` and automatic for source code, tool requests/results, direct modality content or a pinned native session. Missing decoder/encoder artifacts and native errors fail visibly; ordinary plain-language requests can still use the Language Interface | The model training/evaluation evidence is limited to bounded CPU wiring smoke tests; no learned competence is claimed |

Focused validation on 2026-12-15: `cargo test -p cogfabric --lib native_input::tests`
(6 passed), durable native data and schema 39→40 Store migration tests (1 each), modality encoder tests
with the `training` feature (2 passed), native decoder tests with the `training`
feature (3 passed), and the native server startup/pipeline test (1 passed).
The minimal trainer smokes trained and reloaded a CPU modality encoder and
resumed a decoder checkpoint from one to three updates. The final pipeline
fixture used one-step CPU-trained encoder bundles and a minimal decoder
artifact; it demonstrates integration only. CUDA selection is
wired but was not run on GPU hardware. No full workspace suite was run for this
feature pass.

## Native pipeline production-readiness refresh — Partial, 2026-12-15

| Requirement | Status | Evidence | Remaining work |
| --- | --- | --- | --- |
| Cross-process durable session ownership and crash recovery | Implemented experimentally | `src/store/jev_pair_sessions.rs` uses per-session OS file locks for active ownership and exclusive recovery. A child-process test proves a live owner blocks a second claim/recovery, process death releases ownership, and explicit recovery retains checkpoint and generation records. The HTTP fixture's second server receives 409 during ownership and resumes persisted state after release | Filesystem lock semantics are local-host only; no distributed ownership protocol or actor-level authorization |
| Device selection and native auxiliary resource accounting | Implemented experimentally | CPU and CUDA API fixture runs load Praxis/Noesis, encoder and decoder; `src/engine.rs` routes auxiliary inference through configured resource admission and records memory estimates. The authenticated native residency endpoint now combines whole-process RSS/peak with the existing bounded whole-device GPU sampler and preserves unavailable values. CUDA test passed on an RTX 3060. Focused tests verify allocation accounting, budget denial, and explicit non-attribution of device-wide telemetry | GPU samples include all processes and are not attributed to CGF models; they are observations, not hard admission guarantees. Estimates do not track per-model physical peak VRAM or cache residency. If no admission pool is configured, capacity is not enforced |
| Reproducible encoder/decoder dataset, training, resume and evaluation workflow | Implemented experimentally | `research/jev-lab/NATIVE_TRAINING.md`, `native_dataset_prepare.rs`, `modality_encoder_train.rs`, and `native_decoder.rs` provide seeded duplicate-checked splits, CPU/CUDA commands, identity-checked optimizer resume, held-out metrics and artifact output. Minimal CPU and CUDA train/resume/eval smokes passed | Small fixtures validate plumbing only. Dataset curation, larger campaigns, semantic held-out evaluation and independent review remain research work |
| Installed OpenCode native-only tool interoperability | Implemented experimentally | Opt-in OpenCode 2.2.1 run used an unreachable upstream provider, executed a schema-valid `fixture_lookup` MCP call, resumed from the correlated result, and completed native streamed output. A second client run was cancelled with SIGINT while streaming. The server excludes internal `skill`/`execute` functions from inferred native tool selection. No LLM fallback occurred | This verifies protocol and lifecycle behavior with a tiny fixture, not learned tool selection or language competence; validate with operator-pinned artifacts and real permitted tools |

Focused checks for this refresh: Store child-process recovery test passed; native
resource-admission accounting test passed; CPU and CUDA end-to-end native
pipeline fixtures passed; trainer agents ran one-step train/resume/held-out
smokes on both devices. The installed OpenCode 2.2.1 opt-in test passed with
MCP execution, correlated continuation, zero upstream fallback, and client
cancellation. No full workspace suite was run and no build cache was cleaned.
See `docs/OPENCODE.md` and `research/jev-lab/NATIVE_TRAINING.md` for operator
commands and limitations.

## Versioned Expert Factory gap proposals — Partial, 2026-12-16

`src/store/expert_factory.rs` defines an explicit profile catalog for the
reviewed Noesis and Praxis gap/task contracts. A prepared report is normalized
only after its bounded raw bytes match the pinned trainer, role, architecture,
task/action schema, dataset and split hashes, sample counts, seed, epochs,
updates and parameter count. Proposal resolution reads the latest exact gap
and remains read-only. Persistence requires explicit approval, re-resolves the
proposal, rechecks the latest gap inside SQLite requirement and job
transactions, and requires the exact trainer runner. Refusal and selection do
not grant task permissions; registered jobs remain queued and candidates
remain inactive.

Focused validation: `cargo test --lib expert_factory::tests -- --nocapture`
passed (6 tests). Coverage includes every catalog mapping, unsupported
capabilities and roles, profile drift, prepared-report identity and split
mismatches, stale gaps, approval refusal without persistence, and successful
runner-gated job creation after approval. The `training-job
create-requirement-from-gap` CLI now resolves a prepared report in read-only
mode by default and prints the proposal pins. Persistence requires `--approve`
and the exact gap event ID, gap checksum, and prepared-report SHA-256 from that
proposal. `tests/training_job_cli.rs` covers read-only resolution, refusal to
persist without explicit pinned approval, and the separate exact-runner gate.
This command does not select or promote a candidate or grant permissions.
Prepared profile types remain task-specific, and cross-profile evaluation and
activation gates are still incomplete.
