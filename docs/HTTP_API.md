# OpenAI-compatible agent API

The optional `cogfabric-server` executable serves local agent clients, including
OpenCode. It is a separate workspace crate built on the `cogfabric` library.
The core does not depend on Axum or the HTTP server. The existing CLI and typed
Unix socket service continue to work independently.

## Client-independent integration

The implementation is shared by all clients using the supported text/function
Chat Completions protocol. There is no OpenCode-specific routing in the core.
See [agent client integration](AGENT_CLIENTS.md) for MCP, skills, web tools,
conversation correlation, permissions and compatibility boundaries. OpenCode is
one tested client, not a required intermediary for other applications.

## OpenCode after a restart

Use the [OpenCode startup guide](OPENCODE.md) and `cogfabric-opencode` (installed
by the source setup script), or `bash scripts/opencode-local.sh` from a checkout.
The helper validates the provider and configured upstream, creates a fresh key
for its own local API process and passes that same key to OpenCode. It shuts down
only the API process it started. Start your model provider separately first.

In OpenCode's `env` array use the literal variable **name**
`"COGFABRIC_SERVER_API_KEY"`, never an actual key value. A key exported in a prior
terminal is not retained after a reboot. Use `cogfabric-agent` for tool workflows;
collective aliases do not accept client tool conversations. See the checked-in
[credential-free example](../opencode.example.json).

## Start the server

Install the optional server separately from the core CLI:

```bash
cargo install --locked --path . --root /tmp/cognitive-fabric-install
cargo install --locked --path crates/cogfabric-server --root /tmp/cognitive-fabric-install
bash scripts/installed-http-smoke.sh /tmp/cognitive-fabric-install/bin/cogfabric /tmp/cognitive-fabric-install/bin/cogfabric-server
```

Use a fresh install directory and the verified bundled bindings described in README.
No `flatc` is needed; unset stale `FLATC` exports for ordinary builds. The
HTTP smoke requires Bash, jq, curl, OpenSSL, rg and GNU timeout. It uses private
temporary state, a random test key and an unavailable upstream; it verifies
discovery/authentication, origin denial, actual arithmetic/SQL worker reaping
and successful shutdown without requiring a model. Evidence paths are printed.
This does not test native model inference or coding quality.

Build with the verified FlatBuffers bindings (optional compiler regeneration is
documented in PROTOCOL.md):

```bash
cargo build --locked --workspace --bins
# Use separate state for the conversation adapter.
cargo run -p cogfabric -- --home "$HOME/.local/share/cogfabric-http" configure-local \
  --api-base http://127.0.0.1:1234/v1 --model qwen/qwen3-8b --reasoning-effort none
export COGFABRIC_SERVER_API_KEY="$(openssl rand -hex 32)"
cargo run -p cogfabric-server -- --home "$HOME/.local/share/cogfabric-http" \
  --bind 127.0.0.1:8234
```

Use the same dedicated server key in the client's environment. It is different
from `COGFABRIC_INFERENCE_API_KEY`, which authenticates the upstream model only
when the existing explicit inference scope is configured. Neither key belongs in
Git or an OpenCode config file. All routes require server bearer authentication.
Ctrl-C stops admission, cancels pending turns and drains native ownership for
up to ten seconds. Cleanup failure disables further native worker admission and
makes shutdown exit with an error; inspect its audit before restarting.

## Bounded Maze4x4 task endpoint

Authenticated `POST /v1/tasks/maze4x4/solve` accepts
`{ "schema_version": 1, "walls": [], "start": 0, "goal": 1 }` and an
optional `mode` of `fast`, `standard`, `deep` or `research`. The default is
`fast`. Select a mode whose bounded call/cycle allowance fits the loaded route;
for example, Praxis plus a bidirectional Solver/Critic pair needs the
`research` budget. The Engine enforces that mode's remaining limits after
Praxis dispatch. Completed and rejected task outcomes return HTTP 200 with
`verified` set only after the independent maze checker succeeds. Invalid
requests return HTTP 400; unavailable or failed execution returns HTTP 422.

## Explicit native Noesis candidate selection

After registering a completed supervised artifact with
`cogfabric native-candidate register JOB_ID`, an operator may pin one or more
inactive candidates to a server process by immutable candidate ID and version:

```bash
cargo run -p cogfabric-server -- --home "$HOME/.local/share/cogfabric-http" \
  --bind 127.0.0.1:8234 \
  --native-noesis-candidate CANDIDATE_UUID@1 \
  --approve-native-noesis-candidates
```

Repeat `--native-noesis-candidate ID@VERSION` to load distinct Noesis roles.
Each bundle is revalidated against the stored job and artifact hashes before the
server starts, and the operator must approve loading. Client requests can call
only mechanisms already loaded; they cannot select another candidate or alter
global model configuration. By default, the selected set stays fixed for that
process. For guarded Noesis-only replacement, start the service with a current
selection and `--allow-native-noesis-reload` in addition to
`--approve-native-noesis-candidates`. Then send
`POST /v1/jev/noesis/reload` with `{ "schema_version": 1, "capability":
"CAPABILITY", "mechanism": "critic", "expected_selection_revision": 2 }`.
The service loads only the candidate at that current selection revision and
rejects stale revisions, incompatible dimensions, or roles with active durable
sessions. Close a completed session with
`POST /v1/jev/noesis-sessions/{id}/close` before retrying. In-flight calls keep
their already-pinned model. This does not hot-replace Praxis models or migrate
recurrent state across incompatible model dimensions. The
native `/v1/jev/noesis-step` result remains unverified and grants no tool or
external-action authority. The registry row remains `inactive`; per-process
loading is not promotion, independent evaluation or evidence of useful model
competence. Supervised native loading supports Solver, Critic, Explorer, Planner
and Reflector candidates; external evaluator reports currently cover Solver only.
For server-owned recurrent state, `POST /v1/jev/noesis-sessions` accepts
`{ "schema_version": 1, "mechanism": "critic", "entity_ids": ["a"] }`.
Advance the returned session with
`POST /v1/jev/noesis-sessions/{id}/step`, providing `schema_version`, the same
`mechanism`, and the ordinary typed Noesis `input`, `attention_mask`,
`peer_message`, `max_steps`, and `halt_threshold` fields. The server persists
the returned recurrent state and pins the session to the loaded artifact and
candidate. Sessions allow at most 64 calls; concurrent claims conflict and
failed/interrupted inference prevents replay. The response remains unverified.

Praxis candidates use the separate `--native-praxis-candidate ID@VERSION` or
`--native-praxis-current-selection CAPABILITY@praxis` option, with required
`--approve-native-praxis-candidates`. The authenticated
`POST /v1/jev/praxis-step` endpoint accepts a bounded `features` vector whose
length must equal the pinned artifact's observation width. The response returns
the new latent `memory` plus model ID, artifact SHA-256, candidate pin and cycle
in a caller-persisted `state`; send that state with the next request to continue.
State from a different model, artifact or candidate pin is rejected. Each call
executes one native step, remains unverified, and cannot invoke tools or external
actions. The server does not persist this Praxis state as a durable session.
For server-owned recurrent state, `POST /v1/jev/praxis-sessions` creates a
SQLite-backed session pinned to the loaded model/artifact/candidate. Then call
`POST /v1/jev/praxis-sessions/{id}/step` with `{ "schema_version": 1,
"features": [...] }`; the server atomically claims each step, persists latent
memory and returns the incremented cycle/revision. Sessions allow at most 64
steps. Concurrent claims conflict; inference failures mark the session
interrupted, which prevents replay after an uncertain step. Session memory is
bounded and is never treated as authority to invoke tools or external actions.
To enable guarded replacement and unload, start the server with a current Praxis selection
and both `--approve-native-praxis-candidates` and
`--allow-native-praxis-reload`. Send
`POST /v1/jev/praxis/reload` with `{ "schema_version": 1, "capability":
"CAPABILITY", "expected_selection_revision": 2 }`. The service loads only the
candidate at that exact current revision and rejects stale pins, incompatible
architecture/schema/dimensions, or roles with active durable sessions. Close a
completed session with `POST /v1/jev/praxis-sessions/{id}/close` before retrying.
To remove the loaded native role, send the same versioned request to
`POST /v1/jev/praxis/unload`. The service checks that the current selection
still matches the requested revision and artifact, and refuses while any
durable Praxis session is active or running. The selection remains pinned, so
the role can be loaded again with `/v1/jev/praxis/reload`. Unload removes the
role from the Engine map; in-flight calls may retain their cloned model.
Stateless recurrent calls reject a state whose artifact pin changed. In-flight
inference retains its loaded model snapshot. This does not add Praxis to normal
task routing or enforce a process-wide model residency budget.

Native conversations support direct inference and opt-in managed inference.
Enable the latter before starting the server:

```bash
cargo run -p cogfabric -- --home "$HOME/.local/share/cogfabric-http" configure-worker --enabled true
```

Managed mode requires the persistent database in that existing private workspace.
Each turn launches the same running Rust image lazily, sends typed trusted settings,
and exchanges native conversation FlatBuffers over an owner-local Unix socket.
The host and worker authenticate each other's UID/PID; a one-task, one-call grant
limits input, reserved output, proposals and the original deadline. The parent
retains the child, socket, execution lease and process-capacity slot through
reaping, including cancellation. Managed requests must fit the 256 KiB native FlatBuffers frame; requests that
exceed it are rejected before creating a task or launching a child.
The per-host native child ceiling is eight,
including children awaiting cleanup. The process is not an untrusted-code sandbox.

Enabled immutable model registrations are supported through `model-select`;
the model, endpoint and output ceiling must match the selected version. Each turn
snapshots that registration before task creation. Disabling it after admission
leaves the admitted turn pinned; later admissions fail. Role overrides remain
unsupported and fail at startup. Managed arithmetic/SQL on collective aliases
continue to use their existing typed worker implementations. Library embeddings
that opt into native workers must delegate the hidden `agent-worker` command to
`cogfabric::agent::process::run_worker`; both supplied binaries already do so.

## Models and requests

`GET /v1/models` lists five stable API aliases. They are runtime profiles, not
additional resident neural models:

| Alias | Behavior |
|---|---|
| `cogfabric-agent` | Bounded native conversation turn; one solver call by default, or the optional durable [client collective](CLIENT_COLLECTIVE.md). The client owns tool execution. |
| `cogfabric-fast` | Existing core Engine, FAST mode. |
| `cogfabric-standard` | Existing core Engine, STANDARD mode. |
| `cogfabric-deep` | Existing core Engine, DEEP mode. |
| `cogfabric-research` | Existing core Engine, RESEARCH mode. |

`POST /v1/chat/completions` accepts one completion (`n:1`), text messages and
optional function definitions. Plain string content and arrays of text parts are
supported. Native messages preserve system/developer/user/assistant/tool roles;
function IDs and JSON-object arguments are validated, and tool results must match
outstanding assistant calls. Duplicate IDs, orphan results, unresolved calls and
undeclared output functions and reused historical output-call IDs fail closed. Tool arguments still require the
client's own schema validation and permission checks before execution.

Supported options: `max_tokens` **or** `max_completion_tokens`, `temperature`,
`tools`, `tool_choice` (`auto`, `none`, `required`, or a named function),
`parallel_tool_calls`, `reasoning_effort` (`none`, `low`, `medium`, `high`), `stream`, `stream_options.include_usage`, and `store:false`.
The `cgf_project` extension accepts one canonical, immutable `id@version`
reference on `cogfabric-fast`, `cogfabric-standard`, `cogfabric-deep`, and
`cogfabric-research`. The selected version must already exist. The Engine resolves
the exact profile during preflight before task creation, then records its
snapshot after task creation and before inference; its reference and checksum
appear in the task trace. The project goal and preferences
remain untrusted context and grant no permissions. `cogfabric-agent` rejects this
field because its profile is operator-pinned. Collective aliases still reject
history, tool definitions and generation overrides when `cgf_project` is present.

Unknown options and `store:true` are rejected. Each request supplies its explicit
history. When the optional collective is enabled, CGF stores a bounded, hash-bound
reasoning checkpoint and tool-call correlation ledger, not a raw conversation
transcript; opaque returned tool IDs carry continuation through standard client
history. Authentication and client-supplied system text never grant core file,
shell or network tools.

For OpenCode, keep `cogfabric-agent` selected and use its reasoning-effort
variants; see [effort selection](OPENCODE.md). The same model and tool history
remain active. Explicit effort overrides the saved provider default for that turn;
omission preserves the saved setting. Direct and managed adapters carry it through
the typed agent protocol without raising calls, output tokens, deadlines or tool
permissions. Provider support is required. The default native path does not invoke
the collective. When enabled, the optional role graph uses the same configured
model and effort; it does not establish measured reasoning improvement.

Collective aliases accept exactly one user text goal (up to 12,000 bytes), without
client function definitions, generation overrides or conversational history.
They use operator-configured Engine budgets and existing independent checkers.
Use `cogfabric-agent` for an external application's multi-turn tool workflow.
The native agent path runs the collective only when the operator enables it. The
collective pins and resumes a bounded root task through standard tool-call IDs;
the operator may configure a default immutable project profile for new sessions.
For one-goal Engine aliases, clients may select an exact immutable project
profile using `cgf_project`; the operator-pinned default on `cogfabric-agent`
cannot be overridden. Matching active expert
manifests contribute bounded pinned advice only; they do not execute. The API
still does not expose every Engine expert, custom model selector or general
`resume-task` workflow. Most client answers remain unverified.

Set or clear the operator's profile default with:

```bash
cogfabric configure-agent-project --profile example.project@1
cogfabric configure-agent-project --clear
```

The profile must already be published. Restart the server after changing this
setting. Each new collective root session captures that immutable version;
existing sessions keep their original snapshot. See
[project profiles](PROJECT_PROFILES.md#client-collective-default-profile).

Responses use ordinary Chat Completions envelopes, native `tool_calls`, finish
reasons, and reported token usage. Missing usage remains null rather than an
invented count. `chatcmpl-TASK_UUID` links to the durable task. Inspect it with:

```bash
cargo run -p cogfabric -- --home "$HOME/.local/share/cogfabric-http" --json task TASK_UUID
```

With `stream:true`, the server sends SSE completion chunks, indexed tool calls,
an optional final usage chunk, and `[DONE]`. Upstream inference currently uses a
**buffered** native completion; SSE provides client framing and keepalives, not
live upstream token delivery. Stream errors contain a sanitized error object.
Dropping either a streaming response or a pending non-streaming request cancels
local inference; an external model server may continue work after disconnect.
Responses API, embeddings, images, audio, remote HTTP access and multi-tenant
isolation are not implemented. Compatibility is tested with OpenCode v2.0.32 (read/edit/read, deterministic and local Qwen backend),
not asserted for every OpenAI client.

### Reviewed collective workflow policy

The server operator can pin a reviewed workflow policy at startup:

```bash
cogfabric-server --home /path/to/private/state --bind 127.0.0.1:8234 \
  --workflow-study study.json --workflow-thresholds thresholds.json
```

Both options are required together. Bounded strict regular-file validation runs
before workspace state or backend initialization. Invalid files stop startup;
replacement after startup cannot alter the immutable policy. Hidden worker entry
points reject these host options. Omission retains default tag routing.

This policy ranks optional workflow experts for collective aliases only. Native
`cogfabric-agent` turns retain their existing path. Clients cannot override the
policy through request fields, messages or tools. Study observations do not grant
capabilities or raise budgets, and operator attestations are not independent
quality evidence. See [policy format and boundaries](EMPIRICAL_WORKFLOW_ROUTING.md).

## OpenCode v2 configuration

Add this to the project `opencode.json` (v1 uses a different configuration shape):

```json
{
  "model": "cogfabric/cogfabric-agent",
  "providers": {
    "cogfabric": {
      "name": "Cognitive Fabric",
      "env": ["COGFABRIC_SERVER_API_KEY"],
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": { "baseURL": "http://127.0.0.1:8234/v1" },
      "models": {
        "cogfabric-agent": {
          "capabilities": { "tools": true, "input": ["text"], "output": ["text"] },
          "limit": { "context": 32768, "output": 1024 }
        }
      }
    }
  },
  "permissions": [
    { "action": "shell", "resource": "*", "effect": "ask" },
    { "action": "edit", "resource": "*", "effect": "ask" }
  ]
}
```

Then run `opencode run --standalone --model cogfabric/cogfabric-agent 'Your task'`
from that project, with the same server key exported. The declared context limit
must match the actual model configuration. The output limit must fit the saved
Cognitive Fabric `max_tokens` ceiling (default 1600). Changing a client's declared
limits never raises core limits. Review the client's permissions before allowing
file edits or commands; those operations run with the client's authority.

Configuration references: [OpenCode v2 providers](https://opencode.ai/v2/docs/providers),
[model capabilities](https://opencode.ai/v2/docs/models), and
[permissions](https://opencode.ai/v2/docs/permissions).

## Limits and audit semantics

The official server binds numeric loopback only and rejects browser origins.
Accepted connections are capped at 32, with a 180-second connection lifetime;
up to 16 authenticated requests may read bodies or await headers concurrently,
and eight completion producers may run. Saturated request/turn admission returns
429. HTTP bodies are limited to 512 KiB, parsing/header production to 150 seconds,
and stalled SSE production to 30 seconds. Axum owns HTTP parsing; core APIs receive
typed Rust values. Internal IPC remains versioned FlatBuffers, not HTTP JSON.

Default native turns are FAST, one solver call and one cycle. The opt-in
[client collective](CLIENT_COLLECTIVE.md) uses effort-selected modes and one
durable session across correlated tool turns. Its configured call, cycle, input,
output, internal-tool, proposal and wall-time budgets are cumulative for the root
task. A per-request `max_tokens` can lower that step's reservation, but never raise
the session's configured ceiling. FAST's one-call ceiling cannot resume after a
tool proposal; use STANDARD or higher when tool results may need more reasoning.
Native requests allow at most 256 messages and 128 definitions; returned proposals are
capped at 16 and `max_tool_calls`, with one when parallel calls are disabled.
Function arguments are limited to 32,000 bytes and must decode to a JSON object.
In collective mode, CGF-issued opaque `cgf_` tool-call IDs carry continuation.
Altered, missing, unknown, replayed, concurrently claimed or out-of-order history
is rejected before inference and does not receive a fresh budget. Continuation also
requires the root model, registration, configuration and effort to remain pinned.
The original deadline restores only on the same Linux boot; an inference call
interrupted by cancellation or crash is charged and never replayed automatically.
Provider HTTP responses are limited to 256 KiB, without redirects, proxies or
non-loopback endpoints. A longer core deadline does not extend the HTTP connection
lifetime. A tool-loop response returns the same root task ID across client turns.
The client still owns its own tool-loop limits and every external tool permission.

Native tasks use the existing global SQLite task admission and runtime leases.
With the optional collective enabled, tool-driven turns share one root task and a
bounded `agent_sessions` checkpoint. Session state stores cumulative counters,
model/configuration pins, same-boot expiry, pending opaque tool IDs and limited
derived advice; it does not store the raw transcript. `agent_client_capabilities`,
`agent_admission`, policy and `agent_result` events record request/content hashes,
reserved resources, actual reported usage, model identity and registration
snapshot (with weight identity explicitly unverified), elapsed time and proposal
counts. Raw client conversations, function arguments and output bodies are not
persisted by this path. Tool proposals and client-reported results remain
**unverified** unless an applicable pure compiled criterion independently accepts
the original root goal; no client tool is executed by the conversation runtime.
Failed, cancelled, exhausted or dropped turns retain admission records and charges.
An active/in-flight session cannot be replayed after interruption. Terminal-task
retention removes associated session rows; clearing checkpoint context does not
securely erase SQLite WAL history. Collective continuations use standard tool-call
history and are separate from the general `resume-task` workflow.

## Reproduce the live client test

With LM Studio exposing the tool-capable Qwen model, OpenCode v2, jq, rg, OpenSSL, sqlite3 (for managed-worker audit checks),
GNU timeout and the built server available:

```bash
COGFABRIC_MANAGED_INFERENCE=true COGFABRIC_MODEL=qwen/qwen3-8b \
  COGFABRIC_API_BASE=http://127.0.0.1:1234/v1 bash scripts/opencode-smoke.sh "$PWD/target/debug/cogfabric-server"
```

The script creates isolated state, a fresh random API key and a disposable file.
OpenCode is denied all actions except reading/editing that exact file. It must
perform read → edit/write → read, report the observed new status, and produce the
expected actual file contents. In managed mode it also checks that every admitted
turn launched a native worker and that every such child has a reaping audit.
The script stops only its own server and retains
logs/state at the printed path. Omit `COGFABRIC_MANAGED_INFERENCE=true` to test
direct inference instead. This is an optional real-backend test, not an
unattended CI dependency or a general coding-quality benchmark.

Shutdown also drains collective inference and tool process ownership after
request handlers finish, including reapers triggered by client disconnects.
The collective drain has its own ten-second limit and sticky failure handling.
Both native and collective cleanup are awaited before returning shutdown status.
A cleanup/audit error blocks new workers of its affected family and makes server
shutdown fail; forced host termination remains outside these guarantees.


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

For a published [project profile](PROJECT_PROFILES.md), an Engine request can use:

```json
{
  "model": "cogfabric-standard",
  "cgf_project": "example.project@1",
  "messages": [{"role": "user", "content": "Review the project plan."}]
}
```

Replace the example reference with an existing immutable version. This optional
vendor extension selects context only; it does not select another inference model
or grant the request extra tools or resources.
