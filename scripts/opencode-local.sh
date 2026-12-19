#!/usr/bin/env bash
set -Eeuo pipefail

# Start the configured local inference service when needed, then CGF and
# OpenCode. Installed LM Studio models can still be loaded via Core.

readonly API_URL="http://127.0.0.1:8234/v1"
readonly SERVER_URL="http://127.0.0.1:8234"
readonly MODEL_ID="cogfabric-agent"
readonly PROVIDER_MODEL="cogfabric/cogfabric-agent"
readonly OUTPUT_LIMIT=1024
CONTEXT_LIMIT=''

CF_HOME="${COGFABRIC_HOME:-${XDG_DATA_HOME:-${HOME:?HOME is not set}/.local/share}/cogfabric-http}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
if [[ -x "$SCRIPT_DIR/cogfabric" ]]; then
    default_cf_bin="$SCRIPT_DIR/cogfabric"
else
    default_cf_bin='cogfabric'
fi
if [[ -x "$SCRIPT_DIR/cogfabric-server" ]]; then
    default_server_bin="$SCRIPT_DIR/cogfabric-server"
else
    default_server_bin='cogfabric-server'
fi
CF_BIN="${COGFABRIC_BIN:-$default_cf_bin}"
SERVER_BIN="${COGFABRIC_SERVER_BIN:-$default_server_bin}"
OPENCODE_BIN="${OPENCODE_BIN:-opencode}"
SERVER_PID=""
LLAMA_PID=""
TMP_DIR=""
API_KEY="${COGFABRIC_SERVER_API_KEY:-}"
AUTO_LOAD="${COGFABRIC_OPENCODE_AUTO_LOAD:-1}"
KV_GPU="${COGFABRIC_OPENCODE_KV_GPU:-false}"
NATIVE_POLICY="${COGFABRIC_NATIVE_POLICY:-}"
NATIVE_APPROVED="${COGFABRIC_NATIVE_ACTIVATION_APPROVED:-0}"
NATIVE_KEY_APPROVED="${COGFABRIC_NATIVE_MODEL_KEY_EVIDENCE_APPROVED:-0}"
NATIVE_PRAXIS_ARTIFACT="${COGFABRIC_NATIVE_PRAXIS_ARTIFACT:-}"
NATIVE_NOESIS_ARTIFACT="${COGFABRIC_NATIVE_NOESIS_ARTIFACT:-}"
NATIVE_DECODER_ARTIFACT="${COGFABRIC_NATIVE_DECODER_ARTIFACT:-}"
NATIVE_ENCODER_ARTIFACTS="${COGFABRIC_NATIVE_ENCODER_ARTIFACTS:-}"
NATIVE_DEVICE="${COGFABRIC_NATIVE_DEVICE:-cpu}"
NATIVE_CUDA_DEVICE="${COGFABRIC_NATIVE_CUDA_DEVICE:-0}"
NATIVE_PIPELINE_MODE="${COGFABRIC_NATIVE_PIPELINE:-0}"
LLAMA_SERVER_BIN="${COGFABRIC_LLAMA_SERVER_BIN:-llama-server}"
LLAMA_GPU_LAYERS="${COGFABRIC_LLAMA_GPU_LAYERS:-99}"
LLAMA_PARALLEL="${COGFABRIC_LLAMA_PARALLEL:-1}"

# LM Studio's REST load endpoint does not accept a prediction-slot count.
# The approved on-demand policy can use the provider's `lms load --parallel`
# command; pass its executable path to the Rust server without shell evaluation.
if [[ -z "${COGFABRIC_LMS_CLI:-}" ]] && ! command -v lms >/dev/null 2>&1; then
    for candidate in "${HOME:?HOME is not set}/.lmstudio/bin/lms" "${HOME:?HOME is not set}/.local/bin/lms"; do
        if [[ -x "$candidate" && ! -d "$candidate" ]]; then
            export COGFABRIC_LMS_CLI="$candidate"
            break
        fi
    done
fi

die() {
    printf 'cognitive-fabric: %s\n' "$*" >&2
    exit 1
}

validate_native_pipeline_artifacts() {
    [[ -n "$NATIVE_PRAXIS_ARTIFACT" && -n "$NATIVE_NOESIS_ARTIFACT" && -n "$NATIVE_DECODER_ARTIFACT" && -n "$NATIVE_ENCODER_ARTIFACTS" ]] \
        || die 'Native pipeline mode requires COGFABRIC_NATIVE_PRAXIS_ARTIFACT, COGFABRIC_NATIVE_NOESIS_ARTIFACT, COGFABRIC_NATIVE_DECODER_ARTIFACT and newline-separated COGFABRIC_NATIVE_ENCODER_ARTIFACTS.'
    for artifact in "$NATIVE_PRAXIS_ARTIFACT" "$NATIVE_NOESIS_ARTIFACT" "$NATIVE_DECODER_ARTIFACT"; do
        [[ -f "$artifact" && ! -L "$artifact" ]] || die 'Native pipeline artifact paths must be regular, non-symlink files.'
    done
    case "$NATIVE_DEVICE" in
        cpu|cuda) ;;
        *) die 'COGFABRIC_NATIVE_DEVICE must be cpu or cuda.' ;;
    esac
    [[ "$NATIVE_CUDA_DEVICE" =~ ^[0-9]+$ ]] && (( NATIVE_CUDA_DEVICE <= 255 )) \
        || die 'COGFABRIC_NATIVE_CUDA_DEVICE must be an integer from 0 to 255.'
    local encoder_artifact_count=0 encoder_entry encoder_modality encoder_path
    while IFS= read -r encoder_entry; do
        [[ -n "$encoder_entry" ]] || continue
        [[ "$encoder_entry" == *=* ]] || die 'Each native encoder entry must be MODALITY=PATH.'
        encoder_modality="${encoder_entry%%=*}"
        encoder_path="${encoder_entry#*=}"
        case "$encoder_modality" in
            source_code|tokens|ast|intermediate_representation|graph|structured_tool_result|compiler_diagnostics|patch|binary) ;;
            *) die 'Native encoder modality is not supported.' ;;
        esac
        [[ -f "$encoder_path" && ! -L "$encoder_path" ]] || die 'Native encoder artifact paths must be regular, non-symlink files.'
        ((encoder_artifact_count += 1))
    done <<< "$NATIVE_ENCODER_ARTIFACTS"
    (( encoder_artifact_count > 0 )) || die 'Native pipeline mode requires at least one native encoder artifact.'
}

[[ "$AUTO_LOAD" == 0 || "$AUTO_LOAD" == 1 ]] || die 'COGFABRIC_OPENCODE_AUTO_LOAD must be 0 or 1.'
[[ "$KV_GPU" == true || "$KV_GPU" == false ]] || die 'COGFABRIC_OPENCODE_KV_GPU must be true or false.'
[[ "$NATIVE_APPROVED" == 0 || "$NATIVE_APPROVED" == 1 ]] || die 'COGFABRIC_NATIVE_ACTIVATION_APPROVED must be 0 or 1.'
[[ "$NATIVE_KEY_APPROVED" == 0 || "$NATIVE_KEY_APPROVED" == 1 ]] || die 'COGFABRIC_NATIVE_MODEL_KEY_EVIDENCE_APPROVED must be 0 or 1.'
[[ "$NATIVE_PIPELINE_MODE" == 0 || "$NATIVE_PIPELINE_MODE" == 1 ]] || die 'COGFABRIC_NATIVE_PIPELINE must be 0 or 1.'
if [[ -n "$NATIVE_POLICY" ]]; then
    [[ "$NATIVE_PIPELINE_MODE" != 1 ]] || die 'Native pipeline mode cannot be combined with native lifecycle activation.'
    [[ "$NATIVE_APPROVED" == 1 && "$NATIVE_KEY_APPROVED" == 1 ]] || die 'On-demand native activation requires both explicit activation and model-key evidence approval.'
    [[ -f "$NATIVE_POLICY" && ! -L "$NATIVE_POLICY" ]] || die 'The native lifecycle policy must be a regular, non-symlink file.'
elif [[ "$NATIVE_APPROVED" == 1 || "$NATIVE_KEY_APPROVED" == 1 ]]; then
    die 'Native activation approvals require COGFABRIC_NATIVE_POLICY.'
fi

# A remote/background OpenCode process cannot inherit this launcher's ephemeral
# CGF credential. Keep the inference client in this invocation's environment.
for argument in "$@"; do
    [[ "$argument" != -- ]] || break
    case "$argument" in
        --server|--server=*) die 'cogfabric-opencode requires a private OpenCode session; --server cannot inherit its ephemeral CGF token.' ;;
    esac
done

command -v bash >/dev/null 2>&1 || die 'Bash is required.'
for required in jq curl timeout openssl; do
    command -v "$required" >/dev/null 2>&1 || die "Missing dependency: $required."
done

resolve_executable() {
    local requested="$1" resolved
    if [[ "$requested" == */* ]]; then
        [[ -x "$requested" && ! -d "$requested" ]] || die "Executable is not usable: $requested"
        resolved="$(cd -- "$(dirname -- "$requested")" && pwd -P)/$(basename -- "$requested")"
    else
        resolved="$(command -v -- "$requested" 2>/dev/null || true)"
        [[ -n "$resolved" && -x "$resolved" ]] || die "Cannot find executable '$requested'; install it or set its *_BIN environment variable."
    fi
    printf '%s\n' "$resolved"
}

CF_BIN="$(resolve_executable "$CF_BIN")"
SERVER_BIN="$(resolve_executable "$SERVER_BIN")"
OPENCODE_BIN="$(resolve_executable "$OPENCODE_BIN")"

version_output="$(timeout 8 "$OPENCODE_BIN" --version 2>/dev/null || true)"
[[ -n "$version_output" ]] || die 'Could not read the OpenCode version. Install OpenCode v2 or set OPENCODE_BIN.'
if [[ "$version_output" =~ ([0-9]+)\.([0-9]+)\.([0-9]+) ]]; then
    opencode_major="${BASH_REMATCH[1]}"
else
    die "Could not identify the OpenCode version from: $version_output"
fi
(( opencode_major >= 2 )) || die "OpenCode v2 or newer is required; found: $version_output"

[[ -f opencode.json && ! -L opencode.json ]] || die "No regular opencode.json in '$PWD'. Copy /path/to/cognitive-fabric/opencode.example.json to this project, then merge its provider fields if a config already exists. The helper never creates or overwrites project configuration."
CONTEXT_LIMIT="$(jq -er '.providers.cogfabric.models["cogfabric-agent"].limit.context | select(type == "number" and . == floor and . >= 1024 and . <= 32768)' opencode.json 2>/dev/null)" \
    || die 'The OpenCode Cognitive Fabric model must declare an integer context limit from 1024 to 32768.'
jq -e --arg api "$API_URL" --arg model "$PROVIDER_MODEL" \
    --argjson context "$CONTEXT_LIMIT" --argjson output "$OUTPUT_LIMIT" '
      .model as $selected
      | ($selected == $model or any(["none", "low", "medium", "high"][]; $selected == ($model + "#" + .)))
      and .providers.cogfabric.settings.baseURL == $api
      and .providers.cogfabric.package == "@opencode/ai/providers/openai-compatible"
      and ((.providers.cogfabric.env // []) | index("COGFABRIC_SERVER_API_KEY") != null)
      and .providers.cogfabric.models["cogfabric-agent"].capabilities.tools == true
      and .providers.cogfabric.models["cogfabric-agent"].limit.context == $context
      and .providers.cogfabric.models["cogfabric-agent"].limit.output == $output
    ' opencode.json >/dev/null 2>&1 \
    || die "The opencode.json in '$PWD' does not match the Cognitive Fabric v2 provider settings. See docs/OPENCODE.md. It was left untouched."
if [[ -n "$NATIVE_POLICY" ]]; then
    minimum_policy_context="$(jq -er '
      .models | select(type == "array" and length > 0) | map(.context_length)
      | if all(.[]; type == "number" and . == floor and . >= 1 and . <= 32768)
        then min else error("invalid model context") end
    ' "$NATIVE_POLICY" 2>/dev/null)" \
        || die 'The native lifecycle policy has no valid bounded model contexts.'
    (( CONTEXT_LIMIT <= minimum_policy_context )) \
        || die "OpenCode advertises ${CONTEXT_LIMIT}-token requests, but the native policy configures at least one routed model for only ${minimum_policy_context} tokens. Set the project model limit.context to ${minimum_policy_context} or less before retrying. No provider call was made."
fi

case "$API_KEY" in
    *$'\n'*|*$'\r'*) die 'COGFABRIC_SERVER_API_KEY must not contain a newline.' ;;
esac
if [[ -n "$API_KEY" && ! "$API_KEY" =~ ^[A-Za-z0-9._~+/=-]{32,4096}$ ]]; then
    die 'COGFABRIC_SERVER_API_KEY must be 32–4096 characters using letters, digits, or . _ ~ + / = -.'
fi

if [[ "$CF_HOME" != /* ]]; then
    CF_HOME="$PWD/$CF_HOME"
fi
mkdir -p -m 700 -- "$CF_HOME" || die "Cannot create private state directory: $CF_HOME"
[[ -d "$CF_HOME" && ! -L "$CF_HOME" ]] || die "State directory must be a real directory, not a symlink: $CF_HOME"
home_mode="$(stat -c '%a' -- "$CF_HOME" 2>/dev/null)" || die "Cannot inspect permissions on $CF_HOME"
(( (8#$home_mode & 077) == 0 )) || die "State directory $CF_HOME must be private (run chmod 700 '$CF_HOME')."

config_file="$CF_HOME/config.json"
[[ -f "$config_file" && ! -L "$config_file" ]] || die "No configured Cognitive Fabric workspace at $CF_HOME. Configure it as described in docs/OPENCODE.md; this helper only loads the model already selected in that configuration."
config_mode="$(stat -c '%a' -- "$config_file" 2>/dev/null)" || die "Cannot inspect permissions on $config_file"
(( (8#$config_mode & 077) == 0 )) || die "Configuration $config_file must be private (run chmod 600 '$config_file')."

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/cogfabric-opencode.XXXXXX")" || die 'Could not create a private temporary directory.'
chmod 700 "$TMP_DIR"
umask 077
readonly SERVER_LOG="$TMP_DIR/server.log"
readonly LLAMA_LOG="$TMP_DIR/llama-server.log"
readonly CHECK_LOG="$TMP_DIR/preflight.log"
readonly CURL_CONFIG="$TMP_DIR/curl-auth.conf"

cleanup_server() {
    [[ -n "$SERVER_PID" ]] || return 0
    if kill -0 "$SERVER_PID" 2>/dev/null; then
        kill -INT "$SERVER_PID" 2>/dev/null || true
        for _ in {1..10}; do
            kill -0 "$SERVER_PID" 2>/dev/null || break
            sleep 1
        done
        if kill -0 "$SERVER_PID" 2>/dev/null; then
            kill -TERM "$SERVER_PID" 2>/dev/null || true
            for _ in {1..3}; do
                kill -0 "$SERVER_PID" 2>/dev/null || break
                sleep 1
            done
        fi
        if kill -0 "$SERVER_PID" 2>/dev/null; then
            kill -KILL "$SERVER_PID" 2>/dev/null || true
        fi
    fi
    wait "$SERVER_PID" 2>/dev/null || true
    SERVER_PID=""
}

cleanup_llama() {
    [[ -n "$LLAMA_PID" ]] || return 0
    if kill -0 "$LLAMA_PID" 2>/dev/null; then
        kill -INT "$LLAMA_PID" 2>/dev/null || true
        for _ in {1..15}; do
            kill -0 "$LLAMA_PID" 2>/dev/null || break
            sleep 1
        done
        if kill -0 "$LLAMA_PID" 2>/dev/null; then
            kill -TERM "$LLAMA_PID" 2>/dev/null || true
            for _ in {1..5}; do
                kill -0 "$LLAMA_PID" 2>/dev/null || break
                sleep 1
            done
        fi
        if kill -0 "$LLAMA_PID" 2>/dev/null; then
            kill -KILL "$LLAMA_PID" 2>/dev/null || true
        fi
    fi
    wait "$LLAMA_PID" 2>/dev/null || true
    LLAMA_PID=""
}

on_exit() {
    local result=$?
    cleanup_server
    cleanup_llama
    if [[ -n "$TMP_DIR" ]]; then
        rm -f -- "$CURL_CONFIG"
        rm -f -- "$TMP_DIR/config.json" "$TMP_DIR/diagnostics.json" "$TMP_DIR/models.json" \
            "$TMP_DIR/residency.json" "$TMP_DIR/residency.log" "$TMP_DIR/managed-status.json" "$TMP_DIR/load.json"
        if (( result != 0 )) && [[ -s "$CHECK_LOG" ]]; then
            printf 'Private diagnostic log: %s\n' "$CHECK_LOG" >&2
        else
            rm -f -- "$CHECK_LOG"
        fi
        if [[ -s "$SERVER_LOG" ]]; then
            printf 'Private server log: %s\n' "$SERVER_LOG" >&2
        else
            rm -f -- "$SERVER_LOG"
        fi
        if [[ -s "$LLAMA_LOG" ]]; then
            printf 'Private llama-server log: %s\n' "$LLAMA_LOG" >&2
        else
            rm -f -- "$LLAMA_LOG"
        fi
        # Keep the protected server log for diagnosis; it contains no client key.
        rmdir "$TMP_DIR" 2>/dev/null || true
    fi
    exit "$result"
}
trap on_exit EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if ! timeout 12 "$CF_BIN" --home "$CF_HOME" --json config-show >"$TMP_DIR/config.json" 2>"$CHECK_LOG"; then
    die "Could not read Cognitive Fabric configuration. See the private diagnostic log: $CHECK_LOG"
fi
jq -e '.backend == "openai-local" and (.max_tokens | type == "number" and . >= 1024) and (.max_tool_calls | type == "number" and . >= 1)' \
    "$TMP_DIR/config.json" >/dev/null 2>&1 \
    || die 'This workspace must use backend openai-local, max_tokens of at least 1024, and max_tool_calls of at least 1. Inspect it with cogfabric --home <path> config-show; no configuration was changed.'

# LM Studio's native inventory reports the context length of each currently
# loaded instance. Check it when that endpoint is available; generic
# OpenAI-compatible providers do not have a common context-inventory API.
configured_api_base="$(jq -r '.api_base // empty' "$TMP_DIR/config.json")"
configured_model="$(jq -r '.model // empty' "$TMP_DIR/config.json")"
configured_backend="$(jq -r '.backend // empty' "$TMP_DIR/config.json")"
configured_reasoning_effort="$(jq -r '.reasoning_effort // "default"' "$TMP_DIR/config.json")"
native_only_client="$(jq -r '.native_only_client // false' "$TMP_DIR/config.json")"
upstream_context=''
if [[ "$NATIVE_PIPELINE_MODE" == 1 ]]; then
    validate_native_pipeline_artifacts
    printf 'Native pipeline mode: pinned Praxis-Noesis, modality encoders and byte decoder handle OpenCode chat/tool turns with no upstream inference probe.\n'
elif [[ "$native_only_client" == true ]]; then
    configured_model="$(jq -r '.role_profiles.language.model // empty' "$TMP_DIR/config.json")"
    [[ -n "$configured_model" ]] || die 'Native-only client mode requires a configured language model.'
    if [[ -n "$NATIVE_POLICY" ]]; then
        jq -e '.typed_module_worker == true' "$NATIVE_POLICY" >/dev/null 2>&1 \
            || die 'Native-only client mode requires typed_module_worker in the approved native lifecycle policy.'
    fi
    printf 'Native-only client mode: reasoning-model calls are disabled; supported structured tasks use the typed worker.\n'
fi

# The workspace model is the source of truth for a managed llama.cpp process.
# Reuse a matching endpoint; start llama-server only when the configured
# loopback endpoint is down, and never replace an unrelated process.
if [[ "$configured_backend" == openai-local && -z "$NATIVE_POLICY" && "$NATIVE_PIPELINE_MODE" != 1 && "$native_only_client" != true ]]; then
    if [[ "$configured_api_base" =~ ^http://(127\.0\.0\.1|localhost):([0-9]+)/v1/?$ ]]; then
        llama_host="${BASH_REMATCH[1]}"
        llama_port="${BASH_REMATCH[2]}"
        llama_models_url="${configured_api_base%/}/models"
        llama_http_status="$(curl --noproxy '*' --silent --show-error --max-time 2 --output "$TMP_DIR/upstream-models.json" --write-out '%{http_code}' "$llama_models_url" 2>/dev/null || true)"
        if [[ "$llama_http_status" =~ ^2[0-9][0-9]$ ]]; then
            jq -e --arg model "$configured_model" '(.data // []) | any(.[]; .id == $model or ((.aliases // []) | index($model) != null))' "$TMP_DIR/upstream-models.json" >/dev/null 2>&1 \
                || die "An inference service already responds at $configured_api_base but does not advertise configured model '$configured_model'. Its process was left running."
            advertised_context="$(jq -r --arg model "$configured_model" '(.data // [])[] | select(.id == $model or ((.aliases // []) | index($model) != null)) | .meta.n_ctx // empty' "$TMP_DIR/upstream-models.json" | head -n1)"
            if [[ "$advertised_context" =~ ^[0-9]+$ ]] && (( advertised_context < CONTEXT_LIMIT )); then
                die "Configured model '$configured_model' reports ${advertised_context}-token context, below OpenCode's ${CONTEXT_LIMIT}-token declaration. Lower the project limit or choose a model with a larger context."
            fi
            upstream_context="$advertised_context"
            printf 'Reusing configured inference model %s at %s.\n' "$configured_model" "$configured_api_base"
        elif [[ "$llama_http_status" == 000 || -z "$llama_http_status" ]]; then
            LLAMA_SERVER_BIN="$(resolve_executable "$LLAMA_SERVER_BIN")"
            [[ "$LLAMA_GPU_LAYERS" =~ ^[0-9]+$ ]] || die 'COGFABRIC_LLAMA_GPU_LAYERS must be a non-negative integer.'
            [[ "$LLAMA_PARALLEL" =~ ^[1-9][0-9]*$ ]] || die 'COGFABRIC_LLAMA_PARALLEL must be a positive integer.'
            llama_args=(
                --hf-repo "$configured_model" \
                --alias "$configured_model" \
                --n-gpu-layers "$LLAMA_GPU_LAYERS" \
                --ctx-size "$CONTEXT_LIMIT" \
                --flash-attn on \
                --parallel "$LLAMA_PARALLEL" \
                --jinja \
                --host "$llama_host" \
                --port "$llama_port"
            )
            if [[ "$configured_reasoning_effort" == none ]]; then
                llama_args+=(--reasoning off)
            elif [[ -n "$configured_reasoning_effort" && "$configured_reasoning_effort" != default ]]; then
                llama_args+=(--reasoning-effort "$configured_reasoning_effort")
            fi
            "$LLAMA_SERVER_BIN" "${llama_args[@]}" >"$LLAMA_LOG" 2>&1 &
            LLAMA_PID=$!
            printf 'Starting llama-server for configured model %s at %s (PID %s).\n' "$configured_model" "$configured_api_base" "$LLAMA_PID"
            llama_ready=0
            for _ in {1..180}; do
                if ! kill -0 "$LLAMA_PID" 2>/dev/null; then
                    die "llama-server exited while loading '$configured_model'. Its private log is at $LLAMA_LOG"
                fi
                llama_http_status="$(curl --noproxy '*' --silent --show-error --max-time 2 --output "$TMP_DIR/upstream-models.json" --write-out '%{http_code}' "$llama_models_url" 2>/dev/null || true)"
                if [[ "$llama_http_status" =~ ^2[0-9][0-9]$ ]] && jq -e --arg model "$configured_model" '(.data // []) | any(.[]; .id == $model or ((.aliases // []) | index($model) != null))' "$TMP_DIR/upstream-models.json" >/dev/null 2>&1; then
                    llama_ready=1
                    break
                fi
                sleep 1
            done
            [[ "$llama_ready" == 1 ]] || die "llama-server did not advertise configured model '$configured_model' at $configured_api_base. Its private log is at $LLAMA_LOG"
            upstream_context="$(jq -r --arg model "$configured_model" '(.data // [])[] | select(.id == $model or ((.aliases // []) | index($model) != null)) | .meta.n_ctx // empty' "$TMP_DIR/upstream-models.json" | head -n1)"
            if [[ "$upstream_context" =~ ^[0-9]+$ ]] && (( upstream_context < CONTEXT_LIMIT )); then
                die "Configured model '$configured_model' reports ${upstream_context}-token context, below OpenCode's ${CONTEXT_LIMIT}-token declaration. Lower the project limit or choose a model with a larger context."
            fi
        else
            die "The configured inference endpoint $configured_api_base returned HTTP $llama_http_status but is not a compatible OpenAI model endpoint. It was left running."
        fi
    else
        printf 'Configured inference endpoint %s is not a loopback HTTP /v1 endpoint; it must already be running.\n' "$configured_api_base"
    fi
fi

if [[ -z "$NATIVE_POLICY" && "$NATIVE_PIPELINE_MODE" != 1 ]]; then
if [[ "$configured_backend" == openai-local && "$upstream_context" =~ ^[0-9]+$ ]]; then
    printf 'Configured inference model %s reports %s tokens of context.\n' "$configured_model" "$upstream_context"
else
native_authority="$(jq -r '.api_base | try capture("^http://(?<authority>[^/]+)/(?:api/)?v1/?$").authority catch empty' "$TMP_DIR/config.json" 2>/dev/null || true)"
if [[ -n "$native_authority" ]]; then
    native_api_base="http://${native_authority}/api/v1"
    native_args=(--home "$CF_HOME" --json residency-status --api-base "$native_api_base")
    if [[ -n "${COGFABRIC_RESIDENCY_API_KEY:-}" ]]; then
        native_args+=(--authenticate)
    fi
    if timeout 8 "$CF_BIN" "${native_args[@]}" >"$TMP_DIR/residency.json" 2>"$TMP_DIR/residency.log"; then
        if jq -e '.adapter == "lmstudio-native-v1" and (.models | type == "array")' "$TMP_DIR/residency.json" >/dev/null 2>&1; then
            loaded_contexts="$(jq -c --arg model "$configured_model" '[.models[] | if .key == $model then .loaded_instances[] else .loaded_instances[] | select(.id == $model) end | .config.context_length]' "$TMP_DIR/residency.json")"
            loaded_count="$(jq 'length' <<<"$loaded_contexts")"
            if [[ "$AUTO_LOAD" == 1 ]]; then
                if ! timeout 12 "$CF_BIN" --home "$CF_HOME" --json residency-managed-status --api-base "$native_api_base" >"$TMP_DIR/managed-status.json" 2>"$CHECK_LOG"; then
                    die "Could not inspect managed model history. See $CHECK_LOG"
                fi
                jq -e '.managed_lifecycle_blocked == false and .unresolved_provider_operation == false' "$TMP_DIR/managed-status.json" >/dev/null \
                    || die 'Unresolved model lifecycle history requires operator reconciliation; no load or inference was attempted.'
            fi
            if (( loaded_count == 0 )); then
                [[ "$AUTO_LOAD" == 1 ]] || die "Configured model '$configured_model' is unloaded. Load it manually or set COGFABRIC_OPENCODE_AUTO_LOAD=1."
                jq -e --arg model "$configured_model" 'any(.models[]; .key == $model and .type == "llm" and (.loaded_instances | length) == 0)' "$TMP_DIR/residency.json" >/dev/null \
                    || die 'The configured model is not an installed native LLM key; select an installed model in Core configuration. No download was attempted.'
                load_args=(--home "$CF_HOME" --json residency-managed-load --api-base "$native_api_base" --model "$configured_model" --context-length "$CONTEXT_LIMIT" --offload-kv-cache-to-gpu "$KV_GPU" --human-approve)
                if [[ -n "${COGFABRIC_RESIDENCY_API_KEY:-}" ]]; then
                    load_args+=(--authenticate)
                fi
                printf 'Loading configured LM Studio model %s with %s tokens of context (KV cache on GPU: %s).\n' "$configured_model" "$CONTEXT_LIMIT" "$KV_GPU"
                if ! timeout 90 "$CF_BIN" "${load_args[@]}" >"$TMP_DIR/load.json" 2>"$CHECK_LOG"; then
                    die "Model load failed or its outcome is unknown. No retry or unload was attempted; inspect managed residency history and $CHECK_LOG before retrying."
                fi
                jq -e --arg model "$configured_model" --argjson context "$CONTEXT_LIMIT" --argjson gpu "$KV_GPU" '.server_confirmed == true and .receipt.model_key == $model and .receipt.context_length == $context and .receipt.offload_kv_cache_to_gpu == $gpu' "$TMP_DIR/load.json" >/dev/null \
                    || die 'Model load was not confirmed; inspect managed residency history. No retry was attempted.'
                # Re-observe after the confirmed API call, before any inference.
                timeout 8 "$CF_BIN" "${native_args[@]}" >"$TMP_DIR/residency.json" 2>"$CHECK_LOG" \
                    || die 'Could not observe the loaded model; no inference was attempted.'
                loaded_contexts="$(jq -c --arg model "$configured_model" '[.models[] | select(.key == $model) | .loaded_instances[] | .config.context_length]' "$TMP_DIR/residency.json")"
                loaded_count="$(jq 'length' <<<"$loaded_contexts")"
                (( loaded_count > 0 )) || die 'The configured model is still unloaded after the load call.'
            fi
            smallest_context="$(jq 'min' <<<"$loaded_contexts")"
            if (( smallest_context < CONTEXT_LIMIT )); then
                die "Loaded model '$configured_model' reports a $smallest_context-token context, below OpenCode's declared $CONTEXT_LIMIT. Stop it and load/reload it manually with a context of at least $CONTEXT_LIMIT, then rerun. The helper will not change model settings."
            fi
            printf 'LM Studio reports %s loaded instance(s) of %s with at least %s tokens of context.\n' "$loaded_count" "$configured_model" "$smallest_context"
        else
            printf 'Warning: native provider context inventory returned an unrecognized response; actual loaded context is unknown.\n' >&2
        fi
    else
        printf 'Warning: native provider context inventory is unavailable; actual loaded context is unknown. Continuing with the configured %s-token OpenCode declaration.\n' "$CONTEXT_LIMIT" >&2
    fi
else
    printf 'Warning: configured API base %s does not expose the standard LM Studio /v1 path; actual loaded context is unknown. Continuing with the configured %s-token OpenCode declaration.\n' "$configured_api_base" "$CONTEXT_LIMIT" >&2
fi
fi
else
    printf 'On-demand native activation is enabled under the supplied policy; the launcher will not preload models.\n'
fi

diagnostics_args=(--home "$CF_HOME" --json diagnostics)
if [[ -z "$NATIVE_POLICY" && "$NATIVE_PIPELINE_MODE" != 1 ]]; then
    diagnostics_args+=(--probe-inference)
    if ! timeout 20 "$CF_BIN" "${diagnostics_args[@]}" >"$TMP_DIR/diagnostics.json" 2>"$CHECK_LOG"; then
        die "The configured upstream inference service did not pass diagnostics. Start the inference server, then retry. Automatic loading requires the native LM Studio API. See docs/OPENCODE.md and the private diagnostic log: $CHECK_LOG"
    fi
    if [[ "$native_only_client" == true ]]; then
        jq -e --arg model "$configured_model" '.inference_discovery.status == "responded" and (.inference_discovery.advertised_models | index($model) != null)' \
            "$TMP_DIR/diagnostics.json" >/dev/null 2>&1 \
            || die "The configured upstream server is not advertising the language model. See the private diagnostic log: $CHECK_LOG"
    else
        jq -e '.inference_discovery.status == "responded" and .inference_discovery.all_configured_models_advertised == true' \
            "$TMP_DIR/diagnostics.json" >/dev/null 2>&1 \
            || die "The configured upstream server is not advertising every configured model. Start the model server and check its configured model; automatic loading requires the native LM Studio API. See the private diagnostic log: $CHECK_LOG"
    fi
fi

# Configure a private curl file so the bearer key does not appear in process
# arguments. It is deleted after the one local service probe.
write_curl_auth() {
    [[ -n "$API_KEY" ]] || return 0
    printf 'header = "Authorization: Bearer %s"\n' "$API_KEY" >"$CURL_CONFIG"
    chmod 600 "$CURL_CONFIG"
}
probe_server() {
    local code
    if [[ -n "$API_KEY" ]]; then
        write_curl_auth
        code="$(curl --config "$CURL_CONFIG" --noproxy '*' --silent --show-error --max-time 3 \
            --output "$TMP_DIR/models.json" --write-out '%{http_code}' "$API_URL/models" 2>/dev/null || true)"
    else
        code="$(curl --noproxy '*' --silent --show-error --max-time 3 \
            --output "$TMP_DIR/models.json" --write-out '%{http_code}' "$API_URL/models" 2>/dev/null || true)"
    fi
    printf '%s' "$code"
}

http_status="$(probe_server)"
if [[ "$http_status" =~ ^2[0-9][0-9]$ ]]; then
    [[ -z "$NATIVE_POLICY" ]] || die 'On-demand activation requires a server started with the supplied policy; an existing server cannot be verified and was left running.'
    [[ "$native_only_client" != true ]] || die 'Native-only client mode requires a server started with the typed worker; the existing server cannot be verified and was left running.'
    jq -e --arg id "$MODEL_ID" '.data | any(.id == $id)' "$TMP_DIR/models.json" >/dev/null 2>&1 \
        || die "An authenticated service is already listening at 127.0.0.1:8234 but does not offer $MODEL_ID. Its process was left running."
    SERVER_PID=""
    printf 'Reusing the authenticated Cognitive Fabric server at %s\n' "$API_URL"
elif [[ "$http_status" == 000 || -z "$http_status" ]]; then
    if [[ -z "$API_KEY" ]]; then
        API_KEY="$(openssl rand -hex 32 2>/dev/null)" || die 'Could not create an ephemeral server key; set COGFABRIC_SERVER_API_KEY or install OpenSSL.'
        [[ "$API_KEY" =~ ^[A-Fa-f0-9]{64}$ ]] || die 'OpenSSL returned an invalid ephemeral key.'
    fi
    export COGFABRIC_SERVER_API_KEY="$API_KEY"
    server_args=(--home "$CF_HOME" --bind 127.0.0.1:8234)
    if [[ -n "$NATIVE_POLICY" ]]; then
        server_args+=(--native-lifecycle-policy "$NATIVE_POLICY" --approve-native-lifecycle --activate-client-native-models --allow-client-model-key-evidence)
    elif [[ "$native_only_client" == true && "$NATIVE_PIPELINE_MODE" != 1 ]]; then
        server_args+=(--typed-module-worker)
    fi
    if [[ "$NATIVE_PIPELINE_MODE" == 1 ]]; then
        server_args+=(
            --native-pipeline-only
            --experimental-jev-artifact "praxis=$NATIVE_PRAXIS_ARTIFACT"
            --experimental-jev-artifact "noesis=$NATIVE_NOESIS_ARTIFACT"
            --approve-experimental-jev-artifacts
            --native-decoder-artifact "$NATIVE_DECODER_ARTIFACT"
            --approve-native-decoder-artifact
            --native-device "$NATIVE_DEVICE"
            --approve-native-encoder-artifacts
        )
        [[ "$NATIVE_DEVICE" != cuda ]] || server_args+=(--cuda-device "$NATIVE_CUDA_DEVICE")
        while IFS= read -r encoder_entry; do
            [[ -n "$encoder_entry" ]] || continue
            server_args+=(--native-encoder-artifact "$encoder_entry")
        done <<< "$NATIVE_ENCODER_ARTIFACTS"
    fi
    "$SERVER_BIN" "${server_args[@]}" >"$SERVER_LOG" 2>&1 &
    SERVER_PID=$!
    write_curl_auth
    ready=0
    for _ in {1..25}; do
        if ! kill -0 "$SERVER_PID" 2>/dev/null; then
            die "Cognitive Fabric server exited during startup. Its private log is at $SERVER_LOG"
        fi
        http_status="$(probe_server)"
        if [[ "$http_status" =~ ^2[0-9][0-9]$ ]] && jq -e --arg id "$MODEL_ID" '.data | any(.id == $id)' "$TMP_DIR/models.json" >/dev/null 2>&1; then
            ready=1
            break
        fi
        sleep 1
    done
    [[ "$ready" == 1 ]] || die "Cognitive Fabric server did not become ready at $API_URL. Its private log is at $SERVER_LOG"
    printf 'Started Cognitive Fabric HTTP server on 127.0.0.1:8234 (ephemeral key; not saved).\n'
else
    [[ "$http_status" != 401 && "$http_status" != 403 ]] \
        || die 'A service already responds on 127.0.0.1:8234 but rejected the supplied key. Set the correct COGFABRIC_SERVER_API_KEY; the service was left running.'
    die "A service already responds on 127.0.0.1:8234 (HTTP $http_status), but it could not be authenticated as Cognitive Fabric. Stop or reconfigure that service; this helper left it running."
fi
rm -f -- "$CURL_CONFIG"

export COGFABRIC_SERVER_API_KEY="$API_KEY"
printf 'Starting OpenCode %s from %s\n' "$version_output" "$PWD"
set +e
"$OPENCODE_BIN" --standalone "$@"
opencode_status=$?
set -e
exit "$opencode_status"
