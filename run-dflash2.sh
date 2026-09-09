#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
CONTAINER_NAME="qwen38-dflash2-benchmark"
CONTAINER_LABEL="com.michele.benchmark=qwen38-dflash2"
IMAGE="lmsysorg/sglang@sha256:00205b89f74691f76a0ffbd6846376d9323971930a5d59bf63a65dadc7d67927"
SERVED_MODEL="qwen3.8-27b-dflash2"

PORT="${PORT:-8888}"
MEM_FRACTION="${MEM_FRACTION:-0.80}"
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-1800}"
POLL_INTERVAL="${POLL_INTERVAL:-5}"
REPEATS="${REPEATS:-3}"
MAX_TOKENS="${MAX_TOKENS:-512}"
REQUEST_TIMEOUT="${REQUEST_TIMEOUT:-600}"
HF_CACHE="${HF_CACHE:-/home/michele/.cache/huggingface}"
LOG_FILE="${LOG_FILE:-${SCRIPT_DIR}/.sglang-dflash2.log}"
RESULTS_DIR="${RESULTS_DIR:-${SCRIPT_DIR}/results-dflash2}"
BASE_URL="http://127.0.0.1:${PORT}"
RESOLVED_CONTAINER_ID=""
SERVER_ARGS=(
  python3 -m sglang.launch_server
  --host 0.0.0.0
  --port 30000
  --model-path RadixArk/Qwen3.8-27B-NVFP4
  --revision 319f741cce68d7914884900c138a1fbb70a42f30
  --served-model-name "$SERVED_MODEL"
  --trust-remote-code
  --context-length 262144
  --mem-fraction-static "$MEM_FRACTION"
  --attention-backend flashinfer
  --chunked-prefill-size 8192
  --kv-cache-dtype bf16
  --reasoning-parser qwen3
  --tool-call-parser qwen3_coder
  --speculative-algorithm DFLASH
  --speculative-draft-model-path maurienne-ai/Qwen3.8-27B-DFlash2-NVFP4-RTNcal
  --speculative-draft-model-revision bd7a934213c47a9e7ef69eef36bb3325f47fd1f1
  --speculative-draft-model-quantization modelopt_fp4
  --speculative-num-draft-tokens 8
  --max-running-requests 4
  --disable-prefill-cuda-graph
)

usage() {
  echo "Usage: ./run-dflash2.sh start|test|status|logs|stop" >&2
}

fail() {
  echo "run-dflash2.sh: $*" >&2
  exit 1
}

validate_positive_integer() {
  local name="$1"
  local value="$2"
  [[ "$value" =~ ^[1-9][0-9]*$ ]] || fail "$name must be a positive integer"
}

resolve_owned_container() {
  local identity actual_label
  if ! identity="$(docker inspect --format '{{.Id}}{{printf "\t"}}{{index .Config.Labels "com.michele.benchmark"}}' "$CONTAINER_NAME" 2>/dev/null)"; then
    return 1
  fi
  IFS=$'\t' read -r RESOLVED_CONTAINER_ID actual_label <<<"$identity"
  [[ -n "$RESOLVED_CONTAINER_ID" && "$actual_label" == "qwen38-dflash2" ]] || {
    fail "refusing container $CONTAINER_NAME: required label $CONTAINER_LABEL"
  }
}

validate_container_config() {
  docker inspect "$RESOLVED_CONTAINER_ID" | python3 -c '
import json
import sys

container_id, image, cache, port, *expected_command = sys.argv[1:]

def reject(reason):
    print(f"container configuration mismatch: {reason}", file=sys.stderr)
    raise SystemExit(1)

try:
    payload = json.load(sys.stdin)
    config = payload[0]
except (IndexError, KeyError, TypeError, ValueError) as error:
    reject(f"invalid docker inspect response ({error})")

if config.get("Id") != container_id:
    reject("container ID changed during inspection")
runtime = config.get("Config") or {}
host = config.get("HostConfig") or {}
if runtime.get("Image") != image:
    reject("image digest reference")
if "Entrypoint" not in runtime or runtime.get("Entrypoint") is not None:
    reject("image entrypoint")
if runtime.get("Cmd") != expected_command:
    reject("server command")
if (runtime.get("Labels") or {}).get("com.michele.benchmark") != "qwen38-dflash2":
    reject("ownership label")
if host.get("IpcMode") != "host":
    reject("IPC mode")
if host.get("NetworkMode") not in {"default", "bridge"}:
    reject("network mode")

expected_bind = f"{cache}:/root/.cache/huggingface"
if not any(bind in {expected_bind, expected_bind + ":rw"} for bind in host.get("Binds") or []):
    reject("Hugging Face cache mount")

bindings = (host.get("PortBindings") or {}).get("30000/tcp") or []
if bindings != [{"HostIp": "127.0.0.1", "HostPort": port}]:
    reject("loopback port binding")

device_requests = host.get("DeviceRequests") or []
if not any(
    request.get("Count") == -1
    and any("gpu" in capabilities for capabilities in request.get("Capabilities") or [])
    for request in device_requests
    if isinstance(request, dict)
):
    reject("all-GPU device request")
' "$RESOLVED_CONTAINER_ID" "$IMAGE" "$HF_CACHE" "$PORT" "${SERVER_ARGS[@]}" || {
    fail "refusing to reuse container with mismatched immutable configuration"
  }
}

require_running_container() {
  resolve_owned_container || fail "container $CONTAINER_NAME does not exist; run start first"
  validate_container_config
  [[ "$(docker inspect --format '{{.State.Running}}' "$RESOLVED_CONTAINER_ID" 2>/dev/null)" == "true" ]] || {
    fail "container $CONTAINER_NAME is not running"
  }
}

show_diagnostic_logs() {
  docker logs "$RESOLVED_CONTAINER_ID" >&2 2>&1 || true
}

verify_dflash_logs() {
  local temporary_log
  temporary_log="$(mktemp "${LOG_FILE}.tmp.XXXXXX")" || {
    fail "cannot create temporary container log"
  }
  if ! docker logs "$RESOLVED_CONTAINER_ID" >"$temporary_log" 2>&1; then
    cat "$temporary_log" >&2
    rm -f -- "$temporary_log"
    fail "container log capture failed"
  fi
  if ! grep -Fq -e "speculative_algorithm='DFLASH'" -e "'speculative_algorithm': 'DFLASH'" "$temporary_log"; then
    rm -f -- "$temporary_log"
    fail "missing DFLASH configuration marker in container log"
  fi
  if ! grep -Fq "Initialized DFLASH draft runner" "$temporary_log"; then
    rm -f -- "$temporary_log"
    fail "missing initialized DFLASH draft runner marker in container log"
  fi
  if ! mv -f -- "$temporary_log" "$LOG_FILE"; then
    rm -f -- "$temporary_log"
    fail "cannot replace container log evidence"
  fi
}

verify_ready() {
  local deadline="$1"
  curl_before_deadline "$deadline" "${BASE_URL}/health" >/dev/null || {
    fail "health check failed: ${BASE_URL}/health"
  }

  local models_json
  models_json="$(curl_before_deadline "$deadline" "${BASE_URL}/v1/models")" || {
    fail "model listing failed: ${BASE_URL}/v1/models"
  }
  python3 -c '
import json
import sys

payload = json.load(sys.stdin)
models = payload.get("data", [])
if not any(isinstance(model, dict) and model.get("id") == "qwen3.8-27b-dflash2" for model in models):
    raise SystemExit(1)
' <<<"$models_json" || fail "model listing does not contain $SERVED_MODEL"

  verify_dflash_logs
}

curl_before_deadline() {
  local deadline="$1"
  local url="$2"
  local remaining=$((deadline - SECONDS))
  ((remaining > 0)) || return 124
  local connect_timeout="$remaining"
  if ((connect_timeout > 5)); then
    connect_timeout=5
  fi
  timeout --kill-after=1s "${remaining}s" \
    curl -fsS \
    --connect-timeout "$connect_timeout" \
    --max-time "$remaining" \
    "$url"
}

wait_for_health() {
  local deadline="$1"
  while ! curl_before_deadline "$deadline" "${BASE_URL}/health" >/dev/null 2>&1; do
    if [[ "$(docker inspect --format '{{.State.Running}}' "$RESOLVED_CONTAINER_ID" 2>/dev/null || true)" != "true" ]]; then
      show_diagnostic_logs
      fail "container exited during startup"
    fi
    local remaining=$((deadline - SECONDS))
    if ((remaining <= 0)); then
      show_diagnostic_logs
      fail "startup timed out after ${STARTUP_TIMEOUT}s"
    fi
    local sleep_for="$POLL_INTERVAL"
    if ((sleep_for > remaining)); then
      sleep_for="$remaining"
    fi
    sleep "$sleep_for"
  done
}

port_is_available() {
  python3 - "$PORT" <<'PY'
import socket
import sys

port = int(sys.argv[1])
with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
    probe.bind(("127.0.0.1", port))
PY
}

start_server() {
  command -v curl >/dev/null 2>&1 || fail "curl not found in PATH"
  command -v python3 >/dev/null 2>&1 || fail "python3 not found in PATH"
  command -v timeout >/dev/null 2>&1 || fail "timeout not found in PATH"
  local deadline
  if resolve_owned_container; then
    validate_container_config
    if [[ "$(docker inspect --format '{{.State.Running}}' "$RESOLVED_CONTAINER_ID" 2>/dev/null)" != "true" ]]; then
      fail "owned container $CONTAINER_NAME is stopped; run stop before recreating it"
    fi
    deadline=$((SECONDS + STARTUP_TIMEOUT))
    verify_ready "$deadline"
    echo "DFlash2 ready at $BASE_URL (existing container)"
    return
  fi

  port_is_available || fail "PORT $PORT is already occupied"
  mkdir -p "$HF_CACHE"
  [[ -d "$HF_CACHE" && -r "$HF_CACHE" && -w "$HF_CACHE" ]] || {
    fail "HF_CACHE must be a readable, writable directory: $HF_CACHE"
  }

  if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    docker pull "$IMAGE"
  fi

  RESOLVED_CONTAINER_ID="$(docker run -d \
    --name "$CONTAINER_NAME" \
    --label "$CONTAINER_LABEL" \
    --gpus all \
    --ipc=host \
    -p "127.0.0.1:${PORT}:30000" \
    -v "${HF_CACHE}:/root/.cache/huggingface" \
    "$IMAGE" \
    "${SERVER_ARGS[@]}")"

  deadline=$((SECONDS + STARTUP_TIMEOUT))
  wait_for_health "$deadline"
  verify_ready "$deadline"
  echo "DFlash2 ready at $BASE_URL"
}

run_benchmark() {
  command -v curl >/dev/null 2>&1 || fail "curl not found in PATH"
  command -v python3 >/dev/null 2>&1 || fail "python3 not found in PATH"
  command -v timeout >/dev/null 2>&1 || fail "timeout not found in PATH"
  require_running_container
  verify_ready "$((SECONDS + STARTUP_TIMEOUT))"
  python3 "${SCRIPT_DIR}/dflash_bench.py" \
    --base-url "$BASE_URL" \
    --model "$SERVED_MODEL" \
    --repeats "$REPEATS" \
    --max-tokens "$MAX_TOKENS" \
    --timeout "$REQUEST_TIMEOUT" \
    --results "$RESULTS_DIR"
}

show_status() {
  command -v curl >/dev/null 2>&1 || fail "curl not found in PATH"
  command -v python3 >/dev/null 2>&1 || fail "python3 not found in PATH"
  command -v timeout >/dev/null 2>&1 || fail "timeout not found in PATH"
  require_running_container
  echo "container: running ($CONTAINER_NAME)"
  verify_ready "$((SECONDS + STARTUP_TIMEOUT))"
  echo "health: ready"
  echo "model: $SERVED_MODEL"
  echo "DFlash2: initialized"
}

[[ $# -eq 1 ]] || {
  usage
  exit 2
}
COMMAND="$1"
case "$COMMAND" in
  start|test|status|logs|stop) ;;
  *)
    usage
    exit 2
    ;;
esac

validate_positive_integer PORT "$PORT"
if ((${#PORT} > 5)) || ((10#$PORT > 65535)); then
  fail "PORT must be between 1 and 65535"
fi
validate_positive_integer STARTUP_TIMEOUT "$STARTUP_TIMEOUT"
validate_positive_integer POLL_INTERVAL "$POLL_INTERVAL"
validate_positive_integer REPEATS "$REPEATS"
validate_positive_integer MAX_TOKENS "$MAX_TOKENS"
validate_positive_integer REQUEST_TIMEOUT "$REQUEST_TIMEOUT"
[[ "$MEM_FRACTION" =~ ^0?\.[0-9]*[1-9][0-9]*$ ]] || {
  fail "MEM_FRACTION must satisfy 0 < MEM_FRACTION < 1"
}

command -v docker >/dev/null 2>&1 || fail "docker not found in PATH"
docker info >/dev/null 2>&1 || fail "Docker daemon is unavailable"

case "$COMMAND" in
  start)
    start_server
    ;;
  test)
    run_benchmark
    ;;
  status)
    show_status
    ;;
  logs)
    resolve_owned_container || fail "container $CONTAINER_NAME does not exist"
    docker logs "$RESOLVED_CONTAINER_ID" 2>&1 | tee "$LOG_FILE"
    ;;
  stop)
    resolve_owned_container || fail "container $CONTAINER_NAME does not exist"
    docker rm -f "$RESOLVED_CONTAINER_ID" >/dev/null
    echo "Removed $CONTAINER_NAME"
    ;;
esac
