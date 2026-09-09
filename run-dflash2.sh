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

container_exists() {
  docker container inspect "$CONTAINER_NAME" >/dev/null 2>&1
}

require_owned_container() {
  local actual_label
  actual_label="$(docker inspect --format '{{ index .Config.Labels "com.michele.benchmark" }}' "$CONTAINER_NAME" 2>/dev/null || true)"
  [[ "$actual_label" == "qwen38-dflash2" ]] || {
    fail "refusing container $CONTAINER_NAME: required label $CONTAINER_LABEL"
  }
}

require_running_container() {
  container_exists || fail "container $CONTAINER_NAME does not exist; run start first"
  require_owned_container
  [[ "$(docker inspect --format '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null)" == "true" ]] || {
    fail "container $CONTAINER_NAME is not running"
  }
}

capture_logs() {
  docker logs "$CONTAINER_NAME" >"$LOG_FILE" 2>&1 || true
}

verify_ready() {
  curl -fsS "${BASE_URL}/health" >/dev/null || fail "health check failed: ${BASE_URL}/health"

  local models_json
  models_json="$(curl -fsS "${BASE_URL}/v1/models")" || fail "model listing failed: ${BASE_URL}/v1/models"
  python3 -c '
import json
import sys

payload = json.load(sys.stdin)
models = payload.get("data", [])
if not any(isinstance(model, dict) and model.get("id") == "qwen3.8-27b-dflash2" for model in models):
    raise SystemExit(1)
' <<<"$models_json" || fail "model listing does not contain $SERVED_MODEL"

  capture_logs
  grep -Fq "speculative_algorithm='DFLASH'" "$LOG_FILE" || {
    fail "missing DFLASH configuration marker in container log"
  }
  grep -Fq "Initialized DFLASH draft runner" "$LOG_FILE" || {
    fail "missing initialized DFLASH draft runner marker in container log"
  }
}

wait_for_health() {
  local deadline=$((SECONDS + STARTUP_TIMEOUT))
  until curl -fsS "${BASE_URL}/health" >/dev/null 2>&1; do
    if [[ "$(docker inspect --format '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null || true)" != "true" ]]; then
      capture_logs
      cat "$LOG_FILE" >&2
      fail "container exited during startup"
    fi
    if ((SECONDS >= deadline)); then
      capture_logs
      cat "$LOG_FILE" >&2
      fail "startup timed out after ${STARTUP_TIMEOUT}s"
    fi
    sleep "$POLL_INTERVAL"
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
  if container_exists; then
    require_owned_container
    if [[ "$(docker inspect --format '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null)" != "true" ]]; then
      fail "owned container $CONTAINER_NAME is stopped; run stop before recreating it"
    fi
    verify_ready
    echo "DFlash2 ready at $BASE_URL (existing container)"
    return
  fi

  command -v curl >/dev/null 2>&1 || fail "curl not found in PATH"
  command -v python3 >/dev/null 2>&1 || fail "python3 not found in PATH"
  port_is_available || fail "PORT $PORT is already occupied"
  mkdir -p "$HF_CACHE"
  [[ -d "$HF_CACHE" && -r "$HF_CACHE" && -w "$HF_CACHE" ]] || {
    fail "HF_CACHE must be a readable, writable directory: $HF_CACHE"
  }

  if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    docker pull "$IMAGE"
  fi

  docker run -d \
    --name "$CONTAINER_NAME" \
    --label "$CONTAINER_LABEL" \
    --gpus all \
    --ipc=host \
    -p "127.0.0.1:${PORT}:30000" \
    -v "${HF_CACHE}:/root/.cache/huggingface" \
    "$IMAGE" \
    python3 -m sglang.launch_server \
    --host 0.0.0.0 \
    --port 30000 \
    --model-path RadixArk/Qwen3.8-27B-NVFP4 \
    --revision 319f741cce68d7914884900c138a1fbb70a42f30 \
    --served-model-name "$SERVED_MODEL" \
    --trust-remote-code \
    --context-length 262144 \
    --mem-fraction-static "$MEM_FRACTION" \
    --attention-backend flashinfer \
    --chunked-prefill-size 8192 \
    --kv-cache-dtype bf16 \
    --reasoning-parser qwen3 \
    --tool-call-parser qwen3_coder \
    --speculative-algorithm DFLASH \
    --speculative-draft-model-path maurienne-ai/Qwen3.8-27B-DFlash2-NVFP4-RTNcal \
    --speculative-draft-model-revision bd7a934213c47a9e7ef69eef36bb3325f47fd1f1 \
    --speculative-draft-model-quantization modelopt_fp4 \
    --speculative-num-draft-tokens 8 \
    --max-running-requests 4 \
    --disable-prefill-cuda-graph >/dev/null

  wait_for_health
  verify_ready
  echo "DFlash2 ready at $BASE_URL"
}

run_benchmark() {
  command -v curl >/dev/null 2>&1 || fail "curl not found in PATH"
  command -v python3 >/dev/null 2>&1 || fail "python3 not found in PATH"
  require_running_container
  verify_ready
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
  require_running_container
  echo "container: running ($CONTAINER_NAME)"
  verify_ready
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
    container_exists || fail "container $CONTAINER_NAME does not exist"
    require_owned_container
    docker logs "$CONTAINER_NAME" 2>&1 | tee "$LOG_FILE"
    ;;
  stop)
    container_exists || fail "container $CONTAINER_NAME does not exist"
    require_owned_container
    docker rm -f "$CONTAINER_NAME" >/dev/null
    echo "Removed $CONTAINER_NAME"
    ;;
esac
