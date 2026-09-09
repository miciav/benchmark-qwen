#!/usr/bin/env bash
set -Eeuo pipefail

# Avvia Qwen3.8-27B FP8 + MTP e collega Claude Code alla Messages API di vLLM.
# Override utili: QWEN_PORT, QWEN_MEMORY_UTILIZATION, QWEN_MAX_MODEL_LEN,
# QWEN_AUTO_COMPACT_WINDOW, QWEN_CONTAINER_NAME, QWEN_IMAGE, QWEN_MODEL.

PORT="${QWEN_PORT:-8000}"
MEMORY_UTILIZATION="${QWEN_MEMORY_UTILIZATION:-0.75}"
MAX_MODEL_LEN="${QWEN_MAX_MODEL_LEN:-131072}"
AUTO_COMPACT_WINDOW="${QWEN_AUTO_COMPACT_WINDOW:-}"
MAX_OUTPUT_TOKENS="${QWEN_MAX_OUTPUT_TOKENS:-8192}"
CLAUDE_LOCAL_CONFIG="${QWEN_CLAUDE_CONFIG_DIR:-${HOME}/.claude-qwen-local}"
IMAGE="${QWEN_IMAGE:-vllm/vllm-openai:qwen38}"
MODEL="${QWEN_MODEL:-Qwen/Qwen3.8-27B-FP8}"
CONTAINER="${QWEN_CONTAINER_NAME:-qwen-claude-${USER:-user}}"
API_KEY="${QWEN_API_KEY:-local-qwen-key}"
KEEP_SERVER=1
BARE=0
REUSE_SERVER=0
RESTART_SERVER=0
SERVER_ONLY=0

usage() {
  cat <<'EOF'
Uso: run-claude-qwen.sh [opzioni] [-- argomenti per claude]

Opzioni:
  --keep-server       alias mantenuto per compatibilità (è il default)
  --cleanup            rimuove il container quando Claude Code termina
  --restart-server     ricrea vLLM con i parametri richiesti
  --server-only        avvia/controlla vLLM senza lanciare Claude Code
  --bare              non usa login OAuth/keychain di Claude Code
  --port PORT         porta locale (default: 8000)
  --model MODEL       nome modello servito (default: Qwen/Qwen3.8-27B-FP8)
  --memory FRACTION   gpu-memory-utilization (default: 0.75)
  --max-model-len N   contesto massimo (default: 131072)
  --auto-compact N    finestra Claude Code (default calcolato: 106496)
  --max-output-tokens N  limite output Claude Code (default: 8192)
  -h, --help          mostra questo aiuto

Esempi:
  ./run-claude-qwen.sh
  ./run-claude-qwen.sh -- --continue
  ./run-claude-qwen.sh --keep-server
EOF
}

CLAUDE_ARGS=()
while (($#)); do
  case "$1" in
    --keep-server) KEEP_SERVER=1; shift ;;
    --cleanup) KEEP_SERVER=0; shift ;;
    --restart-server) RESTART_SERVER=1; shift ;;
    --server-only) SERVER_ONLY=1; shift ;;
    --bare) BARE=1; shift ;;
    --port) [[ $# -ge 2 ]] || { echo "--port richiede un valore" >&2; exit 2; }; PORT="$2"; shift 2 ;;
    --model) [[ $# -ge 2 ]] || { echo "--model richiede un valore" >&2; exit 2; }; MODEL="$2"; shift 2 ;;
    --memory) [[ $# -ge 2 ]] || { echo "--memory richiede un valore" >&2; exit 2; }; MEMORY_UTILIZATION="$2"; shift 2 ;;
    --max-model-len) [[ $# -ge 2 ]] || { echo "--max-model-len richiede un valore" >&2; exit 2; }; MAX_MODEL_LEN="$2"; shift 2 ;;
    --auto-compact) [[ $# -ge 2 ]] || { echo "--auto-compact richiede un valore" >&2; exit 2; }; AUTO_COMPACT_WINDOW="$2"; shift 2 ;;
    --max-output-tokens) [[ $# -ge 2 ]] || { echo "--max-output-tokens richiede un valore" >&2; exit 2; }; MAX_OUTPUT_TOKENS="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    --) shift; CLAUDE_ARGS+=("$@"); break ;;
    *) CLAUDE_ARGS+=("$1"); shift ;;
  esac
done

command -v docker >/dev/null || { echo "docker non trovato" >&2; exit 1; }
if ((SERVER_ONLY == 0)); then
  command -v claude >/dev/null || { echo "claude non trovato nel PATH" >&2; exit 1; }
fi
command -v curl >/dev/null || { echo "curl non trovato" >&2; exit 1; }
command -v python3 >/dev/null || { echo "python3 non trovato" >&2; exit 1; }
[[ "$PORT" =~ ^[0-9]+$ && "$PORT" -ge 1 && "$PORT" -le 65535 ]] || { echo "porta non valida" >&2; exit 2; }
[[ "$MEMORY_UTILIZATION" =~ ^0\.[0-9]+$|^1(\.0+)?$ ]] || { echo "memory fraction non valida" >&2; exit 2; }
[[ "$MAX_MODEL_LEN" =~ ^[0-9]+$ && "$MAX_MODEL_LEN" -gt 0 ]] || { echo "max-model-len non valido" >&2; exit 2; }
[[ "$MAX_OUTPUT_TOKENS" =~ ^[0-9]+$ && "$MAX_OUTPUT_TOKENS" -gt 0 ]] || { echo "max output token non valido" >&2; exit 2; }
if [[ -z "$AUTO_COMPACT_WINDOW" ]]; then
  AUTO_COMPACT_WINDOW=$((MAX_MODEL_LEN - MAX_OUTPUT_TOKENS - 16384))
fi
[[ "$AUTO_COMPACT_WINDOW" =~ ^[0-9]+$ && "$AUTO_COMPACT_WINDOW" -gt 0 ]] || { echo "finestra auto-compact non valida" >&2; exit 2; }
(( AUTO_COMPACT_WINDOW + MAX_OUTPUT_TOKENS <= MAX_MODEL_LEN - 16384 )) || {
  echo "auto-compact + output superano il contesto vLLM; riduci QWEN_AUTO_COMPACT_WINDOW o QWEN_MAX_OUTPUT_TOKENS" >&2
  exit 2
}

if ((RESTART_SERVER)) && docker ps -a --format '{{.Names}}' | grep -Fxq "$CONTAINER"; then
  echo "Ricreo il container $CONTAINER con la configurazione richiesta." >&2
  docker rm -f "$CONTAINER" >/dev/null
fi

if docker ps -a --format '{{.Names}}' | grep -Fxq "$CONTAINER"; then
  if [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER" 2>/dev/null)" == true ]]; then
    REUSE_SERVER=1
    echo "Riutilizzo il server vLLM già attivo: $CONTAINER" >&2
  else
    docker rm "$CONTAINER" >/dev/null
  fi
fi

cleanup() {
  local status=$?
  if ((KEEP_SERVER)); then
    echo "vLLM lasciato attivo: http://127.0.0.1:${PORT} (container ${CONTAINER})" >&2
  else
    docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
  fi
  exit "$status"
}
trap cleanup EXIT INT TERM

if ((REUSE_SERVER == 0)); then
  echo "Avvio $MODEL su http://127.0.0.1:${PORT} ..." >&2
  docker run -d --name "$CONTAINER" --gpus all --privileged --ipc=host \
  -p "127.0.0.1:${PORT}:8000" \
  -e VLLM_SERVER_DEV_MODE=1 \
  -v "${HOME}/.cache/huggingface:/root/.cache/huggingface" \
  "$IMAGE" "$MODEL" \
  --tensor-parallel-size 1 \
  --gpu-memory-utilization "$MEMORY_UTILIZATION" \
  --max-model-len "$MAX_MODEL_LEN" \
  --max-num-seqs 4 \
  --max-num-batched-tokens 8192 \
  --api-key "$API_KEY" \
  --kv-cache-dtype fp8 \
  --enable-prefix-caching \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --performance-mode interactivity \
  --optimization-level 2 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 \
    --mm-encoder-tp-mode data >/dev/null
else
  echo "Controllo il server esistente su http://127.0.0.1:${PORT} ..." >&2
fi

deadline=$((SECONDS + ${QWEN_STARTUP_TIMEOUT:-1800}))
until curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; do
  if ! docker inspect -f '{{.State.Running}}' "$CONTAINER" 2>/dev/null | grep -qx true; then
    echo "vLLM è terminato durante l'avvio:" >&2
    docker logs "$CONTAINER" >&2 || true
    exit 1
  fi
  (( SECONDS < deadline )) || { echo "Timeout avvio vLLM; log:" >&2; docker logs "$CONTAINER" >&2 || true; exit 1; }
  sleep 5
done

server_info=$(curl -fsS -H "Authorization: Bearer ${API_KEY}" "http://127.0.0.1:${PORT}/v1/models")
server_model_len=$(python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["max_model_len"])' <<<"$server_info")
server_model=$(python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])' <<<"$server_info")
if [[ "$server_model_len" != "$MAX_MODEL_LEN" || "$server_model" != "$MODEL" ]]; then
  echo "Il container attivo serve ${server_model} con contesto ${server_model_len}, ma sono richiesti ${MODEL} e ${MAX_MODEL_LEN}." >&2
  echo "Rilancia con --restart-server." >&2
  exit 1
fi

if ((SERVER_ONLY)); then
  echo "vLLM pronto: modello $MODEL, contesto $MAX_MODEL_LEN, http://127.0.0.1:${PORT}" >&2
  exit 0
fi

echo "vLLM pronto. Avvio Claude Code (modello $MODEL)." >&2
export ANTHROPIC_BASE_URL="http://127.0.0.1:${PORT}"
export ANTHROPIC_API_KEY="$API_KEY"
export ANTHROPIC_AUTH_TOKEN="$API_KEY"
export ANTHROPIC_MODEL="$MODEL"
export ANTHROPIC_SMALL_FAST_MODEL="$MODEL"
export CLAUDE_CODE_AUTO_COMPACT_WINDOW="$AUTO_COMPACT_WINDOW"
export CLAUDE_CODE_MAX_OUTPUT_TOKENS="$MAX_OUTPUT_TOKENS"
export CLAUDE_CODE_MAX_CONTEXT_TOKENS="$MAX_MODEL_LEN"
export CLAUDE_CONFIG_DIR="$CLAUDE_LOCAL_CONFIG"
export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1

if ((BARE)); then
  claude --bare "${CLAUDE_ARGS[@]}"
else
  claude "${CLAUDE_ARGS[@]}"
fi
