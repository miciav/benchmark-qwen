#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
DFLASH_LAUNCHER="${DFLASH_LAUNCHER:-${SCRIPT_DIR}/run-dflash2.sh}"
PORT="${QWEN_CLAUDE_PORT:-8888}"
CONTEXT_TOKENS="${QWEN_CLAUDE_CONTEXT_TOKENS:-262144}"
MAX_OUTPUT_TOKENS="${QWEN_CLAUDE_MAX_OUTPUT_TOKENS-}"
EFFORT="${QWEN_CLAUDE_EFFORT:-medium}"
CLAUDE_LOCAL_CONFIG="${QWEN_CLAUDE_CONFIG_DIR:-${HOME}/.claude-qwen-dflash2}"
API_KEY="${QWEN_API_KEY:-local-qwen-key}"
MODEL="${QWEN_CLAUDE_MODEL:-qwen3.8-27b-dflash2}"
SERVER_ONLY=0
CLEANUP_SERVER=0
BARE=0
SERVER_STARTED=0
CLAUDE_PID=""

usage() {
  cat <<'EOF'
Uso: ./run-claude-dflash2.sh [opzioni] [-- argomenti per claude]

Avvia o riusa Qwen3.8-27B NVFP4 + DFlash2 su SGLang e configura
Claude Code per la Messages API locale con contesto nativo da 262.144 token.

Opzioni:
  --server-only   avvia e controlla il modello senza lanciare Claude Code
  --cleanup       arresta il server quando Claude Code termina
  --bare          avvia Claude Code con --bare
  -h, --help      mostra questo aiuto

Sottocomandi del launcher (start, status, logs, stop, ...) vengono inoltrati
al launcher del modello senza avviare Claude Code.

Override d'ambiente:
  QWEN_CLAUDE_PORT               porta locale SGLang (default: 8888)
  QWEN_CLAUDE_CONTEXT_TOKENS     finestra dichiarata a Claude Code (max: 262144)
  QWEN_CLAUDE_MAX_OUTPUT_TOKENS  limite output; se assente usa il default Claude Code
  QWEN_CLAUDE_EFFORT             effort Qwen: low, medium (default) o xhigh
  QWEN_CLAUDE_CONFIG_DIR         configurazione Claude isolata
  QWEN_API_KEY                   chiave locale inviata al server
EOF
}

fail_usage() {
  echo "run-claude-dflash2.sh: $*" >&2
  exit 2
}

validate_positive_integer() {
  local name="$1" value="$2"
  [[ "$value" =~ ^[1-9][0-9]*$ ]] || fail_usage "$name deve essere un intero positivo"
}

CLAUDE_ARGS=()
ARGS_PASSTHRU=0
while (($#)); do
  case "$1" in
    --server-only) SERVER_ONLY=1; shift ;;
    --cleanup) CLEANUP_SERVER=1; shift ;;
    --bare) BARE=1; shift ;;
    -h|--help) usage; exit 0 ;;
    --) shift; ARGS_PASSTHRU=1; CLAUDE_ARGS+=("$@"); break ;;
    *) CLAUDE_ARGS+=("$1"); shift ;;
  esac
done

validate_positive_integer QWEN_CLAUDE_PORT "$PORT"
if ((${#PORT} > 5)) || ((10#$PORT > 65535)); then
  fail_usage "QWEN_CLAUDE_PORT deve essere compresa tra 1 e 65535"
fi
validate_positive_integer QWEN_CLAUDE_CONTEXT_TOKENS "$CONTEXT_TOKENS"
if ((${#CONTEXT_TOKENS} > 6)) || ((10#$CONTEXT_TOKENS > 262144)); then
  fail_usage "il contesto token non può superare il limite nativo di 262144"
fi
if [[ -n "$MAX_OUTPUT_TOKENS" ]]; then
  validate_positive_integer QWEN_CLAUDE_MAX_OUTPUT_TOKENS "$MAX_OUTPUT_TOKENS"
  if ((${#MAX_OUTPUT_TOKENS} > 6)) || ((10#$MAX_OUTPUT_TOKENS >= 10#$CONTEXT_TOKENS)); then
    fail_usage "il limite token di output deve essere inferiore al contesto"
  fi
fi
case "$EFFORT" in
  low|medium|xhigh) ;;
  *) fail_usage "QWEN_CLAUDE_EFFORT deve essere low, medium o xhigh" ;;
esac
if ((SERVER_ONLY && CLEANUP_SERVER)); then
  fail_usage "--server-only e --cleanup non possono essere usati insieme"
fi
[[ -x "$DFLASH_LAUNCHER" ]] || {
  echo "run-claude-dflash2.sh: launcher non eseguibile: $DFLASH_LAUNCHER" >&2
  exit 1
}

# Sottocomandi del launcher (stop, status, logs, ...): inoltrali invece di
# passarli a claude, che li interpreterebbe come propri argomenti. Dopo "--" o
# con più argomenti (es. "claude stop <id>") vanno comunque a Claude Code.
if ((ARGS_PASSTHRU == 0)) && ((${#CLAUDE_ARGS[@]} == 1)); then
  case "${CLAUDE_ARGS[0]}" in
    start|setup|download|test|status|logs|stop)
      exec env PORT="$PORT" "$DFLASH_LAUNCHER" "${CLAUDE_ARGS[0]}"
      ;;
  esac
fi
if ((SERVER_ONLY == 0)); then
  command -v claude >/dev/null 2>&1 || {
    echo "run-claude-dflash2.sh: claude non trovato nel PATH" >&2
    exit 1
  }
  command -v python3 >/dev/null 2>&1 || {
    echo "run-claude-dflash2.sh: python3 non trovato nel PATH" >&2
    exit 1
  }
fi

cleanup() {
  local status=$?
  trap - EXIT INT TERM
  if ((CLEANUP_SERVER && SERVER_STARTED)); then
    PORT="$PORT" "$DFLASH_LAUNCHER" stop >/dev/null || {
      echo "run-claude-dflash2.sh: arresto del server non riuscito" >&2
    }
  elif ((SERVER_STARTED)); then
    echo "SGLang lasciato attivo: http://127.0.0.1:${PORT}" >&2
  fi
  exit "$status"
}

handle_signal() {
  local signal="$1" status="$2"
  trap - "$signal"
  if [[ -n "$CLAUDE_PID" ]]; then
    kill -s "$signal" "$CLAUDE_PID" 2>/dev/null || true
  fi
  exit "$status"
}

trap cleanup EXIT
trap 'handle_signal INT 130' INT
trap 'handle_signal TERM 143' TERM

PORT="$PORT" "$DFLASH_LAUNCHER" start
SERVER_STARTED=1

if ((SERVER_ONLY)); then
  exit 0
fi

# Rimuove vecchi override: Claude Code calcola autonomamente la soglia di
# auto-compaction e riserva lo spazio per l'output dentro il contesto dichiarato.
unset \
  ANTHROPIC_SMALL_FAST_MODEL \
  CLAUDE_CODE_AUTO_COMPACT_WINDOW \
  CLAUDE_AUTOCOMPACT_PCT_OVERRIDE \
  CLAUDE_CODE_MAX_OUTPUT_TOKENS \
  DISABLE_COMPACT \
  CLAUDE_CODE_USE_BEDROCK \
  CLAUDE_CODE_USE_VERTEX \
  CLAUDE_CODE_USE_FOUNDRY \
  CLAUDE_CODE_USE_MANTLE \
  CLAUDE_CODE_USE_ANTHROPIC_AWS \
  CLAUDE_CODE_USE_ANTHROPIC_GOOGLE_CLOUD \
  CLAUDE_CODE_USE_GATEWAY

export ANTHROPIC_BASE_URL="http://127.0.0.1:${PORT}"
export ANTHROPIC_API_KEY="$API_KEY"
export ANTHROPIC_AUTH_TOKEN="$API_KEY"
export ANTHROPIC_MODEL="$MODEL"
export ANTHROPIC_DEFAULT_MODEL="$MODEL"
export ANTHROPIC_DEFAULT_FABLE_MODEL="$MODEL"
export ANTHROPIC_DEFAULT_OPUS_MODEL="$MODEL"
export ANTHROPIC_DEFAULT_SONNET_MODEL="$MODEL"
export ANTHROPIC_DEFAULT_HAIKU_MODEL="$MODEL"
export CLAUDE_CODE_SUBAGENT_MODEL="$MODEL"
export CLAUDE_CODE_SUBAGENT_MODEL_FORCE=1
export CLAUDE_CODE_MAX_CONTEXT_TOKENS="$CONTEXT_TOKENS"
export CLAUDE_CODE_EFFORT_LEVEL="$EFFORT"
export CLAUDE_CONFIG_DIR="$CLAUDE_LOCAL_CONFIG"
export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
if [[ -n "$MAX_OUTPUT_TOKENS" ]]; then
  export CLAUDE_CODE_MAX_OUTPUT_TOKENS="$MAX_OUTPUT_TOKENS"
fi

echo "Claude Code -> $MODEL su $ANTHROPIC_BASE_URL (contesto: $CONTEXT_TOKENS; output: ${MAX_OUTPUT_TOKENS:-default 32000}; effort: $EFFORT)" >&2
CLAUDE_COMMAND=(claude)
if ((BARE)); then
  CLAUDE_COMMAND+=(--bare)
fi
CLAUDE_COMMAND+=("${CLAUDE_ARGS[@]}")
python3 -c '
import os
import signal
import sys

signal.signal(signal.SIGINT, signal.SIG_DFL)
signal.signal(signal.SIGTERM, signal.SIG_DFL)
os.execvp(sys.argv[1], sys.argv[1:])
' "${CLAUDE_COMMAND[@]}" <&0 &
CLAUDE_PID=$!
if wait "$CLAUDE_PID"; then
  claude_status=0
else
  claude_status=$?
fi
CLAUDE_PID=""
exit "$claude_status"
