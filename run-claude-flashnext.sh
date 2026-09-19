#!/usr/bin/env bash
# Claude Code su Qwen3.8-Flash-Next locale.
# Riusa run-claude-dflash2.sh (isolamento config, env hygiene, segnali) e gli
# fa pilotare run-flashnext.sh invece del server DFlash2.
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"

export DFLASH_LAUNCHER="${SCRIPT_DIR}/run-flashnext.sh"
export QWEN_CLAUDE_MODEL="qwen3.8-flash-next"
export QWEN_CLAUDE_PORT="${QWEN_CLAUDE_PORT:-8889}"
export QWEN_CLAUDE_CONFIG_DIR="${QWEN_CLAUDE_CONFIG_DIR:-${HOME}/.claude-qwen-flashnext}"
export QWEN_CLAUDE_EFFORT="${QWEN_CLAUDE_EFFORT:-medium}"
# L'effort su Flash-Next si imposta lato server, nel chat template.
export THINKING="${THINKING:-$QWEN_CLAUDE_EFFORT}"
export MODE="${MODE:-1}"
# MODE 1 = tabella HashK, 200k; MODE 2 = PLE OFF, 256k.
if [[ -z "${QWEN_CLAUDE_CONTEXT_TOKENS:-}" ]]; then
  if [[ "$MODE" == "2" ]]; then
    export QWEN_CLAUDE_CONTEXT_TOKENS="${CTX:-256000}"
  else
    export QWEN_CLAUDE_CONTEXT_TOKENS="${CTX:-200000}"
  fi
fi

exec "${SCRIPT_DIR}/run-claude-dflash2.sh" "$@"
