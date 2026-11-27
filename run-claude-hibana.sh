#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Uso: run-claude-hibana.sh [--remote [utente@]host] [-- argomenti per claude]

Cerca Hibana sulla porta 30004 in locale. Se non risponde, chiede un host SSH.
--remote usa direttamente l'host indicato. Il tunnel si chiude all'uscita.
Esegui lo script dalla directory del progetto su cui deve lavorare Claude Code.
EOF
}
fail() { echo "$*" >&2; exit 1; }

remote=
case "${1:-}" in
  -h|--help) usage; exit 0 ;;
  --remote)
    [[ $# -ge 2 && -n $2 ]] || { usage >&2; exit 2; }
    remote=$2
    shift 2 ;;
esac
if [[ ${1:-} == -- ]]; then
  shift
elif (( $# )); then
  usage >&2
  exit 2
fi

for tool in curl python3 claude; do
  command -v "$tool" >/dev/null || fail "$tool non trovato nel PATH."
done

model=RadixArk/Qwen3.8-Flash-Next-NVFP4
url=http://127.0.0.1:30004
is_hibana() {
  curl -fsS --noproxy '*' --max-time 3 "$url/health" >/dev/null 2>&1 &&
    curl -fsS --noproxy '*' --max-time 3 "$url/v1/models" 2>/dev/null |
      python3 -c '
import json
import sys

try:
    models = json.load(sys.stdin)["data"]
    found = any(model["id"] == sys.argv[1] and model.get("owned_by") == "hibana" for model in models)
except (KeyError, TypeError, ValueError, AttributeError):
    found = False
sys.exit(not found)
' "$model"
}

if [[ -n $remote ]] || ! is_hibana; then
  command -v ssh >/dev/null || fail "ssh non trovato nel PATH."
  if [[ -z $remote ]]; then
    printf 'Hibana locale non disponibile. IP o host SSH ([utente@]host): ' >&2
    IFS= read -r remote || fail "Nessun host SSH fornito."
  fi
  [[ $remote =~ ^([[:alnum:]_][[:alnum:]_.-]*@)?[[:alnum:]:][[:alnum:].:-]*$ ]] ||
    fail "Destinazione SSH non valida. Usa un IP o [utente@]host."

  tunnel_dir=$(mktemp -d /tmp/qwen-hibana.XXXXXX)
  socket="$tunnel_dir/ssh"
  cleanup() {
    ssh -S "$socket" -O exit -- "$remote" >/dev/null 2>&1 || true
    rmdir "$tunnel_dir" 2>/dev/null || true
  }
  trap cleanup EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM
  ssh -fNT -M -S "$socket" -o ControlPersist=no -o ConnectTimeout=8 \
    -o ExitOnForwardFailure=yes -L 127.0.0.1:33004:127.0.0.1:30004 -- "$remote" ||
    fail "Tunnel SSH non aperto. Controlla l'host e la porta locale 33004."
  url=http://127.0.0.1:33004
  is_hibana || fail "Hibana non è pronto su $remote. Avvialo sul server con ./run-hibana.sh start w3."
fi

# Imposta il provider per questa sessione e isola le credenziali di Claude Code.
unset ANTHROPIC_API_KEY CLAUDE_CODE_USE_BEDROCK CLAUDE_CODE_USE_VERTEX \
  CLAUDE_CODE_USE_FOUNDRY CLAUDE_CODE_USE_MANTLE CLAUDE_CODE_USE_ANTHROPIC_AWS \
  CLAUDE_CODE_USE_ANTHROPIC_GOOGLE_CLOUD CLAUDE_CODE_USE_GATEWAY
export ANTHROPIC_BASE_URL="$url" ANTHROPIC_AUTH_TOKEN=local ANTHROPIC_MODEL="$model"
export ANTHROPIC_DEFAULT_OPUS_MODEL="$model" ANTHROPIC_DEFAULT_SONNET_MODEL="$model" \
  ANTHROPIC_DEFAULT_HAIKU_MODEL="$model" CLAUDE_CODE_SUBAGENT_MODEL="$model"
export CLAUDE_CODE_AUTO_MODE_SERVER=0 CLAUDE_CODE_AUTO_MODE_MODEL="$model"
export CLAUDE_CONFIG_DIR="$HOME/.claude-qwen-hibana"
export CLAUDE_CODE_MAX_CONTEXT_TOKENS=262144 CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
echo "Claude Code → $model su $url (contesto 262144 token)." >&2
claude --model "$model" "$@"
