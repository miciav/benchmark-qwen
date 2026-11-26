#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Uso: ./run-hibana.sh start {nvfp4|w3} | status | logs | down [--force]
HIBANA_HOME indica l'installazione (default: ~/hibana-flashnext-eval).
EOF
}
fail() { echo "$*" >&2; exit 1; }

case "${1:-help}" in
  help|-h|--help) usage; exit 0 ;;
  start) [[ $# == 2 && ( $2 == nvfp4 || $2 == w3 ) ]] || { usage >&2; exit 2; } ;;
  down) [[ $# == 1 || ( $# == 2 && $2 == --force ) ]] || { usage >&2; exit 2; } ;;
  status|logs) [[ $# == 1 ]] || { usage >&2; exit 2; } ;;
  *) usage >&2; exit 2 ;;
esac

command -v tmux >/dev/null || fail "tmux non trovato."
install=${HIBANA_HOME:-"$HOME/hibana-flashnext-eval"}
session=hibana-flashnext-eval
target="=$session"
url=http://127.0.0.1:30004
running() { tmux has-session -t "$target" 2>/dev/null; }

if [[ ! -d "$install" ]]; then
  if [[ $1 == down ]] && ! running; then
    echo "Hibana è già fermo."
    exit 0
  fi
  fail "Installazione assente: $install. Esegui ./setup-hibana.sh."
fi
cd "$install"
install=$(pwd -P)
log="$install/hibana-server.log"

owned_session() {
  [[ $(tmux display-message -p -t "$target:" '#{pane_current_path}') == "$install" ]] ||
    fail "La sessione $session appartiene a un'altra installazione."
}
health() { curl -fsS --max-time 3 "$url/health"; }

stop_server() {
  if ! running; then
    echo "Hibana è già fermo."
    return
  fi
  owned_session
  if [[ ${1:-} != --force ]]; then
    curl -fsS --max-time 3 "$url/metrics" | awk '
      $1 ~ /^hibana_(queued|prefilling|running)$/ { total += $2; count++ }
      END { exit !(count == 3 && total == 0) }
    ' || fail "Hibana è occupato o le metriche non rispondono. Riprova oppure usa down --force."
  fi
  tmux send-keys -t "$target:" C-c
  for ((attempt=0; attempt<45; attempt++)); do
    if ! running; then
      echo "Hibana arrestato."
      return
    fi
    sleep 1
  done
  fail "La sessione non si è chiusa entro 45 secondi. Controlla i log."
}

case "$1" in
  status)
    running || { echo "Hibana è fermo."; exit 1; }
    owned_session
    if ! health 2>/dev/null; then
      echo "La sessione Hibana è attiva, ma l'API non è ancora pronta. Controlla ./run-hibana.sh logs." >&2
      exit 1
    fi
    echo
    if [[ -f "$log" ]]; then
      grep -E '3-bit copies:|context .*tokens' "$log" || true
    fi
    exit 0 ;;
  logs)
    [[ -f "$log" ]] || fail "Log assente: $log"
    tail -n 80 "$log"
    exit 0 ;;
esac

# Serializza i cambi, anche quando due terminali usano lo stesso server.
exec 9>"$install/.benchmark-qwen-hibana.lock"
flock -n 9 || fail "Un altro comando Hibana è in corso."
if [[ $1 == down ]]; then
  stop_server "${2:-}"
  exit 0
fi

export HIBANA_RESULTS="$install/eval-data" HIBANA_W3_DECODE=0
export HIBANA_HF_CACHE="${HIBANA_HF_CACHE:-$HOME/.cache/huggingface}"
if [[ $2 == w3 ]]; then export HIBANA_W3_DECODE=1; fi
export HF_HUB_OFFLINE=1 HIBANA_SSD=0 HIBANA_HOST_FLOOR_GIB=12 HIBANA_PROPOSER=mtp
export HIBANA_ACCEPT_DEFAULT=off HIBANA_ACCEPT_SOFT=0 HIBANA_SPEC=4
[[ -x .venv/bin/hibana ]] || fail "Hibana assente. Esegui ./setup-hibana.sh $2."

if running; then
  owned_session
  if [[ -f "$log" ]] && grep -Fxq "benchmark-qwen profile=$2" "$log" && health >/dev/null 2>&1; then
    echo "Hibana $2 è già pronto su $url."
    exit 0
  fi
fi

.venv/bin/python - <<'PY'
from hibana.launch import preflight
from hibana.launch.settings import resolve

settings = resolve("flashnext", "exact")
missing = preflight.ensure_snapshots(settings, fetch=False)
if missing:
    raise SystemExit(f"Pesi mancanti: {', '.join(missing)}. Esegui setup-hibana.sh.")
if settings.get("HIBANA_W3_DECODE") == "1" and preflight.ensure_w3(settings, fetch=False) is None:
    raise SystemExit("Pesi calibrati mancanti. Esegui setup-hibana.sh w3.")
PY

if running; then stop_server; fi
.venv/bin/python - <<'PY'
import socket

with socket.socket() as probe:
    probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    probe.bind(("127.0.0.1", 30004))
PY
printf 'benchmark-qwen profile=%s\n' "$2" > "$log"
tmux new-session -d -s "$session" -c "$install" bash -c '
  log=$1
  shift
  exec "$@" >> "$log" 2>&1
' bash "$log" env HF_HUB_OFFLINE=1 HIBANA_RESULTS="$HIBANA_RESULTS" \
  HIBANA_HF_CACHE="$HIBANA_HF_CACHE" \
  HIBANA_W3_DECODE="$HIBANA_W3_DECODE" HIBANA_SSD=0 HIBANA_HOST_FLOOR_GIB=12 \
  HIBANA_PROPOSER=mtp HIBANA_SPEC=4 HIBANA_ACCEPT_DEFAULT=off HIBANA_ACCEPT_SOFT=0 \
  "$install/.venv/bin/hibana" serve flashnext --exact --host 127.0.0.1 --port 30004 \
  --context-length 262144 --max-batch 1 --no-fetch 9>&-

echo "Avvio Hibana $2 in corso. Attendo che l'API sia pronta. Log: $log"
last_progress=
started=$SECONDS
show_progress() {
  local loaded total filled message
  read -r loaded total < <(awk '
    /^[[:space:]]*loaded [0-9]+\/[0-9]+ layers/ {
      split($2, layers, "/"); loaded = layers[1]; total = layers[2]
    }
    END { print loaded + 0, total + 0 }
  ' "$log")
  message="Preparazione del modello"
  if (( total > 0 )); then
    filled=$(( loaded * 20 / total ))
    local hashes=#################### dashes=--------------------
    message="[${hashes:0:filled}${dashes:filled}] $loaded/$total layer"
    if (( loaded == total )); then
      message="$message · inizializzazione del motore e warm-up"
    fi
  fi
  if [[ -t 1 ]]; then
    printf '\r%s · %ss\033[K' "$message" "$(( SECONDS - started ))"
  elif [[ $message != "$last_progress" ]]; then
    printf '%s\n' "$message"
  fi
  last_progress=$message
}

for ((attempt=0; attempt<100; attempt++)); do
  if health >/dev/null 2>&1; then
    if [[ -t 1 && -n $last_progress ]]; then echo; fi
    expected=off
    if [[ $2 == w3 ]]; then expected=on; fi
    grep -Eq "3-bit copies: $expected[ ;]" "$log" || fail "Il log non conferma il profilo $2."
    echo "Hibana $2 pronto su $url. Log: $log"
    exit 0
  fi
  running || break
  show_progress
  sleep 3
done
if [[ -t 1 && -n $last_progress ]]; then echo; fi
tail -n 40 "$log" >&2
fail "Hibana non è pronto. Controlla il log e lo stato della sessione."
