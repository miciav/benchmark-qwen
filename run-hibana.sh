#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Uso: ./run-hibana.sh start {nvfp4|w3} [--peer IP_ROCE] | status | logs | down [--force]
HIBANA_HOME indica l'installazione (default: ~/hibana-flashnext-eval).
EOF
}
fail() { echo "$*" >&2; exit 1; }

case "${1:-help}" in
  help|-h|--help) usage; exit 0 ;;
  start)
    [[ ( ${2:-} == nvfp4 || ${2:-} == w3 ) &&
       ( $# == 2 || ( $# == 4 && $3 == --peer ) ) ]] || { usage >&2; exit 2; } ;;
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
      grep -E '^benchmark-qwen profile=|3-bit copies:|context .*tokens' "$log" || true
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
marker="benchmark-qwen profile=$2"
peer=${4:-}
tp_args=()
attempts=100
if [[ $# == 4 ]]; then
  [[ $peer =~ ^([0-9]{1,3}\.){3}[0-9]{1,3}$ ]] || fail "Indica l'IPv4 RoCE della seconda Spark."
  marker="$marker tp=2 peer=$peer"
  tp_args=(--tp 2)
  attempts=1200
fi

if running; then
  owned_session
  if [[ -f "$log" ]] && grep -Fxq "$marker" "$log" && health >/dev/null 2>&1; then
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

if [[ -n "$peer" ]]; then
  iface=$(ip -o route get "$peer" | awk '{for (i=1; i<NF; i++) if ($i=="dev") {print $(i+1); exit}}')
  [[ -n "$iface" ]] && rdma link show | awk -v iface="$iface" '
    $(NF-1)=="netdev" && $NF==iface && /state ACTIVE/ { active=1 }
    END { exit !active }
  ' || fail "L'indirizzo $peer non è raggiungibile tramite un'interfaccia RoCE attiva."
  [[ $install =~ ^/[a-zA-Z0-9_./-]+$ ]] || fail "Il percorso Hibana TP2 contiene caratteri non supportati."
  # Hibana sincronizza questo checkout sul peer con rsync --delete.
  if ! ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$peer" "bash -s -- $install" <<'REMOTE'
set -euo pipefail
mkdir -p -- "$1"
cd -- "$1"
[[ $(pwd -P) == "$1" ]]
if [[ ! -f .benchmark-qwen-tp2 ]]; then
  [[ -z $(find . -mindepth 1 -maxdepth 1 -print -quit) ]]
fi
REMOTE
  then
    fail "Checkout TP2 non disponibile su $peer. Controlla SSH e la directory $install."
  fi
  touch .benchmark-qwen-tp2
fi

if running; then stop_server; fi
.venv/bin/python - <<'PY'
import socket

with socket.socket() as probe:
    probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    probe.bind(("127.0.0.1", 30004))
PY
printf '%s\n' "$marker" > "$log"
tmux new-session -d -s "$session" -c "$install" bash -c '
  log=$1
  shift
  exec "$@" >> "$log" 2>&1
' bash "$log" env HF_HUB_OFFLINE=1 HIBANA_RESULTS="$HIBANA_RESULTS" \
  PATH="$install/tools-bin:$HOME/.local/bin:$PATH" HIBANA_TP_PEER="$peer" \
  HIBANA_HF_CACHE="$HIBANA_HF_CACHE" \
  HIBANA_W3_DECODE="$HIBANA_W3_DECODE" HIBANA_SSD=0 HIBANA_HOST_FLOOR_GIB=12 \
  HIBANA_PROPOSER=mtp HIBANA_SPEC=4 HIBANA_ACCEPT_DEFAULT=off HIBANA_ACCEPT_SOFT=0 \
  "$install/.venv/bin/hibana" serve flashnext --exact --host 127.0.0.1 --port 30004 \
  --context-length 262144 --max-batch 1 --no-fetch ${tp_args[@]+"${tp_args[@]}"} 9>&-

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
  if [[ -n $peer && $total == 0 ]]; then
    message=$(awk '/syncing the Python environment|^copying / { step=$0 } END { print step }' "$log")
    message=${message:-"Preparazione delle due Spark"}
  fi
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

for ((attempt=0; attempt<attempts; attempt++)); do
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
