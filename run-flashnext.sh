#!/usr/bin/env bash
# Qwen3.8-Flash-Next (NVFP4) su SGLang, singolo DGX Spark GB10.
# Configurazione presa da azampatti/GB10-3.8-Flash-Next (~43 tok/s in coding).
# I patch sm_121 e la tabella HashK li produce l'installer upstream: qui si
# avvia, si controlla e si ferma il server, con la porta legata a loopback.
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
CONTAINER_NAME="qwen38-flashnext"
CONTAINER_LABEL="qwen38-flashnext"
IMAGE="${FLASHNEXT_IMAGE:-lmsysorg/sglang:qwen38flashnext}"
MODEL_ID="${FLASHNEXT_MODEL_ID:-RadixArk/Qwen3.8-Flash-Next-NVFP4}"
SERVED_MODEL="qwen3.8-flash-next"

WORK="${FLASHNEXT_WORK:-${HOME}/qwen38-flash-spark}"
REPO="${FLASHNEXT_REPO:-${WORK}/flashnext-one-spark}"
HF_CACHE="${HF_CACHE:-${HOME}/.cache/huggingface}"
SNAP_DIR="${HF_CACHE}/hub/models--${MODEL_ID//\//--}"
PORT="${PORT:-8889}"
MODE="${MODE:-1}"
MEM_FRACTION="${MEM_FRACTION:-0.90}"
THINKING="${THINKING:-medium}"
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-2400}"
POLL_INTERVAL="${POLL_INTERVAL:-15}"
MIN_FREE_GIB="${MIN_FREE_GIB-40}"
DOWNLOAD="${FLASHNEXT_DOWNLOAD:-1}"
SETUP="${FLASHNEXT_SETUP:-1}"
INSTALLER_COMMIT="${FLASHNEXT_INSTALLER_COMMIT:-2dee9f3ba6ef00d5b46411ba5cb1fae047d77015}"
CHECKPOINT_FREE_GIB="${CHECKPOINT_FREE_GIB:-145}"
REPEATS="${REPEATS:-3}"
MAX_TOKENS="${MAX_TOKENS:-512}"
REQUEST_TIMEOUT="${REQUEST_TIMEOUT:-600}"
RESULTS_DIR="${RESULTS_DIR:-${SCRIPT_DIR}/results-flashnext}"
LOG_FILE="${LOG_FILE:-${SCRIPT_DIR}/.sglang-flashnext.log}"
BASE_URL="http://127.0.0.1:${PORT}"
RESOLVED_CONTAINER_ID=""

usage() {
  cat <<'EOF'
Uso: ./run-flashnext.sh start|download|setup|test|status|logs|stop

Override d'ambiente:
  PORT            porta loopback (default: 8889)
  MODE            1 = tabella HashK R=4, contesto 200k (default, qualità migliore)
                  2 = PLE OFF, contesto 256k
  CTX             contesto esplicito (default: 200000 in MODE 1, 256000 in MODE 2)
  MEM_FRACTION    frazione statica di memoria (default: 0.90)
  THINKING        off | low | medium (default) | xhigh
  FLASHNEXT_WORK      directory dell'installer upstream (default: ~/qwen38-flash-spark)
  FLASHNEXT_DOWNLOAD  0 per non scaricare automaticamente il checkpoint
  FLASHNEXT_SETUP     0 per non eseguire automaticamente l'installer upstream
EOF
}

fail() {
  echo "run-flashnext.sh: $*" >&2
  exit 1
}

validate_positive_integer() {
  [[ "$2" =~ ^[1-9][0-9]*$ ]] || fail "$1 deve essere un intero positivo"
}

case "$MODE" in
  1)
    CTX="${CTX:-200000}"
    PLE_ENV=(-e "SGLANG_QWEN4_PLE_HASHK=/patches/ple_hashk_R4.pt")
    ;;
  2)
    CTX="${CTX:-256000}"
    PLE_ENV=(-e "SGLANG_QWEN4_PLE_OFF=1")
    ;;
  *) fail "MODE deve essere 1 (HashK R=4) o 2 (PLE OFF)" ;;
esac

if [[ "$THINKING" == "off" ]]; then
  CHAT_TEMPLATE_KWARGS='{"enable_thinking": false}'
else
  case "$THINKING" in
    low|medium|xhigh) ;;
    *) fail "THINKING deve essere off, low, medium o xhigh" ;;
  esac
  CHAT_TEMPLATE_KWARGS="{\"enable_thinking\": true, \"reasoning_effort\": \"$THINKING\"}"
fi

SERVER_ARGS=(
  python3 -m sglang.launch_server
  --model-path "$MODEL_ID"
  --served-model-name "$SERVED_MODEL"
  --trust-remote-code
  --language-only
  --quantization modelopt_fp4
  --fp4-gemm-backend flashinfer_cutlass
  --kv-cache-dtype fp8_e4m3
  --page-size 64
  --mamba-scheduler-strategy extra_buffer
  --mamba-track-interval 64
  --chunked-prefill-size 8192
  --max-prefill-tokens 32768
  --max-running-requests 8
  --max-mamba-cache-size 24
  --mamba-ssm-dtype bfloat16
  --context-length "$CTX"
  --mem-fraction-static "$MEM_FRACTION"
  --default-chat-template-kwargs "$CHAT_TEMPLATE_KWARGS"
  --reasoning-parser qwen3
  --tool-call-parser qwen3_coder
  --strip-thinking-cache
  --speculative-algorithm NEXTN
  --speculative-num-steps 3
  --speculative-eagle-topk 1
  --speculative-num-draft-tokens 4
  --host 0.0.0.0
  --port 30000
)
DOCKER_ARGS=(
  --name "$CONTAINER_NAME"
  --label "com.michele.benchmark=${CONTAINER_LABEL}"
  --privileged
  --gpus all
  --ipc=host
  --shm-size 32g
  -p "127.0.0.1:${PORT}:30000"
  -v "${HF_CACHE}:/root/.cache/huggingface"
  -v "${REPO}:/patches"
  -v "${REPO}/patches/qwen4_exp_nvfp4.py:/sgl-workspace/sglang/python/sglang/srt/models/qwen4_exp.py:ro"
  -v "${REPO}/patches/flash_fwd.py:/usr/local/lib/python3.12/dist-packages/flash_attn/cute/flash_fwd.py:ro"
  -v "${REPO}/patches/qwen_sparse_attn_backend.py:/sgl-workspace/sglang/python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py:ro"
  -v "${REPO}/patches/sparse_attn.py:/sgl-workspace/sglang/python/sglang/srt/layers/attention/qsa/sparse_attn.py:ro"
  "${PLE_ENV[@]}"
  -e "Q4X_FP8=lm_head,linear_attn,qkv_proj,o_proj,shared_expert"
)

INSTALLER_HINT="esegui l'installer upstream una volta sola:
  ./run-flashnext.sh setup
(clona i patch sm_121, applica il cast FP8 e costruisce la tabella HashK in ~7 min)"

# L'installer e' di terzi e non e' ricostruibile qui: clona i patch sm_121,
# applica due patch Python e costruisce la tabella HashK su GPU (~500 righe).
# Lo prendiamo a un commit fissato, non da main, e lo salviamo prima di
# eseguirlo, cosi' resta ispezionabile. Nota: a sua volta clona
# deathbyorderfill/flashnext-one-spark da main, che non possiamo fissare.
setup_patches() {
  local url="https://raw.githubusercontent.com/azampatti/GB10-3.8-Flash-Next/${INSTALLER_COMMIT}/install-3.8flash.sh"
  local installer="${WORK}/install-3.8flash.sh"
  command -v git >/dev/null 2>&1 || fail "git non trovato nel PATH (serve all'installer)"
  mkdir -p -- "$WORK" || fail "non posso creare $WORK"
  echo "Scarico l'installer upstream (commit ${INSTALLER_COMMIT:0:12}) in ${installer}" >&2
  curl -fsSL --max-time 120 -o "$installer" "$url" || fail "download dell'installer non riuscito: $url"
  echo "Eseguo l'installer: clona i patch, applica il cast FP8, costruisce la tabella HashK (~7 min)" >&2
  bash "$installer" || fail "installer upstream fallito; log sopra, script in $installer"
}

checkpoint_files() {
  [[ -d "$SNAP_DIR" ]] || { echo 0; return; }
  find "$SNAP_DIR" -name '*.safetensors' | wc -l
}

# Il download gira dentro l'immagine SGLang: huggingface_hub e' gia' presente
# e l'host resta con i soli prerequisiti dichiarati (Python 3 stdlib + Docker).
download_checkpoint() {
  check_free_space "$HF_CACHE" "$CHECKPOINT_FREE_GIB"
  docker image inspect "$IMAGE" >/dev/null 2>&1 || docker pull "$IMAGE"
  echo "Scarico $MODEL_ID (~135 GB). Interrompendo, il rilancio riprende da dove era." >&2
  # Scrive come utente corrente, cosi' il checkpoint resta cancellabile con rm.
  # Richiede una cache di proprieta' dell'utente: i container che scrivono come
  # root la lasciano inaccessibile, e l'errore salterebbe fuori come un
  # PermissionError su .../token a meta' download.
  local dir
  for dir in "$HF_CACHE" "${HF_CACHE}/hub" "${HF_CACHE}/xet"; do
    [[ ! -e "$dir" || -w "$dir" ]] || fail "cache non scrivibile: $dir
riportala all'utente corrente (nessun riscaricamento, e' solo il proprietario):
  docker run --rm -v ${HF_CACHE}:/hf node:22-alpine chown -R $(id -u):$(id -g) /hf"
  done
  # Mount fuori da /root: nell'immagine e' drwx------, quindi un utente non root
  # non riesce ad attraversarlo e fallirebbe su .../token qualunque sia il
  # proprietario della cache. Il server invece gira da root e usa /root/.cache.
  docker run --rm \
    --user "$(id -u):$(id -g)" \
    -e HF_HOME=/cache \
    -v "${HF_CACHE}:/cache" \
    --entrypoint python3 "$IMAGE" -c '
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], max_workers=8)
' "$MODEL_ID" || fail "download del checkpoint non riuscito"
}

check_checkpoint() {
  local count
  count="$(checkpoint_files)"
  if ((count != 206)); then
    ((DOWNLOAD)) || fail "checkpoint incompleto: ${count}/206 safetensors in $HF_CACHE;
scaricalo con ./run-flashnext.sh download (~135 GB)"
    download_checkpoint
    count="$(checkpoint_files)"
    ((count == 206)) || fail "checkpoint ancora incompleto dopo il download: ${count}/206 safetensors"
  fi
  [[ -z "$(find "$SNAP_DIR" -name '*.incomplete' -print -quit)" ]] || {
    fail "download ancora in corso (file .incomplete presenti)"
  }
}

patches_present() {
  local patch
  for patch in qwen4_exp_nvfp4.py flash_fwd.py qwen_sparse_attn_backend.py sparse_attn.py; do
    [[ -f "${REPO}/patches/${patch}" ]] || return 1
  done
  ((MODE != 1)) || [[ -f "${REPO}/ple_hashk_R4.pt" ]]
}

check_patches() {
  if ! patches_present; then
    ((SETUP)) || fail "patch o tabella HashK mancanti in ${REPO};
${INSTALLER_HINT}"
    setup_patches
    patches_present || fail "patch ancora mancanti dopo l'installer in ${REPO}"
  fi
  local patch
  for patch in qwen4_exp_nvfp4.py flash_fwd.py qwen_sparse_attn_backend.py sparse_attn.py; do
    [[ -f "${REPO}/patches/${patch}" ]] || fail "patch mancante ${patch} in ${REPO}/patches;
${INSTALLER_HINT}"
  done
  grep -Fq "Q4X_FP8" "${REPO}/patches/qwen4_exp_nvfp4.py" || {
    fail "patch FP8 non applicata a ${REPO}/patches/qwen4_exp_nvfp4.py;
${INSTALLER_HINT}"
  }
  if ((MODE == 1)); then
    [[ -f "${REPO}/ple_hashk_R4.pt" ]] || fail "tabella HashK assente: ${REPO}/ple_hashk_R4.pt;
${INSTALLER_HINT}
(oppure usa MODE=2 per la modalità PLE OFF, senza tabella)"
  else
    grep -Fq "SGLANG_QWEN4_PLE_OFF" "${REPO}/patches/qwen4_exp_nvfp4.py" || {
      fail "patch PLE-off non applicata a ${REPO}/patches/qwen4_exp_nvfp4.py;
${INSTALLER_HINT}"
    }
  fi
}

check_free_space() {
  local required="${2:-$MIN_FREE_GIB}"
  LC_ALL=C df -Pk -- "$1" | python3 -c '
import sys
path, required_gib = sys.argv[1:]
try:
    available_kib = int(sys.stdin.read().splitlines()[-1].split()[3])
except (IndexError, ValueError):
    raise SystemExit(f"spazio libero non determinabile: {path}")
print(f"Disco: path={path} richiesti={required_gib} GiB disponibili={available_kib / 1048576:.2f} GiB", file=sys.stderr)
if available_kib < int(required_gib) * 1048576:
    raise SystemExit("spazio libero insufficiente")
' "$1" "$required" || fail "preflight disco fallito: $1"
}

check_memory() {
  # Il server tiene ~91 GB di pesi in un budget statico di ~108 GB: partire
  # corti qui blocca la macchina invece di fallire pulito.
  python3 -c '
import sys
values = {}
with open("/proc/meminfo", encoding="ascii") as meminfo:
    for line in meminfo:
        name, _, rest = line.partition(":")
        values[name] = int(rest.split()[0]) // 1048576
ram, swap = values.get("MemAvailable", 0), values.get("SwapTotal", 0)
if ram < 105 or swap < 16:
    print(f"ATTENZIONE: RAM disponibile {ram} GiB (servono ~105), swap {swap} GiB (consigliati 16).", file=sys.stderr)
    print("Chiudi sessione desktop e processi pesanti prima di continuare.", file=sys.stderr)
'
}

resolve_owned_container() {
  local identity container_id actual_label
  identity="$(docker inspect --format '{{.Id}}{{printf "\t"}}{{index .Config.Labels "com.michele.benchmark"}}' "$CONTAINER_NAME" 2>/dev/null)" || return 1
  IFS=$'\t' read -r container_id actual_label <<<"$identity"
  [[ -n "$container_id" && "$actual_label" == "$CONTAINER_LABEL" ]] || {
    fail "container $CONTAINER_NAME non appartiene a questo script (label attesa com.michele.benchmark=${CONTAINER_LABEL})"
  }
  RESOLVED_CONTAINER_ID="$container_id"
}

container_running() {
  [[ "$(docker inspect --format '{{.State.Running}}' "$RESOLVED_CONTAINER_ID" 2>/dev/null)" == "true" ]]
}

wait_for_health() {
  local deadline=$((SECONDS + STARTUP_TIMEOUT))
  until curl -fsS --connect-timeout 5 --max-time 10 "${BASE_URL}/health" >/dev/null 2>&1; do
    container_running || fail "container uscito durante l'avvio; vedi ./run-flashnext.sh logs"
    ((SECONDS < deadline)) || fail "avvio non completato entro ${STARTUP_TIMEOUT}s"
    sleep "$POLL_INTERVAL"
  done
}

verify_ready() {
  curl -fsS --max-time 30 "${BASE_URL}/v1/models" | python3 -c '
import json
import sys
served = sys.argv[1]
models = json.load(sys.stdin).get("data", [])
if not any(isinstance(model, dict) and model.get("id") == served for model in models):
    raise SystemExit(1)
' "$SERVED_MODEL" || fail "/v1/models non espone $SERVED_MODEL"
  # Avvisi, non errori: i marker di log dipendono dalla versione dell'immagine.
  local logs
  logs="$(docker logs "$RESOLVED_CONTAINER_ID" 2>&1 | tail -n 2000)"
  grep -Fq "Q4X_FP8 ACTIVE" <<<"$logs" || {
    echo "ATTENZIONE: cast FP8 non confermato nei log (decode più lento del previsto)" >&2
  }
  grep -Fq -e "speculative_algorithm='NEXTN'" -e "'speculative_algorithm': 'NEXTN'" <<<"$logs" || {
    echo "ATTENZIONE: NEXTN non confermato nei log" >&2
  }
}

start_server() {
  local tool
  for tool in docker curl python3 df; do
    command -v "$tool" >/dev/null 2>&1 || fail "$tool non trovato nel PATH"
  done
  docker info >/dev/null 2>&1 || fail "daemon Docker non disponibile"

  if resolve_owned_container; then
    container_running || fail "container $CONTAINER_NAME esiste ma è fermo; esegui stop prima di ricrearlo"
    wait_for_health
    verify_ready
    echo "Flash-Next pronto su $BASE_URL (container esistente)"
    return
  fi

  check_checkpoint
  check_patches
  check_free_space "$HF_CACHE"
  check_memory
  python3 -c '
import socket
import sys
with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
    probe.bind(("127.0.0.1", int(sys.argv[1])))
' "$PORT" || fail "la porta $PORT è già occupata"

  docker image inspect "$IMAGE" >/dev/null 2>&1 || docker pull "$IMAGE"

  RESOLVED_CONTAINER_ID="$(docker run -d "${DOCKER_ARGS[@]}" "$IMAGE" "${SERVER_ARGS[@]}")"
  echo "Avvio in corso (~10 min). Log: ./run-flashnext.sh logs" >&2
  wait_for_health
  verify_ready
  echo "Flash-Next pronto su $BASE_URL (MODE=$MODE, contesto $CTX, thinking $THINKING)"
}

require_running() {
  resolve_owned_container || fail "container $CONTAINER_NAME inesistente; esegui start"
  container_running || fail "container $CONTAINER_NAME non è in esecuzione"
}

[[ $# -eq 1 ]] || { usage; exit 2; }
validate_positive_integer PORT "$PORT"
((10#$PORT <= 65535)) || fail "PORT deve essere compresa tra 1 e 65535"
validate_positive_integer CTX "$CTX"
validate_positive_integer STARTUP_TIMEOUT "$STARTUP_TIMEOUT"
validate_positive_integer POLL_INTERVAL "$POLL_INTERVAL"
[[ "$MEM_FRACTION" =~ ^0?\.[0-9]*[1-9][0-9]*$ ]] || fail "MEM_FRACTION deve stare tra 0 e 1"
command -v docker >/dev/null 2>&1 || fail "docker non trovato nel PATH"

case "$1" in
  start) start_server ;;
  setup)
    docker info >/dev/null 2>&1 || fail "daemon Docker non disponibile"
    SETUP=1
    check_checkpoint
    check_patches
    echo "Patch e tabella HashK pronte in $REPO"
    ;;
  download)
    docker info >/dev/null 2>&1 || fail "daemon Docker non disponibile"
    DOWNLOAD=1
    check_checkpoint
    echo "Checkpoint completo: 206/206 safetensors in $SNAP_DIR"
    ;;
  test)
    require_running
    verify_ready
    python3 "${SCRIPT_DIR}/dflash_bench.py" \
      --base-url "$BASE_URL" \
      --model "$SERVED_MODEL" \
      --repeats "$REPEATS" \
      --max-tokens "$MAX_TOKENS" \
      --timeout "$REQUEST_TIMEOUT" \
      --results "$RESULTS_DIR"
    ;;
  status)
    require_running
    echo "container: running ($CONTAINER_NAME)"
    wait_for_health
    verify_ready
    echo "health: ready"
    echo "model: $SERVED_MODEL (MODE=$MODE, contesto $CTX)"
    ;;
  logs)
    resolve_owned_container || fail "container $CONTAINER_NAME inesistente"
    docker logs "$RESOLVED_CONTAINER_ID" 2>&1 | tee "$LOG_FILE"
    ;;
  stop)
    resolve_owned_container || fail "container $CONTAINER_NAME inesistente"
    docker rm -f "$RESOLVED_CONTAINER_ID" >/dev/null
    echo "Rimosso $CONTAINER_NAME"
    ;;
  -h|--help) usage ;;
  *) usage; exit 2 ;;
esac
