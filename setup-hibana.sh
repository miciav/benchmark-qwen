#!/usr/bin/env bash
set -euo pipefail

usage() { echo 'Uso: ./setup-hibana.sh [both|nvfp4|w3]'; }
fail() { echo "$*" >&2; exit 1; }
profile=${1:-both}
[[ $# -le 1 ]] || { usage >&2; exit 2; }
case "$profile" in
  -h|--help) usage; exit 0 ;;
  both|nvfp4|w3) ;;
  *) usage >&2; exit 2 ;;
esac

[[ $(uname -s) == Linux && $(uname -m) == aarch64 ]] || fail "Serve Linux aarch64 su NVIDIA GB10."
for tool in git curl tmux flock gcc g++ nvidia-smi; do
  command -v "$tool" >/dev/null || fail "$tool non trovato. Installa i prerequisiti indicati nel README."
done
gpu=$(nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv,noheader,nounits)
[[ $gpu =~ ^NVIDIA\ GB10,\ 12\.1,\ ([0-9]+)\. && $gpu != *$'\n'* ]] ||
  fail "Serve un singolo NVIDIA GB10 (SM 12.1)."
(( BASH_REMATCH[1] >= 580 )) || fail "Serve un driver NVIDIA 580 o successivo."
[[ -x /usr/local/cuda/bin/nvcc ]] || fail "Installa CUDA Toolkit 13 in /usr/local/cuda."

repo=https://github.com/sharar-project/hibana.git
revision=d474b74d5a892b2cd1cc8fc50cb17946e2a539bb
install=${HIBANA_HOME:-"$HOME/hibana-flashnext-eval"}
mkdir -p "$install"
cd "$install"
install=$(pwd -P)
exec 9>"$install/.benchmark-qwen-hibana.lock"
flock -n 9 || fail "Un altro comando Hibana è in corso."
if [[ ! -d .git ]]; then
  # La directory contiene soltanto il lock creato sopra su una nuova installazione.
  [[ -z $(find . -mindepth 1 -maxdepth 1 ! -name .benchmark-qwen-hibana.lock -print -quit) ]] ||
    fail "Directory non vuota: $install"
  git init -q
  git remote add origin "$repo"
fi
[[ $(git remote get-url origin) == "$repo" ]] || fail "Repository Hibana inatteso in $install."
if [[ $(git rev-parse HEAD 2>/dev/null || true) != "$revision" ]]; then
  [[ -z $(git status --porcelain --untracked-files=no) ]] || fail "Modifiche locali in $install."
  git fetch --depth=1 origin "$revision"
  git checkout --detach "$revision"
fi

export PATH="$install/tools-bin:$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
  curl -fsSL https://astral.sh/uv/0.12.9/install.sh |
    UV_UNMANAGED_INSTALL="$install/tools-bin" sh
fi
uv sync --frozen

export HF_HUB_OFFLINE=0 HIBANA_RESULTS="$install/eval-data" HIBANA_PROPOSER=mtp
.venv/bin/python - "$profile" <<'PY'
from pathlib import Path
import shutil
import sys
from huggingface_hub import HfApi
from hibana.launch import preflight
from hibana.launch.settings import resolve
from hibana.target import TARGETS
from hibana.weights.w3_checkpoint import fetch, fetched_name

settings = resolve("flashnext", "exact")
missing = preflight.ensure_snapshots(settings)
if missing:
    raise SystemExit(f"Pesi ancora mancanti: {', '.join(missing)}")
if sys.argv[1] in ("both", "w3"):
    target = TARGETS["flashnext"]
    root = settings.w3_root
    root.mkdir(parents=True, exist_ok=True)
    dest = root / fetched_name(target, target.w3_revision)
    if not (dest / "manifest.json").is_file():
        partial = dest.with_name(dest.name + ".partial")
        files = HfApi().model_info(target.w3_repo, revision=target.w3_revision, files_metadata=True).siblings
        remaining = sum(item.size or 0 for item in files if
                        (item.rfilename == "manifest.json" or item.rfilename.endswith(".safetensors"))
                        and not (partial / item.rfilename).is_file())
        if shutil.disk_usage(root).free < remaining + preflight.HEADROOM:
            raise SystemExit(f"Spazio insufficiente in {root}: servono almeno "
                             f"{(remaining + preflight.HEADROOM) / 2**30:.1f} GiB liberi.")
    fetch(target, root)
PY

echo "Hibana pronto in $install. Avvia il profilo con ./run-hibana.sh start nvfp4 oppure w3."
