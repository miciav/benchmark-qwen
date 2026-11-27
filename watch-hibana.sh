#!/usr/bin/env bash
set -euo pipefail

usage() { echo 'Uso: ./watch-hibana.sh [--remote [utente@]host]'; }

monitor() {
  cat <<'PY'
import sys
import time
from urllib.request import ProxyHandler, build_opener

url = "http://127.0.0.1:30004/metrics"
opener = build_opener(ProxyHandler({}))
inline = sys.argv[1] == "inline"


def sample():
    with opener.open(url, timeout=3) as response:
        for line in response:
            fields = line.split()
            if len(fields) == 2 and fields[0] == b"hibana_decode_tokens":
                return int(fields[1]), time.monotonic()
    raise ValueError("contatore hibana_decode_tokens assente")


try:
    previous, start = sample()
    while True:
        time.sleep(1)
        tokens, now = sample()
        if tokens >= previous:
            rate = (tokens - previous) / (now - start)
            print(f"{rate:6.1f} token/s", end="\r" if inline else "\n", flush=True)
        previous, start = tokens, now
except KeyboardInterrupt:
    pass
except (OSError, ValueError) as error:
    sys.exit(f"Metriche Hibana non disponibili: {error}")
finally:
    if inline:
        print()
PY
}

display=lines
if [[ -t 1 ]]; then display=inline; fi

case "$#:${1:-}" in
  0:) exec python3 -u - "$display" < <(monitor) ;;
  1:-h|1:--help) usage ;;
  2:--remote)
    if [[ -n $2 ]]; then
      exec ssh -T -o ConnectTimeout=8 -- "$2" python3 -u - "$display" < <(monitor)
    fi
    usage >&2
    exit 2 ;;
  *) usage >&2; exit 2 ;;
esac
