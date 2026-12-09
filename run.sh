#!/usr/bin/env bash
# deidflow: build the web app if needed, then serve the app + API on one port (default 8501).
#   ./run.sh --host 127.0.0.1   this machine only (recommended: the app has no login; use an SSH tunnel)
#   PORT=8600 ./run.sh          another port
#   BUILD=1 ./run.sh            rebuild the web app first
#   PY=/path/to/python ./run.sh the Python with Spark NLP for Healthcare (else config.yaml `python:`, else python3)
#   DEIDFLOW_HOME=/data/deid ./run.sh   keep config, data, models and results there (default: this folder)
set -euo pipefail
cd "$(dirname "$0")"
CFG="${DEIDFLOW_HOME:-.}/config.yaml"
if [ -z "${PY:-}" ] && [ -f "$CFG" ]; then
  PY="$(sed -n 's/^python: *["'"'"']\{0,1\}\([^ #"'"'"']*\).*/\1/p' "$CFG" | head -1)"
fi
PY="${PY:-python3}"
PORT="${PORT:-8501}"
if [ ! -f web/dist/index.html ] || [ -n "${BUILD:-}" ]; then
  BUN="${BUN:-$(command -v bun || echo "$HOME/.bun/bin/bun")}"
  (cd web && "$BUN" install && "$BUN" run build)
fi
exec "$PY" -m server --port "$PORT" "$@"
