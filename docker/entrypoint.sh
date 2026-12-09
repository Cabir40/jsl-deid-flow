#!/bin/sh
# the app home is /data (a volume): config.yaml, models/, data/, runs/, flows/, secrets/, cache/ (the server creates
# the models/ and data/ folders and copies the built-in rule sets in)
set -e
mkdir -p /data/runs /data/flows /data/secrets /data/cache
chmod 700 /data/secrets
# a licence given as a file (docker compose secret, or -v /path/licence.json:/run/secrets/jsl_license:ro): copied in once
if [ -n "${JSL_LICENSE_FILE:-}" ] && [ -f "$JSL_LICENSE_FILE" ] && [ ! -f /data/secrets/license.json ]; then
  cp "$JSL_LICENSE_FILE" /data/secrets/license.json && chmod 600 /data/secrets/license.json
fi
# JupyterLab next to the app (JUPYTER=0: off): the app home /data as its root (notebooks/ made from flows, models/,
# data/), the app's Python as its kernel; a token kept in /data/secrets/jupyter_token (made on the first start)
if [ "${JUPYTER:-1}" != "0" ] && command -v jupyter >/dev/null 2>&1; then
  mkdir -p /data/notebooks /data/cache/jupyter
  [ -s /data/secrets/jupyter_token ] || python -c "import secrets; print(secrets.token_urlsafe(24))" > /data/secrets/jupyter_token
  chmod 600 /data/secrets/jupyter_token
  JUPYTER_TOKEN="$(cat /data/secrets/jupyter_token)" DEIDFLOW_HOME=/data nohup jupyter lab --ip=0.0.0.0 --port=8888 \
    --no-browser --allow-root --ServerApp.root_dir=/data --ServerApp.allow_remote_access=True \
    > /data/cache/jupyter/jupyter.log 2>&1 &
fi
exec python -m server --host 0.0.0.0 --port "${PORT:-8501}"
