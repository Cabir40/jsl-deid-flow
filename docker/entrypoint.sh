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
exec python -m server --host 0.0.0.0 --port "${PORT:-8501}"
