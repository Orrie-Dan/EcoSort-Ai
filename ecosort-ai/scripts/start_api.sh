#!/usr/bin/env bash
# Render / container entrypoint: ensure model artifacts, then serve the API.
set -euo pipefail

cd "$(dirname "$0")/.."

python scripts/fetch_production_model.py

exec uvicorn src.api.main:app --host 0.0.0.0 --port "${PORT:-8000}"
