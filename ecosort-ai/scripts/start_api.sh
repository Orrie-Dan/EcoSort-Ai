#!/usr/bin/env bash
# Render / container entrypoint: ensure model + optional training data, then serve.
set -euo pipefail

cd "$(dirname "$0")/.."

export PYTHONIOENCODING="${PYTHONIOENCODING:-utf-8}"

echo "==========================="
echo "Loading production model..."
python scripts/fetch_production_model.py
echo "✓ Model step finished"

echo "==========================="
echo "Loading training dataset..."
python scripts/fetch_training_data.py

echo "==========================="
echo "API starting..."
exec uvicorn src.api.main:app --host 0.0.0.0 --port "${PORT:-8000}"
