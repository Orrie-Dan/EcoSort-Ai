# EcoSort AI – API service image (Phase 1 starter)
# Production hardening (multi-stage builds, non-root user, healthchecks)
# will be refined in later deployment phases.

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    APP_HOME=/app

WORKDIR ${APP_HOME}

# System deps commonly needed by OpenCV / image libraries
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Slim API deps (excludes Jupyter / Locust) for faster, smaller images.
COPY requirements-api.txt .
RUN pip install --upgrade pip && pip install -r requirements-api.txt

COPY . .

# Ensure expected runtime directories exist
RUN mkdir -p data/uploads data/raw data/processed/splits models/trained models/metadata logs reports/metrics reports/figures

RUN chmod +x scripts/start_api.sh

EXPOSE 8000

# Fetches model from MODEL_* URLs when artifacts are absent, then serves the API.
CMD ["bash", "scripts/start_api.sh"]
