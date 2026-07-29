# EcoSort AI

End-to-end **waste image classification** system that predicts categories such as Recyclable, Organic, Hazardous, and Non-Recyclable.

This repository is structured for a full MLOps lifecycle: experimentation notebooks, a modular Python package, a FastAPI inference service, a React frontend (planned), retraining pipelines, Docker packaging, cloud deployment, monitoring, and Locust load testing.

> **Current status:** API, React UI, retraining, Docker Compose scaling, and Locust load tests are in place.  
> See `reports/metrics/LOCUST_RESULTS.md` for flood-request latency vs container count.

---

## Project description

EcoSort AI aims to help users and operators sort waste correctly from a photograph. The long-term system will:

1. Accept an uploaded waste image
2. Run a TensorFlow / Keras image classifier
3. Return the predicted category with confidence scores
4. Support periodic retraining on new labeled samples
5. Expose operational metrics and load-test readiness

---

## Planned architecture

```text
                 ┌─────────────────┐
                 │  React Frontend │
                 └────────┬────────┘
                          │ HTTP
                 ┌────────▼────────┐
                 │  FastAPI (API)  │
                 └────────┬────────┘
                          │
         ┌────────────────┼────────────────┐
         │                │                │
┌────────▼───────┐ ┌──────▼──────┐ ┌───────▼────────┐
│ Prediction     │ │ Monitoring  │ │ Retraining     │
│ (TensorFlow)   │ │ (metrics /  │ │ pipeline       │
│                │ │  logs)      │ │                │
└────────┬───────┘ └─────────────┘ └───────┬────────┘
         │                                 │
┌────────▼────────┐               ┌────────▼────────┐
│ models/trained  │◄──────────────│ data/ (raw &    │
│                 │               │ processed)      │
└─────────────────┘               └─────────────────┘
```

| Layer | Technology (planned) |
| --- | --- |
| Model | TensorFlow / Keras (CNN + transfer learning) |
| API | FastAPI + Uvicorn |
| Frontend | React |
| Packaging | Docker / Docker Compose |
| Load testing | Locust |
| Experimentation | Jupyter notebooks |

---

## Folder structure

```text
ecosort-ai/
├── README.md
├── .gitignore
├── .env.example
├── requirements.txt
├── pyproject.toml
├── docker-compose.yml
├── Dockerfile
├── notebooks/                 # Experimentation notebooks
├── data/
│   ├── raw/                   # Original datasets
│   ├── processed/             # Cleaned / ready-to-train data
│   ├── uploads/               # Runtime API uploads
│   └── sample_predictions/    # Example prediction artifacts
├── models/
│   ├── checkpoints/           # Training checkpoints
│   ├── trained/               # Final model artifacts
│   └── metadata/              # Model cards / version metadata
├── logs/                      # Application & training logs
├── reports/
│   ├── figures/               # Plots and visuals
│   └── metrics/               # Evaluation metric dumps
├── tests/                     # Automated tests
├── src/
│   ├── config/                # Settings & canonical paths
│   ├── preprocessing/         # Dataset / augmentation (later)
│   ├── training/              # Model training (later)
│   ├── prediction/            # Inference (later)
│   ├── retraining/            # Retrain pipelines (later)
│   ├── api/                   # FastAPI app shell
│   ├── monitoring/            # Logging & metrics helpers
│   └── utils/                 # Shared helpers
├── frontend/                  # React app (later)
└── locust/                    # Load-test scenarios
```

---

## Installation

### Prerequisites

- Python **3.11+**
- `pip` and `venv`
- (Optional) Docker & Docker Compose
- (Optional) Git

### Clone / open the project

```bash
cd ecosort-ai
```

### Create a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

The editable install (`pip install -e .`) makes the `src` package importable from notebooks and tests.

---

## Environment setup

1. Copy the example environment file:

```bash
cp .env.example .env
```

On Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

2. Edit `.env` if you need non-default ports, class labels, or path overrides.

3. Canonical paths live in `src/config/paths.py` and are driven by `src/config/settings.py` — avoid hardcoding directories elsewhere.

---

## How to run notebooks

1. Activate the virtual environment and install dependencies (see above).
2. Register a Jupyter kernel (recommended once per environment):

```bash
python -m ipykernel install --user --name=ecosort-ai --display-name="EcoSort AI"
```

3. Launch Jupyter:

```bash
jupyter notebook notebooks/
```

Or:

```bash
jupyter lab notebooks/
```

4. Open notebooks in order:

| Notebook | Purpose |
| --- | --- |
| `01_data_exploration.ipynb` | Dataset inventory & EDA |
| `02_preprocessing.ipynb` | Preprocessing & augmentation |
| `03_model_training.ipynb` | Model training experiments |
| `04_model_evaluation.ipynb` | Metrics & report generation |

---

## Quick verification

```bash
# API
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
# then: http://127.0.0.1:8000/health  and  POST /predict with an image

# Docker (Nginx load-balances N API replicas)
docker compose up --build -d --scale api=1

# Locust flood test (helper avoids the local locust/ folder name clash)
powershell -File locust/run_locust.ps1 -Users 10 -RunTime 45s -CsvName locust_run
```

### Flood request results (Locust)

| Docker API containers | /predict median latency | Failures | Req/s |
| ---: | ---: | ---: | ---: |
| 1 | 2300 ms | 0 | 2.70 |
| 2 | 3300 ms | 0 | 1.62 |
| 3 | 6100 ms | 0 | 1.25 |

Full tables, CSV/HTML reports, and interpretation: [`reports/metrics/LOCUST_RESULTS.md`](reports/metrics/LOCUST_RESULTS.md).

---

## Cloud deploy (Render + Vercel)

### Backend (Render)

| Setting | Value |
| --- | --- |
| Root Directory | `ecosort-ai` |
| Runtime | Python **3.11** (`PYTHON_VERSION=3.11.11`) |
| Build | `pip install -r requirements-api.txt` |
| Start | `bash scripts/start_api.sh` |

`scripts/start_api.sh` provisions artifacts then launches Uvicorn:

1. `python scripts/fetch_production_model.py` — production weights
2. `python scripts/fetch_training_data.py` — training corpus (optional for inference)
3. `uvicorn …`

#### Production model

Weights (`models/v1.3.keras` + metadata) may be committed for demo deploys. If you keep weights out of git:

```bash
python scripts/package_production_model.py
# upload artifacts/ecosort_production_bundle.zip, then set on Render:
# MODEL_BUNDLE_URL=<public-zip-url>
```

#### Training dataset (required for `POST /retrain`)

Split CSVs and raw images are gitignored. On a fresh Render disk the retraining endpoint returns **503** until a dataset bundle is provisioned.

**1. Create the bundle locally** (after Phase 2/3 splits exist):

```bash
python scripts/package_training_data.py
# → artifacts/ecosort_training_dataset.zip
# Layout inside the zip:
#   data/raw/...
#   data/processed/splits/{train,val,test}.csv
#   data/processed/splits/split_metadata.json
```

Windows absolute paths in the CSVs are rewritten to portable `data/raw/...` paths automatically.

**2. Upload the zip** to a public HTTPS location (GitHub Release, Drive direct link, S3/R2, etc.).

**3. Configure Render env vars:**

| Variable | Purpose |
| --- | --- |
| `DATASET_BUNDLE_URL` | Zip URL for training data (`TRAINING_DATA_URL` is an alias) |
| `MODEL_BUNDLE_URL` | Optional zip URL for production weights |
| `DATA_DIR` | Optional absolute data root (use with a Persistent Disk) |
| `MODELS_DIR` | Optional absolute models root (persist promoted versions) |
| `UPLOADS_DIR` | Optional labeled-upload root |

Also set `CORS_ORIGINS` to include your Vercel URL.

**4. Mount a Persistent Disk (recommended)**

Ephemeral disks lose uploads and newly promoted models on every deploy.

| Setting | Example |
| --- | --- |
| Mount path | `/var/data` |
| `DATA_DIR` | `/var/data` |
| `MODELS_DIR` | `/var/data/models` |
| `UPLOADS_DIR` | `/var/data/uploads` |

On boot, if splits are missing and `DATASET_BUNDLE_URL` is set, the start script downloads and validates the corpus. If the URL is **unset**, the API still boots for **inference**; only retraining stays unavailable.

**5. Enable retraining**

1. Confirm startup logs show split validation (`✓ Train split found`, images verified).
2. Upload labeled images via `POST /upload-training-data` (optional).
3. Call `POST /retrain` (start with `"dry_run": true`, then a small `"epochs"` value).

> Note: `/retrain` is synchronous. Long jobs may hit Render’s HTTP request timeout on small plans; use short epoch counts for demos or run retrain from a worker/shell when needed.

### Frontend (Vercel)

| Setting | Value |
| --- | --- |
| Root Directory | `ecosort-ai/frontend` |
| Framework | Vite |
| Env | `VITE_API_URL=https://<your-render-service>.onrender.com` |

---

## Roadmap remaining

| Item | Status |
| --- | --- |
| Cloud deploy + live URL | Pending |
| Demo video (YouTube) | Pending |
| README polish for submission | In progress |

---

## License

MIT (see `pyproject.toml`). Update as needed for your course / organization requirements.
