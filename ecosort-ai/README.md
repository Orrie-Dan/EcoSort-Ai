# EcoSort AI

End-to-end **waste image classification** system that predicts categories such as Recyclable, Organic, Hazardous, and Non-Recyclable.

This repository is structured for a full MLOps lifecycle: experimentation notebooks, a modular Python package, a FastAPI inference service, a React frontend (planned), retraining pipelines, Docker packaging, cloud deployment, monitoring, and Locust load testing.

> **Current status:** Phase 1 — project initialization & environment setup.  
> Model training, API prediction endpoints, and the frontend are intentionally **not** implemented yet.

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

## Quick verification (Phase 1)

```bash
# Config / path smoke tests
pytest

# Minimal API health shell (no prediction routes yet)
uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000
```

Then visit `http://127.0.0.1:8000/health`.

### Docker (optional starter)

```bash
cp .env.example .env
docker compose up --build
```

---

## Future roadmap

| Phase | Focus |
| --- | --- |
| **Phase 1** | Project structure & environment *(current)* |
| **Phase 2** | Data understanding & exploration |
| **Phase 3** | Preprocessing & augmentation pipelines |
| **Phase 4** | Model design & training |
| **Phase 5** | Evaluation & reporting |
| **Phase 6** | FastAPI prediction service |
| **Phase 7** | React frontend |
| **Phase 8** | Retraining pipeline |
| **Phase 9** | Monitoring dashboard |
| **Phase 10** | Locust load testing |
| **Phase 11** | Hardened Docker & cloud deployment |

---

## License

MIT (see `pyproject.toml`). Update as needed for your course / organization requirements.
