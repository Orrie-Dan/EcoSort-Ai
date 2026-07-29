"""Canonical filesystem paths for EcoSort AI.

All modules should import paths from here instead of hardcoding directories.
Optional overrides come from environment variables via :class:`Settings`.
"""

from __future__ import annotations

from pathlib import Path

from src.config.settings import Settings, get_settings


def _resolve(override: str, default: Path) -> Path:
    """Resolve an optional path override to an absolute :class:`Path`."""
    if override:
        path = Path(override)
        return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()
    return default.resolve()


# Project root: ecosort-ai/ (three levels up from this file: config -> src -> root)
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]


def build_paths(settings: Settings | None = None) -> dict[str, Path]:
    """Build the resolved path map for the project.

    Args:
        settings: Optional settings instance. Uses :func:`get_settings` when omitted.

    Returns:
        Mapping of logical path names to absolute :class:`Path` objects.
    """
    cfg = settings or get_settings()

    data_root = _resolve(cfg.data_dir, PROJECT_ROOT / "data")
    models_root = _resolve(cfg.models_dir, PROJECT_ROOT / "models")
    logs_root = _resolve(cfg.logs_dir, PROJECT_ROOT / "logs")
    reports_root = _resolve(cfg.reports_dir, PROJECT_ROOT / "reports")
    uploads = _resolve(cfg.uploads_dir, data_root / "uploads")

    return {
        "project_root": PROJECT_ROOT,
        "data": data_root,
        "raw_data": data_root / "raw",
        "processed_data": data_root / "processed",
        "splits": data_root / "processed" / "splits",
        "uploads": uploads,
        "sample_predictions": data_root / "sample_predictions",
        "models": models_root,
        "checkpoints": models_root / "checkpoints",
        "trained_models": models_root / "trained",
        "model_metadata": models_root / "metadata",
        "logs": logs_root,
        "reports": reports_root,
        "figures": reports_root / "figures",
        "metrics": reports_root / "metrics",
        "notebooks": PROJECT_ROOT / "notebooks",
        "tests": PROJECT_ROOT / "tests",
        "frontend": PROJECT_ROOT / "frontend",
        "locust": PROJECT_ROOT / "locust",
    }


# Module-level convenience aliases (resolved once at import using current settings)
_PATHS = build_paths()

DATA_DIR: Path = _PATHS["data"]
RAW_DATA_DIR: Path = _PATHS["raw_data"]
PROCESSED_DATA_DIR: Path = _PATHS["processed_data"]
SPLITS_DIR: Path = _PATHS["splits"]
UPLOADS_DIR: Path = _PATHS["uploads"]
SAMPLE_PREDICTIONS_DIR: Path = _PATHS["sample_predictions"]

MODELS_DIR: Path = _PATHS["models"]
CHECKPOINTS_DIR: Path = _PATHS["checkpoints"]
TRAINED_MODELS_DIR: Path = _PATHS["trained_models"]
MODEL_METADATA_DIR: Path = _PATHS["model_metadata"]

LOGS_DIR: Path = _PATHS["logs"]
REPORTS_DIR: Path = _PATHS["reports"]
FIGURES_DIR: Path = _PATHS["figures"]
METRICS_DIR: Path = _PATHS["metrics"]

NOTEBOOKS_DIR: Path = _PATHS["notebooks"]
TESTS_DIR: Path = _PATHS["tests"]


def ensure_directories(settings: Settings | None = None) -> dict[str, Path]:
    """Create all standard project directories if they do not exist.

    Args:
        settings: Optional settings instance for path overrides.

    Returns:
        The resolved path map after ensuring directories exist.
    """
    paths = build_paths(settings)
    for key, path in paths.items():
        if key == "project_root":
            continue
        path.mkdir(parents=True, exist_ok=True)
    return paths
