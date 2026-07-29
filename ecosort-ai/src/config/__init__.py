"""Configuration package for EcoSort AI."""

from src.config.paths import (
    CHECKPOINTS_DIR,
    DATA_DIR,
    FIGURES_DIR,
    LOGS_DIR,
    METRICS_DIR,
    MODEL_METADATA_DIR,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    RAW_DATA_DIR,
    REPORTS_DIR,
    SAMPLE_PREDICTIONS_DIR,
    SPLITS_DIR,
    TRAINED_MODELS_DIR,
    UPLOADS_DIR,
    build_paths,
    ensure_directories,
)
from src.config.settings import Settings, get_settings

__all__ = [
    "CHECKPOINTS_DIR",
    "DATA_DIR",
    "FIGURES_DIR",
    "LOGS_DIR",
    "METRICS_DIR",
    "MODEL_METADATA_DIR",
    "MODELS_DIR",
    "PROCESSED_DATA_DIR",
    "PROJECT_ROOT",
    "RAW_DATA_DIR",
    "REPORTS_DIR",
    "SAMPLE_PREDICTIONS_DIR",
    "SPLITS_DIR",
    "Settings",
    "TRAINED_MODELS_DIR",
    "UPLOADS_DIR",
    "build_paths",
    "ensure_directories",
    "get_settings",
]
