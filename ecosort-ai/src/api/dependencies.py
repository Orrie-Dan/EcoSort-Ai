"""FastAPI dependency providers for EcoSort AI services."""

from __future__ import annotations

from functools import lru_cache

from src.services.metrics_service import MetricsService
from src.services.prediction_service import PredictionService
from src.services.retraining_service import RetrainingService
from src.services.upload_service import UploadService


@lru_cache(maxsize=1)
def get_prediction_service() -> PredictionService:
    """Provide a shared :class:`PredictionService` instance."""
    return PredictionService()


@lru_cache(maxsize=1)
def get_upload_service() -> UploadService:
    """Provide a shared :class:`UploadService` instance."""
    return UploadService()


@lru_cache(maxsize=1)
def get_retraining_service() -> RetrainingService:
    """Provide a shared :class:`RetrainingService` instance."""
    return RetrainingService()


@lru_cache(maxsize=1)
def get_metrics_service() -> MetricsService:
    """Provide a shared :class:`MetricsService` instance."""
    return MetricsService()
