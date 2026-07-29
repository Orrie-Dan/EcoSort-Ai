"""Health-check helpers for the EcoSort AI prediction service."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from src.monitoring.metrics import get_metrics_collector


def build_health_payload(*, attempt_model_load: bool = True) -> dict[str, Any]:
    """Assemble a health payload for ``GET /health``.

    Args:
        attempt_model_load: When True, try to load the model if not already loaded.
    """
    # Lazy import avoids circular dependency: predictor -> monitoring.logger
    # -> monitoring.__init__ -> health -> predictor.
    from src.prediction.predictor import get_predictor

    collector = get_metrics_collector()
    predictor = get_predictor()
    model_loaded = predictor.is_loaded

    if attempt_model_load and not model_loaded:
        try:
            predictor.load()
            model_loaded = predictor.is_loaded
            collector.set_model_version(predictor.model_version)
        except Exception:
            model_loaded = False

    status = "ok" if model_loaded else "degraded"
    return {
        "status": status,
        "service": "EcoSort AI Prediction Service",
        "model_loaded": model_loaded,
        "model_version": predictor.model_version if model_loaded else None,
        "uptime_seconds": round(collector.uptime_seconds(), 2),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
