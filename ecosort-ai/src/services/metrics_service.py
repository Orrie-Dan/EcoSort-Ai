"""Metrics service – combines model metadata with runtime counters."""

from __future__ import annotations

from typing import Any

from src.monitoring.metrics import get_metrics_collector
from src.utils.model_registry import load_active_metadata


class MetricsService:
    """Assemble model-card metrics for ``GET /metrics``."""

    def __init__(self) -> None:
        self._runtime = get_metrics_collector()

    def get_model_metrics(self) -> dict[str, Any]:
        """Return training/eval metrics from active model metadata."""
        metadata = load_active_metadata()
        metrics = metadata.get("metrics") or {}
        input_dims = metadata.get("input_dimensions") or [224, 224, 3]
        image_size = int(input_dims[0]) if input_dims else 224

        payload = {
            "model_version": metadata.get("model_version", "unknown"),
            "training_date": metadata.get("training_date_utc")
            or metadata.get("saved_at_utc"),
            "number_of_classes": int(
                metadata.get("num_classes") or len(metadata.get("class_names") or [])
            ),
            "input_image_size": image_size,
            "accuracy": metrics.get("accuracy"),
            "precision": metrics.get("precision_macro"),
            "recall": metrics.get("recall_macro"),
            "f1_score": metrics.get("f1_macro"),
            "class_names": metadata.get("class_names"),
        }
        self._runtime.set_model_version(str(payload["model_version"]))
        return payload

    def get_runtime_metrics(self) -> dict[str, Any]:
        """Return process-local runtime monitoring counters."""
        return self._runtime.snapshot()

    def get_combined_metrics(self) -> dict[str, Any]:
        """Return model-card metrics plus runtime monitoring snapshot."""
        return {
            "model": self.get_model_metrics(),
            "runtime": self.get_runtime_metrics(),
        }
