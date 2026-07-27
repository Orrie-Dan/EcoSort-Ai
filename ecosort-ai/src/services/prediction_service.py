"""Prediction service – reusable orchestration around the singleton predictor."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.monitoring.logger import get_logger
from src.monitoring.metrics import get_metrics_collector
from src.prediction.postprocess import PredictionResult
from src.prediction.predictor import WastePredictor, get_predictor
from src.prediction.preprocess import validate_image_file

logger = get_logger("ecosort.services.prediction")


class PredictionService:
    """Application service for image classification requests."""

    def __init__(self, predictor: WastePredictor | None = None) -> None:
        self._predictor = predictor or get_predictor()
        self._metrics = get_metrics_collector()

    def ensure_model_loaded(self) -> None:
        """Eagerly load the production model into memory."""
        self._predictor.load()
        self._metrics.set_model_version(self._predictor.model_version)

    def predict_bytes(
        self,
        data: bytes,
        *,
        filename: str | None = None,
        content_type: str | None = None,
        include_probabilities: bool = False,
    ) -> PredictionResult:
        """Validate and classify an uploaded image payload."""
        validate_image_file(filename or "upload.jpg", content_type, data)
        try:
            result = self._predictor.predict(
                data,
                include_probabilities=include_probabilities,
            )
            self._metrics.record_prediction(result.processing_time_ms, success=True)
            self._metrics.set_model_version(result.model_version)
            return result
        except Exception:
            self._metrics.record_prediction(0.0, success=False)
            logger.exception("Prediction failed filename=%s", filename)
            raise

    def predict_path(
        self,
        path: str | Path,
        *,
        include_probabilities: bool = False,
    ) -> PredictionResult:
        """Classify an image already present on the filesystem."""
        try:
            result = self._predictor.predict(
                path,
                include_probabilities=include_probabilities,
            )
            self._metrics.record_prediction(result.processing_time_ms, success=True)
            self._metrics.set_model_version(result.model_version)
            return result
        except Exception:
            self._metrics.record_prediction(0.0, success=False)
            logger.exception("Prediction failed path=%s", path)
            raise

    def model_info(self) -> dict[str, Any]:
        """Return active model identity details for API consumers."""
        self.ensure_model_loaded()
        metadata = self._predictor.metadata
        metrics = metadata.get("metrics") or {}
        input_dims = metadata.get("input_dimensions")
        if not input_dims:
            size = int((metadata.get("preprocess_config") or {}).get("image_size", 224))
            input_dims = [size, size, 3]
        return {
            "active_model": metadata.get("model_name", "EfficientNetB0"),
            "model_version": self._predictor.model_version,
            "creation_date": metadata.get("training_date_utc")
            or metadata.get("saved_at_utc"),
            "total_classes": int(metadata.get("num_classes") or len(self._predictor.class_names)),
            "class_names": self._predictor.class_names,
            "input_dimensions": input_dims,
            "training_metrics": {
                "accuracy": metrics.get("accuracy"),
                "precision": metrics.get("precision_macro"),
                "recall": metrics.get("recall_macro"),
                "f1_score": metrics.get("f1_macro"),
            },
        }
