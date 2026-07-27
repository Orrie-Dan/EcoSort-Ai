"""Singleton waste-image predictor used by the production API."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from tensorflow import keras

from src.monitoring.logger import get_logger
from src.prediction.postprocess import PredictionResult, postprocess_probabilities
from src.prediction.preprocess import (
    prepare_model_input,
    preprocess_config_from_metadata,
)
from src.preprocessing.preprocessing import PreprocessConfig
from src.utils.model_registry import load_active_metadata, resolve_active_model

logger = get_logger("ecosort.prediction")


class WastePredictor:
    """Lazy-loading predictor that keeps one Keras model resident in memory."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._model: keras.Model | None = None
        self._metadata: dict[str, Any] | None = None
        self._class_names: list[str] = []
        self._model_version: str = "unknown"
        self._preprocess_config: PreprocessConfig = PreprocessConfig()
        self._model_path: Path | None = None

    @property
    def is_loaded(self) -> bool:
        """Return True when a production model is resident."""
        return self._model is not None

    @property
    def model_version(self) -> str:
        """Active model version string."""
        return self._model_version

    @property
    def class_names(self) -> list[str]:
        """Ordered class labels for the loaded model."""
        return list(self._class_names)

    @property
    def metadata(self) -> dict[str, Any]:
        """Copy of the active model metadata."""
        if self._metadata is None:
            self.load()
        assert self._metadata is not None
        return dict(self._metadata)

    def load(self, force: bool = False) -> None:
        """Load (or reload) the active production model.

        Args:
            force: When True, discard any cached model and reload from disk.
        """
        with self._lock:
            if self._model is not None and not force:
                return

            info = resolve_active_model()
            metadata = load_active_metadata()
            logger.info(
                "Loading production model version=%s path=%s",
                info.version,
                info.model_path,
            )
            model = self._load_keras_model(info.model_path, metadata)

            self._model = model
            self._metadata = metadata
            self._model_version = str(metadata.get("model_version", info.version))
            self._class_names = list(metadata.get("class_names") or [])
            if not self._class_names:
                raise ValueError("Active model metadata is missing class_names.")
            self._preprocess_config = preprocess_config_from_metadata(metadata)
            self._model_path = info.model_path
            logger.info(
                "Model loaded version=%s classes=%s",
                self._model_version,
                len(self._class_names),
            )

    def _load_keras_model(self, model_path: Path, metadata: dict[str, Any]) -> keras.Model:
        """Load a ``.keras`` artifact, with weights+architecture fallback.

        Newer Keras versions serialize keys that older Docker images reject.
        When ``load_model`` fails, rebuild EfficientNetB0 and load ``*.weights.h5``.
        """
        try:
            return keras.models.load_model(model_path, compile=False)
        except Exception as exc:  # noqa: BLE001 - fall back deliberately
            weights_path = model_path.with_suffix(".weights.h5")
            if not weights_path.exists():
                # Convention: models/v1.3.keras -> models/v1.3.weights.h5
                weights_path = model_path.parent / f"{model_path.stem}.weights.h5"
            if not weights_path.exists():
                raise RuntimeError(
                    f"Failed to load {model_path} and no weights fallback at "
                    f"{weights_path}: {exc}"
                ) from exc

            class_names = list(metadata.get("class_names") or [])
            if not class_names:
                raise ValueError("Active model metadata is missing class_names.")
            dims = metadata.get("input_dimensions") or [224, 224, 3]
            input_shape = (int(dims[0]), int(dims[1]), int(dims[2]))

            from src.training.transfer_learning import build_transfer_model

            logger.warning(
                "Keras load_model failed (%s); rebuilding architecture and "
                "loading weights from %s",
                exc.__class__.__name__,
                weights_path,
            )
            model = build_transfer_model(
                num_classes=len(class_names),
                input_shape=input_shape,
                weights=None,
            )
            model.load_weights(weights_path)
            return model

    def reload(self) -> None:
        """Force-reload the active production model (e.g. after retraining)."""
        self.load(force=True)

    def predict(
        self,
        source: bytes | str | Path | np.ndarray,
        include_probabilities: bool = False,
    ) -> PredictionResult:
        """Run end-to-end inference on a single image.

        Args:
            source: Image bytes, filesystem path, or RGB array.
            include_probabilities: Include per-class probabilities in the result.

        Returns:
            A :class:`PredictionResult` free of TensorFlow internals.
        """
        started = time.perf_counter()
        self.load()
        assert self._model is not None

        batch = prepare_model_input(source, self._preprocess_config)
        with self._lock:
            probabilities = self._model.predict(batch, verbose=0)[0]

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        result = postprocess_probabilities(
            probabilities=probabilities,
            class_names=self._class_names,
            model_version=self._model_version,
            processing_time_ms=elapsed_ms,
            include_probabilities=include_probabilities,
        )
        logger.info(
            "Prediction complete prediction=%s confidence=%.2f version=%s ms=%.2f",
            result.prediction,
            result.confidence,
            result.model_version,
            result.processing_time_ms,
        )
        return result


_PREDICTOR: WastePredictor | None = None
_PREDICTOR_LOCK = threading.Lock()


def get_predictor() -> WastePredictor:
    """Return the process-wide :class:`WastePredictor` singleton."""
    global _PREDICTOR
    if _PREDICTOR is None:
        with _PREDICTOR_LOCK:
            if _PREDICTOR is None:
                _PREDICTOR = WastePredictor()
    return _PREDICTOR


def predict(*args: Any, **kwargs: Any) -> PredictionResult:
    """Module-level convenience wrapper around the singleton predictor."""
    return get_predictor().predict(*args, **kwargs)
