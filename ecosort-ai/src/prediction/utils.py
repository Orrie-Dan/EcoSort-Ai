"""Prediction helper utilities for EcoSort AI."""

from __future__ import annotations

from typing import Any

from src.prediction.postprocess import PredictionResult


def format_prediction(
    result: PredictionResult,
    include_probabilities: bool = False,
) -> dict[str, Any]:
    """Format a :class:`PredictionResult` into an API-friendly payload."""
    return result.to_dict(include_probabilities=include_probabilities)
