"""Post-processing helpers that turn model logits into API payloads."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

# Material → physical bin guidance for municipal sorting UX.
BIN_RECOMMENDATIONS: dict[str, str] = {
    "cardboard": "Blue Recycling Bin",
    "paper": "Blue Recycling Bin",
    "plastic": "Blue Recycling Bin",
    "glass": "Green Glass Bin",
    "metal": "Blue Recycling Bin",
    "trash": "Black General Waste Bin",
}

# Optional higher-level category for UX messaging.
CATEGORY_BY_CLASS: dict[str, str] = {
    "cardboard": "Recyclable",
    "paper": "Recyclable",
    "plastic": "Recyclable",
    "glass": "Recyclable",
    "metal": "Recyclable",
    "trash": "Non-Recyclable",
}


@dataclass(frozen=True)
class PredictionResult:
    """Structured prediction returned by the inference layer."""

    prediction: str
    confidence: float
    recommended_bin: str
    model_version: str
    processing_time_ms: float
    category: str | None = None
    class_probabilities: dict[str, float] | None = None

    def to_dict(self, include_probabilities: bool = False) -> dict[str, Any]:
        """Serialize for API responses without TensorFlow internals."""
        payload = asdict(self)
        if not include_probabilities:
            payload.pop("class_probabilities", None)
        # Keep category optional in public responses unless present.
        if payload.get("category") is None:
            payload.pop("category", None)
        return payload


def recommended_bin_for(class_name: str) -> str:
    """Map a material class to a recommended disposal bin."""
    key = class_name.strip().lower()
    return BIN_RECOMMENDATIONS.get(key, "Black General Waste Bin")


def category_for(class_name: str) -> str:
    """Map a material class to a coarse recyclability category."""
    key = class_name.strip().lower()
    return CATEGORY_BY_CLASS.get(key, "Unknown")


def format_class_label(class_name: str) -> str:
    """Title-case a class label for API presentation."""
    return class_name.strip().replace("_", " ").title()


def postprocess_probabilities(
    probabilities: np.ndarray,
    class_names: list[str],
    model_version: str,
    processing_time_ms: float,
    include_probabilities: bool = False,
) -> PredictionResult:
    """Convert a softmax vector into a :class:`PredictionResult`.

    Args:
        probabilities: Shape ``(num_classes,)`` or ``(1, num_classes)``.
        class_names: Ordered class labels matching model outputs.
        model_version: Active model version string.
        processing_time_ms: End-to-end inference latency in milliseconds.
        include_probabilities: When True, attach a per-class probability map.
    """
    probs = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    if len(probs) != len(class_names):
        raise ValueError(
            f"Probability length {len(probs)} does not match "
            f"class count {len(class_names)}"
        )

    index = int(np.argmax(probs))
    class_name = class_names[index]
    confidence_pct = round(float(probs[index]) * 100.0, 2)
    class_probabilities = None
    if include_probabilities:
        class_probabilities = {
            format_class_label(name): round(float(prob) * 100.0, 2)
            for name, prob in zip(class_names, probs, strict=True)
        }

    return PredictionResult(
        prediction=format_class_label(class_name),
        confidence=confidence_pct,
        recommended_bin=recommended_bin_for(class_name),
        model_version=model_version,
        processing_time_ms=round(float(processing_time_ms), 2),
        category=category_for(class_name),
        class_probabilities=class_probabilities,
    )
