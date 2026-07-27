"""Inference-time image preprocessing for the prediction service.

Reuses the shared training preprocessing pipeline to avoid train/serve skew.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError

from src.preprocessing.preprocessing import PreprocessConfig, preprocess_image

ALLOWED_CONTENT_TYPES: frozenset[str] = frozenset(
    {
        "image/jpeg",
        "image/jpg",
        "image/png",
        "image/webp",
        "image/bmp",
        "image/tiff",
        "image/gif",
    }
)

ALLOWED_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".gif"}
)


def preprocess_config_from_metadata(metadata: dict[str, Any]) -> PreprocessConfig:
    """Build a :class:`PreprocessConfig` from model metadata."""
    raw = metadata.get("preprocess_config") or {}
    image_size = int(raw.get("image_size") or metadata.get("input_dimensions", [224])[0])
    return PreprocessConfig(
        image_size=image_size,
        resize_mode=raw.get("resize_mode", "stretch"),
        normalize_mode=raw.get("normalize_mode", "unit"),
        output_channels=int(raw.get("output_channels", 3)),
    )


def load_image_from_bytes(data: bytes) -> Image.Image:
    """Decode image bytes into an RGB PIL image.

    Raises:
        ValueError: If the payload is empty or not a readable image.
    """
    if not data:
        raise ValueError("Uploaded image is empty.")
    try:
        with Image.open(BytesIO(data)) as image:
            image.load()
            return image.convert("RGB")
    except UnidentifiedImageError as exc:
        raise ValueError("Uploaded file is not a readable image.") from exc
    except OSError as exc:
        raise ValueError(f"Failed to decode image: {exc}") from exc


def validate_image_file(
    filename: str | None,
    content_type: str | None,
    data: bytes,
) -> None:
    """Validate filename extension, content type, and decodability."""
    if not filename:
        raise ValueError("Filename is required.")

    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise ValueError(
            f"Unsupported image extension '{suffix}'. "
            f"Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
        )

    if content_type and content_type.lower() not in ALLOWED_CONTENT_TYPES:
        # Some clients send application/octet-stream; still allow if decodable.
        if content_type.lower() not in {"application/octet-stream", "binary/octet-stream"}:
            raise ValueError(f"Unsupported content type: {content_type}")

    load_image_from_bytes(data)


def prepare_model_input(
    source: bytes | str | Path | Image.Image | np.ndarray,
    config: PreprocessConfig,
) -> np.ndarray:
    """Preprocess a single image into a batched float32 tensor ``(1, H, W, C)``."""
    if isinstance(source, (bytes, bytearray)):
        image = load_image_from_bytes(bytes(source))
        array = preprocess_image(image, config)
    else:
        array = preprocess_image(source, config)
    return np.expand_dims(array.astype(np.float32, copy=False), axis=0)
