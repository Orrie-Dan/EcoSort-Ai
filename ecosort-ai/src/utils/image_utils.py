"""Image I/O helpers for EcoSort AI.

Thin wrappers around the shared preprocessing package so callers outside
training/prediction can load and save RGB images consistently.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.preprocessing.preprocessing import load_rgb_image


def load_image(path: str | Path, *_args: Any, **_kwargs: Any) -> Image.Image:
    """Load an image from disk as RGB."""
    return load_rgb_image(path)


def save_image(path: str | Path, image: Image.Image | np.ndarray, *_args: Any, **_kwargs: Any) -> Path:
    """Save a PIL image or RGB array to disk."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(image, np.ndarray):
        array = image
        if array.dtype != np.uint8:
            if array.max() <= 1.5:
                array = (np.clip(array, 0.0, 1.0) * 255).astype(np.uint8)
            else:
                array = np.clip(array, 0, 255).astype(np.uint8)
        pil_image = Image.fromarray(array).convert("RGB")
    else:
        pil_image = image.convert("RGB")
    pil_image.save(destination)
    return destination
