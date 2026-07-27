"""Image preprocessing utilities for EcoSort AI.

Transforms are deterministic and intended for both training (after
augmentation) and inference so train/serve skew is avoided.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image

NormalizeMode = Literal["unit", "minus_one_one", "imagenet"]
ResizeMode = Literal["stretch", "letterbox", "center_crop"]

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass(frozen=True)
class PreprocessConfig:
    """Configuration for the shared image preprocessing pipeline.

    Attributes:
        image_size: Target square spatial size in pixels.
        resize_mode: How non-square images are mapped to ``image_size``.
        normalize_mode: Value scaling applied after converting to float.
        output_channels: Expected channel count (RGB = 3).
    """

    image_size: int = 224
    resize_mode: ResizeMode = "stretch"
    normalize_mode: NormalizeMode = "unit"
    output_channels: int = 3

    def to_dict(self) -> dict[str, object]:
        """Serialize configuration for manifests and logging."""
        return asdict(self)


def load_rgb_image(path: str | Path) -> Image.Image:
    """Load an image from disk and convert it to RGB.

    Args:
        path: Filesystem path to an image file.

    Returns:
        A PIL ``RGB`` image.

    Raises:
        FileNotFoundError: If the path does not exist.
        OSError: If the image cannot be decoded.
    """
    image_path = Path(path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    with Image.open(image_path) as image:
        return image.convert("RGB")


def resize_image(
    image: Image.Image,
    image_size: int,
    mode: ResizeMode = "stretch",
) -> Image.Image:
    """Resize an RGB image to a square canvas.

    Args:
        image: Input PIL image.
        image_size: Target height and width.
        mode:
            ``stretch`` — direct resize (fast, may distort aspect ratio).
            ``letterbox`` — preserve aspect ratio with gray padding.
            ``center_crop`` — scale then center-crop to square.

    Returns:
        Resized PIL image of shape ``(image_size, image_size)``.
    """
    if mode == "stretch":
        return image.resize((image_size, image_size), Image.Resampling.BILINEAR)

    width, height = image.size
    if mode == "center_crop":
        scale = max(image_size / width, image_size / height)
        new_w = max(image_size, int(round(width * scale)))
        new_h = max(image_size, int(round(height * scale)))
        resized = image.resize((new_w, new_h), Image.Resampling.BILINEAR)
        left = (new_w - image_size) // 2
        top = (new_h - image_size) // 2
        return resized.crop((left, top, left + image_size, top + image_size))

    # letterbox
    scale = min(image_size / width, image_size / height)
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    resized = image.resize((new_w, new_h), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (image_size, image_size), color=(128, 128, 128))
    offset = ((image_size - new_w) // 2, (image_size - new_h) // 2)
    canvas.paste(resized, offset)
    return canvas


def normalize_image(
    image_array: np.ndarray,
    mode: NormalizeMode = "unit",
) -> np.ndarray:
    """Normalize an ``uint8`` or float image array to model-ready floats.

    Args:
        image_array: Array shaped ``(H, W, C)`` with values in ``[0, 255]``
            or already in ``[0, 1]``.
        mode:
            ``unit`` — scale to ``[0, 1]``.
            ``minus_one_one`` — scale to ``[-1, 1]``.
            ``imagenet`` — ImageNet mean/std normalisation (transfer learning).

    Returns:
        ``float32`` array with the same spatial shape.
    """
    array = image_array.astype(np.float32)
    if array.max() > 1.5:
        array = array / 255.0

    if mode == "unit":
        return array
    if mode == "minus_one_one":
        return array * 2.0 - 1.0
    if mode == "imagenet":
        return (array - IMAGENET_MEAN) / IMAGENET_STD
    raise ValueError(f"Unsupported normalize_mode: {mode}")


def denormalize_for_display(
    image_array: np.ndarray,
    mode: NormalizeMode = "unit",
) -> np.ndarray:
    """Invert normalisation for visualization (clip to ``[0, 1]``)."""
    array = image_array.astype(np.float32)
    if mode == "unit":
        display = array
    elif mode == "minus_one_one":
        display = (array + 1.0) / 2.0
    elif mode == "imagenet":
        display = array * IMAGENET_STD + IMAGENET_MEAN
    else:
        raise ValueError(f"Unsupported normalize_mode: {mode}")
    return np.clip(display, 0.0, 1.0)


def preprocess_image(
    source: str | Path | Image.Image | np.ndarray,
    config: PreprocessConfig | None = None,
) -> np.ndarray:
    """Apply the full deterministic preprocessing pipeline.

    Args:
        source: Filesystem path, PIL image, or ``uint8``/float RGB array.
        config: Optional preprocessing configuration.

    Returns:
        ``float32`` array of shape ``(image_size, image_size, 3)``.
    """
    cfg = config or PreprocessConfig()

    if isinstance(source, (str, Path)):
        image = load_rgb_image(source)
    elif isinstance(source, Image.Image):
        image = source.convert("RGB")
    elif isinstance(source, np.ndarray):
        array = source
        if array.dtype != np.uint8:
            if array.max() <= 1.5:
                array = (np.clip(array, 0.0, 1.0) * 255).astype(np.uint8)
            else:
                array = np.clip(array, 0, 255).astype(np.uint8)
        image = Image.fromarray(array).convert("RGB")
    else:
        raise TypeError(f"Unsupported image source type: {type(source)!r}")

    resized = resize_image(image, cfg.image_size, cfg.resize_mode)
    array = np.asarray(resized, dtype=np.uint8)
    return normalize_image(array, cfg.normalize_mode)


def preprocess_batch(
    sources: list[str | Path | Image.Image | np.ndarray],
    config: PreprocessConfig | None = None,
) -> np.ndarray:
    """Preprocess a list of images into a batched array ``(N, H, W, C)``."""
    cfg = config or PreprocessConfig()
    tensors = [preprocess_image(source, cfg) for source in sources]
    return np.stack(tensors, axis=0)
