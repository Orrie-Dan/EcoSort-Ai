"""Training-time data augmentation for EcoSort AI.

Augmentations are intentionally mild: they simulate phone-camera variance
without changing the semantic identity of waste objects (no extreme shear,
heavy noise, or cutout that could remove the object entirely).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from PIL import Image, ImageEnhance, ImageOps


@dataclass(frozen=True)
class AugmentationConfig:
    """Probabilistic augmentation hyperparameters for the training split.

    Attributes:
        horizontal_flip_prob: Probability of a left-right flip.
        rotation_degrees: Maximum absolute rotation in degrees.
        zoom_range: Fractional zoom-in range (e.g. 0.1 => up to 10%).
        brightness_range: Max relative brightness delta.
        translate_frac: Max translation as a fraction of image size.
        apply_prob: Probability of applying the full stochastic stack.
    """

    horizontal_flip_prob: float = 0.5
    rotation_degrees: float = 15.0
    zoom_range: float = 0.1
    brightness_range: float = 0.15
    translate_frac: float = 0.05
    apply_prob: float = 1.0

    def to_dict(self) -> dict[str, float]:
        """Serialize configuration for manifests and logging."""
        return asdict(self)


def _to_pil(image: Image.Image | np.ndarray) -> Image.Image:
    """Convert an array or PIL image to RGB PIL."""
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    array = image
    if array.dtype != np.uint8:
        if array.max() <= 1.5:
            array = (np.clip(array, 0.0, 1.0) * 255).astype(np.uint8)
        else:
            array = np.clip(array, 0, 255).astype(np.uint8)
    return Image.fromarray(array).convert("RGB")


def _random_zoom(image: Image.Image, zoom_range: float, rng: np.random.Generator) -> Image.Image:
    """Apply a mild zoom-in crop and resize back to the original size."""
    if zoom_range <= 0:
        return image
    zoom = 1.0 + float(rng.uniform(0.0, zoom_range))
    width, height = image.size
    crop_w = max(1, int(width / zoom))
    crop_h = max(1, int(height / zoom))
    left = int(rng.integers(0, max(1, width - crop_w + 1)))
    top = int(rng.integers(0, max(1, height - crop_h + 1)))
    cropped = image.crop((left, top, left + crop_w, top + crop_h))
    return cropped.resize((width, height), Image.Resampling.BILINEAR)


def _random_translate(
    image: Image.Image,
    translate_frac: float,
    rng: np.random.Generator,
) -> Image.Image:
    """Translate the image slightly and fill empty borders with edge pixels."""
    if translate_frac <= 0:
        return image
    width, height = image.size
    max_dx = int(width * translate_frac)
    max_dy = int(height * translate_frac)
    dx = int(rng.integers(-max_dx, max_dx + 1)) if max_dx > 0 else 0
    dy = int(rng.integers(-max_dy, max_dy + 1)) if max_dy > 0 else 0
    return image.transform(
        image.size,
        Image.Transform.AFFINE,
        (1, 0, dx, 0, 1, dy),
        resample=Image.Resampling.BILINEAR,
        fillcolor=(128, 128, 128),
    )


def augment_image(
    image: Image.Image | np.ndarray,
    config: AugmentationConfig | None = None,
    seed: int | None = None,
) -> Image.Image:
    """Apply a stochastic augmentation pipeline to a single image.

    Args:
        image: PIL image or RGB array.
        config: Augmentation hyperparameters.
        seed: Optional seed for reproducibility of a single draw.

    Returns:
        Augmented RGB PIL image (same spatial size as the input).
    """
    cfg = config or AugmentationConfig()
    rng = np.random.default_rng(seed)
    output = _to_pil(image)

    if rng.random() > cfg.apply_prob:
        return output

    if rng.random() < cfg.horizontal_flip_prob:
        output = ImageOps.mirror(output)

    if cfg.rotation_degrees > 0:
        angle = float(rng.uniform(-cfg.rotation_degrees, cfg.rotation_degrees))
        output = output.rotate(
            angle,
            resample=Image.Resampling.BILINEAR,
            expand=False,
            fillcolor=(128, 128, 128),
        )

    output = _random_zoom(output, cfg.zoom_range, rng)
    output = _random_translate(output, cfg.translate_frac, rng)

    if cfg.brightness_range > 0:
        factor = 1.0 + float(rng.uniform(-cfg.brightness_range, cfg.brightness_range))
        output = ImageEnhance.Brightness(output).enhance(factor)

    return output


def build_augmentation_pipeline(
    config: AugmentationConfig | None = None,
) -> AugmentationConfig:
    """Return a validated augmentation configuration for training.

    The callable interface used during training is :func:`augment_image`.
    This helper exists so notebooks and trainers share one configuration
    constructor.
    """
    return config or AugmentationConfig()


def augment_for_display(
    image: Image.Image | np.ndarray,
    n_variants: int = 4,
    config: AugmentationConfig | None = None,
    seed: int = 42,
) -> list[Image.Image]:
    """Generate several augmented variants for notebook visualization."""
    cfg = config or AugmentationConfig()
    return [augment_image(image, cfg, seed=seed + i) for i in range(n_variants)]
