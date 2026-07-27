"""General-purpose helpers for EcoSort AI."""

from __future__ import annotations

import random
from typing import Any


def set_seed(seed: int) -> None:
    """Seed available RNGs for reproducibility.

    Seeds the Python standard library RNG. NumPy (and later TensorFlow)
    seeding is applied when those libraries are installed/imported.

    Args:
        seed: Integer seed value.
    """
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass


def ensure_list(value: Any) -> list[Any]:
    """Wrap a scalar in a list; leave lists/tuples unchanged as lists.

    Args:
        value: Scalar or sequence.

    Returns:
        A list representation of ``value``.
    """
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]
