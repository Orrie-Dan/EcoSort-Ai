"""Transfer-learning model builders for EcoSort AI."""

from __future__ import annotations

from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import EfficientNetB0


def build_transfer_model(
    num_classes: int,
    input_shape: tuple[int, int, int] = (224, 224, 3),
    dropout_rate: float = 0.3,
    trainable_base: bool = False,
    weights: str | None = "imagenet",
) -> keras.Model:
    """Build an EfficientNetB0 classifier with a custom head.

    The shared preprocessing pipeline yields float images in ``[0, 1]``.
    This builder rescales to ``[0, 255]`` and applies EfficientNet's native
    ``preprocess_input`` so ImageNet weights remain valid.

    Args:
        num_classes: Number of output classes.
        input_shape: Input tensor shape matching preprocessing.
        dropout_rate: Dropout before the final dense layer.
        trainable_base: If False, freeze the EfficientNet backbone.
        weights: Backbone weights (``\"imagenet\"`` or ``None`` for random).

    Returns:
        An uncompiled Keras model with softmax outputs.
    """
    if num_classes < 2:
        raise ValueError("num_classes must be at least 2")

    base_model = EfficientNetB0(
        include_top=False,
        weights=weights,
        input_shape=input_shape,
        pooling="avg",
    )
    base_model.trainable = trainable_base

    inputs = keras.Input(shape=input_shape, name="image")
    x = layers.Rescaling(255.0, name="scale_to_255")(inputs)
    x = keras.applications.efficientnet.preprocess_input(x)
    x = base_model(x, training=False)
    x = layers.Dropout(dropout_rate)(x)
    x = layers.Dense(128, activation="relu", name="head_dense")(x)
    x = layers.Dropout(dropout_rate / 2)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    return keras.Model(inputs=inputs, outputs=outputs, name="ecosort_efficientnet_b0")


def unfreeze_top_layers(model: keras.Model, n_layers: int = 30) -> int:
    """Unfreeze the last ``n_layers`` of the EfficientNet backbone for fine-tuning.

    Fine-tuning adapts high-level ImageNet features to waste textures while
    keeping early edge detectors mostly fixed. Use a lower learning rate after
    unfreezing to avoid destroying pretrained representations.

    Args:
        model: A model produced by :func:`build_transfer_model`.
        n_layers: Number of trailing backbone layers to make trainable.

    Returns:
        Count of backbone layers set to trainable.
    """
    base = None
    for layer in model.layers:
        if isinstance(layer, keras.Model) and "efficientnet" in layer.name.lower():
            base = layer
            break
    if base is None:
        raise ValueError("Could not locate EfficientNet backbone to unfreeze")

    base.trainable = True
    for layer in base.layers[:-n_layers]:
        layer.trainable = False
    for layer in base.layers[-n_layers:]:
        layer.trainable = True
    return min(n_layers, len(base.layers))
