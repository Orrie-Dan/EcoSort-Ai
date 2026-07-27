"""Baseline CNN architecture for EcoSort AI."""

from __future__ import annotations

from tensorflow import keras
from tensorflow.keras import layers


def build_cnn_model(
    num_classes: int,
    input_shape: tuple[int, int, int] = (224, 224, 3),
    dropout_rate: float = 0.4,
) -> keras.Model:
    """Build a compact custom CNN classifier.

    Args:
        num_classes: Number of output waste categories.
        input_shape: ``(height, width, channels)`` matching preprocessing.
        dropout_rate: Dropout probability applied before the classifier head.

    Returns:
        An uncompiled Keras model ending in a softmax dense layer.
    """
    if num_classes < 2:
        raise ValueError("num_classes must be at least 2")

    inputs = keras.Input(shape=input_shape, name="image")
    x = layers.Rescaling(1.0, name="identity_scale")(inputs)

    x = layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(128, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(256, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dropout(dropout_rate)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(dropout_rate / 2)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    return keras.Model(inputs=inputs, outputs=outputs, name="ecosort_baseline_cnn")
