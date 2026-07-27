"""Low-level retraining helpers that wrap existing training modules."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from tensorflow import keras

from src.config.paths import CHECKPOINTS_DIR
from src.preprocessing.preprocessing import PreprocessConfig
from src.training.evaluate import evaluate_model
from src.training.trainer import TrainConfig, compile_model, make_sequences, train_model
from src.training.transfer_learning import build_transfer_model, unfreeze_top_layers


def build_retrain_model(
    num_classes: int,
    image_size: int = 224,
    learning_rate: float = 1e-4,
    fine_tune_layers: int = 20,
) -> keras.Model:
    """Build and compile an EfficientNetB0 model for continued training."""
    model = build_transfer_model(
        num_classes=num_classes,
        input_shape=(image_size, image_size, 3),
        trainable_base=False,
    )
    if fine_tune_layers > 0:
        unfreeze_top_layers(model, n_layers=fine_tune_layers)
    return compile_model(model, learning_rate=learning_rate)


def run_training_cycle(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    class_names: list[str],
    preprocess_config: PreprocessConfig,
    train_config: TrainConfig | None = None,
    checkpoint_name: str = "retrain_best.keras",
) -> dict[str, Any]:
    """Train a transfer model and evaluate it on the held-out test split.

    Returns a dict with ``model``, ``history``, ``evaluation``, and timings.
    """
    cfg = train_config or TrainConfig(
        epochs=3,
        batch_size=16,
        learning_rate=1e-4,
        early_stopping_patience=2,
        reduce_lr_patience=1,
        use_augmentation=True,
    )
    sequences = make_sequences(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        class_names=class_names,
        preprocess_config=preprocess_config,
        train_config=cfg,
        cache_test=False,
    )
    model = build_retrain_model(
        num_classes=len(class_names),
        image_size=preprocess_config.image_size,
        learning_rate=cfg.learning_rate,
    )
    checkpoint_path = CHECKPOINTS_DIR / checkpoint_name
    model, history, train_seconds = train_model(
        model,
        sequences["train"],
        sequences["val"],
        config=cfg,
        checkpoint_path=checkpoint_path,
        verbose=1,
    )
    evaluation = evaluate_model(model, sequences["test"], class_names)
    evaluation["train_seconds"] = train_seconds
    return {
        "model": model,
        "history": history,
        "evaluation": evaluation,
        "train_seconds": train_seconds,
        "checkpoint_path": str(checkpoint_path),
    }


def save_candidate_model(model: keras.Model, destination: Path) -> Path:
    """Persist a candidate Keras model to ``destination``."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    model.save(destination)
    return destination


def retrain(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Compatibility entry point used by higher-level services."""
    return run_training_cycle(*args, **kwargs)
