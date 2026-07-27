"""Evaluation helpers for EcoSort AI classifiers."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from tensorflow import keras


def predict_classes(
    model: keras.Model,
    sequence: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(y_true, y_pred, y_proba)`` for a Keras sequence."""
    y_true_list: list[np.ndarray] = []
    y_proba_list: list[np.ndarray] = []

    for batch_index in range(len(sequence)):
        x_batch, y_batch = sequence[batch_index]
        proba = model.predict(x_batch, verbose=0)
        y_true_list.append(np.argmax(y_batch, axis=1))
        y_proba_list.append(proba)

    y_true = np.concatenate(y_true_list, axis=0)
    y_proba = np.concatenate(y_proba_list, axis=0)
    y_pred = np.argmax(y_proba, axis=1)
    return y_true, y_pred, y_proba


def evaluate_model(
    model: keras.Model,
    sequence: Any,
    class_names: list[str],
) -> dict[str, Any]:
    """Compute classification metrics and a sklearn classification report."""
    y_true, y_pred, y_proba = predict_classes(model, sequence)
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_weighted": float(
            precision_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "recall_weighted": float(
            recall_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "f1_weighted": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
    }
    report = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        zero_division=0,
        output_dict=True,
    )
    matrix = confusion_matrix(y_true, y_pred).tolist()
    return {
        "metrics": metrics,
        "classification_report": report,
        "confusion_matrix": matrix,
        "y_true": y_true,
        "y_pred": y_pred,
        "y_proba": y_proba,
    }


def plot_training_history(
    history: dict[str, list[float]],
    title: str,
    output_path: Path | None = None,
) -> plt.Figure:
    """Plot accuracy and loss curves for train/validation."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history.get("accuracy", []), label="train", color="#2f6f4e")
    axes[0].plot(history.get("val_accuracy", []), label="val", color="#b8612b")
    axes[0].set_title(f"{title} — Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend(frameon=False)

    axes[1].plot(history.get("loss", []), label="train", color="#2f6f4e")
    axes[1].plot(history.get("val_loss", []), label="val", color="#b8612b")
    axes[1].set_title(f"{title} — Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend(frameon=False)

    fig.tight_layout()
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
    return fig


def plot_confusion_matrix(
    matrix: list[list[int]] | np.ndarray,
    class_names: list[str],
    title: str,
    output_path: Path | None = None,
) -> plt.Figure:
    """Render a labelled confusion matrix heatmap."""
    cm = np.asarray(matrix)
    fig, ax = plt.subplots(figsize=(7.5, 6))
    image = ax.imshow(cm, interpolation="nearest", cmap="Greens")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(title)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks(range(len(class_names)), class_names, rotation=35, ha="right")
    ax.set_yticks(range(len(class_names)), class_names)

    threshold = cm.max() / 2 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > threshold else "black",
                fontsize=9,
            )
    fig.tight_layout()
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
    return fig


def metrics_table(results_by_model: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Build a comparison DataFrame from evaluation result dicts."""
    rows: list[dict[str, Any]] = []
    for model_name, payload in results_by_model.items():
        metrics = payload["metrics"]
        rows.append(
            {
                "Model": model_name,
                "Accuracy": metrics["accuracy"],
                "Precision": metrics["precision_macro"],
                "Recall": metrics["recall_macro"],
                "F1": metrics["f1_macro"],
                "Train seconds": payload.get("train_seconds", float("nan")),
            }
        )
    return pd.DataFrame(rows)


def save_model_artifacts(
    model: keras.Model,
    output_model_path: Path,
    metadata_path: Path,
    metadata: dict[str, Any],
) -> None:
    """Save a ``.keras`` model and JSON metadata sidecar."""
    output_model_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(output_model_path)
    payload = {
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_path": str(output_model_path),
        **metadata,
    }
    metadata_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
