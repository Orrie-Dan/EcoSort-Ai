"""Run Phase 3 training outside nbclient for reliable long jobs, then sync notebook outputs."""

from __future__ import annotations

import gc
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import tensorflow as tf
from tensorflow import keras

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import FIGURES_DIR, METRICS_DIR, PROCESSED_DATA_DIR, PROJECT_ROOT, get_settings
from src.preprocessing import AugmentationConfig, PreprocessConfig
from src.training import (
    TrainConfig,
    build_cnn_model,
    build_transfer_model,
    compile_model,
    evaluate_model,
    make_sequences,
    metrics_table,
    plot_confusion_matrix,
    plot_training_history,
    save_model_artifacts,
    train_model,
    unfreeze_top_layers,
)


def main() -> None:
    settings = get_settings()
    keras.utils.set_random_seed(settings.seed)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(PROCESSED_DATA_DIR / "splits" / "train.csv")
    val_df = pd.read_csv(PROCESSED_DATA_DIR / "splits" / "val.csv")
    test_df = pd.read_csv(PROCESSED_DATA_DIR / "splits" / "test.csv")
    class_names = sorted(train_df["class_name"].unique().tolist())
    num_classes = len(class_names)
    input_shape = (settings.image_size, settings.image_size, 3)

    preprocess_config = PreprocessConfig(
        image_size=settings.image_size,
        resize_mode="stretch",
        normalize_mode="unit",
    )
    aug_config = AugmentationConfig(
        horizontal_flip_prob=0.5,
        rotation_degrees=12.0,
        zoom_range=0.08,
        brightness_range=0.12,
        translate_frac=0.04,
    )

    cnn_train_config = TrainConfig(
        epochs=4,
        batch_size=16,
        learning_rate=1e-3,
        seed=settings.seed,
        early_stopping_patience=3,
        reduce_lr_patience=2,
        use_augmentation=True,
    )
    shared_cache: dict = {}
    sequences = make_sequences(
        train_df,
        val_df,
        test_df,
        class_names,
        preprocess_config,
        cnn_train_config,
        augmentation_config=aug_config,
        shared_cache=shared_cache,
        cache_test=False,
    )

    print("Building baseline CNN...")
    cnn_model = build_cnn_model(num_classes=num_classes, input_shape=input_shape)
    compile_model(cnn_model, learning_rate=cnn_train_config.learning_rate)
    cnn_checkpoint = PROJECT_ROOT / "models" / "checkpoints" / "baseline_cnn_best.keras"
    cnn_model, cnn_history, cnn_train_seconds = train_model(
        cnn_model,
        sequences["train"],
        sequences["val"],
        config=cnn_train_config,
        checkpoint_path=cnn_checkpoint,
        verbose=1,
    )
    plot_training_history(
        cnn_history,
        title="Baseline CNN",
        output_path=FIGURES_DIR / "e2e_baseline_cnn_history.png",
    )
    plt.close("all")
    print(f"CNN done in {cnn_train_seconds/60:.1f} min")
    cnn_eval = evaluate_model(cnn_model, sequences["test"], class_names)
    cnn_eval["train_seconds"] = cnn_train_seconds
    plot_confusion_matrix(
        cnn_eval["confusion_matrix"],
        class_names,
        title="Baseline CNN — Confusion Matrix (Test)",
        output_path=FIGURES_DIR / "e2e_cnn_confusion_matrix.png",
    )
    plt.close("all")

    # Free CNN graph memory before loading EfficientNet
    del cnn_model
    gc.collect()
    keras.backend.clear_session()

    transfer_train_config = TrainConfig(
        epochs=3,
        batch_size=16,
        learning_rate=1e-3,
        seed=settings.seed,
        early_stopping_patience=2,
        reduce_lr_patience=1,
        use_augmentation=True,
    )
    # Reuse cached images; rebuild sequence objects after clear_session
    transfer_sequences = make_sequences(
        train_df,
        val_df,
        test_df,
        class_names,
        preprocess_config,
        transfer_train_config,
        augmentation_config=aug_config,
        shared_cache=shared_cache,
        cache_test=False,
    )
    print("Building EfficientNetB0...")
    transfer_model = build_transfer_model(
        num_classes=num_classes,
        input_shape=input_shape,
        trainable_base=False,
    )
    compile_model(transfer_model, learning_rate=transfer_train_config.learning_rate)
    transfer_checkpoint = PROJECT_ROOT / "models" / "checkpoints" / "efficientnet_b0_best.keras"
    transfer_model, transfer_history, transfer_head_seconds = train_model(
        transfer_model,
        transfer_sequences["train"],
        transfer_sequences["val"],
        config=transfer_train_config,
        checkpoint_path=transfer_checkpoint,
        verbose=1,
    )

    unfreeze_top_layers(transfer_model, n_layers=20)
    finetune_config = TrainConfig(
        epochs=2,
        batch_size=16,
        learning_rate=1e-5,
        seed=settings.seed,
        early_stopping_patience=2,
        reduce_lr_patience=1,
        use_augmentation=True,
    )
    compile_model(transfer_model, learning_rate=finetune_config.learning_rate)
    transfer_model, finetune_history, transfer_ft_seconds = train_model(
        transfer_model,
        transfer_sequences["train"],
        transfer_sequences["val"],
        config=finetune_config,
        checkpoint_path=transfer_checkpoint,
        verbose=1,
    )
    merged_transfer_history = {
        "accuracy": transfer_history.get("accuracy", []) + finetune_history.get("accuracy", []),
        "val_accuracy": transfer_history.get("val_accuracy", [])
        + finetune_history.get("val_accuracy", []),
        "loss": transfer_history.get("loss", []) + finetune_history.get("loss", []),
        "val_loss": transfer_history.get("val_loss", []) + finetune_history.get("val_loss", []),
    }
    transfer_train_seconds = transfer_head_seconds + transfer_ft_seconds
    plot_training_history(
        merged_transfer_history,
        title="EfficientNetB0 (head + fine-tune)",
        output_path=FIGURES_DIR / "e2e_transfer_history.png",
    )
    plt.close("all")
    print(f"Transfer done in {transfer_train_seconds/60:.1f} min")

    transfer_eval = evaluate_model(transfer_model, transfer_sequences["test"], class_names)
    transfer_eval["train_seconds"] = transfer_train_seconds
    plot_confusion_matrix(
        transfer_eval["confusion_matrix"],
        class_names,
        title="EfficientNetB0 — Confusion Matrix (Test)",
        output_path=FIGURES_DIR / "e2e_transfer_confusion_matrix.png",
    )
    plt.close("all")

    comparison_df = metrics_table(
        {"Baseline CNN": cnn_eval, "EfficientNetB0": transfer_eval}
    )
    comparison_df["Params"] = [
        424006,  # baseline CNN parameter count (model freed earlier)
        transfer_model.count_params(),
    ]
    comparison_df.to_csv(METRICS_DIR / "e2e_model_comparison.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 4))
    plot_df = comparison_df.set_index("Model")[["Accuracy", "Precision", "Recall", "F1"]]
    plot_df.plot(
        kind="bar",
        ax=ax,
        color=["#2f6f4e", "#3d7ea6", "#b8612b", "#6b4f9a"],
        edgecolor="white",
    )
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Test-set Metric Comparison")
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    ax.tick_params(axis="x", rotation=0)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "e2e_model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close("all")

    cnn_f1 = cnn_eval["metrics"]["f1_macro"]
    tf_f1 = transfer_eval["metrics"]["f1_macro"]
    cnn_acc = cnn_eval["metrics"]["accuracy"]
    tf_acc = transfer_eval["metrics"]["accuracy"]
    if (tf_f1, tf_acc, -transfer_train_seconds) >= (cnn_f1, cnn_acc, -cnn_train_seconds):
        selected_name = "EfficientNetB0"
        selected_model = transfer_model
        selected_eval = transfer_eval
        rejected_name = "Baseline CNN"
        selection_reason = (
            "EfficientNetB0 achieved equal or better macro-F1 / accuracy on the locked test set."
        )
        rejection_reason = (
            "Baseline CNN did not match transfer-model quality under the same split/preprocess."
        )
    else:
        selected_name = "Baseline CNN"
        selected_model = keras.models.load_model(cnn_checkpoint)
        selected_eval = cnn_eval
        rejected_name = "EfficientNetB0"
        selection_reason = (
            "Baseline CNN matched or exceeded EfficientNetB0 on macro-F1 with lower complexity."
        )
        rejection_reason = (
            "EfficientNetB0 did not justify its larger footprint on this split."
        )

    model_path = PROJECT_ROOT / "models" / "trained" / "ecosort_production.keras"
    metadata_path = PROJECT_ROOT / "models" / "metadata" / "ecosort_production_metadata.json"
    save_model_artifacts(
        selected_model,
        output_model_path=model_path,
        metadata_path=metadata_path,
        metadata={
            "model_name": selected_name,
            "framework": f"tensorflow-{tf.__version__}",
            "class_names": class_names,
            "num_classes": num_classes,
            "input_dimensions": list(input_shape),
            "preprocess_config": preprocess_config.to_dict(),
            "metrics": selected_eval["metrics"],
            "train_seconds": selected_eval["train_seconds"],
            "selection_reason": selection_reason,
            "rejected_model": rejected_name,
            "rejection_reason": rejection_reason,
            "split_manifest_dir": str((PROCESSED_DATA_DIR / "splits").relative_to(PROJECT_ROOT)),
            "training_date_utc": datetime.now(timezone.utc).isoformat(),
            "histories": {
                "baseline_cnn": {k: v for k, v in cnn_history.items() if k != "config"},
                "transfer": merged_transfer_history,
            },
            "comparison": comparison_df.to_dict(orient="records"),
            "cnn_metrics": cnn_eval["metrics"],
            "transfer_metrics": transfer_eval["metrics"],
            "cnn_classification_report": cnn_eval["classification_report"],
            "transfer_classification_report": transfer_eval["classification_report"],
            "cnn_confusion_matrix": cnn_eval["confusion_matrix"],
            "transfer_confusion_matrix": transfer_eval["confusion_matrix"],
        },
    )

    summary = {
        "selected_model": selected_name,
        "metrics": selected_eval["metrics"],
        "comparison": comparison_df.to_dict(orient="records"),
        "model_path": str(model_path.relative_to(PROJECT_ROOT)),
        "metadata_path": str(metadata_path.relative_to(PROJECT_ROOT)),
    }
    (METRICS_DIR / "e2e_phase3_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    print("Phase 3 training complete.")


if __name__ == "__main__":
    main()
