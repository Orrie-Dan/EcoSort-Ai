"""Append Phase 3 model-development sections to the end-to-end notebook."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf
from nbformat.v4 import new_code_cell, new_markdown_cell

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = ROOT / "notebooks" / "ecosort_ai_end_to_end_ml_pipeline.ipynb"

NEW_CELLS: list[tuple[str, str]] = [
    (
        "md",
        """
## 10. Baseline CNN Model

### Why a baseline CNN?

A from-scratch CNN establishes a **performance floor** and confirms that labels are learnable with the prepared tensors. If a small custom network cannot beat chance by a meaningful margin, the issue is likely data or labelling—not architecture. Transfer learning is then judged against this baseline, not against an abstract accuracy target.

Architecture (see `src.training.cnn_model.build_cnn_model`):

- Conv → BatchNorm → Pool blocks with increasing filters (32 → 64 → 128 → 256)
- Global average pooling + dropout + dense head
- Softmax over **dynamic** `num_classes`
- Compiled with Adam + categorical cross-entropy + accuracy
""".strip(),
    ),
    (
        "code",
        r'''
import time
from datetime import datetime, timezone

import tensorflow as tf
from tensorflow import keras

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

keras.utils.set_random_seed(settings.seed)

# Reload frozen split manifests (reproducible; no reshuffle)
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
    epochs=8,
    batch_size=32,
    learning_rate=1e-3,
    seed=settings.seed,
    early_stopping_patience=3,
    reduce_lr_patience=2,
    use_augmentation=True,
)

sequences = make_sequences(
    train_df,
    val_df,
    test_df,
    class_names,
    preprocess_config,
    cnn_train_config,
    augmentation_config=aug_config,
)

print(f"TensorFlow {tf.__version__} | classes={class_names}")
print(f"Train/val/test sizes: {len(train_df)} / {len(val_df)} / {len(test_df)}")
print(cnn_model := build_cnn_model(num_classes=num_classes, input_shape=input_shape))
compile_model(cnn_model, learning_rate=cnn_train_config.learning_rate)
cnn_model.summary()
'''.strip(),
    ),
    (
        "code",
        r'''
cnn_checkpoint = PROJECT_ROOT / "models" / "checkpoints" / "baseline_cnn_best.keras"
cnn_model, cnn_history, cnn_train_seconds = train_model(
    cnn_model,
    sequences["train"],
    sequences["val"],
    config=cnn_train_config,
    checkpoint_path=cnn_checkpoint,
    verbose=1,
)
print(f"Baseline CNN training time: {cnn_train_seconds/60:.1f} min")

fig = plot_training_history(
    cnn_history,
    title="Baseline CNN",
    output_path=FIGURES_DIR / "e2e_baseline_cnn_history.png",
)
plt.show()
'''.strip(),
    ),
    (
        "md",
        """
### Interpretation — baseline CNN training curves

- **Healthy learning** shows rising train/val accuracy and falling loss that plateau together.
- **Overfitting** appears when train accuracy keeps climbing while val accuracy stalls or val loss rises.
- **Underfitting** appears when both train and val accuracy remain low / loss stays high.

EarlyStopping restores the best validation weights so the reported model is not necessarily the final epoch.
""".strip(),
    ),
    (
        "md",
        """
## 11. Transfer Learning Model

### Why EfficientNetB0?

EfficientNetB0 provides strong ImageNet features at modest parameter count—suitable for a few-thousand-image waste corpus and for later API deployment on CPU/GPU. We:

1. Freeze the backbone and train a custom head (feature extraction).
2. Optionally **fine-tune** the top backbone blocks at a lower learning rate so high-level filters adapt to waste textures without erasing low-level edge detectors.
""".strip(),
    ),
    (
        "code",
        r'''
transfer_train_config = TrainConfig(
    epochs=5,
    batch_size=32,
    learning_rate=1e-3,
    seed=settings.seed,
    early_stopping_patience=3,
    reduce_lr_patience=2,
    use_augmentation=True,
)

# Rebuild sequences with the transfer config (same splits; may share aug settings)
transfer_sequences = make_sequences(
    train_df,
    val_df,
    test_df,
    class_names,
    preprocess_config,
    transfer_train_config,
    augmentation_config=aug_config,
)

transfer_model = build_transfer_model(
    num_classes=num_classes,
    input_shape=input_shape,
    trainable_base=False,
)
compile_model(transfer_model, learning_rate=transfer_train_config.learning_rate)
print(transfer_model.summary())

transfer_checkpoint = PROJECT_ROOT / "models" / "checkpoints" / "efficientnet_b0_best.keras"
transfer_model, transfer_history, transfer_head_seconds = train_model(
    transfer_model,
    transfer_sequences["train"],
    transfer_sequences["val"],
    config=transfer_train_config,
    checkpoint_path=transfer_checkpoint,
    verbose=1,
)
print(f"Transfer (frozen backbone) training time: {transfer_head_seconds/60:.1f} min")
'''.strip(),
    ),
    (
        "code",
        r'''
# Fine-tuning stage: unfreeze top backbone layers at a lower LR
finetune_layers = unfreeze_top_layers(transfer_model, n_layers=30)
finetune_config = TrainConfig(
    epochs=4,
    batch_size=32,
    learning_rate=1e-5,
    seed=settings.seed,
    early_stopping_patience=2,
    reduce_lr_patience=1,
    use_augmentation=True,
)
compile_model(transfer_model, learning_rate=finetune_config.learning_rate)
print(f"Unfroze last {finetune_layers} backbone layers for fine-tuning")

transfer_model, finetune_history, transfer_ft_seconds = train_model(
    transfer_model,
    transfer_sequences["train"],
    transfer_sequences["val"],
    config=finetune_config,
    checkpoint_path=transfer_checkpoint,
    verbose=1,
)

# Merge histories for plotting
merged_transfer_history = {
    "accuracy": transfer_history.get("accuracy", []) + finetune_history.get("accuracy", []),
    "val_accuracy": transfer_history.get("val_accuracy", []) + finetune_history.get("val_accuracy", []),
    "loss": transfer_history.get("loss", []) + finetune_history.get("loss", []),
    "val_loss": transfer_history.get("val_loss", []) + finetune_history.get("val_loss", []),
}
transfer_train_seconds = transfer_head_seconds + transfer_ft_seconds
print(f"Fine-tune time: {transfer_ft_seconds/60:.1f} min | Total transfer time: {transfer_train_seconds/60:.1f} min")

fig = plot_training_history(
    merged_transfer_history,
    title="EfficientNetB0 (head + fine-tune)",
    output_path=FIGURES_DIR / "e2e_transfer_history.png",
)
plt.show()
'''.strip(),
    ),
    (
        "md",
        """
### Interpretation — transfer learning curves

The first phase should climb quickly: the frozen backbone already extracts useful features, so only the head adapts. Fine-tuning often yields a second, smaller gain if the domain (waste photos) differs from ImageNet. Watch for a val-loss spike after unfreezing—if it appears, the learning rate is too high or too many layers were opened.
""".strip(),
    ),
    (
        "md",
        """
## 12. Model Evaluation

We evaluate **once** on the locked test split. Metrics: accuracy, macro precision/recall/F1 (macro treats each waste class equally—important under imbalance), classification reports, and confusion matrices.
""".strip(),
    ),
    (
        "code",
        r'''
cnn_eval = evaluate_model(cnn_model, sequences["test"], class_names)
transfer_eval = evaluate_model(transfer_model, transfer_sequences["test"], class_names)
cnn_eval["train_seconds"] = cnn_train_seconds
transfer_eval["train_seconds"] = transfer_train_seconds

print("=== Baseline CNN — test metrics ===")
display(pd.Series(cnn_eval["metrics"], name="baseline_cnn").to_frame())
print("Classification report (CNN):")
display(pd.DataFrame(cnn_eval["classification_report"]).T.round(3))

print("=== EfficientNetB0 — test metrics ===")
display(pd.Series(transfer_eval["metrics"], name="efficientnet_b0").to_frame())
print("Classification report (EfficientNetB0):")
display(pd.DataFrame(transfer_eval["classification_report"]).T.round(3))

fig = plot_confusion_matrix(
    cnn_eval["confusion_matrix"],
    class_names,
    title="Baseline CNN — Confusion Matrix (Test)",
    output_path=FIGURES_DIR / "e2e_cnn_confusion_matrix.png",
)
plt.show()

fig = plot_confusion_matrix(
    transfer_eval["confusion_matrix"],
    class_names,
    title="EfficientNetB0 — Confusion Matrix (Test)",
    output_path=FIGURES_DIR / "e2e_transfer_confusion_matrix.png",
)
plt.show()
'''.strip(),
    ),
    (
        "code",
        r'''
def strongest_weakest(report: dict, class_names: list[str]) -> tuple[str, str]:
    f1_by_class = {name: report[name]["f1-score"] for name in class_names}
    strongest = max(f1_by_class, key=f1_by_class.get)
    weakest = min(f1_by_class, key=f1_by_class.get)
    return strongest, weakest


def top_confusions(matrix, class_names: list[str], k: int = 5) -> pd.DataFrame:
    rows = []
    for i, true_name in enumerate(class_names):
        for j, pred_name in enumerate(class_names):
            if i == j:
                continue
            count = matrix[i][j]
            if count > 0:
                rows.append({"true": true_name, "predicted": pred_name, "count": count})
    return pd.DataFrame(rows).sort_values("count", ascending=False).head(k).reset_index(drop=True)


for label, result in [("Baseline CNN", cnn_eval), ("EfficientNetB0", transfer_eval)]:
    strong, weak = strongest_weakest(result["classification_report"], class_names)
    print(f"{label}: strongest F1 → {strong} | weakest F1 → {weak}")
    print(f"{label}: top confusions")
    display(top_confusions(result["confusion_matrix"], class_names))
'''.strip(),
    ),
    (
        "md",
        """
### Interpretation — evaluation

Macro-F1 is the primary selection metric here because minority classes (e.g. `trash`) must not be ignored. Confusion matrices typically highlight material lookalikes—paper↔cardboard, glass↔plastic—which matches the EDA visual review. A model that wins accuracy solely by collapsing minority classes is **not** production-ready for EcoSort.
""".strip(),
    ),
    (
        "md",
        """
## 13. Model Comparison

Side-by-side metrics plus training cost and deployment complexity.
""".strip(),
    ),
    (
        "code",
        r'''
comparison_df = metrics_table(
    {
        "Baseline CNN": cnn_eval,
        "EfficientNetB0": transfer_eval,
    }
)
comparison_df["Params"] = [cnn_model.count_params(), transfer_model.count_params()]
comparison_df["Complexity"] = ["Low (custom CNN)", "Medium (EfficientNetB0 + head)"]
comparison_df["Deploy fit"] = [
    "Smaller artifact; weaker accuracy expected",
    "Stronger accuracy; larger download & latency",
]
display(comparison_df.round(4))

comparison_path = METRICS_DIR / "e2e_model_comparison.csv"
comparison_df.to_csv(comparison_path, index=False)
print(f"Saved → {comparison_path.relative_to(PROJECT_ROOT)}")

fig, ax = plt.subplots(figsize=(8, 4))
plot_df = comparison_df.set_index("Model")[["Accuracy", "Precision", "Recall", "F1"]]
plot_df.plot(kind="bar", ax=ax, color=["#2f6f4e", "#3d7ea6", "#b8612b", "#6b4f9a"], edgecolor="white")
ax.set_ylim(0, 1.05)
ax.set_ylabel("Score")
ax.set_title("Test-set Metric Comparison")
ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.15))
ax.tick_params(axis="x", rotation=0)
fig.tight_layout()
fig.savefig(FIGURES_DIR / "e2e_model_comparison.png", dpi=150, bbox_inches="tight")
plt.show()
'''.strip(),
    ),
    (
        "md",
        """
### Interpretation — comparison

Prefer the model with better **macro-F1** and stable confusion patterns, unless latency/size constraints dominate. Training time on CPU is informative for iteration speed but secondary to test quality for the first production candidate.
""".strip(),
    ),
    (
        "md",
        """
## 14. Final Model Selection

Select the production candidate from evidence above, persist the `.keras` artifact, and write metadata for the API/retraining phases.
""".strip(),
    ),
    (
        "code",
        r'''
# Evidence-based selection: higher macro-F1 wins; ties broken by accuracy then speed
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
        "EfficientNetB0 achieved equal or better macro-F1 / accuracy on the locked test set, "
        "leveraging ImageNet features that generalise better on a mid-sized waste corpus."
    )
    rejection_reason = (
        "The baseline CNN is simpler and cheaper to train, but its test macro-F1/accuracy "
        "did not match the transfer model under the same split and preprocessing contract."
    )
else:
    selected_name = "Baseline CNN"
    selected_model = cnn_model
    selected_eval = cnn_eval
    rejected_name = "EfficientNetB0"
    selection_reason = (
        "The baseline CNN matched or exceeded EfficientNetB0 on macro-F1 for this dataset "
        "while remaining smaller and faster to train—preferable for constrained deployment."
    )
    rejection_reason = (
        "EfficientNetB0 did not deliver a clear quality gain justifying its larger footprint "
        "on this split; revisit after more data or longer fine-tuning."
    )

print(f"Selected production model: {selected_name}")
print(f"Reason: {selection_reason}")
print(f"Rejected: {rejected_name} — {rejection_reason}")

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
    },
)

print(f"Saved model → {model_path.relative_to(PROJECT_ROOT)}")
print(f"Saved metadata → {metadata_path.relative_to(PROJECT_ROOT)}")
display(pd.Series(selected_eval["metrics"], name="production_metrics").to_frame())
'''.strip(),
    ),
    (
        "md",
        """
### Selection rationale (engineering)

Production choice maximises **macro-F1** on the untouched test split while documenting cost/complexity tradeoffs. The rejected model remains in checkpoints for ablation and as a fallback if deployment constraints change.

---

## Phase checkpoint — Model development complete

Pipeline so far:

Dataset → Preprocessing → Baseline CNN → Transfer Learning → Evaluation → Comparison → **Production model saved**

Next phases (not in this notebook yet): prediction demos, API, monitoring, retraining, deployment.
""".strip(),
    ),
]


def main() -> None:
    nb = nbf.read(NOTEBOOK_PATH, as_version=4)

    # Avoid duplicating Phase 3 if script is re-run
    already = any(
        "10. Baseline CNN Model" in (cell.source or "")
        for cell in nb.cells
        if cell.cell_type == "markdown"
    )
    if already:
        print("Phase 3 sections already present — skipping append")
        return

    # Soften the old "out of scope" checkpoint wording
    for cell in nb.cells:
        if cell.cell_type == "markdown" and "Phase checkpoint" in (cell.source or ""):
            if "out of scope" in cell.source:
                cell.source = cell.source.replace(
                    "Sections **10–16** (baseline CNN, transfer learning, evaluation, serialisation, predictions) are **out of scope for this phase** and will be added only after data readiness is accepted.",
                    "Data preparation is complete. The following sections continue into **model development**.",
                )

    for kind, source in NEW_CELLS:
        nb.cells.append(new_markdown_cell(source) if kind == "md" else new_code_cell(source))

    nbf.write(nb, NOTEBOOK_PATH)
    print(f"Updated {NOTEBOOK_PATH} → {len(nb.cells)} cells")


if __name__ == "__main__":
    main()
