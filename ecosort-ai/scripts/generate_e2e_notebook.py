"""Generate notebooks/ecosort_ai_end_to_end_ml_pipeline.ipynb (sections 1-9)."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = ROOT / "notebooks" / "ecosort_ai_end_to_end_ml_pipeline.ipynb"

CELLS: list[tuple[str, str]] = [
    (
        "md",
        """
# EcoSort AI — End-to-End Machine Learning Pipeline

| | |
|---|---|
| **Project** | EcoSort AI |
| **Notebook** | `ecosort_ai_end_to_end_ml_pipeline.ipynb` |
| **Author** | *[Author Name]* |
| **Date** | 22 July 2026 |
| **Current phase** | Data understanding & preparation (sections 1–9) |

This notebook is the living engineering record of the EcoSort AI ML lifecycle.  
**Model training, API, and deployment sections are intentionally deferred** until the data pipeline is complete and validated.
""".strip(),
    ),
    (
        "md",
        """
## 1. Introduction

EcoSort AI is an image-based waste classification system designed for production use: prediction via API, ingestion of new labelled samples, retraining, monitoring, and cloud deployment.

This notebook documents decisions in order. Each major section explains **why** the step exists, shows **reusable code** (preferring `src/`), and interprets **what the result implies** for later modelling.
""".strip(),
    ),
    (
        "md",
        """
## 2. Problem Statement

Municipal and commercial waste streams are still sorted largely by hand. Misclassification contaminates recycling, raises processing cost, and can expose workers to hazardous materials.

**ML problem:** given a photograph of a waste item, assign it to the correct category with calibrated confidence so that operators (or automated bins) can act on the prediction.
""".strip(),
    ),
    (
        "md",
        """
## 3. Business Understanding

| Stakeholder need | Modelling implication |
|---|---|
| Consistent first-pass labels | High recall on safety-critical / minority classes matters more than headline accuracy |
| Phone / camera uploads | Training must include realistic photometric & geometric variance |
| Continuous improvement | Splits, preprocessing, and label ontology must be versioned and reproducible |
| API + retraining | Inference preprocessing must match training preprocessing exactly |

Product-facing categories may be Recyclable / Organic / Hazardous / Non-Recyclable. The raw archive used here follows a **material taxonomy** (cardboard, glass, metal, paper, plastic, trash). Mapping materials → product labels remains an explicit later decision; exploration and preparation use the folders as labelled.
""".strip(),
    ),
    (
        "md",
        """
## 4. Dataset Description

Raw images live under `data/raw/` (project-relative via `src.config`). Expected layout:

```text
data/raw/<dataset_name>/<class_name>/*.jpg
```

We discover class folders programmatically so nested archive layouts (e.g. TrashNet `dataset-resized`) work without hardcoded paths.
""".strip(),
    ),
    (
        "md",
        """
## Setup — imports & configuration

Exploration and preparation use NumPy / Pandas / Matplotlib / Pillow. Training frameworks are not imported in this phase.
""".strip(),
    ),
    (
        "code",
        r'''
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from PIL import Image

PROJECT_ROOT = Path.cwd().resolve()
if PROJECT_ROOT.name == "notebooks":
    PROJECT_ROOT = PROJECT_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import FIGURES_DIR, METRICS_DIR, PROCESSED_DATA_DIR, RAW_DATA_DIR, get_settings
from src.preprocessing import (
    AugmentationConfig,
    PreprocessConfig,
    SplitConfig,
    assess_dataset_quality,
    augment_for_display,
    build_augmentation_pipeline,
    denormalize_for_display,
    filter_readable_inventory,
    load_dataset,
    load_rgb_image,
    preprocess_image,
    save_splits,
    stratified_train_val_test_split,
    summarize_splits,
)

settings = get_settings()
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "#fafafa",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
    }
)

print(f"Project root : {PROJECT_ROOT}")
print(f"Raw data     : {RAW_DATA_DIR}")
print(f"Processed    : {PROCESSED_DATA_DIR}")
print(f"Seed         : {settings.seed}")
print(f"Image size   : {settings.image_size}")
'''.strip(),
    ),
    (
        "md",
        """
## 5. Data Exploration (EDA)

We inventory every image, summarise class counts, visualise balance, and inspect representative samples. This establishes whether modelling is even feasible before we invest in preprocessing.
""".strip(),
    ),
    (
        "code",
        r'''
dataset_root, inventory_df = load_dataset(RAW_DATA_DIR, project_root=PROJECT_ROOT)

class_summary = (
    inventory_df.groupby("class_name", as_index=False)
    .agg(image_count=("path", "count"), total_bytes=("file_size_bytes", "sum"))
    .sort_values("image_count", ascending=False)
    .reset_index(drop=True)
)
total_images = int(class_summary["image_count"].sum())
class_summary["percentage"] = (class_summary["image_count"] / total_images * 100).round(2)

print(f"Dataset root  : {dataset_root.relative_to(PROJECT_ROOT)}")
print(f"Classes       : {class_summary['class_name'].tolist()}")
print(f"Total images  : {total_images:,}")
display(class_summary[["class_name", "image_count", "percentage"]])
'''.strip(),
    ),
    (
        "code",
        r'''
fig, ax = plt.subplots(figsize=(10, 5))
ordered = class_summary.sort_values("image_count", ascending=True)
bars = ax.barh(
    ordered["class_name"],
    ordered["image_count"],
    color="#2f6f4e",
    edgecolor="white",
    height=0.7,
)
ax.set_xlabel("Number of images")
ax.set_ylabel("Class")
ax.set_title("EcoSort AI — Class Distribution (Raw Dataset)")
ax.grid(axis="y", visible=False)
max_count = int(ordered["image_count"].max())
for bar, count, pct in zip(bars, ordered["image_count"], ordered["percentage"]):
    ax.text(
        bar.get_width() + max_count * 0.01,
        bar.get_y() + bar.get_height() / 2,
        f"{int(count):,} ({pct:.1f}%)",
        va="center",
        fontsize=10,
    )
ax.set_xlim(0, max_count * 1.22)
fig.tight_layout()
eda_fig = FIGURES_DIR / "e2e_class_distribution.png"
fig.savefig(eda_fig, dpi=150, bbox_inches="tight")
plt.show()

imbalance_ratio = class_summary["image_count"].max() / class_summary["image_count"].min()
print(f"Saved → {eda_fig.relative_to(PROJECT_ROOT)}")
print(f"Max/min imbalance ratio: {imbalance_ratio:.2f}x")
'''.strip(),
    ),
    (
        "md",
        """
### Interpretation — class distribution

Absolute counts alone are misleading: percentages and the max/min ratio show whether a naive classifier can achieve high accuracy by ignoring minority classes. A large imbalance (especially a thin `trash` or hazardous-like tail) implies we will need **stratified splits**, **class weights**, and/or **targeted augmentation** during training—not equal folder sizes achieved by deleting majority samples.
""".strip(),
    ),
    (
        "code",
        r'''
rng = np.random.default_rng(settings.seed)
class_names = sorted(inventory_df["class_name"].unique())
samples_per_class = 4
fig, axes = plt.subplots(
    len(class_names),
    samples_per_class,
    figsize=(samples_per_class * 2.6, len(class_names) * 2.3),
)
for row_idx, class_name in enumerate(class_names):
    paths = inventory_df.loc[inventory_df["class_name"] == class_name, "path"].tolist()
    chosen = rng.choice(paths, size=min(samples_per_class, len(paths)), replace=False)
    for col_idx in range(samples_per_class):
        ax = axes[row_idx, col_idx]
        ax.set_xticks([])
        ax.set_yticks([])
        if col_idx >= len(chosen):
            ax.axis("off")
            continue
        with Image.open(chosen[col_idx]) as image:
            ax.imshow(image.convert("RGB"))
        if col_idx == 0:
            ax.set_ylabel(class_name, rotation=90, size=11)
        ax.set_title(Path(chosen[col_idx]).name, fontsize=8)
fig.suptitle("Representative Samples by Class", fontsize=14, y=1.01)
fig.tight_layout()
samples_fig = FIGURES_DIR / "e2e_class_samples.png"
fig.savefig(samples_fig, dpi=150, bbox_inches="tight")
plt.show()
print(f"Saved → {samples_fig.relative_to(PROJECT_ROOT)}")
'''.strip(),
    ),
    (
        "md",
        """
### Interpretation — visual diversity

Sample grids reveal viewpoint changes, lighting extremes, and near-confusable pairs (paper vs cardboard, clear plastic vs glass). Those patterns forecast confusion-matrix structure later and justify mild geometric/photometric augmentation rather than exotic transforms that would invent unrealistic waste appearances.
""".strip(),
    ),
    (
        "md",
        """
## 6. Dataset Quality Assessment

### Why data quality matters

Computer vision training assumes every path yields a valid RGB tensor. A single truncated JPEG can crash a multi-hour job; empty files silently shrink a class; unsupported formats break API uploads later if the allow-list is inconsistent.

### How poor-quality images hurt models

- **Corrupted / unreadable files** → runtime exceptions in data loaders.
- **Empty files** → zero useful gradient signal if somehow forced through.
- **Unsupported formats** → train/serve mismatch when production accepts uploads the trainer never saw.

We scan the full inventory using `src.preprocessing.assess_dataset_quality`.
""".strip(),
    ),
    (
        "code",
        r'''
quality_issues_df, quality_report = assess_dataset_quality(inventory_df)

print("Quality assessment summary")
for key, value in quality_report.items():
    print(f"  {key:>18}: {value}")

quality_json_path = METRICS_DIR / "e2e_data_quality_report.json"
quality_json_path.write_text(json.dumps(quality_report, indent=2), encoding="utf-8")

if quality_issues_df.empty:
    print("\nNo corrupted, empty, missing, or unsupported files detected.")
else:
    display(quality_issues_df["issue_type"].value_counts().rename_axis("issue_type").reset_index(name="count"))
    display(quality_issues_df.head(20))
    quality_csv_path = METRICS_DIR / "e2e_data_quality_issues.csv"
    quality_issues_df.to_csv(quality_csv_path, index=False)
    print(f"Issue list → {quality_csv_path.relative_to(PROJECT_ROOT)}")

print(f"Report JSON → {quality_json_path.relative_to(PROJECT_ROOT)}")

clean_inventory_df = filter_readable_inventory(inventory_df, quality_issues_df)
print(f"Clean inventory size: {len(clean_inventory_df):,} / {len(inventory_df):,}")
'''.strip(),
    ),
    (
        "md",
        """
### Interpretation — quality report

A clean scan means the archive is safe to feed into preprocessing and future DataLoaders. Any flagged paths should be quarantined before training. The filtered `clean_inventory_df` is the only table used for splitting so leakage and corrupt samples cannot enter train/val/test manifests.
""".strip(),
    ),
    (
        "md",
        """
## 7. Data Preprocessing

### Why preprocessing exists

CNNs and transfer-learning backbones require **fixed spatial size** and **consistent value scaling**. Raw photos vary in resolution and dynamic range. Without a shared pipeline, training batches are ill-formed and inference diverges from training (train/serve skew).

Logic lives in `src.preprocessing.preprocessing` so the notebook **demonstrates** rather than re-implements the pipeline.

| Transform | Purpose |
|---|---|
| RGB conversion | Guarantee 3 channels for ImageNet-style backbones |
| Resize to `image_size` | Fixed tensor shape for batching |
| Normalisation | Stable optimisation; `imagenet` mode for transfer learning |
""".strip(),
    ),
    (
        "code",
        r'''
preprocess_config = PreprocessConfig(
    image_size=settings.image_size,
    resize_mode="stretch",
    normalize_mode="unit",
)
print("PreprocessConfig:")
display(pd.Series(preprocess_config.to_dict(), name="value").to_frame())

# Before / after examples for one image per class
demo_paths = (
    clean_inventory_df.groupby("class_name", group_keys=False)
    .sample(n=1, random_state=settings.seed)
    .reset_index(drop=True)
)

n = len(demo_paths)
fig, axes = plt.subplots(n, 3, figsize=(9, n * 2.4))
for row_idx, row in demo_paths.iterrows():
    original = load_rgb_image(row["path"])
    processed = preprocess_image(row["path"], preprocess_config)
    display_img = denormalize_for_display(processed, preprocess_config.normalize_mode)

    axes[row_idx, 0].imshow(original)
    axes[row_idx, 0].set_title(f"{row['class_name']} — original")
    axes[row_idx, 0].set_ylabel(f"{original.size[0]}x{original.size[1]}")

    axes[row_idx, 1].imshow(display_img)
    axes[row_idx, 1].set_title(f"resized {preprocess_config.image_size}px")

    # Show per-channel value histogram of normalised tensor
    axes[row_idx, 2].hist(processed.reshape(-1), bins=40, color="#3d7ea6", edgecolor="white")
    axes[row_idx, 2].set_title("normalised values")
    axes[row_idx, 2].set_xlabel("pixel value")

    for col in range(3):
        axes[row_idx, col].set_xticks([])
        if col < 2:
            axes[row_idx, col].set_yticks([])

fig.suptitle("Preprocessing — Before / After", fontsize=14, y=1.01)
fig.tight_layout()
prep_fig = FIGURES_DIR / "e2e_preprocessing_before_after.png"
fig.savefig(prep_fig, dpi=150, bbox_inches="tight")
plt.show()
print(f"Saved → {prep_fig.relative_to(PROJECT_ROOT)}")
print(
    f"Processed tensor shape: {processed.shape}, "
    f"dtype={processed.dtype}, min={processed.min():.3f}, max={processed.max():.3f}"
)
'''.strip(),
    ),
    (
        "md",
        """
### Interpretation — preprocessing

Original photos keep native aspect and resolution; the processed tensors are square, float-scaled, and batch-compatible. Choosing `normalize_mode="unit"` keeps values in `[0, 1]` for a baseline CNN. When we introduce transfer learning, we can switch to `imagenet` (or the exact Keras `preprocess_input` for the chosen backbone) **in this same config object** so training and the future API share one contract.
""".strip(),
    ),
    (
        "md",
        """
## 8. Data Augmentation

### Why augmentation improves generalization

Production images will not match the curated archive: phones tilt, lighting changes, objects sit off-centre. Mild augmentation expands the effective training distribution **without collecting new labels**.

### Why training-only

Validation and test sets estimate real performance. Augmenting them leaks synthetic variance into metrics and makes results optimistic. Augmentation is therefore a **train-split policy**, implemented in `src.preprocessing.augmentation`.
""".strip(),
    ),
    (
        "code",
        r'''
aug_config = build_augmentation_pipeline(
    AugmentationConfig(
        horizontal_flip_prob=0.5,
        rotation_degrees=15.0,
        zoom_range=0.10,
        brightness_range=0.15,
        translate_frac=0.05,
    )
)
print("AugmentationConfig:")
display(pd.Series(aug_config.to_dict(), name="value").to_frame())

sample_row = clean_inventory_df.sample(1, random_state=settings.seed).iloc[0]
original = load_rgb_image(sample_row["path"])
variants = augment_for_display(original, n_variants=5, config=aug_config, seed=settings.seed)

fig, axes = plt.subplots(1, 6, figsize=(14, 3))
axes[0].imshow(original)
axes[0].set_title("Original")
axes[0].axis("off")
for idx, variant in enumerate(variants, start=1):
    axes[idx].imshow(variant)
    axes[idx].set_title(f"Augmented {idx}")
    axes[idx].axis("off")
fig.suptitle(
    f"Augmentation Demo — class: {sample_row['class_name']}",
    fontsize=13,
)
fig.tight_layout()
aug_fig = FIGURES_DIR / "e2e_augmentation_examples.png"
fig.savefig(aug_fig, dpi=150, bbox_inches="tight")
plt.show()
print(f"Saved → {aug_fig.relative_to(PROJECT_ROOT)}")
'''.strip(),
    ),
    (
        "md",
        """
### Interpretation — augmentation

Transforms stay within realistic camera variation: flips, small rotations, mild zoom, brightness jitter, and slight translation. We deliberately avoid heavy distortion that could turn a bottle into an unrecognisable blob or invent textures that never appear in the field. In the training loop (later phase), each epoch will draw fresh stochastic views of training images only.
""".strip(),
    ),
    (
        "md",
        """
## 9. Dataset Splitting

### Chosen ratio

| Split | Ratio | Role |
|---|---|---|
| Training | **70%** | Fit model parameters; apply augmentation |
| Validation | **15%** | Early stopping, hyperparameter selection |
| Testing | **15%** | Locked final estimate — touched once |

70/15/15 is a pragmatic balance for a few-thousand-image corpus: enough validation signal without starving training. Splits are **stratified by class** and seeded (`settings.seed`) for reproducibility. `src.preprocessing.stratified_train_val_test_split` also asserts **no path leakage** and **all classes present** in every split.
""".strip(),
    ),
    (
        "code",
        r'''
split_config = SplitConfig(
    train_ratio=0.70,
    val_ratio=0.15,
    test_ratio=0.15,
    seed=settings.seed,
)

splits = stratified_train_val_test_split(clean_inventory_df, split_config)
split_summary = summarize_splits(splits)
display(split_summary)

print("Split sizes:")
for name, frame in splits.items():
    pct = len(frame) / len(clean_inventory_df) * 100
    print(f"  {name:<5}: {len(frame):>5,} images ({pct:5.1f}%)")

# Explicit leakage & coverage checks (also enforced inside the split helper)
train_paths, val_paths, test_paths = (set(splits[s]["path"]) for s in ("train", "val", "test"))
assert not (train_paths & val_paths), "Leakage: train ∩ val"
assert not (train_paths & test_paths), "Leakage: train ∩ test"
assert not (val_paths & test_paths), "Leakage: val ∩ test"
all_classes = set(clean_inventory_df["class_name"].unique())
for name, frame in splits.items():
    assert set(frame["class_name"].unique()) == all_classes, f"Missing class in {name}"
print("\nLeakage check: PASSED")
print("Class coverage check: PASSED")

split_dir = PROCESSED_DATA_DIR / "splits"
metadata_path = save_splits(
    splits,
    output_dir=split_dir,
    split_config=split_config,
    extra_metadata={
        "dataset_root": str(dataset_root.relative_to(PROJECT_ROOT)),
        "preprocess_config": preprocess_config.to_dict(),
        "augmentation_config": aug_config.to_dict(),
        "quality_report": quality_report,
        "total_clean_images": int(len(clean_inventory_df)),
    },
)
print(f"Manifests written under → {split_dir.relative_to(PROJECT_ROOT)}")
print(f"Metadata → {metadata_path.relative_to(PROJECT_ROOT)}")
'''.strip(),
    ),
    (
        "code",
        r'''
# Visual summary of per-class split composition
plot_df = split_summary.drop(index="__all__")[["train", "val", "test"]]
fig, ax = plt.subplots(figsize=(10, 5))
plot_df.plot(
    kind="bar",
    stacked=True,
    ax=ax,
    color=["#2f6f4e", "#3d7ea6", "#b8612b"],
    edgecolor="white",
)
ax.set_title("Stratified Split Composition by Class")
ax.set_xlabel("Class")
ax.set_ylabel("Number of images")
ax.legend(title="Split", frameon=False)
ax.tick_params(axis="x", rotation=30)
fig.tight_layout()
split_fig = FIGURES_DIR / "e2e_split_composition.png"
fig.savefig(split_fig, dpi=150, bbox_inches="tight")
plt.show()
print(f"Saved → {split_fig.relative_to(PROJECT_ROOT)}")
'''.strip(),
    ),
    (
        "md",
        """
### Interpretation — splits

Stacked bars should mirror the overall class prior in each split. Stratification preserves imbalance (it does not erase it): minority classes remain minority, but they appear in train, val, and test so metrics are comparable. Manifest CSVs under `data/processed/splits/` freeze the contract for future training cells—retraining must reload these files rather than reshuffling ad hoc.
""".strip(),
    ),
    (
        "md",
        """
## Phase checkpoint — Data preparation complete

Sections **10–16** (baseline CNN, transfer learning, evaluation, serialisation, predictions) are **out of scope for this phase** and will be added only after data readiness is accepted.

### Completed in this notebook

1. Business & dataset framing  
2. EDA (inventory, balance, samples)  
3. Quality assessment + clean inventory  
4. Shared preprocessing config & before/after demo (`src.preprocessing`)  
5. Training-only augmentation demo (`src.preprocessing`)  
6. Stratified 70/15/15 splits with leakage checks & persisted manifests  

### Is the dataset ready for model development?

**Yes — conditionally ready.**  
The corpus is decode-clean, preprocessing/augmentation contracts are defined in `src/`, and reproducible stratified splits exist on disk. Before training, agree the label ontology (material folders ↔ product API classes) and plan class-imbalance mitigation. **Do not train until those decisions are logged.**
""".strip(),
    ),
]


def main() -> None:
    nb = new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python", "pygments_lexer": "ipython3"}
    for kind, source in CELLS:
        nb.cells.append(new_markdown_cell(source) if kind == "md" else new_code_cell(source))
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, NOTEBOOK_PATH)
    print(f"Wrote {NOTEBOOK_PATH} ({len(nb.cells)} cells)")


if __name__ == "__main__":
    main()
