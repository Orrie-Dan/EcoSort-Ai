"""Generate notebooks/01_data_exploration.ipynb for EcoSort AI Phase 1 EDA."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = ROOT / "notebooks" / "01_data_exploration.ipynb"

# Code cells use ''' so they may contain """ docstrings.
CELLS: list[tuple[str, str]] = [
    (
        "md",
        """
# EcoSort AI
## Notebook 01 — Data Understanding & Exploratory Data Analysis

| | |
|---|---|
| **Project** | EcoSort AI |
| **Notebook** | `01_data_exploration.ipynb` |
| **Author** | *[Author Name]* |
| **Date** | 22 July 2026 |
| **Phase** | Data Understanding (pre-modelling) |

### Objective

Establish a rigorous, evidence-based understanding of the raw waste-image corpus **before** any preprocessing, augmentation, or model training. This notebook answers:

> **Do we fully understand our data before attempting to build a machine learning model?**
""".strip(),
    ),
    (
        "md",
        """
## 1. Project Introduction

### 1.1 What is EcoSort AI?

EcoSort AI is an end-to-end **image classification** system that assigns a waste item photographed by a user or operator to an operational category (for example Recyclable, Organic, Hazardous, or Non-Recyclable). The intended production architecture includes a TensorFlow classifier, a FastAPI inference service, a React client, retraining workflows, monitoring, and cloud deployment.

### 1.2 Business problem

Incorrect waste sorting increases landfill load, contaminates recycling streams, and raises municipal processing cost. Manual sorting does not scale. An automated vision system can provide consistent first-pass labels for households, smart bins, and material-recovery facilities—provided the training data is representative and trustworthy.

### 1.3 Why waste classification matters

- **Environmental impact** — better diversion from landfill and lower contamination of recyclables.
- **Operational efficiency** — faster triage with fewer human-hours per tonne.
- **Safety** — earlier identification of hazardous materials reduces handling risk.
- **Productisation** — a cloud API enables continuous prediction, monitoring, and retraining.

### 1.4 Why data understanding comes first

In a disciplined ML lifecycle, modelling is downstream of data contracts. Skipping exploratory analysis typically causes silent failure modes: class imbalance bias, resolution mismatch with transfer-learning backbones, corrupted samples that crash training, and taxonomy drift between business labels and folder names. This notebook documents the raw dataset so subsequent preprocessing decisions are justified—not guessed.

### 1.5 Notebook objectives

1. Locate and validate the raw dataset under the project data root.
2. Inventory classes, counts, and relative frequencies.
3. Visualise class balance and inspect representative samples.
4. Profile image geometry, colour mode, and file format.
5. Detect corrupted, empty, or unsupported files.
6. Synthesise engineering insights and a **proposed** preprocessing strategy for the next notebook—without applying that strategy here.
""".strip(),
    ),
    (
        "md",
        """
## 2. Import Required Libraries

Exploration-only dependencies are imported below. Training frameworks (TensorFlow / Keras) are intentionally excluded so this notebook remains focused on data understanding.
""".strip(),
    ),
    (
        "code",
        r'''
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from PIL import Image, UnidentifiedImageError
from tqdm.auto import tqdm

# Make the project package importable when the kernel CWD is notebooks/
PROJECT_ROOT = Path.cwd().resolve()
if PROJECT_ROOT.name == "notebooks":
    PROJECT_ROOT = PROJECT_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import FIGURES_DIR, RAW_DATA_DIR, get_settings

settings = get_settings()
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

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
print(f"Raw data dir : {RAW_DATA_DIR}")
print(f"Configured classes (product taxonomy): {settings.class_name_list()}")
'''.strip(),
    ),
    (
        "md",
        """
## 3. Locate and Validate Dataset

The raw corpus is expected under `data/raw/`. Real-world archives often nest class folders one level deeper (for example `data/raw/<dataset_name>/<class>/*.jpg`). The helpers below:

1. Discover directories that directly contain image files (class folders).
2. Ignore OS / VCS artefacts (`.git`, `__MACOSX`, hidden folders).
3. Fail loudly with actionable messages if the tree is empty or incomplete.
""".strip(),
    ),
    (
        "code",
        r'''
SUPPORTED_EXTENSIONS: set[str] = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".gif"}
IGNORE_DIR_NAMES: set[str] = {".git", "__macosx", ".ipynb_checkpoints", ".ds_store"}


def is_ignored_dir(path: Path) -> bool:
    """Return True for directories that should not be treated as class folders."""
    return path.name.lower() in IGNORE_DIR_NAMES or path.name.startswith(".")


def iter_image_files(directory: Path) -> list[Path]:
    """Return image files directly inside ``directory`` (non-recursive)."""
    if not directory.is_dir():
        return []
    return sorted(
        [
            path
            for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
        ]
    )


def discover_class_directories(raw_root: Path) -> tuple[Path, list[Path]]:
    """Locate class folders that contain images under ``raw_root``.

    Returns:
        A tuple of (dataset_root, class_directories).
    """
    if not raw_root.exists():
        raise FileNotFoundError(
            f"Raw data directory not found: {raw_root}. "
            "Place the dataset under data/raw/ before running this notebook."
        )
    if not raw_root.is_dir():
        raise NotADirectoryError(f"Expected a directory at {raw_root}")

    class_dirs = [
        path
        for path in sorted(raw_root.rglob("*"))
        if path.is_dir() and not is_ignored_dir(path) and iter_image_files(path)
    ]

    if not class_dirs:
        raise FileNotFoundError(
            f"No class folders with images were found under {raw_root}. "
            "Expected a layout such as data/raw/<dataset>/<class>/*.jpg"
        )

    dataset_root = class_dirs[0].parent
    sibling_dirs = [d for d in class_dirs if d.parent == dataset_root]
    if len(sibling_dirs) >= 2:
        class_dirs = sibling_dirs

    return dataset_root, class_dirs


dataset_root, class_directories = discover_class_directories(RAW_DATA_DIR)

print(f"Dataset root     : {dataset_root.relative_to(PROJECT_ROOT)}")
print(f"Class folders    : {len(class_directories)}")
for class_dir in class_directories:
    n_images = len(iter_image_files(class_dir))
    print(f"  • {class_dir.name:<12} → {n_images:>5} images")

if sum(len(iter_image_files(d)) for d in class_directories) == 0:
    raise RuntimeError("Class folders were found but contain zero image files.")
'''.strip(),
    ),
    (
        "md",
        """
## 4. Explore Dataset Structure

We build a tabular inventory of every image path and its class label, then summarise counts and percentages. Percentages are essential: absolute counts alone hide mild imbalance that still biases gradient updates.
""".strip(),
    ),
    (
        "code",
        r'''
def build_image_inventory(
    class_dirs: Iterable[Path],
    project_root: Path,
) -> pd.DataFrame:
    """Create a DataFrame of image paths and class labels."""
    records: list[dict[str, object]] = []
    for class_dir in class_dirs:
        for image_path in iter_image_files(class_dir):
            records.append(
                {
                    "class_name": class_dir.name,
                    "path": str(image_path),
                    "relative_path": str(image_path.relative_to(project_root)),
                    "extension": image_path.suffix.lower(),
                    "file_size_bytes": image_path.stat().st_size,
                }
            )
    inventory = pd.DataFrame.from_records(records)
    if inventory.empty:
        raise RuntimeError("Image inventory is empty after scanning class folders.")
    return inventory.sort_values(["class_name", "relative_path"]).reset_index(drop=True)


inventory_df = build_image_inventory(class_directories, PROJECT_ROOT)

class_summary = (
    inventory_df.groupby("class_name", as_index=False)
    .agg(image_count=("path", "count"), total_bytes=("file_size_bytes", "sum"))
    .sort_values("image_count", ascending=False)
    .reset_index(drop=True)
)
total_images = int(class_summary["image_count"].sum())
class_summary["percentage"] = (class_summary["image_count"] / total_images * 100).round(2)
class_summary["total_mb"] = (class_summary["total_bytes"] / (1024**2)).round(2)

print(f"Number of classes : {class_summary.shape[0]}")
print(f"Class names       : {class_summary['class_name'].tolist()}")
print(f"Total images      : {total_images:,}")
print()
display(class_summary[["class_name", "image_count", "percentage", "total_mb"]])
'''.strip(),
    ),
    (
        "md",
        """
### Observations — dataset structure

- The corpus is organised as **one folder per material class**, which is the preferred layout for directory-based image loaders.
- Class names reflect a **material taxonomy** (for example cardboard, glass, metal, paper, plastic, trash) rather than the product-facing EcoSort labels (Recyclable / Organic / Hazardous / Non-Recyclable). Mapping materials → business categories is a labelling / ontology decision for a later phase; for exploration we analyse the folders as they exist.
- Absolute counts and percentages in the table above are the baseline for imbalance diagnostics in the next section.
""".strip(),
    ),
    (
        "md",
        """
## 5. Visualize Class Distribution

A bar chart makes minority and majority classes obvious at a glance. We annotate each bar with its count so the figure is self-contained in reports and presentations.
""".strip(),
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
        f"{int(count):,}  ({pct:.1f}%)",
        va="center",
        fontsize=10,
    )

ax.set_xlim(0, max_count * 1.22)
fig.tight_layout()
distribution_fig_path = FIGURES_DIR / "01_class_distribution.png"
fig.savefig(distribution_fig_path, dpi=150, bbox_inches="tight")
plt.show()
print(f"Saved figure → {distribution_fig_path.relative_to(PROJECT_ROOT)}")

imbalance_ratio = class_summary["image_count"].max() / class_summary["image_count"].min()
print(f"Max/min class imbalance ratio: {imbalance_ratio:.2f}×")
'''.strip(),
    ),
    (
        "md",
        """
### Interpretation — class balance

- If the max/min ratio is close to **1×**, the dataset is approximately balanced and standard cross-entropy is usually adequate.
- Ratios above roughly **2–3×** indicate meaningful imbalance: majority classes can dominate the loss, and minority-class recall often suffers.
- For EcoSort, imbalance has operational cost—missing a hazardous or rare stream is worse than over-predicting a frequent recyclable. Mitigation options for later phases include stratified splits, class weights, oversampling / augmentation of minority classes, and threshold tuning—not equalising folders blindly.
""".strip(),
    ),
    (
        "md",
        """
## 6. Display Sample Images

Visual inspection remains the fastest way to catch labelling errors, near-duplicates, watermarked stock photos, and domain shift (studio shots vs. bin-cam images). We draw a fixed random sample per class with a shared seed for reproducibility.
""".strip(),
    ),
    (
        "code",
        r'''
def show_class_samples(
    inventory: pd.DataFrame,
    samples_per_class: int = 4,
    seed: int = 42,
) -> None:
    """Display a grid of sample images for every class."""
    rng = np.random.default_rng(seed)
    class_names = sorted(inventory["class_name"].unique())
    n_classes = len(class_names)

    fig, axes = plt.subplots(
        n_classes,
        samples_per_class,
        figsize=(samples_per_class * 2.6, n_classes * 2.4),
    )
    if n_classes == 1:
        axes = np.array([axes])

    for row_idx, class_name in enumerate(class_names):
        class_paths = inventory.loc[inventory["class_name"] == class_name, "path"].tolist()
        chosen_idx = rng.choice(
            len(class_paths),
            size=min(samples_per_class, len(class_paths)),
            replace=False,
        )
        chosen_paths = [class_paths[i] for i in chosen_idx]

        for col_idx in range(samples_per_class):
            ax = axes[row_idx, col_idx]
            ax.set_xticks([])
            ax.set_yticks([])
            if col_idx >= len(chosen_paths):
                ax.axis("off")
                continue
            image_path = Path(chosen_paths[col_idx])
            try:
                with Image.open(image_path) as image:
                    ax.imshow(image.convert("RGB"))
            except (UnidentifiedImageError, OSError) as exc:
                ax.text(0.5, 0.5, f"Unreadable\n{exc}", ha="center", va="center", fontsize=8)
                ax.set_facecolor("#f0d0d0")
            if col_idx == 0:
                ax.set_ylabel(class_name, rotation=90, size=11)
            ax.set_title(image_path.name, fontsize=8)

    fig.suptitle("Representative Samples by Class", fontsize=14, y=1.01)
    fig.tight_layout()
    samples_fig_path = FIGURES_DIR / "01_class_samples.png"
    fig.savefig(samples_fig_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Saved figure → {samples_fig_path.relative_to(PROJECT_ROOT)}")


show_class_samples(inventory_df, samples_per_class=4, seed=settings.seed)
'''.strip(),
    ),
    (
        "md",
        """
### Interpretation — visual diversity

When reviewing the grid, note:

- **Object variability** — crushed vs. intact items, partial occlusion, brand packaging differences.
- **Viewpoints** — top-down vs. angled shots change silhouette cues the model must learn.
- **Backgrounds** — plain studio backdrops versus cluttered real-world scenes affect how well ImageNet-pretrained features transfer.
- **Lighting** — shadows, specular highlights on glass/metal, and underexposure are common failure modes for colour-based cues.
- **Intra-class ambiguity** — paper vs. cardboard, or clear plastic vs. glass, often share edges and textures; expect confusion-matrix off-diagonals between those pairs later.
""".strip(),
    ),
    (
        "md",
        """
## 7. Image Metadata Analysis

Transfer-learning backbones (MobileNet, EfficientNet, ResNet) expect a fixed square input (commonly 224×224). Profiling native width, height, aspect ratio, format, and colour mode tells us whether aggressive resizing / letterboxing will distort objects and whether grayscale or exotic formats need special handling.
""".strip(),
    ),
    (
        "code",
        r'''
def extract_image_metadata(image_path: Path) -> dict[str, object]:
    """Read geometry and format metadata for a single image."""
    with Image.open(image_path) as image:
        width, height = image.size
        return {
            "path": str(image_path),
            "width": int(width),
            "height": int(height),
            "aspect_ratio": float(width / height) if height else np.nan,
            "format": image.format or image_path.suffix.lower().lstrip("."),
            "mode": image.mode,
            "is_rgb": image.mode in {"RGB", "RGBA"},
            "is_grayscale": image.mode in {"L", "LA", "1"},
        }


metadata_rows: list[dict[str, object]] = []
metadata_errors: list[dict[str, str]] = []

for row in tqdm(
    inventory_df.itertuples(index=False),
    total=len(inventory_df),
    desc="Scanning image metadata",
):
    image_path = Path(row.path)
    try:
        meta = extract_image_metadata(image_path)
        meta["class_name"] = row.class_name
        metadata_rows.append(meta)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        metadata_errors.append({"path": row.path, "error": str(exc)})

metadata_df = pd.DataFrame(metadata_rows)
print(f"Metadata extracted for {len(metadata_df):,} / {len(inventory_df):,} images")
if metadata_errors:
    print(f"Metadata failures   : {len(metadata_errors)}")

display(metadata_df[["width", "height", "aspect_ratio"]].describe().round(3))

format_counts = (
    metadata_df["format"].value_counts(dropna=False).rename_axis("format").reset_index(name="count")
)
mode_counts = (
    metadata_df["mode"].value_counts(dropna=False).rename_axis("mode").reset_index(name="count")
)
print("\nFile formats:")
display(format_counts)
print("Colour modes:")
display(mode_counts)
print(
    f"RGB / RGBA share : {metadata_df['is_rgb'].mean() * 100:.2f}% | "
    f"Grayscale share : {metadata_df['is_grayscale'].mean() * 100:.2f}%"
)
'''.strip(),
    ),
    (
        "code",
        r'''
fig, axes = plt.subplots(1, 3, figsize=(14, 4))

axes[0].hist(metadata_df["width"], bins=30, color="#2f6f4e", edgecolor="white")
axes[0].set_title("Image Width Distribution")
axes[0].set_xlabel("Width (px)")
axes[0].set_ylabel("Frequency")

axes[1].hist(metadata_df["height"], bins=30, color="#3d7ea6", edgecolor="white")
axes[1].set_title("Image Height Distribution")
axes[1].set_xlabel("Height (px)")

axes[2].hist(metadata_df["aspect_ratio"].dropna(), bins=30, color="#b8612b", edgecolor="white")
axes[2].axvline(1.0, color="black", linestyle="--", linewidth=1, label="1:1 square")
axes[2].set_title("Aspect Ratio Distribution")
axes[2].set_xlabel("Width / Height")
axes[2].legend(frameon=False)

fig.suptitle("Raw Image Geometry Profile", fontsize=14)
fig.tight_layout()
geometry_fig_path = FIGURES_DIR / "01_image_geometry.png"
fig.savefig(geometry_fig_path, dpi=150, bbox_inches="tight")
plt.show()
print(f"Saved figure → {geometry_fig_path.relative_to(PROJECT_ROOT)}")

unique_sizes = metadata_df.groupby(["width", "height"]).size().sort_values(ascending=False)
print("Top resolution combinations:")
display(unique_sizes.head(10).rename("count").reset_index())
'''.strip(),
    ),
    (
        "md",
        """
### Interpretation — metadata

- **Consistent resolutions** simplify batching; highly variable sizes increase the value of a standardised resize / crop pipeline.
- **Non-square aspect ratios** are expected for photos. Square resize without preserving aspect ratio can squash objects; letterbox / center-crop policies should be chosen deliberately in preprocessing.
- **Format & mode** — JPEG/RGB is the common happy path for CNN training. Grayscale or palette images should be converted to RGB so channel depth matches pretrained backbones.
- Compare the dominant native size against the configured training size (`settings.image_size`, typically 224). Large downscaling is normal; extreme upscaling of tiny images can introduce artefacts and should be flagged.
""".strip(),
    ),
    (
        "md",
        """
## 8. Dataset Quality Assessment

Training jobs often fail late on a single truncated JPEG. We proactively scan for empty files, unreadable bytes, unsupported extensions mixed into class folders, and decode errors—logging every failure instead of swallowing exceptions.
""".strip(),
    ),
    (
        "code",
        r'''
@dataclass
class QualityIssue:
    path: str
    class_name: str
    issue_type: str
    detail: str


def assess_dataset_quality(inventory: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float | int]]:
    """Inspect every inventoried file for integrity problems."""
    issues: list[QualityIssue] = []
    supported_ok = 0

    for row in tqdm(inventory.itertuples(index=False), total=len(inventory), desc="Quality scan"):
        image_path = Path(row.path)
        class_name = row.class_name

        if not image_path.exists():
            issues.append(QualityIssue(str(image_path), class_name, "missing_file", "Path no longer exists"))
            continue

        size_bytes = image_path.stat().st_size
        if size_bytes == 0:
            issues.append(QualityIssue(str(image_path), class_name, "empty_file", "0-byte file"))
            continue

        if image_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            issues.append(
                QualityIssue(
                    str(image_path),
                    class_name,
                    "unsupported_format",
                    f"Extension {image_path.suffix}",
                )
            )
            continue

        try:
            with Image.open(image_path) as image:
                image.verify()
            with Image.open(image_path) as image:
                image.load()
            supported_ok += 1
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            issues.append(
                QualityIssue(str(image_path), class_name, "corrupted_or_unreadable", str(exc))
            )

    issue_df = pd.DataFrame([issue.__dict__ for issue in issues])
    report: dict[str, float | int] = {
        "images_scanned": len(inventory),
        "readable_images": supported_ok,
        "issue_count": len(issue_df),
        "issue_rate_pct": round(len(issue_df) / max(len(inventory), 1) * 100, 3),
    }
    return issue_df, report


quality_issues_df, quality_report = assess_dataset_quality(inventory_df)

print("Quality assessment summary")
for key, value in quality_report.items():
    print(f"  {key:>18}: {value}")

if quality_issues_df.empty:
    print("\nNo corrupted, empty, missing, or unsupported files were detected.")
else:
    print("\nIssues grouped by type:")
    display(
        quality_issues_df["issue_type"]
        .value_counts()
        .rename_axis("issue_type")
        .reset_index(name="count")
    )
    print("Sample of flagged files:")
    display(quality_issues_df.head(20))
    quality_path = FIGURES_DIR.parent / "metrics" / "01_data_quality_issues.csv"
    quality_path.parent.mkdir(parents=True, exist_ok=True)
    quality_issues_df.to_csv(quality_path, index=False)
    print(f"Full issue list saved → {quality_path.relative_to(PROJECT_ROOT)}")
'''.strip(),
    ),
    (
        "md",
        """
### Interpretation — data quality

- A **zero-issue** scan means the raw archive is decode-clean and safe to feed into preprocessing.
- Any corrupted or empty files should be quarantined (moved out of `data/raw`) before training so DataLoader workers do not crash mid-epoch.
- Unsupported formats should either be converted (for example HEIC → JPEG) or excluded with an explicit allow-list—the same list used by the future API upload validator.
""".strip(),
    ),
    (
        "md",
        """
## 9. Exploratory Insights

The following conclusions are grounded in the measurements above and are intended to guide—not replace—the preprocessing notebook.
""".strip(),
    ),
    (
        "code",
        r'''
insights = {
    "n_classes": int(class_summary.shape[0]),
    "total_images": total_images,
    "min_class_count": int(class_summary["image_count"].min()),
    "max_class_count": int(class_summary["image_count"].max()),
    "imbalance_ratio_max_min": float(
        class_summary["image_count"].max() / class_summary["image_count"].min()
    ),
    "median_width": float(metadata_df["width"].median()) if not metadata_df.empty else None,
    "median_height": float(metadata_df["height"].median()) if not metadata_df.empty else None,
    "median_aspect_ratio": (
        float(metadata_df["aspect_ratio"].median()) if not metadata_df.empty else None
    ),
    "unique_resolutions": (
        int(metadata_df.groupby(["width", "height"]).ngroups) if not metadata_df.empty else 0
    ),
    "rgb_share_pct": float(metadata_df["is_rgb"].mean() * 100) if not metadata_df.empty else None,
    "quality_issue_count": int(quality_report["issue_count"]),
    "configured_model_image_size": settings.image_size,
    "product_taxonomy": settings.class_name_list(),
    "dataset_taxonomy": class_summary["class_name"].tolist(),
}

insights_df = pd.Series(insights, name="value").to_frame()
display(insights_df)

balance_status = (
    "approximately balanced"
    if insights["imbalance_ratio_max_min"] < 1.5
    else "moderately imbalanced"
    if insights["imbalance_ratio_max_min"] < 3.0
    else "strongly imbalanced"
)
print(
    f"Balance assessment: {balance_status} "
    f"(max/min = {insights['imbalance_ratio_max_min']:.2f}×)"
)
'''.strip(),
    ),
    (
        "md",
        """
### Engineering discussion

1. **Balance** — Use the measured max/min ratio to decide whether class weights or minority-focused augmentation are mandatory. Strong imbalance without mitigation typically inflates accuracy while harming minority recall.
2. **Resizing** — Native dimensions differ from the configured training size. A deterministic resize (and optionally center-crop / letterbox) is required so batches share a common tensor shape.
3. **Augmentation** — Visual diversity already exists, but geometric and photometric augmentation (flips, mild rotation, colour jitter, controlled blur) will still help generalise to phone-camera uploads in production—especially for minority classes.
4. **Dimension consistency** — If few unique resolutions dominate, the dataset may come from a single capture pipeline (lower domain diversity). If many resolutions appear, preprocessing must be resolution-agnostic.
5. **Quality** — Clean decode rates reduce training risk. Persist any issue CSV and exclude those paths in the next phase.
6. **Taxonomy gap** — Folder labels (materials) are not identical to EcoSort product classes. Before supervised training against Recyclable / Organic / Hazardous / Non-Recyclable, either remap labels with a documented ontology or train on the material taxonomy and map predictions at the API boundary. This is a product decision with modelling consequences.
7. **Likely model challenges** — Fine-grained confusion among paper/cardboard and glass/plastic; minority `trash`-like classes under-represented; domain shift from curated photos to messy real-world bin images.
""".strip(),
    ),
    (
        "md",
        """
## 10. Proposed Preprocessing Strategy

**No preprocessing is applied in this notebook.** The plan below is the recommended contract for `02_preprocessing.ipynb`.

| Step | Proposal | Rationale |
|---|---|---|
| **Resize** | Scale to `settings.image_size` (default 224×224) with an explicit crop or letterbox policy | Matches common ImageNet-pretrained backbones and fixed tensor shapes for batching |
| **Colour conversion** | Force RGB | Guarantees 3-channel input for transfer-learning models |
| **Normalization** | Per-backbone mean/std (ImageNet stats for transfer learning) or scale to `[0, 1]` / `[-1, 1]` | Stabilises optimisation; must match the preprocessing used at inference time |
| **Train / validation / test split** | Stratified split (e.g. 70 / 15 / 15) by class | Preserves class proportions; keeps a locked test set for final reporting |
| **Augmentation (train only)** | Horizontal flip, small rotation, colour jitter, mild affine; stronger policies for minority classes | Improves robustness to phone-camera variance without leaking into val/test |
| **Transfer-learning compatibility** | Prefer the exact preprocess function of the chosen Keras application (e.g. `mobilenet_v2.preprocess_input`) | Prevents train/serve skew—the most common production CV bug |
| **Quality filter** | Drop paths listed in the quality-issue report | Avoids runtime decode failures during training |
| **Persistence** | Write processed tensors or image folders under `data/processed/` plus a split manifest | Makes training reproducible and auditable |

Inference-time preprocessing must be a pure subset of the training pipeline (resize + colour + normalize)—never train-time augmentation.
""".strip(),
    ),
    (
        "md",
        """
## 11. Conclusion

### Dataset quality

This exploratory pass confirms whether the raw waste-image corpus is structurally sound: class folders resolve correctly, images decode, and geometry/format profiles are known. Class balance and taxonomy alignment with EcoSort’s product labels are the primary strategic findings for modelling.

### Readiness for preprocessing

The dataset is **ready for the preprocessing phase** once any flagged corrupt files are quarantined and a label ontology (material folders ↔ product categories) is agreed. No further mystery remains about *where* the data lives or *how many* samples each class contributes.

### Recommendations before model development

1. Freeze a stratified train/validation/test split and never tune on the test set.
2. Implement resize + RGB + backbone-specific normalisation as a shared library function used by training **and** the FastAPI predictor.
3. Address imbalance explicitly (weights and/or targeted augmentation).
4. Document the label mapping between dataset folders and EcoSort API response classes.
5. Proceed to `02_preprocessing.ipynb`—still without training a production model until evaluation criteria are defined.

---

*End of Notebook 01 — Data Understanding & Exploratory Data Analysis*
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
        if kind == "md":
            nb.cells.append(new_markdown_cell(source))
        else:
            nb.cells.append(new_code_cell(source))

    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, NOTEBOOK_PATH)
    print(f"Wrote {NOTEBOOK_PATH}")
    print(f"Cells: {len(nb.cells)}")


if __name__ == "__main__":
    main()
