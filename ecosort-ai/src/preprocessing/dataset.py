"""Dataset discovery, quality assessment, and splitting for EcoSort AI."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import train_test_split
from tqdm.auto import tqdm

SUPPORTED_EXTENSIONS: set[str] = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
    ".tif",
    ".tiff",
    ".gif",
}
IGNORE_DIR_NAMES: set[str] = {".git", "__macosx", ".ipynb_checkpoints", ".ds_store"}


@dataclass(frozen=True)
class SplitConfig:
    """Stratified split ratios and reproducibility seed."""

    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    seed: int = 42

    def validate(self) -> None:
        """Raise ``ValueError`` if ratios are invalid."""
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Split ratios must sum to 1.0 (got {total})")
        if min(self.train_ratio, self.val_ratio, self.test_ratio) <= 0:
            raise ValueError("All split ratios must be positive")


@dataclass
class QualityIssue:
    """Single dataset quality finding."""

    path: str
    class_name: str
    issue_type: str
    detail: str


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
    """Locate class folders that contain images under ``raw_root``."""
    if not raw_root.exists():
        raise FileNotFoundError(
            f"Raw data directory not found: {raw_root}. "
            f"Place the dataset under {raw_root} before continuing."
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
            f"No class folders with images were found under {raw_root}."
        )

    dataset_root = class_dirs[0].parent
    sibling_dirs = [directory for directory in class_dirs if directory.parent == dataset_root]
    if len(sibling_dirs) >= 2:
        class_dirs = sibling_dirs
    return dataset_root, class_dirs


def build_image_inventory(
    class_dirs: Iterable[Path],
    project_root: Path | None = None,
) -> pd.DataFrame:
    """Create a DataFrame of image paths and class labels."""
    records: list[dict[str, object]] = []
    for class_dir in class_dirs:
        for image_path in iter_image_files(class_dir):
            relative = (
                str(image_path.relative_to(project_root))
                if project_root is not None
                else str(image_path)
            )
            records.append(
                {
                    "class_name": class_dir.name,
                    "path": str(image_path),
                    "relative_path": relative,
                    "extension": image_path.suffix.lower(),
                    "file_size_bytes": image_path.stat().st_size,
                }
            )
    inventory = pd.DataFrame.from_records(records)
    if inventory.empty:
        raise RuntimeError("Image inventory is empty after scanning class folders.")
    return inventory.sort_values(["class_name", "relative_path"]).reset_index(drop=True)


def load_dataset(raw_root: Path, project_root: Path | None = None) -> tuple[Path, pd.DataFrame]:
    """Discover class folders and return ``(dataset_root, inventory_df)``."""
    dataset_root, class_dirs = discover_class_directories(raw_root)
    inventory = build_image_inventory(class_dirs, project_root=project_root)
    return dataset_root, inventory


def assess_dataset_quality(
    inventory: pd.DataFrame,
    show_progress: bool = True,
) -> tuple[pd.DataFrame, dict[str, float | int]]:
    """Inspect every inventoried file for integrity problems.

    Detects missing paths, empty files, unsupported extensions, and
    images that cannot be decoded by Pillow.
    """
    issues: list[QualityIssue] = []
    readable = 0
    rows = inventory.itertuples(index=False)
    iterator = (
        tqdm(rows, total=len(inventory), desc="Quality scan") if show_progress else rows
    )

    for row in iterator:
        image_path = Path(row.path)
        class_name = str(row.class_name)

        if not image_path.exists():
            issues.append(QualityIssue(str(image_path), class_name, "missing_file", "Path missing"))
            continue

        if image_path.stat().st_size == 0:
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
            readable += 1
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            issues.append(
                QualityIssue(str(image_path), class_name, "corrupted_or_unreadable", str(exc))
            )

    issue_df = pd.DataFrame([asdict(issue) for issue in issues])
    report: dict[str, float | int] = {
        "images_scanned": int(len(inventory)),
        "readable_images": int(readable),
        "issue_count": int(len(issue_df)),
        "issue_rate_pct": float(round(len(issue_df) / max(len(inventory), 1) * 100, 3)),
    }
    return issue_df, report


def filter_readable_inventory(
    inventory: pd.DataFrame,
    quality_issues: pd.DataFrame,
) -> pd.DataFrame:
    """Drop paths flagged by the quality report."""
    if quality_issues.empty:
        return inventory.copy()
    bad_paths = set(quality_issues["path"].tolist())
    filtered = inventory[~inventory["path"].isin(bad_paths)].reset_index(drop=True)
    if filtered.empty:
        raise RuntimeError("All images were removed by the quality filter.")
    return filtered


def stratified_train_val_test_split(
    inventory: pd.DataFrame,
    config: SplitConfig | None = None,
) -> dict[str, pd.DataFrame]:
    """Create stratified train/validation/test frames with no path overlap.

    Returns:
        Mapping with keys ``train``, ``val``, ``test``.
    """
    cfg = config or SplitConfig()
    cfg.validate()

    if "class_name" not in inventory.columns or "path" not in inventory.columns:
        raise KeyError("inventory must contain 'class_name' and 'path' columns")

    train_df, temp_df = train_test_split(
        inventory,
        test_size=(1.0 - cfg.train_ratio),
        random_state=cfg.seed,
        stratify=inventory["class_name"],
    )
    relative_test = cfg.test_ratio / (cfg.val_ratio + cfg.test_ratio)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test,
        random_state=cfg.seed,
        stratify=temp_df["class_name"],
    )

    splits = {
        "train": train_df.reset_index(drop=True),
        "val": val_df.reset_index(drop=True),
        "test": test_df.reset_index(drop=True),
    }
    validate_splits(splits, inventory)
    return splits


def validate_splits(
    splits: dict[str, pd.DataFrame],
    full_inventory: pd.DataFrame,
) -> None:
    """Assert class coverage and absence of path leakage across splits."""
    all_classes = set(full_inventory["class_name"].unique())
    for split_name, frame in splits.items():
        missing = all_classes - set(frame["class_name"].unique())
        if missing:
            raise ValueError(f"Split '{split_name}' is missing classes: {sorted(missing)}")

    path_sets = {name: set(frame["path"]) for name, frame in splits.items()}
    if path_sets["train"] & path_sets["val"]:
        raise ValueError("Data leakage detected between train and val")
    if path_sets["train"] & path_sets["test"]:
        raise ValueError("Data leakage detected between train and test")
    if path_sets["val"] & path_sets["test"]:
        raise ValueError("Data leakage detected between val and test")

    union_count = sum(len(paths) for paths in path_sets.values())
    if union_count != len(full_inventory):
        raise ValueError(
            f"Split sizes ({union_count}) do not cover full inventory ({len(full_inventory)})"
        )


def summarize_splits(splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return per-class counts for each split plus totals."""
    frames: list[pd.DataFrame] = []
    for split_name, frame in splits.items():
        counts = (
            frame.groupby("class_name")
            .size()
            .rename(split_name)
            .to_frame()
        )
        frames.append(counts)
    summary = pd.concat(frames, axis=1).fillna(0).astype(int)
    summary["total"] = summary.sum(axis=1)
    summary.loc["__all__"] = summary.sum(axis=0)
    return summary


def save_splits(
    splits: dict[str, pd.DataFrame],
    output_dir: Path,
    split_config: SplitConfig,
    extra_metadata: dict[str, object] | None = None,
) -> Path:
    """Persist CSV manifests and a JSON metadata file under ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for split_name, frame in splits.items():
        frame.to_csv(output_dir / f"{split_name}.csv", index=False)

    metadata = {
        "split_config": asdict(split_config),
        "counts": {name: int(len(frame)) for name, frame in splits.items()},
        "classes": sorted(
            {cls for frame in splits.values() for cls in frame["class_name"].unique()}
        ),
    }
    if extra_metadata:
        metadata.update(extra_metadata)

    metadata_path = output_dir / "split_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata_path
