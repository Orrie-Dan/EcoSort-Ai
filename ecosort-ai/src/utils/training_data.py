"""Training-dataset path normalization, split discovery, and validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

REQUIRED_SPLIT_NAMES = ("train", "val", "test")
REQUIRED_COLUMNS = ("path", "class_name")
DATA_MARKERS = ("data/raw/", "data/processed/")


class DatasetValidationError(RuntimeError):
    """Raised when split manifests or referenced images are invalid."""


@dataclass
class DatasetValidationReport:
    """Structured result of validating a training dataset layout."""

    splits_dir: Path
    ok: bool
    messages: list[str] = field(default_factory=list)
    image_count: int = 0
    missing_images: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def render(self) -> str:
        """Human-readable validation report for startup logs."""
        lines = list(self.messages)
        if self.missing_images:
            sample = self.missing_images[:10]
            for missing in sample:
                lines.append(f"✗ Missing image: {missing}")
            remaining = len(self.missing_images) - len(sample)
            if remaining > 0:
                lines.append(f"✗ … and {remaining:,} more missing images")
        for err in self.errors:
            lines.append(f"✗ {err}")
        if self.ok:
            lines.append(f"✓ {self.image_count:,} images verified")
        return "\n".join(lines)


def splits_dir_from_data(data_dir: Path) -> Path:
    """Return ``{data_dir}/processed/splits``."""
    return data_dir / "processed" / "splits"


def posix_relpath(path: str | Path) -> str:
    """Normalize separators to POSIX ``/`` without resolving the path."""
    return str(path).replace("\\", "/").strip()


def extract_data_relative_path(raw: str) -> str | None:
    """If ``raw`` contains ``data/raw/…`` or ``data/processed/…``, return that suffix."""
    text = posix_relpath(raw)
    lower = text.lower()
    for marker in DATA_MARKERS:
        idx = lower.find(marker)
        if idx != -1:
            return text[idx:]
    return None


def normalize_split_path(
    raw: str,
    *,
    project_root: Path,
    data_dir: Path | None = None,
    relative_hint: str | None = None,
) -> str:
    """Convert an absolute/Windows/local path into a project-relative POSIX path.

    Preference order:
    1. ``relative_hint`` (e.g. CSV ``relative_path`` column)
    2. Embedded ``data/raw/…`` / ``data/processed/…`` segment in ``raw``
    3. Path relative to ``project_root`` when absolute and under the project
    4. Path relative to ``data_dir`` when absolute and under the data root
    5. Already-relative POSIX path as-is
    """
    if relative_hint:
        hinted = extract_data_relative_path(relative_hint) or posix_relpath(relative_hint)
        if hinted.lower().startswith("data/") or not Path(hinted).is_absolute():
            return hinted.lstrip("./")

    embedded = extract_data_relative_path(raw)
    if embedded is not None:
        return embedded

    text = posix_relpath(raw)
    path_obj = Path(raw)
    root = project_root.resolve()
    try:
        if path_obj.is_absolute():
            resolved = path_obj.resolve()
            try:
                return resolved.relative_to(root).as_posix()
            except ValueError:
                if data_dir is not None:
                    data_root = data_dir.resolve()
                    try:
                        rel = resolved.relative_to(data_root).as_posix()
                        data_name = data_root.name
                        if data_name == "data":
                            return f"data/{rel}"
                        return rel
                    except ValueError:
                        pass
    except OSError:
        pass

    return text.lstrip("./")


def resolve_image_path(
    raw: str,
    *,
    project_root: Path,
    data_dir: Path | None = None,
) -> Path:
    """Resolve a (possibly normalized) CSV path to an absolute filesystem path.

    Supports both default layouts (``<project>/data/...``) and Render persistent
    disks where ``DATA_DIR`` may be ``/var/data`` while CSV paths still say
    ``data/raw/...``.
    """
    relative = normalize_split_path(raw, project_root=project_root, data_dir=data_dir)
    candidate = Path(relative)
    if candidate.is_absolute():
        return candidate

    text = posix_relpath(relative)
    # Prefer DATA_DIR mapping for portable data/… paths on persistent disks.
    if data_dir is not None and text.lower().startswith("data/"):
        under_data = text.split("/", 1)[1]
        data_candidate = data_dir / under_data
        if data_candidate.is_file():
            return data_candidate.resolve()
        # Fall through to project-relative when DATA_DIR is the default data folder
        # but files live under PROJECT_ROOT/data (same tree in typical deploys).

    project_candidate = project_root / relative
    if project_candidate.is_file():
        return project_candidate.resolve()

    if data_dir is not None:
        if text.lower().startswith("data/"):
            return (data_dir / text.split("/", 1)[1]).resolve()
        return (data_dir / relative).resolve()

    return project_candidate.resolve()


def rewrite_split_manifests(
    splits_dir: Path,
    *,
    project_root: Path,
    data_dir: Path,
) -> None:
    """Rewrite split CSVs so ``path`` is project-relative and portable."""
    for split in REQUIRED_SPLIT_NAMES:
        csv_path = splits_dir / f"{split}.csv"
        if not csv_path.exists():
            continue
        try:
            frame = pd.read_csv(csv_path)
        except Exception as exc:  # noqa: BLE001
            raise DatasetValidationError(
                f"Corrupted CSV (unreadable): {csv_path} ({exc})"
            ) from exc

        if "path" not in frame.columns:
            raise DatasetValidationError(
                f"Invalid schema in {csv_path}: missing required column 'path'."
            )

        relative_hints = (
            frame["relative_path"].astype(str)
            if "relative_path" in frame.columns
            else [None] * len(frame)
        )
        normalized: list[str] = []
        for raw, hint in zip(frame["path"].astype(str), relative_hints, strict=True):
            normalized.append(
                normalize_split_path(
                    raw,
                    project_root=project_root,
                    data_dir=data_dir,
                    relative_hint=None if hint is None or hint == "nan" else str(hint),
                )
            )
        frame = frame.copy()
        frame["path"] = normalized
        try:
            frame.to_csv(csv_path, index=False)
        except PermissionError as exc:
            raise DatasetValidationError(
                f"Permission denied rewriting split manifest: {csv_path}"
            ) from exc
        except OSError as exc:
            raise DatasetValidationError(
                f"Failed rewriting split manifest {csv_path}: {exc}"
            ) from exc


def validate_training_dataset(
    *,
    data_dir: Path,
    project_root: Path,
    max_missing_to_collect: int = 50,
    rewrite_manifests: bool = False,
) -> DatasetValidationReport:
    """Validate split CSVs under ``data_dir`` and that referenced images exist."""
    splits_dir = splits_dir_from_data(data_dir)
    report = DatasetValidationReport(splits_dir=splits_dir, ok=False)

    if not splits_dir.is_dir():
        report.errors.append(f"Splits directory missing: {splits_dir}")
        return report

    if rewrite_manifests:
        rewrite_split_manifests(splits_dir, project_root=project_root, data_dir=data_dir)

    frames: dict[str, pd.DataFrame] = {}
    for split in REQUIRED_SPLIT_NAMES:
        csv_path = splits_dir / f"{split}.csv"
        label = {
            "train": "Train split",
            "val": "Validation split",
            "test": "Test split",
        }[split]
        if not csv_path.exists():
            report.errors.append(f"Missing {label.lower()} manifest: {csv_path}")
            report.messages.append(f"✗ {label} found")
            continue
        try:
            frame = pd.read_csv(csv_path)
        except Exception as exc:  # noqa: BLE001
            report.errors.append(f"Corrupted CSV (unreadable): {csv_path} ({exc})")
            report.messages.append(f"✗ {label} found")
            continue

        missing_cols = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
        if missing_cols:
            report.errors.append(
                f"Invalid schema in {csv_path}: missing columns {missing_cols}. "
                f"Required: {list(REQUIRED_COLUMNS)}"
            )
            report.messages.append(f"✗ {label} found")
            continue

        if frame.empty:
            report.errors.append(f"Split manifest is empty: {csv_path}")
            report.messages.append(f"✗ {label} found")
            continue

        frames[split] = frame
        report.messages.append(f"✓ {label} found")

    if len(frames) != len(REQUIRED_SPLIT_NAMES):
        return report

    seen: set[str] = set()
    missing_sample: list[str] = []
    total_missing = 0
    verified = 0
    for frame in frames.values():
        if "relative_path" in frame.columns:
            relative_hints = frame["relative_path"].astype(str).tolist()
        else:
            relative_hints = [None] * len(frame)

        for raw, hint in zip(frame["path"].astype(str), relative_hints, strict=True):
            hint_val = None if hint is None or str(hint) == "nan" else str(hint)
            rel = normalize_split_path(
                raw,
                project_root=project_root,
                data_dir=data_dir,
                relative_hint=hint_val,
            )
            if rel in seen:
                continue
            seen.add(rel)
            abs_path = resolve_image_path(rel, project_root=project_root, data_dir=data_dir)
            if abs_path.is_file():
                verified += 1
            else:
                total_missing += 1
                if len(missing_sample) < max_missing_to_collect:
                    missing_sample.append(rel)

    report.missing_images = missing_sample
    report.image_count = verified
    if total_missing:
        report.errors.append(
            f"{total_missing:,} referenced image(s) are missing on disk "
            f"(under {data_dir})."
        )
        return report

    report.messages.append("✓ Images verified")
    report.ok = True
    return report


def dataset_ready(data_dir: Path, project_root: Path) -> bool:
    """Return True when split manifests validate and all images exist."""
    return validate_training_dataset(
        data_dir=data_dir,
        project_root=project_root,
        rewrite_manifests=False,
    ).ok
