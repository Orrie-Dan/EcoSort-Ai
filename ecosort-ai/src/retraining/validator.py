"""Validation helpers for uploaded training images and retrain candidates."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

from src.preprocessing.dataset import SUPPORTED_EXTENSIONS


@dataclass
class UploadValidationResult:
    """Outcome of validating a single uploaded image."""

    filename: str
    valid: bool
    class_name: str | None = None
    path: str | None = None
    error: str | None = None


@dataclass
class AcceptanceCriteria:
    """Gate that a retrained model must pass before promotion."""

    min_accuracy: float = 0.70
    min_f1_macro: float = 0.65
    max_f1_drop_vs_baseline: float = 0.05

    def evaluate(
        self,
        candidate_metrics: dict[str, float],
        baseline_metrics: dict[str, float] | None = None,
    ) -> tuple[bool, list[str]]:
        """Return ``(accepted, reasons)`` for a candidate evaluation."""
        reasons: list[str] = []
        accuracy = float(candidate_metrics.get("accuracy", 0.0))
        f1_macro = float(candidate_metrics.get("f1_macro", 0.0))

        if accuracy < self.min_accuracy:
            reasons.append(
                f"accuracy {accuracy:.4f} below minimum {self.min_accuracy:.4f}"
            )
        if f1_macro < self.min_f1_macro:
            reasons.append(
                f"macro-F1 {f1_macro:.4f} below minimum {self.min_f1_macro:.4f}"
            )

        if baseline_metrics is not None:
            baseline_f1 = float(baseline_metrics.get("f1_macro", 0.0))
            if baseline_f1 > 0 and f1_macro < baseline_f1 - self.max_f1_drop_vs_baseline:
                reasons.append(
                    f"macro-F1 dropped more than {self.max_f1_drop_vs_baseline:.4f} "
                    f"versus baseline {baseline_f1:.4f}"
                )

        return (len(reasons) == 0, reasons)


@dataclass
class DatasetValidationReport:
    """Summary of labeled upload / merged dataset checks."""

    total_images: int = 0
    valid_images: int = 0
    invalid_images: int = 0
    class_counts: dict[str, int] = field(default_factory=dict)
    issues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_images": self.total_images,
            "valid_images": self.valid_images,
            "invalid_images": self.invalid_images,
            "class_counts": dict(self.class_counts),
            "issues": list(self.issues),
        }


def validate_image_path(path: Path, class_name: str | None = None) -> UploadValidationResult:
    """Validate that ``path`` is a readable image suitable for training."""
    filename = path.name
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        return UploadValidationResult(
            filename=filename,
            valid=False,
            class_name=class_name,
            path=str(path),
            error=f"Unsupported extension: {path.suffix}",
        )
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            image.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        return UploadValidationResult(
            filename=filename,
            valid=False,
            class_name=class_name,
            path=str(path),
            error=str(exc),
        )
    return UploadValidationResult(
        filename=filename,
        valid=True,
        class_name=class_name,
        path=str(path),
    )


def validate_upload_tree(uploads_dir: Path, class_names: list[str]) -> DatasetValidationReport:
    """Validate class-organized uploads under ``uploads_dir``.

    Expected layout::

        uploads_dir/
          cardboard/*.jpg
          glass/*.jpg
          ...
    """
    report = DatasetValidationReport()
    allowed = {name.lower() for name in class_names}

    if not uploads_dir.exists():
        report.issues.append(f"Uploads directory does not exist: {uploads_dir}")
        return report

    for class_dir in sorted(path for path in uploads_dir.iterdir() if path.is_dir()):
        class_name = class_dir.name
        if class_name.lower() not in allowed:
            report.issues.append(f"Unknown class folder skipped: {class_name}")
            continue

        for image_path in sorted(class_dir.iterdir()):
            if not image_path.is_file():
                continue
            report.total_images += 1
            result = validate_image_path(image_path, class_name=class_name)
            if result.valid:
                report.valid_images += 1
                report.class_counts[class_name] = report.class_counts.get(class_name, 0) + 1
            else:
                report.invalid_images += 1
                report.issues.append(f"{image_path.name}: {result.error}")

    return report
