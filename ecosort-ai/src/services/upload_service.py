"""Upload service for labeled training images."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

from src.config.paths import UPLOADS_DIR, ensure_directories
from src.monitoring.logger import get_logger
from src.monitoring.metrics import get_metrics_collector
from src.prediction.preprocess import ALLOWED_EXTENSIONS, validate_image_file
from src.utils.model_registry import load_active_metadata

logger = get_logger("ecosort.services.upload")

_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


@dataclass
class UploadSummary:
    """Summary returned after a multi-file upload."""

    accepted: int = 0
    rejected: int = 0
    duplicates: int = 0
    class_name: str | None = None
    saved_files: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    upload_directory: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _sanitize_filename(filename: str) -> str:
    name = Path(filename).name
    stem = _SAFE_NAME.sub("_", Path(name).stem).strip("._") or "image"
    suffix = Path(name).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        suffix = ".jpg"
    return f"{stem}{suffix}"


class UploadService:
    """Persist validated training images under ``data/uploads/{class}/``."""

    def __init__(self, uploads_dir: Path | None = None) -> None:
        ensure_directories()
        self.uploads_dir = uploads_dir or UPLOADS_DIR
        self._metrics = get_metrics_collector()

    def _allowed_classes(self) -> set[str]:
        try:
            metadata = load_active_metadata()
            return {str(name).lower() for name in metadata.get("class_names", [])}
        except FileNotFoundError:
            return {
                "cardboard",
                "glass",
                "metal",
                "paper",
                "plastic",
                "trash",
            }

    def save_training_images(
        self,
        files: Iterable[tuple[str, bytes, str | None]],
        class_name: str,
    ) -> UploadSummary:
        """Validate and store multiple images for a single class label.

        Args:
            files: Iterable of ``(filename, content_bytes, content_type)``.
            class_name: Target waste class folder name.
        """
        allowed = self._allowed_classes()
        normalized = class_name.strip().lower()
        summary = UploadSummary(class_name=normalized)

        if normalized not in allowed:
            summary.rejected = 1
            summary.errors.append(
                f"Unknown class_name '{class_name}'. "
                f"Allowed: {', '.join(sorted(allowed))}"
            )
            logger.warning("Upload rejected unknown class=%s", class_name)
            return summary

        target_dir = self.uploads_dir / normalized
        target_dir.mkdir(parents=True, exist_ok=True)
        summary.upload_directory = str(target_dir)
        seen_names: set[str] = set()

        for filename, data, content_type in files:
            safe_name = _sanitize_filename(filename)
            try:
                validate_image_file(safe_name, content_type, data)
            except ValueError as exc:
                summary.rejected += 1
                summary.errors.append(f"{filename}: {exc}")
                continue

            if safe_name in seen_names or (target_dir / safe_name).exists():
                summary.duplicates += 1
                summary.errors.append(f"{filename}: duplicate name '{safe_name}'")
                continue

            destination = target_dir / safe_name
            destination.write_bytes(data)
            seen_names.add(safe_name)
            summary.accepted += 1
            summary.saved_files.append(str(destination))

        self._metrics.record_upload(summary.accepted)
        logger.info(
            "Upload complete class=%s accepted=%s rejected=%s duplicates=%s",
            normalized,
            summary.accepted,
            summary.rejected,
            summary.duplicates,
        )
        return summary
