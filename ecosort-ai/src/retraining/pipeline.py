"""End-to-end retraining pipeline orchestration for EcoSort AI."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import pandas as pd

from src.config.paths import DATA_DIR, PROJECT_ROOT, SPLITS_DIR, UPLOADS_DIR
from src.monitoring.logger import get_logger
from src.prediction.preprocess import preprocess_config_from_metadata
from src.retraining.retrain import run_training_cycle, save_candidate_model
from src.retraining.validator import AcceptanceCriteria, validate_upload_tree
from src.training.trainer import TrainConfig
from src.utils.model_registry import load_active_metadata, promote_model
from src.utils.training_data import normalize_split_path, resolve_image_path

logger = get_logger("ecosort.retraining")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_split_frames(split_dir: Path | None = None) -> dict[str, pd.DataFrame]:
    """Load train/val/test CSV manifests written during Phase 2/3."""
    root = split_dir or SPLITS_DIR
    frames = {}
    for split in ("train", "val", "test"):
        path = root / f"{split}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing split manifest: {path}")
        frame = pd.read_csv(path)
        if "path" not in frame.columns or "class_name" not in frame.columns:
            raise ValueError(f"Split CSV missing required columns: {path}")
        # Normalize Windows / absolute paths into resolvable filesystem paths.
        resolved_paths: list[str] = []
        relative_hints = (
            frame["relative_path"].astype(str)
            if "relative_path" in frame.columns
            else [None] * len(frame)
        )
        for raw, hint in zip(frame["path"].astype(str), relative_hints, strict=True):
            hint_val = None if hint is None or str(hint) == "nan" else str(hint)
            relative = normalize_split_path(
                raw,
                project_root=PROJECT_ROOT,
                data_dir=DATA_DIR,
                relative_hint=hint_val,
            )
            resolved = resolve_image_path(
                relative,
                project_root=PROJECT_ROOT,
                data_dir=DATA_DIR,
            )
            resolved_paths.append(str(resolved))
        frame = frame.copy()
        frame["path"] = resolved_paths
        frames[split] = frame
    return frames


def _collect_labeled_uploads(
    uploads_dir: Path,
    class_names: list[str],
) -> pd.DataFrame:
    """Build a DataFrame from class-organized upload folders."""
    records: list[dict[str, str]] = []
    allowed = {name.lower(): name for name in class_names}
    if not uploads_dir.exists():
        return pd.DataFrame(columns=["path", "class_name"])

    for class_dir in sorted(path for path in uploads_dir.iterdir() if path.is_dir()):
        canonical = allowed.get(class_dir.name.lower())
        if canonical is None:
            continue
        for image_path in sorted(class_dir.iterdir()):
            if image_path.is_file() and image_path.suffix.lower() in {
                ".jpg",
                ".jpeg",
                ".png",
                ".bmp",
                ".webp",
                ".tif",
                ".tiff",
                ".gif",
            }:
                records.append({"path": str(image_path.resolve()), "class_name": canonical})
    return pd.DataFrame(records)


def run_retraining_pipeline(
    *,
    uploads_dir: Path | None = None,
    split_dir: Path | None = None,
    train_config: TrainConfig | None = None,
    acceptance: AcceptanceCriteria | None = None,
    bump: str = "minor",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute validate → merge → train → evaluate → promote.

    Designed so a future async job runner can wrap this function and return a
    job id immediately while the pipeline runs in a worker.
    """
    job_id = str(uuid4())
    started = _utc_now_iso()
    upload_root = uploads_dir or UPLOADS_DIR
    criteria = acceptance or AcceptanceCriteria()

    logger.info("Retraining job started job_id=%s", job_id)

    metadata = load_active_metadata()
    class_names = list(metadata.get("class_names") or [])
    if not class_names:
        raise ValueError("Active metadata missing class_names.")
    baseline_metrics = dict(metadata.get("metrics") or {})
    preprocess_config = preprocess_config_from_metadata(metadata)

    upload_report = validate_upload_tree(upload_root, class_names)
    frames = _load_split_frames(split_dir)
    upload_frame = _collect_labeled_uploads(upload_root, class_names)

    train_df = frames["train"]
    if not upload_frame.empty:
        train_df = pd.concat([train_df, upload_frame], ignore_index=True)
        logger.info(
            "Merged %s uploaded labeled images into train split",
            len(upload_frame),
        )

    if dry_run:
        summary = {
            "job_id": job_id,
            "status": "dry_run",
            "started_at_utc": started,
            "finished_at_utc": _utc_now_iso(),
            "upload_validation": upload_report.to_dict(),
            "merged_train_size": int(len(train_df)),
            "baseline_metrics": baseline_metrics,
            "promoted": False,
        }
        logger.info("Retraining dry-run complete job_id=%s", job_id)
        return summary

    cycle = run_training_cycle(
        train_df=train_df,
        val_df=frames["val"],
        test_df=frames["test"],
        class_names=class_names,
        preprocess_config=preprocess_config,
        train_config=train_config,
    )
    candidate_metrics = cycle["evaluation"]["metrics"]
    accepted, reasons = criteria.evaluate(candidate_metrics, baseline_metrics)

    result: dict[str, Any] = {
        "job_id": job_id,
        "status": "accepted" if accepted else "rejected",
        "started_at_utc": started,
        "finished_at_utc": _utc_now_iso(),
        "upload_validation": upload_report.to_dict(),
        "merged_train_size": int(len(train_df)),
        "uploaded_images_merged": int(len(upload_frame)),
        "baseline_metrics": baseline_metrics,
        "candidate_metrics": candidate_metrics,
        "acceptance_reasons": reasons,
        "promoted": False,
        "model_version": metadata.get("model_version"),
        "train_seconds": cycle["train_seconds"],
    }

    if not accepted:
        logger.warning(
            "Retraining rejected job_id=%s reasons=%s",
            job_id,
            "; ".join(reasons) or "criteria failed",
        )
        return result

    candidate_path = Path(cycle["checkpoint_path"]).with_name(f"retrain_candidate_{job_id}.keras")
    save_candidate_model(cycle["model"], candidate_path)

    new_metadata = {
        "model_name": metadata.get("model_name", "EfficientNetB0"),
        "framework": metadata.get("framework"),
        "class_names": class_names,
        "num_classes": len(class_names),
        "input_dimensions": metadata.get("input_dimensions")
        or [preprocess_config.image_size, preprocess_config.image_size, 3],
        "preprocess_config": preprocess_config.to_dict(),
        "metrics": candidate_metrics,
        "classification_report": cycle["evaluation"].get("classification_report"),
        "confusion_matrix": cycle["evaluation"].get("confusion_matrix"),
        "train_seconds": cycle["train_seconds"],
        "history": cycle["history"],
        "training_date_utc": _utc_now_iso(),
        "retrain_job_id": job_id,
        "selection_reason": "Promoted by retraining acceptance criteria.",
        "previous_model_version": metadata.get("model_version"),
    }
    promoted = promote_model(candidate_path, new_metadata, bump=bump)
    result.update(
        {
            "promoted": True,
            "model_version": promoted.version,
            "model_path": str(promoted.model_path),
            "metadata_path": str(promoted.metadata_path),
        }
    )
    logger.info(
        "Retraining promoted job_id=%s version=%s",
        job_id,
        promoted.version,
    )
    return result
