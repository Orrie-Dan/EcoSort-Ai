"""Ensure training split manifests + images are present before the API starts.

Used on hosts like Render where ``data/`` is not in git by default.

Resolution order
----------------
1. If the dataset already validates on disk (after optional path rewrite), exit 0.
2. If ``DATASET_BUNDLE_URL`` or ``TRAINING_DATA_URL`` is set, download the zip,
   extract into ``DATA_DIR``, normalize split CSV paths, and re-validate.
3. If no URL is configured and the dataset is missing, log a warning and exit 0
   so **inference** can still start. Retraining will remain unavailable.

Environment
-----------
DATASET_BUNDLE_URL / TRAINING_DATA_URL   Zip URL of raw + processed splits
DATA_DIR                                 Data root (default: ``<project>/data``)
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Render/Linux are UTF-8; Windows consoles may be cp1252 — keep ✓/✗ printable.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
except Exception:  # noqa: BLE001
    pass

from src.config.paths import PROJECT_ROOT, build_paths  # noqa: E402
from src.config.settings import get_settings  # noqa: E402
from src.utils.artifact_download import (  # noqa: E402
    ArtifactDownloadError,
    download_url,
    safe_extract_zip,
    verify_zip_archive,
)
from src.utils.training_data import (  # noqa: E402
    DatasetValidationError,
    rewrite_split_manifests,
    splits_dir_from_data,
    validate_training_dataset,
)


def _log(msg: str) -> None:
    print(f"[fetch_training_data] {msg}", flush=True)


def _banner(title: str) -> None:
    print("=" * 27, flush=True)
    print(title, flush=True)


def _bundle_url() -> str:
    return (
        os.getenv("DATASET_BUNDLE_URL", "").strip()
        or os.getenv("TRAINING_DATA_URL", "").strip()
    )


def _resolve_data_dir() -> Path:
    """Respect ``DATA_DIR`` / settings (supports Render persistent disks)."""
    return build_paths(get_settings())["data"]


def _looks_like_data_prefix(names: list[str]) -> bool:
    for name in names:
        normalized = name.replace("\\", "/").lstrip("./")
        if normalized.startswith("data/") or normalized == "data":
            return True
    return False


def _merge_tree(src: Path, dest: Path) -> None:
    """Copy ``src`` into ``dest``, overwriting files but preserving siblings."""
    dest.mkdir(parents=True, exist_ok=True)
    for path in src.rglob("*"):
        if not path.is_file():
            continue
        if "__MACOSX" in path.parts or path.name == ".DS_Store":
            continue
        rel = path.relative_to(src)
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)


def _install_extracted_tree(extracted: Path, data_dir: Path) -> None:
    """Install extracted zip contents into ``data_dir``."""
    children = [
        p
        for p in extracted.iterdir()
        if p.name not in {".DS_Store", "__MACOSX"} and not p.name.startswith(".")
    ]
    search_roots = [extracted]
    if len(children) == 1 and children[0].is_dir():
        search_roots.append(children[0])

    for root in search_roots:
        data_subdir = root / "data"
        if data_subdir.is_dir() and (
            (data_subdir / "processed").exists() or (data_subdir / "raw").exists()
        ):
            _merge_tree(data_subdir, data_dir)
            _log(f"Installed training data under {data_dir}")
            return
        if (root / "processed").exists() or (root / "raw").exists():
            _merge_tree(root, data_dir)
            _log(f"Installed training data under {data_dir}")
            return

    _merge_tree(extracted, data_dir)
    _log(f"Installed training data under {data_dir}")


def _download_and_extract(url: str, data_dir: Path) -> None:
    _log("Dataset missing.")
    _log(f"Downloading... ({url})")
    try:
        with tempfile.TemporaryDirectory(prefix="ecosort-dataset-") as tmp:
            tmp_path = Path(tmp)
            archive = tmp_path / "dataset.zip"
            download_url(url, archive, label="training dataset bundle")
            _log(f"Download complete ({archive.stat().st_size:,} bytes).")
            names = verify_zip_archive(archive, label="training dataset bundle")
            _log(f"Zip integrity OK ({len(names)} entries).")

            extract_root = tmp_path / "out"
            _log("Extracting...")
            safe_extract_zip(archive, extract_root, label="training dataset bundle")
            # Prefer data/ prefix layout when present; always land in data_dir.
            if _looks_like_data_prefix(names):
                nested = extract_root / "data"
                if nested.is_dir():
                    _merge_tree(nested, data_dir)
                    # Also handle nested wrapper folders containing data/
                    if not (data_dir / "processed").exists():
                        _install_extracted_tree(extract_root, data_dir)
                else:
                    _install_extracted_tree(extract_root, data_dir)
            else:
                _install_extracted_tree(extract_root, data_dir)
            _log("Extracting complete.")
    except ArtifactDownloadError:
        raise
    except OSError as exc:
        err = getattr(exc, "errno", None)
        if err == 28:
            raise ArtifactDownloadError(
                f"Disk full while provisioning training dataset into {data_dir}"
            ) from exc
        raise ArtifactDownloadError(
            f"I/O error provisioning training dataset into {data_dir}: {exc}"
        ) from exc


def _validate_or_raise(data_dir: Path, project_root: Path, *, rewrite: bool) -> None:
    _log("Validating dataset...")
    if rewrite:
        splits = splits_dir_from_data(data_dir)
        if splits.is_dir():
            rewrite_split_manifests(
                splits,
                project_root=project_root,
                data_dir=data_dir,
            )
    report = validate_training_dataset(
        data_dir=data_dir,
        project_root=project_root,
        rewrite_manifests=False,
    )
    print(report.render(), flush=True)
    if not report.ok:
        detail = "; ".join(report.errors) or "unknown validation failure"
        raise DatasetValidationError(
            f"Training dataset validation failed under {data_dir}: {detail}"
        )


def main() -> int:
    _banner("Loading training dataset...")
    data_dir = _resolve_data_dir()
    project_root = PROJECT_ROOT
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "processed").mkdir(parents=True, exist_ok=True)
    (data_dir / "raw").mkdir(parents=True, exist_ok=True)

    url = _bundle_url()

    # Fast path: already valid without rewriting.
    existing = validate_training_dataset(
        data_dir=data_dir,
        project_root=project_root,
        rewrite_manifests=False,
    )
    if existing.ok:
        print(existing.render(), flush=True)
        _log("✓ Dataset already exists")
        return 0

    # Second chance: normalize Windows absolute paths in place, then re-check.
    try:
        rewritten = validate_training_dataset(
            data_dir=data_dir,
            project_root=project_root,
            rewrite_manifests=True,
        )
    except DatasetValidationError as exc:
        rewritten = None
        _log(f"Existing dataset rewrite failed: {exc}")
    if rewritten is not None and rewritten.ok:
        print(rewritten.render(), flush=True)
        _log("✓ Dataset already exists")
        return 0

    if not url:
        _log(
            "WARNING: Training dataset not found and DATASET_BUNDLE_URL / "
            "TRAINING_DATA_URL is not set. Inference APIs will work; "
            "POST /retrain will return 503 until a dataset bundle is configured."
        )
        _log(f"Expected splits under: {splits_dir_from_data(data_dir)}")
        return 0

    try:
        _download_and_extract(url, data_dir)
        _validate_or_raise(data_dir, project_root, rewrite=True)
    except (ArtifactDownloadError, DatasetValidationError) as exc:
        _log(f"ERROR: {exc}")
        return 1
    except Exception as exc:  # noqa: BLE001
        _log(f"ERROR: Unexpected failure provisioning training dataset: {exc}")
        return 1

    _log("Ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
