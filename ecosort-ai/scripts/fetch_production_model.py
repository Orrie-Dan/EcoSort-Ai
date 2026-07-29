"""Ensure a production model is present before the API starts.

Used on hosts like Render where ``*.keras`` weights are not in git by default.

Resolution order
----------------
1. If an active model already resolves on disk, do nothing.
2. If ``MODEL_BUNDLE_URL`` is set, download a zip and extract:
   - ``*.keras`` weights into ``MODELS_DIR``
   - ``*.json`` metadata into ``MODELS_DIR/metadata``
   - optional ``active.json``
3. Else if ``MODEL_WEIGHTS_URL`` (+ optional ``MODEL_METADATA_URL``) are set,
   download those files for ``MODEL_VERSION`` (default ``v1.3``).
4. Otherwise exit 0 when artifacts are already present, or exit 1 with guidance.

Environment
-----------
MODEL_BUNDLE_URL      Zip URL containing weights + metadata
MODEL_WEIGHTS_URL     Direct URL to a ``.keras`` (or ``.h5``) file
MODEL_METADATA_URL    Direct URL to version metadata JSON
MODEL_VERSION         Version label, e.g. ``v1.3`` (default: ``v1.3``)
MODELS_DIR            Models root (default: ``<project>/models``)
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
except Exception:  # noqa: BLE001
    pass

from src.config.paths import build_paths  # noqa: E402
from src.config.settings import get_settings  # noqa: E402
from src.utils.artifact_download import (  # noqa: E402
    ArtifactDownloadError,
    download_url,
    safe_extract_zip,
    verify_zip_archive,
)


def _log(msg: str) -> None:
    print(f"[fetch_production_model] {msg}", flush=True)


def _model_dirs() -> tuple[Path, Path]:
    paths = build_paths(get_settings())
    models_dir = paths["models"]
    metadata_dir = paths["model_metadata"]
    return models_dir, metadata_dir


def _active_model_present() -> bool:
    try:
        from src.utils.model_registry import resolve_active_model

        info = resolve_active_model()
        ok = info.model_path.exists() and info.metadata_path.exists()
        if ok:
            _log(f"Active model already present: {info.version} ({info.model_path})")
        return ok
    except FileNotFoundError:
        return False
    except Exception as exc:  # noqa: BLE001 - best-effort preflight
        _log(f"Could not resolve active model yet ({exc}); will try download.")
        return False


def _write_active_pointer(
    version: str,
    model_path: Path,
    metadata_path: Path,
    metadata_dir: Path,
) -> None:
    from src.utils.model_registry import write_active_pointer

    write_active_pointer(version, model_path, metadata_path, metadata_dir)
    _log(f"Wrote active pointer -> {version}")


def _download_or_copy(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if src.resolve() != dest.resolve():
        dest.write_bytes(src.read_bytes())
    _log(f"Installed {dest}")


def _extract_bundle(bundle_url: str, models_dir: Path, metadata_dir: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="ecosort-model-") as tmp:
        archive = Path(tmp) / "bundle.zip"
        download_url(bundle_url, archive, label="production model bundle")
        verify_zip_archive(archive, label="production model bundle")
        extracted = Path(tmp) / "out"
        safe_extract_zip(archive, extracted, label="production model bundle")

        keras_files = list(extracted.rglob("*.keras")) + list(extracted.rglob("*.h5"))
        json_files = list(extracted.rglob("*.json"))
        _log(f"Bundle contains {len(keras_files)} weight file(s)")

        if not keras_files:
            raise FileNotFoundError("Model bundle zip has no .keras / .h5 weights.")

        version = os.getenv("MODEL_VERSION", "v1.3").strip() or "v1.3"
        weights_src = next(
            (p for p in keras_files if p.name.startswith(version)),
            keras_files[0],
        )
        stem = weights_src.name
        if stem.endswith(".keras"):
            maybe = stem[: -len(".keras")]
            if maybe.startswith("v"):
                version = maybe

        weights_dest = models_dir / f"{version}.keras"
        if weights_src.suffix == ".h5" and not stem.endswith(".keras"):
            weights_dest = models_dir / weights_src.name
        _download_or_copy(weights_src, weights_dest)

        meta_src = next(
            (p for p in json_files if p.name == f"{version}.json"),
            next((p for p in json_files if p.name != "active.json"), None),
        )
        if meta_src is None:
            raise FileNotFoundError("Model bundle zip has no metadata JSON.")
        meta_dest = metadata_dir / f"{version}.json"
        _download_or_copy(meta_src, meta_dest)

        active_src = next((p for p in json_files if p.name == "active.json"), None)
        if active_src is not None:
            _download_or_copy(active_src, metadata_dir / "active.json")
        else:
            _write_active_pointer(version, weights_dest, meta_dest, metadata_dir)


def _fetch_direct(models_dir: Path, metadata_dir: Path) -> None:
    version = os.getenv("MODEL_VERSION", "v1.3").strip() or "v1.3"
    weights_url = os.getenv("MODEL_WEIGHTS_URL", "").strip()
    metadata_url = os.getenv("MODEL_METADATA_URL", "").strip()

    if not weights_url:
        raise RuntimeError(
            "No production model on disk and MODEL_BUNDLE_URL / MODEL_WEIGHTS_URL "
            "are not set. Upload weights to object storage (or commit "
            f"models/{version}.keras) and set the env vars on Render."
        )

    weights_dest = models_dir / f"{version}.keras"
    download_url(weights_url, weights_dest, label="production model weights")

    meta_dest = metadata_dir / f"{version}.json"
    if metadata_url:
        download_url(metadata_url, meta_dest, label="production model metadata")
    elif not meta_dest.exists():
        raise RuntimeError(
            f"Missing {meta_dest}. Set MODEL_METADATA_URL or include metadata "
            "in the git repo."
        )

    _write_active_pointer(version, weights_dest, meta_dest, metadata_dir)


def main() -> int:
    models_dir, metadata_dir = _model_dirs()
    models_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    if _active_model_present():
        _log("✓ Model already present")
        return 0

    bundle = os.getenv("MODEL_BUNDLE_URL", "").strip() or get_settings().model_bundle_url
    try:
        if bundle:
            _extract_bundle(bundle, models_dir, metadata_dir)
        else:
            _fetch_direct(models_dir, metadata_dir)
    except (
        ArtifactDownloadError,
        OSError,
        RuntimeError,
        FileNotFoundError,
    ) as exc:
        _log(f"ERROR: {exc}")
        return 1

    if not _active_model_present():
        _log("ERROR: download finished but active model still unresolved.")
        return 1
    _log("✓ Model downloaded")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
