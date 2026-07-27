"""Ensure a production model is present before the API starts.

Used on hosts like Render where ``*.keras`` weights are not in git by default.

Resolution order
----------------
1. If an active model already resolves on disk, do nothing.
2. If ``MODEL_BUNDLE_URL`` is set, download a zip and extract:
   - ``*.keras`` weights into ``models/``
   - ``*.json`` metadata into ``models/metadata/``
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
"""

from __future__ import annotations

import os
import sys
import tempfile
import zipfile
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
METADATA_DIR = MODELS_DIR / "metadata"

# Ensure imports work when run as ``python scripts/fetch_production_model.py``
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _log(msg: str) -> None:
    print(f"[fetch_production_model] {msg}", flush=True)


def _download(url: str, dest: Path, timeout: int = 300) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    _log(f"Downloading {url} -> {dest}")
    req = Request(url, headers={"User-Agent": "ecosort-ai-fetch/1.0"})
    with urlopen(req, timeout=timeout) as resp, dest.open("wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    _log(f"Wrote {dest.stat().st_size:,} bytes")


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


def _write_active_pointer(version: str, model_path: Path, metadata_path: Path) -> None:
    from src.utils.model_registry import write_active_pointer

    write_active_pointer(version, model_path, metadata_path, METADATA_DIR)
    _log(f"Wrote active pointer -> {version}")


def _extract_bundle(bundle_url: str) -> None:
    with tempfile.TemporaryDirectory(prefix="ecosort-model-") as tmp:
        archive = Path(tmp) / "bundle.zip"
        _download(bundle_url, archive)
        with zipfile.ZipFile(archive, "r") as zf:
            names = zf.namelist()
            _log(f"Bundle contains {len(names)} entries")
            zf.extractall(Path(tmp) / "out")

        extracted = Path(tmp) / "out"
        keras_files = list(extracted.rglob("*.keras")) + list(extracted.rglob("*.h5"))
        json_files = [p for p in extracted.rglob("*.json")]

        if not keras_files:
            raise FileNotFoundError("Model bundle zip has no .keras / .h5 weights.")

        version = os.getenv("MODEL_VERSION", "v1.3").strip() or "v1.3"
        # Prefer a file named like v1.3.keras; else first weights file.
        weights_src = next(
            (p for p in keras_files if p.name.startswith(version)),
            keras_files[0],
        )
        # Infer version from filename when possible (v1.3.keras -> v1.3)
        stem = weights_src.name
        if stem.endswith(".keras"):
            maybe = stem[: -len(".keras")]
            if maybe.startswith("v"):
                version = maybe

        weights_dest = MODELS_DIR / f"{version}.keras"
        if weights_src.suffix == ".h5" and not stem.endswith(".keras"):
            weights_dest = MODELS_DIR / weights_src.name
        _download_or_copy(weights_src, weights_dest)

        meta_src = next(
            (p for p in json_files if p.name == f"{version}.json"),
            next((p for p in json_files if p.name != "active.json"), None),
        )
        if meta_src is None:
            raise FileNotFoundError("Model bundle zip has no metadata JSON.")
        meta_dest = METADATA_DIR / f"{version}.json"
        _download_or_copy(meta_src, meta_dest)

        active_src = next((p for p in json_files if p.name == "active.json"), None)
        if active_src is not None:
            _download_or_copy(active_src, METADATA_DIR / "active.json")
        else:
            _write_active_pointer(version, weights_dest, meta_dest)


def _download_or_copy(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if src.resolve() != dest.resolve():
        dest.write_bytes(src.read_bytes())
    _log(f"Installed {dest}")


def _fetch_direct() -> None:
    version = os.getenv("MODEL_VERSION", "v1.3").strip() or "v1.3"
    weights_url = os.getenv("MODEL_WEIGHTS_URL", "").strip()
    metadata_url = os.getenv("MODEL_METADATA_URL", "").strip()

    if not weights_url:
        raise RuntimeError(
            "No production model on disk and MODEL_BUNDLE_URL / MODEL_WEIGHTS_URL "
            "are not set. Upload weights to object storage (or commit "
            f"models/{version}.keras) and set the env vars on Render."
        )

    weights_dest = MODELS_DIR / f"{version}.keras"
    _download(weights_url, weights_dest)

    meta_dest = METADATA_DIR / f"{version}.json"
    if metadata_url:
        _download(metadata_url, meta_dest)
    elif not meta_dest.exists():
        raise RuntimeError(
            f"Missing {meta_dest}. Set MODEL_METADATA_URL or include metadata "
            "in the git repo."
        )

    _write_active_pointer(version, weights_dest, meta_dest)


def main() -> int:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    METADATA_DIR.mkdir(parents=True, exist_ok=True)

    if _active_model_present():
        return 0

    bundle = os.getenv("MODEL_BUNDLE_URL", "").strip()
    try:
        if bundle:
            _extract_bundle(bundle)
        else:
            _fetch_direct()
    except (HTTPError, URLError, OSError, RuntimeError, FileNotFoundError) as exc:
        _log(f"ERROR: {exc}")
        return 1

    if not _active_model_present():
        _log("ERROR: download finished but active model still unresolved.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
