"""Package the active production model into a zip for cloud deploy.

Creates ``artifacts/ecosort_production_bundle.zip`` containing:
  - ``<version>.keras``
  - ``metadata/<version>.json``
  - ``metadata/active.json`` (portable relative paths)

Upload that zip somewhere public (GitHub Release, Drive, S3, …) and set
``MODEL_BUNDLE_URL`` on Render, or commit the raw files instead.
"""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.model_registry import resolve_active_model  # noqa: E402


def main() -> int:
    info = resolve_active_model()
    out_dir = ROOT / "artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_zip = out_dir / "ecosort_production_bundle.zip"

    active_payload = {
        "version": info.version,
        "model_path": f"models/{info.version}.keras",
        "metadata_path": f"models/metadata/{info.version}.json",
    }

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(info.model_path, arcname=f"{info.version}.keras")
        zf.write(info.metadata_path, arcname=f"{info.version}.json")
        zf.writestr(
            "active.json",
            json.dumps(active_payload, indent=2) + "\n",
        )

    size_mb = out_zip.stat().st_size / (1024 * 1024)
    print(f"Wrote {out_zip} ({size_mb:.1f} MB) for version {info.version}")
    print("Upload this zip and set MODEL_BUNDLE_URL on Render, or commit:")
    print(f"  models/{info.version}.keras")
    print(f"  models/metadata/{info.version}.json")
    print("  models/metadata/active.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
