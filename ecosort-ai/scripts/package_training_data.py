"""Package raw images + split manifests into a zip for cloud deploy.

Creates ``artifacts/ecosort_training_dataset.zip`` containing::

    data/raw/...
    data/processed/splits/train.csv
    data/processed/splits/val.csv
    data/processed/splits/test.csv
    data/processed/splits/split_metadata.json

Split CSV ``path`` columns are rewritten to portable project-relative paths
(``data/raw/...``) before packaging.

Upload the zip (GitHub Release, Drive, S3, …) and set on Render::

    DATASET_BUNDLE_URL=<public-zip-url>
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config.paths import PROJECT_ROOT, build_paths  # noqa: E402
from src.config.settings import get_settings  # noqa: E402
from src.utils.training_data import (  # noqa: E402
    REQUIRED_SPLIT_NAMES,
    DatasetValidationError,
    rewrite_split_manifests,
    splits_dir_from_data,
    validate_training_dataset,
)


def main() -> int:
    settings = get_settings()
    data_dir = build_paths(settings)["data"]
    splits_dir = splits_dir_from_data(data_dir)

    if not splits_dir.is_dir():
        print(f"ERROR: Splits directory not found: {splits_dir}", file=sys.stderr)
        return 1

    # Normalize manifests in place so local + packaged paths stay portable.
    rewrite_split_manifests(splits_dir, project_root=PROJECT_ROOT, data_dir=data_dir)
    report = validate_training_dataset(
        data_dir=data_dir,
        project_root=PROJECT_ROOT,
        rewrite_manifests=False,
    )
    print(report.render())
    if not report.ok:
        print(
            f"ERROR: Refusing to package an invalid dataset: {'; '.join(report.errors)}",
            file=sys.stderr,
        )
        return 1

    out_dir = ROOT / "artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_zip = out_dir / "ecosort_training_dataset.zip"

    # Always store members under data/… relative to project when DATA_DIR is default.
    # For custom DATA_DIR, still emit data/raw and data/processed prefixes for the
    # fetch script's expected layout.
    def arcname_for(path: Path) -> str:
        try:
            rel = path.resolve().relative_to(data_dir.resolve()).as_posix()
            return f"data/{rel}"
        except ValueError:
            try:
                return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
            except ValueError as exc:
                raise DatasetValidationError(
                    f"Cannot map {path} into the dataset bundle layout."
                ) from exc

    files: list[Path] = []
    for split in REQUIRED_SPLIT_NAMES:
        files.append(splits_dir / f"{split}.csv")
    meta = splits_dir / "split_metadata.json"
    if meta.exists():
        files.append(meta)

    raw_dir = data_dir / "raw"
    if not raw_dir.is_dir():
        print(f"ERROR: Raw data directory not found: {raw_dir}", file=sys.stderr)
        return 1
    files.extend(p for p in raw_dir.rglob("*") if p.is_file())

    # Deduplicate while preserving order
    seen: set[Path] = set()
    unique_files: list[Path] = []
    for path in files:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        unique_files.append(path)

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in unique_files:
            zf.write(path, arcname=arcname_for(path))

    size_mb = out_zip.stat().st_size / (1024 * 1024)
    print(f"Wrote {out_zip} ({size_mb:.1f} MB)")
    print(f"Images packaged from {raw_dir}")
    print("Upload this zip and set DATASET_BUNDLE_URL on Render.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
