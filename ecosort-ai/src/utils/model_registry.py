"""Model version registry for EcoSort AI production artifacts.

Keeps a single active production model while retaining versioned
``.keras`` weights and JSON metadata sidecars under ``models/``.
"""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config.paths import MODEL_METADATA_DIR, MODELS_DIR, TRAINED_MODELS_DIR

ACTIVE_POINTER_NAME = "active.json"
LEGACY_MODEL_NAME = "ecosort_production.keras"
LEGACY_METADATA_NAME = "ecosort_production_metadata.json"
VERSION_PATTERN = re.compile(r"^v(\d+)\.(\d+)$")


@dataclass(frozen=True)
class ModelVersionInfo:
    """Resolved paths and identifiers for one model version."""

    version: str
    model_path: Path
    metadata_path: Path
    is_active: bool = False


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_version(version: str) -> tuple[int, int]:
    """Parse ``vMAJOR.MINOR`` into a comparable tuple."""
    match = VERSION_PATTERN.match(version.strip())
    if not match:
        raise ValueError(f"Invalid model version format: {version!r}")
    return int(match.group(1)), int(match.group(2))


def format_version(major: int, minor: int) -> str:
    """Format integer components as ``vMAJOR.MINOR``."""
    return f"v{major}.{minor}"


def versioned_model_path(version: str, models_dir: Path | None = None) -> Path:
    """Return the on-disk path for a versioned Keras artifact."""
    root = models_dir or MODELS_DIR
    return root / f"{version}.keras"


def versioned_metadata_path(version: str, metadata_dir: Path | None = None) -> Path:
    """Return the on-disk path for a versioned metadata JSON file."""
    root = metadata_dir or MODEL_METADATA_DIR
    return root / f"{version}.json"


def active_pointer_path(metadata_dir: Path | None = None) -> Path:
    """Return the path of the active-model pointer file."""
    root = metadata_dir or MODEL_METADATA_DIR
    return root / ACTIVE_POINTER_NAME


def load_json(path: Path) -> dict[str, Any]:
    """Load a JSON object from disk."""
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write a JSON object with UTF-8 encoding and indentation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def list_versions(models_dir: Path | None = None) -> list[str]:
    """List available version identifiers sorted ascending."""
    root = models_dir or MODELS_DIR
    versions: list[str] = []
    for path in root.glob("v*.keras"):
        stem = path.stem
        if VERSION_PATTERN.match(stem):
            versions.append(stem)
    return sorted(versions, key=parse_version)


def next_version(bump: str = "minor", models_dir: Path | None = None) -> str:
    """Allocate the next model version string.

    Args:
        bump: ``minor`` increments the patch-like component; ``major`` resets it.
        models_dir: Optional models root override.
    """
    versions = list_versions(models_dir)
    if not versions:
        return "v1.0"
    major, minor = parse_version(versions[-1])
    if bump == "major":
        return format_version(major + 1, 0)
    if bump == "minor":
        return format_version(major, minor + 1)
    raise ValueError(f"Unsupported bump type: {bump!r}")


def read_active_pointer(metadata_dir: Path | None = None) -> dict[str, Any] | None:
    """Return the active pointer payload, or ``None`` if missing."""
    path = active_pointer_path(metadata_dir)
    if not path.exists():
        return None
    return load_json(path)


def write_active_pointer(
    version: str,
    model_path: Path,
    metadata_path: Path,
    metadata_dir: Path | None = None,
) -> dict[str, Any]:
    """Persist the active production model pointer."""
    payload = {
        "version": version,
        "model_path": str(model_path),
        "metadata_path": str(metadata_path),
        "updated_at_utc": _utc_now_iso(),
    }
    write_json(active_pointer_path(metadata_dir), payload)
    return payload


def bootstrap_legacy_production(
    models_dir: Path | None = None,
    metadata_dir: Path | None = None,
    trained_dir: Path | None = None,
) -> ModelVersionInfo | None:
    """Register the Phase-3 production artifact as ``v1.0`` when needed.

    Copies ``models/trained/ecosort_production.keras`` into the versioned
    layout and writes ``active.json`` so the API has a stable pointer.
    """
    models_root = models_dir or MODELS_DIR
    meta_root = metadata_dir or MODEL_METADATA_DIR
    trained_root = trained_dir or TRAINED_MODELS_DIR

    existing = list_versions(models_root)
    if existing:
        active = read_active_pointer(meta_root)
        version = active["version"] if active else existing[-1]
        return ModelVersionInfo(
            version=version,
            model_path=versioned_model_path(version, models_root),
            metadata_path=versioned_metadata_path(version, meta_root),
            is_active=True,
        )

    legacy_model = trained_root / LEGACY_MODEL_NAME
    legacy_meta = meta_root / LEGACY_METADATA_NAME
    if not legacy_model.exists():
        return None

    version = "v1.0"
    target_model = versioned_model_path(version, models_root)
    target_meta = versioned_metadata_path(version, meta_root)
    models_root.mkdir(parents=True, exist_ok=True)
    meta_root.mkdir(parents=True, exist_ok=True)

    if not target_model.exists():
        shutil.copy2(legacy_model, target_model)

    if legacy_meta.exists():
        metadata = load_json(legacy_meta)
    else:
        metadata = {}

    metadata.update(
        {
            "model_version": version,
            "model_path": str(target_model),
            "is_active": True,
            "bootstrapped_from": str(legacy_model),
            "training_date_utc": metadata.get("training_date_utc")
            or metadata.get("saved_at_utc")
            or _utc_now_iso(),
        }
    )
    write_json(target_meta, metadata)
    write_active_pointer(version, target_model, target_meta, meta_root)
    return ModelVersionInfo(
        version=version,
        model_path=target_model,
        metadata_path=target_meta,
        is_active=True,
    )


def resolve_active_model(
    models_dir: Path | None = None,
    metadata_dir: Path | None = None,
) -> ModelVersionInfo:
    """Resolve the active production model, bootstrapping legacy artifacts."""
    models_root = models_dir or MODELS_DIR
    meta_root = metadata_dir or MODEL_METADATA_DIR

    pointer = read_active_pointer(meta_root)
    if pointer is not None:
        version = str(pointer["version"])
        # Prefer versioned paths under models_root so absolute host paths
        # (e.g. Windows) still resolve inside Docker / other machines.
        model_path = versioned_model_path(version, models_root)
        metadata_path = versioned_metadata_path(version, meta_root)
        if not model_path.exists():
            candidate = Path(str(pointer.get("model_path", "")))
            if candidate.exists():
                model_path = candidate
        if not metadata_path.exists():
            candidate = Path(str(pointer.get("metadata_path", "")))
            if candidate.exists():
                metadata_path = candidate
        if model_path.exists() and metadata_path.exists():
            return ModelVersionInfo(
                version=version,
                model_path=model_path,
                metadata_path=metadata_path,
                is_active=True,
            )

    bootstrapped = bootstrap_legacy_production(models_root, meta_root)
    if bootstrapped is not None and bootstrapped.model_path.exists():
        return bootstrapped

    versions = list_versions(models_root)
    if not versions:
        raise FileNotFoundError(
            "No production model found. Expected a versioned artifact under "
            f"{models_root} or legacy file "
            f"{TRAINED_MODELS_DIR / LEGACY_MODEL_NAME}."
        )

    version = versions[-1]
    model_path = versioned_model_path(version, models_root)
    metadata_path = versioned_metadata_path(version, meta_root)
    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing metadata for active model: {metadata_path}")
    write_active_pointer(version, model_path, metadata_path, meta_root)
    return ModelVersionInfo(
        version=version,
        model_path=model_path,
        metadata_path=metadata_path,
        is_active=True,
    )


def load_active_metadata(
    models_dir: Path | None = None,
    metadata_dir: Path | None = None,
) -> dict[str, Any]:
    """Load metadata for the currently active production model."""
    info = resolve_active_model(models_dir, metadata_dir)
    metadata = load_json(info.metadata_path)
    metadata.setdefault("model_version", info.version)
    metadata.setdefault("model_path", str(info.model_path))
    return metadata


def promote_model(
    model_source: Path,
    metadata: dict[str, Any],
    bump: str = "minor",
    models_dir: Path | None = None,
    metadata_dir: Path | None = None,
) -> ModelVersionInfo:
    """Copy a candidate model into the versioned store and mark it active."""
    models_root = models_dir or MODELS_DIR
    meta_root = metadata_dir or MODEL_METADATA_DIR
    version = next_version(bump=bump, models_dir=models_root)
    target_model = versioned_model_path(version, models_root)
    target_meta = versioned_metadata_path(version, meta_root)

    models_root.mkdir(parents=True, exist_ok=True)
    meta_root.mkdir(parents=True, exist_ok=True)
    shutil.copy2(model_source, target_model)

    payload = {
        **metadata,
        "model_version": version,
        "model_path": str(target_model),
        "is_active": True,
        "promoted_at_utc": _utc_now_iso(),
        "training_date_utc": metadata.get("training_date_utc") or _utc_now_iso(),
    }
    write_json(target_meta, payload)
    write_active_pointer(version, target_model, target_meta, meta_root)

    # Keep a convenience copy for notebook / Phase-3 tooling.
    TRAINED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(target_model, TRAINED_MODELS_DIR / LEGACY_MODEL_NAME)
    write_json(meta_root / LEGACY_METADATA_NAME, payload)

    return ModelVersionInfo(
        version=version,
        model_path=target_model,
        metadata_path=target_meta,
        is_active=True,
    )
