"""Strip Keras 3.15+ VarianceScaling keys so Docker Keras 3.8 can load models."""

from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "models"
BACKUP = ROOT / "backups"
STRIP_KEYS = {
    "input_axes",
    "output_axes",
    "renorm",
    "renorm_clipping",
    "renorm_momentum",
}


def scrub(obj: object) -> None:
    if isinstance(obj, dict):
        cfg = obj.get("config")
        if isinstance(cfg, dict):
            for key in STRIP_KEYS:
                cfg.pop(key, None)
        for value in obj.values():
            scrub(value)
    elif isinstance(obj, list):
        for item in obj:
            scrub(item)


def patch_keras_file(model_path: Path) -> None:
    BACKUP.mkdir(exist_ok=True)
    backup = BACKUP / model_path.name
    if not backup.exists():
        shutil.copy2(model_path, backup)

    tmp_dir = ROOT / f"_patch_{model_path.stem}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir()

    with zipfile.ZipFile(model_path, "r") as zf:
        zf.extractall(tmp_dir)

    candidates = list(tmp_dir.rglob("config.json"))
    if not candidates:
        shutil.rmtree(tmp_dir)
        raise FileNotFoundError(f"No config.json in {model_path}")

    config_path = candidates[0]
    data = json.loads(config_path.read_text(encoding="utf-8"))
    scrub(data)
    config_path.write_text(json.dumps(data), encoding="utf-8")

    out = model_path.with_suffix(".keras.tmp")
    if out.exists():
        out.unlink()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file in tmp_dir.rglob("*"):
            if file.is_file():
                zf.write(file, file.relative_to(tmp_dir).as_posix())
    out.replace(model_path)
    shutil.rmtree(tmp_dir)
    print(f"Patched {model_path.name}")


def main() -> None:
    for model_path in sorted(ROOT.glob("v*.keras")):
        patch_keras_file(model_path)

    prod = ROOT / "trained" / "ecosort_production.keras"
    source = ROOT / "v1.3.keras"
    if prod.exists() and source.exists():
        shutil.copy2(source, prod)
        print("Synced trained/ecosort_production.keras from v1.3")
    print("Done")


if __name__ == "__main__":
    main()
