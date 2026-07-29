"""Tests for training-data path normalization and validation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.utils.training_data import (
    normalize_split_path,
    resolve_image_path,
    rewrite_split_manifests,
    validate_training_dataset,
)


def test_normalize_windows_absolute_path(tmp_path: Path) -> None:
    raw = r"D:\datasets\waste\plastic\123.jpg"
    # Without an embedded data/ marker, keep a cleaned POSIX-ish form.
    assert "\\" not in normalize_split_path(raw, project_root=tmp_path)


def test_normalize_embedded_data_raw_segment(tmp_path: Path) -> None:
    raw = r"D:\school\ML\Pipeline\Summative\ecosort-ai\data\raw\dataset-resized\plastic\a.jpg"
    assert (
        normalize_split_path(raw, project_root=tmp_path)
        == "data/raw/dataset-resized/plastic/a.jpg"
    )


def test_normalize_prefers_relative_hint(tmp_path: Path) -> None:
    raw = r"D:\elsewhere\plastic\a.jpg"
    hint = r"data\raw\plastic\a.jpg"
    assert (
        normalize_split_path(raw, project_root=tmp_path, relative_hint=hint)
        == "data/raw/plastic/a.jpg"
    )


def test_resolve_image_path_with_custom_data_dir(tmp_path: Path) -> None:
    project = tmp_path / "project"
    data_dir = tmp_path / "disk"
    image = data_dir / "raw" / "plastic" / "a.jpg"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"fake")

    resolved = resolve_image_path(
        "data/raw/plastic/a.jpg",
        project_root=project,
        data_dir=data_dir,
    )
    assert resolved == image.resolve()


def test_validate_and_rewrite_manifests(tmp_path: Path) -> None:
    project = tmp_path / "project"
    data_dir = project / "data"
    splits = data_dir / "processed" / "splits"
    image = data_dir / "raw" / "plastic" / "a.jpg"
    image.parent.mkdir(parents=True)
    splits.mkdir(parents=True)
    image.write_bytes(b"x")

    win_path = r"D:\school\project\data\raw\plastic\a.jpg"
    for name in ("train", "val", "test"):
        pd.DataFrame(
            {
                "class_name": ["plastic"],
                "path": [win_path],
                "relative_path": [r"data\raw\plastic\a.jpg"],
            }
        ).to_csv(splits / f"{name}.csv", index=False)

    rewrite_split_manifests(splits, project_root=project, data_dir=data_dir)
    rewritten = pd.read_csv(splits / "train.csv")
    assert rewritten.loc[0, "path"] == "data/raw/plastic/a.jpg"

    report = validate_training_dataset(data_dir=data_dir, project_root=project)
    assert report.ok
    assert report.image_count == 1
    assert "✓ Train split found" in report.messages
