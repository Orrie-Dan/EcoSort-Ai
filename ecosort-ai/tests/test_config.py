"""Smoke tests for Phase 1 project foundation."""

from __future__ import annotations

from pathlib import Path

from src import __app_name__, __version__
from src.config import PROJECT_ROOT, ensure_directories, get_settings


def test_package_metadata() -> None:
    """Package version and name should be defined."""
    assert __version__ == "0.1.0"
    assert __app_name__ == "EcoSort AI"


def test_settings_defaults() -> None:
    """Default settings should expose expected waste classes."""
    settings = get_settings()
    assert settings.num_classes == 4
    assert "Recyclable" in settings.class_name_list()
    assert settings.app_port == 8000


def test_project_root_exists() -> None:
    """Project root should resolve to the ecosort-ai directory."""
    assert PROJECT_ROOT.exists()
    assert (PROJECT_ROOT / "src").is_dir()
    assert (PROJECT_ROOT / "requirements.txt").is_file()


def test_ensure_directories() -> None:
    """ensure_directories should create expected path keys."""
    paths = ensure_directories()
    assert "uploads" in paths
    assert "trained_models" in paths
    assert "logs" in paths
    assert isinstance(paths["project_root"], Path)
