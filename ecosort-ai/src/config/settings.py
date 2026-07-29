"""Application settings loaded from environment variables."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator


def _load_env_file() -> None:
    """Load `.env` from the project root if present."""
    project_root = Path(__file__).resolve().parents[2]
    env_path = project_root / ".env"
    if env_path.exists():
        load_dotenv(env_path)
    else:
        load_dotenv()


def _env(key: str, default: str) -> str:
    """Read an environment variable with a string default."""
    return os.getenv(key, default)


def _env_bool(key: str, default: bool) -> bool:
    """Parse a boolean environment variable."""
    raw = os.getenv(key)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(key: str, default: int) -> int:
    """Parse an integer environment variable."""
    raw = os.getenv(key)
    if raw is None or raw.strip() == "":
        return default
    return int(raw)


def _env_float(key: str, default: float) -> float:
    """Parse a float environment variable."""
    raw = os.getenv(key)
    if raw is None or raw.strip() == "":
        return default
    return float(raw)


class Settings(BaseModel):
    """Central runtime configuration for EcoSort AI.

    Values are loaded from environment variables and an optional `.env` file.
    Path defaults are resolved via :mod:`src.config.paths` when left empty.
    """

    # Application
    app_name: str = Field(default="EcoSort AI", description="Human-readable app name.")
    app_env: Literal["development", "staging", "production"] = Field(
        default="development",
        description="Deployment environment identifier.",
    )
    app_debug: bool = Field(default=True, description="Enable debug mode.")
    app_host: str = Field(default="0.0.0.0", description="API bind host.")
    app_port: int = Field(default=8000, ge=1, le=65535, description="API bind port.")

    # API
    api_prefix: str = Field(default="/api/v1", description="HTTP API route prefix.")
    cors_origins: str = Field(
        default="http://localhost:3000,http://127.0.0.1:3000",
        description="Comma-separated list of allowed CORS origins.",
    )

    # Optional path overrides (empty => use paths.py defaults)
    data_dir: str = Field(
        default="",
        description="Override for data root directory (use a Render persistent disk mount).",
    )
    models_dir: str = Field(
        default="",
        description="Override for models root directory (persist promoted weights).",
    )
    logs_dir: str = Field(default="", description="Override for logs directory.")
    uploads_dir: str = Field(
        default="",
        description="Override for uploads directory (labeled retrain images).",
    )
    reports_dir: str = Field(default="", description="Override for reports directory.")

    # Cloud artifact URLs (Render / empty ephemeral disks)
    dataset_bundle_url: str = Field(
        default="",
        description="Zip URL for training data (raw + processed/splits). Alias: TRAINING_DATA_URL.",
    )
    model_bundle_url: str = Field(
        default="",
        description="Zip URL for production model weights + metadata.",
    )

    # Model / training defaults (consumed in later phases)
    model_name: str = Field(default="ecosort_classifier", description="Model artifact name.")
    image_size: int = Field(default=224, ge=32, description="Input image size (square).")
    batch_size: int = Field(default=32, ge=1, description="Default training/inference batch size.")
    num_classes: int = Field(default=6, ge=2, description="Number of waste classes.")
    class_names: str = Field(
        default="cardboard,glass,metal,paper,plastic,trash",
        description="Comma-separated class labels.",
    )
    api_version: str = Field(default="1.0.0", description="Public API version string.")
    learning_rate: float = Field(default=1e-3, gt=0, description="Default optimizer learning rate.")
    epochs: int = Field(default=50, ge=1, description="Default training epochs.")
    seed: int = Field(default=42, description="Global random seed.")

    # Logging
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO",
        description="Application log level.",
    )
    log_format: Literal["json", "text"] = Field(
        default="json",
        description="Log output format.",
    )

    @field_validator("cors_origins", mode="before")
    @classmethod
    def strip_cors(cls, value: object) -> object:
        """Normalize CORS origin string whitespace."""
        if isinstance(value, str):
            return ",".join(part.strip() for part in value.split(",") if part.strip())
        return value

    def cors_origin_list(self) -> list[str]:
        """Return CORS origins as a list."""
        if not self.cors_origins:
            return []
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    def class_name_list(self) -> list[str]:
        """Return waste class labels as a list."""
        return [name.strip() for name in self.class_names.split(",") if name.strip()]

    @classmethod
    def from_env(cls) -> Settings:
        """Construct settings from the process environment."""
        _load_env_file()
        return cls(
            app_name=_env("APP_NAME", "EcoSort AI"),
            app_env=_env("APP_ENV", "development"),  # type: ignore[arg-type]
            app_debug=_env_bool("APP_DEBUG", True),
            app_host=_env("APP_HOST", "0.0.0.0"),
            app_port=_env_int("APP_PORT", 8000),
            api_prefix=_env("API_PREFIX", "/api/v1"),
            cors_origins=_env(
                "CORS_ORIGINS",
                "http://localhost:3000,http://127.0.0.1:3000",
            ),
            data_dir=_env("DATA_DIR", ""),
            models_dir=_env("MODELS_DIR", ""),
            logs_dir=_env("LOGS_DIR", ""),
            uploads_dir=_env("UPLOADS_DIR", ""),
            reports_dir=_env("REPORTS_DIR", ""),
            dataset_bundle_url=(
                _env("DATASET_BUNDLE_URL", "") or _env("TRAINING_DATA_URL", "")
            ),
            model_bundle_url=_env("MODEL_BUNDLE_URL", ""),
            model_name=_env("MODEL_NAME", "ecosort_classifier"),
            image_size=_env_int("IMAGE_SIZE", 224),
            batch_size=_env_int("BATCH_SIZE", 32),
            num_classes=_env_int("NUM_CLASSES", 6),
            class_names=_env(
                "CLASS_NAMES",
                "cardboard,glass,metal,paper,plastic,trash",
            ),
            api_version=_env("API_VERSION", "1.0.0"),
            learning_rate=_env_float("LEARNING_RATE", 1e-3),
            epochs=_env_int("EPOCHS", 50),
            seed=_env_int("SEED", 42),
            log_level=_env("LOG_LEVEL", "INFO"),  # type: ignore[arg-type]
            log_format=_env("LOG_FORMAT", "json"),  # type: ignore[arg-type]
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached :class:`Settings` instance."""
    return Settings.from_env()
