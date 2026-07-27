"""Structured logging utilities for EcoSort AI."""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Literal

from src.config.paths import LOGS_DIR, ensure_directories
from src.config.settings import Settings, get_settings

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]


def setup_logger(
    name: str = "ecosort",
    settings: Settings | None = None,
    log_file: str | Path | None = "ecosort_api.log",
) -> logging.Logger:
    """Configure and return a project logger.

    Logs are emitted to stdout and optionally rotated under ``logs/``.

    Args:
        name: Logger name.
        settings: Optional settings instance; defaults to cached settings.
        log_file: Filename or path for the file handler. ``None`` disables it.

    Returns:
        A configured :class:`logging.Logger`.
    """
    cfg = settings or get_settings()
    logger = logging.getLogger(name)

    if logger.handlers:
        return logger

    level = getattr(logging, cfg.log_level.upper(), logging.INFO)
    logger.setLevel(level)
    logger.propagate = False

    if cfg.log_format == "json":
        formatter = logging.Formatter(
            '{"time":"%(asctime)s","level":"%(levelname)s",'
            '"logger":"%(name)s","message":"%(message)s"}'
        )
    else:
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
        )

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setLevel(level)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_file is not None:
        ensure_directories(cfg)
        path = Path(log_file)
        if not path.is_absolute():
            path = LOGS_DIR / path
        path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            path,
            maxBytes=5_000_000,
            backupCount=5,
            encoding="utf-8",
        )
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str = "ecosort") -> logging.Logger:
    """Return an existing logger or create one with default settings."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        return setup_logger(name=name)
    return logger
