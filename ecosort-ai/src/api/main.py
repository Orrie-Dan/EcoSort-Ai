"""FastAPI application entry point for EcoSort AI.

Run locally::

    uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.api.routes import API_VERSION, router
from src.config import ensure_directories, get_settings
from src.monitoring.logger import get_logger, setup_logger
from src.monitoring.metrics import get_metrics_collector
from src.utils.model_registry import resolve_active_model

settings = get_settings()
logger = setup_logger("ecosort", settings=settings)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Application startup / shutdown hooks."""
    ensure_directories(settings)
    get_metrics_collector()
    try:
        info = resolve_active_model()
        get_metrics_collector().set_model_version(info.version)
        logger.info("Active production model resolved version=%s", info.version)
    except FileNotFoundError:
        logger.warning("No production model available at startup.")
    yield
    logger.info("EcoSort AI API shutting down.")


app = FastAPI(
    title=settings.app_name,
    version=API_VERSION,
    description=(
        "EcoSort AI production API for waste-image classification, "
        "training-data upload, metrics, and controlled model retraining."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list() or ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    _request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    """Return a consistent validation error envelope."""
    logger.warning("Request validation failed: %s", exc.errors())
    return JSONResponse(
        status_code=422,
        content={
            "detail": "Request validation failed.",
            "error_type": "validation_error",
            "errors": exc.errors(),
        },
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(
    _request: Request,
    exc: Exception,
) -> JSONResponse:
    """Catch-all handler so clients never see raw stack traces."""
    logger.exception("Unhandled API error: %s", exc)
    return JSONResponse(
        status_code=500,
        content={
            "detail": "Internal server error.",
            "error_type": type(exc).__name__,
        },
    )


def create_app() -> FastAPI:
    """Factory helper for tests and alternative runners."""
    return app


def get_app_info() -> dict[str, Any]:
    """Return basic app metadata (used by notebooks / smoke checks)."""
    return {
        "title": app.title,
        "version": app.version,
        "openapi_url": app.openapi_url,
    }
