"""Pydantic request/response schemas for the EcoSort AI API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class RootInfoResponse(BaseModel):
    """Basic API identity payload for ``GET /``."""

    project_name: str
    api_version: str
    model_version: str | None = None
    status: str = "operational"


class HealthResponse(BaseModel):
    """Health-check response body."""

    status: str = Field(..., description="ok | degraded | error")
    service: str
    model_loaded: bool
    model_version: str | None = None
    uptime_seconds: float
    timestamp: str


class ModelMetricsResponse(BaseModel):
    """Training/evaluation metrics sourced from model metadata."""

    model_version: str
    training_date: str | None = None
    number_of_classes: int
    input_image_size: int
    accuracy: float | None = None
    precision: float | None = None
    recall: float | None = None
    f1_score: float | None = None
    class_names: list[str] | None = None


class PredictionResponse(BaseModel):
    """Single-image prediction response."""

    prediction: str
    confidence: float = Field(..., description="Confidence percentage 0-100.")
    recommended_bin: str
    model_version: str
    processing_time_ms: float
    category: str | None = None
    class_probabilities: dict[str, float] | None = None


class UploadSummaryResponse(BaseModel):
    """Multi-file training upload summary."""

    accepted: int
    rejected: int
    duplicates: int
    class_name: str | None = None
    saved_files: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    upload_directory: str | None = None


class RetrainRequest(BaseModel):
    """Optional body for ``POST /retrain``."""

    mode: str = Field(default="sync", description="sync now; async reserved.")
    epochs: int = Field(default=3, ge=1, le=50)
    dry_run: bool = False
    bump: str = Field(default="minor", description="minor | major")


class RetrainResponse(BaseModel):
    """Retraining job summary (sync today; async-ready shape)."""

    job_id: str
    status: str
    promoted: bool = False
    model_version: str | None = None
    started_at_utc: str | None = None
    finished_at_utc: str | None = None
    candidate_metrics: dict[str, Any] | None = None
    baseline_metrics: dict[str, Any] | None = None
    acceptance_reasons: list[str] | None = None
    uploaded_images_merged: int | None = None
    merged_train_size: int | None = None
    detail: dict[str, Any] | None = None


class ModelInfoResponse(BaseModel):
    """Active production model card."""

    active_model: str
    model_version: str
    creation_date: str | None = None
    total_classes: int
    class_names: list[str] | None = None
    input_dimensions: list[int]
    training_metrics: dict[str, float | None]


class ErrorResponse(BaseModel):
    """Standard error envelope."""

    detail: str
    error_type: str | None = None
