"""HTTP route handlers for the EcoSort AI production API.

Business logic lives in services; this module only wires HTTP concerns.
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from src.api.dependencies import (
    get_metrics_service,
    get_prediction_service,
    get_retraining_service,
    get_upload_service,
)
from src.api.schemas import (
    HealthResponse,
    ModelInfoResponse,
    ModelMetricsResponse,
    PredictionResponse,
    RetrainRequest,
    RetrainResponse,
    RootInfoResponse,
    UploadSummaryResponse,
)
from src.config import get_settings
from src.monitoring.health import build_health_payload
from src.monitoring.logger import get_logger
from src.services.metrics_service import MetricsService
from src.services.prediction_service import PredictionService
from src.services.retraining_service import RetrainingService
from src.services.upload_service import UploadService
from src.utils.model_registry import resolve_active_model

logger = get_logger("ecosort.api")
router = APIRouter()

API_VERSION = "1.0.0"


@router.get("/", response_model=RootInfoResponse, tags=["system"])
def root_info() -> RootInfoResponse:
    """Return basic API identity and active model version."""
    settings = get_settings()
    model_version: str | None
    try:
        model_version = resolve_active_model().version
        status_value = "operational"
    except FileNotFoundError:
        model_version = None
        status_value = "model_unavailable"

    return RootInfoResponse(
        project_name=settings.app_name,
        api_version=API_VERSION,
        model_version=model_version,
        status=status_value,
    )


@router.get("/health", response_model=HealthResponse, tags=["system"])
def health_check() -> HealthResponse:
    """Verify that the prediction service and model are operational."""
    payload = build_health_payload(attempt_model_load=True)
    return HealthResponse(**payload)


@router.get("/metrics", response_model=ModelMetricsResponse, tags=["monitoring"])
def metrics(
    service: Annotated[MetricsService, Depends(get_metrics_service)],
) -> ModelMetricsResponse:
    """Return model-card metrics loaded from active metadata."""
    try:
        payload = service.get_model_metrics()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return ModelMetricsResponse(**payload)


@router.get("/model", response_model=ModelInfoResponse, tags=["model"])
def model_info(
    service: Annotated[PredictionService, Depends(get_prediction_service)],
) -> ModelInfoResponse:
    """Return active production model details."""
    try:
        payload = service.model_info()
    except Exception as exc:  # noqa: BLE001 - surface load failures as 503
        logger.exception("Failed to load model info")
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return ModelInfoResponse(**payload)


@router.post("/predict", response_model=PredictionResponse, tags=["prediction"])
async def predict_image(
    service: Annotated[PredictionService, Depends(get_prediction_service)],
    file: UploadFile = File(..., description="Waste image to classify."),
    include_probabilities: bool = False,
) -> PredictionResponse:
    """Classify a single uploaded waste image."""
    data = await file.read()
    try:
        result = service.predict_bytes(
            data,
            filename=file.filename,
            content_type=file.content_type,
            include_probabilities=include_probabilities,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Prediction endpoint failure")
        raise HTTPException(status_code=500, detail="Prediction failed.") from exc

    return PredictionResponse(**result.to_dict(include_probabilities=include_probabilities))


@router.post(
    "/upload-training-data",
    response_model=UploadSummaryResponse,
    tags=["data"],
)
async def upload_training_data(
    service: Annotated[UploadService, Depends(get_upload_service)],
    files: list[UploadFile] = File(..., description="One or more training images."),
    class_name: str = Form(..., description="Target class label for the batch."),
) -> UploadSummaryResponse:
    """Store validated labeled images under ``data/uploads/{class}/``.

    Does **not** trigger retraining automatically.
    """
    if not files:
        raise HTTPException(status_code=400, detail="At least one file is required.")

    payloads: list[tuple[str, bytes, str | None]] = []
    for upload in files:
        content = await upload.read()
        payloads.append((upload.filename or "image.jpg", content, upload.content_type))

    summary = service.save_training_images(payloads, class_name=class_name)
    if summary.accepted == 0 and summary.errors:
        # Still return 200 with summary when partial validation fails is nicer;
        # use 400 only when the class itself is invalid.
        if summary.class_name and "Unknown class_name" in summary.errors[0]:
            raise HTTPException(status_code=400, detail=summary.errors[0])
    return UploadSummaryResponse(**summary.to_dict())


@router.post("/retrain", response_model=RetrainResponse, tags=["retraining"])
def retrain_model(
    service: Annotated[RetrainingService, Depends(get_retraining_service)],
    body: RetrainRequest | None = None,
) -> RetrainResponse:
    """Trigger the retraining pipeline (synchronous; async-ready contract)."""
    request = body or RetrainRequest()
    try:
        result = service.start_retraining(
            mode=request.mode,  # type: ignore[arg-type]
            epochs=request.epochs,
            dry_run=request.dry_run,
            bump=request.bump,
        )
    except NotImplementedError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Retrain endpoint failure")
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return RetrainResponse(
        job_id=str(result.get("job_id")),
        status=str(result.get("status")),
        promoted=bool(result.get("promoted")),
        model_version=result.get("model_version"),
        started_at_utc=result.get("started_at_utc"),
        finished_at_utc=result.get("finished_at_utc"),
        candidate_metrics=result.get("candidate_metrics"),
        baseline_metrics=result.get("baseline_metrics"),
        acceptance_reasons=result.get("acceptance_reasons"),
        uploaded_images_merged=result.get("uploaded_images_merged"),
        merged_train_size=result.get("merged_train_size"),
        detail=result,
    )


@router.get("/runtime-metrics", tags=["monitoring"], include_in_schema=True)
def runtime_metrics(
    service: Annotated[MetricsService, Depends(get_metrics_service)],
) -> dict[str, Any]:
    """Return process-local runtime counters (dashboard foundation)."""
    return service.get_runtime_metrics()
