"""Retraining service – synchronous runner with async-ready job shape."""

from __future__ import annotations

import threading
from typing import Any, Literal

from src.monitoring.logger import get_logger
from src.monitoring.metrics import get_metrics_collector
from src.prediction.predictor import get_predictor
from src.retraining.pipeline import run_retraining_pipeline
from src.retraining.validator import AcceptanceCriteria
from src.training.trainer import TrainConfig

logger = get_logger("ecosort.services.retraining")

JobMode = Literal["sync", "async"]


class RetrainingService:
    """Trigger and track model retraining jobs.

    The public API currently executes jobs synchronously but returns a job
    payload that can later be produced by a background worker without changing
    the HTTP contract.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._metrics = get_metrics_collector()

    def start_retraining(
        self,
        *,
        mode: JobMode = "sync",
        epochs: int = 3,
        dry_run: bool = False,
        bump: str = "minor",
    ) -> dict[str, Any]:
        """Start a retraining job.

        Args:
            mode: ``sync`` runs inline; ``async`` is reserved for a future worker.
            epochs: Training epochs for the retrain cycle.
            dry_run: Validate/merge only; skip training and promotion.
            bump: Version bump strategy (``minor`` or ``major``).
        """
        if mode == "async":
            # Placeholder contract for later Celery / BackgroundTasks integration.
            raise NotImplementedError(
                "Async retraining is reserved for a later phase. "
                "Call with mode='sync' for now."
            )

        with self._lock:
            train_config = TrainConfig(
                epochs=epochs,
                batch_size=16,
                learning_rate=1e-4,
                early_stopping_patience=2,
                reduce_lr_patience=1,
                use_augmentation=True,
            )
            try:
                result = run_retraining_pipeline(
                    train_config=train_config,
                    acceptance=AcceptanceCriteria(),
                    bump=bump,
                    dry_run=dry_run,
                )
                success = bool(result.get("promoted")) or result.get("status") == "dry_run"
                self._metrics.record_retrain(success=success)
                if result.get("promoted"):
                    get_predictor().reload()
                    self._metrics.set_model_version(str(result.get("model_version")))
                job_id = str(result["job_id"])
                self._jobs[job_id] = result
                logger.info(
                    "Retraining finished job_id=%s status=%s promoted=%s",
                    job_id,
                    result.get("status"),
                    result.get("promoted"),
                )
                return result
            except Exception:
                self._metrics.record_retrain(success=False)
                logger.exception("Retraining failed")
                raise

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        """Return a previously recorded job payload if present."""
        return self._jobs.get(job_id)
