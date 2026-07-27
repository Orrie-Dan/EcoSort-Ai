"""In-process runtime metrics for EcoSort AI monitoring.

Values are process-local and intended as a foundation for future dashboard
and Prometheus exporters.
"""

from __future__ import annotations

import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class RuntimeMetrics:
    """Mutable runtime counters collected by the API process."""

    started_at_utc: str = field(default_factory=_utc_now_iso)
    started_at_monotonic: float = field(default_factory=time.monotonic)
    total_predictions: int = 0
    total_prediction_time_ms: float = 0.0
    failed_predictions: int = 0
    total_uploads: int = 0
    total_uploaded_files: int = 0
    total_retrain_runs: int = 0
    successful_retrains: int = 0
    last_prediction_at_utc: str | None = None
    last_upload_at_utc: str | None = None
    last_retrain_at_utc: str | None = None
    current_model_version: str | None = None

    @property
    def uptime_seconds(self) -> float:
        """Seconds since the metrics collector was initialized."""
        return max(0.0, time.monotonic() - self.started_at_monotonic)

    @property
    def average_prediction_time_ms(self) -> float:
        """Mean successful prediction latency in milliseconds."""
        if self.total_predictions <= 0:
            return 0.0
        return self.total_prediction_time_ms / self.total_predictions

    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot for dashboards / ``/metrics``."""
        payload = asdict(self)
        payload.pop("started_at_monotonic", None)
        payload.update(
            {
                "uptime_seconds": round(self.uptime_seconds, 2),
                "average_prediction_time_ms": round(self.average_prediction_time_ms, 2),
            }
        )
        return payload


class MetricsCollector:
    """Thread-safe collector wrapping :class:`RuntimeMetrics`."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._metrics = RuntimeMetrics()

    def set_model_version(self, version: str) -> None:
        """Record the currently serving model version."""
        with self._lock:
            self._metrics.current_model_version = version

    def record_prediction(self, processing_time_ms: float, *, success: bool = True) -> None:
        """Record a prediction attempt."""
        with self._lock:
            if success:
                self._metrics.total_predictions += 1
                self._metrics.total_prediction_time_ms += float(processing_time_ms)
                self._metrics.last_prediction_at_utc = _utc_now_iso()
            else:
                self._metrics.failed_predictions += 1

    def record_upload(self, file_count: int) -> None:
        """Record a training-data upload batch."""
        with self._lock:
            self._metrics.total_uploads += 1
            self._metrics.total_uploaded_files += int(file_count)
            self._metrics.last_upload_at_utc = _utc_now_iso()

    def record_retrain(self, *, success: bool) -> None:
        """Record a retraining pipeline execution."""
        with self._lock:
            self._metrics.total_retrain_runs += 1
            self._metrics.last_retrain_at_utc = _utc_now_iso()
            if success:
                self._metrics.successful_retrains += 1

    def snapshot(self) -> dict[str, Any]:
        """Thread-safe snapshot of runtime metrics."""
        with self._lock:
            return self._metrics.snapshot()

    def uptime_seconds(self) -> float:
        """Return process uptime in seconds."""
        with self._lock:
            return self._metrics.uptime_seconds


_COLLECTOR: MetricsCollector | None = None
_COLLECTOR_LOCK = threading.Lock()


def get_metrics_collector() -> MetricsCollector:
    """Return the process-wide :class:`MetricsCollector` singleton."""
    global _COLLECTOR
    if _COLLECTOR is None:
        with _COLLECTOR_LOCK:
            if _COLLECTOR is None:
                _COLLECTOR = MetricsCollector()
    return _COLLECTOR


def record_metric(name: str, value: float, **kwargs: Any) -> None:
    """Record a named metric value into the shared collector.

    Supported names: ``prediction_time_ms``, ``upload_files``, ``retrain_success``.
    """
    collector = get_metrics_collector()
    if name == "prediction_time_ms":
        collector.record_prediction(value, success=bool(kwargs.get("success", True)))
    elif name == "upload_files":
        collector.record_upload(int(value))
    elif name == "retrain_success":
        collector.record_retrain(success=bool(value))
    elif name == "model_version":
        collector.set_model_version(str(kwargs.get("version", value)))
    else:
        raise ValueError(f"Unsupported metric name: {name}")
