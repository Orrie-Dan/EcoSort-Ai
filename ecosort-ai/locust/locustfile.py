"""Locust load-testing scenarios for the EcoSort AI prediction API.

Floods ``POST /predict`` with real waste images and lightly samples ``/health``
so uptime and inference latency are both visible in Locust reports.

Usage (from project root)::

    locust -f locust/locustfile.py --host http://127.0.0.1:8000

Headless example::

    locust -f locust/locustfile.py --host http://127.0.0.1:8000 \\
        --users 20 --spawn-rate 5 --run-time 60s --headless \\
        --csv reports/metrics/locust_1container
"""

from __future__ import annotations

import os
import random
from pathlib import Path

from locust import HttpUser, between, events, task

# Project root: ecosort-ai/ (parent of locust/)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IMAGE_ROOT = PROJECT_ROOT / "data" / "raw" / "dataset-resized"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _discover_sample_images(limit: int = 40) -> list[Path]:
    """Collect a small pool of on-disk waste images for multipart uploads."""
    root = Path(os.environ.get("LOCUST_IMAGE_DIR", str(DEFAULT_IMAGE_ROOT)))
    if not root.exists():
        return []

    images: list[Path] = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            images.append(path)
            if len(images) >= limit:
                break
    return images


SAMPLE_IMAGES = _discover_sample_images()


@events.init.add_listener
def _on_locust_init(environment, **_kwargs) -> None:  # noqa: ANN001
    """Fail fast in headless runs when no images are available for /predict."""
    if not SAMPLE_IMAGES:
        environment.runner.quit()
        raise RuntimeError(
            "No sample images found for Locust. Expected files under "
            f"{DEFAULT_IMAGE_ROOT} or set LOCUST_IMAGE_DIR."
        )


class EcoSortUser(HttpUser):
    """Simulated client that mostly exercises prediction under load."""

    wait_time = between(0.2, 1.0)

    @task(10)
    def predict_image(self) -> None:
        """Upload one random waste image to ``POST /predict``."""
        image_path = random.choice(SAMPLE_IMAGES)
        with image_path.open("rb") as handle:
            files = {
                "file": (image_path.name, handle, "image/jpeg"),
            }
            with self.client.post(
                "/predict",
                files=files,
                name="/predict",
                catch_response=True,
            ) as response:
                if response.status_code != 200:
                    response.failure(
                        f"predict failed status={response.status_code} body={response.text[:200]}"
                    )
                    return
                try:
                    payload = response.json()
                except ValueError:
                    response.failure("predict returned non-JSON body")
                    return
                if "predicted_class" not in payload and "class_name" not in payload:
                    # Accept either schema field used by the API response model.
                    if "prediction" not in payload:
                        response.failure(f"unexpected predict payload keys={list(payload)[:8]}")
                        return
                response.success()

    @task(1)
    def health_check(self) -> None:
        """Light health traffic for uptime signal alongside predictions."""
        self.client.get("/health", name="/health")
