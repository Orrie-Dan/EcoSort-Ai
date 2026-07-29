"""Shared helpers for downloading and extracting deploy artifacts."""

from __future__ import annotations

import zipfile
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class ArtifactDownloadError(RuntimeError):
    """Raised when an artifact cannot be downloaded or extracted cleanly."""


def download_url(url: str, dest: Path, *, timeout: int = 600, label: str = "artifact") -> None:
    """Stream ``url`` to ``dest``, raising clear errors on failure."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = Request(url, headers={"User-Agent": "ecosort-ai-fetch/1.0"})
    try:
        with urlopen(req, timeout=timeout) as resp, dest.open("wb") as out:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
    except HTTPError as exc:
        raise ArtifactDownloadError(
            f"Failed to download {label}: HTTP {exc.code} for {url}"
        ) from exc
    except URLError as exc:
        raise ArtifactDownloadError(
            f"Network failure downloading {label} from {url}: {exc.reason}"
        ) from exc
    except OSError as exc:
        err = getattr(exc, "errno", None)
        if err == 28:  # ENOSPC
            raise ArtifactDownloadError(
                f"Disk full while downloading {label} to {dest}"
            ) from exc
        raise ArtifactDownloadError(
            f"Permission or I/O error downloading {label} to {dest}: {exc}"
        ) from exc

    if not dest.exists() or dest.stat().st_size == 0:
        raise ArtifactDownloadError(f"Download of {label} produced an empty file: {dest}")


def verify_zip_archive(archive: Path, *, label: str = "artifact") -> list[str]:
    """Confirm ``archive`` is a readable zip; return member names."""
    if not archive.exists():
        raise ArtifactDownloadError(f"Missing zip for {label}: {archive}")
    if not zipfile.is_zipfile(archive):
        raise ArtifactDownloadError(
            f"Invalid zip for {label}: {archive} is not a zip archive "
            f"({archive.stat().st_size:,} bytes)."
        )
    try:
        with zipfile.ZipFile(archive, "r") as zf:
            bad = zf.testzip()
            if bad is not None:
                raise ArtifactDownloadError(
                    f"Corrupted zip for {label}: CRC failure on member '{bad}'."
                )
            names = zf.namelist()
    except zipfile.BadZipFile as exc:
        raise ArtifactDownloadError(f"Invalid zip for {label}: {exc}") from exc
    if not names:
        raise ArtifactDownloadError(f"Zip for {label} is empty: {archive}")
    return names


def safe_extract_zip(archive: Path, destination: Path, *, label: str = "artifact") -> None:
    """Extract ``archive`` into ``destination`` with zip-slip protection."""
    destination.mkdir(parents=True, exist_ok=True)
    dest_root = destination.resolve()
    try:
        with zipfile.ZipFile(archive, "r") as zf:
            for info in zf.infolist():
                member = info.filename
                if not member or member.endswith("/"):
                    continue
                target = (destination / member).resolve()
                try:
                    target.relative_to(dest_root)
                except ValueError as exc:
                    raise ArtifactDownloadError(
                        f"Refusing to extract unsafe zip member '{member}' "
                        f"outside {destination} ({label})."
                    ) from exc
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as src, target.open("wb") as out:
                    out.write(src.read())
    except PermissionError as exc:
        raise ArtifactDownloadError(
            f"Permission denied extracting {label} into {destination}: {exc}"
        ) from exc
    except OSError as exc:
        err = getattr(exc, "errno", None)
        if err == 28:
            raise ArtifactDownloadError(
                f"Disk full while extracting {label} into {destination}"
            ) from exc
        raise ArtifactDownloadError(
            f"I/O error extracting {label} into {destination}: {exc}"
        ) from exc
