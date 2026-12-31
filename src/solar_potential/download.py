"""Download the published measurement files and record their checksums."""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import zipfile
from collections.abc import Iterable
from pathlib import Path

import requests

from solar_potential.config import Station

logger = logging.getLogger(__name__)

CHECKSUM_FILE = Path("configs/checksums.json")


class ChecksumError(RuntimeError):
    """A file differs from the one the published results were computed from."""


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_checksums(path: Path = CHECKSUM_FILE) -> dict[str, str]:
    return json.loads(path.read_text()) if path.exists() else {}


def verify(path: Path, checksums: dict[str, str]) -> None:
    expected = checksums.get(path.name)
    if expected is None:
        logger.warning("No recorded checksum for %s", path.name)
    elif sha256(path) != expected:
        raise ChecksumError(
            f"{path.name} does not match its recorded checksum. Delete it and download again; "
            "if it still differs, the publisher has changed the file and results may change."
        )


def fetch(url: str, target: Path, timeout: int = 60) -> None:
    """Stream to a temporary name first, so an interrupted download is never mistaken for data."""
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    with requests.get(url, stream=True, timeout=timeout) as response:
        response.raise_for_status()
        with partial.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1 << 20):
                handle.write(chunk)
    partial.replace(target)


def download_archive(
    url: str, stations: Iterable[Station], raw_dir: Path, checksums: dict[str, str]
) -> list[Path]:
    """Fetch the archive if any station file is absent, then verify every file."""
    paths = [raw_dir / station.file for station in stations]
    absent = [path for path in paths if not path.exists()]
    if absent:
        logger.info("Downloading %s", url)
        archive = raw_dir / "archive.zip"
        fetch(url, archive)
        with zipfile.ZipFile(archive) as bundle:
            for path in absent:
                # Read by exact name: nothing else in the archive can reach the disk.
                with bundle.open(path.name) as source, path.open("wb") as target:
                    shutil.copyfileobj(source, target)
        archive.unlink()
    for path in paths:
        verify(path, checksums)
    return paths
