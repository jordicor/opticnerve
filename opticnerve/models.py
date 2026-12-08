"""Pinned model files for the pet's local perception, kept in <bridge home>/models/.

Each model has one download URL and a SHA-256. 'opticnerve models fetch' downloads the
missing ones and checks them; loading a model checks it again (once per process). A model published
only inside a zip (buffalo_l's recognizer) pins the zip too: the zip is checked, the one file taken
out and checked, and the zip deleted. Nothing is ever downloaded while the pet runs: a missing or
changed file is a ConfigError that says which command fixes it.

Licenses: YuNet is MIT. buffalo_l (InsightFace) is for non-commercial research only: this bridge is
free and non-commercial; anyone who uses it commercially must replace the recognizer (README).
"""

from __future__ import annotations

import hashlib
import os
import tempfile
import threading
import zipfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence

from . import paths
from .errors import ConfigError
from .launcher import cli_name

MODELS_DIR = "models"
DOWNLOAD_TIMEOUT_SECONDS = 60
DOWNLOAD_CHUNK_BYTES = 1 << 16


@dataclass(frozen=True)
class ModelFile:
    """``url`` gives the file itself, or with ``archive_sha256`` a zip holding it as ``member``."""

    name: str
    filename: str
    url: str
    sha256: str
    size: int
    license: str
    purpose: str
    archive_sha256: str = ""
    archive_size: int = 0
    member: str = ""


MODELS: Dict[str, ModelFile] = {
    model.name: model
    for model in (
        ModelFile(
            name="face-yunet",
            filename="face_detection_yunet_2023mar.onnx",
            url="https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
            sha256="8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
            size=232589,
            license="MIT (OpenCV Zoo)",
            purpose="where faces are in a frame and whether they look at the camera (boxes and 5 landmarks, no identity)",
        ),
        # The recognizer of InsightFace's buffalo_l (ArcFace, ResNet-50 on WebFace600K), from its official release.
        # The same SHA-256 as the copy Biography Reimagined pinned on its GPU computer.
        ModelFile(
            name="face-arcface",
            filename="w600k_r50.onnx",
            url="https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip",
            sha256="4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43",
            size=174383860,
            license="non-commercial research only (InsightFace buffalo_l): replace it for any commercial use",
            purpose="who an enrolled face is (people add): a 512-number embedding per face, compared on this computer",
            archive_sha256="80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f",
            archive_size=288621354,
            member="w600k_r50.onnx",
        ),
    )
}

_verified: set = set()
_verified_lock = threading.Lock()


def models_dir() -> Path:
    return paths.home() / MODELS_DIR


def model_file(name: str) -> ModelFile:
    if name not in MODELS:
        raise ConfigError(f"Unknown model: {name}. Known: {', '.join(sorted(MODELS))}")
    return MODELS[name]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(DOWNLOAD_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def model_path(name: str) -> Path:
    """The checked path of an installed model; ConfigError when it is missing or changed."""
    model = model_file(name)
    path = models_dir() / model.filename
    with _verified_lock:
        if path in _verified:
            return path
        if not path.is_file():
            raise ConfigError(f"The {name} model is not installed ({model.purpose}). Run: {cli_name()} models fetch")
        actual = file_sha256(path)
        if actual != model.sha256:
            raise ConfigError(
                f"The {name} model file {path} does not match its pinned SHA-256 (got {actual}). Delete it and run: {cli_name()} models fetch"
            )
        _verified.add(path)
        return path


@lru_cache(maxsize=16)
def _status_hash(path: Path, size: int, mtime_ns: int) -> str:
    """The panel polls status while a download runs. Hash each installed revision once."""
    return file_sha256(path)


def model_status(name: str) -> Dict[str, Any]:
    model = model_file(name)
    path = models_dir() / model.filename
    status = "missing"
    if path.is_file():
        stat = path.stat()
        status = "ok" if _status_hash(path, stat.st_size, stat.st_mtime_ns) == model.sha256 else "changed"
    return {
        "name": model.name,
        "file": str(path),
        "status": status,
        "size": model.size,
        "download_size": model.archive_size or model.size,
        "license": model.license,
        "purpose": model.purpose,
        "url": model.url,
    }


def fetch_model(name: str, *, get: Any = None, progress: Callable[[float], None] | None = None) -> Dict[str, Any]:
    """Download one model unless it is already installed and intact; the file appears only once its hash matches."""
    model = model_file(name)
    target = models_dir() / model.filename
    if target.is_file() and file_sha256(target) == model.sha256:
        return {"name": name, "file": str(target), "fetched": False, "status": "ok"}
    if get is None:
        import requests

        get = requests.get
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, filename = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}-", suffix=".part")
    os.close(fd)
    partial = Path(filename)
    try:
        if model.member:
            # The zip goes to a temporary file the system deletes even if this process is killed.
            with tempfile.TemporaryFile() as archive:
                _download(
                    model.url, archive, model.archive_sha256, f"the {name} model archive", get, model.archive_size, progress
                )
                archive.seek(0)
                digest = hashlib.sha256()
                with zipfile.ZipFile(archive) as bundle, bundle.open(model.member) as source, partial.open("wb") as handle:
                    for chunk in iter(lambda: source.read(DOWNLOAD_CHUNK_BYTES), b""):
                        handle.write(chunk)
                        digest.update(chunk)
            if digest.hexdigest() != model.sha256:
                raise RuntimeError(
                    f"SHA-256 mismatch for {model.member} in the {name} archive: expected {model.sha256}, "
                    f"got {digest.hexdigest()}. Nothing was kept."
                )
        else:
            with partial.open("wb") as handle:
                _download(model.url, handle, model.sha256, f"the {name} model", get, model.size, progress)
        partial.replace(target)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    with _verified_lock:
        _verified.add(target)
    return {"name": name, "file": str(target), "fetched": True, "status": "ok", "sha256": model.sha256}


def _download(
    url: str, handle: Any, sha256: str, what: str, get: Any, size: int, progress: Callable[[float], None] | None
) -> None:
    """Download ``url`` into the open binary file ``handle`` and check its SHA-256."""
    digest = hashlib.sha256()
    received = 0
    with get(url, stream=True, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response:
        if response.status_code >= 400:
            raise RuntimeError(f"Downloading {what} failed with HTTP {response.status_code}: {url}")
        for chunk in response.iter_content(chunk_size=DOWNLOAD_CHUNK_BYTES):
            handle.write(chunk)
            digest.update(chunk)
            if progress is not None:
                received += len(chunk)
                progress(min(1.0, received / size))
    if digest.hexdigest() != sha256:
        raise RuntimeError(f"SHA-256 mismatch for {what}: expected {sha256}, got {digest.hexdigest()}. Nothing was kept.")


def fetch_models(names: Sequence[str] = ()) -> List[Dict[str, Any]]:
    return [fetch_model(name) for name in (names or sorted(MODELS))]
