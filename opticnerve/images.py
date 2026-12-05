from __future__ import annotations

import mimetypes
from pathlib import Path
from typing import Optional

from .errors import ConfigError

MAX_SNAPSHOT_BYTES = 10 * 1024 * 1024


def image_mime_from_magic(data: bytes) -> Optional[str]:
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def resolve_existing_snapshot_path(path: Path) -> Path:
    resolved = path.expanduser()
    if not resolved.is_absolute():
        resolved = Path.cwd() / resolved
    if not resolved.exists():
        raise RuntimeError(f"Snapshot file does not exist: {resolved}")
    if not resolved.is_file():
        raise RuntimeError(f"Snapshot path is not a file: {resolved}")
    return resolved


def validate_snapshot_image_path(
    path: Path,
    max_bytes: int = MAX_SNAPSHOT_BYTES,
) -> tuple[Path, str, int]:
    resolved = resolve_existing_snapshot_path(path)
    size = resolved.stat().st_size
    if size <= 0:
        raise ConfigError("Snapshot file is empty")
    if size > max_bytes:
        raise ConfigError(f"Snapshot file is too large; max {max_bytes} bytes")
    with resolved.open("rb") as handle:
        header = handle.read(16)
    detected_mime = image_mime_from_magic(header)
    if detected_mime is None:
        raise ConfigError("Snapshot file must be a real JPEG, PNG or WebP image")
    extension_mime = mimetypes.guess_type(str(resolved))[0]
    if extension_mime is not None and extension_mime != detected_mime:
        raise ConfigError("Snapshot file extension does not match its image type")
    if detected_mime not in {"image/jpeg", "image/png", "image/webp"}:
        raise ConfigError("Snapshot file must be JPEG, PNG or WebP")
    return resolved, detected_mime, size


def read_snapshot_image(path: Path, max_bytes: int = MAX_SNAPSHOT_BYTES) -> tuple[Path, bytes, str]:
    resolved, detected_mime, _ = validate_snapshot_image_path(path, max_bytes)
    data = resolved.read_bytes()
    if len(data) > max_bytes:
        raise ConfigError(f"Snapshot file is too large; max {max_bytes} bytes")
    if image_mime_from_magic(data) != detected_mime:
        raise ConfigError("Snapshot file changed while it was being read")
    return resolved, data, detected_mime
