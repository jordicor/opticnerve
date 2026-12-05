from __future__ import annotations

import json
import ntpath
import os
import shutil
import subprocess
import sys
from datetime import datetime
from typing import Any, List, Optional
from uuid import uuid4

from .errors import ConfigError
from .security import mask_secret

DEFAULT_COMMAND_TIMEOUT_SECONDS = 30
CHOCOLATEY_ROOT = r"C:\ProgramData\chocolatey"
INSTALL_HINTS = {
    "ffmpeg": "winget install --id Gyan.FFmpeg -e (Windows) | brew install ffmpeg (macOS) | sudo apt install ffmpeg (Linux)",
    "ffprobe": "it ships with ffmpeg: winget install --id Gyan.FFmpeg -e | brew install ffmpeg | sudo apt install ffmpeg",
}


def uv_sync_hint(extra: Optional[str] = None) -> str:
    """The uv command that installs what is missing; --inexact keeps the extras already installed."""
    return f"uv sync --inexact --extra {extra}" if extra else "uv sync --inexact"


def missing_executable_error(name: str) -> RuntimeError:
    hint = INSTALL_HINTS.get(name)
    suffix = f". Install it: {hint}" if hint else ""
    return RuntimeError(f"Missing executable: {name}{suffix}")


def chocolatey_shim(name: str) -> Optional[str]:
    """Where PATH finds ``name`` when that is a Chocolatey shim (Windows only), else None.

    A Chocolatey shim runs the real program as its child, and stopping the shim leaves that child
    running: an ffmpeg that keeps a camera stream and its files open after the bridge stopped it.
    """
    if sys.platform != "win32":
        return None
    found = shutil.which(name)
    if found is None:
        return None
    shims = ntpath.join(os.environ.get("ChocolateyInstall") or CHOCOLATEY_ROOT, "bin")
    return found if ntpath.normcase(ntpath.dirname(found)) == ntpath.normcase(shims) else None


def chocolatey_shim_fix(name: str, shim: str) -> str:
    """How to replace the Chocolatey shim ``shim`` of ``name`` with the real program."""
    package = ntpath.join(ntpath.dirname(ntpath.dirname(shim)), "lib", "ffmpeg")
    return f"put the folder of the real {name}.exe (inside {package}) first on PATH, or: winget install --id Gyan.FFmpeg -e"


def require_real_executable(name: str) -> None:
    """Fail before starting ``name`` (ffmpeg, ffplay) for the bridge to stop later, if stopping it would leave it running."""
    shim = chocolatey_shim(name)
    if shim is not None:
        raise ConfigError(
            f"{name} on PATH is a Chocolatey shim ({shim}), which runs the real {name} as a child that keeps running "
            f"after the bridge stops it. Fix: {chocolatey_shim_fix(name, shim)}"
        )


def computer_time() -> str:
    """This computer's time now, ISO 8601 with its UTC offset: the "at" of log records and of its own files."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def now_stamp() -> str:
    """Dated output name component, unique even for simultaneous captures."""
    return f"{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex}"


def run_checked(cmd: List[str], timeout: Optional[float] = None) -> None:
    try:
        subprocess.run(cmd, check=True, timeout=timeout, text=True, capture_output=True)
    except FileNotFoundError as exc:
        raise missing_executable_error(cmd[0]) from exc
    except subprocess.TimeoutExpired as exc:
        safe_cmd = " ".join(mask_secret(arg) for arg in cmd)
        detail = (
            mask_secret((exc.stderr or b"").decode("utf-8", errors="replace"))
            if isinstance(exc.stderr, bytes)
            else mask_secret(exc.stderr or "")
        )
        suffix = f": {detail.strip()}" if detail.strip() else ""
        raise RuntimeError(f"Command timed out after {timeout}s: {safe_cmd}{suffix}") from exc
    except subprocess.CalledProcessError as exc:
        safe_cmd = " ".join(mask_secret(arg) for arg in cmd)
        stderr = mask_secret((exc.stderr or "").strip())
        detail = f": {stderr}" if stderr else ""
        raise RuntimeError(f"Command failed with exit code {exc.returncode}: {safe_cmd}{detail}") from exc


def run_capture(cmd: List[str], timeout: Optional[float] = None) -> str:
    try:
        completed = subprocess.run(cmd, check=True, text=True, capture_output=True, timeout=timeout)
    except FileNotFoundError as exc:
        raise missing_executable_error(cmd[0]) from exc
    except subprocess.TimeoutExpired as exc:
        safe_cmd = " ".join(mask_secret(arg) for arg in cmd)
        stderr = exc.stderr or ""
        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", errors="replace")
        detail = f": {mask_secret(str(stderr)).strip()}" if str(stderr).strip() else ""
        raise RuntimeError(f"Command timed out after {timeout}s: {safe_cmd}{detail}") from exc
    except subprocess.CalledProcessError as exc:
        stderr = mask_secret(exc.stderr.strip())
        detail = f": {stderr}" if stderr else ""
        raise RuntimeError(f"Command failed with exit code {exc.returncode}{detail}") from exc
    return completed.stdout


def audio_duration_seconds(audio_path: str) -> float:
    output = run_capture(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            audio_path,
        ],
        timeout=15,
    ).strip()
    try:
        return float(output)
    except ValueError as exc:
        raise RuntimeError(f"Could not read audio duration for {audio_path}: {output}") from exc


def print_json(data: Any) -> None:
    print(json.dumps(data, indent=2, ensure_ascii=False))
