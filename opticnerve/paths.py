"""Filesystem locations: the user's bridge home and the packaged default data.

All private, per-user state (.env, camera profiles, password files, captures,
cached voice lines, runtime files) lives in one "home" directory outside the
source tree, so a public checkout never mixes code with personal data.

Resolution order for the home directory:
  1. ``--home`` on the command line (``set_home``),
  2. the ``OPTICNERVE_HOME`` environment variable,
  3. the per-user config directory from platformdirs (``default_home``).

Each camera keeps its own house (map, diary, panorama): in the home itself for the camera of the .env,
in cameras/<profile>/ for a camera profile from cameras.json (camera_dir); its place keeps the
conversations and what the pet knows there (store.py). Its body lock and transcript are runtime files
of its own (camera_runtime_file), so cameras run at once.

go2rtc refuses to play files whose path contains spaces unless they are named
relative to its working directory (see speaker.go2rtc_file_path), so the default
avoids macOS's "Application Support" folder and uses the XDG layout (~/.config) there.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Optional

from platformdirs import user_config_path
from platformdirs.unix import Unix

from .errors import ConfigError

APP_NAME = "opticnerve"
HOME_ENV = "OPTICNERVE_HOME"
PACKAGE_DIR = Path(__file__).resolve().parent
DATA_DIR = PACKAGE_DIR / "data"

_home_override: Optional[Path] = None
CAMERAS_DIR = "cameras"
CAMERA_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


def set_home(path: Optional[str]) -> None:
    global _home_override
    _home_override = Path(path).expanduser().resolve() if path else None


def _camera(camera: str) -> str:
    if camera and not CAMERA_NAME.match(camera):
        raise ConfigError(f"Camera profile names are letters, digits, '-' and '_' (up to 64): {camera!r}")
    return camera


def camera_dir(camera: str) -> Path:
    """Where the state of a camera lives (the house it keeps: map, diary, panorama; its echo): the bridge home
    for the camera of the .env (""), cameras/<profile>/ in it for a camera profile. Several cameras run in one
    process (a place's 'live'), so every caller names its camera."""
    return home() / CAMERAS_DIR / camera if _camera(camera) else home()


def default_home(platform: Optional[str] = None) -> Path:
    if (platform or sys.platform) == "darwin":
        return Unix(APP_NAME, appauthor=False).user_config_path
    return user_config_path(APP_NAME, appauthor=False)


def home() -> Path:
    if _home_override is not None:
        return _home_override
    env_value = os.getenv(HOME_ENV, "").strip()
    if env_value:
        return Path(env_value).expanduser().resolve()
    return default_home()


def resolve_home_path(value: str) -> Path:
    """Resolve a path written in a config file (.env, cameras.json, sources.json)."""
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = home() / path
    return path


def resolve_cwd_path(value: str) -> Path:
    """Resolve a path typed on the command line."""
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    return path


def env_file() -> Path:
    return home() / ".env"


def cameras_file() -> Path:
    return home() / "cameras.json"


def sources_file() -> Path:
    return home() / "sources.json"


def runtime_dir() -> Path:
    path = home() / "runtime"
    path.mkdir(parents=True, exist_ok=True)
    return path


def camera_runtime_file(name: str, camera: str) -> Path:
    """A runtime file that belongs to one camera, so several cameras can run at once: runtime/<name> for the
    camera of the .env (""), runtime/<stem>-<profile>.<suffix> for a camera profile."""
    if not _camera(camera):
        return runtime_dir() / name
    stem, dot, suffix = name.partition(".")
    return runtime_dir() / f"{stem}-{camera}{dot}{suffix}"


def transcript_file(camera: str) -> Path:
    return camera_runtime_file("transcript.jsonl", camera)


def voicelines_dir() -> Path:
    return home() / "voicelines"


def phrase_index_file() -> Path:
    return voicelines_dir() / "index.json"


def data_file(name: str) -> Path:
    """Packaged default data shipped with the code (gestures, personas, sounds)."""
    return DATA_DIR / name


def user_override_file(name: str) -> Path:
    """Optional user copy of a packaged data file; entries in it override the defaults."""
    return home() / name
