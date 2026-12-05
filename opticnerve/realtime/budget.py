"""Daily realtime budget: minutes of conversation per local day, kept in <home>/runtime/realtime_usage.json.

Providers bill realtime audio by the second (and by the tokens of the context they
re-read), so connected time is the spending guard: a session is refused before it
connects once today's minutes reach OPTICNERVE_REALTIME_DAILY_MINUTES, and a running session
is charged as it goes, so a crash loses at most one checkpoint. Only the last
KEEP_DAYS days are kept. The file holds counters only, never audio or text.

Several processes may run sessions at once (a camera session and a --local-audio one),
so every read and write happens under an exclusive lock on realtime_usage.lock next to
the file (msvcrt on Windows, flock elsewhere); without it two checkpoints could lose an
update, and on Windows a reader holding the file open makes the other's os.replace fail.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import threading
import time
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Any, Dict, Iterator

from .. import paths
from ..errors import ConfigError
from ..files import exclusive_lock

USAGE_FILE = "realtime_usage.json"
LOCK_FILE = "realtime_usage.lock"
USAGE_VERSION = 1
KEEP_DAYS = 31
LOCK_TIMEOUT_SECONDS = 5.0

_LOCK = threading.Lock()


def usage_file() -> Path:
    return paths.runtime_dir() / USAGE_FILE


def lock_file() -> Path:
    return paths.runtime_dir() / LOCK_FILE


def today() -> str:
    return date.today().isoformat()


def _invalid(path: Path, reason: str) -> ConfigError:
    return ConfigError(f"Invalid realtime usage file {path}: {reason}. Fix it, or delete it to reset the counters")


def _busy(path: Path) -> RuntimeError:
    return RuntimeError(
        f"Could not lock {path} within {LOCK_TIMEOUT_SECONDS:g}s: another opticnerve process keeps the realtime usage file busy"
    )


@contextmanager
def _locked() -> Iterator[None]:
    """Exclusive access to the usage file across threads and processes."""
    path = lock_file()
    deadline = time.monotonic() + LOCK_TIMEOUT_SECONDS
    if not _LOCK.acquire(timeout=LOCK_TIMEOUT_SECONDS):
        raise _busy(path)
    try:
        with exclusive_lock(path, max(0.0, deadline - time.monotonic()), lambda: _busy(path)):
            yield
    finally:
        _LOCK.release()


def _load_unlocked() -> Dict[str, Dict[str, Any]]:
    path = usage_file()
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise _invalid(path, f"not JSON ({exc})") from exc
    except UnicodeDecodeError as exc:
        raise _invalid(path, f"not UTF-8 text ({exc.reason} at byte {exc.start})") from exc
    except OSError as exc:
        raise _invalid(path, f"cannot be read ({exc.strerror or exc})") from exc
    if not isinstance(raw, dict) or raw.get("version") != USAGE_VERSION or not isinstance(raw.get("days"), dict):
        raise _invalid(path, f"expected {{'version': {USAGE_VERSION}, 'days': {{...}}}}")
    days: Dict[str, Dict[str, Any]] = {}
    for day, entry in raw["days"].items():
        try:
            date.fromisoformat(day)
        except ValueError as exc:
            raise _invalid(path, f"bad day {day!r}") from exc
        if not isinstance(entry, dict):
            raise _invalid(path, f"day {day} must be an object")
        minutes, sessions = entry.get("minutes"), entry.get("sessions")
        # json accepts NaN and Infinity; either would switch the guard off.
        if isinstance(minutes, bool) or not isinstance(minutes, (int, float)) or not math.isfinite(minutes) or minutes < 0:
            raise _invalid(path, f"day {day} needs a finite minutes >= 0")
        if isinstance(sessions, bool) or not isinstance(sessions, int) or sessions < 0:
            raise _invalid(path, f"day {day} needs an integer sessions >= 0")
        days[day] = {"minutes": float(minutes), "sessions": sessions}
    return days


def load_usage() -> Dict[str, Dict[str, Any]]:
    """Day (YYYY-MM-DD) -> {"minutes": float, "sessions": int}."""
    with _locked():
        return _load_unlocked()


def _save(days: Dict[str, Dict[str, Any]]) -> None:
    kept = dict(sorted(days.items())[-KEEP_DAYS:])
    path = usage_file()
    handle, temp_name = tempfile.mkstemp(dir=path.parent, prefix=".realtime-usage-", suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as file:
            json.dump({"version": USAGE_VERSION, "days": kept}, file, indent=2)
        os.replace(temp_name, path)
    except BaseException:
        Path(temp_name).unlink(missing_ok=True)
        raise


def validate_limit(daily_minutes: float) -> None:
    if not (math.isfinite(daily_minutes) and daily_minutes > 0):
        raise ConfigError(f"OPTICNERVE_REALTIME_DAILY_MINUTES must be a finite number greater than 0; got {daily_minutes:g}")


def minutes_used(day: str) -> float:
    return load_usage().get(day, {}).get("minutes", 0.0)


def require_budget(daily_minutes: float, day: str) -> float:
    """Minutes left today; ConfigError when none are left (checked before any paid connection)."""
    validate_limit(daily_minutes)
    used = minutes_used(day)
    remaining = daily_minutes - used
    if remaining <= 0:
        raise ConfigError(
            f"The daily realtime budget is used up: {used:.1f} of {daily_minutes:g} minutes on {day}. "
            "It resets tomorrow; raise OPTICNERVE_REALTIME_DAILY_MINUTES to allow more"
        )
    return remaining


def charge(day: str, minutes: float, new_session: bool = False) -> Dict[str, Any]:
    """Add minutes (and optionally one session) to a day; returns that day's totals, other sessions included."""
    if not (math.isfinite(minutes) and minutes >= 0):
        raise ValueError(f"Can only charge a finite number of minutes >= 0; got {minutes}")
    with _locked():
        days = _load_unlocked()
        entry = days.setdefault(day, {"minutes": 0.0, "sessions": 0})
        entry["minutes"] = round(entry["minutes"] + minutes, 4)
        entry["sessions"] += 1 if new_session else 0
        _save(days)
        return dict(entry)
