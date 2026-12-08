"""What the pet knows about its house: a map keyed by head position, and a diary for its next instance.

Both live in <bridge home>/house/ (<bridge home>/cameras/<profile>/house/ for a camera profile: each
camera keeps its own house) and hold house facts only (light, windows, doors, a lamp left on, at most
"someone is here"), never descriptions of people. Images are never stored.

The map splits the head's range into zones: PAN_ZONES columns from left to right and
TILT_BANDS rows (down, level, up). A zone counts as explored once the head stood inside it
and the mind wrote what it saw there, with how much it is worth watching (interest, 0-3:
a door or a passage is worth a lot, a bare wall or the ceiling nothing). Only the level
band is ever "unexplored": the ceiling and the floor are not worth a first visit.
"""

from __future__ import annotations

import json
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from .. import paths
from ..errors import ConfigError
from ..files import write_atomic
from .camera_model import CameraModel

HOUSE_DIR = "house"
MAP_FILE = "map.json"
DIARY_FILE = "diary.jsonl"
MAP_VERSION = 1
PAN_ZONES = 5
TILT_BANDS = 3
LEVEL_BAND = 1
MAX_NOTE_CHARS = 200
# The diary is trimmed back to DIARY_KEEP entries once it grows past DIARY_TRIM_AT.
DIARY_KEEP = 500
DIARY_TRIM_AT = 600
# lit: a color image (daylight or lamps); night-vision: the infrared gray image; dark: too dark even for that.
PROMPT_DIARY_ENTRIES = 5
LIGHTS = ("lit", "night-vision", "dark")
MAX_INTEREST = 3


def house_dir(camera: str) -> Path:
    """The house a camera keeps ("" for the camera of the .env)."""
    return paths.camera_dir(camera) / HOUSE_DIR


def clean_line(value: Any, max_chars: int = MAX_NOTE_CHARS) -> str:
    """One short line of plain text: control characters and line breaks become spaces."""
    text = " ".join("".join(ch if ch.isprintable() else " " for ch in str(value)).split())
    return text[:max_chars].rstrip()


def zone_of(pan: float, tilt: float) -> Tuple[int, int]:
    column = min(PAN_ZONES - 1, max(0, int((pan + 1.0) / 2.0 * PAN_ZONES)))
    band = min(TILT_BANDS - 1, max(0, int((tilt + 1.0) / 2.0 * TILT_BANDS)))
    return column, band


def zone_center(column: int, band: int) -> Tuple[float, float]:
    pan = -1.0 + (column + 0.5) * 2.0 / PAN_ZONES
    tilt = -1.0 + (band + 0.5) * 2.0 / TILT_BANDS
    return round(pan, 2), round(tilt, 2)


def zone_key(column: int, band: int) -> str:
    return f"p{column}t{band}"


def _invalid(path: Path, reason: str) -> ConfigError:
    return ConfigError(f"Invalid house map {path}: {reason}. Fix it or delete it to start a new map.")


class HouseMap:
    """Zones the head has looked at, with the latest note and light seen there. Thread-safe."""

    def __init__(self, camera: str):
        self.path = house_dir(camera) / MAP_FILE
        self._lock = threading.Lock()
        self._zones: Dict[str, Dict[str, Any]] = self._load()

    def _load(self) -> Dict[str, Dict[str, Any]]:
        if not self.path.exists():
            return {}
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise _invalid(self.path, f"not JSON ({exc})") from exc
        if not isinstance(raw, dict) or raw.get("version") != MAP_VERSION or not isinstance(raw.get("zones"), dict):
            raise _invalid(self.path, f"expected {{'version': {MAP_VERSION}, 'zones': {{...}}}}")
        zones: Dict[str, Dict[str, Any]] = {}
        valid_keys = {zone_key(c, b) for c in range(PAN_ZONES) for b in range(TILT_BANDS)}
        for key, zone in raw["zones"].items():
            if key not in valid_keys or not isinstance(zone, dict) or not isinstance(zone.get("note"), str):
                raise _invalid(self.path, f"bad zone {key!r}")
            zones[key] = zone
        return zones

    def record(
        self, pan: float, tilt: float, note: str, light: str, when: datetime, interest: Optional[int] = None
    ) -> Dict[str, Any]:
        """Remember what the head saw at this position (and how worth watching it is); returns the zone entry."""
        if light not in LIGHTS:
            raise ValueError(f"light must be one of {', '.join(LIGHTS)}; got {light!r}")
        if interest is not None and not 0 <= interest <= MAX_INTEREST:
            raise ValueError(f"interest must be 0..{MAX_INTEREST}; got {interest!r}")
        text = clean_line(note)
        if not text:
            raise ValueError("A map note needs text")
        column, band = zone_of(pan, tilt)
        center_pan, center_tilt = zone_center(column, band)
        with self._lock:
            previous = self._zones.get(zone_key(column, band), {})
            entry = {
                "pan": center_pan,
                "tilt": center_tilt,
                "note": text,
                "light": light,
                "seen": when.isoformat(timespec="minutes"),
                "visits": int(previous.get("visits", 0)) + 1,
            }
            if interest is not None:
                entry["interest"] = interest
            elif "interest" in previous:
                entry["interest"] = previous["interest"]
            # The view in color and through night vision differ a lot: keep the last note of each.
            for kind in ("lit", "night-vision"):
                field = f"{kind.replace('-', '_')}_note"
                if light == kind:
                    entry[field] = text
                elif previous.get(field):
                    entry[field] = previous[field]
            self._zones[zone_key(column, band)] = entry
            self._save_locked()
            return dict(entry)

    def unexplored(self) -> List[Dict[str, float]]:
        """Zone centers at eye level never noted (that is where windows, doors and people are)."""
        with self._lock:
            missing = [column for column in range(PAN_ZONES) if zone_key(column, LEVEL_BAND) not in self._zones]
        result = []
        for column, band in ((column, LEVEL_BAND) for column in missing):
            pan, tilt = zone_center(column, band)
            result.append({"pan": pan, "tilt": tilt})
        return result

    def known(self) -> List[Dict[str, Any]]:
        """Every noted zone, left to right."""
        with self._lock:
            return [dict(self._zones[key]) for key in sorted(self._zones, key=lambda k: (int(k[1]), int(k[3])))]

    def clear(self) -> None:
        """Discard position-bound notes after a verified placement change; the diary is separate."""
        with self._lock:
            self._zones.clear()
            self._save_locked()

    def _save_locked(self) -> None:
        data = {"version": MAP_VERSION, "zones": self._zones}
        write_atomic(self.path, (json.dumps(data, ensure_ascii=False, indent=1) + "\n").encode("utf-8"))


class HouseDiary:
    """Append-only notes for the next instance: what happened in the house, when, and where the head looked."""

    def __init__(self, camera: str, on_entry: Optional[Callable[[str, datetime], None]] = None):
        self.path = house_dir(camera) / DIARY_FILE
        self._lock = threading.Lock()
        self._on_entry = on_entry

    def append(
        self, text: str, when: datetime, *, pan: Optional[float] = None, tilt: Optional[float] = None, kind: str = "note"
    ) -> Dict[str, Any]:
        line = clean_line(text)
        if not line:
            raise ValueError("A diary entry needs text")
        entry: Dict[str, Any] = {"at": when.isoformat(timespec="seconds"), "kind": kind, "text": line}
        if pan is not None and tilt is not None:
            entry["pan"], entry["tilt"] = round(pan, 2), round(tilt, 2)
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
            self._trim_locked()
        if self._on_entry is not None:
            self._on_entry(kind, when)
        return entry

    def entries(self) -> List[Dict[str, Any]]:
        with self._lock:
            return self._read_locked()

    def recent(self, count: int) -> List[Dict[str, Any]]:
        return self.entries()[-count:] if count > 0 else []

    def _read_locked(self) -> List[Dict[str, Any]]:
        if not self.path.exists():
            return []
        entries = []
        for number, raw in enumerate(self.path.read_text(encoding="utf-8").splitlines(), 1):
            if not raw.strip():
                continue
            try:
                entry = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ConfigError(f"Invalid diary line {number} in {self.path}: {exc}") from exc
            if not isinstance(entry, dict) or not isinstance(entry.get("text"), str) or not isinstance(entry.get("at"), str):
                raise ConfigError(f"Invalid diary line {number} in {self.path}: expected at and text")
            entries.append(entry)
        return entries

    def _trim_locked(self) -> None:
        entries = self._read_locked()
        if len(entries) <= DIARY_TRIM_AT:
            return
        kept = "".join(json.dumps(entry, ensure_ascii=False) + "\n" for entry in entries[-DIARY_KEEP:])
        write_atomic(self.path, kept.encode("utf-8"))


def house_prompt(position: Tuple[float, float], model: CameraModel, house_map: HouseMap, diary: Optional[HouseDiary]) -> str:
    """Where the head points (in the degrees of this camera's head, as the mind's situation gives them) and what the
    pet knows about its house, for a conversation's instructions; its diary only when given (its people's)."""
    pan, tilt = position
    pan_degrees, tilt_degrees = round(pan * model.pan_deg), round(tilt * model.tilt_deg)
    lines = [
        f"Your head points at pan {pan:+.2f}, tilt {tilt:+.2f} (about {pan_degrees} and {tilt_degrees} degrees from the "
        "center of each axis). look_at turns it to an absolute position."
    ]
    known = house_map.known()
    if known:
        lines.append("What you have seen around the house with this head (pan, tilt: what is there):")
        lines.extend(f"- {zone['pan']:+.1f}, {zone['tilt']:+.1f}: {zone['note']}" for zone in known)
    recent = [] if diary is None else diary.recent(PROMPT_DIARY_ENTRIES)
    if recent:
        lines.append("Your latest diary notes:")
        lines.extend(f"- {entry['at'][:16].replace('T', ' ')}: {entry['text']}" for entry in recent)
    return "\n".join(lines)
