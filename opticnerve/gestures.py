from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import paths
from .config import Config
from .errors import ConfigError
from .ptz import MAX_MOVE_SECONDS, PtzSession, create_ptz

GESTURES_FILE = "gestures.json"
NET_ZERO_TOLERANCE = 1e-6
# The longest packaged pause is 2.5 s.
MAX_PAUSE_SECONDS = 10.0


def _read_gesture_file(path: Path) -> Dict[str, Dict[str, Any]]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"Gestures file must be a JSON object: {path}")
    return {name: spec for name, spec in raw.items() if not name.startswith("_")}


def validate_gesture(name: str, spec: Any) -> None:
    if not isinstance(spec, dict):
        raise ConfigError(f"Gesture '{name}' must be a JSON object")
    steps = spec.get("steps")
    if not isinstance(steps, list) or not steps:
        raise ConfigError(f"Gesture '{name}' needs a non-empty 'steps' list")
    for index, step in enumerate(steps):
        if not isinstance(step, dict):
            raise ConfigError(f"Gesture '{name}' step {index} must be an object")
        unknown = set(step) - {"pan", "tilt", "seconds", "pause"}
        if unknown:
            raise ConfigError(f"Gesture '{name}' step {index} has unknown keys: {', '.join(sorted(unknown))}")
        pan, tilt, seconds, pause = (_step_number(name, index, step, key) for key in ("pan", "tilt", "seconds", "pause"))
        if not (-1.0 <= pan <= 1.0 and -1.0 <= tilt <= 1.0):
            raise ConfigError(f"Gesture '{name}' step {index}: pan/tilt must be within [-1, 1]")
        if not 0.0 < seconds <= MAX_MOVE_SECONDS:
            raise ConfigError(f"Gesture '{name}' step {index}: seconds must be in (0, {MAX_MOVE_SECONDS}]")
        # The pause holds the motion lock, so a value meant in milliseconds must not freeze the pet.
        if not 0.0 <= pause <= MAX_PAUSE_SECONDS:
            raise ConfigError(f"Gesture '{name}' step {index}: pause must be in [0, {MAX_PAUSE_SECONDS:g}] seconds")


def _step_number(name: str, index: int, step: Dict[str, Any], key: str) -> float:
    value = step.get(key, 0.0)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"Gesture '{name}' step {index}: {key} must be a number; got {value!r}")
    try:
        number = float(value)
    except OverflowError:  # A JSON integer with hundreds of digits.
        number = math.inf
    if not math.isfinite(number):
        raise ConfigError(f"Gesture '{name}' step {index}: {key} must be a finite number; got {value!r}")
    return number


def net_displacement(spec: Dict[str, Any]) -> tuple[float, float]:
    """Open-loop pan/tilt displacement in velocity-seconds; 0 means the head returns home."""
    pan = sum(float(step.get("pan", 0.0)) * float(step.get("seconds", 0.0)) for step in spec["steps"])
    tilt = sum(float(step.get("tilt", 0.0)) * float(step.get("seconds", 0.0)) for step in spec["steps"])
    return pan, tilt


def load_gestures() -> Dict[str, Dict[str, Any]]:
    """Packaged gestures, overridden or extended by an optional gestures.json in the bridge home."""
    gestures = _read_gesture_file(paths.data_file(GESTURES_FILE))
    user_file = paths.user_override_file(GESTURES_FILE)
    if user_file.exists():
        gestures.update(_read_gesture_file(user_file))
    for name, spec in gestures.items():
        validate_gesture(name, spec)
    return gestures


def resolve_gesture_steps(name: str, speed_scale: float) -> List[Dict[str, float]]:
    if not 0.0 < speed_scale <= 1.5:
        raise ConfigError("--speed-scale must be in (0, 1.5]")
    gestures = load_gestures()
    if name not in gestures:
        available = ", ".join(sorted(gestures)) or "(none)"
        raise ConfigError(f"Unknown gesture: {name}. Available: {available}")
    steps: List[Dict[str, float]] = []
    for step in gestures[name]["steps"]:
        pan = max(-1.0, min(1.0, float(step.get("pan", 0.0)) * speed_scale))
        tilt = max(-1.0, min(1.0, float(step.get("tilt", 0.0)) * speed_scale))
        steps.append(
            {
                "pan": pan,
                "tilt": tilt,
                "seconds": float(step.get("seconds", 0.0)),
                "pause": float(step.get("pause", 0.0)),
            }
        )
    return steps


def gesture_duration(steps: List[Dict[str, float]]) -> float:
    return sum(step["seconds"] + step["pause"] for step in steps)


def play_gesture(
    config: Config,
    name: str,
    dry_run: bool,
    speed_scale: float = 1.0,
    session: Optional[PtzSession] = None,
) -> Dict[str, Any]:
    steps = resolve_gesture_steps(name, speed_scale)
    if dry_run:
        return {
            "gesture": name,
            "speed_scale": speed_scale,
            "dry_run": True,
            "duration_seconds": round(gesture_duration(steps), 3),
            "plan": steps,
        }
    body = session or create_ptz(config)
    try:
        # A stop() from another thread cancels the remaining steps (MoveInterrupted).
        token = body.stop_token()
        for step in steps:
            if step["pan"] == 0.0 and step["tilt"] == 0.0:
                body.pause(step["seconds"], token)
            else:
                body.move_velocity(step["pan"], step["tilt"], step["seconds"], token)
            if step["pause"] > 0.0:
                body.pause(step["pause"], token)
        return {"gesture": name, "steps": len(steps), "duration_seconds": round(gesture_duration(steps), 3)}
    finally:
        if session is None:
            body.close()


def gesture_list() -> List[Dict[str, Any]]:
    result: List[Dict[str, Any]] = []
    for name, spec in load_gestures().items():
        pan, tilt = net_displacement(spec)
        result.append(
            {
                "name": name,
                "description": str(spec.get("description", "")),
                "steps": len(spec["steps"]),
                "returns_home": abs(pan) < NET_ZERO_TOLERANCE and abs(tilt) < NET_ZERO_TOLERANCE,
            }
        )
    return result
