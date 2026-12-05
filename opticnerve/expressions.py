"""Emotions: the closed vocabulary that turns a feeling into body language plus a sound.

Brains (LLM, MCP agents, the behavior engine) pick an emotion name from the active
persona's table; the bridge maps it to a gesture and a sound. Models never invent
motor commands or sounds directly.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from .config import Config
from .errors import ConfigError
from .gestures import play_gesture, resolve_gesture_steps
from .personas import Emotion, active_persona
from .ptz import PtzSession


def emotion_table(config: Config) -> Dict[str, Emotion]:
    return active_persona(config).emotions


def resolve_emotion(config: Config, emotion: str) -> Emotion:
    table = emotion_table(config)
    if emotion not in table:
        available = ", ".join(sorted(table)) or "(none)"
        raise ConfigError(f"Unknown emotion '{emotion}' for persona '{config.persona}'. Available: {available}")
    return table[emotion]


def express(
    config: Config,
    emotion: str,
    *,
    stream_name: Optional[str] = None,
    session: Optional[PtzSession] = None,
    dry_run: bool = False,
    with_sound: bool = True,
) -> Dict[str, Any]:
    """Play the emotion's sound (non-blocking, through go2rtc) and then its gesture (blocking)."""
    spec = resolve_emotion(config, emotion)
    # Validate the gesture before any sound starts.
    resolve_gesture_steps(spec.gesture, 1.0)
    result: Dict[str, Any] = {"emotion": spec.name, "gesture": spec.gesture, "sound": spec.sound if with_sound else None}
    if dry_run:
        result["dry_run"] = True
        return result
    if with_sound:
        from .sounds import play_sound

        result["sound_result"] = play_sound(config, spec.sound, stream_name)
    result["gesture_result"] = play_gesture(config, spec.gesture, False, session=session)
    return result
