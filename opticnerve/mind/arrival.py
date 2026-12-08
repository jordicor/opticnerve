"""Entering the body: what the pet does the moment it arrives in the camera.

  ritual  a magic "bliiim, puff, I'm in!" sound, a stretch from one end of the head's range
          to the other (which also tells where the limits really are), back home, a happy face (a
          persona without one, such as the calm assistant, keeps its calm)
  subtle  the same stretch, slow and silent, as if nothing happened
  none    nothing: the inner mind learns the room on its own later

During quiet hours a ritual is always subtle: no sound, slow moves.
"""

from __future__ import annotations

from typing import Any, Dict, List

from ..errors import ConfigError
from ..expressions import emotion_table

ARRIVAL_MODES = ("ritual", "subtle", "none")
RITUAL_SPEED = 0.5
SUBTLE_SPEED = 0.15
# Stretch to these pans at level tilt; the camera reports where it really stopped.
STRETCH_PANS = (-1.0, 1.0)


def arrive(body: Any, mode: str, *, quiet: bool) -> Dict[str, Any]:
    """Run the arrival and return what happened (the reached limits, for the log and the diary)."""
    if mode not in ARRIVAL_MODES:
        raise ConfigError(f"Arrival must be one of {', '.join(ARRIVAL_MODES)}; got {mode!r}")
    start = body.position()
    result: Dict[str, Any] = {"mode": mode, "quiet": quiet, "start": [round(start[0], 3), round(start[1], 3)]}
    if mode == "none":
        return result
    loud = mode == "ritual" and not quiet
    speed = RITUAL_SPEED if loud else SUBTLE_SPEED
    if loud:
        body.sound("arrive")
    reached: List[List[float]] = []
    for pan in STRETCH_PANS:
        reached.append(body.look_at(pan, 0.0, speed)["position"])
    body.look_at(start[0], start[1], speed)
    if loud and "happy" in emotion_table(body.config):
        body.express("happy")
    result["reached"] = reached
    result["pan_range"] = [min(pan for pan, _ in reached), max(pan for pan, _ in reached)]
    return result
