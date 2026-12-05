"""Pocket native tracking wire format and short-lived target selection.

Only the camera follows a selected rectangle. These helpers never steer motors
or recognize a person, and keep no identity or appearance history.
"""

import math
import struct
import time
import uuid

from ..errors import ConfigError

VIEW_SECONDS = 10.0


def observation_skew(pictured: float, subject_at: float) -> float:
    """Compare frame/report receipt times, not the wait for a new frame."""
    skew = abs(pictured - subject_at)
    if not math.isfinite(skew) or skew > 0.25:
        raise RuntimeError("The tracking picture and subject report are too far apart; request a new selection")
    return skew * 1000


def selfie_parameter(enabled: bool | None = None) -> bytes:
    """FT (Selfie), camera TLV 0x0024; distinct from the 0x0038 mirror setting."""
    if enabled is None:
        return bytes.fromhex("00012400")
    if not isinstance(enabled, bool):
        raise ConfigError("Selfie tracking must be true or false")
    return bytes.fromhex("0101240001") + bytes([enabled])


def selfie_state(reply: bytes) -> bool:
    if len(reply) != 7 or reply[:6] != bytes.fromhex("000001240001") or reply[6] not in (0, 1):
        raise RuntimeError("Pocket returned an unknown FT (Selfie) setting")
    return bool(reply[6])


def tracking_box(value: object) -> tuple[float, float, float, float]:
    """Normalized center x/y and width/height, wholly inside the supplied image."""
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ConfigError("Tracking box needs center_x, center_y, width, height")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in value):
        raise ConfigError("Tracking box coordinates must be finite numbers")
    x, y, width, height = map(float, value)
    if not (0.01 <= width <= 1 and 0.01 <= height <= 1 and width / 2 <= x <= 1 - width / 2 and height / 2 <= y <= 1 - height / 2):
        raise ConfigError("Tracking box must fit inside the image and span at least one percent per side")
    return x, y, width, height


def selection(target: int, box: object) -> bytes:
    if not 1 <= target <= 65535:
        raise ValueError("Invalid tracking target identifier")
    return b"\x01\0\0" + struct.pack("<H4f", target, *tracking_box(box))


def tracking_state(reply: bytes, subject: tuple[float, bytes] | None, now: float) -> dict:
    if len(reply) != 4 or reply[0] != 0 or reply[1] not in (0, 1):
        raise RuntimeError("Pocket returned an unknown native tracking state")
    active = bool(reply[1])
    result = {"active": active, "target_id": int.from_bytes(reply[2:4], "little"), "subject_visible": False}
    if subject is not None:
        at, payload = subject
        if len(payload) != 23:
            raise RuntimeError("Pocket returned an incomplete subject report")
        age = max(0, now - at)
        box = struct.unpack_from("<4f", payload, 7)
        # Our Pocket reports 20 while holding the target and 1 during loss, sometimes retaining its old box.
        # Unknown markers are not evidence that the subject is visible.
        visible = (
            struct.unpack_from("<f", payload, 3)[0] == 20 and all(math.isfinite(v) for v in box) and box[2] > 0 and box[3] > 0
        )
        result.update(subject_age_seconds=round(age, 3), subject_visible=active and age <= 0.75 and visible)
        if result["subject_visible"]:
            result["box"] = list(box)
    return result


class TrackingView:
    """One view offered for target selection; a motion, stop or selection consumes it."""

    def __init__(self):
        self.identity = ""
        self.at = 0.0

    def issue(self) -> str:
        self.identity, self.at = uuid.uuid4().hex, time.monotonic()
        return self.identity

    def invalidate(self):
        self.identity = ""

    def require(self, identity: str):
        if not self.identity or identity != self.identity or time.monotonic() - self.at > VIEW_SECONDS:
            raise ConfigError("The tracking view expired or the camera moved; request a new tracking view")

    def consume(self, identity: str):
        self.require(identity)
        self.invalidate()
