"""Pocket 3 native digital zoom and the two status topics needed to confirm it."""

import math

from ..errors import ConfigError

TOPICS = ("cam_lens_state", "cam_video_param_v2")
LENS_UNITS = 217


def zoom_factor(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 1 <= value <= 4:
        raise ConfigError("Zoom factor must be a finite number within 1..4")
    return float(value)


def zoom_limit(mode: int, resolution: int) -> float:
    if mode != 1:
        raise ConfigError("Native Wi-Fi zoom currently requires normal Video mode; select it on the Pocket")
    if resolution in (0x0A, 0x0C, 0x42, 0x69):
        return 4.0
    if resolution in (0x2D, 0x43, 0x5F, 0x6A):
        return 3.0
    if resolution in (0x10, 0x67, 0x7D, 0x6B, 0x6C):
        return 2.0
    raise ConfigError("The Pocket's current resolution has no qualified zoom limit")


def zoom_position(data: bytes) -> int:
    value = int.from_bytes(data[14:16], "little")
    if not LENS_UNITS <= value <= 4 * LENS_UNITS:
        raise RuntimeError("Pocket returned an unknown digital zoom position")
    return value
