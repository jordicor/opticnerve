"""Pocket 3 recording settings, distinct from exposure and preview measurements.

Layouts follow Kaze's Pocket 3 captures and Osmo Client's exposure decoder;
see THIRD_PARTY_NOTICES.md. Unknown enum values remain unknown, never inferred.
"""

import struct

from ..errors import ConfigError

TOPICS = ("cam_video_param_v2", "cam_image_effect", "cam_expo_param", "cam_lens_state", "cam_sensor_aspect_ratio")
COLORS = {0: "normal", 0x3C: "hlg", 0x3D: "d_log_m"}
EXPOSURE_MODES = {1: "auto", 4: "manual"}
FPS = {1: 24, 2: 25, 3: 30, 4: 48, 5: 50, 6: 60, 7: 120, 8: 240, 0x0A: 100}
RESOLUTIONS = {
    0x0A: "1920x1080",
    0x2D: "2688x1512",
    0x10: "3840x2160",
    0x69: "1080x1080",
    0x6A: "2160x2160",
    0x6B: "3072x3072",
    0x42: "1080x1920",
    0x43: "1512x2688",
    0x6C: "1728x3072",
}
ISO = {0: "auto", 2: "50", 3: "100", 4: "200", 5: "400", 6: "800", 7: "1600", 8: "3200", 9: "6400"}
SHUTTERS = (
    25,
    30,
    40,
    50,
    60,
    80,
    100,
    120,
    160,
    200,
    240,
    320,
    400,
    500,
    640,
    800,
    1000,
    1250,
    1600,
    2000,
    2500,
    3200,
    4000,
    5000,
    6400,
    8000,
)
WRITABLE = ("color_profile", "white_balance", "exposure_mode", "iso", "shutter", "ev_thirds")


def command(name: str, value: str) -> tuple[int, bytes]:
    """Validate the complete request before any camera I/O. Values are canonical strings."""
    if not isinstance(name, str) or not isinstance(value, str):
        raise ConfigError("Camera setting and value must be strings")
    if name == "color_profile" and value in COLORS.values():
        return 0x42, bytes([next(code for code, label in COLORS.items() if label == value)])
    if name == "exposure_mode" and value in EXPOSURE_MODES.values():
        return 0x1E, bytes([next(code for code, label in EXPOSURE_MODES.items() if label == value), 0])
    if name == "white_balance":
        if value == "auto":
            return 0x2C, bytes(5)
        if value in {str(kelvin) for kelvin in range(2000, 10001, 100)}:
            return 0x2C, b"\x06" + struct.pack("<H", int(value) // 100) + bytes(2)
    if name == "iso" and value in ISO.values():
        return 0x2A, bytes([next(code for code, label in ISO.items() if label == value)])
    if name == "shutter" and value in {f"1/{denominator}" for denominator in SHUTTERS}:
        return 0x28, b"\x01" + struct.pack("<H", 0x8000 | int(value[2:])) + b"\0\0\0\x40"
    if name == "ev_thirds" and value in {str(thirds) for thirds in range(-9, 10)}:
        return 0x2E, bytes([0x10 + int(value)])
    raise ConfigError("Unsupported camera setting/value; use the documented color, WB, exposure, ISO, shutter or EV choices")


def require_writable(current: dict, name: str, value: str):
    if current["capture_mode"] != 1 or any(current[key] for key in ("recording", "storing", "transitioning")):
        raise ConfigError("Change recording settings only in normal Video mode while stopped and finished saving")
    if name in {"iso", "shutter"} and current["exposure_mode"] != "manual":
        raise ConfigError("Select manual exposure explicitly before changing ISO or shutter")
    if name == "ev_thirds" and current["exposure_mode"] != "auto":
        raise ConfigError("Exposure compensation requires auto exposure; select it explicitly first")
    if name == "shutter":
        fps = current["video_format"]["fps"]
        if fps not in (24, 25, 30, 48, 50, 60) or int(value[2:]) < fps:
            raise ConfigError("Choose a supported video frame rate and a shutter denominator at least as large as its FPS")


def selected(current: dict, name: str):
    if name == "white_balance":
        wb = current["white_balance"]
        return "auto" if wb["mode"] == "auto" else str(wb["kelvin"]) if wb["mode"] == "manual" else None
    if name in {"iso", "shutter"}:
        return current[f"selected_{name}"]
    value = current[name]
    return str(value) if value is not None else None


def confirmed(current: dict, name: str, value: str) -> bool:
    try:
        require_writable(current, name, value)
    except ConfigError:
        return False
    return selected(current, name) == value


def selections(iso: bytes, shutter: bytes | None) -> dict:
    if len(iso) < 2 or iso[0] != 0:
        raise RuntimeError("Pocket returned an incomplete ISO selection")
    selected_shutter = None
    if shutter is not None:
        if len(shutter) < 5 or shutter[0] != 0:
            raise RuntimeError("Pocket returned an incomplete shutter selection")
        raw = int.from_bytes(shutter[2:4], "little")
        if shutter[1] == 1 and shutter[4] == 0 and raw & 0x8000 and raw & 0x7FFF:
            selected_shutter = f"1/{raw & 0x7FFF}"
    return {"selected_iso": ISO.get(iso[1]), "selected_shutter": selected_shutter}


def decode(values: dict[str, bytes]) -> dict:
    video, image, exposure, lens, aspect = (values[name] for name in TOPICS)
    if any(len(data) < size for data, size in ((video, 9), (image, 6), (exposure, 22), (lens, 16), (aspect, 1))):
        raise RuntimeError("Pocket returned incomplete recording settings")
    wb = {0: "auto", 6: "manual"}.get(image[4])
    kelvin = image[5] * 100 if wb == "manual" else None
    if kelvin is not None and not 2000 <= kelvin <= 10000:
        raise RuntimeError("Pocket reported an invalid manual white balance")
    shutter_code = int.from_bytes(exposure[20:22], "little")
    denominator = shutter_code & 0x7FFF
    seconds = (1 / denominator if shutter_code & 0x8000 else float(denominator)) if denominator else None
    shutter = (f"1/{denominator}" if shutter_code & 0x8000 else f"{denominator}s") if denominator else None
    return {
        "color_profile": COLORS.get(image[2]),
        "white_balance": {"mode": wb, "kelvin": kelvin},
        "exposure_mode": EXPOSURE_MODES.get(exposure[7]),
        "iso": int.from_bytes(exposure[16:20], "little") or None,
        "shutter": shutter,
        "shutter_seconds": seconds,
        "ev_thirds": exposure[6] - 0x10 if 0x07 <= exposure[6] <= 0x19 else None,
        "meter_thirds": exposure[15] - 0x10 if 0 < exposure[15] < 0x20 else None,
        "focus_mode": {0xB1: "single", 0xB2: "continuous"}.get(lens[0]),
        "orientation": {0: "landscape", 1: "portrait"}.get(aspect[0]),
        "video_format": {
            "resolution": RESOLUTIONS.get(video[0]),
            "fps": FPS.get(video[1]),
            "compression": {0: "h264", 1: "hevc"}.get(video[8]),
        },
        "raw_codes": {
            "color": image[2],
            "white_balance": image[4],
            "exposure": exposure[7],
            "focus": lens[0],
            "orientation": aspect[0],
            "resolution": video[0],
            "fps": video[1],
            "compression": video[8],
            "shutter": shutter_code,
        },
        "measurement_note": "ISO and shutter are current telemetry; the meter is camera-relative, not calibrated scene luminance.",
    }
