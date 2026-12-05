"""Pocket 3 USB camera controls. All COM objects live on one dedicated thread."""

from __future__ import annotations

import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Optional

from .config import Config
from .errors import ConfigError
from .mind.camera_model import POCKET3_TILT_TRAVEL
from .proc import uv_sync_hint
from .ptz import PtzSession, validate_move_seconds, validate_position, validate_speed, validate_velocity

PAN, TILT, ZOOM = 0, 1, 3
PAN_RANGE = (-35, 215)
TILT_RANGE = (-90, 90)
# Verified at both pan ends; the effective lower limit varies around -67..-70.
TILT_TRAVEL = POCKET3_TILT_TRAVEL
# The gimbal settles a few degrees short at steep angles. Mapping uses its actual
# readback, not the requested angle; do not keep driving a settled motor for 1 degree.
SETTLE_TOLERANCE_DEGREES = 3


class _Controls:
    def __init__(self, device: str):
        if sys.platform != "win32":
            raise ConfigError("Pocket 3 USB controls currently require Windows")
        try:
            import comtypes
            from comtypes import COMMETHOD, GUID, HRESULT, IUnknown
            from pygrabber.dshow_graph import FilterGraph, FilterType
        except ImportError as exc:
            raise ConfigError(f"Pocket 3 needs its optional dependencies: {uv_sync_hint('pocket3')}") from exc
        from ctypes import POINTER, c_long

        class IAMCameraControl(IUnknown):
            _iid_ = GUID("{C6E13370-30AC-11D0-A18C-00A0C9118956}")
            _methods_ = [
                COMMETHOD(
                    [],
                    HRESULT,
                    "GetRange",
                    (["in"], c_long, "property_id"),
                    *[(["out"], POINTER(c_long), name) for name in ("minimum", "maximum", "step", "default", "flags")],
                ),
                COMMETHOD(
                    [], HRESULT, "Set", (["in"], c_long, "property_id"), (["in"], c_long, "value"), (["in"], c_long, "flags")
                ),
                COMMETHOD(
                    [],
                    HRESULT,
                    "Get",
                    (["in"], c_long, "property_id"),
                    (["out"], POINTER(c_long), "value"),
                    (["out"], POINTER(c_long), "flags"),
                ),
            ]

        comtypes.CoInitialize()
        self._com = comtypes
        self.graph = None
        self.control = None
        try:
            self.graph = FilterGraph()
            names = self.graph.get_input_devices()
            matches = [i for i, name in enumerate(names) if name == device]
            if len(matches) != 1:
                raise ConfigError(f"Expected exactly one USB camera named {device!r}; found {len(matches)}. Select webcam mode.")
            self.graph.add_video_input_device(matches[0])
            self.control = self.graph.filters[FilterType.video_input].instance.QueryInterface(IAMCameraControl)
            self.ranges = {prop: tuple(self.control.GetRange(prop)) for prop in (PAN, TILT, ZOOM)}
            # The body geometry depends on these ranges; a different firmware must be measured first.
            if self.ranges[PAN][:2] != PAN_RANGE or self.ranges[TILT][:2] != TILT_RANGE:
                raise ConfigError(f"Unsupported Pocket 3 pan/tilt ranges: {self.ranges}; do not use the current room geometry")
            if not all(values[4] & 2 for values in self.ranges.values()):
                raise ConfigError("Pocket 3 must expose manual pan, tilt, and zoom controls")
            if self.ranges[ZOOM][0] > 100 or self.ranges[ZOOM][1] < 400:
                raise ConfigError("Pocket 3 must expose the supported 1-4x digital zoom range in webcam mode")
        except BaseException:
            self.close()
            raise

    def get(self, prop: int) -> int:
        return int(self.control.Get(prop)[0])

    def set(self, prop: int, value: int) -> None:
        low, high, step, _, _ = self.ranges[prop]
        if not low <= value <= high:
            raise ConfigError(f"Pocket control {prop} must be within {low}..{high}; got {value}")
        self.control.Set(prop, low + round((value - low) / max(1, step)) * max(1, step), 2)

    def close(self) -> None:
        self.control = None
        try:
            if self.graph is not None:
                self.graph.remove_filters()
                self.graph = None
        finally:
            self._com.CoUninitialize()


class PocketSession(PtzSession):
    """Normalized positions match the existing body interface: +pan right, +tilt up.

    Commands are absolute and software-paced; stop cancels further steps immediately.
    The device reports commanded positions, so image stability is checked by the shared
    picture pipeline before a view is used. No ONVIF connection is opened.
    """

    def __init__(self, config: Config, *, controls_factory: Callable[..., Any] = _Controls):
        super().__init__(config)
        self._factory = controls_factory
        self._worker: Optional[ThreadPoolExecutor] = None
        self._controls: Any = None
        self._lifecycle = threading.RLock()
        self._closed = False

    def _call(self, operation: str, *args: Any) -> Any:
        with self._lifecycle:
            if self._closed:
                raise RuntimeError("Pocket controls are closed")
            if self._worker is None:
                self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pocket-controls")
                try:
                    self._controls = self._worker.submit(self._factory, self.config.usb_video_device).result(timeout=15)
                except BaseException:
                    self._worker.shutdown(wait=True)
                    self._worker = None
                    raise
            future = self._worker.submit(getattr(self._controls, operation), *args)
            try:
                return future.result(timeout=10)
            except (ConfigError, RuntimeError):
                raise
            except Exception as exc:
                # COMError is not an OSError; expose driver failures through the normal body/tool error path.
                raise RuntimeError(f"Pocket 3 USB {operation} failed; check its connection and webcam mode: {exc}") from exc

    def position(self) -> tuple[float, float]:
        return (self._call("get", PAN) - 90) / 125, self._call("get", TILT) / 90

    def _set_axis(self, prop: int, value: int, token: int) -> None:
        with self._send_lock:
            self._raise_if_stopped(token)
            self._call("set", prop, value)

    def _ramp_axis(self, prop: int, target: int, duration: float, token: int) -> None:
        initial = self._call("get", prop)
        if initial == target:
            return
        started = time.monotonic()
        while True:
            fraction = min(1.0, (time.monotonic() - started) / max(0.01, duration))
            self._set_axis(prop, round(initial + (target - initial) * fraction), token)
            if fraction == 1.0:
                break
            self.pause(0.05, token)
        # UVC pan/tilt share a hardware register. Sending the other axis before
        # this one has propagated overwrites it with an old value (measured on USB).
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            self.pause(0.2, token)
            reached = self._call("get", prop)
            if abs(reached - target) <= SETTLE_TOLERANCE_DEGREES:
                return
            self._set_axis(prop, target, token)
        raise RuntimeError(f"Pocket axis {prop} did not reach {target} degrees; reported {reached}")

    def look_at(self, pan: float, tilt: float, speed: float = 0.5, token: Optional[int] = None) -> tuple[float, float]:
        validate_position(pan, tilt)
        validate_speed(speed)
        if not TILT_TRAVEL[0] <= round(90 * tilt) <= TILT_TRAVEL[1]:
            raise ConfigError("Pocket 3 tilt must be within -0.7222..1.0 (-65..90 degrees); USB overstates downward travel")
        with self._lock:
            token = self.stop_token() if token is None else token
            for prop, target in ((PAN, round(90 + 125 * pan)), (TILT, round(90 * tilt))):
                duration = abs(target - self._call("get", prop)) / (90 * speed)
                self._ramp_axis(prop, target, duration, token)
            return self.position()

    def move_velocity(self, pan: float, tilt: float, seconds: float, token: Optional[int] = None) -> None:
        validate_velocity(pan, tilt)
        validate_move_seconds(seconds)
        axes = [(prop, speed, limits) for prop, speed, limits in ((PAN, pan, PAN_RANGE), (TILT, tilt, TILT_TRAVEL)) if speed]
        with self._lock:
            token = self.stop_token() if token is None else token
            if not axes:
                self.pause(seconds, token)
                return
            # Diagonal gestures split their time between axes; never issue competing UVC writes.
            duration = seconds / len(axes)
            for prop, speed, limits in axes:
                target = round(self._call("get", prop) + speed * duration * 90)
                target = max(limits[0], min(limits[1], target))
                self._ramp_axis(prop, target, duration, token)

    def stop(self) -> None:
        with self._send_lock:
            self._stop_count += 1

    def zoom(self, factor: Optional[float] = None) -> float:
        if factor is not None:
            if not 1 <= factor <= 4:
                raise ConfigError("Pocket digital zoom must be from 1 to 4")
            self._call("set", ZOOM, round(factor * 100))
        return self._call("get", ZOOM) / 100

    def status(self) -> dict[str, Any]:
        pan, tilt = self.position()
        return {"body": "POCKET3", "pan": pan, "tilt": tilt, "digital_zoom": self.zoom()}

    def presets(self) -> list[dict[str, str]]:
        raise ConfigError("Pocket 3 has no camera-stored ONVIF presets; use look_at or the body's room map")

    def goto_preset(self, preset_name_or_token: str) -> str:
        raise ConfigError("Pocket 3 has no camera-stored ONVIF presets; use look_at or the body's room map")

    def close(self) -> None:
        self.stop()
        with self._lifecycle:
            if self._closed:
                return
            self._closed = True
            if self._worker is not None:
                try:
                    self._worker.submit(self._controls.close).result(timeout=10)
                finally:
                    self._worker.shutdown(wait=True)
                    self._worker = None
