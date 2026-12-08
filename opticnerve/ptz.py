from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlsplit, urlunsplit

from .config import Config, ensure_output_dir
from .errors import ConfigError
from .launcher import cli_name
from .media import snapshot
from .proc import now_stamp, uv_sync_hint
from .security import mask_secret, sanitize

DIRECTIONS: Dict[str, Tuple[float, float]] = {
    "left": (-1.0, 0.0),
    "right": (1.0, 0.0),
    "up": (0.0, 1.0),
    "down": (0.0, -1.0),
}
MAX_MOVE_SECONDS = 15.0
# How often a timed move checks for stop(); also the worst-case extra motor time after it.
STOP_POLL_SECONDS = 0.05
# A Stop that takes longer than this is reported as failed instead of hanging the caller.
STOP_TIMEOUT_SECONDS = 10.0
# Every ONVIF request (connecting, a move, a status) fails after this long without an answer.
ONVIF_TIMEOUT_SECONDS = 10.0
# Head positions in the bridge: both axes run from -1 to 1 (the ends of the head's travel; tilt -1 = down), the
# ONVIF generic space. A camera that advertises another range (a C200: degrees) is spoken to in its own units
# (PositionSpace).
POSITION_LIMIT = 1.0
# Approximate mechanical range of a Tapo C210 head, used only to describe positions in degrees.
PAN_SPAN_DEGREES = 340.0
TILT_SPAN_DEGREES = 70.0
LOOK_AT_TIMEOUT_SECONDS = 10.0
# Generous: a C210 crosses its whole range (2 units) in a few seconds at speed 1; a C200 turns at about 12
# degrees a second whatever the speed asked (14 s a unit). A head that stopped is noticed long before this.
LOOK_AT_SECONDS_PER_UNIT = 15.0
LOOK_AT_POLL_SECONDS = 0.4
# Close enough to the target to call the move done.
LOOK_AT_TOLERANCE = 0.02
# Two polls this close mean the head stopped (at a mechanical end, or where the firmware rounds the target).
LOOK_AT_STILL = 0.003
# The motor may take a moment to start: a still head only counts as settled after this.
LOOK_AT_MIN_SECONDS = 1.2


class MoveInterrupted(RuntimeError):
    """A move or gesture was cut short because PtzSession.stop() was called meanwhile."""


class HeadMoving(RuntimeError):
    """The camera cannot save this position while its head is turning."""


def run_to_completion(call: Callable[[], Any], timeout: float, what: str) -> None:
    """Run call so that a Ctrl-C in the main thread cannot cut it short.

    Python raises KeyboardInterrupt only in the main thread, so there the call runs in a
    helper thread while the main thread waits; an interrupt that arrives meanwhile is
    raised again once the call finished.
    """
    if threading.current_thread() is not threading.main_thread():
        call()
        return
    errors: List[BaseException] = []
    # An Event, not Thread.join: before Python 3.13 an interrupted join() marks a running thread as stopped.
    done = threading.Event()

    def run() -> None:
        try:
            call()
        except BaseException as exc:
            errors.append(exc)
        finally:
            done.set()

    # A daemon thread, so a request that never answers cannot keep the process alive.
    worker = threading.Thread(target=run, name="tapo-ptz-stop", daemon=True)
    deadline = time.monotonic() + timeout
    interrupted = False
    started = False
    while True:
        try:
            if not started:
                # Flagged first: a Ctrl-C inside start() must not start the thread twice.
                started = True
                worker.start()
            while not done.is_set() and time.monotonic() < deadline:
                done.wait(max(0.0, deadline - time.monotonic()))
            break
        except KeyboardInterrupt:
            interrupted = True
    if not done.is_set():
        raise RuntimeError(f"{what} got no answer within {timeout:g}s")
    if errors:
        raise errors[0]
    if interrupted:
        raise KeyboardInterrupt


def require_onvif():
    try:
        from onvif import ONVIFCamera
    except ImportError as exc:
        raise RuntimeError(f"Missing onvif-zeep. Install the project dependencies: {uv_sync_hint()}") from exc
    return ONVIFCamera


def configured_service_address(reported: str, host: str, port: int) -> str:
    """A service address the camera reported, sent to the configured host and ONVIF port instead.

    A camera reports its own LAN address for every service. Behind a router's port forward that address is
    unreachable, or belongs to another device on this side's LAN, so the configured address wins (Synology
    Surveillance Station does the same). Tapo cameras serve every ONVIF service on that one port."""
    parts = urlsplit(reported)
    return urlunsplit((parts.scheme, f"{host}:{port}", parts.path, parts.query, parts.fragment))


def onvif_camera_class():
    """onvif-zeep's camera, with every service address it uses pointed at the configured host and port.

    The constructor already calls the events service, so the addresses are fixed where the library reads
    them (get_definition), before any request leaves."""

    class ConfiguredAddressCamera(require_onvif()):
        def get_definition(self, name, portType=None):
            reported, wsdl_path, binding_name = super().get_definition(name, portType)
            return configured_service_address(reported, self.host, self.port), wsdl_path, binding_name

    return ConfiguredAddressCamera


def onvif_transport() -> Any:
    """zeep's transport with a deadline for every request (its default waits forever for a camera that stops
    answering, a head reached over the Internet for instance)."""
    from zeep.transports import Transport

    return Transport(timeout=ONVIF_TIMEOUT_SECONDS, operation_timeout=ONVIF_TIMEOUT_SECONDS)


def get_onvif_services(config: Config):
    if config.is_usb_camera:
        raise ConfigError("This body uses USB controls, not ONVIF")
    config.require_camera()
    camera_class = onvif_camera_class()
    cam = camera_class(config.host, config.onvif_port, config.camera_user, config.camera_password, transport=onvif_transport())
    media = cam.create_media_service()
    ptz = cam.create_ptz_service()
    profiles = media.GetProfiles()
    if not profiles:
        raise RuntimeError("No ONVIF media profiles returned by the camera")
    return ptz, profiles[0]


@dataclass(frozen=True)
class PositionSpace:
    """The camera's absolute pan and tilt range (ONVIF AbsolutePanTiltPositionSpace). The bridge always speaks
    -1..1 on both axes (each end of the head's travel, tilt -1 down); cameras do not all advertise that: a C210
    does, a C200 advertises degrees (pan -170..170, tilt -32..35) under the same "generic" space name."""

    pan: Tuple[float, float] = (-POSITION_LIMIT, POSITION_LIMIT)
    tilt: Tuple[float, float] = (-POSITION_LIMIT, POSITION_LIMIT)

    def to_camera(self, pan: float, tilt: float) -> Tuple[float, float]:
        return _scale(pan, self.pan), _scale(tilt, self.tilt)

    def from_camera(self, x: float, y: float) -> Tuple[float, float]:
        return _unscale(x, self.pan), _unscale(y, self.tilt)


def _scale(unit: float, span: Tuple[float, float]) -> float:
    low, high = span
    return (low + high) / 2.0 + unit / POSITION_LIMIT * (high - low) / 2.0


def _unscale(value: float, span: Tuple[float, float]) -> float:
    low, high = span
    return (value - (low + high) / 2.0) / ((high - low) / 2.0) * POSITION_LIMIT


def position_space(ptz: Any, profile: Any) -> PositionSpace:
    """The absolute pan/tilt range the camera advertises for its profile's PTZ configuration."""
    configuration = profile.PTZConfiguration
    options = ptz.GetConfigurationOptions({"ConfigurationToken": configuration.token})
    spaces = list(getattr(options.Spaces, "AbsolutePanTiltPositionSpace", None) or [])
    wanted = getattr(configuration, "DefaultAbsolutePantTiltPositionSpace", None)
    chosen = next((space for space in spaces if space.URI == wanted), spaces[0] if spaces else None)
    if chosen is None:
        raise RuntimeError("The camera advertises no absolute pan/tilt position space: it cannot turn its head to a position")
    pan, tilt = (chosen.XRange.Min, chosen.XRange.Max), (chosen.YRange.Min, chosen.YRange.Max)
    if not (pan[0] < pan[1] and tilt[0] < tilt[1]):
        raise RuntimeError(f"The camera advertises an empty pan/tilt range: pan {pan}, tilt {tilt}")
    return PositionSpace((float(pan[0]), float(pan[1])), (float(tilt[0]), float(tilt[1])))


def get_onvif_camera(config: Config):
    config.require_camera()
    camera_class = onvif_camera_class()
    return camera_class(config.host, config.onvif_port, config.camera_user, config.camera_password, transport=onvif_transport())


def validate_velocity(pan: float, tilt: float) -> None:
    if not (-1.0 <= pan <= 1.0 and -1.0 <= tilt <= 1.0):
        raise ConfigError(f"PTZ velocity must be within [-1, 1]; got pan={pan}, tilt={tilt}")


def validate_move_seconds(seconds: float) -> None:
    if not 0.0 < seconds <= MAX_MOVE_SECONDS:
        raise ConfigError(f"PTZ move duration must be in (0, {MAX_MOVE_SECONDS}] seconds; got {seconds}")


def validate_position(pan: float, tilt: float) -> None:
    for name, value in (("pan", pan), ("tilt", tilt)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not -POSITION_LIMIT <= value <= POSITION_LIMIT:
            raise ConfigError(f"PTZ {name} position must be a number within [-1, 1]; got {value!r}")


def validate_speed(speed: float) -> None:
    if not 0.0 < speed <= 1.0:
        raise ConfigError(f"PTZ speed must be in (0, 1]; got {speed}")


def clamp_position(value: float) -> float:
    return max(-POSITION_LIMIT, min(POSITION_LIMIT, float(value)))


def position_degrees(pan: float, tilt: float) -> Tuple[int, int]:
    """Approximate signed degrees from the middle of each ONVIF axis."""
    return round(pan * PAN_SPAN_DEGREES / 2), round(tilt * TILT_SPAN_DEGREES / 2)


def serialized(status: Any) -> Any:
    """A zeep answer as plain dicts and lists, with secrets masked."""
    try:
        from zeep.helpers import serialize_object

        payload = serialize_object(status)
    except Exception:
        payload = str(status)
    return sanitize(payload)


def parse_position(status: Any) -> Tuple[float, float]:
    """(pan, tilt) from a serialized ONVIF GetStatus answer."""
    try:
        pan_tilt = status["Position"]["PanTilt"]
        return float(pan_tilt["x"]), float(pan_tilt["y"])
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError("The camera did not report its head position (ONVIF GetStatus without Position.PanTilt)") from exc


def direction_vector(direction: str, speed: float) -> Tuple[float, float]:
    if direction not in DIRECTIONS:
        raise ConfigError(f"Unsupported direction: {direction}. Use one of: {', '.join(DIRECTIONS)}")
    validate_speed(speed)
    x, y = DIRECTIONS[direction]
    return x * speed, y * speed


class PtzSession:
    """One ONVIF connection reused for every PTZ command.

    Every timed move sends Stop in a finally block, so an exception, a network error
    or Ctrl-C during the move never leaves the motor running, and a second Ctrl-C
    cannot cut that Stop short. One lock serializes moves and queries because Tapo
    firmware expects them in order; each request also takes a short send lock, so
    stop() from another thread acts at once: it ends the running move and cancels
    the rest of a gesture that started before it (MoveInterrupted).
    """

    def __init__(self, config: Config):
        self.config = config
        self._ptz: Any = None
        self._profile: Any = None
        self._lock = threading.RLock()
        self._send_lock = threading.Lock()
        self._stop_count = 0
        # The camera's own pan/tilt range; read from the camera on connecting.
        self._space = PositionSpace()

    def close(self) -> None:
        """ONVIF has no persistent worker to close."""

    def __enter__(self) -> "PtzSession":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _connect_locked(self) -> None:
        if self._ptz is None:
            ptz, profile = get_onvif_services(self.config)
            self._space = position_space(ptz, profile)
            self._ptz, self._profile = ptz, profile

    def _request(self, operation: str) -> Any:
        request = self._ptz.create_type(operation)
        request.ProfileToken = self._profile.token
        return request

    def _send_stop_locked(self) -> None:
        def send() -> None:
            request = self._request("Stop")
            request.PanTilt = True
            request.Zoom = True
            self._ptz.Stop(request)

        try:
            run_to_completion(send, STOP_TIMEOUT_SECONDS, "PTZ Stop")
        except Exception as exc:
            # The ONVIF error may quote the request with its credentials; it reaches logs and voice providers.
            detail = mask_secret(f"{type(exc).__name__}: {exc}", self.config.secret_values())
            raise RuntimeError(
                f"PTZ Stop failed ({detail}); the head may keep moving until its mechanical end. "
                f"Check the network and run: {cli_name()} stop"
            ) from None

    def stop_token(self) -> int:
        """Marks the start of a sequence: stop() calls after this cancel moves and pauses given the token."""
        return self._stop_count

    def _raise_if_stopped(self, token: int) -> None:
        if self._stop_count != token:
            raise MoveInterrupted("Head movement cancelled by a stop request")

    def pause(self, seconds: float, token: int) -> None:
        """Wait seconds (a gesture pause, or a running move), or raise MoveInterrupted as soon as stop() is called."""
        deadline = time.monotonic() + seconds
        while True:
            self._raise_if_stopped(token)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            # Short sleeps keep Ctrl-C responsive, also on Windows.
            time.sleep(min(remaining, STOP_POLL_SECONDS))

    def move_velocity(self, pan: float, tilt: float, seconds: float, token: Optional[int] = None) -> None:
        validate_velocity(pan, tilt)
        validate_move_seconds(seconds)
        with self._lock:
            token = self.stop_token() if token is None else token
            with self._send_lock:
                self._connect_locked()
            try:
                with self._send_lock:
                    # Checked under the send lock: a concurrent stop() is either seen here or sent after this move.
                    self._raise_if_stopped(token)
                    request = self._request("ContinuousMove")
                    request.Velocity = {"PanTilt": {"x": pan, "y": tilt}}
                    self._ptz.ContinuousMove(request)
                self.pause(seconds, token)
            finally:
                with self._send_lock:
                    self._send_stop_locked()

    def move(self, direction: str, seconds: float, speed: float) -> None:
        pan, tilt = direction_vector(direction, speed)
        self.move_velocity(pan, tilt, seconds)

    def position(self) -> Tuple[float, float]:
        """Where the head points now, (pan, tilt) in the ONVIF generic space -1..1.

        One request under the send lock only, like stop(): it answers at once, even while
        another thread's move or look holds the session."""
        with self._send_lock:
            self._connect_locked()
            status = self._ptz.GetStatus(self._request("GetStatus"))
        return self._space.from_camera(*parse_position(serialized(status)))

    def look_at(self, pan: float, tilt: float, speed: float, token: Optional[int] = None) -> Tuple[float, float]:
        """Turn the head to an absolute position and return where it settled.

        A stop() meanwhile raises MoveInterrupted; a head that does not settle in time
        (LOOK_AT_TIMEOUT_SECONDS plus LOOK_AT_SECONDS_PER_UNIT of travel at full speed,
        scaled by the speed) is stopped and reported as a RuntimeError."""
        validate_position(pan, tilt)
        validate_speed(speed)
        with self._lock:
            token = self.stop_token() if token is None else token
            start = self.position()
            distance = max(abs(pan - start[0]), abs(tilt - start[1]))
            timeout = LOOK_AT_TIMEOUT_SECONDS + LOOK_AT_SECONDS_PER_UNIT * distance / speed
            sent = settled = False
            try:
                with self._send_lock:
                    self._raise_if_stopped(token)
                    request = self._request("AbsoluteMove")
                    x, y = self._space.to_camera(float(pan), float(tilt))
                    request.Position = {"PanTilt": {"x": x, "y": y}}
                    request.Speed = {"PanTilt": {"x": speed, "y": speed}}
                    sent = True
                    self._ptz.AbsoluteMove(request)
                result = self._wait_settled(float(pan), float(tilt), token, timeout)
                settled = True
                return result
            finally:
                if sent and not settled:
                    with self._send_lock:
                        self._send_stop_locked()

    def _wait_settled(self, pan: float, tilt: float, token: int, timeout: float) -> Tuple[float, float]:
        started = time.monotonic()
        previous: Optional[Tuple[float, float]] = None
        while True:
            self.pause(LOOK_AT_POLL_SECONDS, token)
            current = self.position()
            if abs(current[0] - pan) <= LOOK_AT_TOLERANCE and abs(current[1] - tilt) <= LOOK_AT_TOLERANCE:
                return current
            still = previous is not None and max(abs(current[0] - previous[0]), abs(current[1] - previous[1])) <= LOOK_AT_STILL
            if still and time.monotonic() - started >= LOOK_AT_MIN_SECONDS:
                return current
            if time.monotonic() - started >= timeout:
                raise RuntimeError(
                    f"The head did not settle at pan {pan:+.2f}, tilt {tilt:+.2f} within {timeout:g}s "
                    f"(last position {current[0]:+.3f}, {current[1]:+.3f})"
                )
            previous = current

    def stop(self) -> None:
        """Stop the head now, even while another thread is in the middle of a move or gesture."""
        with self._send_lock:
            self._stop_count += 1
            self._connect_locked()
            self._send_stop_locked()

    def presets(self) -> List[Dict[str, str]]:
        with self._lock, self._send_lock:
            self._connect_locked()
            presets = self._ptz.GetPresets(self._request("GetPresets"))
        result = []
        for preset in presets or []:
            result.append(
                {
                    "token": str(getattr(preset, "token", "")),
                    "name": str(getattr(preset, "Name", "") or getattr(preset, "name", "")),
                }
            )
        return result

    def save_preset(self, name: str) -> str:
        with self._lock, self._send_lock:
            self._connect_locked()
            # GotoPreset can finish its request while the motor is still turning.
            status = self._ptz.GetStatus(self._request("GetStatus"))
            if getattr(getattr(status, "MoveStatus", None), "PanTilt", None) == "MOVING":
                raise HeadMoving("The head is moving.")
            request = self._request("SetPreset")
            request.PresetName = name
            token = self._ptz.SetPreset(request)
            if not isinstance(token, str) or not token.strip():
                raise RuntimeError("The camera did not return a preset token.")
            return token

    def remove_preset(self, token: str) -> None:
        with self._lock, self._send_lock:
            self._connect_locked()
            request = self._request("RemovePreset")
            request.PresetToken = token
            self._ptz.RemovePreset(request)

    def goto_preset(self, preset_name_or_token: str) -> str:
        needle = preset_name_or_token.strip().lower()
        with self._lock:
            presets = self.presets()
            selected = next((p for p in presets if p["token"] == preset_name_or_token), None)
            if selected is None:
                selected = next((p for p in presets if needle in {p["token"].lower(), p["name"].lower()}), None)
            if selected is None:
                raise ConfigError(f"Preset not found: {preset_name_or_token}")
            with self._send_lock:
                request = self._request("GotoPreset")
                request.PresetToken = selected["token"]
                self._ptz.GotoPreset(request)
        return selected["token"]

    def status(self) -> Any:
        with self._lock, self._send_lock:
            self._connect_locked()
            status = self._ptz.GetStatus(self._request("GetStatus"))
        return serialized(status)


def create_ptz(config: Config) -> PtzSession:
    if config.is_usb_camera:
        from .pocket import PocketSession

        return PocketSession(config)
    return PtzSession(config)


def ptz_move(config: Config, direction: str, seconds: float, speed: float) -> None:
    with create_ptz(config) as session:
        session.move(direction, seconds, speed)


def ptz_presets(config: Config) -> List[Dict[str, str]]:
    with create_ptz(config) as session:
        return session.presets()


def ptz_goto_preset(config: Config, preset_name_or_token: str) -> str:
    with create_ptz(config) as session:
        return session.goto_preset(preset_name_or_token)


def ptz_status(config: Config) -> Dict[str, Any]:
    with create_ptz(config) as session:
        return session.status()


def onvif_event_properties(config: Config) -> Dict[str, Any]:
    camera = get_onvif_camera(config)
    try:
        events = camera.create_events_service()
    except Exception as exc:
        raise RuntimeError(f"Camera did not expose an ONVIF events service: {exc}") from exc
    try:
        response = events.GetEventProperties()
    except Exception as exc:
        raise RuntimeError(f"Could not read ONVIF event properties: {exc}") from exc
    try:
        from zeep.helpers import serialize_object

        payload = serialize_object(response)
    except Exception:
        payload = str(response)
    return sanitize(payload)


def onvif_pull_events(config: Config, timeout_seconds: float, limit: int) -> Dict[str, Any]:
    if timeout_seconds <= 0:
        raise ConfigError("--timeout must be positive")
    if limit < 1:
        raise ConfigError("--limit must be at least 1")
    camera = get_onvif_camera(config)
    events = camera.create_events_service()
    try:
        subscription = events.CreatePullPointSubscription()
    except Exception as exc:
        return sanitize(
            {
                "camera_profile": config.camera_profile or None,
                "camera_host": config.host,
                "supported": False,
                "stage": "CreatePullPointSubscription",
                "error": str(exc) or type(exc).__name__,
                "note": "The camera exposes ONVIF event topics, but did not allow a pull-point subscription.",
            }
        )
    try:
        address = subscription.SubscriptionReference.Address._value_1
        binding = "{http://www.onvif.org/ver10/events/wsdl}PullPointSubscriptionBinding"
        pullpoint = camera.pullpoint.zeep_client.create_service(binding, address)
        response = pullpoint.PullMessages(Timeout=timedelta(seconds=timeout_seconds), MessageLimit=limit)
    except Exception:
        try:
            pullpoint = camera.create_pullpoint_service()
            request = pullpoint.create_type("PullMessages")
            request.MessageLimit = limit
            request.Timeout = timedelta(seconds=timeout_seconds)
            response = pullpoint.PullMessages(request)
        except Exception as exc:
            return sanitize(
                {
                    "camera_profile": config.camera_profile or None,
                    "camera_host": config.host,
                    "supported": False,
                    "stage": "PullMessages",
                    "error": str(exc) or type(exc).__name__,
                    "note": "The camera created an event subscription, but did not allow pulling messages through onvif-zeep.",
                }
            )
    try:
        from zeep.helpers import serialize_object

        payload = serialize_object(response)
    except Exception:
        payload = response
    return sanitize(
        {
            "camera_profile": config.camera_profile or None,
            "camera_host": config.host,
            "supported": True,
            "timeout_seconds": timeout_seconds,
            "limit": limit,
            "response": payload,
        }
    )


def validate_moves(actions: Sequence[Tuple[str, float, float]]) -> None:
    """Check every (direction, seconds, speed) of a multi-move plan before the first one runs,
    so a bad later step never fails with the head already turned away."""
    for direction, seconds, speed in actions:
        direction_vector(direction, speed)
        validate_move_seconds(seconds)


def make_scan(config: Config, seconds: float, speed: float, stream: Optional[str]) -> Path:
    if not 0.0 < seconds <= MAX_MOVE_SECONDS / 2:
        raise ConfigError(
            f"scan --seconds must be in (0, {MAX_MOVE_SECONDS / 2:g}]: the scan sweeps back for twice as long, "
            f"and one move is capped at {MAX_MOVE_SECONDS:g} s; got {seconds:g}"
        )
    steps = [
        {"label": "center", "action": None},
        {"label": "right", "action": ("right", seconds, speed)},
        {"label": "left", "action": ("left", seconds * 2, speed)},
        {"label": "center-return", "action": ("right", seconds, speed)},
        {"label": "up", "action": ("up", seconds * 0.8, speed)},
        {"label": "down", "action": ("down", seconds * 1.6, speed)},
        {"label": "center-final", "action": ("up", seconds * 0.8, speed)},
    ]
    validate_moves([step["action"] for step in steps if step["action"]])
    scan_dir = ensure_output_dir(config) / f"{now_stamp()}-scan"
    scan_dir.mkdir(parents=True, exist_ok=True)
    captures: List[Dict[str, Any]] = []
    with create_ptz(config) as session:
        for step in steps:
            action = step["action"]
            if action:
                direction, move_seconds, move_speed = action
                session.move(direction, move_seconds, move_speed)
                time.sleep(0.2)
            image_path = snapshot(config, str(scan_dir / f"{step['label']}.jpg"), stream)
            captures.append(
                {
                    "label": step["label"],
                    "image": str(image_path),
                    "action": action,
                }
            )
    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "camera_host": config.host,
        "stream": stream or config.rtsp_stream,
        "captures": captures,
    }
    manifest_path = scan_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path


def make_patrol_scan(
    config: Config,
    direction: str,
    edge_seconds: float,
    sweep_seconds: float,
    steps: int,
    speed: float,
    stream: Optional[str],
    dry_run: bool,
) -> Dict[str, Any]:
    if direction not in ("left-to-right", "right-to-left"):
        raise ConfigError("direction must be left-to-right or right-to-left")
    if steps < 2:
        raise ConfigError("--steps must be at least 2")
    if edge_seconds <= 0 or sweep_seconds <= 0:
        raise ConfigError("--edge-seconds and --sweep-seconds must be positive")
    if edge_seconds > MAX_MOVE_SECONDS or sweep_seconds > 60:
        raise ConfigError(f"Patrol durations are capped at {MAX_MOVE_SECONDS}s to edge and 60s sweep")
    start_move = "left" if direction == "left-to-right" else "right"
    sweep_move = "right" if direction == "left-to-right" else "left"
    segment_seconds = sweep_seconds / (steps - 1)
    if segment_seconds > MAX_MOVE_SECONDS:
        raise ConfigError(
            f"Each patrol step would move for {segment_seconds:g} s (--sweep-seconds / (--steps - 1)), over the "
            f"{MAX_MOVE_SECONDS:g} s cap of one move: use more --steps or a shorter --sweep-seconds"
        )
    plan = [
        {"label": f"edge-{start_move}", "action": (start_move, edge_seconds, speed), "capture": True},
    ]
    for index in range(1, steps):
        plan.append(
            {
                "label": f"{sweep_move}-{index:02d}",
                "action": (sweep_move, segment_seconds, speed),
                "capture": True,
            }
        )
    validate_moves([step["action"] for step in plan])
    if dry_run:
        return {
            "dry_run": True,
            "camera_host": config.host,
            "stream": stream or config.rtsp_stream,
            "direction": direction,
            "plan": plan,
        }

    patrol_dir = ensure_output_dir(config) / f"{now_stamp()}-patrol-{direction}"
    patrol_dir.mkdir(parents=True, exist_ok=True)
    captures: List[Dict[str, Any]] = []
    with create_ptz(config) as session:
        # Status is informational: cameras that do not report a PTZ position still patrol.
        try:
            start_status: Any = session.status()
        except Exception as exc:
            start_status = {"error": str(exc)}
        for step in plan:
            action = step["action"]
            move_direction, move_seconds, move_speed = action
            session.move(move_direction, move_seconds, move_speed)
            time.sleep(0.25)
            image_path = snapshot(config, str(patrol_dir / f"{step['label']}.jpg"), stream)
            captures.append({"label": step["label"], "image": str(image_path), "action": action})
        try:
            end_status: Any = session.status()
        except Exception as exc:
            end_status = {"error": str(exc)}
    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "camera_host": config.host,
        "stream": stream or config.rtsp_stream,
        "direction": direction,
        "edge_seconds": edge_seconds,
        "sweep_seconds": sweep_seconds,
        "steps": steps,
        "speed": speed,
        "start_status": start_status,
        "end_status": end_status,
        "captures": captures,
    }
    manifest_path = patrol_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"manifest": str(manifest_path), "captures": captures}
