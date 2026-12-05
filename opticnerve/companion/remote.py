"""Semantic camera RPC over an authenticated phone connection."""

from __future__ import annotations

import asyncio
import base64
import json
import math
import time
import uuid

from ..errors import ConfigError
from . import settings
from .audio_routes import audio_state, device_key, route_arguments
from .tracking import tracking_box
from .views import phone_source, phone_zoom, source_description
from .voice_confirmation import validate_voice_guard
from .zoom import zoom_factor

MAX_JPEG_BYTES = 1024 * 1024
# A suggestion picture the AI made, on its way to the phone's screen (Gateway.MAX_SUGGESTION_BASE64 on the phone).
MAX_SUGGESTION_JPEG_BYTES = 1536 * 1024
TRACKING_COMMANDS = frozenset(
    {"tracking_view", "tracking_status", "tracking_observation", "track_start", "track_stop", "selfie_tracking"}
)
CAMERA_COMMANDS = (
    frozenset({"status", "settings", "set_setting", "picture", "zoom", "move", "stop", "start_recording", "stop_recording"})
    | TRACKING_COMMANDS
)
# What the Android gateway also does: move the open voice between the phone and a headset, and point the Pocket at
# an absolute direction.
PHONE_COMMANDS = CAMERA_COMMANDS | {
    "voice_route",
    "voice_status",
    "command_audio",
    "voice_say",
    "audio_input",
    "audio_input_mode",
    "aim",
    "vision_sources",
    "vision_capture",
    "suggestion_show",
}
# The phone confirms once it got there: a USB half turn takes a few seconds; over Wi-Fi the stick turns about 22
# degrees a second, and the phone gives a full sweep of each axis up to about 20 seconds.
AIM_TIMEOUT_SECONDS = 40
COMMAND_DEADLINE_MS = 2000


def server_clock_ms() -> int:
    """This server's monotonic clock, which camera requests carry: NTP never steps it during a session."""
    return int(time.monotonic() * 1000)


def gateway_capabilities(value: object) -> dict:
    if (
        not isinstance(value, dict)
        or set(value) != {"transport", "can_record", "can_track", "can_settings"}
        or value.get("transport") not in ("usb", "wifi")
        or not isinstance(value.get("can_record"), bool)
        or value["can_record"] != (value["transport"] == "wifi")
        or not isinstance(value.get("can_track"), bool)
        or value["can_track"] != (value["transport"] == "wifi")
        or not isinstance(value.get("can_settings"), bool)
        or value["can_settings"] != (value["transport"] == "wifi")
    ):
        raise ConfigError("The phone must declare its USB or Wi-Fi camera capabilities")
    return dict(value)


def validate_command(command: str, arguments: dict, allowed: frozenset = CAMERA_COMMANDS):
    if not isinstance(command, str) or command not in allowed or not isinstance(arguments, dict):
        raise ConfigError("Unknown camera command")
    if command == "suggestion_show":
        encoded = arguments.get("jpeg")
        if set(arguments) != {"jpeg"} or not isinstance(encoded, str) or not encoded:
            raise ConfigError("A suggestion needs one JPEG picture")
        if len(encoded) > (MAX_SUGGESTION_JPEG_BYTES + 2) // 3 * 4:
            raise ConfigError("The suggestion picture is too large for the phone")
    elif command == "vision_capture":
        if set(arguments) != {"source", "zoom"}:
            raise ConfigError("A phone picture needs source and zoom")
        phone_source(arguments["source"])
        phone_zoom(arguments["zoom"])
    elif command == "set_setting":
        expected = {"setting", "value", "voice_guard"} if "command_audio" in allowed else {"setting", "value"}
        if set(arguments) != expected:
            raise ConfigError("Changing a camera setting takes setting and value strings")
        settings.command(arguments["setting"], arguments["value"])
        guard = arguments.get("voice_guard")
        if guard is not None:
            validate_voice_guard(guard)
    elif command == "zoom":
        if set(arguments) - {"factor"}:
            raise ConfigError("Zoom takes an optional factor")
        if "factor" in arguments:
            zoom_factor(arguments["factor"])
    elif command == "track_stop":
        target = arguments.get("target_id")
        if set(arguments) - {"target_id"} or (arguments and (type(target) is not int or not 1 <= target <= 65535)):
            raise ConfigError("Stopping a selection takes an optional target_id integer within 1..65535")
    elif command == "selfie_tracking":
        if set(arguments) - {"enabled"} or ("enabled" in arguments and not isinstance(arguments["enabled"], bool)):
            raise ConfigError("Selfie tracking takes an optional enabled boolean")
    elif command == "tracking_view":
        if set(arguments) != {"object_target"} or type(arguments["object_target"]) is not bool:
            raise ConfigError("A tracking view needs an object_target boolean")
    elif command == "track_start":
        expected = {"view_id", "box", "object_target"} | ({"voice_guard"} if "command_audio" in allowed else set())
        if (
            set(arguments) != expected
            or not isinstance(arguments["view_id"], str)
            or len(arguments["view_id"]) != 32
            or type(arguments["object_target"]) is not bool
        ):
            raise ConfigError("Tracking needs the view_id, box, and object_target flag of a new tracking view")
        tracking_box(arguments["box"])
        if "command_audio" in allowed:
            if arguments["object_target"]:
                validate_voice_guard(arguments["voice_guard"])
            elif arguments["voice_guard"] is not None:
                raise ConfigError("Only object tracking takes a voice command guard")
    elif command == "audio_input_mode":
        if set(arguments) != {"measurement"} or not isinstance(arguments["measurement"], bool):
            raise ConfigError("Audio input mode needs a measurement boolean")
    elif command == "voice_route":
        route_arguments(arguments)
    elif command == "voice_say":
        if set(arguments) != {"output", "pcm", "session", "epoch"}:
            raise ConfigError("Routed speech needs an output, PCM, audio session, and epoch")
        device_key(arguments["output"], "output")
        if not isinstance(arguments["pcm"], str) or not 1 <= len(arguments["pcm"]) <= 3840000:
            raise ConfigError("Routed speech audio is empty or too long")
        if not isinstance(arguments["session"], str) or len(arguments["session"]) != 36:
            raise ConfigError("Routed speech needs the current audio session")
        if type(arguments["epoch"]) is not int or not 0 <= arguments["epoch"] <= 0xFFFFFFFF:
            raise ConfigError("Invalid routed speech epoch")
    elif command == "aim":
        if set(arguments) != {"pan_degrees", "tilt_degrees"}:
            raise ConfigError("Aim takes pan_degrees and tilt_degrees")
        # A null tilt turns the pan alone.
        for key, limit in (("pan_degrees", 360), ("tilt_degrees", 90)):
            value = arguments[key]
            if key == "tilt_degrees" and value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or abs(value) > limit:
                raise ConfigError(f"Aim {key} must be a number within -{limit}..{limit}")
    elif command == "move":
        if set(arguments) - {"direction", "seconds", "speed"}:
            raise ConfigError("Unexpected camera movement arguments")
        if arguments.get("direction") not in ("left", "right", "up", "down"):
            raise ConfigError("Camera direction must be left, right, up, or down")
        for key, default, minimum, maximum in (("seconds", 0.4, 0.05, 2), ("speed", 0.15, 0.05, 0.4)):
            value = arguments.get(key, default)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not minimum <= value <= maximum
            ):
                raise ConfigError(f"Camera {key} must be within {minimum}..{maximum}")
    elif arguments:
        raise ConfigError(f"Camera {command} takes no arguments")


def execute_command(camera, command: str, arguments: dict) -> dict:
    validate_command(command, arguments)
    if command in TRACKING_COMMANDS:
        if not camera.can_track:
            raise ConfigError("Native target selection is unavailable on this connection")
        if arguments.get("object_target"):
            raise ConfigError("Voice-selected objects require the Android gateway's active conversation")
        if command == "selfie_tracking":
            return camera.selfie_tracking(arguments.get("enabled"))
        if command == "tracking_observation":
            jpeg, state = camera.tracking_observation()
            return {**state, "jpeg": base64.b64encode(jpeg).decode("ascii")}
        if command == "tracking_view":
            started = time.monotonic()
            jpeg, identity = camera.tracking_view()
            return {
                "jpeg": base64.b64encode(jpeg).decode("ascii"),
                "view_id": identity,
                "age_ms": (time.monotonic() - started) * 1000,
            }
        if command == "track_start":
            return camera.start_tracking(arguments["view_id"], arguments["box"])
        return camera.tracking_status() if command == "tracking_status" else camera.stop_tracking(arguments.get("target_id"))
    if command == "status":
        return camera.status()
    if command in {"settings", "set_setting"}:
        if not camera.can_settings:
            raise ConfigError("Recording settings require the Pocket Wi-Fi connection")
        return camera.settings() if command == "settings" else camera.set_setting(arguments["setting"], arguments["value"])
    if command == "zoom":
        return camera.zoom(arguments.get("factor"))
    if command == "picture":
        captured = time.monotonic()
        age = camera.status().get("preview_age_seconds")
        if isinstance(age, bool) or not isinstance(age, (int, float)) or not 0 <= age <= 1.5:
            raise RuntimeError("Camera picture age is unavailable")
        jpeg = camera.picture()
        return {"jpeg": base64.b64encode(jpeg).decode("ascii"), "age_ms": (age + time.monotonic() - captured) * 1000}
    if command == "move":
        return camera.move(arguments["direction"], arguments.get("seconds", 0.4), arguments.get("speed", 0.15))
    if command == "stop":
        camera.stop()
        return {"stopped": True}
    if not camera.can_record:
        raise ConfigError("This camera connection cannot control native microSD recording")
    return camera.set_recording(command == "start_recording")


class PhonePeer:
    def __init__(self, websocket):
        self.websocket = websocket
        self.loop = asyncio.get_running_loop()
        self.pending: dict[str, asyncio.Future] = {}
        self._send_lock = asyncio.Lock()
        self.closed = False
        self.camera_capabilities = None

    async def send(self, message):
        if self.closed:
            raise RuntimeError("Phone connection is closed")
        async with self._send_lock:
            # Cellular links stall for a second or two; a longer stall is a lost phone.
            async with asyncio.timeout(5):
                await self.websocket.send(message if isinstance(message, bytes) else json.dumps(message))

    async def request(self, command: str, arguments: dict, timeout: float = 8) -> dict:
        validate_command(command, arguments, PHONE_COMMANDS)
        if len(self.pending) >= 4:
            raise RuntimeError("Phone camera has too many pending commands")
        identity = uuid.uuid4().hex
        future = self.loop.create_future()
        self.pending[identity] = future
        try:
            sent_ms = server_clock_ms()
            await self.send(
                {
                    "type": "camera_request",
                    "id": identity,
                    "command": command,
                    "arguments": arguments,
                    # Both on this server's monotonic clock: the phone learns that clock from sent_ms (its wall
                    # clock may disagree with this computer's by seconds) and refuses expired commands.
                    "sent_ms": sent_ms,
                    "deadline_ms": sent_ms + COMMAND_DEADLINE_MS,
                }
            )
            async with asyncio.timeout(timeout):
                response = await future
            if response.get("ok") is not True:
                raise RuntimeError(str(response.get("error", "Phone camera command failed"))[:500])
            result = response.get("result")
            if not isinstance(result, dict):
                raise RuntimeError("Phone camera returned an invalid result")
            return result
        except TimeoutError as exc:
            raise RuntimeError("Phone camera did not confirm the command; its outcome is uncertain") from exc
        finally:
            self.pending.pop(identity, None)

    def resolve(self, message: dict):
        identity = message.get("id")
        if not isinstance(identity, str):
            raise ValueError("Camera response needs a request id")
        future = self.pending.get(identity)
        if future is not None and not future.done():
            future.set_result(message)

    def close(self):
        self.closed = True
        for future in self.pending.values():
            if not future.done():
                future.set_exception(RuntimeError("Phone disconnected before confirming the command"))


class RemoteCamera:
    # The phone plays and hears the voice: it can move it between its own speaker and a headset.
    routes_voice = True
    # The Pocket reports where its gimbal points over USB and over Wi-Fi: camera_aim points it at a direction.
    can_aim = True

    def __init__(self, peer: PhonePeer, *, can_record: bool, can_track: bool, can_settings: bool):
        if any(type(value) is not bool for value in (can_record, can_track, can_settings)):
            raise ConfigError("Phone camera capabilities must be explicit")
        self.peer = peer
        self.can_record = can_record
        self.can_track = can_track
        self.can_settings = can_settings

    def _call(self, command: str, arguments: dict | None = None, timeout: float = 8) -> dict:
        # The existing realtime tool runner calls camera methods on worker threads.
        future = asyncio.run_coroutine_threadsafe(self.peer.request(command, arguments or {}, timeout), self.peer.loop)
        try:
            return future.result(timeout=timeout + 2)
        except TimeoutError as exc:
            future.cancel()
            raise RuntimeError("Phone camera request timed out without a confirmed outcome") from exc

    def status(self):
        started = time.monotonic()
        state = self._call("status")
        transit_bound = time.monotonic() - started
        age = state.get("state_age_seconds")
        if isinstance(age, bool) or not isinstance(age, (float, int)) or not 0 <= age <= 1.5 - transit_bound:
            raise RuntimeError(
                f"Phone camera state is stale or unavailable (device age {age!r} s, round trip {transit_bound:.3f} s)"
            )
        state["state_age_seconds"] = age + transit_bound
        preview_age = state.get("preview_age_seconds")
        if isinstance(preview_age, (float, int)) and not isinstance(preview_age, bool):
            state["preview_age_seconds"] = preview_age + transit_bound
        return state

    def picture(self) -> bytes:
        started = time.monotonic()
        result = self._call("picture")
        return self._picture_bytes(result, started)

    def vision_sources(self) -> dict:
        result = self._call("vision_sources")
        sources = result.get("sources")
        enabled = result.get("phone_cameras_enabled")
        if (
            type(enabled) is not bool
            or not isinstance(sources, list)
            or not sources
            or not isinstance(sources[0], dict)
            or sources[0].get("id") != "pocket"
        ):
            raise RuntimeError("Phone returned an invalid image source list")
        sources = [sources[0], *(source_description(item) for item in sources[1:])]
        if len({item["id"] for item in sources}) != len(sources) or (not enabled and len(sources) != 1):
            raise RuntimeError("Phone returned inconsistent camera availability")
        return {"sources": sources, "phone_cameras_enabled": enabled}

    def vision_capture(self, source: str, zoom: float) -> tuple[bytes, dict]:
        started = time.monotonic()
        result = self._call("vision_capture", {"source": phone_source(source), "zoom": phone_zoom(zoom)}, timeout=10)
        description = source_description(result.get("source"))
        actual = phone_zoom(result.get("zoom"))
        if (
            description["id"] != source
            or abs(actual - zoom) > 0.02
            or not description["min_zoom"] <= actual <= description["max_zoom"]
        ):
            raise RuntimeError("Phone did not confirm the requested camera and zoom")
        if result.get("mirrored") is not False or any(
            type(result.get(key)) is not int or not 1 <= result[key] <= 1280 for key in ("width", "height")
        ):
            raise RuntimeError("Phone did not confirm its image geometry")
        image = self._picture_bytes(result, started)
        return image, {
            "source": description,
            "zoom": actual,
            "mirrored": False,
            "width": result["width"],
            "height": result["height"],
        }

    def settings(self) -> dict:
        if not self.can_settings:
            raise ConfigError("Recording settings require the Pocket Wi-Fi connection")
        started = time.monotonic()
        result = self._call("settings", timeout=20)
        return self._settings_reply(result, started)

    def set_setting(self, name: str, value: str, *, voice_guard=None) -> dict:
        settings.command(name, value)
        if not self.can_settings:
            raise ConfigError("Recording settings require the Pocket Wi-Fi connection")
        started = time.monotonic()
        result = self._settings_reply(
            self._call("set_setting", {"setting": name, "value": value, "voice_guard": voice_guard}, timeout=20), started
        )
        if type(result.get("changed")) is not bool or not settings.confirmed(result, name, value):
            raise RuntimeError("Phone did not confirm the requested setting; its actual settings may have changed")
        return result

    def _settings_reply(self, result: dict, started: float) -> dict:
        transit = self._transit_bound_ms(result, started) / 1000
        age = result.get("state_age_seconds")
        if isinstance(age, bool) or not isinstance(age, (int, float)) or not 0 <= age <= 1.5 - transit:
            raise RuntimeError("Phone recording settings are stale")
        required = {
            "color_profile",
            "white_balance",
            "exposure_mode",
            "iso",
            "selected_iso",
            "selected_shutter",
            "shutter",
            "shutter_seconds",
            "ev_thirds",
            "focus_mode",
            "orientation",
            "video_format",
            "raw_codes",
            "capture_mode",
            "recording",
            "transitioning",
            "storing",
        }
        if not required <= result.keys():
            raise RuntimeError("Phone returned incomplete recording settings")
        return {**result, "state_age_seconds": age + transit}

    @staticmethod
    def _transit_bound_ms(result: dict, started: float) -> float:
        round_trip_ms = (time.monotonic() - started) * 1000
        service_ms = result.get("service_ms")
        if isinstance(service_ms, bool) or not isinstance(service_ms, (int, float)) or not 0 <= service_ms <= round_trip_ms + 10:
            raise RuntimeError("Phone camera did not report a valid processing duration")
        return max(0, round_trip_ms - service_ms)

    @staticmethod
    def _picture_bytes(result: dict, started: float) -> bytes:
        transit_bound_ms = RemoteCamera._transit_bound_ms(result, started)
        age = result.get("age_ms")
        encoded = result.get("jpeg")
        if isinstance(age, bool) or not isinstance(age, (int, float)) or not 0 <= age <= 1500 - transit_bound_ms:
            raise RuntimeError("Phone camera picture is stale")
        if not isinstance(encoded, str) or len(encoded) > MAX_JPEG_BYTES * 4 // 3 + 4:
            raise RuntimeError("Phone camera picture is too large or missing")
        jpeg = base64.b64decode(encoded, validate=True)
        if not jpeg.startswith(b"\xff\xd8") or not jpeg.endswith(b"\xff\xd9") or len(jpeg) > MAX_JPEG_BYTES:
            raise RuntimeError("Phone camera did not return a complete JPEG")
        return jpeg

    def _tracking_view(self, object_target: bool) -> tuple[bytes, str, dict]:
        if not self.can_track:
            raise ConfigError("Native target selection is unavailable on this connection")
        started = time.monotonic()
        result = self._call("tracking_view", {"object_target": object_target}, timeout=20)
        identity = result.get("view_id")
        if not isinstance(identity, str) or len(identity) != 32:
            raise RuntimeError("Phone did not identify its tracking view")
        return self._picture_bytes(result, started), identity, result

    def tracking_view(self) -> tuple[bytes, str]:
        image, identity, _ = self._tracking_view(False)
        return image, identity

    def object_view(self) -> tuple[bytes, str, dict]:
        image, identity, result = self._tracking_view(True)
        return image, identity, audio_state(result.get("audio"))

    def zoom(self, factor: float | None = None) -> dict:
        arguments = {} if factor is None else {"factor": zoom_factor(factor)}
        started = time.monotonic()
        result = self._call("zoom", arguments, timeout=20)
        age = result.get("state_age_seconds")
        transit = self._transit_bound_ms(result, started) / 1000
        if isinstance(age, bool) or not isinstance(age, (int, float)) or not 0 <= age <= 1.5 - transit:
            raise RuntimeError("Phone zoom confirmation is stale")
        result = {**result, "state_age_seconds": age + transit}
        current, minimum, maximum = (zoom_factor(result.get(key)) for key in ("factor", "min_factor", "max_factor"))
        if not minimum <= current <= maximum or not isinstance(result.get("changed"), bool):
            raise RuntimeError("Phone returned an invalid zoom range or change confirmation")
        if factor is not None and abs(current - factor) > 0.01:
            raise RuntimeError("Phone did not confirm the requested zoom; its actual zoom may have changed")
        return result

    def tracking_status(self) -> dict:
        started = time.monotonic()
        return self._tracking_result(self._call("tracking_status"), started)

    def tracking_observation(self) -> tuple[bytes, dict]:
        started = time.monotonic()
        result = self._call("tracking_observation")
        skew = result.get("image_state_skew_ms")
        if isinstance(skew, bool) or not isinstance(skew, (int, float)) or not 0 <= skew <= 250:
            raise RuntimeError("The tracking picture and subject report are too far apart")
        image = self._picture_bytes(result, started)
        state = self._tracking_result({k: v for k, v in result.items() if k != "jpeg"}, started)
        return image, state

    def selfie_tracking(self, enabled: bool | None = None) -> dict:
        if not self.can_track:
            raise ConfigError("FT (Selfie) control is unavailable on this connection")
        arguments = {} if enabled is None else {"enabled": enabled}
        validate_command("selfie_tracking", arguments)
        started = time.monotonic()
        result = self._call("selfie_tracking", arguments, timeout=20)
        if self._transit_bound_ms(result, started) > 1500:
            raise RuntimeError("Phone FT (Selfie) confirmation is stale")
        if not isinstance(result.get("enabled"), bool) or not isinstance(result.get("changed"), bool):
            raise RuntimeError("Phone did not report its FT (Selfie) setting")
        if enabled is not None and result["enabled"] != enabled:
            raise RuntimeError("Phone did not confirm the requested FT (Selfie) setting")
        return result

    @staticmethod
    def _tracking_result(result: dict, started: float) -> dict:
        if not isinstance(result.get("active"), bool) or not isinstance(result.get("subject_visible"), bool):
            raise RuntimeError("Phone did not confirm its native tracking state")
        transit = RemoteCamera._transit_bound_ms(result, started) / 1000
        if transit > 1.5:
            raise RuntimeError("Phone native tracking confirmation is stale")
        if result["subject_visible"] or "subject_age_seconds" in result:
            age = result.get("subject_age_seconds")
            if isinstance(age, bool) or not isinstance(age, (int, float)) or not math.isfinite(age) or age < 0:
                raise RuntimeError("Phone subject report age is unavailable")
            result = {**result, "subject_age_seconds": age + transit}
            if age + transit > 0.75:
                result["subject_visible"] = False
                result.pop("box", None)
        return result

    def start_tracking(self, view_id: str, box: object, *, object_target: bool = False, voice_guard=None) -> dict:
        started = time.monotonic()
        result = self._call(
            "track_start",
            {"view_id": view_id, "box": list(tracking_box(box)), "object_target": object_target, "voice_guard": voice_guard},
            30,
        )
        # A rejected command raises above; do not stop some already-active target in that case.
        # Once the phone accepted our selection, a stale return must not leave it following after a tool failure.
        try:
            state = self._tracking_result(result, started)
            if state.get("active") is not True or state.get("subject_visible") is not True:
                raise RuntimeError("Phone did not confirm a currently visible native tracking target")
            return state
        except RuntimeError as exc:
            try:
                stopped = self.stop_tracking(target_id=result.get("target_id"))
            except (RuntimeError, OSError, ValueError) as stop_error:
                raise RuntimeError(
                    f"Tracking confirmation failed and stopping failed; stop it on the Pocket: {stop_error}"
                ) from exc
            if stopped.get("selection_replaced"):
                raise RuntimeError(f"{exc}; the camera selected another target, which was left unchanged") from exc
            raise RuntimeError(f"{exc}; tracking was stopped") from exc

    def stop_tracking(self, target_id: int | None = None) -> dict:
        started = time.monotonic()
        arguments = {} if target_id is None else {"target_id": target_id}
        result = self._tracking_result(self._call("track_stop", arguments, timeout=15), started)
        if target_id is not None and result.get("selection_replaced") is True and result.get("target_id") != target_id:
            return result
        if result["active"]:
            raise RuntimeError("Phone did not confirm that native tracking stopped")
        return result

    def move(self, direction: str, seconds=0.4, speed=0.15):
        return self._call("move", {"direction": direction, "seconds": seconds, "speed": speed})

    def stop(self):
        return self._call("stop", timeout=15)

    def aim(self, pan_degrees: float, tilt_degrees: float | None) -> dict:
        """Point at an absolute direction of the Pocket's body (pan 0 its front, 180 its selfie side; tilt 0 level), or
        turn the pan alone with tilt None; returns where it got."""
        result = self._call("aim", {"pan_degrees": pan_degrees, "tilt_degrees": tilt_degrees}, AIM_TIMEOUT_SECONDS)
        for key in ("pan_degrees", "tilt_degrees"):
            value = result.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise RuntimeError("The phone did not report where the camera points")
        return result

    def show_suggestion(self, jpeg: bytes) -> dict:
        """Put a suggestion picture on the phone's screen; returns its size once the phone shows it."""
        if not jpeg.startswith(b"\xff\xd8") or not jpeg.endswith(b"\xff\xd9"):
            raise ConfigError("A suggestion picture must be a whole JPEG")
        result = self._call("suggestion_show", {"jpeg": base64.b64encode(jpeg).decode("ascii")}, timeout=15)
        if result.get("shown") is not True or any(
            type(result.get(key)) is not int or result[key] < 1 for key in ("width", "height")
        ):
            raise RuntimeError("The phone did not confirm that it shows the suggestion picture")
        return {"shown": True, "width": result["width"], "height": result["height"]}

    def route_voice(self, arguments: dict) -> dict:
        selection = route_arguments(arguments)
        result = audio_state(self._call("voice_route", selection, timeout=12))
        if any(result[direction]["key"] != key for direction, key in selection.items()):
            raise RuntimeError("The phone did not confirm the selected audio devices")
        return result

    def say_voice(self, output: str, pcm: bytes, session: str, epoch: int) -> dict:
        result = self._call(
            "voice_say",
            {
                "output": output,
                "pcm": base64.b64encode(pcm).decode("ascii"),
                "session": session,
                "epoch": epoch,
            },
            timeout=45,
        )
        if (
            result.get("spoken") is not True
            or result.get("default_restored") is not True
            or result.get("output", {}).get("key") != output
        ):
            raise RuntimeError("The phone did not confirm routed speech and restoration")
        result["audio"] = audio_state(result.get("audio"))
        if result["audio"]["session"] != session or result["audio"]["epoch"] != epoch:
            raise RuntimeError("Routed speech completed in a different or interrupted audio session")
        return result

    def command_audio(self) -> dict:
        return audio_state(self._call("command_audio"))

    def voice_status(self) -> dict:
        started = time.monotonic()
        result = self._call("voice_status")
        if self._transit_bound_ms(result, started) > 1500:
            raise RuntimeError("Phone voice route confirmation is stale")
        return audio_state(result)

    def audio_input(self) -> dict:
        """Reply after a new microphone packet, draining any earlier upload backlog in order."""
        started = time.monotonic()
        result = self._call("audio_input")
        if self._transit_bound_ms(result, started) > 1500:
            raise RuntimeError("Phone microphone input confirmation is stale")
        return result

    def audio_input_mode(self, measurement: bool) -> None:
        result = self._call("audio_input_mode", {"measurement": measurement})
        if result.get("measurement") is not measurement:
            raise RuntimeError("The phone did not confirm its microphone mode")

    def set_recording(self, recording: bool):
        if not self.can_record:
            raise ConfigError("This USB connection cannot control native microSD recording")
        if not isinstance(recording, bool):
            raise ConfigError("Recording must be true or false")
        result = self._call("start_recording" if recording else "stop_recording")
        age = result.get("state_age_seconds")
        if isinstance(age, bool) or not isinstance(age, (int, float)) or not 0 <= age <= 1.5:
            raise RuntimeError("Phone recording confirmation is stale")
        if (
            result.get("recording") is not recording
            or result.get("transitioning") is not False
            or result.get("storing") is not False
        ):
            raise RuntimeError("Phone did not confirm the requested stable recording state")
        return result
