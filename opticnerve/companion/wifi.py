"""One local Pocket 3 Wi-Fi session: preview, bounded gimbal motion, and recording.

The caller joins the camera's Wi-Fi first. UDP sequencing and acknowledgements
stay on this machine; a phone gateway uses the same semantic command boundary.
"""

from __future__ import annotations

import ipaddress
import math
import queue
import random
import socket
import struct
import threading
import time
from collections.abc import Callable
from fractions import Fraction
from typing import Any

from ..errors import ConfigError
from ..proc import uv_sync_hint
from . import settings
from .properties import status_topic, subscribe
from .protocol import (
    APP_INFO,
    PAIR_PAYLOAD,
    PRESENCE,
    CommandWindow,
    Message,
    MessageReader,
    VideoAssembler,
    acknowledgement,
    camera_state,
    datagram,
    handshake,
    parse_datagram,
    stick,
)
from .recording_voice import stable_recording
from .tracking import TrackingView, observation_skew, selection, selfie_parameter, selfie_state, tracking_state
from .zoom import LENS_UNITS, TOPICS, zoom_factor, zoom_limit, zoom_position

FRESH_SECONDS = 1.5
COMMAND_TIMEOUT = 5.0
DIRECTIONS = {"left": (-1, 0), "right": (1, 0), "up": (0, 1), "down": (0, -1)}


class PocketWifi:
    """Own one connection, with bounded transport retransmission and no reconnects."""

    can_record = True
    can_settings = True
    can_track = True
    # The voice plays on the computer's browser client, not through the camera.
    routes_voice = False
    # The gimbal turns by stick; its angles come in 04/05 reports, which this computer driver does not read yet (the
    # phone gateway does), so it offers no camera_aim.
    can_aim = False

    def __init__(self, host: str = "192.168.2.1", *, check_link: Callable[[], None] | None = None):
        try:
            address = ipaddress.ip_address(host)
        except ValueError as exc:
            raise ConfigError("The Pocket Wi-Fi host must be a local IPv4 address") from exc
        if address.version != 4 or not address.is_private or address.is_unspecified or address.is_multicast:
            raise ConfigError("The Pocket Wi-Fi host must be a local IPv4 address")
        try:
            import av
        except ImportError as exc:
            raise ConfigError(f"Pocket Wi-Fi needs PyAV: {uv_sync_hint('companion')}") from exc
        self.host = host
        self._check_link = check_link
        self._av = av
        self._decoder = av.CodecContext.create("h264", "r")
        self._assembler = VideoAssembler()
        self._socket: socket.socket | None = None
        self._poke: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._closed = threading.Event()
        self._ready = threading.Event()
        self._condition = threading.Condition()
        self._send_lock = threading.Lock()
        self._action_lock = threading.Lock()
        self._move_cancel = threading.Event()
        self._move_generation = 0
        self._failure: BaseException | None = None
        self._session = random.randrange(0x1000, 0xFFFE)
        self._base = random.randrange(0x1000, 0xF000) & 0xFFF8
        self._link_sequence = 0
        self._data_sequence = 0
        self._message_sequence = 0xA000
        self._count = 0
        self._cursors = [0, self._base, self._base]
        self._waiters: dict[int, queue.Queue[Message]] = {}
        self._properties = {}
        self._commands = CommandWindow()
        self._latest: Any = None
        self._image_at = 0.0
        self._unit_at = 0.0
        self._state: dict | None = None
        self.on_recording_state: Callable[[bool, float], None] | None = None
        self._state_at = 0.0
        self._battery: int | None = None
        self._owns_recording = False
        self._owns_tracking = False
        self._tracking_view = TrackingView()
        self._tracking_subject = None
        self._tracking_id = 0
        self.frames_received = 0
        self.decode_errors = 0

    def __enter__(self):
        try:
            self._poke = socket.create_connection((self.host, 7001), timeout=3)
            self._poke.sendall(Message(2, 7, 0x8092, 0x40, 7, 0x45, PAIR_PAYLOAD).encode())
            self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._socket.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 2 * 1024 * 1024)
            self._socket.bind(("0.0.0.0", 0))
            self._socket.connect((self.host, 9004))
            self._socket.settimeout(0.01)
            self._thread = threading.Thread(target=self._run, name="pocket-wifi", daemon=True)
            self._thread.start()
            deadline = time.monotonic() + 12
            with self._condition:
                while not (self._ready.is_set() and self._state and self._latest is not None):
                    self._check()
                    if self._state and self._state["capture_mode"] == 0x23:
                        raise ConfigError("Pocket is in USB webcam mode. Unplug USB and select Video for Wi-Fi preview.")
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise RuntimeError("Pocket did not provide a fresh preview and camera state within 12 seconds")
                    self._condition.wait(min(remaining, 0.1))
            return self
        except BaseException:
            self.close()
            raise

    def __exit__(self, *_exc):
        self.close()

    def _check(self):
        if self._failure is not None:
            raise RuntimeError(f"Pocket Wi-Fi session failed: {self._failure}") from self._failure
        if self._closed.is_set():
            raise RuntimeError("Pocket Wi-Fi session is closed")
        if self._check_link is not None:
            self._check_link()

    def _link(self, kind: int, payload: bytes):
        with self._send_lock:
            assert self._socket is not None
            self._socket.send(datagram(kind, self._session, self._link_sequence, payload))
            self._link_sequence = (self._link_sequence + 8) & 0xFFFF

    def _send_message(self, message: Message):
        with self._send_lock:
            assert self._socket is not None
            seq = self._data_sequence
            routing = struct.pack("<HH4xBB2x", (seq - 8) & 0xFFFF, seq, self._count & 0xFF, 1)
            packet = datagram(5, self._session, seq, routing + message.encode())
            self._commands.remember(seq, packet, time.monotonic())
            self._socket.send(packet)
            self._data_sequence = (seq + 8) & 0xFFFF
            self._count += 1
            return seq

    def _send(
        self, command_set: int, command_id: int, payload: bytes = b"", receiver: int = 1, flags: int = 0x40, *, wait_ack=False
    ):
        with self._condition:
            self._check()
            sequence = self._message_sequence
            self._message_sequence = (sequence + 1) & 0xFFFF
        packet_sequence = self._send_message(Message(2, receiver, sequence, flags, command_set, command_id, payload))
        if wait_ack:
            deadline = time.monotonic() + 0.7
            while True:
                self._check()
                with self._send_lock:
                    pending = any(item.sequence == packet_sequence for item in self._commands.pending)
                if not pending:
                    break
                if time.monotonic() >= deadline:
                    raise RuntimeError("Pocket did not confirm the gimbal stop packet")
                with self._condition:
                    self._condition.wait(0.025)
        return sequence

    def _request(self, command_set: int, command_id: int, payload: bytes = b"", receiver: int = 1) -> bytes:
        waiter: queue.Queue[Message] = queue.Queue(maxsize=1)
        # Register before sending; an immediate camera response must not be lost.
        with self._condition:
            self._check()
            sequence = self._message_sequence
            self._message_sequence = (sequence + 1) & 0xFFFF
            self._waiters[sequence] = waiter
        try:
            self._send_message(Message(2, receiver, sequence, 0x40, command_set, command_id, payload))
            deadline = time.monotonic() + COMMAND_TIMEOUT
            while True:
                self._check()
                try:
                    response = waiter.get(timeout=0.1)
                    break
                except queue.Empty:
                    if time.monotonic() >= deadline:
                        raise RuntimeError("Pocket command was not acknowledged; its physical outcome is uncertain") from None
            if response.command != (command_set, command_id) or response.sender != receiver:
                raise RuntimeError("Pocket replied with a mismatched command")
            if not response.payload or response.payload[0] != 0:
                raise RuntimeError(f"Pocket refused {command_set:02x}/{command_id:02x}: {response.payload[:4].hex()}")
            return response.payload
        finally:
            with self._condition:
                self._waiters.pop(sequence, None)

    def _handshake(self):
        self._link(0, handshake(self._base))
        deadline = time.monotonic() + 3
        accepted = False
        while time.monotonic() < deadline and not self._closed.is_set():
            try:
                assert self._socket is not None
                packet = self._socket.recv(65535)
            except socket.timeout:
                continue
            kind, session, _, payload = parse_datagram(packet)
            if session != self._session:
                continue
            if kind == 0:
                accepted = True
            elif accepted and kind == 1 and len(payload) >= 26:
                self._link_sequence = (self._base + 8) & 0xFFFF
                self._data_sequence = (int.from_bytes(payload[:2], "little") + 8) & 0xFFFF
                return
        raise RuntimeError("Pocket Wi-Fi handshake did not finish")

    def _run(self):
        try:
            self._handshake()
            self._link(4, acknowledgement(*self._cursors))
            self._send(0, 0x81, APP_INFO, receiver=0x48, flags=0x80)
            self._send(0, 0x88, PRESENCE, receiver=0x28)
            self._send(3, 0xDA, bytes.fromhex("05ffffffff"), receiver=3)
            self._send(4, 0x50, bytes.fromhex("010405"), receiver=4)
            self._send(2, 0x68, b"\x08")
            self._send(9, 0xA8, bytes((0, 4, 2)) + bytes(7), receiver=8)
            self._ready.set()
            ack_at = presence_at = time.monotonic()
            packet_at = ack_at
            while not self._closed.is_set():
                now = time.monotonic()
                if now - ack_at >= 0.025:
                    self._link(4, acknowledgement(*self._cursors))
                    with self._send_lock:
                        for packet in self._commands.due(now):
                            self._socket.send(packet)
                    ack_at = now
                if now - presence_at >= 1:
                    self._send(0, 0x88, PRESENCE, receiver=0x28)
                    self._send(4, 0x50, bytes.fromhex("010405"), receiver=4)
                    presence_at = now
                if now - packet_at > 3:
                    raise RuntimeError("Pocket stopped sending telemetry")
                try:
                    assert self._socket is not None
                    data = self._socket.recv(65535)
                except socket.timeout:
                    continue
                kind, session, sequence, payload = parse_datagram(data)
                if session != self._session:
                    continue
                packet_at = now
                self._receive(kind, sequence, payload, now)
        except BaseException as exc:
            if not self._closed.is_set():
                self._failure = exc
        finally:
            with self._condition:
                self._condition.notify_all()

    def _receive(self, kind: int, sequence: int, payload: bytes, now: float):
        if kind == 2:
            self._cursors[0] = sequence
            if payload[12:16] == b"\0\0\x01\xff":
                self._unit_at = now
            unit = self._assembler.feed(sequence, payload)
            if unit:
                try:
                    packet = self._av.Packet(unit)
                    packet.pts = int(self._unit_at * 1_000_000)
                    packet.time_base = Fraction(1, 1_000_000)
                    frames = self._decoder.decode(packet)
                except self._av.error.InvalidDataError:
                    # A damaged H.264 picture must not replace the last valid frame.
                    self.decode_errors += 1
                    return
                for frame in frames:
                    with self._condition:
                        if frame.time is None:
                            raise RuntimeError("Pocket decoder did not preserve the picture timestamp")
                        self._latest, self._image_at = frame, float(frame.time)
                        self.frames_received += 1
                        self._condition.notify_all()
            return
        if kind == 1 and len(payload) >= 26:
            if now - self._image_at > 0.5:
                self._cursors[0] = int.from_bytes(payload[2:4], "little")
            self._cursors[1] = int.from_bytes(payload[10:12], "little")
            self._cursors[2] = int.from_bytes(payload[18:20], "little")
            with self._send_lock:
                self._commands.acknowledge(self._cursors[2])
        elif kind == 3:
            self._cursors[1] = sequence
        for message in MessageReader().feed(payload):
            if message.flags & 0xC0 == 0x40:
                reply = b"\x00"
                if message.command == (0, 0x81):
                    reply = APP_INFO
                elif message.command == (0, 0x88) and message.payload[:1] == b"\x19":
                    reply = bytes.fromhex("1a00000000")
                self._send_message(Message(2, message.sender, message.sequence, 0x80, *message.command, reply))
            with self._condition:
                if message.flags & 0x80:
                    waiter = self._waiters.get(message.sequence)
                    if waiter is not None and waiter.empty():
                        waiter.put_nowait(message)
                if message.command == (2, 0x80):
                    previous = stable_recording(self._state)
                    self._state, self._state_at = camera_state(message.payload), now
                    recording = stable_recording(self._state)
                    if recording is not None and recording != previous and self.on_recording_state is not None:
                        self.on_recording_state(recording, now)
                elif message.command == (0x0D, 2) and len(message.payload) >= 21:
                    self._battery = message.payload[20]
                elif message.command == (2, 0x89):
                    self._tracking_subject = (now, message.payload)
                elif message.command == (0, 0x99):
                    topic = status_topic(message.payload)
                    if topic is not None:
                        self._properties[topic[0]] = (now, topic[1])
                self._condition.notify_all()

    def status(self) -> dict:
        with self._condition:
            self._check()
            age = time.monotonic() - self._state_at
            if self._state is None or age > FRESH_SECONDS:
                raise RuntimeError("Pocket recording state is stale or unavailable")
            return {
                **self._state,
                "battery_percent": self._battery,
                "state_age_seconds": round(age, 3),
                "preview_age_seconds": round(time.monotonic() - self._image_at, 3),
                "frames_received": self.frames_received,
                "dropped_video_frames": self._assembler.dropped,
                "retransmitted_command_packets": self._commands.retransmissions,
            }

    def frame(self, *, fresh: bool = False):
        return self._frame(fresh=fresh)[0]

    def _frame(self, *, fresh: bool = False):
        with self._condition:
            requested = time.monotonic()
            while fresh and self._image_at <= requested:
                self._check()
                if time.monotonic() - requested >= 2.5:
                    raise RuntimeError("Pocket did not deliver a new picture")
                self._condition.wait(0.1)
            self._check()
            if self._latest is None or time.monotonic() - self._image_at > FRESH_SECONDS:
                raise RuntimeError("Pocket preview is stale or unavailable")
            frame = self._latest
            at = self._image_at
        return frame.to_ndarray(format="bgr24"), at

    def picture(self) -> bytes:
        return self._picture()[0]

    def _picture(self):
        from ..body import require_numpy

        require_numpy()
        try:
            import cv2
        except ImportError as exc:
            raise ConfigError(f"Pocket pictures need OpenCV: {uv_sync_hint('vision')}") from exc
        frame, at = self._frame(fresh=True)
        ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            raise RuntimeError("Could not encode the Pocket picture")
        return jpeg.tobytes(), at

    def tracking_view(self) -> tuple[bytes, str]:
        with self._action_lock:
            jpeg = self.picture()
            return jpeg, self._tracking_view.issue()

    def _read_properties(self, topics) -> dict:
        requested = time.monotonic()
        with self._condition:
            before = {topic: self._properties.get(topic) for topic in topics}
        for topic in topics:
            self._request(0, 0x99, subscribe(topic), receiver=0x28)
        with self._condition:
            while any(self._properties.get(topic) is before[topic] for topic in topics):
                self._check()
                if time.monotonic() - requested > 3:
                    raise RuntimeError("Pocket did not report fresh camera properties")
                self._condition.wait(0.05)
            reports = {topic: self._properties[topic] for topic in topics}
            if any(time.monotonic() - report[0] > FRESH_SECONDS for report in reports.values()):
                raise RuntimeError("Pocket camera property status is stale")
            return reports

    def settings(self) -> dict:
        with self._action_lock:
            return self._settings()

    def _settings(self, *, exposure_mode: str | None = None) -> dict:
        reports = self._read_properties(settings.TOPICS)
        result = settings.decode({name: report[1] for name, report in reports.items()})
        if exposure_mode is not None and result["exposure_mode"] != exposure_mode:
            # During a mode transition, old telemetry can outlive the old shutter getter.
            # Wait for the requested mode before querying its dependent selections.
            result.update(selected_iso=None, selected_shutter=None)
        else:
            iso = self._request(2, 0x2B)
            shutter = self._request(2, 0x29) if result["exposure_mode"] == "manual" else None
            result.update(settings.selections(iso, shutter))
        state = self.status()
        age = max(state["state_age_seconds"], time.monotonic() - min(value[0] for value in reports.values()))
        if age > FRESH_SECONDS:
            raise RuntimeError("Pocket recording settings are stale")
        return {
            **result,
            **{key: state[key] for key in ("capture_mode", "recording", "transitioning", "storing")},
            "state_age_seconds": age,
        }

    def set_setting(self, name: str, value: str) -> dict:
        command_id, payload = settings.command(name, value)
        with self._action_lock:
            current = self._settings()
            settings.require_writable(current, name, value)
            changed = settings.selected(current, name) != value
            if changed:
                self._tracking_view.invalidate()
                self._request(2, command_id, payload)
                deadline = time.monotonic() + 3
                while True:
                    current = self._settings(exposure_mode=value if name == "exposure_mode" else None)
                    if settings.confirmed(current, name, value):
                        break
                    if time.monotonic() >= deadline:
                        raise RuntimeError("Pocket did not confirm the requested setting; its actual settings may have changed")
                    with self._condition:
                        self._condition.wait(0.05)
            return {**current, "setting": name, "value": value, "changed": changed}

    def zoom(self, factor: float | None = None) -> dict:
        if factor is not None:
            factor = zoom_factor(factor)
        with self._action_lock:
            self._read_properties(TOPICS)
            with self._condition:
                if any(time.monotonic() - self._properties[topic][0] > FRESH_SECONDS for topic in TOPICS):
                    raise RuntimeError("Pocket zoom or video format status is stale")
                maximum = zoom_limit(self.status()["capture_mode"], self._properties[TOPICS[1]][1][0])
                report = self._properties[TOPICS[0]]
                current = zoom_position(report[1])
            if factor is not None and factor > maximum:
                raise ConfigError(f"Zoom is limited to {maximum:g}x at the current resolution")
            target = current if factor is None else round(factor * LENS_UNITS)
            changed = target != current
            if changed:
                self._tracking_view.invalidate()
                sent = time.monotonic()
                with self._condition:
                    previous = self._properties[TOPICS[0]]
                self._request(2, 0xB8, b"\x0a\x4e" + struct.pack("<H", target))
                with self._condition:
                    while True:
                        self._check()
                        report = self._properties[TOPICS[0]]
                        _, data = report
                        current = zoom_position(data)
                        if report is not previous and current == target:
                            if time.monotonic() - report[0] > FRESH_SECONDS:
                                raise RuntimeError("Pocket zoom confirmation is stale; its actual zoom may have changed")
                            break
                        if time.monotonic() - sent > 3:
                            raise RuntimeError("Pocket did not confirm the requested zoom; its actual zoom may have changed")
                        self._condition.wait(0.05)
            with self._condition:
                report, video = (self._properties[topic] for topic in TOPICS)
                state = self.status()
                maximum = zoom_limit(state["capture_mode"], video[1][0])
                current = zoom_position(report[1])
                age = max(0, time.monotonic() - min(report[0], video[0]), state["state_age_seconds"])
                if age > FRESH_SECONDS:
                    raise RuntimeError("Pocket zoom or video format confirmation is stale; its actual zoom may have changed")
                if factor is not None and current != target:
                    raise RuntimeError("Pocket zoom changed before confirmation; read its current value")
                if current > maximum * LENS_UNITS:
                    raise RuntimeError("Pocket zoom and current video format disagree; read the current values again")
                return {
                    "factor": current / LENS_UNITS,
                    "min_factor": 1.0,
                    "max_factor": maximum,
                    "changed": changed,
                    "state_age_seconds": age,
                }

    def tracking_status(self) -> dict:
        return self._tracking_snapshot()[0]

    def tracking_observation(self) -> tuple[bytes, dict]:
        with self._action_lock:
            jpeg, pictured = self._picture()
            state, subject = self._tracking_snapshot()
            if subject is None:
                raise RuntimeError("The Pocket did not report its tracking subject")
            skew = observation_skew(pictured, subject[0])
            return jpeg, {**state, "image_state_skew_ms": skew, "age_ms": (time.monotonic() - pictured) * 1000}

    def selfie_tracking(self, enabled: bool | None = None) -> dict:
        payload = selfie_parameter(enabled)
        if enabled is None:
            return {"enabled": selfie_state(self._request(2, 0x8E, payload)), "changed": False}
        with self._action_lock:
            current = selfie_state(self._request(2, 0x8E, selfie_parameter()))
            changed = enabled is not None and current != enabled
            if changed:
                self._tracking_view.invalidate()
                self._request(2, 0x8E, payload)
                current = selfie_state(self._request(2, 0x8E, selfie_parameter()))
                if current != enabled:
                    raise RuntimeError("Pocket did not confirm the requested FT (Selfie) setting; check it on the camera")
            return {"enabled": current, "changed": changed}

    def _tracking_snapshot(self):
        reply = self._request(2, 0xA5, b"\0")
        with self._condition:
            subject = self._tracking_subject
            return tracking_state(reply, subject, time.monotonic()), subject

    def start_tracking(self, view_id: str, box: object) -> dict:
        # Validate before consuming a view or issuing any physical command.
        target = self._tracking_id % 65535 + 1
        payload = selection(target, box)
        generation = self._move_generation
        with self._action_lock:
            if generation != self._move_generation:
                raise RuntimeError("Tracking selection was canceled")
            self._tracking_view.require(view_id)
            if self.tracking_status()["active"]:
                raise ConfigError("Native tracking is already active; stop it before choosing another subject")
            if generation != self._move_generation:
                raise RuntimeError("Tracking selection was canceled")
            self._tracking_view.consume(view_id)
            self._tracking_id = target
            self._owns_tracking = True
            with self._condition:
                self._tracking_subject = None
            try:
                self._request(2, 0xA6, payload)
                deadline = time.monotonic() + 2
                confirmed, after = False, None
                while time.monotonic() < deadline:
                    if generation != self._move_generation:
                        raise RuntimeError("Tracking selection was canceled")
                    state, subject = self._tracking_snapshot()
                    if generation != self._move_generation:
                        raise RuntimeError("Tracking selection was canceled")
                    if state["active"] and state["target_id"] == target:
                        if not confirmed:
                            confirmed, after = True, subject
                        elif subject is not after and state["subject_visible"]:
                            return state
                    time.sleep(0.05)
                raise RuntimeError("Pocket did not confirm a visible tracking target; selection was cleared")
            except Exception as error:
                try:
                    self._clear_tracking()
                except Exception as cleanup:
                    raise RuntimeError(
                        f"Native tracking outcome is uncertain; stop it on the Pocket. Selection: {error}. Cleanup: {cleanup}"
                    ) from cleanup
                raise

    def _clear_tracking(self) -> dict:
        self._tracking_view.invalidate()
        self._request(2, 0xA6, bytes(21))
        deadline = time.monotonic() + 2
        while True:
            state = self.tracking_status()
            if not state["active"]:
                break
            if time.monotonic() >= deadline:
                raise RuntimeError("Pocket did not confirm that native tracking stopped; stop it on the camera")
            time.sleep(0.05)
        self._owns_tracking = False
        return state

    def stop_tracking(self, target_id: int | None = None) -> dict:
        self._move_generation += 1
        self._move_cancel.set()
        with self._action_lock:
            if target_id is not None:
                state = self.tracking_status()
                if state["active"] and state["target_id"] != target_id:
                    self._owns_tracking = False
                    return {**state, "selection_replaced": True}
            return self._clear_tracking()

    def set_recording(self, recording: bool) -> dict:
        if not isinstance(recording, bool):
            raise ConfigError("Recording must be true or false")
        with self._action_lock:
            state = self.status()
            if state["transitioning"] or state["storing"]:
                raise RuntimeError("Pocket is still changing recording state or saving the previous clip")
            if state["recording"] == recording:
                return {**state, "changed": False}
            if recording and (state["capture_mode"] != 1 or state["total_mb"] == 0 or state["remaining_seconds"] < 5):
                raise ConfigError("Select Video mode and insert a microSD card with at least five seconds free")
            if recording:
                # If the ACK is lost, close() must still attempt to stop this session's recording.
                self._owns_recording = True
            sent_at = time.monotonic()
            self._request(2, 2, bytes((int(recording),)))
            deadline = sent_at + COMMAND_TIMEOUT
            with self._condition:
                while True:
                    self._check()
                    state = self._state
                    if (
                        state
                        and self._state_at > sent_at
                        and state["recording"] == recording
                        and not state["transitioning"]
                        and not state["storing"]
                    ):
                        if not recording:
                            self._owns_recording = False
                        return {**self.status(), "changed": True}
                    if time.monotonic() >= deadline:
                        raise RuntimeError("Pocket accepted the command but did not confirm its recording state")
                    self._condition.wait(0.05)

    def move(self, direction: str, seconds: float = 0.4, speed: float = 0.15) -> dict:
        if direction not in DIRECTIONS:
            raise ConfigError("Camera direction must be left, right, up, or down")
        if not math.isfinite(seconds) or not 0.05 <= seconds <= 2:
            raise ConfigError("Camera movement must last 0.05 to 2 seconds")
        if not math.isfinite(speed) or not 0.05 <= speed <= 0.4:
            raise ConfigError("Camera speed must be within 0.05..0.4")
        generation = self._move_generation
        with self._action_lock:
            self.status()
            self._tracking_view.invalidate()
            if self.tracking_status()["active"]:
                self._clear_tracking()
            # Clear before checking the generation: a stop() landing in between still sets the event again.
            self._move_cancel.clear()
            if generation != self._move_generation:
                return {"direction": direction, "seconds": 0, "stopped": True, "cancelled": True}
            pan, tilt = DIRECTIONS[direction]
            deadline = time.monotonic() + seconds
            try:
                while time.monotonic() < deadline and not self._move_cancel.is_set() and generation == self._move_generation:
                    self._send(4, 1, stick(pan * speed, tilt * speed), receiver=4, flags=0)
                    self._move_cancel.wait(min(0.05, max(0, deadline - time.monotonic())))
            finally:
                self._send(4, 1, stick(0, 0), receiver=4, flags=0, wait_ack=True)
            return {"direction": direction, "seconds": seconds, "stopped": True}

    def _stop_motion(self):
        self._move_generation += 1
        self._move_cancel.set()
        if self._ready.is_set() and not self._closed.is_set():
            self._send(4, 1, stick(0, 0), receiver=4, flags=0, wait_ack=True)

    def stop(self):
        self._stop_motion()
        if self._ready.is_set() and not self._closed.is_set():
            self.stop_tracking()

    def close(self):
        if self._closed.is_set():
            return
        failure = None
        try:
            self._move_cancel.set()
            self._move_generation += 1
            if self._owns_recording and self._failure is None:
                deadline = time.monotonic() + COMMAND_TIMEOUT
                with self._condition:
                    while True:
                        state = self.status()
                        if not state["transitioning"] and not state["storing"]:
                            break
                        if time.monotonic() >= deadline:
                            raise RuntimeError("Pocket is still changing recording state; check and stop it on the camera")
                        self._condition.wait(0.05)
                self.set_recording(False)
            elif self._owns_recording:
                failure = RuntimeError("Pocket connection failed while recording; check and stop recording on the camera")
            if self._ready.is_set() and self._failure is None:
                self._stop_motion()
        except Exception as exc:
            failure = exc
        finally:
            if self._owns_tracking:
                try:
                    self.stop_tracking()
                except Exception as exc:
                    note = f"Native tracking could not be stopped; stop it on the Pocket: {exc}"
                    failure = RuntimeError(f"{failure}. {note}" if failure is not None else note)
            self._closed.set()
            if self._thread is not None:
                self._thread.join(timeout=3)
            for connection in (self._socket, self._poke):
                if connection is not None:
                    connection.close()
        if failure is not None:
            raise failure
