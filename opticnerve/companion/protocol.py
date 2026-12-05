"""Pocket 3 DUML framing, telemetry, and bounded H.264 reassembly.

Wire layouts are derived from Osmo Client and Kaze's MIT-licensed research.
See THIRD_PARTY_NOTICES.md. This module has no hardware or network side effects.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from functools import reduce

APP_IDENTITY = b"284ae5b8d76b3375a04a6417ad71bea3"
PAIR_PAYLOAD = bytes((len(APP_IDENTITY),)) + APP_IDENTITY + b"\x04osmo"
APP_INFO = b"\x00APP" + bytes(37) + b"\x02" + bytes(8) + b"\x02\x08" + bytes(10)
PRESENCE = bytes.fromhex("170046237c415050000000000002")
MAX_ACCESS_UNIT = 2 * 1024 * 1024


@dataclass
class _PendingPacket:
    sequence: int
    packet: bytes
    first_sent: float
    last_sent: float
    attempts: int = 1


class CommandWindow:
    """Cumulative ACKs with at most three transmissions of identical wire bytes.

    The caller holds its send lock. A lost datagram must not become a new camera
    command: neither the transport sequence nor the DUML sequence changes.
    """

    def __init__(self):
        self.pending: list[_PendingPacket] = []
        self.retransmissions = 0

    def remember(self, sequence: int, packet: bytes, now: float):
        if len(self.pending) >= 64:
            raise RuntimeError("Pocket command acknowledgement window is full")
        self.pending.append(_PendingPacket(sequence, packet, now, now))

    def acknowledge(self, sequence: int):
        # Equality inside the small outstanding window also handles 16-bit wrap.
        for index, item in enumerate(self.pending):
            if item.sequence == sequence:
                del self.pending[: index + 1]
                return

    def due(self, now: float) -> list[bytes]:
        if self.pending and now - self.pending[0].first_sent >= 0.6:
            raise RuntimeError("Pocket did not acknowledge its command packets within 600 ms")
        packets = []
        for item in self.pending:
            if now - item.last_sent >= 0.2 and item.attempts < 3:
                item.last_sent = now
                item.attempts += 1
                self.retransmissions += 1
                packets.append(item.packet)
        return packets


def crc(data: bytes, seed: int, polynomial: int) -> int:
    value = seed
    for byte in data:
        value ^= byte
        for _ in range(8):
            value = (value >> 1) ^ polynomial if value & 1 else value >> 1
    return value


@dataclass(frozen=True)
class Message:
    sender: int
    receiver: int
    sequence: int
    flags: int
    command_set: int
    command_id: int
    payload: bytes = b""

    @property
    def command(self) -> tuple[int, int]:
        return self.command_set, self.command_id

    def encode(self) -> bytes:
        if len(self.payload) > 1010:
            raise ValueError("DUML payload exceeds the 10-bit frame length")
        header = b"\x55" + struct.pack("<H", (len(self.payload) + 13) | 0x400)
        frame = header + bytes((crc(header, 0x77, 0x8C), self.sender, self.receiver))
        frame += struct.pack("<HBBB", self.sequence, self.flags, self.command_set, self.command_id) + self.payload
        return frame + struct.pack("<H", crc(frame, 0x3692, 0x8408))

    def answer(self, payload: bytes, flags: int = 0x80) -> Message:
        return Message(self.receiver, self.sender, self.sequence, flags, *self.command, payload)


class MessageReader:
    """Accept fragmented BLE messages or complete UDP payloads; reject bad CRCs."""

    def __init__(self):
        self.pending = bytearray()

    def feed(self, data: bytes) -> list[Message]:
        self.pending.extend(data)
        found = []
        while len(self.pending) >= 4:
            buf = self.pending
            if buf[0] != 0x55 or crc(buf[:3], 0x77, 0x8C) != buf[3]:
                del buf[0]
                continue
            size = int.from_bytes(buf[1:3], "little") & 0x3FF
            if size < 13:
                del buf[0]
                continue
            if len(buf) < size:
                break
            frame = bytes(buf[:size])
            del buf[:size]
            if crc(frame[:-2], 0x3692, 0x8408) != int.from_bytes(frame[-2:], "little"):
                continue
            sequence, flags, command_set, command_id = struct.unpack_from("<HBBB", frame, 6)
            found.append(Message(frame[4], frame[5], sequence, flags, command_set, command_id, frame[11:-2]))
        return found


def datagram(kind: int, session: int, sequence: int, payload: bytes) -> bytes:
    if len(payload) + 8 > 0x3FFF:
        raise ValueError("Pocket datagram is too large")
    header = struct.pack("<HHHB", 0x8000 | (len(payload) + 8), session, sequence, kind)
    return header + bytes((reduce(int.__xor__, header, 0),)) + payload


def parse_datagram(data: bytes) -> tuple[int, int, int, bytes]:
    if len(data) < 8:
        raise ValueError("Truncated Pocket datagram")
    length, session, sequence, kind, checksum = struct.unpack_from("<HHHBB", data)
    if length & 0x3FFF != len(data) or reduce(int.__xor__, data[:7], 0) != checksum:
        raise ValueError("Invalid Pocket datagram header")
    return kind, session, sequence, data[8:]


def handshake(sequence: int) -> bytes:
    data = struct.pack("<H", sequence)
    for first, second in ((100, 100), (256, 400), (20, 100)):
        data += struct.pack("<HHHHBH", first, second, 1472, 20, 0, 100)
    return data + bytes((1, 1, 4, 1, 2))


def acknowledgement(video: int, received: int, sent: int) -> bytes:
    return b"".join(struct.pack("<HH4x", cursor, cursor) for cursor in (video, received, sent)) + bytes(2)


def stick(pan: float, tilt: float) -> bytes:
    if any(not math.isfinite(value) or not -1 <= value <= 1 for value in (pan, tilt)):
        raise ValueError("Gimbal axes must be finite values within -1..1")
    return struct.pack("<H2xH", 1024 + round(550 * tilt), 1024 + round(550 * pan)) + bytes.fromhex("00802200")


def camera_state(payload: bytes) -> dict:
    if len(payload) < 58:
        raise ValueError("Truncated Pocket camera-state telemetry")
    phase = (payload[0] >> 6) & 3
    return {
        "recording": bool(payload[0] & 0x80),
        "transitioning": bool(payload[0] & 0x40),
        "record_state": ("idle", "starting", "recording", "stopping")[phase],
        "storing": bool(payload[2] & 8),
        "total_mb": int.from_bytes(payload[5:9], "little"),
        "free_mb": int.from_bytes(payload[9:13], "little"),
        "remaining_seconds": int.from_bytes(payload[17:21], "little"),
        "elapsed_seconds": int.from_bytes(payload[29:31], "little"),
        "capture_mode": payload[57],
    }


class VideoAssembler:
    """Pocket 3 length-prefixed access units. Incomplete frames are discarded.

    Packet loss is normal on Wi-Fi. It never causes control commands to be retried;
    the next complete access unit is passed to the decoder. Persistent loss makes
    the image age out in the camera session instead of serving an old picture.
    """

    def __init__(self):
        self.data = bytearray()
        self.remaining = 0
        self.next_sequence: int | None = None
        self.dropped = 0

    def feed(self, sequence: int, payload: bytes) -> bytes | None:
        if len(payload) < 12:
            raise ValueError("Truncated Pocket video routing header")
        data = payload[12:]
        contiguous = self.next_sequence is None or sequence == self.next_sequence
        self.next_sequence = (sequence + 8) & 0xFFFF
        if data.startswith(b"\x00\x00\x01\xff"):
            if self.remaining:
                self.dropped += 1
            self.data.clear()
            if len(data) < 12:
                raise ValueError("Truncated Pocket video header")
            size = int.from_bytes(data[4:8], "little")
            header_size = data[8] & 0x3F
            if not 0 < size <= MAX_ACCESS_UNIT or not 12 <= header_size <= len(data):
                raise ValueError("Invalid Pocket video frame size")
            self.remaining = size
            data = data[header_size:]
        elif not contiguous:
            self.dropped += 1
            self.data.clear()
            self.remaining = 0
            return None
        elif not self.remaining:
            return None
        part = data[: self.remaining]
        self.data.extend(part)
        self.remaining -= len(part)
        if self.remaining:
            return None
        result = bytes(self.data)
        self.data.clear()
        return result
