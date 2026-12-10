import asyncio
import struct
import time
import unittest

from opticnerve.companion.bluetooth import PocketBluetooth
from opticnerve.companion.protocol import (
    CommandWindow,
    Message,
    MessageReader,
    VideoAssembler,
    camera_state,
    crc,
    datagram,
    parse_datagram,
    stick,
)

from .helpers import AsyncTestCase


class BluetoothPacingTests(AsyncTestCase):
    async def test_concurrent_keepalive_and_reply_do_not_drop_the_wifi_request(self):
        class Camera:
            is_connected = True

            def __init__(self):
                self.last_write = 0.0
                self.received = []

            async def write_gatt_char(self, _characteristic, packet, *, response):
                now = time.monotonic()
                if now - self.last_write < 0.1:
                    raise RuntimeError("The camera dropped a burst GATT write")
                self.last_write = now
                self.received.extend(MessageReader().feed(packet))

        camera = Camera()
        bluetooth = PocketBluetooth("test-camera")
        bluetooth._client = camera
        reply = Message(0x48, 2, 20, 0x40, 0, 0x81, b"").answer(b"app", flags=0xC0)
        await asyncio.gather(
            bluetooth._send(0, 0x2B, b"\x01\x01", 0xF0, 1),
            bluetooth._write(reply),
            bluetooth._send(7, 7, b"", 7, 2),
        )
        self.assertEqual([message.command for message in camera.received], [(0, 0x2B), (0, 0x81), (7, 7)])


class PocketProtocolTests(unittest.TestCase):
    def test_lost_command_reuses_identical_bytes_and_expires_before_one_second(self):
        window = CommandWindow()
        record = datagram(5, 10, 32, Message(2, 1, 123, 0x40, 2, 2, b"\x01").encode())
        window.remember(32, record, 0)
        self.assertEqual(window.due(0.19), [])
        self.assertEqual(window.due(0.2), [record])
        self.assertEqual(window.due(0.41), [record])
        self.assertEqual(window.due(0.59), [])
        self.assertEqual(window.retransmissions, 2)
        with self.assertRaisesRegex(RuntimeError, "600 ms"):
            window.due(0.61)

    def test_command_acknowledgement_handles_wrap_duplicates_and_a_gap(self):
        window = CommandWindow()
        for sequence in (65528, 0, 8):
            window.remember(sequence, bytes((sequence & 255,)), 0)
        window.acknowledge(65528)
        window.acknowledge(65528)
        window.acknowledge(80)
        self.assertEqual(window.due(0.2), [b"\x00", b"\x08"])
        window.acknowledge(8)
        self.assertEqual(window.due(2), [])

    def test_captured_wake_frame_and_corrupted_notification(self):
        # Kaze's published Pocket 3 regression vector, independent of our encoder.
        expected = bytes.fromhex("550F04A202F02B8040002B04002440")
        message = Message(2, 0xF0, 0x802B, 0x40, 0, 0x2B, b"\x04\x00")
        self.assertEqual(message.encode(), expected)
        self.assertEqual(crc(expected[:-2], 0x3692, 0x8408), 0x4024)
        reader = MessageReader()
        self.assertEqual(reader.feed(b"noise" + expected[:8]), [])
        self.assertEqual(reader.feed(expected[8:]), [message])
        corrupted = bytes.fromhex("550F04A202F02B8040002B05002440")
        self.assertEqual(reader.feed(corrupted + expected), [message])

    def test_captured_neutral_and_opposed_axes(self):
        self.assertEqual(stick(0, 0).hex(), "00040000000400802200")
        self.assertEqual(stick(-0.6, 0.6).hex(), "4a050000b60200802200")
        for value in (float("nan"), float("inf"), -1.1, 1.1):
            with self.assertRaises(ValueError):
                stick(value, 0)

    def test_datagram_rejects_truncation_length_and_checksum(self):
        encoded = datagram(5, 10, 32, b"payload")
        self.assertEqual(parse_datagram(encoded), (5, 10, 32, b"payload"))
        for wrong in (b"short", encoded[:-1], encoded[:7] + bytes((encoded[7] ^ 1,)) + encoded[8:]):
            with self.assertRaises(ValueError):
                parse_datagram(wrong)

    def test_recording_transition_is_not_a_confirmed_recording(self):
        payload = bytearray(58)
        payload[5:9] = (128000).to_bytes(4, "little")
        payload[9:13] = (64000).to_bytes(4, "little")
        payload[29:31] = (123).to_bytes(2, "little")
        payload[57] = 1
        for flag, recording, transitioning in ((1, False, False), (0x41, False, True), (0xC1, True, True), (0x81, True, False)):
            payload[0] = flag
            state = camera_state(payload)
            self.assertEqual((state["recording"], state["transitioning"]), (recording, transitioning))
            self.assertEqual(state["elapsed_seconds"], 123)
            self.assertEqual(state["free_mb"], 64000)
        with self.assertRaises(ValueError):
            camera_state(bytes(30))

    def test_missing_packet_drops_frame_without_concatenating_the_next_one(self):
        assembler = VideoAssembler()

        def first(size, data):
            return bytes(12) + b"\x00\x00\x01\xff" + struct.pack("<I", size) + b"\x90" + bytes(7) + data

        self.assertIsNone(assembler.feed(8, first(6, b"abc")))
        self.assertIsNone(assembler.feed(24, bytes(12) + b"def"))
        self.assertEqual(assembler.feed(32, first(3, b"xyz")), b"xyz")
        self.assertEqual(assembler.dropped, 1)
        with self.assertRaises(ValueError):
            assembler.feed(40, first(10_000_000, b"x"))


if __name__ == "__main__":
    unittest.main()
